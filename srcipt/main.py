import os
thread_num = 32
os.environ['OMP_NUM_THREADS'] = f'{thread_num}'
os.environ['OPENBLAS_NUM_THREADS'] = f'{thread_num}'
os.environ['MKL_NUM_THREADS'] = f'{thread_num}'
os.environ['VECLIB_MAXIMUM_THREADS'] = f'{thread_num}'
os.environ['NUMEXPR_NUM_THREADS'] = f'{thread_num}'
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score
from tqdm import tqdm
import argparse
import json
from dataclasses import dataclass, field
from typing import Tuple, Optional, Literal, List
import pickle
from collections import defaultdict
from torch.optim.lr_scheduler import ReduceLROnPlateau
from ..model.MoE_DDI import MoE_DDI, ModelArgs, RelationalExpert

# Set a consistent thread number
torch.set_num_threads(thread_num)

def get_args():
    """
    Parses command-line arguments, combining settings from both original models.
    """
    parser = argparse.ArgumentParser(description="MoE-DDI")

    # --- General & Training Settings ---
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility.')
    parser.add_argument('--gpu', type=int, default=0, help='GPU ID to use.')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size for training.')
    parser.add_argument('--epochs', type=int, default=1000, help='Number of training epochs.')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate.')
    parser.add_argument('--patience', type=int, default=1000, help='Early stopping patience.')
    parser.add_argument('--metric', type=str, default='f1', choices=['accuracy', 'f1', 'kappa'], help='Metric for model selection.')
    parser.add_argument('--output_dir', type=str, default='TBD', help='Directory to save models and results.')
    parser.add_argument('--version_tag', type=str, default='final', help='A custom tag for this run.')
    parser.add_argument('--lamb', type=float, default=7e-4, help='set weight decay value')
    
    # --- Dataset & Embedding Settings ---
    parser.add_argument('--task_dir', type=str, default='TBD', help='Root directory containing the data folder.')
    parser.add_argument('--dataset', type=str, default='S2_1', help='Dataset version (e.g., S0, S1_1, S2_1).')
    parser.add_argument('--embedding_version', type=str, default='TBD', help='Version of pre-computed embeddings.')

    # --- MoE Specific Settings ---
    parser.add_argument('--num_experts', type=int, nargs=3, default=[4, 4, 0], 
                        metavar=('MOL', 'TXT', 'GRAPH'), 
                        help='Number of experts for molecular, textual, and graph types respectively.')
    parser.add_argument('--shared_expert_type', type=str, default='none', choices=['none', 'mol', 'txt', 'graph'],
                        help='Type of shared expert to use. "none" for no shared expert.')
    parser.add_argument('--shared_expert_scale_factor', type=float, default=3, help='factor to balance experts')
    parser.add_argument('--top_k', type=int, default=5, help='Number of experts to route to for each sample.')
    parser.add_argument('--aux_loss_alpha', type=float, default=0.01, help='Weight for the load balancing loss.')
    parser.add_argument('--moe_inter_dim', type=int, nargs='+', default=[384, 256], help='Intermediate dimensions for MLP experts.')
    parser.add_argument('--classifier_hidden_dim', type=int, default=100, help='Hidden dimension of the final classifier.')
    parser.add_argument('--classifier_dropout', type=float, default=0.3, help='Dropout rate in the classifier.')
    parser.add_argument('--use_atc_gate', type=bool, default=True, help='Use ATC gate')
 
    # --- Loss-Free MoE Settings ---
    parser.add_argument('--use_loss_free', action='store_true', default=True, help='Use loss-free load balancing.')
    parser.add_argument('--bias_learning_rate', type=float, default=0.001, help='Learning rate for gate bias in loss-free mode.')
    parser.add_argument('--load_balancing_tolerance', type=float, default=0.2, help='Tolerance for load balancing in loss-free mode.')
    
    # --- GNN Specific Settings ---
    parser.add_argument('--gnn_n_dim', type=int, default=64, help='Embedding dimension for gnn.')
    parser.add_argument('--gnn_length', type=int, default=3, help='Number of propagation layers in gnn.')
    parser.add_argument('--gnn_feat', type=str, default='E', choices=['E', 'M'], help='Feature type for gnn (E: learned, M: Morgan).')
    parser.add_argument('--gnn_molecular_feats_path', type=str, default='DB_molecular_feats.pkl', help='Path to Morgan features for gnn.')

    args = parser.parse_args()

    if args.dataset.startswith('S1') or args.dataset.startswith('S2'):
        args.lr = 0.001
        args.lamb = 0.00000001
        args.gnn_length = 3
        args.batch_size = 32
        args.gnn_n_dim = 64
        args.gnn_feat = 'M'
    elif args.dataset.startswith('S0'):
        args.lr = 0.001
        args.lamb = 0.000001
        args.batch_size = 128
        args.gnn_length = 3
        args.gnn_n_dim = 64
        args.gnn_feat = 'E'
    
    # Post-processing to create MoE ModelArgs
    if len(args.num_experts) != 3:
        parser.error("--num_experts requires exactly three integer values for MOL, TXT, and GRAPH experts.")

    args.model_args = ModelArgs(
        moe_inter_dim=args.moe_inter_dim,
        num_experts_list=args.num_experts,
        top_k=args.top_k,
        shared_expert_type=args.shared_expert_type,
        use_loss_free=args.use_loss_free,
        bias_learning_rate=args.bias_learning_rate,
        load_balancing_tolerance=args.load_balancing_tolerance,
        shared_factor=args.shared_expert_scale_factor
    )
    
    return args

class DDIDataset(Dataset):
    def __init__(self, file_type, args, saved_relation2id=None):
        self.task_dir = args.task_dir
        self.dataset_name = args.dataset
        self.args = args
        self.file_type = file_type

        # --- DDI Triplet Loading ---
        ddi_path = os.path.join(self.task_dir, f'{self.dataset_name}/{file_type}_ddi.txt')
        self.samples = []
        with open(ddi_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 3: continue
                self.samples.append((int(parts[0]), int(parts[1]), int(parts[2])))

        # --- KG Loading Logic  ---
        if file_type == 'train':
            self._load_and_process_kg(saved_relation2id)
            self._shuffle_train_kg()
        else:
            pass

    def _load_and_process_kg(self, saved_relation2id=None):
        ddi_paths = {ft: os.path.join(self.task_dir, f'{self.dataset_name}/{ft}_ddi.txt') for ft in ['train', 'valid', 'test']}
        kg_paths = {ft: os.path.join(self.task_dir, f'{self.dataset_name}/{ft}_KG.txt') for ft in ['train', 'valid', 'test']}
        
        # Process DDI files to get entity and relation mappings
        entity2id = {}
        relation2id = {} if saved_relation2id is None else saved_relation2id
        self.ddi_triplets = {}
        train_ent = set()
        for ft, path in ddi_paths.items():
            data = []
            with open(path) as f:
                for line in f.read().split('\n'):
                    if not line: continue
                    h, t, r = [int(x) for x in line.split()]
                    if h not in entity2id: entity2id[h] = h
                    if t not in entity2id: entity2id[t] = t
                    if not saved_relation2id and r not in relation2id: relation2id[r] = r
                    if ft == 'train':
                        train_ent.add(h)
                        train_ent.add(t)
                    data.append([h, t, r])
            self.ddi_triplets[ft] = np.array(data, dtype='int')
        
        self.entity2id = entity2id
        self.relation2id = relation2id
        self.eval_ent = max(self.entity2id.keys()) + 1
        self.eval_rel = 86 # Fixed number of DDI types

        # Process KG files
        kg_triplets = defaultdict(list)
        for ft, path in kg_paths.items():
            with open(path) as f:
                for line in f.read().split('\n'):
                    if not line: continue
                    h, t, r = [int(x) for x in line.split()]
                    if h not in self.entity2id: self.entity2id[h] = h
                    if t not in self.entity2id: self.entity2id[t] = t
                    if r not in self.relation2id: self.relation2id[r] = r
                    kg_triplets[ft].append([h, t, r])

        self.all_ent = max(self.entity2id.keys()) + 1
        self.all_rel = max(self.relation2id.keys()) + 1
        
        self.args.all_ent = self.all_ent
        self.args.all_rel = self.all_rel
        self.args.eval_rel = self.eval_rel

        train_kg = kg_triplets['train']
        valid_kg = train_kg + kg_triplets['valid']
        test_kg  = valid_kg + kg_triplets['test']

        self.train_kg_triplets = np.array(train_kg, dtype='int')
        self.valid_kg_triplets = np.array(valid_kg, dtype='int')
        self.test_kg_triplets = np.array(test_kg, dtype='int')

    def _shuffle_train_kg(self):
        self.reshuffle()
        
        # KGs for validation and testing
        self.vKG = self._build_graph_from_triplets(np.concatenate([self.ddi_triplets['train'], self.valid_kg_triplets], axis=0))
        self.tKG = self._build_graph_from_triplets(np.concatenate([self.ddi_triplets['train'], self.ddi_triplets['valid'], self.test_kg_triplets], axis=0))
    
    def reshuffle(self):
        # Shuffle the training samples
        # This logic determines which part of the training DDI data is used as facts in the KG
        # For simplicity, using the S0 strategy from the original code
        all_triplet = np.array(self.ddi_triplets['train'])
        n_all = len(all_triplet)
        rand_idx = np.random.permutation(n_all)
        all_triplet = all_triplet[rand_idx]

        if self.args.num_experts[2] == 0 and self.args.shared_expert_type != 'graph':
            n_fact = 0
        else:
            n_fact = int(n_all * 0.8)
        
        # The actual DDI pairs for training are the remaining 20%
        self.samples = [(h,t,r) for h,t,r in all_triplet[n_fact:]]

        # The KG for training is built from 80% of DDI pairs + background KG
        kg_facts = np.concatenate([all_triplet[:n_fact], self.train_kg_triplets], axis=0)
        self.KG = self._build_graph_from_triplets(kg_facts)


    def _build_graph_from_triplets(self, triplets):
        # Double the triples for bidirectional relations
        new_triples = []
        n_rel = self.all_rel
        for h, t, r in triplets:
            new_triples.append([t, h, r])
            new_triples.append([h, t, r + n_rel])
        edges = np.array(new_triples)
        
        # Add self-loops
        idd = np.array([[i, i, 2 * n_rel] for i in range(self.all_ent)])
        edges = np.concatenate([edges, idd], axis=0)
        
        indices = torch.LongTensor(edges).t()
        values = torch.ones(edges.shape[0])
        
        graph = torch.sparse_coo_tensor(
            indices=indices,
            values=values,
            size=torch.Size([self.all_ent, self.all_ent, 2 * n_rel + 1]),
            requires_grad=False
        )
        return graph

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        drug1_idx, drug2_idx, label = self.samples[idx]
        drug_pair = torch.tensor([drug1_idx, drug2_idx], dtype=torch.long)
        label = torch.tensor(label, dtype=torch.long)
        return drug_pair, label
        
def evaluate(model, data_loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for drug_pairs, labels in data_loader:
            drug_pairs, labels = drug_pairs.to(device), labels.to(device)
            outputs, _, _, _ = model(drug_pairs)
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='macro')
    kappa = cohen_kappa_score(all_labels, all_preds)
    return accuracy, f1, kappa

def train_model(model, train_loader, valid_loader, test_loader, criterion, optimizer, scheduler=None, device=None, args=None):
    best_val_res = 0.0
    best_test_res_at_best_val = 0.0
    best_model_state = None
    patience_counter = 0

    for epoch in range(args.epochs):
        model.train()

        train_loader.dataset.reshuffle()
        model.KG = train_loader.dataset.KG.to(device)

        running_loss = 0.0
        expert_load_sum = torch.zeros(args.model_args.total_experts, device=device)
        
        train_bar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epoch {epoch+1}/{args.epochs}", leave=False)
        for batch_idx, (drug_pairs, labels) in train_bar:
            drug_pairs, labels = drug_pairs.to(device), labels.to(device)
            optimizer.zero_grad()
            
            outputs, _, _, _ = model(drug_pairs)
            
            if args.use_loss_free:
                loss = criterion(outputs, labels)
                loss.backward()
                model.moe.update_bias() 
            
            optimizer.step()
            running_loss += loss.item()
            train_bar.set_postfix(loss=loss.item())
        
        epoch_loss = running_loss / len(train_loader)
        
        # --- Validation and Testing ---
        model.validating = True # Signal to use vKG
        val_accuracy, val_f1, val_kappa = evaluate(model, valid_loader, device)
        if scheduler: scheduler.step(val_f1)
        model.validating = False

        model.eval() # Regular eval for test set uses tKG
        test_accuracy, test_f1, test_kappa = evaluate(model, test_loader, device)

        val_res = {'accuracy': val_accuracy, 'f1': val_f1, 'kappa': val_kappa}[args.metric]
        test_res_at_val = {'accuracy': test_accuracy, 'f1': test_f1, 'kappa': test_kappa}[args.metric]
        
        expert_load_percentage = (expert_load_sum / len(train_loader)).cpu().numpy()
        percentage_str = [f'{x:.2%}' for x in expert_load_percentage]

        print(f"Epoch {epoch+1}/{args.epochs} | Train Loss: {epoch_loss:.4f}")
        print(f"Routed Expert Load: {percentage_str}")
        print(f"Validation -> Acc: {val_accuracy:.1%} | F1: {val_f1:.1%} | Kappa: {val_kappa:.1%}")
        print(f"Test       -> Acc: {test_accuracy:.1%} | F1: {test_f1:.1%} | Kappa: {test_kappa:.1%}")
        print("-" * 60)

        # Early Stopping and Model Saving
        if val_res > best_val_res:
            best_val_res = val_res
            best_test_res_at_best_val = test_res_at_val
            patience_counter = 0
            
            save_path = os.path.join(args.output_dir, f"best_model.pth")
            torch.save(best_model_state, save_path)
            print(f"New best validation result. Model saved to {save_path}")
        else:
            patience_counter += 1
        
        if patience_counter >= args.patience:
            print(f"Early stopping at epoch {epoch+1} due to no improvement in validation {args.metric}.")
            break
            
    print("\nTraining finished.")
    print(f"Best validation {args.metric}: {best_val_res:.4f}")
    print(f"Corresponding test {args.metric} at that point: {best_test_res_at_best_val:.4f}")
    
    # Load the best model for final evaluation
    if best_model_state:
        model.load_state_dict(best_model_state)
    return model

def main():
    args = get_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # --- Load Data ---
    print("Loading datasets and knowledge graphs...")
    # Train loader builds all KGs and mappings
    train_dataset = DDIDataset('train', args)
    
    # Valid and Test loaders reuse info from train_loader
    valid_dataset = DDIDataset('valid', args)
    test_dataset = DDIDataset('test', args)
    
    num_workers = 8
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, num_workers=num_workers, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size, num_workers=num_workers, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, num_workers=num_workers, shuffle=False)
    print("Data loading complete.")

    # --- Load Embeddings ---
    embedding_path = os.path.join(args.task_dir, f'{args.embedding_version}.pt')
    print(f"Loading pre-computed embeddings from {embedding_path}")
    embeddings = torch.load(embedding_path, map_location=device)
    
    # --- Initialize Models ---
    print("Initializing models...")
    # gnn model
    gnn_model = RelationalExpert(
        eval_ent=train_dataset.eval_ent, 
        eval_rel=train_dataset.eval_rel, 
        args=args
    ).to(device)

    # Main model
    kgs = {'train': train_dataset.KG, 'valid': train_dataset.vKG, 'test': train_dataset.tKG}
    model = MoE_DDI(args, gnn_model, embeddings, kgs).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.lamb)
    scheduler = ReduceLROnPlateau(optimizer, mode='max')
    criterion = nn.CrossEntropyLoss()

    # --- Train ---
    model = train_model(model, train_loader, valid_loader, test_loader, criterion, optimizer, scheduler, device, args)

    # --- Final Test ---
    print("\nFinal evaluation on the test set with the best model:")
    test_accuracy, test_f1, test_kappa = evaluate(model, test_loader, device)
    print(f"Final Test F1-Score: {test_f1:.1%}")
    print(f"Final Test Accuracy: {test_accuracy:.1%}")
    print(f"Final Test Cohen's Kappa: {test_kappa:.1%}")


if __name__ == '__main__':
    main()