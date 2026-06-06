import argparse
import os, sys, time
import json
import numpy as np
import torch
from ..model.MoleculeSTM.models.molecule_gnn_model import GNN, GNN_graphpred
from transformers import AutoTokenizer, AutoModel
from rdkit import Chem
from tqdm import tqdm
from ..model.MoleculeSTM.datasets.utils import mol_to_graph_data_obj_simple
from ..model.MoleculeSTM.utils import prepare_text_tokens, get_molecule_repr_MoleculeSTM
import torch.nn as nn
import torch.optim as optim
from torch_geometric.data import Batch

if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    parser = argparse.ArgumentParser()

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=int, default=0)

    parser.add_argument("--dataspace_path", type=str, default="TBD")
    parser.add_argument("--dataset", type=str, default="DrugBank")
    parser.add_argument("--text_type", type=str, default="BiomedBERT", choices=["BiomedBERT", "SciBERT"])
    parser.add_argument("--molecule_type", type=str, default="Graph", choices=["Graph"])

    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--text_lr", type=float, default=1e-4)
    parser.add_argument("--mol_lr", type=float, default=1e-5)
    parser.add_argument("--text_lr_scale", type=float, default=1)
    parser.add_argument("--mol_lr_scale", type=float, default=1)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--decay", type=float, default=0)
    parser.add_argument('--verbose', dest='verbose', action='store_true')
    parser.set_defaults(verbose=True)
    parser.add_argument("--output_model_dir", type=str, default='TBD')
    
    ########## for BERT ##########
    parser.add_argument("--max_seq_len", type=int, default=512)

    ########## for 2D GNN ##########
    parser.add_argument("--pretrain_gnn_mode", type=str, default="GraphMVP_G", choices=["GraphMVP_G"])
    parser.add_argument("--gnn_emb_dim", type=int, default=300)
    parser.add_argument("--num_layer", type=int, default=5)
    parser.add_argument('--JK', type=str, default='last')
    parser.add_argument("--dropout_ratio", type=float, default=0.5)
    parser.add_argument("--gnn_type", type=str, default="gin")
    parser.add_argument('--graph_pooling', type=str, default='mean')

    ########## for contrastive SSL ##########
    parser.add_argument("--SSL_loss", type=str, default="EBM_NCE", choices=["EBM_NCE"])
    parser.add_argument("--SSL_emb_dim", type=int, default=256)
    parser.add_argument("--CL_neg_samples", type=int, default=1)
    parser.add_argument("--T", type=float, default=0.1)
    parser.add_argument('--normalize', dest='normalize', action='store_true')
    parser.add_argument('--no_normalize', dest='normalize', action='store_false')
    parser.set_defaults(normalize=True)

    args = parser.parse_args()
    print("arguments\t", args)

    kwargs = {}

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:" + str(args.device)) \
        if torch.cuda.is_available() else torch.device("cpu")
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if "DrugBank" in args.dataset:
        dataset_root = os.path.join(args.dataspace_path, "DrugBank")
    else:
        raise Exception

    ##### prepare molecule model #####
    molecule_node_model = GNN(
        num_layer=args.num_layer, emb_dim=args.gnn_emb_dim,
        JK=args.JK, drop_ratio=args.dropout_ratio,
        gnn_type=args.gnn_type)
    molecule_model = GNN_graphpred(
        num_layer=args.num_layer, emb_dim=args.gnn_emb_dim, JK=args.JK, graph_pooling=args.graph_pooling,
        num_tasks=1, molecule_node_model=molecule_node_model)
    pretrained_model_path = os.path.join(args.dataspace_path, "pretrained_GraphMVP", args.pretrain_gnn_mode, "model.pth")
    molecule_model.from_pretrained(pretrained_model_path)

    molecule_model = molecule_model.to(device)
    kwargs["molecule_model"] = molecule_model
    molecule_dim = args.gnn_emb_dim

    ###### prepare text model #####
    if args.text_type == "BiomedBERT":
        pretrained_BiomedBERT_folder = os.path.join(args.dataspace_path, 'pretrained_BiomedBERT')
        BiomedBERT_path = 'microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext'
        text_tokenizer = AutoTokenizer.from_pretrained(BiomedBERT_path, cache_dir=pretrained_BiomedBERT_folder)
        text_model = AutoModel.from_pretrained(BiomedBERT_path, cache_dir=pretrained_BiomedBERT_folder).to(device)
        kwargs["text_tokenizer"] = text_tokenizer
        kwargs["text_model"] = text_model
        text_dim = 768
    elif args.text_type == "SciBERT":
        pretrained_SciBERT_folder = os.path.join(args.dataspace_path, 'pretrained_SciBERT')
        text_tokenizer = AutoTokenizer.from_pretrained('allenai/scibert_scivocab_uncased', cache_dir=pretrained_SciBERT_folder)
        text_model = AutoModel.from_pretrained('allenai/scibert_scivocab_uncased', cache_dir=pretrained_SciBERT_folder).to(device)
        kwargs["text_tokenizer"] = text_tokenizer
        kwargs["text_model"] = text_model
        text_dim = 768
    else:
        raise Exception   

    text2latent = nn.Linear(text_dim, args.SSL_emb_dim).to(device)
    mol2latent = nn.Linear(molecule_dim, args.SSL_emb_dim).to(device) 

    model_param_group = [
        {"params": text_model.parameters(), "lr": args.text_lr},
        {"params": molecule_model.parameters(), "lr": args.mol_lr},
        {"params": text2latent.parameters(), "lr": args.text_lr * args.text_lr_scale},
        {"params": mol2latent.parameters(), "lr": args.mol_lr * args.mol_lr_scale},
    ]

    version = '32'
    text_model.load_state_dict(torch.load(os.path.join(args.output_model_dir, f"text_model_{version}.pth")), strict=False)
    molecule_model.load_state_dict(torch.load(os.path.join(args.output_model_dir, f"molecule_model_{version}.pth")))
    text2latent.load_state_dict(torch.load(os.path.join(args.output_model_dir, f"text2latent_model_{version}.pth")))
    mol2latent.load_state_dict(torch.load(os.path.join(args.output_model_dir, f"mol2latent_model_{version}.pth")))

    text_model.eval()
    molecule_model.eval()
    text2latent.eval()
    mol2latent.eval()
  
    i = 0
    with torch.no_grad():
        with open(f'{dataset_root}/processed_drug_list.json', 'r') as f:
            drug_list = json.load(f)
        
        def get_repr(text):
            if text == None:
                return None
            text_tokens_ids, text_masks = prepare_text_tokens(
                device=device, description=[text], tokenizer=text_tokenizer, max_seq_len=args.max_seq_len)
            description_output = text_model(input_ids=text_tokens_ids, attention_mask=text_masks)
            text_repr = text2latent(description_output["pooler_output"].detach())
            return text_repr


        embedding_list = []
        for drug in tqdm(drug_list):             

            smiles = drug['smiles']

            # select the drug's information you want to use, e.g., description, pharmacodynamics, etc.
            description_repr = get_repr(drug['TBD'])
            

            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                raise ValueError(f"Invalid SMILES: {smiles}")
            graph = mol_to_graph_data_obj_simple(mol)

            molecule_data = Batch.from_data_list([graph]).to(device)

            molecule_repr = get_molecule_repr_MoleculeSTM(
                molecule_data, mol2latent=mol2latent,
                molecule_model=molecule_model)

            drug_embedding = {} # Initialize an empty dictionary

            if description_repr is not None:
                drug_embedding['description_repr'] = description_repr.squeeze(0).cpu().detach()
            if molecule_repr is not None: # Assuming molecule_repr will always exist if SMILES is valid
                drug_embedding['molecule_repr'] = molecule_repr.squeeze(0).cpu().detach()

            embedding_list.append(drug_embedding)

        print(len(embedding_list))
        torch.save(embedding_list, f"{dataset_root}/drug_embeddings_descriptions_only/embeddings_{version}_new_dict_compressed.pt")