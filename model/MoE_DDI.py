import torch, os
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
from torchdrug.layers import functional

class RelationalExpert(nn.Module):
    def __init__(self, eval_ent, eval_rel, args):
        super(RelationalExpert, self).__init__()
        self.eval_ent = eval_ent
        self.eval_rel = eval_rel
        self.args = args
        self.all_ent = args.all_ent
        self.all_rel = args.all_rel
        self.L = args.gnn_length
        self.n_dim = args.gnn_n_dim
        
        all_rel_doubled = 2 * self.all_rel + 1

        if args.gnn_feat == 'E':
            self.ent_kg = nn.Embedding(self.eval_ent, self.n_dim)
            self.output_dim = 4 * self.n_dim
        else:
            try:
                with open(args.gnn_molecular_feats_path, 'rb') as f:
                    x = pickle.load(f, encoding='utf-8')
                    mfeat = [y for y in x['Morgan_Features']]
                    mfeat = np.array(mfeat)
            except FileNotFoundError:
                raise FileNotFoundError(f"Morgan features not found at {args.gnn_molecular_feats_path}. Please provide the correct path.")
            
            self.ent_kg = nn.Parameter(torch.FloatTensor(mfeat), requires_grad=False)
            self.Went = nn.Linear(1024, self.n_dim)
            self.output_dim = 2 * self.n_dim
        
        self.rel_kg = nn.ModuleList([nn.Embedding(all_rel_doubled, self.n_dim) for _ in range(self.L)])
        self.linear = nn.ModuleList([nn.Linear(self.n_dim, self.n_dim) for _ in range(self.L)])
        self.W = nn.Linear(self.n_dim, 1)
        self.act = nn.ReLU()
        self.relation_linear = nn.ModuleList([nn.Linear(2 * self.n_dim, 5) for _ in range(self.L)])
        self.attn_relation = nn.ModuleList([nn.Linear(5, all_rel_doubled) for _ in range(self.L)])

        self.init_weight()

    def init_weight(self):
        for param in self.parameters():
            if param.data.ndim > 1 and param.requires_grad:
                nn.init.xavier_uniform_(param.data)

    def enc_ht(self, head, tail, KG):
        if self.args.gnn_feat == 'E':
            head_embed = self.ent_kg(head)
            tail_embed = self.ent_kg(tail)
        else:
            head_embed = self.Went(self.ent_kg[head])
            tail_embed = self.Went(self.ent_kg[tail])
        
        n_ent = self.all_ent
        
        # Propagate from u to v
        hiddens = torch.zeros((n_ent, len(head), self.n_dim), device=head.device)
        hiddens[head, torch.arange(len(head), device=head.device)] = head_embed
        ht_embed = torch.cat([head_embed, tail_embed], dim=-1)

        for l in range(self.L):
            hiddens = hiddens.view(n_ent, -1)
            relation_weight = self.attn_relation[l](self.act(self.relation_linear[l](ht_embed)))
            relation_weight = torch.sigmoid(relation_weight).unsqueeze(2)
            rel_embed = self.rel_kg[l].weight
            relation_input = (relation_weight * rel_embed).transpose(0,1).flatten(1)
            
            hiddens = functional.generalized_rspmm(KG, relation_input, hiddens, sum='add', mul='mul')
            hiddens = self.linear[l](hiddens.view(n_ent * len(head), -1))
            hiddens = self.act(hiddens)

        tail_hid = hiddens.view(n_ent, len(tail), -1)[tail, torch.arange(len(tail), device=tail.device)]
        
        # Propagate from v to u
        hiddens = torch.zeros((n_ent, len(head), self.n_dim), device=head.device)
        hiddens[tail, torch.arange(len(tail), device=tail.device)] = tail_embed

        for l in range(self.L):
            hiddens = hiddens.view(n_ent, -1)
            relation_weight = self.attn_relation[l](self.act(self.relation_linear[l](ht_embed)))
            relation_weight = torch.sigmoid(relation_weight).unsqueeze(2)
            rel_embed = self.rel_kg[l].weight
            relation_input = (relation_weight * rel_embed).transpose(0,1).flatten(1)
            
            hiddens = functional.generalized_rspmm(KG, relation_input, hiddens, sum='add', mul='mul')
            hiddens = self.linear[l](hiddens.view(n_ent * len(head), -1))
            hiddens = self.act(hiddens)

        head_hid = hiddens.view(n_ent, len(head), -1)[head, torch.arange(len(head), device=head.device)]

        if self.args.gnn_feat == 'E':
            embeddings = torch.cat([head_embed, tail_embed, head_hid, tail_hid], dim=1)
        else:
            embeddings = torch.cat([head_hid, tail_hid], dim=1)
            
        return embeddings

    def forward(self, head, tail, KG):
        """ The main forward pass for the expert """
        return self.enc_ht(head, tail, KG)
        
@dataclass
class ModelArgs:
    dim: int = 512 # This will be the concatenated feature dimension for the gate
    moe_inter_dim: List[int] = field(default_factory=lambda: [256, 128])
    num_experts_list: List[int] = field(default_factory=lambda: [4, 4, 1])
    top_k: int = 5
    # ADDED: Configuration for the shared expert
    shared_expert_type: str = 'none' # 'mol', 'txt', 'graph', or 'none'
    shared_factor: float = 1
    use_loss_free: bool = True
    bias_learning_rate: float = 0.001
    load_balancing_tolerance: float = 0.3
    
    def __post_init__(self):
        # Calculate total_experts for the gate
        self.total_experts = sum(self.num_experts_list)
        # MODIFIED: Updated print statement for clarity and to show shared expert
        print(f"MoE Config: {self.total_experts} total routed experts "
              f"({self.num_experts_list[0]} Mol, {self.num_experts_list[1]} Txt, {self.num_experts_list[2]} Graph), "
              f"activating top {self.top_k}.")
        if self.shared_expert_type != 'none':
            print(f"Shared Expert is enabled, type: {self.shared_expert_type.upper()}")
        if self.top_k > self.total_experts:
            raise ValueError(f"top_k ({self.top_k}) cannot exceed total routed experts ({self.total_experts})")

class ATCGate(nn.Module):
    def __init__(self, num_experts: int, id2atc_path: str):
        super().__init__()
        self.num_experts = num_experts

        self._load_atc_data(id2atc_path)

        self.embedding_dim = 128
        self.l1_embed = nn.Embedding(len(self.atc_vocabs['l1']), self.embedding_dim, padding_idx=0)
        self.l2_embed = nn.Embedding(len(self.atc_vocabs['l2']), self.embedding_dim, padding_idx=0)
        self.l3_embed = nn.Embedding(len(self.atc_vocabs['l3']), self.embedding_dim, padding_idx=0)
        self.missing_embed = nn.Parameter(torch.randn(self.embedding_dim))

        self.atc_feature_proj = nn.Linear(self.embedding_dim * 3, self.embedding_dim)
        self.gate_proj = nn.Linear(self.embedding_dim * 2, self.num_experts)

    def _load_atc_data(self, id2atc_path: str):
        try:
            with open(id2atc_path, 'r') as f:
                raw_id2atc = json.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"ATC data not found at {id2atc_path}. Please provide the correct path.")

        self.atc_vocabs = {
            'l1': {'<pad>': 0},
            'l2': {'<pad>': 0},
            'l3': {'<pad>': 0}
        }

        # List[drug_id] -> List[group] -> [l3_idx, l2_idx, l1_idx]
        self.drug_atc_indices = []

        for drug_atc_groups in raw_id2atc:
            drug_indices = []
            if drug_atc_groups:
                for group in drug_atc_groups:
                    if len(group) >= 4:
                        l3_code, l2_code, l1_code = group[1], group[2], group[3]
                        
                        l1_idx = self.atc_vocabs['l1'].setdefault(l1_code, len(self.atc_vocabs['l1']))
                        l2_idx = self.atc_vocabs['l2'].setdefault(l2_code, len(self.atc_vocabs['l2']))
                        l3_idx = self.atc_vocabs['l3'].setdefault(l3_code, len(self.atc_vocabs['l3']))
                        
                        drug_indices.append([l3_idx, l2_idx, l1_idx])
            self.drug_atc_indices.append(drug_indices)

    def forward(self, drug_pairs: torch.Tensor) -> torch.Tensor:
        unique_ids, inverse_indices = torch.unique(drug_pairs.flatten(), return_inverse=True)
        
        batch_drug_features = []
        for drug_id in unique_ids:
            atc_groups_for_drug = self.drug_atc_indices[drug_id.item()]
            
            if not atc_groups_for_drug:
                batch_drug_features.append(self.missing_embed.unsqueeze(0))
            else:
                indices_tensor = torch.tensor(atc_groups_for_drug, dtype=torch.long, device=drug_pairs.device)
                
                l1_embeds = self.l1_embed(indices_tensor[:, 2])
                l2_embeds = self.l2_embed(indices_tensor[:, 1])
                l3_embeds = self.l3_embed(indices_tensor[:, 0])
                
                concatenated_embeds = torch.cat([l3_embeds, l2_embeds, l1_embeds], dim=1)

                projected_features = self.atc_feature_proj(concatenated_embeds)

                mean_pooled_feature = torch.mean(projected_features, dim=0, keepdim=True)
                batch_drug_features.append(mean_pooled_feature)
        
        unique_features = torch.cat(batch_drug_features, dim=0)
        
        batch_features = unique_features[inverse_indices]
        
        batch_features = batch_features.view(drug_pairs.size(0), 2, self.embedding_dim)
        
        drug1_feats, drug2_feats = batch_features[:, 0, :], batch_features[:, 1, :]

        pair_features = torch.cat([drug1_feats, drug2_feats], dim=1)
        
        scores = self.gate_proj(pair_features)
        return scores

class AdaptiveNorm(nn.Module):
    """ Dynamically chooses between BatchNorm and LayerNorm. """
    def __init__(self, dim):
        super().__init__()
        self.bn = nn.BatchNorm1d(dim)
        self.ln = nn.LayerNorm(dim)
    def forward(self, x):
        return self.bn(x) if x.size(0) > 1 else self.ln(x)

class Gate(nn.Module):
    def __init__(self, args: ModelArgs, input_dim: int, num_experts: int, top_k: int, use_loss_free: bool, atc_gate: nn.Module):
        super().__init__()
        self.args = args
        self.input_dim = input_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.use_loss_free = use_loss_free
        self.load_balancing_tolerance = args.load_balancing_tolerance
        self.bias_learning_rate = args.bias_learning_rate

        self.atc_gate = atc_gate

        self.embedding = nn.Embedding(self.num_experts, 256)
        self.input_proj = nn.Linear(1024, 256) 
        self.decoder = nn.Linear(256, 2)

        if self.atc_gate is not None:
            self.final_decoder = nn.Linear(self.num_experts * 2, self.num_experts)

        if self.use_loss_free:
            self.bias = nn.Parameter(torch.zeros(self.num_experts), requires_grad=False)
        else:
            self.register_parameter('bias', None)
        self.latest_F_batch: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor, drug_pairs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        projected_x = self.input_proj(x) 
        interaction = projected_x.unsqueeze(1) * self.embedding.weight.unsqueeze(0)
        raw_logits_pairs = self.decoder(interaction)
        raw_logits = torch.sigmoid(raw_logits_pairs[..., 1] - raw_logits_pairs[..., 0])

        if self.atc_gate is not None:
            atc_gate_scores = self.atc_gate(drug_pairs)
            final_logits = torch.sigmoid(self.final_decoder(torch.cat([raw_logits, atc_gate_scores], dim=1)))

        balance_info = None
        if self.use_loss_free:
            if self.bias is None: raise ValueError("Gate bias is None when use_loss_free is True.")
            biased_scores = raw_logits + self.bias.unsqueeze(0)
            top_scores, top_indices = torch.topk(biased_scores, self.top_k, dim=-1)

            f_per_sample = torch.zeros_like(raw_logits).scatter_(1, top_indices, 1.0 / self.top_k)
            F_batch = f_per_sample.mean(dim=0)
            balance_info = F_batch
            self.latest_F_batch = F_batch

            gathered_scores = torch.gather(raw_logits, 1, top_indices)
            routing_weights_topk = F.normalize(gathered_scores, p=1, dim=1)
        
        return raw_logits, routing_weights_topk.type_as(x), top_indices, balance_info

    def update_bias(self):
        if not self.use_loss_free or self.latest_F_batch is None: return
            
        with torch.no_grad():
            F_batch = self.latest_F_batch
            Q = torch.full_like(F_batch, 1.0 / self.num_experts)
            diff = F_batch - Q
            
            rms_F_minus_Q = torch.sqrt(torch.mean(diff**2) + 1e-9)
            if rms_F_minus_Q <= self.load_balancing_tolerance:
                self.latest_F_batch = None
                return

            update_val = diff / rms_F_minus_Q
            self.bias.data -= self.bias_learning_rate * update_val
        self.latest_F_batch = None

class MLPExpert(nn.Module):
    """ Expert that processes concatenated features from a drug pair. """
    def __init__(self, input_dim: int, inter_dims: List[int], output_dim: int):
        super().__init__()
        mlp_layers = []
        current_dim = input_dim
        for inter_dim in inter_dims:
            mlp_layers.append(nn.Linear(current_dim, inter_dim))
            mlp_layers.append(AdaptiveNorm(inter_dim))
            mlp_layers.append(nn.ReLU())
            mlp_layers.append(nn.Dropout(0.3))
            current_dim = inter_dim
        
        # Final projection to common expert output dimension
        mlp_layers.append(nn.Linear(current_dim, output_dim))
        self.mlp = nn.Sequential(*mlp_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class GNNExpert(nn.Module):
    """ Expert wrapper for the gnn model. """
    def __init__(self, gnn_model: RelationalExpert, output_dim: int):
        super().__init__()
        self.gnn_model = gnn_model
        # Project gnn's output to the common expert output dimension
        self.projection = nn.Linear(gnn_model.output_dim, output_dim)
        self.act = nn.ReLU()

    def forward(self, drug_pair_indices: torch.Tensor, kg: torch.Tensor) -> torch.Tensor:
        head, tail = drug_pair_indices[:, 0], drug_pair_indices[:, 1]
        gnn_output = self.gnn_model(head, tail, kg)
        return self.act(self.projection(gnn_output))


class MoE(nn.Module):
    def __init__(self, args: ModelArgs, gnn_model: RelationalExpert, drug_info_map: list, atc_gate: nn.Module):
        super().__init__()
        self.args = args
        self.total_experts = args.total_experts
        self.k = args.top_k
        self.drug_info = drug_info_map

        self.drug_feature_keys = ['molecule_repr', 'description_repr']
        single_feature_dim = self.drug_info[0][self.drug_feature_keys[0]].shape[0]

        num_drugs = len(drug_info_map)
        first_feature = drug_info_map[0][self.drug_feature_keys[0]]
        feature_dim = first_feature.shape[0]
        device = first_feature.device

        self.all_mol_features = torch.zeros(num_drugs, feature_dim, device=device)
        self.all_txt_features = torch.zeros(num_drugs, feature_dim, device=device)

        for i in range(num_drugs):
            self.all_mol_features[i] = drug_info_map[i][self.drug_feature_keys[0]]
            self.all_txt_features[i] = drug_info_map[i][self.drug_feature_keys[1]]

        self.drug_info = None

        gate_input_dim = len(self.drug_feature_keys) * single_feature_dim * 2

        self.gate = Gate(
            args=args,
            input_dim=gate_input_dim,
            num_experts=self.total_experts,
            top_k=self.k,
            use_loss_free=args.use_loss_free,
            atc_gate=atc_gate
        )

        self.expert_output_dim = args.moe_inter_dim[-1] if args.moe_inter_dim else gate_input_dim

        self.experts = nn.ModuleList()
        num_mol_experts, num_txt_experts, num_graph_experts = self.args.num_experts_list
        
        self.mol_expert_boundary = num_mol_experts
        self.txt_expert_boundary = num_mol_experts + num_txt_experts
        
        for _ in range(num_mol_experts):
            self.experts.append(MLPExpert(
                input_dim=single_feature_dim * 2, inter_dims=args.moe_inter_dim, output_dim=self.expert_output_dim))
        for _ in range(num_txt_experts):
            self.experts.append(MLPExpert(
                input_dim=single_feature_dim * 2, inter_dims=args.moe_inter_dim, output_dim=self.expert_output_dim))
        for _ in range(num_graph_experts):
            self.experts.append(GNNExpert(
                gnn_model=gnn_model, output_dim=self.expert_output_dim))

        self.shared_expert = None
        if args.shared_expert_type != 'none':
            print(f"Initializing shared expert of type: {args.shared_expert_type}")
            self.shared_factor = args.shared_factor
            if args.shared_expert_type == 'mol':
                self.shared_expert = MLPExpert(
                    input_dim=single_feature_dim * 2, inter_dims=args.moe_inter_dim, output_dim=self.expert_output_dim)
            elif args.shared_expert_type == 'txt':
                self.shared_expert = MLPExpert(
                    input_dim=single_feature_dim * 2, inter_dims=args.moe_inter_dim, output_dim=self.expert_output_dim)
            elif args.shared_expert_type == 'graph':
                self.shared_expert = GNNExpert(
                    gnn_model=gnn_model, output_dim=self.expert_output_dim)

    def _get_feature_for_drug_batch(self, drug_indices: torch.Tensor, feature_type: str) -> torch.Tensor:
        if feature_type == 'molecule':
            return self.all_mol_features[drug_indices]
        elif feature_type == 'text':
            return self.all_txt_features[drug_indices]
        else:
            raise ValueError(f"Unknown feature type: {feature_type}")

    def forward(self, drug_pairs: torch.Tensor, kg: torch.Tensor):
        batch_size = drug_pairs.size(0)
        drug1_indices, drug2_indices = drug_pairs[:, 0], drug_pairs[:, 1]

        mol_d1 = self._get_feature_for_drug_batch(drug1_indices, 'molecule')
        mol_d2 = self._get_feature_for_drug_batch(drug2_indices, 'molecule')
        txt_d1 = self._get_feature_for_drug_batch(drug1_indices, 'text')
        txt_d2 = self._get_feature_for_drug_batch(drug2_indices, 'text')

        gate_input = torch.cat([mol_d1, mol_d2, txt_d1, txt_d2], dim=1)
        mol_pair_features = torch.cat([mol_d1, mol_d2], dim=1)
        txt_pair_features = torch.cat([txt_d1, txt_d2], dim=1)

        _, routing_weights, top_indices, balance_info = self.gate(gate_input, drug_pairs)

        final_routed_output = torch.zeros(batch_size, self.expert_output_dim, device=drug_pairs.device)
        flat_top_indices = top_indices.flatten()
        batch_idx = torch.arange(batch_size, device=drug_pairs.device).repeat_interleave(self.k)
        
        for i, expert in enumerate(self.experts):
            mask = (flat_top_indices == i)
            if not mask.any(): continue
            
            if i < self.mol_expert_boundary:
                expert_input = mol_pair_features[batch_idx[mask]]
                expert_output = expert(expert_input)
            elif i < self.txt_expert_boundary:
                expert_input = txt_pair_features[batch_idx[mask]]
                expert_output = expert(expert_input)
            else:
                expert_input = drug_pairs[batch_idx[mask]]
                expert_output = expert(expert_input, kg)

            weighted_output = expert_output * routing_weights.flatten()[mask].unsqueeze(1)
            final_routed_output.index_add_(0, batch_idx[mask], weighted_output.to(final_routed_output.dtype))

        final_output = final_routed_output
        if self.shared_expert is not None:
            if self.args.shared_expert_type == 'mol':
                shared_output = self.shared_expert(mol_pair_features)
            elif self.args.shared_expert_type == 'txt':
                shared_output = self.shared_expert(txt_pair_features)
            elif self.args.shared_expert_type == 'graph':
                shared_output = self.shared_expert(drug_pairs, kg)
            else:
                shared_output = 0

            final_output = final_output * self.shared_factor + shared_output

        return final_output, top_indices, routing_weights, balance_info

    def update_bias(self):
        self.gate.update_bias()

class MoE_DDI(nn.Module):
    def __init__(self, args, gnn_model, drug_info, kgs):
        super().__init__()
        self.args = args

        if args.use_atc_gate:
            atc_gate = ATCGate(
                num_experts=args.model_args.total_experts,
                id2atc_path='id2atc.json',
            )
        else:
            atc_gate = None

        self.moe = MoE(args.model_args, gnn_model, drug_info, atc_gate)
        
        self.classifier = nn.Sequential(
            nn.Linear(self.moe.expert_output_dim, args.classifier_hidden_dim),
            nn.ReLU(),
            nn.Dropout(args.classifier_dropout),
            nn.Linear(args.classifier_hidden_dim, args.eval_rel)
        )

        self.register_buffer('KG', kgs['train'])
        self.register_buffer('vKG', kgs['valid'])
        self.register_buffer('tKG', kgs['test'])

    def forward(self, drug_pairs: torch.Tensor) -> torch.Tensor:
        if self.training:
            kg = self.KG
        elif hasattr(self, 'validating') and self.validating:
            kg = self.vKG
        else:
            kg = self.tKG

        x, indices, weights, balance = self.moe(drug_pairs, kg)

        logits = self.classifier(x)
        
        return logits, indices, weights, balance