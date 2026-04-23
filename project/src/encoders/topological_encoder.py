"""Phase 2 – Stream 3: Topological Encoder (Tree-GRU)."""
import torch, torch.nn as nn, torch.nn.functional as F
from typing import List, Optional, Dict
import numpy as np
from loguru import logger
from src.ingestion.rvnn_tree_loader import PropagationTree, TreeNode


def extract_topological_features(tree: PropagationTree) -> np.ndarray:
    if not tree.nodes or tree.root is None:
        return np.zeros(10, dtype=np.float32)
    n = tree.num_nodes; depth = tree.depth; width = tree.width
    queue = [(tree.root, 0)]; level_nodes: Dict = {}
    while queue:
        node, d = queue.pop(0); level_nodes.setdefault(d, []).append(node)
        for child in node.children: queue.append((child, d + 1))
    branching = [len(node.children) for node in tree.nodes]
    avg_branching = np.mean(branching) if branching else 0.0
    leaf_ratio   = sum(1 for node in tree.nodes if len(node.children) == 0) / max(n, 1)
    root_degree  = len(tree.root.children) if tree.root else 0
    dw_ratio     = depth / max(width, 1)
    star_score   = root_degree / max(n - 1, 1)
    cascade_density = (n - 1) / max(n, 1)
    return np.array([
        min(depth / 20.0, 1.0), min(width / 100.0, 1.0), min(dw_ratio / 5.0, 1.0),
        np.log1p(n) / np.log1p(1000), tree.clustering_coeff,
        min(avg_branching / 10.0, 1.0), leaf_ratio, min(root_degree / 50.0, 1.0),
        cascade_density, star_score,
    ], dtype=np.float32)


class TreeGRUCell(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.gru_cell = nn.GRUCell(input_dim, hidden_dim)
        self.child_aggregator = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x, children_h):
        if children_h:
            agg = torch.tanh(self.child_aggregator(torch.stack(children_h, dim=0).mean(dim=0)))
        else:
            agg = torch.zeros(1, self.hidden_dim, device=x.device)
        h = self.gru_cell(x, agg)
        return h.unsqueeze(0) if h.dim() == 1 else h


class TopologicalEncoder(nn.Module):
    def __init__(self, node_input_dim=16, hidden_dim=128, output_dim=256, dropout=0.2):
        super().__init__()
        self.hidden_dim = hidden_dim; self.output_dim = output_dim
        self.node_embed = nn.Sequential(nn.Linear(node_input_dim, hidden_dim), nn.ReLU())
        self.tree_gru   = TreeGRUCell(hidden_dim, hidden_dim)
        self.projection = nn.Sequential(nn.Linear(10 + hidden_dim, output_dim), nn.ReLU(), nn.Dropout(dropout))
        logger.info(f"TopologicalEncoder: {sum(p.numel() for p in self.parameters() if p.requires_grad):,} params")

    def _recursive_encode(self, node, node_idx_map, node_features, device):
        idx = node_idx_map.get(node.mid)
        if idx is None or idx >= node_features.shape[0]:
            return torch.zeros(1, self.hidden_dim, device=device)
        x = self.node_embed(node_features[idx].unsqueeze(0))
        children_h = [self._recursive_encode(c, node_idx_map, node_features, device) for c in node.children]
        return self.tree_gru(x, children_h)

    def encode_tree(self, tree, node_features, device):
        topo = torch.tensor(extract_topological_features(tree), dtype=torch.float32, device=device).unsqueeze(0)
        if tree.root is not None and len(tree.nodes) > 0:
            feat = torch.tensor(node_features, dtype=torch.float32, device=device)
            gru_h = self._recursive_encode(tree.root, {n.mid: i for i, n in enumerate(tree.nodes)}, feat, device)
        else:
            gru_h = torch.zeros(1, self.hidden_dim, device=device)
        return F.normalize(self.projection(torch.cat([topo, gru_h], dim=-1)), p=2, dim=-1)

    def forward(self, trees, node_features_list, device=None):
        if device is None: device = next(self.parameters()).device
        embeddings = [self.encode_tree(t, nf, device) for t, nf in zip(trees, node_features_list)]
        return torch.cat(embeddings, dim=0) if embeddings else torch.zeros(len(trees), self.output_dim, device=device)
