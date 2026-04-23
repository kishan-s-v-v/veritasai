"""
Phase 2 – Stream 2: Structural Encoder (GraphSAGE)

FIX: build_graph_from_tree uses first-occurrence mid→idx map and hard bounds
check on every edge before appending. _sanitize_graph provides a second line
of defence inside forward() for graphs built outside this method.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional
import numpy as np
from loguru import logger

try:
    from torch_geometric.nn import SAGEConv, global_mean_pool, global_max_pool
    from torch_geometric.data import Data, Batch
    HAS_PYGEOMETRIC = True
except ImportError:
    HAS_PYGEOMETRIC = False
    logger.warning("torch_geometric not installed; GraphSAGE will use fallback MLP encoder")


class GraphSAGEEncoder(nn.Module):
    def __init__(self, input_dim=16, hidden_dims=None, output_dim=256, dropout=0.3, aggregator="mean"):
        super().__init__()
        if hidden_dims is None: hidden_dims = [128, 256]
        self.input_dim = input_dim; self.output_dim = output_dim; self.dropout = dropout
        if HAS_PYGEOMETRIC:
            self._build_sage_layers(input_dim, hidden_dims, output_dim, dropout)
        else:
            self._build_fallback_mlp(input_dim, hidden_dims, output_dim, dropout)
        logger.info(f"GraphSAGEEncoder: {sum(p.numel() for p in self.parameters() if p.requires_grad):,} params")

    def _build_sage_layers(self, input_dim, hidden_dims, output_dim, dropout):
        dims = [input_dim] + hidden_dims
        self.convs = nn.ModuleList([SAGEConv(dims[i], dims[i+1]) for i in range(len(dims)-1)])
        self.bns   = nn.ModuleList([nn.BatchNorm1d(d) for d in hidden_dims])
        self.projection = nn.Sequential(nn.Linear(2*hidden_dims[-1], output_dim), nn.ReLU(), nn.Dropout(dropout))
        self.dropout_layer = nn.Dropout(dropout)

    def _build_fallback_mlp(self, input_dim, hidden_dims, output_dim, dropout):
        dims = [input_dim] + hidden_dims + [output_dim]
        layers = []
        for i in range(len(dims)-1):
            layers += [nn.Linear(dims[i], dims[i+1]), nn.BatchNorm1d(dims[i+1]), nn.ReLU(), nn.Dropout(dropout)]
        self.fallback_mlp = nn.Sequential(*layers)

    def build_graph_from_tree(self, tree_nodes, node_features: np.ndarray) -> "Data":
        if not HAS_PYGEOMETRIC:
            return torch.tensor(node_features, dtype=torch.float32)
        x = torch.tensor(node_features, dtype=torch.float32)
        num_nodes = x.size(0)
        # FIX: first-occurrence deduplication prevents phantom high indices
        mid_to_idx: dict = {}
        for idx, node in enumerate(tree_nodes):
            if node.mid not in mid_to_idx:
                mid_to_idx[node.mid] = idx
        src, dst = [], []
        for idx, node in enumerate(tree_nodes):
            if idx >= num_nodes: continue
            parent_idx = mid_to_idx.get(node.parent_mid)
            if parent_idx is not None and parent_idx != idx and parent_idx < num_nodes:
                src.extend([parent_idx, idx]); dst.extend([idx, parent_idx])
        if src:
            edge_index = torch.tensor([src, dst], dtype=torch.long)
        else:
            edge_index = torch.stack([torch.arange(num_nodes), torch.arange(num_nodes)])
        return Data(x=x, edge_index=edge_index, num_nodes=num_nodes)

    def _sanitize_graph(self, g: "Data") -> "Data":
        n = g.x.size(0)
        if g.edge_index.numel() == 0: return g
        mask = (g.edge_index[0] < n) & (g.edge_index[1] < n)
        if mask.all(): return g
        n_dropped = int((~mask).sum())
        logger.warning(f"_sanitize_graph: dropped {n_dropped} OOB edges (graph has {n} nodes)")
        clean = g.edge_index[:, mask]
        if clean.shape[1] == 0:
            idx = torch.arange(n, device=g.x.device)
            clean = torch.stack([idx, idx])
        return Data(x=g.x, edge_index=clean, num_nodes=n)

    def forward_graph(self, data: "Data") -> torch.Tensor:
        model_device = next(self.parameters()).device
        data = self._sanitize_graph(data)
        x          = data.x.to(model_device)
        edge_index = data.edge_index.to(model_device)
        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, edge_index); x = bn(x); x = F.relu(x); x = self.dropout_layer(x)
        pooled = torch.cat([x.mean(dim=0, keepdim=True), x.max(dim=0).values.unsqueeze(0)], dim=-1)
        return F.normalize(self.projection(pooled), p=2, dim=-1)

    def forward_fallback(self, node_features: torch.Tensor) -> torch.Tensor:
        model_device = next(self.parameters()).device
        node_features = node_features.to(model_device)
        if node_features.dim() == 2 and node_features.shape[0] > 0:
            out = self.fallback_mlp(node_features).mean(dim=0, keepdim=True)
        else:
            out = torch.zeros(1, self.output_dim, device=model_device)
        return F.normalize(out, p=2, dim=-1)

    def forward(self, graphs_or_features) -> torch.Tensor:
        # Infer device from model weights — works correctly after .to(cuda)
        model_device = next(self.parameters()).device

        if not HAS_PYGEOMETRIC:
            results = []
            for feat in graphs_or_features:
                t = feat if isinstance(feat, torch.Tensor) else torch.tensor(feat, dtype=torch.float32)
                results.append(self.forward_fallback(t.to(model_device)))
            return torch.cat(results, dim=0)

        if isinstance(graphs_or_features, list):
            clean = [self._sanitize_graph(g) if hasattr(g, "edge_index") else g
                     for g in graphs_or_features]
            batch = Batch.from_data_list(clean)
            # FIX: graph Data objects are built on CPU in the dataset worker;
            # move all batch tensors to the model's device before SAGEConv.
            x          = batch.x.to(model_device)
            edge_index = batch.edge_index.to(model_device)
            batch_idx  = batch.batch.to(model_device)
            for conv, bn in zip(self.convs, self.bns):
                x = conv(x, edge_index); x = bn(x); x = F.relu(x); x = self.dropout_layer(x)
            pooled = torch.cat([global_mean_pool(x, batch_idx), global_max_pool(x, batch_idx)], dim=-1)
            return F.normalize(self.projection(pooled), p=2, dim=-1)

        return self.forward_graph(graphs_or_features)
