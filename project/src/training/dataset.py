"""
Dataset — fixed and complete.

FIXES vs v6/v7:
  FIX 1: article.domain → getattr fallback to domain_name (FNNArticle compat)
  FIX 2: _create_synthetic_tree same fix + mixed star/chain topology
  FIX 3: _build_pyg_graph first-occurrence mid dedup + bounds check
  FIX 4: build_dataset_from_sources also loops tree_dict entries directly
         (enables CUHK zero-shot with split="test", train_ratio=0, val_ratio=0)
  FIX 5: convert_cuhk_trees adapter for notebook RvNNNode→src TreeNode
  FIX 6: build_cuhk_dataset standalone function bypasses import cache issues
  FIX 7: DOMAIN_TO_IDX healthcare=2 (num_domains=3, no OOB index)
"""
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Dict, List, Optional, Tuple
from loguru import logger

from src.ingestion.rvnn_tree_loader import PropagationTree, TreeNode
from src.ingestion.feature_enrichment import FeatureEnricher
from src.encoders.topological_encoder import extract_topological_features
from src.encoders.linguistic_encoder import extract_stylistic_features
from src.encoders.temporal_encoder import extract_temporal_signal, TemporalSignal

# FIX 7: healthcare→2 (same zero-shot slot as social), keeps num_domains=3 valid
DOMAIN_TO_IDX = {
    "politics": 0, "entertainment": 1, "social": 2,
    "healthcare": 2, "finance": 1, "education": 2,
}


class FakeNewsDataset(Dataset):
    def __init__(self, samples, enricher=None, num_bins=30, window_seconds=1800, max_nodes=128):
        self.samples = samples
        self.enricher = enricher or FeatureEnricher()
        self.num_bins = num_bins; self.window_seconds = window_seconds; self.max_nodes = max_nodes
        logger.info(f"FakeNewsDataset: {len(samples)} samples")
        n_fake = sum(1 for s in samples if s.get("label", 0) == 1)
        n_real = len(samples) - n_fake
        logger.info(f"  Fake: {n_fake}  |  Real: {n_real}  |  Ratio: {n_fake/max(n_real,1):.2f}")

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        veracity_label = int(sample.get("label", 0))
        domain_label = DOMAIN_TO_IDX.get(sample.get("domain", "politics"), 0)
        text = sample.get("text", "") or sample.get("title", "")
        title = sample.get("title", "")
        combined_text = f"{title} {text}".strip() if title != text else text
        ling_feats = np.array(list(extract_stylistic_features(combined_text).values()), dtype=np.float32)
        tree = sample.get("tree", self._empty_tree())
        node_features = sample.get("node_features", np.zeros((1, 16), dtype=np.float32))
        if node_features.shape[0] > self.max_nodes:
            node_features = node_features[:self.max_nodes]
            tree = self._truncate_tree(tree, self.max_nodes)
        topo_feats = extract_topological_features(tree)
        temporal_signal = extract_temporal_signal(tree, self.num_bins, self.window_seconds)
        graph = self._build_pyg_graph(tree, node_features)
        mean_node_feats = node_features.mean(axis=0) if node_features.shape[0] > 0 else np.zeros(16, dtype=np.float32)
        return {
            "texts": combined_text, "graphs": graph, "trees": tree,
            "topo_features": node_features,
            "temporal_arrays": torch.tensor(temporal_signal.as_array, dtype=torch.float32),
            "scalar_features": torch.tensor(temporal_signal.scalar_features, dtype=torch.float32),
            "linguistic_feats": ling_feats, "mean_node_feats": mean_node_feats,
            "topo_feats": topo_feats, "temporal_scalars": temporal_signal.scalar_features,
        }, veracity_label, domain_label

    @staticmethod
    def _empty_tree():
        return PropagationTree(eid="empty", label=0, domain="unknown", nodes=[])

    @staticmethod
    def _truncate_tree(tree, max_nodes):
        if not tree.nodes or len(tree.nodes) <= max_nodes: return tree
        kept = []
        if tree.root:
            queue, visited = [tree.root], set()
            while queue and len(kept) < max_nodes:
                node = queue.pop(0)
                if node.mid in visited: continue
                visited.add(node.mid); kept.append(node); queue.extend(node.children)
        else:
            kept = tree.nodes[:max_nodes]
        return PropagationTree(eid=tree.eid, label=tree.label, domain=tree.domain, nodes=kept, root=tree.root,
                               depth=tree.depth, width=tree.width, num_nodes=len(kept),
                               clustering_coeff=tree.clustering_coeff, depth_width_ratio=tree.depth_width_ratio)

    @staticmethod
    def _build_pyg_graph(tree, node_features):
        x = torch.tensor(node_features, dtype=torch.float32)
        num_nodes = x.shape[0]
        active_nodes = tree.nodes[:num_nodes]
        # FIX 3: first-occurrence dedup prevents phantom OOB indices
        mid_to_idx: dict = {}
        for i, node in enumerate(active_nodes):
            if node.mid not in mid_to_idx:
                mid_to_idx[node.mid] = i
        src, dst = [], []
        for i, node in enumerate(active_nodes):
            parent_idx = mid_to_idx.get(node.parent_mid)
            if parent_idx is not None and parent_idx != i and parent_idx < num_nodes:
                src += [parent_idx, i]; dst += [i, parent_idx]
        if src:
            edge_index = torch.tensor([src, dst], dtype=torch.long)
            valid = (edge_index[0] < num_nodes) & (edge_index[1] < num_nodes)
            edge_index = edge_index[:, valid]
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
        if edge_index.shape[1] == 0:
            idx = torch.arange(num_nodes); edge_index = torch.stack([idx, idx])
        try:
            from torch_geometric.data import Data
            return Data(x=x, edge_index=edge_index, num_nodes=num_nodes)
        except ImportError:
            return node_features


def collate_fn(batch):
    inputs_list, veracity_labels, domain_labels = zip(*batch)
    return {
        "texts":            [inp["texts"]           for inp in inputs_list],
        "graphs":           [inp["graphs"]           for inp in inputs_list],
        "trees":            [inp["trees"]            for inp in inputs_list],
        "topo_features":    [inp["topo_features"]    for inp in inputs_list],
        "temporal_arrays":  torch.stack([inp["temporal_arrays"]  for inp in inputs_list]),
        "scalar_features":  torch.stack([inp["scalar_features"]  for inp in inputs_list]),
        "linguistic_feats": [inp["linguistic_feats"] for inp in inputs_list],
        "mean_node_feats":  [inp["mean_node_feats"]  for inp in inputs_list],
        "topo_feats":       [inp["topo_feats"]       for inp in inputs_list],
        "temporal_scalars": [inp["temporal_scalars"] for inp in inputs_list],
    }, torch.tensor(list(veracity_labels), dtype=torch.long), torch.tensor(list(domain_labels), dtype=torch.long)


def _get_domain(article) -> str:
    """Support both ArticleSample (.domain) and FNNArticle (.domain_name)."""
    return getattr(article, "domain", None) or getattr(article, "domain_name", "entertainment")


def build_dataset_from_sources(
    fakenewsnet_samples, tree_dict: Dict, enricher: FeatureEnricher,
    split="train", train_ratio=0.80, val_ratio=0.20, seed=42,
    cuhk_feat_matrices: Optional[Dict] = None,
) -> FakeNewsDataset:
    """
    Build FakeNewsDataset from FNN articles and/or tree_dict entries.

    FIX 4: also iterates tree_dict directly for CUHK zero-shot
           (call with fakenewsnet_samples=[], train_ratio=0, val_ratio=0)
    FIX 1: uses _get_domain() helper to handle both FNNArticle and ArticleSample
    """
    random.seed(seed)
    feat_map = cuhk_feat_matrices or {}
    unified = []

    # Path 1: FNN articles
    matched_ids = set()
    for article in fakenewsnet_samples:
        matched_ids.add(article.article_id)
        tree = tree_dict.get(article.article_id) or _create_synthetic_tree(article)
        enricher.enrich_tree(tree)
        node_features = enricher.get_node_feature_matrix(tree)
        unified.append({"article_id": article.article_id, "label": article.label,
                         "domain": _get_domain(article), "text": article.text or "",
                         "title": article.title, "tree": tree, "node_features": node_features})

    # Path 2: tree_dict entries not matched to any FNN article (CUHK zero-shot)
    for eid, tree in tree_dict.items():
        if eid in matched_ids: continue
        if eid in feat_map:
            node_features = feat_map[eid]
        else:
            enricher.enrich_tree(tree)
            node_features = enricher.get_node_feature_matrix(tree)
        unified.append({"article_id": eid, "label": tree.label, "domain": tree.domain,
                         "text": "", "title": "", "tree": tree, "node_features": node_features})

    random.shuffle(unified)
    n = len(unified); n_train = int(n * train_ratio); n_val = int(n * val_ratio)
    splits = {"train": unified[:n_train], "val": unified[n_train:n_train+n_val], "test": unified[n_train+n_val:]}
    chosen = splits.get(split, unified)
    logger.info(f"Dataset split '{split}': {len(chosen)} samples")
    return FakeNewsDataset(chosen, enricher)


def build_cuhk_dataset(
    cuhk_trees: Dict,
    enricher: FeatureEnricher,
    cuhk_feat_matrices: Optional[Dict] = None,
    feat_matrix_fn=None,
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> "FakeNewsDataset":
    """
    Standalone CUHK zero-shot dataset builder.

    Accepts EITHER:
      - src TreeNode / PropagationTree (from RvNNTreeLoader or convert_cuhk_trees)
      - notebook RvNNNode / PropagationTree (auto-detected and converted)

    Detection: if the first tree's nodes have a 'node_idx' attribute they are
    notebook RvNNNode objects and need conversion before enrichment.

    Args:
        cuhk_trees:         tid → PropagationTree (either format)
        enricher:           FeatureEnricher instance
        cuhk_feat_matrices: optional pre-built eid → np.ndarray feature matrices
        feat_matrix_fn:     optional callable(nb_tree) → np.ndarray; used only
                            when auto-converting notebook trees without pre-built matrices
        max_samples:        optional cap on number of trees used (None = all)
        seed:               random seed for sampling when max_samples is set
    """
    if not cuhk_trees:
        logger.warning("build_cuhk_dataset: empty cuhk_trees dict")
        return FakeNewsDataset([], enricher)

    # ── Auto-detect notebook RvNNNode format ──────────────────────────
    _sample_tree = next(iter(cuhk_trees.values()))
    _is_notebook_format = (
        _sample_tree.nodes
        and hasattr(_sample_tree.nodes[0], "node_idx")
        and not hasattr(_sample_tree.nodes[0], "time_offset")
    )

    if _is_notebook_format:
        logger.info("build_cuhk_dataset: detected notebook RvNNNode format — auto-converting")
        cuhk_trees, cuhk_feat_matrices = convert_cuhk_trees(
            cuhk_trees, feat_matrix_fn=feat_matrix_fn
        )

    feat_map = cuhk_feat_matrices or {}

    # Optional sampling
    tree_items = list(cuhk_trees.items())
    if max_samples is not None and len(tree_items) > max_samples:
        import random as _random; _random.seed(seed)
        _random.shuffle(tree_items)
        tree_items = tree_items[:max_samples]

    samples = []
    for eid, tree in tree_items:
        if eid in feat_map:
            node_features = feat_map[eid]
        else:
            enricher.enrich_tree(tree)
            node_features = enricher.get_node_feature_matrix(tree)
        domain = tree.domain if isinstance(tree.domain, str) else "social"
        samples.append({
            "article_id": eid, "label": tree.label, "domain": domain,
            "text": "", "title": "", "tree": tree, "node_features": node_features,
        })

    logger.info(f"build_cuhk_dataset: {len(samples)} samples")
    return FakeNewsDataset(samples, enricher)


def convert_cuhk_trees(notebook_cuhk_trees: Dict, feat_matrix_fn=None) -> Tuple[Dict, Dict]:
    """
    Convert notebook RvNNNode/PropagationTree objects → src TreeNode/PropagationTree.

    The notebook's trees use node_idx/word_vec/parent_idx; src trees use mid/time_offset/parent_mid.
    Synthetic time_offset = node_idx * 60 seconds (ordering proxy).

    Args:
        notebook_cuhk_trees: tid → notebook PropagationTree
        feat_matrix_fn:       optional callable(nb_tree) → np.ndarray(N,16)
                              e.g. the notebook's build_feat_matrix from cell 23

    Returns:
        (src_trees, feat_matrices)
    """
    src_trees: Dict = {}
    feat_matrices: Dict = {}
    domain_map = {0: "politics", 1: "entertainment", 2: "social", 3: "healthcare"}

    for tid, nb_tree in notebook_cuhk_trees.items():
        nb_nodes = nb_tree.nodes
        # First-occurrence dedup on node_idx
        seen_idx: set = set()
        unique_nodes = []
        for nb_node in nb_nodes:
            if nb_node.node_idx not in seen_idx:
                seen_idx.add(nb_node.node_idx); unique_nodes.append(nb_node)

        src_nodes: List[TreeNode] = []
        for nb_node in unique_nodes:
            parent_mid = "None" if nb_node.parent_idx is None else str(nb_node.parent_idx)
            src_nodes.append(TreeNode(
                uid=str(nb_node.node_idx), mid=str(nb_node.node_idx),
                parent_uid=parent_mid, parent_mid=parent_mid,
                time_offset=float(nb_node.node_idx * 60), retweet_count=0,
            ))

        mid_to_src = {n.mid: n for n in src_nodes}
        src_root = None
        for src_node in src_nodes:
            if src_node.parent_mid == "None" or src_node.parent_mid == src_node.mid:
                src_root = src_node
            else:
                parent = mid_to_src.get(src_node.parent_mid)
                if parent: parent.children.append(src_node)
        if src_root is None and src_nodes: src_root = src_nodes[0]

        domain_idx = getattr(nb_tree, "domain", 2)
        domain = domain_map.get(domain_idx, "social") if isinstance(domain_idx, int) else str(domain_idx)

        src_tree = PropagationTree(eid=tid, label=nb_tree.label, domain=domain,
                                   nodes=src_nodes, root=src_root)
        src_tree.compute_topology()
        src_trees[tid] = src_tree

        if feat_matrix_fn is not None:
            try: feat_matrices[tid] = feat_matrix_fn(nb_tree)
            except Exception: pass

    logger.info(f"convert_cuhk_trees: {len(src_trees)} trees converted")
    return src_trees, feat_matrices


def _create_synthetic_tree(article) -> PropagationTree:
    """
    Mixed star+chain topology from article tweet_ids.
    FIX 2: uses _get_domain() and root.parent_mid='None'
    """
    domain = _get_domain(article)
    tweet_ids = (article.tweet_ids or [])[:64]
    if not tweet_ids:
        root = TreeNode(uid="u_0", mid=f"syn_{article.article_id}", parent_uid="None",
                        parent_mid="None", time_offset=0.0, retweet_count=0)
        tree = PropagationTree(eid=article.article_id, label=article.label, domain=domain,
                               nodes=[root], root=root)
        tree.compute_topology(); return tree

    root_mid = tweet_ids[0]
    root = TreeNode(uid="u_0", mid=root_mid, parent_uid="None", parent_mid="None",
                    time_offset=0.0, retweet_count=max(10, len(tweet_ids)))
    nodes = [root]
    n_star = max(1, len(tweet_ids) // 4); prev_mid = root_mid

    for i, tid in enumerate(tweet_ids[1:], start=1):
        parent_mid = root_mid if i <= n_star else prev_mid
        time_off   = float(i * 60) if i <= n_star else float(i * 90)
        node = TreeNode(uid=f"u_{i}", mid=tid, parent_uid=f"u_{i-1}", parent_mid=parent_mid,
                        time_offset=time_off, retweet_count=max(0, 5 - i // 4))
        nodes.append(node); prev_mid = tid

    mid_to_node = {n.mid: n for n in nodes}
    for node in nodes[1:]:
        parent = mid_to_node.get(node.parent_mid)
        if parent: parent.children.append(node)

    tree = PropagationTree(eid=article.article_id, label=article.label, domain=domain,
                           nodes=nodes, root=root)
    tree.compute_topology(); return tree
