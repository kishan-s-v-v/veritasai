"""
Phase 1 – Structural Construction (RvNN Link)

FIX: _build_tree deduplicates on mid (first-occurrence wins) before wiring
edges, preventing phantom OOB indices when the same tweet id appears as both
root and reply across different records.
"""
import re
from dataclasses import dataclass, field
from collections import defaultdict
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from loguru import logger

LABEL_MAP = {"true": 0, "non-rumor": 0, "false": 1, "unverified": 1}
TEMPORAL_WINDOW_MINUTES = 30
TEMPORAL_WINDOW_SECONDS = TEMPORAL_WINDOW_MINUTES * 60


@dataclass
class TreeNode:
    uid: str
    mid: str
    parent_uid: str
    parent_mid: str
    time_offset: float
    retweet_count: int
    follower_count: int = 0
    verified: bool = False
    account_age_days: int = 0
    source_credibility: float = 0.5
    children: List["TreeNode"] = field(default_factory=list)

    @property
    def is_root(self) -> bool:
        return self.parent_mid in ("None", "null", "", self.mid)


@dataclass
class PropagationTree:
    eid: str
    label: int
    domain: str
    nodes: List[TreeNode]
    root: Optional[TreeNode] = None
    depth: int = 0
    width: int = 0
    num_nodes: int = 0
    clustering_coeff: float = 0.0
    depth_width_ratio: float = 0.0

    def compute_topology(self) -> None:
        if not self.root:
            return
        level_sizes = []
        queue = [(self.root, 0)]
        depth_map: Dict[str, int] = {}
        while queue:
            node, depth = queue.pop(0)
            depth_map[node.mid] = depth
            while len(level_sizes) <= depth:
                level_sizes.append(0)
            level_sizes[depth] += 1
            for child in node.children:
                queue.append((child, depth + 1))
        self.depth = len(level_sizes) - 1 if level_sizes else 0
        self.width = max(level_sizes) if level_sizes else 0
        self.num_nodes = len(self.nodes)
        self.depth_width_ratio = self.depth / self.width if self.width > 0 else 0.0
        n = self.num_nodes
        self.clustering_coeff = (n - 1) / max(n * (n - 1) / 2, 1)


class RvNNTreeLoader:
    def __init__(self, resource_dir: str, temporal_window_minutes: int = TEMPORAL_WINDOW_MINUTES):
        self.resource_dir = Path(resource_dir)
        self.temporal_window = temporal_window_minutes * 60

    def load(self, label_filename: str = "Twitter15_label_All.txt",
             tree_filename: str = "data.TD_RvNN.vol_5000.txt") -> Dict[str, "PropagationTree"]:
        labels = self._load_labels(self.resource_dir / label_filename)
        trees = self._load_trees(self.resource_dir / tree_filename, labels)
        trees = {eid: t for eid, t in trees.items() if eid in labels}
        n_fake = sum(1 for t in trees.values() if t.label == 1)
        n_real = sum(1 for t in trees.values() if t.label == 0)
        logger.info(f"RvNN [{label_filename}]: {len(trees)} trees ({n_fake} fake / {n_real} real)")
        return trees

    def _load_labels(self, path: Path) -> Dict[str, int]:
        labels: Dict[str, int] = {}
        if not path.exists():
            logger.warning(f"Label file not found: {path}")
            return labels
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                parts = line.strip().split("\t")
                if len(parts) < 2:
                    continue
                labels[parts[1].strip()] = LABEL_MAP.get(parts[0].lower().strip(), 1)
        return labels

    def _load_trees(self, path: Path, labels: Dict[str, int]) -> Dict[str, "PropagationTree"]:
        trees: Dict[str, "PropagationTree"] = {}
        raw_nodes: Dict[str, List["TreeNode"]] = defaultdict(list)
        if not path.exists():
            logger.warning(f"Tree file not found: {path}")
            return trees
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                node, eid = self._parse_line(line)
                if node is None or eid is None:
                    continue
                if node.time_offset <= self.temporal_window:
                    raw_nodes[eid].append(node)
        for eid, nodes in raw_nodes.items():
            tree = self._build_tree(eid, nodes, labels.get(eid, 1))
            tree.compute_topology()
            trees[eid] = tree
        return trees

    @staticmethod
    def _parse_line(line: str) -> Tuple[Optional["TreeNode"], Optional[str]]:
        parts = line.split("\t")
        try:
            if len(parts) == 2:
                eid, node_str = parts[0].strip(), parts[1].strip()
            elif len(parts) == 3:
                eid, node_str = parts[1].strip(), parts[2].strip()
            else:
                return None, None
            fields = node_str.split(":")
            if len(fields) < 6:
                return None, None
            uid, mid, p_uid, p_mid = fields[0], fields[1], fields[2], fields[3]
            time_offset = float(fields[4]) if fields[4] not in ("None", "") else 0.0
            rt_count = int(fields[5]) if fields[5].isdigit() else 0
            return TreeNode(uid=uid, mid=mid, parent_uid=p_uid, parent_mid=p_mid,
                            time_offset=time_offset, retweet_count=rt_count), eid
        except (ValueError, IndexError):
            return None, None

    @staticmethod
    def _build_tree(eid: str, nodes: List["TreeNode"], label: int) -> "PropagationTree":
        # FIX: first-occurrence deduplication prevents phantom OOB edge indices
        seen: set = set()
        deduped: List["TreeNode"] = []
        for node in nodes:
            if node.mid not in seen:
                seen.add(node.mid)
                deduped.append(node)

        mid_to_node: Dict[str, "TreeNode"] = {n.mid: n for n in deduped}
        root = None
        for node in deduped:
            if node.is_root:
                root = node
            else:
                parent = mid_to_node.get(node.parent_mid)
                if parent:
                    parent.children.append(node)
        if root is None and deduped:
            root = min(deduped, key=lambda n: n.time_offset)
        return PropagationTree(eid=eid, label=label, domain="social", nodes=deduped, root=root)
