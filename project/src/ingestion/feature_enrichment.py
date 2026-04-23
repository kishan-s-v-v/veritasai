"""Phase 1 – Feature Enrichment."""
import math
from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np
from pathlib import Path
from loguru import logger

try:
    import pandas as pd; HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

from src.ingestion.rvnn_tree_loader import TreeNode, PropagationTree

KAGGLE_COLUMNS = ["user_id","follower_count","following_count","account_age_days",
                  "verified","source_credibility","sentiment_score","is_bot_score"]
HIGH_CRED = {"reuters.com","apnews.com","bbc.com","npr.org","nytimes.com","washingtonpost.com","theguardian.com"}
LOW_CRED  = {"infowars.com","breitbart.com","naturalnews.com","beforeitsnews.com","worldnewsdailyreport.com"}


@dataclass
class NodeFeatures:
    follower_count_log: float; following_count_log: float; follower_ratio: float
    account_age_norm: float; verified: float; bot_score: float
    source_credibility: float; sentiment_score: float; sentiment_magnitude: float
    retweet_count_log: float; time_offset_norm: float; is_early_sharer: float
    relative_speed: float; depth_norm: float; is_leaf: float; children_count_log: float

    def to_vector(self) -> List[float]:
        return [self.follower_count_log, self.following_count_log, self.follower_ratio,
                self.account_age_norm, self.verified, self.bot_score, self.source_credibility,
                self.sentiment_score, self.sentiment_magnitude, self.retweet_count_log,
                self.time_offset_norm, self.is_early_sharer, self.relative_speed,
                self.depth_norm, self.is_leaf, self.children_count_log]


class FeatureEnricher:
    def __init__(self, kaggle_csv: Optional[str] = None, url_credibility_map: Optional[Dict] = None):
        self.user_meta: Dict[str, Dict] = {}
        self.url_credibility = url_credibility_map or {}
        if kaggle_csv and Path(kaggle_csv).exists():
            self._load_kaggle_csv(kaggle_csv)
            logger.info(f"Loaded {len(self.user_meta)} user records from {kaggle_csv}")
        else:
            logger.info("No Kaggle CSV provided – using heuristic feature estimation")

    def _load_kaggle_csv(self, path: str) -> None:
        if not HAS_PANDAS: return
        df = pd.read_csv(path)
        for col in KAGGLE_COLUMNS:
            if col not in df.columns:
                df[col] = 0.5 if col == "source_credibility" else 0.0
        for _, row in df.iterrows():
            uid = str(row.get("user_id", ""))
            if uid: self.user_meta[uid] = row.to_dict()

    def enrich_tree(self, tree: PropagationTree) -> None:
        if not tree.nodes: return
        time_offsets = [n.time_offset for n in tree.nodes]
        mean_time = np.mean(time_offsets) if time_offsets else 1.0
        max_depth = tree.depth if tree.depth > 0 else 1
        depth_map = self._compute_depths(tree)
        for node in tree.nodes:
            meta = self.user_meta.get(node.uid, {})
            self._enrich_node(node, meta, mean_time, max_depth, depth_map)

    @staticmethod
    def _compute_depths(tree: PropagationTree) -> Dict[str, int]:
        if tree.root is None: return {}
        depths: Dict[str, int] = {}
        queue = [(tree.root, 0)]
        while queue:
            node, d = queue.pop(0)
            depths[node.mid] = d
            for child in node.children: queue.append((child, d + 1))
        return depths

    def _enrich_node(self, node, meta, mean_time, max_depth, depth_map) -> None:
        fc = float(meta.get("follower_count", self._estimate_followers()))
        node.follower_count = int(fc)
        node.verified = bool(meta.get("verified", False))
        node.account_age_days = int(meta.get("account_age_days", 365))
        node.source_credibility = float(meta.get("source_credibility", 0.5))

    def get_node_feature_matrix(self, tree: PropagationTree) -> np.ndarray:
        if not tree.nodes: return np.zeros((0, 16), dtype=np.float32)
        time_offsets = [n.time_offset for n in tree.nodes]
        mean_time = np.mean(time_offsets) if time_offsets else 1.0
        max_depth = tree.depth if tree.depth > 0 else 1
        depth_map = self._compute_depths(tree)
        rows = []
        for node in tree.nodes:
            meta = self.user_meta.get(node.uid, {})
            feat = self._node_to_features(node, meta, mean_time, max_depth, depth_map)
            rows.append(feat.to_vector())
        return np.array(rows, dtype=np.float32)

    def _node_to_features(self, node, meta, mean_time, max_depth, depth_map) -> NodeFeatures:
        fc = float(meta.get("follower_count", node.follower_count or 100))
        fg = float(meta.get("following_count", fc * 0.8 + 1))
        age = float(meta.get("account_age_days", node.account_age_days or 365))
        verified = float(meta.get("verified", float(node.verified)))
        bot_score = float(meta.get("is_bot_score", self._estimate_bot_score(node)))
        cred = float(meta.get("source_credibility", node.source_credibility))
        sent_raw = float(meta.get("sentiment_score", 0.0))
        depth = depth_map.get(node.mid, 0)
        return NodeFeatures(
            follower_count_log=math.log1p(fc) / math.log1p(1e6),
            following_count_log=math.log1p(fg) / math.log1p(1e6),
            follower_ratio=fc / (fg + 1.0),
            account_age_norm=min(age / 3650.0, 1.0),
            verified=verified, bot_score=bot_score, source_credibility=cred,
            sentiment_score=(sent_raw + 1.0) / 2.0, sentiment_magnitude=abs(sent_raw),
            retweet_count_log=math.log1p(node.retweet_count) / math.log1p(1000),
            time_offset_norm=min(node.time_offset / 1800.0, 1.0),
            is_early_sharer=1.0 if node.time_offset <= 300 else 0.0,
            relative_speed=node.time_offset / (mean_time + 1e-6),
            depth_norm=depth / max_depth, is_leaf=1.0 if len(node.children) == 0 else 0.0,
            children_count_log=math.log1p(len(node.children)) / math.log1p(50),
        )

    @staticmethod
    def _estimate_followers() -> float:
        return float(np.random.lognormal(mean=5.0, sigma=2.0))

    @staticmethod
    def _estimate_bot_score(node) -> float:
        age_factor = max(0.0, 1.0 - node.account_age_days / 365.0)
        follower_factor = min(node.follower_count / 10000.0, 1.0)
        return float(np.clip(0.3 * age_factor + 0.2 * follower_factor, 0.0, 1.0))

    def url_to_credibility(self, url: str) -> float:
        if not url: return 0.5
        url_lower = url.lower()
        if any(d in url_lower for d in HIGH_CRED): return 0.9
        if any(d in url_lower for d in LOW_CRED):  return 0.1
        for d, score in self.url_credibility.items():
            if d in url_lower: return score
        return 0.5
