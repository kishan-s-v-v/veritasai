"""Phase 1 – FakeNewsNet loader (ArticleSample has .domain attribute)."""
import csv, json, re
from dataclasses import dataclass, field
from typing import List, Optional, Dict
from pathlib import Path
from loguru import logger


@dataclass
class ArticleSample:
    article_id: str
    domain: str         # "politics" | "entertainment"
    label: int
    title: str
    url: str
    tweet_ids: List[str]
    text: Optional[str] = None
    source_credibility: float = 0.5
    sentiment_score: float = 0.0
    extra_meta: Dict = field(default_factory=dict)


class FakeNewsNetLoader:
    DATASETS = {
        "politifact": {"domain": "politics",      "fake": "politifact_fake.csv", "real": "politifact_real.csv"},
        "gossipcop":  {"domain": "entertainment",  "fake": "gossipcop_fake.csv",  "real": "gossipcop_real.csv"},
    }

    def __init__(self, dataset_dir: str):
        self.dataset_dir = Path(dataset_dir)
        if not self.dataset_dir.exists():
            raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    def load(self, dataset_names=None) -> List[ArticleSample]:
        if dataset_names is None:
            dataset_names = list(self.DATASETS.keys())
        samples: List[ArticleSample] = []
        for name in dataset_names:
            if name not in self.DATASETS:
                raise ValueError(f"Unknown dataset '{name}'")
            samples.extend(self._load_one(name))
        logger.info(f"FakeNewsNet: loaded {len(samples)} articles "
                    f"({sum(s.label for s in samples)} fake / {sum(1-s.label for s in samples)} real)")
        return samples

    def _load_one(self, name: str) -> List[ArticleSample]:
        meta = self.DATASETS[name]
        domain = meta["domain"]
        samples = []
        for split, label in [("fake", 1), ("real", 0)]:
            csv_path = self.dataset_dir / meta[split]
            if not csv_path.exists():
                logger.warning(f"CSV not found: {csv_path}. Skipping.")
                continue
            with open(csv_path, newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    tids = [t.strip() for t in re.split(r"[\t,\s]+", row.get("tweet_ids", "")) if t.strip()]
                    s = ArticleSample(article_id=row["id"], domain=domain, label=label,
                                      title=row.get("title", ""), url=row.get("news_url", ""),
                                      tweet_ids=tids)
                    s.text = self._load_cached_text(name, split, row["id"])
                    samples.append(s)
        logger.info(f"  [{name}] {len(samples)} articles loaded.")
        return samples

    def _load_cached_text(self, dataset, split, article_id) -> Optional[str]:
        base = self.dataset_dir / dataset / split / article_id
        for fname in ["news content.json", "news_content.json"]:
            p = base / fname
            if p.exists():
                try:
                    d = json.loads(p.read_text(encoding="utf-8"))
                    return d.get("text", d.get("body", ""))
                except Exception:
                    pass
        return None
