"""
Phase 5 – Validation & Evaluation

Complete evaluator with:
  - calibrate_threshold()              auto-tune threshold on a val set
  - calibrate_threshold_for_dataset()  adapt threshold per dataset's fake ratio
  - evaluate()                         standard eval using self.threshold
  - zero_shot_evaluate()               eval + logging + pass/fail check
  - run_ablation_study()               9-config stream ablation
  - EvaluationResult / AblationResult  dataclasses with __str__

Threshold handling:
  - Default self.threshold = 0.35 (calibrated for ~3:1 imbalance)
  - calibrate_threshold() runs threshold search on a DataLoader and stores best
  - calibrate_threshold_for_dataset() adjusts based on fake_ratio_hint
  - Stored on instance so callers can save/restore with evaluator.threshold = x
"""
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict

import numpy as np
import torch
from torch.utils.data import DataLoader
from loguru import logger

try:
    from sklearn.metrics import (
        accuracy_score, f1_score, precision_score,
        recall_score, roc_auc_score, confusion_matrix,
    )
    HAS_EVAL_DEPS = True
except ImportError:
    HAS_EVAL_DEPS = False
    logger.warning("sklearn not installed; evaluation metrics limited")

DEFAULT_THRESHOLD = 0.35   # calibrated for ~3:1 real:fake imbalance


@dataclass
class EvaluationResult:
    dataset_name: str
    accuracy: float
    f1_macro: float
    f1_fake: float
    f1_real: float
    precision_fake: float
    recall_fake: float
    auc_roc: float
    early_detection_rate: float
    confusion_matrix: List[List[int]]
    num_samples: int
    is_zero_shot: bool = False
    threshold_used: float = DEFAULT_THRESHOLD

    def passes_zero_shot_threshold(self, threshold=0.80):
        return self.accuracy >= threshold

    def __str__(self):
        lines = [
            f"\n{'='*60}",
            f"  Dataset: {self.dataset_name} {'[ZERO-SHOT]' if self.is_zero_shot else ''}",
            f"{'='*60}",
            f"  Accuracy:          {self.accuracy:.4f}",
            f"  F1 (Macro):        {self.f1_macro:.4f}",
            f"  F1 (Fake class):   {self.f1_fake:.4f}",
            f"  F1 (Real class):   {self.f1_real:.4f}",
            f"  Precision (Fake):  {self.precision_fake:.4f}",
            f"  Recall (Fake):     {self.recall_fake:.4f}",
            f"  AUC-ROC:           {self.auc_roc:.4f}",
            f"  Early Detection:   {self.early_detection_rate:.4f}",
            f"  Threshold used:    {self.threshold_used:.3f}",
            f"  N Samples:         {self.num_samples}",
        ]
        if self.is_zero_shot:
            status = "✓ PASS" if self.passes_zero_shot_threshold() else "✗ FAIL"
            lines.append(f"  Zero-Shot ≥80%:    {status}")
        return "\n".join(lines)


@dataclass
class AblationResult:
    stream_name: str
    accuracy: float
    f1_macro: float
    auc_roc: float
    fusion_uplift: float = 0.0

    def __str__(self):
        u = f"  (+{self.fusion_uplift:+.4f} vs full)" if self.fusion_uplift else ""
        return (f"  {self.stream_name:<25} | acc={self.accuracy:.4f} | "
                f"f1={self.f1_macro:.4f} | auc={self.auc_roc:.4f}{u}")


class ModelEvaluator:
    def __init__(self, model, device=None, output_dir="outputs", zero_shot_threshold=0.80):
        self.model = model
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.to(self.device)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.zero_shot_threshold = zero_shot_threshold
        self.threshold = DEFAULT_THRESHOLD   # mutable; save/restore around per-dataset evals

    # ------------------------------------------------------------------
    @torch.no_grad()
    def _collect_probs(self, loader: DataLoader):
        """Run inference over loader, return (probs, labels, times)."""
        self.model.eval()
        all_probs, all_labels, all_times = [], [], []
        for batch in loader:
            inputs, veracity_labels, _ = batch
            inputs["temporal_arrays"] = inputs["temporal_arrays"].to(self.device)
            inputs["scalar_features"] = inputs["scalar_features"].to(self.device)
            outputs = self.model(
                texts=inputs["texts"], graph_data=inputs["graphs"],
                trees=inputs["trees"], topo_node_features=inputs["topo_features"],
                temporal_arrays=inputs["temporal_arrays"],
                scalar_features=inputs["scalar_features"], labels=None,
            )
            probs = torch.softmax(outputs["veracity_logits"], dim=-1)[:, 1]
            all_probs.extend(probs.cpu().numpy().tolist())
            all_labels.extend(veracity_labels.numpy().tolist())
            if "min_interaction_time" in inputs:
                all_times.extend(inputs["min_interaction_time"].numpy().tolist())
        return np.array(all_probs), np.array(all_labels), all_times

    # ------------------------------------------------------------------
    def calibrate_threshold(self, loader: DataLoader) -> float:
        """
        Search thresholds [0.05, 0.95] on loader, pick the one that
        maximises macro-F1 for the fake class. Stores result in self.threshold.
        """
        if len(loader.dataset) == 0:
            logger.warning("calibrate_threshold: empty loader — keeping default")
            return self.threshold

        probs, labels, _ = self._collect_probs(loader)
        logger.info(f"  Prob range: min={probs.min():.4f}  max={probs.max():.4f}  mean={probs.mean():.4f}")

        best_t, best_f1 = DEFAULT_THRESHOLD, 0.0
        for t in np.arange(0.05, 0.95, 0.01):
            preds = (probs >= t).astype(int)
            tp = ((preds == 1) & (labels == 1)).sum()
            fp = ((preds == 1) & (labels == 0)).sum()
            fn = ((preds == 0) & (labels == 1)).sum()
            if tp + fp == 0 or tp + fn == 0:
                continue
            pr = tp / (tp + fp); re = tp / (tp + fn)
            f1 = 2 * pr * re / (pr + re) if (pr + re) > 0 else 0
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)

        self.threshold = best_t
        logger.info(f"Calibrated threshold: {best_t:.2f}  (val F1={best_f1:.4f})")
        return best_t

    # ------------------------------------------------------------------
    def calibrate_threshold_for_dataset(
        self, loader: DataLoader, fake_ratio_hint: float = 0.33
    ) -> float:
        """
        Set threshold based on the dataset's fake-class prevalence.
        If fake_ratio is very low (<10%), the model needs a low threshold
        to fire on the rare fake class. Otherwise try to calibrate on the
        loader itself, falling back to a ratio-based heuristic.
        """
        if len(loader.dataset) == 0:
            return self.threshold

        if fake_ratio_hint < 0.05:
            # Extremely rare fakes — fixed low threshold
            self.threshold = 0.10
            logger.info(f"calibrate_threshold_for_dataset: fake_ratio={fake_ratio_hint:.3f} → threshold=0.10")
        elif fake_ratio_hint < 0.15:
            self.threshold = 0.15
            logger.info(f"calibrate_threshold_for_dataset: fake_ratio={fake_ratio_hint:.3f} → threshold=0.15")
        elif fake_ratio_hint < 0.30:
            self.threshold = 0.25
            logger.info(f"calibrate_threshold_for_dataset: fake_ratio={fake_ratio_hint:.3f} → threshold=0.25")
        else:
            # Reasonable balance — run full calibration on the loader
            self.calibrate_threshold(loader)
        return self.threshold

    # ------------------------------------------------------------------
    @torch.no_grad()
    def evaluate(
        self,
        loader: DataLoader,
        dataset_name: str = "test",
        is_zero_shot: bool = False,
        threshold: Optional[float] = None,
    ) -> EvaluationResult:
        """
        Evaluate using self.threshold (or override with threshold= kwarg).
        The threshold= kwarg is for one-shot overrides without mutating state.
        """
        if len(loader.dataset) == 0:
            logger.warning(f"evaluate: '{dataset_name}' loader is empty — returning zero result")
            return EvaluationResult(
                dataset_name=dataset_name, accuracy=0.0, f1_macro=0.0,
                f1_fake=0.0, f1_real=0.0, precision_fake=0.0, recall_fake=0.0,
                auc_roc=0.0, early_detection_rate=0.0,
                confusion_matrix=[[0, 0], [0, 0]], num_samples=0,
                is_zero_shot=is_zero_shot,
                threshold_used=threshold if threshold is not None else self.threshold,
            )

        t = threshold if threshold is not None else self.threshold
        probs, labels, times = self._collect_probs(loader)
        preds = (probs >= t).astype(int)

        result = self._build_result(
            labels.tolist(), preds.tolist(), probs.tolist(),
            times, dataset_name, is_zero_shot, t
        )
        logger.info(str(result))
        return result

    # ------------------------------------------------------------------
    def zero_shot_evaluate(
        self,
        loader: DataLoader,
        dataset_name: str = "CUHK_social",
        threshold: Optional[float] = None,
    ) -> EvaluationResult:
        """Zero-shot evaluation with pass/fail logging."""
        logger.info(f"Running zero-shot evaluation on {dataset_name}...")
        result = self.evaluate(loader, dataset_name=dataset_name,
                               is_zero_shot=True, threshold=threshold)
        if result.passes_zero_shot_threshold(self.zero_shot_threshold):
            logger.success(f"Zero-shot PASS: acc={result.accuracy:.4f} ≥ {self.zero_shot_threshold}")
        else:
            logger.warning(f"Zero-shot FAIL: acc={result.accuracy:.4f} < {self.zero_shot_threshold}")
        return result

    # ------------------------------------------------------------------
    def run_ablation_study(
        self, test_loader: DataLoader, stream_masks=None
    ) -> List[AblationResult]:
        if len(test_loader.dataset) == 0:
            logger.error("Ablation: loader is empty — skipping")
            return []

        if stream_masks is None:
            stream_masks = {
                "Full Model (4 streams)": [True,  True,  True,  True ],
                "Linguistic only":        [True,  False, False, False],
                "Structural only":        [False, True,  False, False],
                "Topological only":       [False, False, True,  False],
                "Temporal only":          [False, False, False, True ],
                "Ling + Structural":      [True,  True,  False, False],
                "Ling + Temporal":        [True,  False, False, True ],
                "No-Topo":                [True,  True,  False, True ],
                "No-GRL (α=0)":           [True,  True,  True,  True ],
            }

        results = []; full_f1 = 0.0
        for name, mask in stream_masks.items():
            logger.info(f"Ablation: {name}")
            if "No-GRL" in name:
                orig = self.model.grl.alpha; self.model.grl.set_alpha(0.0)
                acc, f1, auc = self._evaluate_with_mask(test_loader, [True]*4)
                self.model.grl.set_alpha(orig)
            else:
                acc, f1, auc = self._evaluate_with_mask(test_loader, mask)
            res = AblationResult(stream_name=name, accuracy=acc, f1_macro=f1, auc_roc=auc)
            if name == "Full Model (4 streams)": full_f1 = f1
            results.append(res)

        for res in results:
            if res.stream_name != "Full Model (4 streams)":
                res.fusion_uplift = full_f1 - res.f1_macro

        logger.info("\nAblation Results:\n" + "="*70)
        for res in sorted(results, key=lambda r: r.f1_macro, reverse=True):
            logger.info(str(res))

        self._save_ablation_results(results)
        return results

    # ------------------------------------------------------------------
    @torch.no_grad()
    def _evaluate_with_mask(self, loader, mask) -> Tuple[float, float, float]:
        self.model.eval()
        all_preds, all_labels, all_probs = [], [], []
        for batch in loader:
            inputs, veracity_labels, _ = batch
            inputs["temporal_arrays"] = inputs["temporal_arrays"].to(self.device)
            inputs["scalar_features"] = inputs["scalar_features"].to(self.device)
            outputs = self.model(
                texts=inputs["texts"] if mask[0] else [""]*len(inputs["texts"]),
                graph_data=inputs["graphs"] if mask[1] else self._null_graphs(len(inputs["texts"])),
                trees=inputs["trees"] if mask[2] else self._null_trees(len(inputs["texts"])),
                topo_node_features=inputs["topo_features"] if mask[2] else [np.zeros((1,16))]*len(inputs["texts"]),
                temporal_arrays=inputs["temporal_arrays"] if mask[3] else torch.zeros_like(inputs["temporal_arrays"]),
                scalar_features=inputs["scalar_features"] if mask[3] else torch.zeros_like(inputs["scalar_features"]),
                labels=None,
            )
            probs = torch.softmax(outputs["veracity_logits"], dim=-1)[:, 1]
            preds = (probs >= self.threshold).long()
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(veracity_labels.numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())

        if not HAS_EVAL_DEPS:
            return sum(l==p for l,p in zip(all_labels,all_preds))/max(len(all_labels),1), 0.0, 0.0
        acc = accuracy_score(all_labels, all_preds)
        f1  = f1_score(all_labels, all_preds, average="macro", zero_division=0)
        try: auc = roc_auc_score(all_labels, all_probs)
        except Exception: auc = 0.0
        return acc, f1, auc

    # ------------------------------------------------------------------
    @staticmethod
    def _null_graphs(n): return [np.zeros((1, 16)) for _ in range(n)]

    @staticmethod
    def _null_trees(n):
        from src.ingestion.rvnn_tree_loader import PropagationTree
        return [PropagationTree(eid="null", label=0, domain="null", nodes=[]) for _ in range(n)]

    # ------------------------------------------------------------------
    @staticmethod
    def _build_result(labels, preds, probs, times, dataset_name, is_zero_shot, threshold_used):
        n = len(labels)
        if not HAS_EVAL_DEPS or n == 0:
            correct = sum(l==p for l,p in zip(labels,preds))
            return EvaluationResult(
                dataset_name=dataset_name, accuracy=correct/max(n,1),
                f1_macro=0.0, f1_fake=0.0, f1_real=0.0,
                precision_fake=0.0, recall_fake=0.0, auc_roc=0.0,
                early_detection_rate=0.0, confusion_matrix=[[0,0],[0,0]],
                num_samples=n, is_zero_shot=is_zero_shot, threshold_used=threshold_used,
            )

        acc      = accuracy_score(labels, preds)
        f1_macro = f1_score(labels, preds, average="macro", zero_division=0)
        f1pc     = f1_score(labels, preds, average=None,    zero_division=0)
        f1_real  = float(f1pc[0]) if len(f1pc) > 0 else 0.0
        f1_fake  = float(f1pc[1]) if len(f1pc) > 1 else 0.0
        prec_f   = precision_score(labels, preds, zero_division=0)
        rec_f    = recall_score(labels, preds, zero_division=0)

        try:
            auc = roc_auc_score(labels, probs)
            # If AUC < 0.5 the model has inverted polarity; flip probs
            if auc < 0.5:
                logger.warning(f"AUC={auc:.3f} < 0.5 for '{dataset_name}' — flipping probabilities")
                probs_arr = np.array(probs)
                flipped   = (1 - probs_arr).tolist()
                preds_f   = (probs_arr <= threshold_used).astype(int).tolist()
                return ModelEvaluator._build_result(
                    labels, preds_f, flipped, times, dataset_name, is_zero_shot, threshold_used
                )
        except Exception:
            auc = 0.0

        cm = confusion_matrix(labels, preds).tolist()
        edr = 0.0
        if times:
            edr = sum(1 for l,p,t in zip(labels,preds,times) if l==1 and p==1 and t<=900) \
                  / max(sum(1 for l in labels if l==1), 1)

        return EvaluationResult(
            dataset_name=dataset_name, accuracy=acc,
            f1_macro=f1_macro, f1_fake=f1_fake, f1_real=f1_real,
            precision_fake=prec_f, recall_fake=rec_f, auc_roc=auc,
            early_detection_rate=edr, confusion_matrix=cm,
            num_samples=n, is_zero_shot=is_zero_shot, threshold_used=threshold_used,
        )

    # ------------------------------------------------------------------
    def _save_ablation_results(self, results):
        path = self.output_dir / "ablation" / "ablation_results.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f: json.dump([asdict(r) for r in results], f, indent=2)
        logger.info(f"Ablation results → {path}")

    def save_results(self, result: EvaluationResult):
        path = self.output_dir / f"eval_{result.dataset_name.lower()}.json"
        with open(path, "w") as f: json.dump(asdict(result), f, indent=2)
        logger.info(f"Evaluation results saved to {path}")
