"""
Optimized training loop.

FIXES vs v6/v7:
  FIX 1: Linear warmup + cosine decay scheduler (was CosineAnnealingWarmRestarts)
  FIX 2: scheduler.step() per optimizer step (was per epoch)
  FIX 3: _validate_epoch uses calibrated threshold=0.35 (not argmax)
         → prevents majority-class collapse under 3:1 class imbalance
  FIX 4: _save_checkpoint saves val_auc field
  FIX 5: atomic checkpoint write (tmp→rename) prevents corrupt files on disconnect
  FIX 6: mixed precision (torch.cuda.amp) with gradient accumulation
"""
import os, time, json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict

import torch, torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from loguru import logger

try:
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

try:
    from tqdm.auto import tqdm; HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

from src.model.quad_stream_model import QuadStreamFakeNewsDetector, MultiTaskLoss

# Decision threshold for fake class — calibrated for ~3:1 real:fake imbalance
DECISION_THRESHOLD = 0.35


@dataclass
class TrainingConfig:
    epochs: int = 50; batch_size: int = 32; learning_rate: float = 2e-5
    weight_decay: float = 1e-4; gradient_clip: float = 1.0
    early_stopping_patience: int = 8; warmup_steps: int = 200
    pos_weight: float = 3.0; loss_weight_veracity: float = 1.0
    loss_weight_domain: float = 0.3; loss_weight_contrastive: float = 0.2
    checkpoint_dir: str = "outputs/checkpoints"; log_interval: int = 50
    grad_accum_steps: int = 1; use_amp: bool = True


@dataclass
class EpochMetrics:
    epoch: int; train_loss: float; val_loss: float; val_accuracy: float
    val_f1_macro: float; val_precision: float; val_recall: float
    val_auc: float; grl_alpha: float; time_seconds: float; loss_breakdown: Dict = None

    def __str__(self):
        return (f"Epoch {self.epoch:3d} | train={self.train_loss:.4f} | val={self.val_loss:.4f} | "
                f"acc={self.val_accuracy:.4f} | f1={self.val_f1_macro:.4f} | "
                f"auc={self.val_auc:.4f} | α={self.grl_alpha:.4f}")


class EarlyStopping:
    def __init__(self, patience=8, min_delta=1e-4):
        self.patience = patience; self.min_delta = min_delta
        self.best_score = None; self.counter = 0
    def __call__(self, score):
        if self.best_score is None or score > self.best_score + self.min_delta:
            self.best_score = score; self.counter = 0
        else:
            self.counter += 1
        return self.counter >= self.patience


def _make_scheduler(optimizer, warmup_steps, total_steps):
    from torch.optim.lr_scheduler import LambdaLR
    def lr_lambda(step):
        if step < warmup_steps: return float(step) / max(warmup_steps, 1)
        p = float(step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return max(0.0, 0.5 * (1.0 + torch.cos(torch.tensor(3.14159 * p)).item()))
    return LambdaLR(optimizer, lr_lambda)


class QuadStreamTrainer:
    def __init__(self, model, config, device=None):
        self.model = model; self.config = config
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.to(self.device)
        self.optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                               lr=config.learning_rate, weight_decay=config.weight_decay)
        self.scheduler = None
        self.criterion = MultiTaskLoss(config.pos_weight, config.loss_weight_veracity,
                                       config.loss_weight_domain, config.loss_weight_contrastive)
        self.early_stopping = EarlyStopping(patience=config.early_stopping_patience)
        Path(config.checkpoint_dir).mkdir(parents=True, exist_ok=True)
        self.use_amp = config.use_amp and self.device.type == "cuda"
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)
        self.history: List[EpochMetrics] = []; self.best_val_f1 = 0.0; self.global_step = 0
        logger.info(f"Trainer device={self.device} amp={self.use_amp}")
        logger.info(f"  Epochs={config.epochs}  LR={config.learning_rate}  warmup={config.warmup_steps}")

    def fit(self, train_loader, val_loader, total_epochs=None):
        total_epochs = total_epochs or self.config.epochs
        steps_per_epoch = len(train_loader) // self.config.grad_accum_steps
        total_steps = total_epochs * steps_per_epoch
        self.scheduler = _make_scheduler(self.optimizer, self.config.warmup_steps, total_steps)

        for epoch in range(1, total_epochs + 1):
            t0 = time.time()
            train_loss, breakdown = self._train_epoch(train_loader, epoch, total_epochs)
            val_loss, val_metrics = self._validate_epoch(val_loader)
            elapsed = time.time() - t0
            metrics = EpochMetrics(epoch=epoch, train_loss=train_loss, val_loss=val_loss,
                                   val_accuracy=val_metrics.get("accuracy", 0.0),
                                   val_f1_macro=val_metrics.get("f1_macro", 0.0),
                                   val_precision=val_metrics.get("precision", 0.0),
                                   val_recall=val_metrics.get("recall", 0.0),
                                   val_auc=val_metrics.get("auc_roc", 0.0),
                                   grl_alpha=self.model.alpha_scheduler.alpha,
                                   time_seconds=elapsed, loss_breakdown=breakdown)
            self.history.append(metrics); logger.info(str(metrics))
            if metrics.val_f1_macro > self.best_val_f1:
                self.best_val_f1 = metrics.val_f1_macro; self._save_checkpoint(epoch, metrics)
            if self.early_stopping(metrics.val_f1_macro):
                logger.info(f"Early stopping at epoch {epoch}"); break

        logger.info(f"Done. Best val F1: {self.best_val_f1:.4f}")
        self._save_history(); return self.history

    def _train_epoch(self, loader, epoch, total_epochs):
        self.model.train()
        total_loss = 0.0; breakdown_accum: Dict = {}; n_batches = 0
        self.optimizer.zero_grad()
        it = (tqdm(enumerate(loader), total=len(loader), desc=f"Epoch {epoch}/{total_epochs}", leave=False)
              if HAS_TQDM else enumerate(loader))
        for batch_idx, batch in it:
            inputs, veracity_labels, domain_labels = batch
            veracity_labels = veracity_labels.to(self.device)
            domain_labels   = domain_labels.to(self.device)
            inputs["temporal_arrays"] = inputs["temporal_arrays"].to(self.device)
            inputs["scalar_features"] = inputs["scalar_features"].to(self.device)
            self.model.update_grl_alpha(epoch, total_epochs)
            with torch.cuda.amp.autocast(enabled=self.use_amp):
                outputs = self.model(texts=inputs["texts"], graph_data=inputs["graphs"],
                                     trees=inputs["trees"], topo_node_features=inputs["topo_features"],
                                     temporal_arrays=inputs["temporal_arrays"],
                                     scalar_features=inputs["scalar_features"], labels=veracity_labels)
                loss, breakdown = self.criterion(outputs, veracity_labels, domain_labels)
                loss = loss / self.config.grad_accum_steps
            self.scaler.scale(loss).backward()
            if (batch_idx + 1) % self.config.grad_accum_steps == 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip)
                self.scaler.step(self.optimizer); self.scaler.update(); self.optimizer.zero_grad()
                if self.scheduler: self.scheduler.step()
                self.global_step += 1
            total_loss += loss.item() * self.config.grad_accum_steps
            for k, v in breakdown.items(): breakdown_accum[k] = breakdown_accum.get(k, 0.0) + v
            n_batches += 1
            if HAS_TQDM and hasattr(it, "set_postfix"):
                it.set_postfix(loss=f"{loss.item()*self.config.grad_accum_steps:.4f}")
            elif batch_idx % self.config.log_interval == 0:
                logger.debug(f"  [Ep{epoch}] {batch_idx}/{len(loader)} loss={loss.item()*self.config.grad_accum_steps:.4f}")
        return total_loss / max(n_batches, 1), {k: v / max(n_batches, 1) for k, v in breakdown_accum.items()}

    @torch.no_grad()
    def _validate_epoch(self, loader):
        self.model.eval()
        total_loss = 0.0; all_preds, all_labels, all_probs = [], [], []; n_batches = 0
        for batch in loader:
            inputs, veracity_labels, domain_labels = batch
            veracity_labels = veracity_labels.to(self.device)
            domain_labels   = domain_labels.to(self.device)
            inputs["temporal_arrays"] = inputs["temporal_arrays"].to(self.device)
            inputs["scalar_features"] = inputs["scalar_features"].to(self.device)
            with torch.cuda.amp.autocast(enabled=self.use_amp):
                outputs = self.model(texts=inputs["texts"], graph_data=inputs["graphs"],
                                     trees=inputs["trees"], topo_node_features=inputs["topo_features"],
                                     temporal_arrays=inputs["temporal_arrays"],
                                     scalar_features=inputs["scalar_features"], labels=None)
                loss, _ = self.criterion(outputs, veracity_labels, domain_labels)
            total_loss += loss.item(); n_batches += 1
            probs = torch.softmax(outputs["veracity_logits"], dim=-1)[:, 1]
            # FIX 3: calibrated threshold prevents majority-class collapse
            preds = (probs >= DECISION_THRESHOLD).long()
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(veracity_labels.cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())
        return total_loss / max(n_batches, 1), self._compute_metrics(all_labels, all_preds, all_probs)

    @staticmethod
    def _compute_metrics(labels, preds, probs):
        if not HAS_SKLEARN:
            return {"accuracy": sum(l==p for l,p in zip(labels,preds)) / max(len(labels),1)}
        m = {"accuracy": accuracy_score(labels, preds),
             "f1_macro": f1_score(labels, preds, average="macro", zero_division=0),
             "precision": precision_score(labels, preds, zero_division=0),
             "recall": recall_score(labels, preds, zero_division=0)}
        try: m["auc_roc"] = roc_auc_score(labels, probs)
        except Exception: m["auc_roc"] = 0.0
        return m

    def _save_checkpoint(self, epoch, metrics):
        ckpt = {"epoch": epoch, "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "val_f1_macro": metrics.val_f1_macro, "val_accuracy": metrics.val_accuracy,
                "val_auc": metrics.val_auc}   # FIX 4: save val_auc
        path = Path(self.config.checkpoint_dir) / "best_model.pt"
        tmp = path.with_suffix(".tmp")
        torch.save(ckpt, tmp); tmp.replace(path)  # FIX 5: atomic write
        logger.info(f"  ✓ Checkpoint ep={epoch} f1={metrics.val_f1_macro:.4f} auc={metrics.val_auc:.4f} → {path}")

    def _save_history(self):
        path = Path(self.config.checkpoint_dir) / "training_history.json"
        with open(path, "w") as f: json.dump([asdict(m) for m in self.history], f, indent=2)
        logger.info(f"History → {path}")

    def load_best_checkpoint(self):
        path = Path(self.config.checkpoint_dir) / "best_model.pt"
        if not path.exists(): logger.warning("No checkpoint found."); return
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        logger.info(f"Loaded checkpoint ep={ckpt['epoch']} f1={ckpt['val_f1_macro']:.4f} "
                    f"auc={ckpt.get('val_auc', 0.0):.4f}")
