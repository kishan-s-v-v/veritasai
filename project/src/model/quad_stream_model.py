"""Phase 3 & 4 – Full Quad-Stream Model with GRL, contrastive loss, attention fusion."""
import torch, torch.nn as nn, torch.nn.functional as F, math
from torch.autograd import Function
from typing import Dict, List, Optional, Tuple
from loguru import logger


class GradientReversalFunction(Function):
    @staticmethod
    def forward(ctx, x, alpha): ctx.alpha = alpha; return x.view_as(x)
    @staticmethod
    def backward(ctx, grad): return grad.neg() * ctx.alpha, None

class GradientReversalLayer(nn.Module):
    def __init__(self, alpha=1.0): super().__init__(); self.alpha = alpha
    def forward(self, x): return GradientReversalFunction.apply(x, self.alpha)
    def set_alpha(self, alpha): self.alpha = alpha

class DynamicAlphaScheduler:
    def __init__(self, alpha_max=1.0, warmup_epochs=5):
        self.alpha_max = alpha_max; self.warmup_epochs = warmup_epochs; self._current_alpha = 0.0
    def step(self, epoch, total_epochs):
        p = min(max(0.0, (epoch - self.warmup_epochs) / max(total_epochs - self.warmup_epochs, 1)), 1.0)
        self._current_alpha = float(self.alpha_max * (2.0 / (1.0 + math.exp(-10.0 * p)) - 1.0))
        return self._current_alpha
    @property
    def alpha(self): return self._current_alpha

class ContrastiveAlignmentLoss(nn.Module):
    def __init__(self, temperature=1.0): super().__init__(); self.temperature = temperature
    def forward(self, embeddings, labels):
        B = labels.shape[0]
        if B < 2 or len(embeddings) < 2: return torch.tensor(0.0, device=labels.device)
        total = torch.tensor(0.0, device=labels.device); n = 0
        for i in range(len(embeddings)):
            for j in range(i+1, len(embeddings)):
                zi = F.normalize(embeddings[i], p=2, dim=-1)
                zj = F.normalize(embeddings[j], p=2, dim=-1)
                sim = torch.mm(zi, zj.T) / self.temperature
                total += (-sim.diag() + torch.logsumexp(sim, dim=1)).mean(); n += 1
        return total / max(n, 1)

class AttentionFusion(nn.Module):
    def __init__(self, input_dim=256, hidden_dim=512, output_dim=2, dropout=0.3, num_streams=4):
        super().__init__()
        self.attention_scorer = nn.Sequential(nn.Linear(input_dim, 64), nn.Tanh(), nn.Linear(64, 1))
        self.classifier = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, output_dim))
    def forward(self, stream_embeddings):
        stacked = torch.stack(stream_embeddings, dim=1)
        weights = F.softmax(self.attention_scorer(stacked), dim=1)
        fused = (stacked * weights).sum(dim=1)
        return self.classifier(fused), fused, weights.squeeze(-1)

class QuadStreamFakeNewsDetector(nn.Module):
    def __init__(self, linguistic_encoder, structural_encoder, topological_encoder, temporal_encoder,
                 num_domains=3, domain_hidden_dim=256, stream_dim=256, fusion_hidden_dim=512,
                 num_classes=2, dropout=0.3, contrastive_temperature=1.0, grl_alpha_max=1.0, grl_warmup_epochs=5):
        super().__init__()
        self.linguistic = linguistic_encoder; self.structural = structural_encoder
        self.topological = topological_encoder; self.temporal = temporal_encoder
        self.fusion = AttentionFusion(stream_dim, fusion_hidden_dim, num_classes, dropout)
        self.grl = GradientReversalLayer(alpha=0.0)
        self.domain_classifier = nn.Sequential(
            nn.Linear(stream_dim, domain_hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(domain_hidden_dim, num_domains))
        self.contrastive_loss = ContrastiveAlignmentLoss(temperature=contrastive_temperature)
        self.alpha_scheduler = DynamicAlphaScheduler(grl_alpha_max, grl_warmup_epochs)
        logger.info("QuadStreamFakeNewsDetector initialized")
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logger.info(f"  Total: {total:,}  Trainable: {trainable:,}")

    def update_grl_alpha(self, epoch, total_epochs):
        alpha = self.alpha_scheduler.step(epoch, total_epochs); self.grl.set_alpha(alpha); return alpha

    def forward(self, texts, graph_data, trees, topo_node_features, temporal_arrays, scalar_features, labels=None):
        device = temporal_arrays.device
        ling_emb   = self.linguistic(texts)
        struct_emb = self.structural(graph_data)
        topo_emb   = self.topological(trees, topo_node_features, device)
        temp_emb   = self.temporal(temporal_arrays, scalar_features)
        stream_embs = [ling_emb, struct_emb, topo_emb, temp_emb]
        veracity_logits, fused, attn_weights = self.fusion(stream_embs)
        domain_logits = self.domain_classifier(self.grl(fused))
        c_loss = self.contrastive_loss(stream_embs, labels) if labels is not None and self.training else torch.tensor(0.0, device=device)
        return {"veracity_logits": veracity_logits, "domain_logits": domain_logits,
                "attention_weights": attn_weights, "contrastive_loss": c_loss,
                "stream_embeddings": stream_embs, "fused_embedding": fused}

class MultiTaskLoss(nn.Module):
    def __init__(self, pos_weight=3.0, lambda_veracity=1.0, lambda_domain=0.3, lambda_contrastive=0.2):
        super().__init__()
        self.lambda_v = lambda_veracity; self.lambda_d = lambda_domain
        self.lambda_c = lambda_contrastive; self.pos_weight_val = pos_weight

    def forward(self, outputs, veracity_labels, domain_labels):
        device = veracity_labels.device
        pw = torch.tensor([1.0, self.pos_weight_val], device=device)
        loss_v = F.cross_entropy(outputs["veracity_logits"], veracity_labels, weight=pw)
        loss_d = F.cross_entropy(outputs["domain_logits"], domain_labels)
        total = self.lambda_v * loss_v + self.lambda_d * loss_d + self.lambda_c * outputs["contrastive_loss"]
        return total, {"loss_total": total.item(), "loss_veracity": loss_v.item(),
                       "loss_domain": loss_d.item(), "loss_contrastive": outputs["contrastive_loss"].item()}
