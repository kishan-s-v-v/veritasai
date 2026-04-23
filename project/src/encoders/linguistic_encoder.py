"""Phase 2 – Stream 1: Linguistic Encoder (RoBERTa)."""
import torch, torch.nn as nn, re, math
from typing import List, Optional, Dict
from loguru import logger

try:
    from transformers import AutoTokenizer, AutoModel; HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False
    logger.warning("transformers not installed; LinguisticEncoder will use random features")

ABSOLUTIST_WORDS = {"always","never","all","none","every","no one","everyone","impossible",
                    "certain","definitely","absolutely","completely","totally","undeniable","proven","fact","truth"}
HYPERBOLE_PATTERNS = [r"\b(breaking|urgent|shocking|explosive|bombshell|unbelievable|incredible)\b",
                       r"!{2,}", r"\?{2,}", r"\b[A-Z]{4,}\b"]

def extract_stylistic_features(text: str) -> Dict[str, float]:
    if not text:
        return {k: 0.0 for k in ["absolutist_ratio","hyperbole_score","exclamation_density",
                                   "caps_ratio","avg_sentence_len","punctuation_density","question_density","num_sentences"]}
    words = text.lower().split(); total_words = max(len(words), 1)
    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
    num_sentences = max(len(sentences), 1)
    return {
        "absolutist_ratio":    sum(1 for w in words if w.strip(",.!?") in ABSOLUTIST_WORDS) / total_words,
        "hyperbole_score":     min(sum(len(re.findall(p, text, re.IGNORECASE)) for p in HYPERBOLE_PATTERNS) / 10.0, 1.0),
        "exclamation_density": text.count("!") / total_words,
        "caps_ratio":          sum(1 for w in text.split() if w.isupper() and len(w) > 3) / total_words,
        "avg_sentence_len":    (total_words / num_sentences) / 50.0,
        "punctuation_density": sum(1 for ch in text if ch in "!?.,;:\"'") / total_words,
        "question_density":    text.count("?") / total_words,
        "num_sentences":       math.log1p(num_sentences) / math.log1p(100),
    }

class LinguisticEncoder(nn.Module):
    def __init__(self, model_name="roberta-base", output_dim=256, frozen_layers=10,
                 dropout=0.2, max_length=512, device=None):
        super().__init__()
        self.output_dim = output_dim; self.max_length = max_length
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if HAS_TRANSFORMERS:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.roberta   = AutoModel.from_pretrained(model_name)
            self._freeze_layers(frozen_layers)
            bert_hidden = self.roberta.config.hidden_size
        else:
            self.tokenizer = self.roberta = None; bert_hidden = 768
        self.style_dim = 8
        self.projection = nn.Sequential(
            nn.LayerNorm(bert_hidden + self.style_dim),
            nn.Linear(bert_hidden + self.style_dim, 512), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(512, output_dim),
        )

    def _freeze_layers(self, num_frozen):
        if self.roberta is None: return
        for p in self.roberta.embeddings.parameters(): p.requires_grad = False
        for i, layer in enumerate(self.roberta.encoder.layer):
            if i < num_frozen:
                for p in layer.parameters(): p.requires_grad = False
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        logger.info(f"LinguisticEncoder: {trainable:,}/{total:,} params trainable ({num_frozen} layers frozen)")

    def encode_text(self, texts: List[str]) -> torch.Tensor:
        if not HAS_TRANSFORMERS or self.roberta is None:
            return torch.randn(len(texts), 768)
        # FIX: use actual model device (self.device is a stale string from __init__
        # and won't update when the model is moved to GPU via .to(device) later).
        current_device = next(self.roberta.parameters()).device
        inputs = self.tokenizer(texts, return_tensors="pt", padding=True,
                                truncation=True, max_length=self.max_length)
        inputs = {k: v.to(current_device) for k, v in inputs.items()}
        with torch.set_grad_enabled(self.training):
            outputs = self.roberta(**inputs)
        return outputs.last_hidden_state[:, 0, :]

    def forward(self, texts: List[str]) -> torch.Tensor:
        cls = self.encode_text(texts)
        style = torch.tensor([list(extract_stylistic_features(t).values()) for t in texts],
                              dtype=torch.float32, device=cls.device)
        return nn.functional.normalize(self.projection(torch.cat([cls, style], dim=-1)), p=2, dim=-1)

    def get_feature_names(self): return list(extract_stylistic_features("dummy").keys())
