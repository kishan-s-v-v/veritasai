"""Phase 5 – SHAP Interpretability."""
import numpy as np, json
from pathlib import Path
from typing import Dict, List, Optional
from loguru import logger

try: import shap; HAS_SHAP = True
except ImportError: HAS_SHAP = False; logger.warning("shap not installed")

try:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt, matplotlib.patches as mpatches
    import seaborn as sns; HAS_PLOT = True
except ImportError: HAS_PLOT = False

import torch, torch.nn.functional as F

FEATURE_GROUPS = {
    "linguistic":  ["absolutist_ratio","hyperbole_score","exclamation_density","caps_ratio",
                    "avg_sentence_len","punctuation_density","question_density","num_sentences"],
    "structural":  ["follower_count_log","following_count_log","follower_ratio","account_age_norm",
                    "verified","bot_score","source_credibility","sentiment_score","sentiment_magnitude",
                    "retweet_count_log","time_offset_norm","is_early_sharer","relative_speed",
                    "depth_norm","is_leaf","children_count_log"],
    "topological": ["tree_depth","tree_width","depth_width_ratio","num_nodes","clustering_coeff",
                    "avg_branching","leaf_ratio","root_degree","cascade_density","star_score"],
    "temporal":    ["velocity_peak","acceleration_range","burstiness","time_to_peak","engagement_entropy","spike_ratio"],
}
ALL_FEATURE_NAMES = sum(FEATURE_GROUPS.values(), [])
GROUP_COLORS = {"linguistic":"#4C72B0","structural":"#DD8452","topological":"#55A868","temporal":"#C44E52"}
FEATURE_TO_GROUP  = {f: g for g, fs in FEATURE_GROUPS.items() for f in fs}
FEATURE_TO_COLOR  = {f: GROUP_COLORS[g] for g, fs in FEATURE_GROUPS.items() for f in fs}


class FeatureCollector:
    @staticmethod
    def collect(sample_batch: Dict) -> np.ndarray:
        B = len(sample_batch.get("texts", []))
        rows = []
        for i in range(B):
            ling   = sample_batch.get("linguistic_feats", [None]*B)[i]
            struct = sample_batch.get("mean_node_feats",  [None]*B)[i]
            topo   = sample_batch.get("topo_feats",       [None]*B)[i]
            temp   = sample_batch.get("temporal_scalars", [None]*B)[i]
            rows.append(np.concatenate([
                np.zeros(8,  dtype=np.float32) if ling   is None else np.array(ling,   dtype=np.float32),
                np.zeros(16, dtype=np.float32) if struct is None else np.array(struct, dtype=np.float32),
                np.zeros(10, dtype=np.float32) if topo   is None else np.array(topo,   dtype=np.float32),
                np.zeros(6,  dtype=np.float32) if temp   is None else np.array(temp,   dtype=np.float32),
            ]))
        return np.array(rows, dtype=np.float32)


class FakeNewsExplainer:
    def __init__(self, predict_fn, background_data, output_dir="outputs/shap", feature_names=None):
        self.predict_fn = predict_fn; self.background_data = background_data
        self.output_dir = Path(output_dir); self.output_dir.mkdir(parents=True, exist_ok=True)
        self.feature_names = feature_names or ALL_FEATURE_NAMES
        if HAS_SHAP:
            self.explainer = shap.KernelExplainer(predict_fn, shap.kmeans(background_data, min(50, len(background_data))))
        else:
            self.explainer = None

    def explain(self, explain_data, nsamples=100):
        if HAS_SHAP and self.explainer is not None:
            sv = self.explainer.shap_values(explain_data, nsamples=nsamples)
            return sv[1] if isinstance(sv, list) and len(sv) == 2 else sv
        return self._gradient_fallback(explain_data)

    def _gradient_fallback(self, data):
        baseline = self.background_data.mean(axis=0, keepdims=True)
        importance = np.zeros_like(data)
        for j in range(data.shape[1]):
            perturbed = data.copy(); perturbed[:, j] = baseline[0, j]
            importance[:, j] = self.predict_fn(data)[:, 1] - self.predict_fn(perturbed)[:, 1]
        return importance

    def plot_summary(self, shap_values, data, title="SHAP Feature Importance", top_k=20, filename="shap_summary.png"):
        if not HAS_PLOT: return
        mean_abs = np.abs(shap_values).mean(axis=0)
        top_idx = np.argsort(mean_abs)[-top_k:][::-1]
        feat_names = [self.feature_names[i] if i < len(self.feature_names) else f"feat_{i}" for i in top_idx]
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.barh(range(top_k), mean_abs[top_idx][::-1], color=[FEATURE_TO_COLOR.get(n,"#888") for n in feat_names][::-1], alpha=0.85)
        ax.set_yticks(range(top_k)); ax.set_yticklabels(feat_names[::-1], fontsize=9)
        ax.set_xlabel("Mean |SHAP value|"); ax.set_title(title, fontweight="bold")
        ax.legend(handles=[mpatches.Patch(color=c, label=g.capitalize()) for g, c in GROUP_COLORS.items()], loc="lower right")
        plt.tight_layout(); fig.savefig(self.output_dir / filename, dpi=150, bbox_inches="tight"); plt.close(fig)
        logger.info(f"SHAP summary → {self.output_dir / filename}")

    def plot_stream_attribution(self, shap_values, filename="shap_stream_attribution.png"):
        grp_imp = {g: 0.0 for g in FEATURE_GROUPS}; grp_cnt = {g: 0 for g in FEATURE_GROUPS}
        for i, name in enumerate(self.feature_names):
            if i >= shap_values.shape[1]: break
            g = FEATURE_TO_GROUP.get(name, "structural")
            grp_imp[g] += float(np.abs(shap_values[:, i]).mean()); grp_cnt[g] += 1
        norm = {g: v / max(grp_cnt[g], 1) for g, v in grp_imp.items()}
        if HAS_PLOT:
            fig, ax = plt.subplots(figsize=(7, 5))
            grps = list(norm.keys())
            ax.bar(grps, [norm[g] for g in grps], color=[GROUP_COLORS[g] for g in grps], alpha=0.85, edgecolor="white")
            ax.set_ylabel("Mean |SHAP| (normalized)"); ax.set_title("Stream Attribution", fontweight="bold")
            ax.set_xticklabels([g.capitalize() for g in grps])
            plt.tight_layout(); fig.savefig(self.output_dir / filename, dpi=150, bbox_inches="tight"); plt.close(fig)
        return norm

    def plot_waterfall(self, shap_values, data, sample_idx=0, true_label=1, filename=None):
        if not HAS_PLOT: return
        sv = shap_values[sample_idx]; order = np.argsort(np.abs(sv))[-15:][::-1]
        names = [self.feature_names[i] if i < len(self.feature_names) else f"feat_{i}" for i in order]
        values = sv[order]; fvals = data[sample_idx][order]
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.barh(range(len(names)), values[::-1], color=["#d73027" if v>0 else "#4575b4" for v in values][::-1], alpha=0.85)
        ax.set_yticks(list(range(len(names)))); ax.set_yticklabels([f"{n}={fvals[i]:.3f}" for i,n in enumerate(names)][::-1], fontsize=8)
        ax.axvline(0, color="black", lw=0.8); ax.set_xlabel("SHAP value (→ Fake)")
        ax.set_title(f"SHAP Waterfall – Sample #{sample_idx} (True: {'FAKE' if true_label==1 else 'REAL'})", fontweight="bold")
        plt.tight_layout(); fname = filename or f"shap_waterfall_sample{sample_idx}.png"
        fig.savefig(self.output_dir / fname, dpi=150, bbox_inches="tight"); plt.close(fig)

    def plot_heatmap(self, shap_values, data, labels, top_k=15, filename="shap_heatmap.png"):
        if not HAS_PLOT: return
        top_idx = np.argsort(np.abs(shap_values).mean(axis=0))[-top_k:][::-1]
        feat_names = [self.feature_names[i] if i < len(self.feature_names) else f"feat_{i}" for i in top_idx]
        sv_top = shap_values[:, top_idx]; row_order = np.argsort(sv_top.sum(axis=1))[::-1]
        sv_sorted = sv_top[row_order]; labels_sorted = [labels[i] for i in row_order]
        fig, (ax_hm, ax_lbl) = plt.subplots(1, 2, figsize=(14, max(5, len(labels)*0.15+2)), gridspec_kw={"width_ratios":[12,1]})
        sns.heatmap(sv_sorted, ax=ax_hm, cmap="RdBu_r", center=0, xticklabels=feat_names, yticklabels=False, cbar_kws={"label":"SHAP value"})
        ax_hm.set_title("SHAP Heatmap (→ Fake)", fontweight="bold"); ax_hm.set_xticklabels(ax_hm.get_xticklabels(), rotation=45, ha="right", fontsize=8)
        for idx, c in enumerate(["#d73027" if l==1 else "#4575b4" for l in labels_sorted]): ax_lbl.barh(idx, 1, color=c, height=1.0)
        ax_lbl.set_xlim(0,1); ax_lbl.set_ylim(0,len(labels)); ax_lbl.axis("off")
        ax_lbl.legend(handles=[mpatches.Patch(color="#d73027",label="Fake"),mpatches.Patch(color="#4575b4",label="Real")], loc="lower center", fontsize=8)
        plt.tight_layout(); fig.savefig(self.output_dir / filename, dpi=120, bbox_inches="tight"); plt.close(fig)

    def save_shap_values(self, shap_values, data, labels, filename="shap_values.json"):
        path = self.output_dir / filename
        with open(path, "w") as f:
            json.dump({"feature_names": self.feature_names, "shap_values": shap_values.tolist(),
                       "feature_values": data.tolist(), "labels": labels, "group_map": FEATURE_TO_GROUP}, f, indent=2)
        logger.info(f"SHAP values → {path}")
