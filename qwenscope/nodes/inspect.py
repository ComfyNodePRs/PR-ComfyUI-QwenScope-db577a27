"""Visualisation nodes: turn QSCOPE_FEATURES into IMAGE/STRING outputs."""

from __future__ import annotations

import torch

from .. import render


class QwenScopeFeatureHeatmap:
    """Render a feature × token heatmap as an IMAGE."""

    CATEGORY = "QwenScope/Inspect"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("heatmap",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "features": ("QSCOPE_FEATURES",),
                "top_k": ("INT", {"default": 32, "min": 1, "max": 256}),
                "cell_w": ("INT", {"default": 28, "min": 12, "max": 80}),
                "cell_h": ("INT", {"default": 22, "min": 10, "max": 60}),
            },
        }

    def run(self, features, top_k: int, cell_w: int, cell_h: int):
        title = (f"{features['sae_label']} · layer {features['layer']} · "
                 f"{len(features['tokens'])} tokens")
        img = render.feature_heatmap(
            features["tokens"], features["features"],
            top_k=top_k, cell_w=cell_w, cell_h=cell_h, title=title,
        )
        return (img,)


class QwenScopeTokenStrip:
    """Tokens as a coloured strip; pick a feature or use per-token max."""

    CATEGORY = "QwenScope/Inspect"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("strip",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "features": ("QSCOPE_FEATURES",),
                "feature_idx": ("INT", {"default": -1, "min": -1, "max": 200000,
                                        "tooltip": "-1 = colour by per-token max activation."}),
            },
        }

    def run(self, features, feature_idx: int):
        idx = feature_idx if feature_idx >= 0 else None
        suffix = f"feature #{idx}" if idx is not None else "per-token max"
        title = f"{features['sae_label']} · layer {features['layer']} · {suffix}"
        img = render.token_activation_strip(
            features["tokens"], features["features"],
            feature_idx=idx, title=title,
        )
        return (img,)


class QwenScopeTopFeatures:
    """Top-k mean-activation features as a bar chart IMAGE + markdown table."""

    CATEGORY = "QwenScope/Inspect"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("bars", "table")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "features": ("QSCOPE_FEATURES",),
                "top_k": ("INT", {"default": 16, "min": 1, "max": 200}),
            },
        }

    def run(self, features, top_k: int):
        feats: torch.Tensor = features["features"]
        mean_per = feats.float().mean(dim=0)
        vals, idx = torch.topk(mean_per, min(top_k, mean_per.shape[-1]))

        lines = ["| rank | feature | mean act | peak act |", "|---|---|---|---|"]
        for r, (i, v) in enumerate(zip(idx.tolist(), vals.tolist())):
            peak = float(feats[:, int(i)].max())
            lines.append(f"| {r+1} | #{int(i)} | {v:.4f} | {peak:.4f} |")
        table = "\n".join(lines)

        img = render.top_features_bars(feats, top_k=top_k,
                                       title=f"Top {top_k} features  ·  layer {features['layer']}")
        return (img, table)


NODE_CLASS_MAPPINGS = {
    "QwenScopeFeatureHeatmap": QwenScopeFeatureHeatmap,
    "QwenScopeTokenStrip": QwenScopeTokenStrip,
    "QwenScopeTopFeatures": QwenScopeTopFeatures,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "QwenScopeFeatureHeatmap": "Feature Heatmap",
    "QwenScopeTokenStrip": "Token Activation Strip",
    "QwenScopeTopFeatures": "Top Features",
}
