"""Visualisation nodes: turn QSCOPE_FEATURES into IMAGE/STRING outputs."""

from __future__ import annotations

import torch

from comfy_api.latest import io

from .. import render
from ..qtypes import QSCOPE_FEATURES


class QwenScopeFeatureHeatmapNode(io.ComfyNode):
    """Feature × token heatmap as an IMAGE."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="QwenScopeFeatureHeatmap",
            display_name="Feature Heatmap",
            category="QwenScope/Inspect",
            description="Top-K features × tokens, coloured by activation.",
            inputs=[
                QSCOPE_FEATURES.Input("features"),
                io.Int.Input("top_k", default=32, min=1, max=256),
                io.Int.Input("cell_w", default=28, min=12, max=80),
                io.Int.Input("cell_h", default=22, min=10, max=60),
            ],
            outputs=[io.Image.Output(display_name="heatmap")],
        )

    @classmethod
    def execute(cls, features, top_k, cell_w, cell_h) -> io.NodeOutput:
        title = (f"{features['sae_label']} · layer {features['layer']} · "
                 f"{len(features['tokens'])} tokens")
        img = render.feature_heatmap(
            features["tokens"], features["features"],
            top_k=top_k, cell_w=cell_w, cell_h=cell_h, title=title,
        )
        return io.NodeOutput(img)


class QwenScopeTokenStripNode(io.ComfyNode):
    """Tokens as a coloured strip; pick a feature or use per-token max."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="QwenScopeTokenStrip",
            display_name="Token Activation Strip",
            category="QwenScope/Inspect",
            description="Render tokens as coloured chips by feature activation.",
            inputs=[
                QSCOPE_FEATURES.Input("features"),
                io.Int.Input(
                    "feature_idx", default=-1, min=-1, max=200000,
                    tooltip="-1 = colour by per-token max activation across all features.",
                ),
            ],
            outputs=[io.Image.Output(display_name="strip")],
        )

    @classmethod
    def execute(cls, features, feature_idx) -> io.NodeOutput:
        idx = feature_idx if feature_idx >= 0 else None
        suffix = f"feature #{idx}" if idx is not None else "per-token max"
        title = f"{features['sae_label']} · layer {features['layer']} · {suffix}"
        img = render.token_activation_strip(
            features["tokens"], features["features"],
            feature_idx=idx, title=title,
        )
        return io.NodeOutput(img)


class QwenScopeTopFeaturesNode(io.ComfyNode):
    """Top-k mean-activation features as a bar chart IMAGE + markdown table."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="QwenScopeTopFeatures",
            display_name="Top Features",
            category="QwenScope/Inspect",
            description="Bar chart + markdown table of top mean-activation features.",
            inputs=[
                QSCOPE_FEATURES.Input("features"),
                io.Int.Input("top_k", default=16, min=1, max=200),
            ],
            outputs=[
                io.Image.Output(display_name="bars"),
                io.String.Output(display_name="table"),
            ],
        )

    @classmethod
    def execute(cls, features, top_k) -> io.NodeOutput:
        feats: torch.Tensor = features["features"]
        mean_per = feats.float().mean(dim=0)
        vals, idx = torch.topk(mean_per, min(top_k, mean_per.shape[-1]))

        lines = ["| rank | feature | mean act | peak act |", "|---|---|---|---|"]
        for r, (i, v) in enumerate(zip(idx.tolist(), vals.tolist())):
            peak = float(feats[:, int(i)].max())
            lines.append(f"| {r+1} | #{int(i)} | {v:.4f} | {peak:.4f} |")
        table = "\n".join(lines)

        img = render.top_features_bars(
            feats, top_k=top_k,
            title=f"Top {top_k} features  ·  layer {features['layer']}",
        )
        return io.NodeOutput(img, table)


NODES = [QwenScopeFeatureHeatmapNode, QwenScopeTokenStripNode, QwenScopeTopFeaturesNode]
