"""Steering: build a 'steer plan' from an SAE feature direction."""

from __future__ import annotations

import torch

from comfy_api.latest import io

from ..qtypes import QSCOPE_SAE, QSCOPE_STEER


class QwenScopeFeatureDirectionNode(io.ComfyNode):
    """Pull a single feature's decoder vector from the SAE as a direction."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="QwenScopeFeatureDirection",
            display_name="Feature → Direction",
            category="QwenScope/Steer",
            description="Build a steer plan from an SAE feature's W_dec column.",
            inputs=[
                QSCOPE_SAE.Input("sae"),
                io.Int.Input("feature_idx", default=0, min=0, max=200000),
                io.Float.Input("strength", default=1.0, min=-8.0, max=8.0, step=0.05),
                io.String.Input(
                    "layer_spec", default="middle",
                    tooltip="'all', 'early', 'middle', 'late', or 'a,b-c,d:0.5'-style mask",
                ),
                io.Boolean.Input("normalize", default=True),
                io.Boolean.Input("last_token_only", default=False),
            ],
            outputs=[
                QSCOPE_STEER.Output(display_name="steer"),
                io.String.Output(display_name="info"),
            ],
        )

    @classmethod
    def execute(cls, sae, feature_idx, strength, layer_spec,
                normalize, last_token_only) -> io.NodeOutput:
        sae_dict = sae["sae"]
        W_dec = sae_dict.get("W_dec")
        if W_dec is None:
            raise RuntimeError("SAE has no W_dec; cannot derive direction")
        if not (0 <= feature_idx < W_dec.shape[1]):
            raise IndexError(f"feature_idx {feature_idx} out of range [0, {W_dec.shape[1]})")

        direction = W_dec[:, int(feature_idx)].detach().to(dtype=torch.float32, device="cpu")

        plan = {
            "kind": "residual",
            "direction": direction,
            "strength": float(strength),
            "layer_spec": layer_spec,
            "normalize": bool(normalize),
            "last_token_only": bool(last_token_only),
            "source": f"{sae['entry'].label} layer={sae['layer']} feat=#{feature_idx}",
        }
        info = (f"direction from {plan['source']}\n"
                f"strength={strength}  layers={layer_spec}  norm={normalize}  "
                f"last_only={last_token_only}")
        return io.NodeOutput(plan, info)


class QwenScopeResidualSteerNode(io.ComfyNode):
    """Build a steer plan from a custom direction tensor (advanced)."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="QwenScopeResidualSteer",
            display_name="Residual Steer (custom dir)",
            category="QwenScope/Steer",
            description="Build a steer plan from any direction tensor.",
            inputs=[
                io.Latent.Input("direction"),
                io.Float.Input("strength", default=1.0, min=-8.0, max=8.0, step=0.05),
                io.String.Input("layer_spec", default="middle"),
                io.Boolean.Input("normalize", default=True),
                io.Boolean.Input("last_token_only", default=False),
            ],
            outputs=[
                QSCOPE_STEER.Output(display_name="steer"),
                io.String.Output(display_name="info"),
            ],
        )

    @classmethod
    def execute(cls, direction, strength, layer_spec,
                normalize, last_token_only) -> io.NodeOutput:
        d = direction["samples"] if isinstance(direction, dict) else direction
        d = d.detach().to(dtype=torch.float32, device="cpu").reshape(-1)
        plan = {
            "kind": "residual",
            "direction": d,
            "strength": float(strength),
            "layer_spec": layer_spec,
            "normalize": bool(normalize),
            "last_token_only": bool(last_token_only),
            "source": f"custom dim={d.shape[0]}",
        }
        info = f"direction dim={d.shape[0]}  strength={strength}  layers={layer_spec}"
        return io.NodeOutput(plan, info)


NODES = [QwenScopeFeatureDirectionNode, QwenScopeResidualSteerNode]
