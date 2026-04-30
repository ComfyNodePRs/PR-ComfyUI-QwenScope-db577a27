"""Steering: build a 'steer plan' from an SAE feature direction."""

from __future__ import annotations

import torch

from .. import runtime


QSCOPE_STEER = "QSCOPE_STEER"


class QwenScopeFeatureDirection:
    """Pull a single feature's decoder vector from the SAE as a direction."""

    CATEGORY = "QwenScope/Steer"
    RETURN_TYPES = ("QSCOPE_STEER", "STRING")
    RETURN_NAMES = ("steer", "info")
    FUNCTION = "build"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "sae": ("QSCOPE_SAE",),
                "feature_idx": ("INT", {"default": 0, "min": 0, "max": 200000}),
                "strength": ("FLOAT", {"default": 1.0, "min": -8.0, "max": 8.0, "step": 0.05}),
                "layer_spec": ("STRING", {
                    "default": "middle",
                    "tooltip": "'all', 'early', 'middle', 'late', or 'a,b-c,d:0.5' style mask",
                }),
                "normalize": ("BOOLEAN", {"default": True}),
                "last_token_only": ("BOOLEAN", {"default": False}),
            },
        }

    def build(self, sae, feature_idx: int, strength: float, layer_spec: str,
              normalize: bool, last_token_only: bool):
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
        return (plan, info)


class QwenScopeResidualSteer:
    """Build a steer plan from a custom direction tensor (advanced)."""

    CATEGORY = "QwenScope/Steer"
    RETURN_TYPES = ("QSCOPE_STEER", "STRING")
    RETURN_NAMES = ("steer", "info")
    FUNCTION = "build"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "direction": ("LATENT",),
                "strength": ("FLOAT", {"default": 1.0, "min": -8.0, "max": 8.0, "step": 0.05}),
                "layer_spec": ("STRING", {"default": "middle"}),
                "normalize": ("BOOLEAN", {"default": True}),
                "last_token_only": ("BOOLEAN", {"default": False}),
            },
        }

    def build(self, direction, strength: float, layer_spec: str,
              normalize: bool, last_token_only: bool):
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
        return (plan, info)


NODE_CLASS_MAPPINGS = {
    "QwenScopeFeatureDirection": QwenScopeFeatureDirection,
    "QwenScopeResidualSteer": QwenScopeResidualSteer,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "QwenScopeFeatureDirection": "Feature → Direction",
    "QwenScopeResidualSteer": "Residual Steer (custom dir)",
}
