"""Capture residuals and run them through an SAE to get features."""

from __future__ import annotations

import torch

from .. import runtime


QSCOPE_FEATURES = "QSCOPE_FEATURES"


class QwenScopeAnalyze:
    """Run a prompt through the model and encode the residual via SAE.

    One-shot node: prompt → tokens → residual at SAE's layer → features.
    The output bundle holds tokens + activations; downstream visualisation
    nodes consume it directly.
    """

    CATEGORY = "QwenScope/Capture"
    RETURN_TYPES = (QSCOPE_FEATURES, "STRING")
    RETURN_NAMES = ("features", "info")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("QSCOPE_MODEL",),
                "sae": ("QSCOPE_SAE",),
                "prompt": ("STRING", {"multiline": True, "default": "The capital of France is"}),
                "template": (["raw", "think", "no_think"], {"default": "raw"}),
                "top_k": ("INT", {"default": 64, "min": 0, "max": 4096,
                                  "tooltip": "Top-K features to keep per token. 0 = all (ReLU only)."}),
                "skip_first_token": ("BOOLEAN", {"default": False}),
            },
        }

    def run(self, model, sae, prompt: str, template: str, top_k: int, skip_first_token: bool):
        m = model["model"]
        tok = model["tokenizer"]
        layer = sae["layer"]

        text = runtime.apply_template(prompt, template)
        enc = tok(text, return_tensors="pt")
        input_ids = enc["input_ids"].to(next(m.parameters()).device)

        hidden = runtime.capture_hidden(m, input_ids, layer)        # [seq, d_model]
        feats = runtime.encode_features(hidden, sae["sae"], top_k=top_k or None)  # [seq, d_sae]

        token_strs = tok.convert_ids_to_tokens(input_ids[0].tolist())
        if skip_first_token and len(token_strs) > 1:
            token_strs = token_strs[1:]
            feats = feats[1:]

        bundle = {
            "tokens": token_strs,
            "features": feats.detach().cpu(),
            "layer": layer,
            "model_repo": model["repo_id"],
            "sae_label": sae["entry"].label,
            "d_sae": sae["d_sae"],
        }
        info = (f"layer={layer}  tokens={len(token_strs)}  d_sae={sae['d_sae']}  "
                f"top_k={top_k}  nonzero/tok={float((feats > 0).float().sum(-1).mean()):.1f}")
        print(f"[QwenScope] analyze: {info}")
        return (bundle, info)


class QwenScopeCaptureResidual:
    """Lower-level: capture raw residual hidden states without SAE encoding."""

    CATEGORY = "QwenScope/Capture"
    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("hidden", "info")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("QSCOPE_MODEL",),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "layer": ("INT", {"default": 12, "min": 0, "max": 127}),
                "template": (["raw", "think", "no_think"], {"default": "raw"}),
            },
        }

    def run(self, model, prompt: str, layer: int, template: str):
        m, tok = model["model"], model["tokenizer"]
        text = runtime.apply_template(prompt, template)
        input_ids = tok(text, return_tensors="pt")["input_ids"].to(next(m.parameters()).device)
        hidden = runtime.capture_hidden(m, input_ids, layer).detach().cpu()
        bundle = {"samples": hidden.unsqueeze(0).unsqueeze(0)}   # mimic LATENT shape so it can flow
        info = f"hidden shape={tuple(hidden.shape)} layer={layer}"
        return (bundle, info)


NODE_CLASS_MAPPINGS = {
    "QwenScopeAnalyze": QwenScopeAnalyze,
    "QwenScopeCaptureResidual": QwenScopeCaptureResidual,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "QwenScopeAnalyze": "Analyze Prompt (SAE)",
    "QwenScopeCaptureResidual": "Capture Residual",
}
