"""Loader nodes: pick a Qwen LLM, pick a Qwen-Scope SAE."""

from __future__ import annotations

from .. import registry, runtime


# ── Custom IO types ───────────────────────────────────────────────────
# Strings used as ComfyUI custom socket types. Downstream nodes match by
# the same literal.
QSCOPE_MODEL = "QSCOPE_MODEL"
QSCOPE_SAE = "QSCOPE_SAE"


class QwenScopeModelLoader:
    """Load a Qwen base model + tokenizer.

    Pick an entry from the SAE registry to auto-fill the model id, or
    type any HF repo into `custom_model_id` to override.
    """

    CATEGORY = "QwenScope/Loaders"
    RETURN_TYPES = (QSCOPE_MODEL, "STRING")
    RETURN_NAMES = ("model", "info")
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "preset": (registry.base_models() + ["custom"], {"default": "Qwen/Qwen3.5-2B"}),
                "dtype": (["auto", "bfloat16", "float16", "float32"], {"default": "auto"}),
                "device_map": (["auto", "cuda", "cpu"], {"default": "auto"}),
            },
            "optional": {
                "custom_model_id": ("STRING", {"default": "", "multiline": False}),
            },
        }

    def load(self, preset: str, dtype: str, device_map: str, custom_model_id: str = ""):
        repo_id = (custom_model_id.strip() or preset) if preset == "custom" else preset
        model, tokenizer = runtime.load_model(repo_id, dtype=dtype, device_map=device_map)
        cfg = runtime.model_config(model)
        bundle = {
            "model": model,
            "tokenizer": tokenizer,
            "repo_id": repo_id,
            "d_model": cfg["d_model"],
            "num_layers": cfg["num_layers"],
        }
        info = (f"loaded {repo_id}\nd_model={cfg['d_model']}  "
                f"num_layers={cfg['num_layers']}  device={runtime.DEVICE}")
        print(f"[QwenScope] {info}")
        return (bundle, info)


class QwenScopeSAELoader:
    """Load one layer of a Qwen-Scope SAE pack."""

    CATEGORY = "QwenScope/Loaders"
    RETURN_TYPES = (QSCOPE_SAE, "STRING")
    RETURN_NAMES = ("sae", "info")
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        defaults = registry.all_displays()
        return {
            "required": {
                "sae_pack": (defaults, {"default": defaults[0]}),
                "layer": ("INT", {"default": 12, "min": 0, "max": 127}),
                "device": (["auto", "cuda", "cpu"], {"default": "auto"}),
            },
        }

    def load(self, sae_pack: str, layer: int, device: str):
        entry = registry.by_display(sae_pack)
        if entry is None:
            raise ValueError(f"unknown SAE pack: {sae_pack}")

        import torch
        target = (
            runtime.DEVICE if device == "auto"
            else torch.device("cuda:0") if device == "cuda" and runtime.DEVICE.type == "cuda"
            else torch.device("cpu")
        )

        sae = runtime.load_sae_layer(entry.repo_id, layer, device=target)
        bundle = {
            "entry": entry,
            "layer": layer,
            "sae": sae,
            "d_sae": sae["_d_sae"],
            "d_model": sae["_d_model"],
            "device": target,
        }
        info = (f"{entry.label}  layer={layer}\n"
                f"d_sae={sae['_d_sae']}  d_model={sae['_d_model']}  L0={entry.l0}")
        print(f"[QwenScope] {info}")
        return (bundle, info)


NODE_CLASS_MAPPINGS = {
    "QwenScopeModelLoader": QwenScopeModelLoader,
    "QwenScopeSAELoader": QwenScopeSAELoader,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "QwenScopeModelLoader": "Load Qwen Model",
    "QwenScopeSAELoader": "Load Qwen-Scope SAE",
}
