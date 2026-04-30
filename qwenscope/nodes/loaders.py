"""Loader nodes: pick a Qwen LLM, pick a Qwen-Scope SAE."""

from __future__ import annotations

from comfy_api.latest import io

from .. import registry, runtime
from ..qtypes import QSCOPE_MODEL, QSCOPE_SAE


class QwenScopeModelLoaderNode(io.ComfyNode):
    """Load a Qwen base LM + tokenizer."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="QwenScopeModelLoader",
            display_name="Load Qwen Model",
            category="QwenScope/Loaders",
            description=(
                "Load a Qwen base LM + tokenizer. Pick a registered base "
                "model or set custom_model_id to override with any HF repo."
            ),
            inputs=[
                io.Combo.Input(
                    "preset",
                    options=registry.base_models() + ["custom"],
                    default="Qwen/Qwen3.5-2B",
                ),
                io.Combo.Input(
                    "dtype",
                    options=["auto", "bfloat16", "float16", "float32"],
                    default="auto",
                ),
                io.Combo.Input(
                    "device_map",
                    options=["auto", "cuda", "cpu"],
                    default="auto",
                ),
                io.String.Input(
                    "custom_model_id",
                    default="",
                    optional=True,
                    tooltip="Used only when preset == 'custom'.",
                ),
            ],
            outputs=[
                QSCOPE_MODEL.Output(display_name="model"),
                io.String.Output(display_name="info"),
            ],
        )

    @classmethod
    def execute(cls, preset, dtype, device_map, custom_model_id="") -> io.NodeOutput:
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
        return io.NodeOutput(bundle, info)


class QwenScopeSAELoaderNode(io.ComfyNode):
    """Load one layer of a Qwen-Scope SAE pack."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        displays = registry.all_displays()
        return io.Schema(
            node_id="QwenScopeSAELoader",
            display_name="Load Qwen-Scope SAE",
            category="QwenScope/Loaders",
            description="Load one transformer layer of a Qwen-Scope SAE pack (LRU-cached).",
            inputs=[
                io.Combo.Input("sae_pack", options=displays, default=displays[0]),
                io.Int.Input("layer", default=12, min=0, max=127),
                io.Combo.Input("device", options=["auto", "cuda", "cpu"], default="auto"),
            ],
            outputs=[
                QSCOPE_SAE.Output(display_name="sae"),
                io.String.Output(display_name="info"),
            ],
        )

    @classmethod
    def execute(cls, sae_pack, layer, device) -> io.NodeOutput:
        import torch

        entry = registry.by_display(sae_pack)
        if entry is None:
            raise ValueError(f"unknown SAE pack: {sae_pack}")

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
        return io.NodeOutput(bundle, info)


NODES = [QwenScopeModelLoaderNode, QwenScopeSAELoaderNode]
