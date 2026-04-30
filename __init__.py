"""ComfyUI-QwenScope — SAE interpretability nodes for Qwen LLMs.

Wraps Qwen's QwenScope sparse autoencoders so you can capture residual
streams, encode them through layer-specific SAEs, visualise feature
activations, and steer generation — all inside a ComfyUI graph.
"""

from .qwenscope import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
