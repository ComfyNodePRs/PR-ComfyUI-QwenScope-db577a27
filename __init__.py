"""ComfyUI-QwenScope — SAE interpretability nodes for Qwen LLMs (V3 schema)."""

from .qwenscope import QwenScopeExtension, comfy_entrypoint

WEB_DIRECTORY = "./web"

__all__ = ["QwenScopeExtension", "comfy_entrypoint", "WEB_DIRECTORY"]
