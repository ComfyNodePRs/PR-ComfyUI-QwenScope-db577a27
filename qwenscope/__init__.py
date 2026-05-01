"""QwenScope V3 ComfyExtension wiring."""

from __future__ import annotations

import importlib

try:
    from comfy_api.latest import ComfyExtension, io  # noqa: F401
    _COMFY_API_AVAILABLE = True
except Exception as _api_error:                          # pragma: no cover
    ComfyExtension = object  # type: ignore[assignment]
    io = None                # type: ignore[assignment]
    _COMFY_API_AVAILABLE = False
    print(
        "[QwenScope] comfy_api.latest unavailable — node registration disabled. "
        f"({_api_error})"
    )

# (module_name, attr_name_in_NODES_list_optional)
_NODE_MODULES = ["loaders", "capture", "inspect", "steer", "lens", "train", "generate"]


def _collect_nodes() -> list:
    nodes: list = []
    for mod_name in _NODE_MODULES:
        try:
            mod = importlib.import_module(f".nodes.{mod_name}", __name__)
        except Exception as exc:                          # pragma: no cover
            print(f"[QwenScope] skipping {mod_name}: {exc}")
            continue
        nodes.extend(getattr(mod, "NODES", []))
    return nodes


class QwenScopeExtension(ComfyExtension):
    async def get_node_list(self) -> list:
        if not _COMFY_API_AVAILABLE:
            return []
        return _collect_nodes()


async def comfy_entrypoint() -> "QwenScopeExtension":
    print("[QwenScope] initializing extension")
    return QwenScopeExtension()


__all__ = ["QwenScopeExtension", "comfy_entrypoint"]
