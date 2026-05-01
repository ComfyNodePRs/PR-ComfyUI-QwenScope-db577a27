"""Persist a steer plan as a reusable lens file (.safetensors).

A lens is the smallest reusable artifact in QwenScope: one direction
tensor + metadata describing where it came from and how to apply it.
Same idea as ConceptSteer's lenses, but the on-disk format is fixed at
safetensors with metadata in the header (no pickle).
"""

from __future__ import annotations

import os
from pathlib import Path

import torch


_PACKAGE_ROOT = Path(__file__).resolve().parent.parent


def lens_roots() -> list[Path]:
    """Where lenses live, in priority order."""
    candidates = [_PACKAGE_ROOT / "lenses"]
    # ComfyUI/lenses/ — sibling of custom_nodes/, shared across packs
    if _PACKAGE_ROOT.parent.name == "custom_nodes":
        candidates.append(_PACKAGE_ROOT.parent.parent / "lenses")
    out: list[Path] = []
    seen = set()
    for c in candidates:
        r = c.resolve()
        if str(r) not in seen:
            seen.add(str(r))
            out.append(r)
    return out


def save_root() -> Path:
    """Where Save Lens writes by default — package's own lenses/qwenscope/."""
    root = _PACKAGE_ROOT / "lenses" / "qwenscope"
    root.mkdir(parents=True, exist_ok=True)
    return root


def discover() -> list[str]:
    """Relative .safetensors / .pt paths under any lens root."""
    found: list[str] = []
    seen: set[str] = set()
    for root in lens_roots():
        if not root.is_dir():
            continue
        for dirpath, _dirs, files in os.walk(root):
            for name in files:
                if not name.endswith((".safetensors", ".pt")):
                    continue
                if name.endswith("_metadata.json"):
                    continue
                rel = os.path.relpath(os.path.join(dirpath, name), root)
                if rel not in seen:
                    seen.add(rel)
                    found.append(rel)
    found.sort()
    return found


def resolve(rel_path: str) -> str | None:
    if not rel_path:
        return None
    if os.path.isabs(rel_path) and os.path.isfile(rel_path):
        return rel_path
    for root in lens_roots():
        full = os.path.normpath(os.path.join(root, rel_path))
        if os.path.isfile(full):
            return full
    basename = os.path.basename(rel_path)
    for root in lens_roots():
        if not root.is_dir():
            continue
        for dirpath, _dirs, files in os.walk(root):
            if basename in files:
                return os.path.join(dirpath, basename)
    return None


def save(direction: torch.Tensor, *, name: str, metadata: dict) -> str:
    """Write a lens to disk; return absolute path."""
    from safetensors.torch import save_file

    safe_name = name.strip().replace(os.sep, "_")
    if not safe_name:
        raise ValueError("lens name cannot be empty")
    if not safe_name.endswith(".safetensors"):
        safe_name += ".safetensors"

    out_dir = save_root()
    path = out_dir / safe_name
    str_meta = {k: str(v) for k, v in metadata.items() if v is not None}
    save_file({"direction": direction.detach().to("cpu").float().contiguous()},
              str(path), metadata=str_meta)
    return str(path)


def load(path: str) -> tuple[torch.Tensor, dict]:
    """Return (direction, metadata)."""
    if path.endswith(".safetensors"):
        from safetensors import safe_open

        with safe_open(path, framework="pt", device="cpu") as f:
            direction = f.get_tensor("direction") if "direction" in f.keys() else None
            if direction is None:
                # try the first 1-D tensor
                for k in f.keys():
                    t = f.get_tensor(k)
                    if t.dim() <= 2 and 256 <= t.numel() <= 200_000:
                        direction = t.reshape(-1)
                        break
            meta = dict(f.metadata() or {})
        if direction is None:
            raise ValueError(f"no usable direction tensor in {path}")
        return direction.float(), meta

    # .pt fallback (ConceptSteer-style lenses)
    try:
        data = torch.load(path, map_location="cpu", weights_only=True)
    except (TypeError, RuntimeError):
        data = torch.load(path, map_location="cpu", weights_only=False)

    if isinstance(data, torch.Tensor):
        return data.float().reshape(-1), {}
    if isinstance(data, dict):
        for key in ("direction", "d_in_siglip", "d_shared"):
            if key in data and isinstance(data[key], torch.Tensor):
                return data[key].float().reshape(-1), {
                    k: str(v) for k, v in data.items()
                    if not isinstance(v, torch.Tensor)
                }
        # last resort: first tensor that looks like a direction
        for k, v in data.items():
            if isinstance(v, torch.Tensor) and 256 <= v.numel() <= 200_000:
                return v.float().reshape(-1), {}
    raise ValueError(f"could not extract a direction from {path}")
