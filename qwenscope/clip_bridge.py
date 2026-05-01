"""Bridge ComfyUI's CLIP text encoders into QwenScope's hook plumbing.

ComfyUI wraps text encoders (Qwen3-8B for FLUX.2, Qwen2.5-VL for
Qwen-Image, etc.) under various attribute paths depending on loader and
quantisation. This module discovers the underlying transformer module
list so our SAE / steering hooks can attach regardless of which loader
the user picked (fp16, fp8mixed, fp4mixed, GGUF, …).

Discovery strategy is the same shape as concept-steer's llm_utils, but
trimmed to what QwenScope needs.
"""

from __future__ import annotations

import torch
import torch.nn as nn


# ── Roots and attribute paths to probe ───────────────────────────────

def _root_candidates(clip):
    candidates = []
    for fn in (
        lambda: clip.cond_stage_model,
        lambda: clip.patcher.model,
        lambda: getattr(clip.patcher.model, "cond_stage_model", None),
        lambda: clip.model,
    ):
        try:
            r = fn()
        except (AttributeError, TypeError):
            continue
        if r is not None:
            candidates.append(r)
    return candidates


_LAYER_PATHS = (
    "model.layers",                 # Qwen2/3 ForCausalLM
    "model.model.layers",           # double-wrapped
    "language_model.model.layers",  # multimodal wrappers
    "transformer.h",                # GPT-2 / GPT-J / BLOOM
    "layers",                       # bare ModuleList at root
    "encoder.layers",               # encoder-only
)


def discover_layers(clip) -> list[nn.Module] | None:
    """Return the list of decoder layers, or None if discovery fails."""
    for root in _root_candidates(clip):
        for path in _LAYER_PATHS:
            try:
                obj = root
                for part in path.split("."):
                    obj = getattr(obj, part)
                if isinstance(obj, nn.ModuleList) and len(obj) > 2:
                    return list(obj)
                if hasattr(obj, "__len__") and len(obj) > 2:
                    return list(obj)
            except (AttributeError, TypeError):
                continue

    # Introspection fallback: largest ModuleList whose elements look
    # like decoder blocks (have an attn / mlp / ffn child).
    for root in _root_candidates(clip):
        best, best_n = None, 0

        def _scan(module: nn.Module, depth: int = 0):
            nonlocal best, best_n
            if depth > 5:
                return
            for _name, child in module.named_children():
                if isinstance(child, nn.ModuleList) and len(child) >= 4 and len(child) > best_n:
                    try:
                        names = [n for n, _ in child[0].named_children()]
                        if any(any(k in n.lower() for k in ("attn", "attention", "mlp", "ffn", "feed"))
                               for n in names):
                            best = list(child)
                            best_n = len(child)
                    except Exception:
                        pass
                _scan(child, depth + 1)

        _scan(root)
        if best:
            return best
    return None


def discover_hidden_size(clip) -> int | None:
    embed_attrs = (
        "model.embed_tokens.weight",
        "model.model.embed_tokens.weight",
        "embed_tokens.weight",
        "wte.weight",
        "transformer.wte.weight",
    )
    for root in _root_candidates(clip):
        if hasattr(root, "config") and hasattr(root.config, "hidden_size"):
            return int(root.config.hidden_size)
        for attr in embed_attrs:
            try:
                obj = root
                for part in attr.split("."):
                    obj = getattr(obj, part)
                return int(obj.shape[1])
            except AttributeError:
                continue
    return None


def diagnose(clip) -> str:
    """Pretty-print clip's structure to help debug a discovery failure."""
    lines = ["[QwenScope] CLIP structure:"]
    for attr in ("cond_stage_model", "patcher", "model"):
        try:
            v = getattr(clip, attr)
            lines.append(f"  clip.{attr}: {type(v).__name__}")
        except AttributeError:
            lines.append(f"  clip.{attr}: <missing>")
    return "\n".join(lines)


# ── Forward through CLIP, capturing one layer's residual ─────────────

def encode_for_capture(clip, prompt: str) -> tuple[list[str], torch.Tensor]:
    """Tokenize + run a forward pass; return (token_strings, input_ids).

    The actual residual capture happens via a forward hook installed by
    the caller before this function runs.
    """
    tokens = clip.tokenize(prompt)
    ids = _extract_token_ids(tokens)
    return _decode_token_strings(clip, ids), ids


def _extract_token_ids(tokens) -> torch.Tensor:
    """Pull a flat 1D LongTensor of input ids out of clip.tokenize output."""
    if isinstance(tokens, torch.Tensor):
        return tokens.long().reshape(1, -1)
    if isinstance(tokens, dict):
        # ComfyUI shape: {key: [[(id, weight), ...]]} or {key: [tensor]}
        for _k, v in tokens.items():
            if isinstance(v, list) and v:
                inner = v[0]
                if isinstance(inner, torch.Tensor):
                    return inner.long().reshape(1, -1)
                if isinstance(inner, list):
                    ids = [int(t[0]) if isinstance(t, (list, tuple)) else int(t) for t in inner]
                    return torch.tensor([ids], dtype=torch.long)
            if isinstance(v, torch.Tensor):
                return v.long().reshape(1, -1)
    raise RuntimeError(f"Could not extract token ids from clip.tokenize output: {type(tokens)}")


def _decode_token_strings(clip, ids: torch.Tensor) -> list[str]:
    flat = ids.flatten().tolist()
    # Try common tokenizer locations.
    for path in ("tokenizer", "cond_stage_model.tokenizer",
                 "patcher.model.tokenizer", "patcher.model.cond_stage_model.tokenizer"):
        obj = clip
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            continue
        # HF tokenizers have convert_ids_to_tokens.
        if hasattr(obj, "convert_ids_to_tokens"):
            try:
                return obj.convert_ids_to_tokens(flat)
            except Exception:
                pass
        # Some tokenizers expose a sub-tokenizer.
        for sub_attr in ("tokenizer", "qwen_tokenizer"):
            sub = getattr(obj, sub_attr, None)
            if sub is not None and hasattr(sub, "convert_ids_to_tokens"):
                try:
                    return sub.convert_ids_to_tokens(flat)
                except Exception:
                    pass
    return [f"<{i}>" for i in flat]


def run_forward(clip, ids: torch.Tensor) -> None:
    """Trigger a forward pass — caller has already installed hooks."""
    try:
        with torch.no_grad():
            clip.encode_from_tokens(_repack_for_clip(clip, ids))
        return
    except Exception:
        pass
    # Fallback: call the underlying model directly.
    for root in _root_candidates(clip):
        try:
            device = next(root.parameters()).device
            with torch.no_grad():
                root(ids.to(device))
            return
        except Exception:
            continue
    raise RuntimeError("Could not run a forward pass through the CLIP")


def _repack_for_clip(clip, ids: torch.Tensor):
    """ComfyUI's encode_from_tokens expects the tokenize() output shape, not raw ids."""
    try:
        sample = clip.tokenize("")
    except Exception:
        return ids
    if isinstance(sample, dict):
        for k, v in sample.items():
            if isinstance(v, list):
                # rebuild [[(id, 1.0), ...]]
                return {k: [[(int(t), 1.0) for t in ids.flatten().tolist()]]}
    return ids
