"""Runtime primitives shared by every QwenScope node.

This module is intentionally framework-light: it just wraps HuggingFace
transformers + a thin SAE loader. ComfyUI nodes import from here and
build their UI on top.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from contextlib import contextmanager
from typing import Iterable

import torch
import torch.nn.functional as F


# ── Device ────────────────────────────────────────────────────────────

def resolve_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


DEVICE = resolve_device()


# ── Model cache ───────────────────────────────────────────────────────

_MODEL_CACHE: "OrderedDict[str, tuple]" = OrderedDict()
_MODEL_CACHE_MAX = 1   # one LLM in VRAM at a time by default


def _hf_token() -> str | None:
    return os.environ.get("HF_TOKEN") or None


def load_model(repo_id: str, dtype: str = "auto", device_map: str = "auto") -> tuple:
    """Load (and cache) an HF causal LM + tokenizer."""
    key = f"{repo_id}|{dtype}|{device_map}"
    if key in _MODEL_CACHE:
        _MODEL_CACHE.move_to_end(key)
        return _MODEL_CACHE[key]

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[QwenScope] loading model {repo_id} (dtype={dtype}, device_map={device_map})")
    torch_dtype = dtype if dtype == "auto" else getattr(torch, dtype)
    model = AutoModelForCausalLM.from_pretrained(
        repo_id, device_map=device_map, torch_dtype=torch_dtype, token=_hf_token(),
    )
    tokenizer = AutoTokenizer.from_pretrained(repo_id, token=_hf_token())
    model.eval()

    while len(_MODEL_CACHE) >= _MODEL_CACHE_MAX:
        _MODEL_CACHE.popitem(last=False)
    _MODEL_CACHE[key] = (model, tokenizer)
    return model, tokenizer


def model_config(model) -> dict:
    """Return d_model and num_layers for either Qwen3 or Qwen3.5 layouts."""
    cfg = model.config
    d_model = getattr(cfg, "hidden_size", None) or getattr(cfg, "n_embd", None)
    num_layers = getattr(cfg, "num_hidden_layers", None) or getattr(cfg, "n_layer", None)
    if d_model is None or num_layers is None:
        raise RuntimeError(f"could not determine d_model/num_layers from config: {cfg}")
    return {"d_model": int(d_model), "num_layers": int(num_layers)}


def get_decoder_layers(model) -> list:
    """HF Qwen models nest decoder layers under `model.model.layers`."""
    inner = getattr(model, "model", model)
    layers = getattr(inner, "layers", None)
    if layers is None:
        raise RuntimeError("model has no .model.layers — unsupported architecture")
    return list(layers)


# ── SAE cache ─────────────────────────────────────────────────────────

_SAE_LRU: "OrderedDict[tuple, dict]" = OrderedDict()
_SAE_CACHE_MAX = 8


def _sae_layer_path(sae_repo_id: str, layer: int) -> str:
    """Resolve a single layer.sae.pt file; downloads only that one file."""
    filename = f"layer{layer}.sae.pt"
    if os.path.isdir(sae_repo_id):
        path = os.path.join(sae_repo_id, filename)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"SAE shard not found: {path}")
        return path

    from huggingface_hub import hf_hub_download

    print(f"[QwenScope] fetching {filename} from {sae_repo_id}")
    return hf_hub_download(repo_id=sae_repo_id, filename=filename, token=_hf_token())


def load_sae_layer(sae_repo_id: str, layer: int, device: torch.device | None = None) -> dict:
    """Return the SAE weight dict for a single layer (LRU-cached)."""
    device = device or DEVICE
    key = (sae_repo_id, layer, str(device))
    if key in _SAE_LRU:
        _SAE_LRU.move_to_end(key)
        return _SAE_LRU[key]

    path = _sae_layer_path(sae_repo_id, layer)
    try:
        sae = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        sae = torch.load(path, map_location=device)

    # Pre-cast encoder weights once: matches app.py's _W_enc convention.
    sae["_W_enc"] = sae["W_enc"].T.to(dtype=torch.float32)   # [d_model, d_sae]
    sae["_b_enc"] = sae["b_enc"].to(dtype=torch.float32)     # [d_sae]
    sae["_d_sae"] = int(sae["W_enc"].shape[0])
    sae["_d_model"] = int(sae["W_enc"].shape[1])

    while len(_SAE_LRU) >= _SAE_CACHE_MAX:
        _SAE_LRU.popitem(last=False)
    _SAE_LRU[key] = sae
    return sae


# ── Encoding ──────────────────────────────────────────────────────────

def topk_relu(x: torch.Tensor, k: int) -> torch.Tensor:
    relu_x = torch.relu(x)
    values, indices = torch.topk(relu_x, k, dim=-1)
    out = torch.zeros_like(relu_x)
    out.scatter_(-1, indices, values)
    return out


@torch.no_grad()
def encode_features(hidden: torch.Tensor, sae: dict, top_k: int | None = None) -> torch.Tensor:
    """hidden [seq, d_model] (or [batch, seq, d_model]) → [..., d_sae]."""
    W_enc = sae["_W_enc"]
    b_enc = sae["_b_enc"]
    h = hidden.to(W_enc.device, dtype=torch.float32)
    pre = h @ W_enc + b_enc
    if top_k is None or top_k <= 0:
        return torch.relu(pre)
    return topk_relu(pre, top_k)


# ── Forward-hook capture ──────────────────────────────────────────────

@torch.no_grad()
def capture_hidden(model, input_ids: torch.Tensor, layer: int) -> torch.Tensor:
    """Return [seq, d_model] residual after `layer`."""
    layers = get_decoder_layers(model)
    buf: dict = {}

    def _hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        buf["h"] = h.detach()[0].to(dtype=torch.float32)   # drop batch

    handle = layers[layer].register_forward_hook(_hook)
    try:
        model(input_ids)
    finally:
        handle.remove()
    return buf["h"]


@torch.no_grad()
def capture_all_hiddens(model, input_ids: torch.Tensor, layers_idx: Iterable[int]) -> dict:
    layers = get_decoder_layers(model)
    buf: dict = {}
    handles = []
    for li in layers_idx:
        def _make(idx):
            def _hook(_m, _i, out):
                h = out[0] if isinstance(out, tuple) else out
                buf[idx] = h.detach()[0].to(dtype=torch.float32)
            return _hook
        handles.append(layers[li].register_forward_hook(_make(li)))
    try:
        model(input_ids)
    finally:
        for h in handles:
            h.remove()
    return buf


# ── Steering hooks ────────────────────────────────────────────────────

def _build_steering_hook(direction: torch.Tensor, strength: float,
                         *, normalize: bool, last_token_only: bool):
    """Closure factory used by both ctx-managed and persistent steering."""
    def hook(_m, _i, out):
        raw = out[0] if isinstance(out, tuple) else out
        if not torch.is_tensor(raw):
            return out
        h = raw.float()
        d = direction.to(h.device, dtype=torch.float32)
        if normalize:
            avg = h.norm(dim=-1, keepdim=True).mean().clamp(min=1e-6)
            delta = F.normalize(d, dim=0).view(1, 1, -1) * (strength * 0.3 * avg)
        else:
            delta = d.view(1, 1, -1) * strength
        if last_token_only:
            h = h.clone()
            h[:, -1:, :] = h[:, -1:, :] + delta
        else:
            h = h + delta
        h = h.to(raw.dtype)
        return (h,) + out[1:] if isinstance(out, tuple) else h
    return hook


def install_steering_hooks(layers: list, direction: torch.Tensor,
                           layer_strengths: dict[int, float],
                           *, normalize: bool = True, last_token_only: bool = False) -> list:
    """Install persistent steering hooks; return handles for later removal."""
    handles = []
    for idx, layer in enumerate(layers):
        s = float(layer_strengths.get(idx, 0.0))
        if abs(s) < 1e-6:
            continue
        hook = _build_steering_hook(direction, s, normalize=normalize,
                                    last_token_only=last_token_only)
        handles.append(layer.register_forward_hook(hook))
    return handles


def remove_hooks(handles: list) -> None:
    for h in handles:
        try:
            h.remove()
        except Exception:
            pass


@contextmanager
def residual_steering(model, direction: torch.Tensor, layer_strengths: dict[int, float],
                      *, normalize: bool = True, last_token_only: bool = False):
    """Add `direction` (scaled) to the residual stream at chosen layers."""
    layers = get_decoder_layers(model)
    handles = install_steering_hooks(
        layers, direction, layer_strengths,
        normalize=normalize, last_token_only=last_token_only,
    )
    try:
        yield len(handles)
    finally:
        remove_hooks(handles)


# ── Chat templates (Qwen ChatML) ──────────────────────────────────────

_THINK_TEMPLATE = (
    "<|im_start|>user\n{content}<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n"
)

_NOTHINK_TEMPLATE = (
    "<|im_start|>user\n{content}<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n\n</think>\n\n"
)


def apply_template(prompt: str, mode: str = "raw") -> str:
    """mode: 'raw' | 'think' | 'no_think'."""
    p = prompt.strip()
    if mode == "think":
        return _THINK_TEMPLATE.format(content=p)
    if mode == "no_think":
        return _NOTHINK_TEMPLATE.format(content=p)
    return p


def parse_layer_spec(spec: str, num_layers: int, default_strength: float = 1.0) -> dict[int, float]:
    """Parse '5,8-12,15:0.5' into {layer: strength}.

    Bare indices use `default_strength`; entries with `:weight` override it.
    Presets recognised: 'all', 'early', 'middle', 'late'.
    """
    spec = (spec or "").strip().lower()
    if spec in ("", "all"):
        return {i: default_strength for i in range(num_layers)}
    if spec == "early":
        return {i: default_strength for i in range(num_layers // 3)}
    if spec == "middle":
        a, b = num_layers // 3, 2 * num_layers // 3
        return {i: default_strength for i in range(a, b)}
    if spec == "late":
        return {i: default_strength for i in range(2 * num_layers // 3, num_layers)}

    out: dict[int, float] = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        weight = default_strength
        if ":" in part:
            part, w = part.split(":", 1)
            weight = float(w.strip())
        if "-" in part:
            lo, hi = part.split("-", 1)
            for i in range(int(lo), int(hi) + 1):
                if 0 <= i < num_layers:
                    out[i] = weight
        else:
            i = int(part)
            if 0 <= i < num_layers:
                out[i] = weight
    return out
