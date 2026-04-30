"""PIL → ComfyUI IMAGE tensor renderers (heatmaps, token chips, legends).

ComfyUI expects IMAGE tensors as float32 [B, H, W, 3] in [0, 1]. Every
public function in this module returns such a tensor.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


# ── Palette (mirrors app.py: white → amber → deep red) ────────────────

def _ramp(t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, float(t)))
    r = 255
    g = int(255 * (1 - 0.8 * t))
    b = int(255 * (1 - t))
    return r, g, b


def _font(size: int) -> ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/Library/Fonts/Arial.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _to_image_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)   # [1, H, W, 3]


def _shorten(s: str, max_len: int = 8) -> str:
    s = s.replace("\n", "↵").replace("\t", "→")
    return s if len(s) <= max_len else s[: max_len - 1] + "…"


# ── Heatmap: features (rows) × tokens (cols) ──────────────────────────

def feature_heatmap(
    tokens: list[str],
    features: torch.Tensor,
    top_k: int = 32,
    cell_w: int = 28,
    cell_h: int = 22,
    label_w: int = 90,
    header_h: int = 60,
    title: str = "",
) -> torch.Tensor:
    """`features`: [seq_len, d_sae]. Picks top_k features by mean activation."""
    if features.dim() != 2:
        raise ValueError(f"features must be 2D [seq, d_sae], got {tuple(features.shape)}")

    seq_len, d_sae = features.shape
    top_k = max(1, min(int(top_k), d_sae))

    feats_cpu = features.detach().to("cpu", dtype=torch.float32)
    mean_per = feats_cpu.mean(dim=0)
    top_vals, top_idx = torch.topk(mean_per, top_k)
    selected = feats_cpu[:, top_idx]                # [seq_len, top_k]

    width = label_w + cell_w * seq_len + 24
    height = header_h + cell_h * top_k + 40
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font_lbl = _font(11)
    font_hdr = _font(10)
    font_title = _font(13)

    if title:
        draw.text((10, 6), title, fill=(40, 40, 60), font=font_title)

    # Token headers (rotated-ish: just truncated labels)
    for ci, tok in enumerate(tokens[:seq_len]):
        x = label_w + ci * cell_w
        draw.line([(x, header_h - 4), (x, header_h)], fill=(180, 180, 200))
        draw.text((x + 2, header_h - 18), _shorten(tok, 5), fill=(80, 80, 100), font=font_hdr)
    draw.line([(label_w, header_h), (width - 12, header_h)],
              fill=(120, 130, 160), width=2)

    # Rows
    for ri in range(top_k):
        feat_id = int(top_idx[ri])
        row = selected[:, ri]
        row_max = float(row.max())
        norm = row_max if row_max > 0 else 1.0
        y = header_h + ri * cell_h

        # Feature label + avg activation
        draw.text((6, y + 4), f"#{feat_id}", fill=(37, 99, 235), font=font_lbl)
        draw.text((label_w - 40, y + 4), f"{float(top_vals[ri]):.2f}",
                  fill=(120, 120, 130), font=font_hdr)

        for ci in range(seq_len):
            v = float(row[ci])
            color = _ramp(v / norm)
            x = label_w + ci * cell_w
            draw.rectangle([(x + 1, y + 1), (x + cell_w - 1, y + cell_h - 1)],
                           fill=color, outline=(0, 0, 0, 20))

    # Legend
    legend_y = header_h + cell_h * top_k + 12
    for i in range(140):
        t = i / 139.0
        draw.line([(label_w + i, legend_y), (label_w + i, legend_y + 10)], fill=_ramp(t))
    draw.text((label_w - 14, legend_y - 2), "0", fill=(120, 120, 130), font=font_hdr)
    draw.text((label_w + 144, legend_y - 2), "peak (per row)", fill=(120, 120, 130), font=font_hdr)

    return _to_image_tensor(img)


# ── Token activation strip: tokens coloured by max feature activation ──

def token_activation_strip(
    tokens: list[str],
    features: torch.Tensor,
    feature_idx: int | None = None,
    chip_h: int = 36,
    pad: int = 6,
    title: str = "",
) -> torch.Tensor:
    """Render tokens as a horizontal strip coloured by activation.

    If `feature_idx` is given, colour is that single feature's activation
    per token; otherwise colour is the per-token max across all features.
    """
    feats_cpu = features.detach().to("cpu", dtype=torch.float32)
    if feature_idx is not None:
        per_tok = feats_cpu[:, int(feature_idx)]
    else:
        per_tok = feats_cpu.max(dim=-1).values
    norm = float(per_tok.max())
    if norm <= 0:
        norm = 1.0

    font = _font(13)
    font_sub = _font(9)
    chip_pad_x = 6
    chips = []
    for tok in tokens[: feats_cpu.shape[0]]:
        text = _shorten(tok, 12) or "·"
        bbox = font.getbbox(text)
        w = (bbox[2] - bbox[0]) + chip_pad_x * 2
        chips.append((text, max(w, 24)))

    total_w = pad + sum(w for _, w in chips) + pad * len(chips)
    title_h = 20 if title else 0
    height = title_h + chip_h + 26
    img = Image.new("RGB", (max(total_w, 320), height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    if title:
        draw.text((pad, 4), title, fill=(40, 40, 60), font=_font(12))

    x = pad
    y0 = title_h + 4
    for ci, (text, w) in enumerate(chips):
        v = float(per_tok[ci])
        color = _ramp(v / norm)
        draw.rectangle([(x, y0), (x + w, y0 + chip_h)], fill=color,
                       outline=(180, 180, 200))
        draw.text((x + chip_pad_x, y0 + 6), text, fill=(40, 40, 50), font=font)
        draw.text((x + 2, y0 + chip_h + 2), str(ci), fill=(140, 140, 160), font=font_sub)
        x += w + pad

    return _to_image_tensor(img)


# ── Top-feature bar chart ─────────────────────────────────────────────

def top_features_bars(
    features: torch.Tensor,
    top_k: int = 16,
    bar_h: int = 18,
    label_w: int = 80,
    bar_max_w: int = 320,
    title: str = "Top features (mean activation)",
) -> torch.Tensor:
    feats_cpu = features.detach().to("cpu", dtype=torch.float32)
    mean_per = feats_cpu.mean(dim=0) if feats_cpu.dim() == 2 else feats_cpu
    top_vals, top_idx = torch.topk(mean_per, min(int(top_k), mean_per.shape[-1]))
    norm = float(top_vals.max()) or 1.0

    width = label_w + bar_max_w + 80
    height = 30 + bar_h * len(top_idx) + 12
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = _font(11)
    draw.text((8, 6), title, fill=(40, 40, 60), font=_font(12))

    for ri, (idx, val) in enumerate(zip(top_idx.tolist(), top_vals.tolist())):
        y = 28 + ri * bar_h
        draw.text((8, y + 2), f"#{int(idx)}", fill=(37, 99, 235), font=font)
        bw = int(bar_max_w * (val / norm))
        draw.rectangle([(label_w, y + 2), (label_w + bw, y + bar_h - 4)],
                       fill=_ramp(val / norm), outline=(180, 180, 200))
        draw.text((label_w + bw + 6, y + 2), f"{val:.3f}",
                  fill=(80, 80, 100), font=font)

    return _to_image_tensor(img)
