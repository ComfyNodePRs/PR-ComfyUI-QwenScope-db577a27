"""Train and combine concept directions (lenses) for steering."""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from comfy_api.latest import io

from .. import clip_bridge, lens as lens_io
from ..qtypes import QSCOPE_STEER


def _parse_lines(text: str) -> list[str]:
    return [line.strip() for line in (text or "").splitlines() if line.strip()]


def _resolve_layer(layer_arg: int, num_layers: int) -> int:
    if layer_arg < 0:
        return max(0, num_layers + layer_arg)
    return min(layer_arg, num_layers - 1)


def _capture_pooled(clip, prompt: str, layers: list, layer_idx: int) -> torch.Tensor:
    """Mean-pool the residual at `layer_idx` over all token positions."""
    buf: dict = {}

    def hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        if torch.is_tensor(h):
            buf["h"] = h.detach()[0].to(dtype=torch.float32, device="cpu")

    handle = layers[layer_idx].register_forward_hook(hook)
    try:
        _toks, ids = clip_bridge.encode_for_capture(clip, prompt)
        clip_bridge.run_forward(clip, ids)
    finally:
        handle.remove()
    if "h" not in buf:
        raise RuntimeError(f"forward did not invoke layer {layer_idx}")
    return buf["h"].mean(dim=0)        # [d_model]


def _train_contrastive(pos: torch.Tensor, neg: torch.Tensor,
                       steps: int, lr: float, beta: float) -> torch.Tensor:
    """Bradley-Terry margin loss on (pos − neg) @ unit_direction.

    ComfyUI runs nodes inside `torch.inference_mode()`, which marks tensors
    as inference tensors that cannot participate in autograd. We escape
    that here so we can actually optimise the direction parameter.
    """
    with torch.inference_mode(False), torch.enable_grad():
        # .detach().clone() turns inference tensors into regular ones.
        pos = pos.detach().clone().float()
        neg = neg.detach().clone().float()
        if torch.isnan(pos).any() or torch.isnan(neg).any():
            raise RuntimeError("captured embeddings contain NaN — check that no "
                               "Steer CLIP hooks are active (run Clear CLIP Steering)")
        diff = pos.mean(dim=0) - neg.mean(dim=0)
        if diff.norm() < 1e-6:
            print("[QwenScope] WARNING: pos and neg means are nearly identical; "
                  "falling back to random init. Try more diverse prompt pairs.")
            diff = torch.randn_like(diff) * 0.01
        init = F.normalize(diff, dim=0)
        direction = torch.nn.Parameter(init.clone())
        opt = torch.optim.Adam([direction], lr=lr)
        for step in range(steps):
            unit = F.normalize(direction, dim=0)
            margins = (pos - neg) @ unit
            # logsigmoid is the numerically stable form of log(sigmoid(.)).
            # Plain log(sigmoid(big_negative)) underflows to -inf, which
            # detonates Adam — easy to hit at last-layer residual scales.
            loss = -F.logsigmoid(beta * margins).mean()
            if torch.isnan(loss) or torch.isinf(loss):
                raise RuntimeError(
                    f"loss became NaN/Inf at step {step} — try lower beta or lr"
                )
            opt.zero_grad()
            loss.backward()
            opt.step()
            # Keep direction on the unit sphere so optimiser stays well-conditioned.
            with torch.no_grad():
                direction.data = F.normalize(direction.data, dim=0)
            if step % max(1, steps // 5) == 0 or step == steps - 1:
                print(f"[QwenScope] train  step {step+1:4d}/{steps}  "
                      f"loss={loss.item():.4f}  margin_mean={margins.mean().item():+.3f}")
        return F.normalize(direction.detach().cpu(), dim=0)


class QwenScopeTrainContrastiveLensNode(io.ComfyNode):
    """Train a concept direction from positive / negative prompt pairs.

    Capture mean-pooled residuals at one layer, then optimise a unit
    vector that maximally separates positives from negatives. Works with
    any ComfyUI CLIP — fp16/bf16/fp8mixed/fp4mixed all fine.
    """

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="QwenScopeTrainContrastiveLens",
            display_name="Train Lens (Contrastive)",
            category="QwenScope/Train",
            description=(
                "Train a steering direction from text pairs. Provide N "
                "positive and N negative prompts (one per line, equal counts). "
                "Outputs a steer plan ready for Steer Conditioning / Steer CLIP."
            ),
            inputs=[
                io.Clip.Input("clip"),
                io.String.Input(
                    "positive_texts", default="", multiline=True,
                    tooltip="Texts that EMBODY the concept (one per line).",
                ),
                io.String.Input(
                    "negative_texts", default="", multiline=True,
                    tooltip="Neutral / opposite texts (same count as positives).",
                ),
                io.Int.Input(
                    "layer", default=-1, min=-128, max=127,
                    tooltip=(
                        "Layer to capture residuals at. -1 = last layer "
                        "(use this if you'll apply via Steer Conditioning). "
                        "Middle layers (e.g. half of total) work well for "
                        "Steer CLIP at the same layer."
                    ),
                ),
                io.Int.Input("steps", default=500, min=50, max=10000, step=50),
                io.Float.Input("lr", default=1e-2, min=1e-4, max=1e-1, step=1e-4),
                io.Float.Input(
                    "beta", default=50.0, min=1.0, max=200.0, step=1.0,
                    tooltip="Margin sharpness in the BT loss. Higher = sharper boundary.",
                ),
                io.Float.Input("strength", default=1.0, min=-8.0, max=8.0, step=0.05),
                io.String.Input(
                    "save_name", default="", optional=True,
                    tooltip="If set, also save to lenses/qwenscope/<save_name>.safetensors.",
                ),
            ],
            outputs=[
                QSCOPE_STEER.Output(display_name="steer"),
                io.String.Output(display_name="report"),
            ],
        )

    @classmethod
    def execute(cls, clip, positive_texts, negative_texts, layer, steps, lr,
                beta, strength, save_name="") -> io.NodeOutput:
        pos_lines = _parse_lines(positive_texts)
        neg_lines = _parse_lines(negative_texts)
        if not pos_lines or not neg_lines:
            raise ValueError("provide both positive and negative texts (one per line)")
        if len(pos_lines) != len(neg_lines):
            raise ValueError(
                f"positive/negative counts differ: {len(pos_lines)} vs {len(neg_lines)}"
            )

        layers = clip_bridge.discover_layers(clip)
        if layers is None:
            raise RuntimeError(
                "Could not find transformer layers inside this CLIP.\n"
                + clip_bridge.diagnose(clip)
            )
        layer_idx = _resolve_layer(layer, len(layers))

        t0 = time.time()
        print(f"[QwenScope] capturing {len(pos_lines)} pos + {len(neg_lines)} neg "
              f"at layer {layer_idx}/{len(layers)-1}")
        pos = torch.stack([_capture_pooled(clip, p, layers, layer_idx) for p in pos_lines])
        neg = torch.stack([_capture_pooled(clip, p, layers, layer_idx) for p in neg_lines])

        print(f"[QwenScope] training direction  d_model={pos.shape[1]}  "
              f"steps={steps}  lr={lr}  beta={beta}")
        direction = _train_contrastive(pos, neg, steps=steps, lr=lr, beta=beta)
        if torch.isnan(direction).any() or torch.isinf(direction).any():
            raise RuntimeError("trained direction contains NaN/Inf — bad training run, "
                               "try fewer steps, lower lr, or different prompt pairs")
        elapsed = time.time() - t0

        plan = {
            "kind": "residual",
            "direction": direction,
            "d_model": int(direction.shape[0]),
            "strength": float(strength),
            "layer_spec": str(layer_idx),
            "normalize": True,
            "last_token_only": False,
            "source": (f"contrastive layer={layer_idx} pairs={len(pos_lines)} "
                       f"steps={steps}"),
        }

        report_lines = [
            f"Trained contrastive lens in {elapsed:.1f}s",
            f"  layer={layer_idx}/{len(layers)-1}  d_model={direction.shape[0]}",
            f"  pairs={len(pos_lines)}  steps={steps}  beta={beta}",
            f"  ‖direction‖={direction.norm().item():.4f}",
        ]
        if save_name.strip():
            path = lens_io.save(direction, name=save_name.strip(), metadata={
                "source": plan["source"],
                "d_model": direction.shape[0],
                "default_strength": strength,
                "default_layer_spec": str(layer_idx),
                "format": "qwenscope.lens.v1",
                "training": "contrastive",
                "n_pairs": len(pos_lines),
                "steps": steps,
                "beta": beta,
            })
            report_lines.append(f"  saved → {path}")
        report = "\n".join(report_lines)
        print(f"[QwenScope] {report}")
        return io.NodeOutput(plan, report)


class QwenScopeCombineLensesNode(io.ComfyNode):
    """Sum weighted lenses into a single steer plan.

    Useful for compositions like `0.8 × cinematic + 0.5 × moody − 0.3 × bland`.
    All inputs must share the same `d_model`.
    """

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="QwenScopeCombineLenses",
            display_name="Combine Lenses",
            category="QwenScope/Lens",
            description=(
                "Sum up to four weighted steer plans into one. The result "
                "is unit-normalised so `strength` on the output behaves "
                "the same as on a single lens."
            ),
            inputs=[
                QSCOPE_STEER.Input("lens_a"),
                io.Float.Input("weight_a", default=1.0, min=-8.0, max=8.0, step=0.05),
                QSCOPE_STEER.Input("lens_b", optional=True),
                io.Float.Input("weight_b", default=1.0, min=-8.0, max=8.0, step=0.05),
                QSCOPE_STEER.Input("lens_c", optional=True),
                io.Float.Input("weight_c", default=0.0, min=-8.0, max=8.0, step=0.05),
                QSCOPE_STEER.Input("lens_d", optional=True),
                io.Float.Input("weight_d", default=0.0, min=-8.0, max=8.0, step=0.05),
                io.Float.Input("strength", default=1.0, min=-8.0, max=8.0, step=0.05),
            ],
            outputs=[
                QSCOPE_STEER.Output(display_name="steer"),
                io.String.Output(display_name="info"),
            ],
        )

    @classmethod
    def execute(cls, lens_a, weight_a, lens_b=None, weight_b=1.0,
                lens_c=None, weight_c=0.0, lens_d=None, weight_d=0.0,
                strength=1.0) -> io.NodeOutput:
        plans = [(lens_a, weight_a)]
        for lens, weight in ((lens_b, weight_b), (lens_c, weight_c), (lens_d, weight_d)):
            if lens is not None and abs(weight) > 1e-6:
                plans.append((lens, weight))

        d_model = int(plans[0][0]["d_model"])
        for p, _ in plans[1:]:
            if int(p["d_model"]) != d_model:
                raise ValueError(
                    f"lens d_models don't match: {d_model} vs {p['d_model']}"
                )

        combined = torch.zeros(d_model, dtype=torch.float32)
        sources = []
        for p, w in plans:
            combined = combined + float(w) * p["direction"].float()
            sources.append(f"{w:+.2f}·({p.get('source', '?')})")

        norm = combined.norm()
        if norm > 1e-6:
            combined = combined / norm

        plan = {
            "kind": "residual",
            "direction": combined,
            "d_model": d_model,
            "strength": float(strength),
            "layer_spec": plans[0][0].get("layer_spec", "middle"),
            "normalize": True,
            "last_token_only": bool(plans[0][0].get("last_token_only", False)),
            "source": "combine: " + " ".join(sources),
        }
        info = (f"combined {len(plans)} lens(es), d_model={d_model}\n"
                + plan["source"])
        return io.NodeOutput(plan, info)


NODES = [QwenScopeTrainContrastiveLensNode, QwenScopeCombineLensesNode]
