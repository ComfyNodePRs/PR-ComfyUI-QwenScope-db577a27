"""Save / load steer plans as reusable lens files."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from comfy_api.latest import io

from .. import lens as lens_io
from ..qtypes import QSCOPE_STEER


class QwenScopeSaveLensNode(io.ComfyNode):
    """Persist a steer plan to disk so it can be reloaded across workflows."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="QwenScopeSaveLens",
            display_name="Save Lens",
            category="QwenScope/Lens",
            description=(
                "Write a steer plan to lenses/qwenscope/<name>.safetensors. "
                "The direction + key parameters are stored so the lens "
                "behaves identically when loaded later."
            ),
            inputs=[
                QSCOPE_STEER.Input("steer"),
                io.String.Input(
                    "name", default="my_lens",
                    tooltip=".safetensors extension is added automatically.",
                ),
            ],
            outputs=[
                QSCOPE_STEER.Output(display_name="steer"),
                io.String.Output(display_name="path"),
            ],
        )

    @classmethod
    def execute(cls, steer, name) -> io.NodeOutput:
        meta = {
            "source": steer.get("source", ""),
            "d_model": steer.get("d_model", ""),
            "default_strength": steer.get("strength", 1.0),
            "default_layer_spec": steer.get("layer_spec", ""),
            "normalize": steer.get("normalize", True),
            "last_token_only": steer.get("last_token_only", False),
            "format": "qwenscope.lens.v1",
        }
        path = lens_io.save(steer["direction"], name=name, metadata=meta)
        print(f"[QwenScope] saved lens → {path}")
        return io.NodeOutput(steer, path)


class QwenScopeLoadLensNode(io.ComfyNode):
    """Load a saved lens and turn it into a steer plan."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        files = ["None"] + lens_io.discover()
        return io.Schema(
            node_id="QwenScopeLoadLens",
            display_name="Load Lens",
            category="QwenScope/Lens",
            description=(
                "Read a .safetensors / .pt lens from lenses/. The lens's "
                "stored defaults can be overridden here."
            ),
            inputs=[
                io.Combo.Input("lens", options=files, default=files[0]),
                io.String.Input(
                    "custom_path", default="", optional=True,
                    tooltip="Absolute path; overrides the dropdown if set.",
                ),
                io.Float.Input("strength", default=1.0, min=-8.0, max=8.0, step=0.05),
                io.String.Input(
                    "layer_spec", default="middle",
                    tooltip="Used by Steer CLIP. Steer Conditioning ignores this.",
                ),
                io.Boolean.Input("normalize", default=True),
                io.Boolean.Input("last_token_only", default=False),
            ],
            outputs=[
                QSCOPE_STEER.Output(display_name="steer"),
                io.String.Output(display_name="info"),
            ],
        )

    @classmethod
    def execute(cls, lens, custom_path, strength,
                layer_spec, normalize, last_token_only) -> io.NodeOutput:
        path = custom_path.strip() or (None if lens == "None" else lens_io.resolve(lens))
        if not path:
            raise FileNotFoundError(
                "No lens selected. Pick one from the dropdown or set custom_path."
            )
        if not (path == custom_path or lens_io.resolve(lens) == path):
            # custom_path absolute — already validated by caller
            pass

        direction, meta = lens_io.load(path)
        plan = {
            "kind": "residual",
            "direction": direction,
            "d_model": int(direction.shape[0]),
            "strength": float(strength),
            "layer_spec": layer_spec,
            "normalize": bool(normalize),
            "last_token_only": bool(last_token_only),
            "source": meta.get("source") or f"lens:{path}",
        }
        info = (f"loaded lens dim={direction.shape[0]}\n"
                f"path={path}\n"
                f"meta={ {k: v for k, v in meta.items() if k != 'source'} }")
        return io.NodeOutput(plan, info)


class QwenScopeSteerConditioningNode(io.ComfyNode):
    """Apply a steer plan directly to CONDITIONING (post-CLIPTextEncode).

    Cleaner than Steer CLIP for most workflows: no hooks, no per-forward
    overhead, runs once on the encoded tensor. Use Steer CLIP only when
    you specifically need multi-layer residual interventions.
    """

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="QwenScopeSteerConditioning",
            display_name="Steer Conditioning",
            category="QwenScope/Steer",
            description=(
                "Add a steer direction to CONDITIONING. Slot between "
                "CLIPTextEncode and KSampler. Same recipe as ConceptSteer "
                "but powered by Qwen-Scope SAE features."
            ),
            inputs=[
                io.Conditioning.Input("conditioning"),
                QSCOPE_STEER.Input("steer"),
                io.Boolean.Input(
                    "active_tokens_only", default=True,
                    tooltip="Only modify non-padding tokens (norm > 0.01).",
                ),
            ],
            outputs=[
                io.Conditioning.Output(display_name="conditioning"),
                io.String.Output(display_name="info"),
            ],
        )

    @classmethod
    def execute(cls, conditioning, steer, active_tokens_only) -> io.NodeOutput:
        if steer is None or steer.get("kind") != "residual":
            return io.NodeOutput(conditioning, "no-op (no steer plan)")

        direction = steer["direction"]
        strength = float(steer["strength"])
        normalize = bool(steer["normalize"])
        if abs(strength) < 1e-6:
            return io.NodeOutput(conditioning, "no-op (strength ~ 0)")

        if torch.isnan(direction).any() or torch.isinf(direction).any():
            print("[QwenScope] ERROR: lens direction has NaN/Inf — passing through unsteered.")
            return io.NodeOutput(conditioning, "ERROR: NaN/Inf in direction; not applied")

        out_cond = []
        cond_dim = None
        for entry in conditioning:
            cond_tensor = entry[0]                     # [B, tokens, dim]
            extra = entry[1] if len(entry) > 1 else {}
            cond_dim = cond_tensor.shape[-1]
            device, dtype = cond_tensor.device, cond_tensor.dtype

            d = _project(direction, cond_dim).to(device=device, dtype=dtype)
            unit = F.normalize(d, dim=0)

            if normalize:
                token_norms = cond_tensor.norm(dim=-1)
                active = token_norms > 0.01
                avg_norm = token_norms[active].mean() if active.any() else token_norms.mean()
                delta = strength * 0.3 * avg_norm * unit
            else:
                delta = strength * d

            delta = delta.unsqueeze(0).unsqueeze(0)    # [1, 1, dim]

            steered = cond_tensor.clone()
            if active_tokens_only:
                mask = (cond_tensor.norm(dim=-1, keepdim=True) > 0.01).to(dtype)
                steered = steered + delta * mask
            else:
                steered = steered + delta

            if torch.isnan(steered).any() or torch.isinf(steered).any():
                print("[QwenScope] ERROR: steered conditioning has NaN/Inf — passing "
                      "through unsteered. Try lower strength or normalize=True.")
                return io.NodeOutput(conditioning,
                                     "ERROR: NaN/Inf after steering; not applied")
            out_cond.append([steered, extra])

        info = (f"steered conditioning dim={cond_dim} × strength={strength}\n"
                f"source={steer.get('source', '?')}")
        print(f"[QwenScope] {info}")
        return io.NodeOutput(out_cond, info)


def _project(direction: torch.Tensor, target_dim: int) -> torch.Tensor:
    src_dim = int(direction.shape[0])
    if src_dim == target_dim:
        return direction.float()
    if src_dim < target_dim:
        padded = torch.zeros(target_dim, dtype=torch.float32)
        padded[:src_dim] = direction.float()
        return padded
    return direction[:target_dim].float()


NODES = [
    QwenScopeSaveLensNode,
    QwenScopeLoadLensNode,
    QwenScopeSteerConditioningNode,
]
