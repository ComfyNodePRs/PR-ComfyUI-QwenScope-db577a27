"""Steering: build a 'steer plan' from an SAE feature direction."""

from __future__ import annotations

import torch

from comfy_api.latest import io

from .. import clip_bridge, registry, runtime
from ..qtypes import QSCOPE_SAE, QSCOPE_STEER


def _format_dim_mismatch(direction_dim: int, encoder_dim: int) -> str:
    suggested = registry.suggest_for_d_model(encoder_dim)
    if suggested:
        names = "\n".join(f"  - {e.repo_id}" for e in suggested)
        hint = f"\nFor a {encoder_dim}-d encoder, load one of:\n{names}"
    else:
        hint = (f"\nNo registered SAE pack matches d_model={encoder_dim}. "
                "Check the base model's hidden size and load the matching "
                "Qwen-Scope pack.")
    return (
        f"SAE direction is {direction_dim}-d but the CLIP residual is "
        f"{encoder_dim}-d.{hint}"
    )


class QwenScopeFeatureDirectionNode(io.ComfyNode):
    """Pull a single feature's decoder vector from the SAE as a direction."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="QwenScopeFeatureDirection",
            display_name="Feature → Direction",
            category="QwenScope/Steer",
            description="Build a steer plan from an SAE feature's W_dec column.",
            inputs=[
                QSCOPE_SAE.Input("sae"),
                io.Int.Input("feature_idx", default=0, min=0, max=200000),
                io.Float.Input("strength", default=1.0, min=-8.0, max=8.0, step=0.05),
                io.String.Input(
                    "layer_spec", default="middle",
                    tooltip="'all', 'early', 'middle', 'late', or 'a,b-c,d:0.5'-style mask",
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
    def execute(cls, sae, feature_idx, strength, layer_spec,
                normalize, last_token_only) -> io.NodeOutput:
        sae_dict = sae["sae"]
        W_dec = sae_dict.get("W_dec")
        if W_dec is None:
            raise RuntimeError("SAE has no W_dec; cannot derive direction")
        if not (0 <= feature_idx < W_dec.shape[1]):
            raise IndexError(f"feature_idx {feature_idx} out of range [0, {W_dec.shape[1]})")

        direction = W_dec[:, int(feature_idx)].detach().to(dtype=torch.float32, device="cpu")

        plan = {
            "kind": "residual",
            "direction": direction,
            "d_model": int(sae["d_model"]),
            "strength": float(strength),
            "layer_spec": layer_spec,
            "normalize": bool(normalize),
            "last_token_only": bool(last_token_only),
            "source": f"{sae['entry'].label} layer={sae['layer']} feat=#{feature_idx}",
        }
        info = (f"direction from {plan['source']}\n"
                f"strength={strength}  layers={layer_spec}  norm={normalize}  "
                f"last_only={last_token_only}")
        return io.NodeOutput(plan, info)


class QwenScopeResidualSteerNode(io.ComfyNode):
    """Build a steer plan from a custom direction tensor (advanced)."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="QwenScopeResidualSteer",
            display_name="Residual Steer (custom dir)",
            category="QwenScope/Steer",
            description="Build a steer plan from any direction tensor.",
            inputs=[
                io.Latent.Input("direction"),
                io.Float.Input("strength", default=1.0, min=-8.0, max=8.0, step=0.05),
                io.String.Input("layer_spec", default="middle"),
                io.Boolean.Input("normalize", default=True),
                io.Boolean.Input("last_token_only", default=False),
            ],
            outputs=[
                QSCOPE_STEER.Output(display_name="steer"),
                io.String.Output(display_name="info"),
            ],
        )

    @classmethod
    def execute(cls, direction, strength, layer_spec,
                normalize, last_token_only) -> io.NodeOutput:
        d = direction["samples"] if isinstance(direction, dict) else direction
        d = d.detach().to(dtype=torch.float32, device="cpu").reshape(-1)
        plan = {
            "kind": "residual",
            "direction": d,
            "d_model": int(d.shape[0]),
            "strength": float(strength),
            "layer_spec": layer_spec,
            "normalize": bool(normalize),
            "last_token_only": bool(last_token_only),
            "source": f"custom dim={d.shape[0]}",
        }
        info = f"direction dim={d.shape[0]}  strength={strength}  layers={layer_spec}"
        return io.NodeOutput(plan, info)


class QwenScopeSteerCLIPNode(io.ComfyNode):
    """Apply a steer plan to a ComfyUI CLIP text encoder.

    Hooks persist on the returned CLIP so any downstream CLIPTextEncode →
    KSampler chain produces steered conditioning. Re-running this node
    replaces prior hooks. Use Clear CLIP Steering to remove them.
    """

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="QwenScopeSteerCLIP",
            display_name="Steer CLIP",
            category="QwenScope/Steer",
            description=(
                "Install residual-stream steering hooks on a CLIP text "
                "encoder. The returned CLIP feeds straight into "
                "CLIPTextEncode → KSampler for FLUX.2 / Qwen-Image flows."
            ),
            inputs=[
                io.Clip.Input("clip"),
                QSCOPE_STEER.Input("steer"),
            ],
            outputs=[
                io.Clip.Output(display_name="clip"),
                io.String.Output(display_name="info"),
            ],
        )

    @classmethod
    def execute(cls, clip, steer) -> io.NodeOutput:
        if steer.get("kind") != "residual":
            raise RuntimeError(f"unsupported steer kind: {steer.get('kind')}")

        layers = clip_bridge.discover_layers(clip)
        if layers is None:
            raise RuntimeError(
                "Could not find transformer layers inside this CLIP.\n"
                + clip_bridge.diagnose(clip)
            )

        encoder_dim = clip_bridge.discover_hidden_size(clip)
        direction_dim = int(steer["direction"].shape[0])
        if encoder_dim is not None and encoder_dim != direction_dim:
            raise RuntimeError(_format_dim_mismatch(direction_dim, encoder_dim))

        # Replace any previously installed QwenScope hooks on this CLIP.
        prior = getattr(clip, "_qscope_steer_handles", None)
        if prior:
            runtime.remove_hooks(prior)

        base_mask = runtime.parse_layer_spec(steer["layer_spec"], len(layers))
        scaled_mask = {k: v * float(steer["strength"]) for k, v in base_mask.items()}

        handles = runtime.install_steering_hooks(
            layers, steer["direction"], scaled_mask,
            normalize=steer["normalize"],
            last_token_only=steer["last_token_only"],
        )
        clip._qscope_steer_handles = handles

        info = (f"steered CLIP: {steer['source']}  ×  strength={steer['strength']}\n"
                f"layers active: {len(handles)}/{len(layers)}  "
                f"spec='{steer['layer_spec']}'")
        print(f"[QwenScope] {info}")
        return io.NodeOutput(clip, info)


class QwenScopeClearCLIPSteeringNode(io.ComfyNode):
    """Remove any QwenScope steering hooks previously installed on a CLIP."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="QwenScopeClearCLIPSteering",
            display_name="Clear CLIP Steering",
            category="QwenScope/Steer",
            description="Remove all QwenScope hooks from a CLIP, restoring vanilla behaviour.",
            inputs=[io.Clip.Input("clip")],
            outputs=[
                io.Clip.Output(display_name="clip"),
                io.String.Output(display_name="info"),
            ],
        )

    @classmethod
    def execute(cls, clip) -> io.NodeOutput:
        handles = getattr(clip, "_qscope_steer_handles", None)
        n = len(handles) if handles else 0
        if handles:
            runtime.remove_hooks(handles)
            clip._qscope_steer_handles = []
        info = f"removed {n} steering hooks"
        return io.NodeOutput(clip, info)


NODES = [
    QwenScopeFeatureDirectionNode,
    QwenScopeResidualSteerNode,
    QwenScopeSteerCLIPNode,
    QwenScopeClearCLIPSteeringNode,
]
