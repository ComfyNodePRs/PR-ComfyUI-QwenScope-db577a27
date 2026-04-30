"""Capture residuals and run them through an SAE to get features."""

from __future__ import annotations

from comfy_api.latest import io

from .. import runtime
from ..qtypes import QSCOPE_FEATURES, QSCOPE_MODEL, QSCOPE_SAE


class QwenScopeAnalyzeNode(io.ComfyNode):
    """Run a prompt through the model and encode the residual via SAE."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="QwenScopeAnalyze",
            display_name="Analyze Prompt (SAE)",
            category="QwenScope/Capture",
            description=(
                "Run a prompt → capture residual at the SAE's layer → "
                "encode features. Output bundle feeds the visualisation nodes."
            ),
            inputs=[
                QSCOPE_MODEL.Input("model"),
                QSCOPE_SAE.Input("sae"),
                io.String.Input(
                    "prompt", default="The capital of France is", multiline=True,
                ),
                io.Combo.Input(
                    "template", options=["raw", "think", "no_think"], default="raw",
                ),
                io.Int.Input(
                    "top_k", default=64, min=0, max=4096,
                    tooltip="Top-K features kept per token. 0 = all (ReLU only).",
                ),
                io.Boolean.Input("skip_first_token", default=False),
            ],
            outputs=[
                QSCOPE_FEATURES.Output(display_name="features"),
                io.String.Output(display_name="info"),
            ],
        )

    @classmethod
    def execute(cls, model, sae, prompt, template, top_k, skip_first_token) -> io.NodeOutput:
        m = model["model"]
        tok = model["tokenizer"]
        layer = sae["layer"]

        text = runtime.apply_template(prompt, template)
        enc = tok(text, return_tensors="pt")
        input_ids = enc["input_ids"].to(next(m.parameters()).device)

        hidden = runtime.capture_hidden(m, input_ids, layer)
        feats = runtime.encode_features(hidden, sae["sae"], top_k=top_k or None)

        token_strs = tok.convert_ids_to_tokens(input_ids[0].tolist())
        if skip_first_token and len(token_strs) > 1:
            token_strs = token_strs[1:]
            feats = feats[1:]

        bundle = {
            "tokens": token_strs,
            "features": feats.detach().cpu(),
            "layer": layer,
            "model_repo": model["repo_id"],
            "sae_label": sae["entry"].label,
            "d_sae": sae["d_sae"],
        }
        info = (f"layer={layer}  tokens={len(token_strs)}  d_sae={sae['d_sae']}  "
                f"top_k={top_k}  nonzero/tok={float((feats > 0).float().sum(-1).mean()):.1f}")
        print(f"[QwenScope] analyze: {info}")
        return io.NodeOutput(bundle, info)


class QwenScopeCaptureResidualNode(io.ComfyNode):
    """Capture raw residual hidden states without SAE encoding."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="QwenScopeCaptureResidual",
            display_name="Capture Residual",
            category="QwenScope/Capture",
            description="Lower-level hook: capture residual hidden states at one layer.",
            inputs=[
                QSCOPE_MODEL.Input("model"),
                io.String.Input("prompt", default="", multiline=True),
                io.Int.Input("layer", default=12, min=0, max=127),
                io.Combo.Input(
                    "template", options=["raw", "think", "no_think"], default="raw",
                ),
            ],
            outputs=[
                io.Latent.Output(display_name="hidden"),
                io.String.Output(display_name="info"),
            ],
        )

    @classmethod
    def execute(cls, model, prompt, layer, template) -> io.NodeOutput:
        m, tok = model["model"], model["tokenizer"]
        text = runtime.apply_template(prompt, template)
        input_ids = tok(text, return_tensors="pt")["input_ids"].to(next(m.parameters()).device)
        hidden = runtime.capture_hidden(m, input_ids, layer).detach().cpu()
        bundle = {"samples": hidden.unsqueeze(0).unsqueeze(0)}
        info = f"hidden shape={tuple(hidden.shape)} layer={layer}"
        return io.NodeOutput(bundle, info)


NODES = [QwenScopeAnalyzeNode, QwenScopeCaptureResidualNode]
