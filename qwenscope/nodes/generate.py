"""Generate text from a Qwen model, optionally with residual steering."""

from __future__ import annotations

from contextlib import nullcontext

import torch

from comfy_api.latest import io

from .. import runtime
from ..qtypes import QSCOPE_MODEL, QSCOPE_STEER


class QwenScopeGenerateNode(io.ComfyNode):
    """Standard `model.generate()` with optional steering hooks active."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="QwenScopeGenerate",
            display_name="Generate (Qwen)",
            category="QwenScope/Generate",
            description="Generate text from a Qwen model. Optional steer plan applies hooks.",
            inputs=[
                QSCOPE_MODEL.Input("model"),
                io.String.Input("prompt", default="Once upon a time", multiline=True),
                io.Combo.Input("template", options=["raw", "think", "no_think"], default="raw"),
                io.Int.Input("max_new_tokens", default=128, min=1, max=4096),
                io.Float.Input("temperature", default=0.7, min=0.0, max=2.0, step=0.05),
                io.Float.Input("top_p", default=0.95, min=0.0, max=1.0, step=0.01),
                io.Int.Input("top_k", default=40, min=0, max=1000),
                io.Float.Input("repetition_penalty", default=1.05, min=0.0, max=2.0, step=0.01),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFF),
                io.Boolean.Input("skip_special_tokens", default=True),
                QSCOPE_STEER.Input("steer", optional=True),
            ],
            outputs=[
                io.String.Output(display_name="text"),
                io.String.Output(display_name="info"),
            ],
        )

    @classmethod
    def execute(cls, model, prompt, template, max_new_tokens, temperature, top_p,
                top_k, repetition_penalty, seed, skip_special_tokens, steer=None) -> io.NodeOutput:
        m, tok = model["model"], model["tokenizer"]
        text = runtime.apply_template(prompt, template)
        device = next(m.parameters()).device
        input_ids = tok(text, return_tensors="pt")["input_ids"].to(device)

        if seed:
            torch.manual_seed(seed)

        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=max(temperature, 1e-5),
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            pad_token_id=tok.eos_token_id,
        )

        ctx = nullcontext()
        steer_info = "no steering"
        if steer is not None and steer.get("kind") == "residual":
            num_layers = model["num_layers"]
            base_mask = runtime.parse_layer_spec(steer["layer_spec"], num_layers)
            scaled_mask = {k: v * float(steer["strength"]) for k, v in base_mask.items()}
            ctx = runtime.residual_steering(
                m,
                steer["direction"],
                scaled_mask,
                normalize=steer["normalize"],
                last_token_only=steer["last_token_only"],
            )
            steer_info = (f"steering: {steer['source']}  ×  strength={steer['strength']}  "
                          f"layers={len(base_mask)}/{num_layers}")

        with torch.no_grad(), ctx:
            output_ids = m.generate(input_ids, **gen_kwargs)

        new_ids = output_ids[0, input_ids.shape[1]:]
        text_out = tok.decode(new_ids, skip_special_tokens=skip_special_tokens)
        info = f"{steer_info}\ngenerated {new_ids.shape[0]} new tokens"
        return io.NodeOutput(text_out, info)


NODES = [QwenScopeGenerateNode]
