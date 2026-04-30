"""Generate text from a Qwen model, optionally with residual steering."""

from __future__ import annotations

import torch
from contextlib import nullcontext

from .. import runtime


class QwenScopeGenerate:
    """Standard `model.generate()` with optional steering hooks active."""

    CATEGORY = "QwenScope/Generate"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("text", "info")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("QSCOPE_MODEL",),
                "prompt": ("STRING", {"multiline": True, "default": "Once upon a time"}),
                "template": (["raw", "think", "no_think"], {"default": "raw"}),
                "max_new_tokens": ("INT", {"default": 128, "min": 1, "max": 4096}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.05}),
                "top_p": ("FLOAT", {"default": 0.95, "min": 0.0, "max": 1.0, "step": 0.01}),
                "top_k": ("INT", {"default": 40, "min": 0, "max": 1000}),
                "repetition_penalty": ("FLOAT", {"default": 1.05, "min": 0.0, "max": 2.0, "step": 0.01}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFF}),
                "skip_special_tokens": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "steer": ("QSCOPE_STEER",),
            },
        }

    def run(self, model, prompt, template, max_new_tokens, temperature, top_p,
            top_k, repetition_penalty, seed, skip_special_tokens, steer=None):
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

        # Build hook context if a steer plan is attached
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
        return (text_out, info)


NODE_CLASS_MAPPINGS = {
    "QwenScopeGenerate": QwenScopeGenerate,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "QwenScopeGenerate": "Generate (Qwen)",
}
