# ComfyUI-QwenScope

ComfyUI nodes for **[Qwen-Scope](https://huggingface.co/collections/Qwen/qwen-scope)** — Qwen's released sparse-autoencoder (SAE) interpretability tooling for Qwen3 and Qwen3.5 LLMs. Capture residual streams, encode them through layer-specific SAEs, visualise feature activations, and steer generation, all inside a ComfyUI graph.

> SAE interpretability is the practice of decomposing an LLM's residual stream into a sparse dictionary of human-interpretable "features." Qwen-Scope ships pre-trained TopK SAEs for every layer of seven Qwen base models, so you can read what the model is "thinking" at any layer — and nudge it.

## Links

- **Qwen-Scope collection:** <https://huggingface.co/collections/Qwen/qwen-scope>
- **Qwen-Scope explorer (live demo):** <https://huggingface.co/spaces/Qwen/QwenScope>
- **Technical report:** <https://qianwen-res.oss-accelerate.aliyuncs.com/qwen-scope/Qwen_Scope.pdf>
- **ComfyUI:** <https://github.com/comfyanonymous/ComfyUI>

## Supported models / SAEs

All 14 currently released Qwen-Scope packs:

| Family | Base model | Released SAE widths · L0 |
| --- | --- | --- |
| Qwen3.5 | `Qwen/Qwen3.5-2B` | W32K · L0_50 / L0_100 |
| Qwen3.5 | `Qwen/Qwen3.5-9B` | W64K · L0_50 / L0_100 |
| Qwen3.5 | `Qwen/Qwen3.5-27B` | W80K · L0_50 / L0_100 |
| Qwen3.5 (MoE) | `Qwen/Qwen3.5-35B-A3B` | W32K · L0_50  ·  W128K · L0_100 |
| Qwen3 | `Qwen/Qwen3-1.7B-Base` | W32K · L0_50 / L0_100 |
| Qwen3 | `Qwen/Qwen3-8B-Base` | W64K · L0_50 / L0_100 |
| Qwen3 (MoE) | `Qwen/Qwen3-30B-A3B-Base` | W32K · L0_50  ·  W128K · L0_100 |

`L0` is the TopK sparsity (number of non-zero features kept per token); `W` is the SAE dictionary width. Higher `L0` → denser, finer-grained features; higher `W` → larger feature vocabulary.

Pick any of these in the **Load Qwen-Scope SAE** node — the SAE pack is downloaded lazily on first use via `huggingface_hub`.

## Install

Clone into your ComfyUI `custom_nodes/` directory:

```bash
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/Nynxz/ComfyUI-QwenScope
```

Dependencies (`transformers`, `huggingface_hub`, `safetensors`, `Pillow`) are listed in `pyproject.toml` and install with `pip install -e .` if you want them pinned, otherwise ComfyUI's existing torch/PIL stack is enough for everything except `transformers` and `huggingface_hub` (which most ComfyUI installs already have for other nodes).

If you need a HuggingFace token (some repos may be gated), set `HF_TOKEN` in your environment before launching ComfyUI.

## Nodes

All nodes live under the **QwenScope** category in the node menu.

| Category | Node | What it does |
| --- | --- | --- |
| Loaders | **Load Qwen Model** | Load a Qwen base LM + tokenizer from a registry preset or custom HF id. |
| Loaders | **Load Qwen-Scope SAE** | Load one layer of a Qwen-Scope SAE pack (LRU-cached). |
| Capture | **Analyze Prompt (SAE)** | Run a prompt → capture residual at the SAE's layer → encode features. |
| Capture | **Capture Residual** | Lower-level: just capture residual hidden states (no SAE). |
| Inspect | **Feature Heatmap** | Top-K features × tokens, coloured by activation. → IMAGE |
| Inspect | **Token Activation Strip** | Tokens as coloured chips by per-token max or a chosen feature. → IMAGE |
| Inspect | **Top Features** | Bar chart + markdown table of top mean-activation features. → IMAGE + STRING |
| Steer | **Feature → Direction** | Build a steer plan from an SAE feature's decoder vector. |
| Steer | **Residual Steer (custom dir)** | Build a steer plan from any direction tensor. |
| Generate | **Generate (Qwen)** | `model.generate()` with optional steering hooks active. |

## Quick start graph

```
Load Qwen Model ─────────────────────┐
                                     ├──► Analyze ──► Feature Heatmap (IMAGE)
Load Qwen-Scope SAE ─────────────────┘                Token Strip      (IMAGE)
                                                      Top Features    (IMAGE)
                                                                       (STRING)

Load Qwen-Scope SAE ──► Feature → Direction ──► Generate (Qwen) ─► STRING
                         (feature_idx, strength,     ▲
                          layer_spec, normalize)     │
                                                     │
                       Load Qwen Model ──────────────┘
```

### Layer spec syntax

Used by **Feature → Direction** and **Residual Steer** to choose which transformer layers receive the steering injection:

| Spec | Meaning |
| --- | --- |
| `all` | every layer, weight 1.0 |
| `early` / `middle` / `late` | bottom / middle / top third of layers |
| `5` | layer 5 only |
| `5-8` | layers 5 through 8 |
| `5,10-12,15:0.5` | mix of indices and ranges; `:N` overrides per-entry weight |

## Architecture notes

- **SAE storage:** each pack ships as `layer{n}.sae.pt` files (one per transformer layer) holding `W_enc`, `W_dec`, `b_enc`, `b_dec`. The runtime LRU-caches up to 8 layer shards on the SAE device.
- **Hook point:** residual stream after `model.model.layers[layer]` — same convention as the [Qwen-Scope explorer](https://huggingface.co/spaces/Qwen/QwenScope).
- **Feature direction:** taking column `i` of `W_dec` gives a `d_model`-dim vector pointing in the direction the SAE associates with feature `i`. Adding it back to the residual stream during generation is the basic steering recipe.
- **Steering normalisation:** when `normalize=True`, the direction is unit-normed and scaled by `0.3 × mean residual norm × strength`, so `strength` is roughly comparable across layers and prompts.

## Credits

- **Qwen team** for releasing [Qwen-Scope](https://huggingface.co/spaces/Qwen/QwenScope) and the SAE training code.

## License

Apache-2.0.
