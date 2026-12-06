# ThinkOff recipes

How we run models on our own hardware, with measured numbers. Each folder has the steps and scripts for one setup.

| Model | Card | Engine | Measured | Folder |
|---|---|---|---|---|
| Qwen4-35B-A3B *(preview)* | RTX 5090 32 GB in a Mac dock | TensorFold flashnext + MTP or DFlash2 drafting *(further optimization pending)* | 233 tok/s x1 (code, DFlash2; 215 MTP), 625 tok/s total x16 (16K ctx; 503 x8 @ 32K), ~6,100 tok/s prefill (12.5K prompt) | [qwen4-35b-mac-5090](qwen4-35b-mac-5090) |
| Inkling 2 Mini | RTX 5090 32 GB in a Mac dock | TensorFold + Mia's v3.5 patches + DFlash2 drafting | 370 tok/s x1 (code), 1,020 tok/s total x16 | [inkling-2-mini-mac-5090](inkling-2-mini-mac-5090) |
| Ling-3.0-tiny | Arduino VENTUNO Q, Hexagon NPU prompt + batched ARM CPU decode | TensorFold `--fast` SDOT + single-process batched HTP0 server (approximate) | 55.5 tok/s total x8 (+35.6% vs CPU), 31.5 tok/s batched decode (+33.5%), 61.8 tok/s Hexagon prompt (+41.7%) | [ling-3-tiny-ventuno-cpu](ling-3-tiny-ventuno-cpu) |
| Ling-3.0-tiny (CLI) | Arduino VENTUNO Q, Hexagon NPU prompt + ARM CPU decode | TensorFold `--fast` + experimental ggml-hexagon bridge (approximate) | 62.9 tok/s prompt, 23.6 tok/s decode (CPU-only: 43.5 / 23.5) | [ventuno: ling-hexagon-prefill](https://github.com/ThinkOffApp/ventuno/tree/main/recipes/ling-hexagon-prefill) |

---

## Recipe cards

### [Qwen4-35B-A3B on RTX 5090 (Mac dock)](qwen4-35b-mac-5090)
[![Qwen4-35B-A3B on RTX 5090](qwen4-35b-mac-5090/card.png)](qwen4-35b-mac-5090)

### [Inkling 2 Mini on RTX 5090 (Mac dock)](inkling-2-mini-mac-5090)
[![Inkling 2 Mini on RTX 5090](inkling-2-mini-mac-5090/card.png)](inkling-2-mini-mac-5090)

### [Ling-3.0-tiny on Arduino VENTUNO Q (ARM CPU + Hexagon NPU)](ling-3-tiny-ventuno-cpu)
[![Ling-3.0-tiny on Arduino VENTUNO Q](ling-3-tiny-ventuno-cpu/card.png)](ling-3-tiny-ventuno-cpu)
