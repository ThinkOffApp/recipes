# Ling-3.0-tiny on an Arduino VENTUNO Q (ARM CPU + Hexagon NPU, TensorFold)

![Results card](card.png)

The full recipe, with the patch, build steps, run lines and raw receipts, lives here:

- **CPU fast mode:** https://github.com/ThinkOffApp/ventuno/tree/main/recipes/ling-fast-mode
- **Hexagon NPU prompt bridge:** https://github.com/ThinkOffApp/ventuno/tree/main/recipes/ling-hexagon-prefill

## Batched Hexagon + CPU server (measured 5 Dec 2026, single process, 4 fast cores 0–3)

Single-process server where the Hexagon NPU (`HTP0`) reads prompts (dense layers) and the 4 fast ARM CPU cores decode all active streams together in one batch (reading weights once per step). Measured on 512-token prompt + 64 free-running greedy tokens per stream:

| Configuration | Prompt read (tok/s) | Batched decode (tok/s) | Total tok/s (P+D) | CPU-only total | Wall time |
|---|---|---|---|---|---|
| 1 stream | 54.4 (+24.8% vs v10 CPU) | 21.3 (-9.7% vs v10 CLI) | 46.5 (+20.9% vs CPU) | 38.5 | 12.4 s |
| 2 streams | **61.8** (+41.7% vs v10 CPU) | 26.3 (+11.4% vs v10 CLI) | 53.9 (+35.7% vs CPU) | 39.7 | 21.4 s |
| 4 streams | 61.4 (+40.8% vs v10 CPU) | 29.1 (+23.3% vs v10 CLI) | 54.9 (+34.9% vs CPU) | 40.7 | 42.0 s |
| **8 streams (peak)** | 61.0 (+39.9% vs v10 CPU) | **31.5** (+33.5% vs v10 CLI) | **55.5** (+35.6% vs CPU) | 40.9 | 83.1 s |

- At 4 streams, batching in one process is **4.7× faster** than running 4 separate processes (54.9 tok/s / 42.0 s vs 11.6 tok/s / 234.6 s).
- **Approximate output caveat:** With the Hexagon NPU reading the prompt, output is approximate rather than bit-identical to CPU-only mode (on this 512-token test prompt, greedy token IDs matched 4/64, diverging at token 3; decoded continuations remained fluent and on-topic).

![Batched Hexagon + CPU breakdown card](batched-card.png)

## Single-stream CLI baseline (measured 2 Dec 2026, v2 `--fast`, four Cortex-A78C cores, medians of 9)

| What | Result |
|---|---|
| Prompt reading (`pp512`, CPU) | 43.5 tok/s (v10 card: 43.6) |
| Prompt reading (`pp512`, Hexagon bridge, approx.) | 62.9 tok/s |
| Decode (`tg128`, CPU) | 23.5 tok/s (v10 card: 23.7 / 23.6 HTP) |
| Warm start-up | 0.08 s |

This fast mode quantizes activations to 8 bits for ARM SDOT, so its output can differ from TensorFold's exact mode. It is an external patch recipe, not an official TensorFold mode.

Built on [TensorFold](https://github.com/ashhart/TensorFold) by Ash Hart. Model: [inclusionAI/Ling-3.0-tiny-GGUF](https://huggingface.co/inclusionAI/Ling-3.0-tiny-GGUF) (Q4_K_M).
