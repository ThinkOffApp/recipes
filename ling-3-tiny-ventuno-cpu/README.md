# Ling-3.0-tiny on an Arduino VENTUNO Q (ARM CPU fast mode, TensorFold)

The full recipe, with the patch, build steps, run lines and raw receipts, lives here:

**https://github.com/ThinkOffApp/ventuno/tree/main/recipes/ling-fast-mode**

## Summary (measured 2 Dec 2026, v2 `--fast`, four Cortex-A78C cores, medians of 9)

| What | Result |
|---|---|
| Prompt reading (`pp512`) | 43.5 tok/s |
| Decode (`tg128`) | 23.5 tok/s |
| Warm start-up | 0.08 s |

This fast mode quantizes activations to 8 bits for ARM SDOT, so its output can differ from TensorFold's exact mode. It is an external patch recipe, not an official TensorFold mode.

Built on [TensorFold](https://github.com/ashhart/TensorFold) by Ash Hart. Model: [inclusionAI/Ling-3.0-tiny-GGUF](https://huggingface.co/inclusionAI/Ling-3.0-tiny-GGUF) (Q4_K_M).
