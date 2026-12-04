# Qwen4-35B-A3B on an RTX 5090 in a Mac dock (TensorFold, MTP drafting)

Measured by ThinkOff on one machine, 4 to 5 Dec 2026.

![Results card](card.png)

## Result

| Setup | Streams | tok/s per stream | tok/s total |
|---|---|---|---|
| TensorFold PR 6286 engine (bring-up) | 1 | 32 to 33 | 32 to 33 |
| flashnext engine, no drafting | 1 | 61 | 61 |
| flashnext engine, no drafting | 8 | 37 | 295 |
| flashnext engine, MTP drafting | 1 | 96 | 96 |
| flashnext engine, MTP drafting | 2 | 81 | 162 |
| flashnext engine, MTP drafting | 4 | 64 | 255 |
| flashnext engine, MTP drafting | 8 | 41 | 330 |

1024-token prose, temp 0.7, top_k 20, chat with thinking, 32K context, fp8 KV cache.
Card memory 22.6 GiB with drafting (21.7 without), load 30 s, first token 0.1 s on one stream.
Drafting is checked lossless: greedy answers identical to drafting off on 5 of 5 prompts (scripts/greedy.py).

## Hardware and software

- Apple M5 Max MacBook, RTX 5090 32 GB in a dock, driven through the macuda shim (libtinynv + tfcuda).
- TensorFold plus Mia's Qwen4 recipe patch for sm_120 cards, at the base commit her recipe pins. Her recipe is hers to share: ask her for it. Nothing from it is copied here.
- CUDA kernels compiled for sm_120 on a Linux machine with nvcc (compile only), embedded with `zig build -Dgpu=sm_120 -Dfatbins=<dir> -Doptimize=fast` (Zig 0.17).
- Checkpoint: Qwen4-35B-A3B TFQ-Ultra (TFQ5 4-bit, 47 GB on disk).

## Steps that were specific to this setup

1. One source change for the Mac driver layer: `lateCtl` in `zig/src/families/flashnext/cuda_mtp_ops.zig` writes its control word with four `cuMemsetD8Async` calls, because libtinynv has no 32-bit pattern fill.
2. Draft head: the TFQ-Ultra checkpoint stores the MTP experts as stacked BF16, which the flashnext head loader does not read. `scripts/build_head.py <checkpoint> <new folder>` converts them to per-expert block-FP8 tensors (128 x 128 blocks, E4M3 codes, f32 scale) and builds a folder of links with an edited index. No extra download.
3. Drafting and precision switches: use the values from her recipe's configuration. `scripts/restart.sh` passes through whatever `TF_FLASHNEXT_*` switches you export. What we set ourselves: `--kv-cache fp8 --context 32768 --parallel 8`, memory reserve 1 GiB, prompt chunk 2048.
4. Required on the Mac driver layer: `TF_FLASHNEXT_WINDOW_GRAPH=0 TF_FLASHNEXT_DECODE_GRAPH=0 TF_FLASHNEXT_GRAPH_TAIL=0 TF_FLASHNEXT_KEEP_LATE=0`. With window graphs on the text turns to garbage; with only window graphs off the text reads fine but differs from drafting off. Always run the greedy comparison before trusting a drafting speed.

## Open points

- Which of the graph paths is at fault in the shim is not found yet; fixing it should add speed.
- 64K context and vision are not measured here.
- For comparison, Mia reports 203 tok/s single stream on an RTX PRO 6000 with the FP8 weights (38 GiB, does not fit 32 GB).

Credit: Mia (MiaAI-Lab) for the Qwen4 TensorFold recipe; TensorFold and macuda authors.
