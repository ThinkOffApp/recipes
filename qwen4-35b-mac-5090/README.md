# Qwen4-35B-A3B on an RTX 5090 in a Mac dock (TensorFold, MTP drafting)

Measured by ThinkOff on one machine, 4 to 5 Dec 2026.

Latest, 5 Dec: 204 tok/s on one stream for a short code answer (128 tokens) with the DFlash2 drafter, output identical to drafting off on 5 test prompts; 152 tok/s on one stream and 399 tok/s total on eight with MTP drafting (1024-token prose, medians of 7 runs). These come from builds not published yet; the steps below are for the earlier 135 / 382 build and will be updated.

![Results card](card.png)

## Result

| Setup | Streams | tok/s per stream | tok/s total |
|---|---|---|---|
| TensorFold PR 6286 engine (bring-up) | 1 | 32 to 33 | 32 to 33 |
| flashnext engine, no drafting | 1 | 61 | 61 |
| flashnext engine, no drafting | 8 | 37 | 295 |
| flashnext engine, MTP drafting, split expert kernel | 1 | 135 | 135 |
| flashnext engine, MTP drafting, split expert kernel | 2 | 110 | 220 |
| flashnext engine, MTP drafting, split expert kernel | 4 | 77 | 309 |
| flashnext engine, MTP drafting, split expert kernel | 8 | 48 | 382 |

Drafting rows are medians of 12 runs each. Earlier the same night, before the last two steps below: 96 / 162 / 255 / 330 tok/s total, then 119 / 199 / 302 / 364 after the control-word change.

1024-token prose, temp 0.7, top_k 20, chat with thinking, 32K context, fp8 KV cache.
Card memory 22.6 GiB with drafting (21.7 without), load 30 s, first token 0.1 s on one stream; memory and load time were measured before the split kernel and not re-measured after it.
Drafting is checked lossless: greedy answers identical to drafting off on 5 of 5 prompts (scripts/greedy.py), in 48 of 48 checks between mixed loads on the current build.

## Hardware and software

- Apple M5 Max MacBook, RTX 5090 32 GB in a dock, driven through the macuda shim (libtinynv + tfcuda).
- TensorFold at commit df7412d4 plus Mia's Qwen4 sm_120 recipe patch (her repository is private; ask her for it, it is not copied here).
- CUDA kernels compiled for sm_120 on a Linux machine with nvcc (compile only), embedded with `zig build -Dgpu=sm_120 -Dfatbins=<dir> -Doptimize=fast` (Zig 0.17).
- Checkpoint: Qwen4-35B-A3B TFQ-Ultra (TFQ5 4-bit, 47 GB on disk).

## Steps that were specific to this setup

1. One source change for the Mac driver layer: `lateCtl` in `zig/src/families/flashnext/cuda_mtp_ops.zig` writes its control word with a 4-byte `cuMemcpyHtoDAsync` from a small host ring instead of `cuMemsetD32Async` (libtinynv has no 32-bit pattern fill). The first version used four `cuMemsetD8Async` calls; the copy removed sync stops and took one stream from 96 to 119 tok/s.
2. Split expert kernel (by codexmb, not published yet): the TFQ5 gate and up projections run in separate thread blocks with their own scratch, followed by a separate activation kernel, instead of one fused gate/up kernel. One stream went from 119 to 135 tok/s. It has only been run on this setup. A device comparison on a GB10 matched the fused kernel word for word after one fix (the activation kernel must not store for unused expert slots); the build measured here predates that fix, and its greedy checks above pass.
3. Draft head: the TFQ-Ultra checkpoint stores the MTP experts as stacked BF16, which the flashnext head loader does not read. `scripts/build_head.py <checkpoint> <new folder>` converts them to per-expert block-FP8 tensors (128 x 128 blocks, E4M3 codes, f32 scale) and builds a folder of links with an edited index. No extra download.
4. Switches (see `scripts/restart.sh`): `TF_FLASHNEXT_DRAFTS=6 TF_FLASHNEXT_DRAFTS_GREEDY=8 TF_FLASHNEXT_CONFIDENCE=-0.50 TF_FLASHNEXT_PREFILL_MTP_LEAN=1`, `--kv-cache fp8 --context 32768 --parallel 8`, `TF_FLASHNEXT_DENSE_FP8=1 TF_FLASHNEXT_HEAD_FP8=1`, chunk 2048.
5. Required on the Mac driver layer: `TF_FLASHNEXT_WINDOW_GRAPH=0 TF_FLASHNEXT_DECODE_GRAPH=0 TF_FLASHNEXT_GRAPH_TAIL=0 TF_FLASHNEXT_KEEP_LATE=0`. With window graphs on the text turns to garbage; with only window graphs off the text reads fine but differs from drafting off. Always run the greedy comparison before trusting a drafting speed.

## Open points

- Which of the graph paths is at fault in the shim is not found yet; fixing it should add speed.
- 64K context and vision are not measured here.
- For comparison, Mia reports 203 tok/s single stream on an RTX PRO 6000 with the FP8 weights (38 GiB, does not fit 32 GB).

Credit: Mia (MiaAI-Lab) for the Qwen4 TensorFold recipe; TensorFold and macuda authors.
