# Qwen4-35B-A3B on an RTX 5090 in a Mac dock (TensorFold, MTP drafting)

Measured by ThinkOff on one machine, 4 to 6 Dec 2026.

Latest, 6 Dec: with RadixArk's NVFP4 checkpoint and MTP drafting, 170 tok/s on one stream and 503 tok/s total on eight (1024-token prose, medians of 5 runs: 162 to 173 and 498 to 511). The same build on the TFQ-Ultra checkpoint measured 147 and 398 to 402 right after, so NVFP4 is about 15% faster on one stream and 25% faster on eight. Short code answer (128 tokens, one stream, median of 5): 233 tok/s with the DFlash2 drafter (227 to 234), 215 with MTP. Greedy output with drafting is token-identical to drafting off on 5 of 5 prompts. See [NVFP4 checkpoint](#nvfp4-checkpoint) below.

5 Dec: 204 tok/s on one stream for a short code answer (128 tokens) with the DFlash2 drafter, output identical to drafting off on 5 test prompts; 152 tok/s on one stream and 399 tok/s total on eight with MTP drafting (1024-token prose, medians of 7 runs). These come from builds not published yet; the steps below are for the earlier 135 / 382 build and will be updated.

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

## NVFP4 checkpoint

Checkpoint: RadixArk Qwen4-35B-A3B-NVFP4 (ModelOpt NVFP4), served by the same TensorFold build and switches as above. Measured 6 Dec 2026, 1024-token prose, same settings as the table above.

| Setup | Streams | tok/s total | Runs |
|---|---|---|---|
| NVFP4 + MTP drafting | 1 | 170 (162 to 173) | median of 5 |
| NVFP4 + MTP drafting | 8 | 503 (498 to 511) | median of 5 |
| TFQ-Ultra + MTP drafting, same build, same session | 1 | 147 | 2 |
| TFQ-Ultra + MTP drafting, same build, same session | 8 | 398 to 402 | 2 |
| NVFP4, no drafting | 1 / 8 | 84.5 / 359 | 1 |
| TFQ-Ultra, no drafting | 1 / 8 | 76.5 / 313 | 1 |

Short answers, one stream, 128 tokens, temperature 0, same 5 prompts as scripts/greedy.py, median of 5 runs (min to max). DFlash2 ran at 32K context with one slot; MTP ran on the 64K, 6-slot setup we serve. Output tokens were identical in all 5 runs for every prompt, and DFlash2 matched drafting off on 5 of 5.

| Prompt | NVFP4 + DFlash2 | NVFP4 + MTP |
|---|---|---|
| Python Fibonacci function (code) | 233 (227 to 234) | 215 |
| First eight primes and their sum | 232 (229 to 233) | 175 |
| Why the sky is blue | 165 (158 to 166) | 178 |
| Translate a sentence to Finnish | 65 | 76 |

DFlash2 is the faster drafter for code and list answers, MTP for prose and translation. The 8-stream figure above is at 32K context; at 64K the card has room for 6 streams.

Two things were needed to load it:

1. The checkpoint's `tokenizer.json` lives in `tokenizer-compat/`; link it into the model folder.
2. Its MTP draft experts are stored fused in BF16, which the flashnext head loader does not read. The pack borrows the FP8 draft head built for TFQ-Ultra (step 3 below): a folder of links to the NVFP4 files with an edited `model.safetensors.index.json` that drops NVFP4's `mtp.*` entries and maps the 1565 `mtp.*` tensors to the TFQ-Ultra FP8 head files. Same base model, no extra download. Teaching the loader the fused layout is open.

Checks: greedy answers with drafting are token-identical to drafting off on 5 of 5 prompts (scripts/greedy.py, token ids compared), and all five answers are correct. NVFP4 and TFQ-Ultra are different quantizations, so their text differs from each other. Card memory for NVFP4 was not measured.

## Hardware and software

- Apple M5 Max MacBook, RTX 5090 32 GB in a dock, driven through the macuda shim (libtinynv + tfcuda).
- TensorFold at commit df7412d4 plus Mia's Qwen4 sm_120 recipe patch (her repository is private; ask her for it, it is not copied here).
- CUDA kernels compiled for sm_120 on a Linux machine with nvcc (compile only), embedded with `zig build -Dgpu=sm_120 -Dfatbins=<dir> -Doptimize=fast` (Zig 0.17).
- Checkpoints: Qwen4-35B-A3B TFQ-Ultra (TFQ5 4-bit, 47 GB on disk; TensorFold renamed it TFQ 4.60 on 6 Dec and re-uploaded a new build under that name, and every TFQ-Ultra figure here is from the build before that re-upload) and RadixArk Qwen4-35B-A3B-NVFP4 (see above).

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

Credit: Mia (MiaAI-Lab) for the Qwen4 TensorFold recipe; RadixArk for the NVFP4 checkpoint; TensorFold and macuda authors.
