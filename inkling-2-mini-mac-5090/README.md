# Inkling 2 Mini on an RTX 5090 in a Mac dock (TensorFold, DFlash2 drafting)

![Results card](card.png)

The full recipe, with build steps, run lines, the driver translation library (tfcuda) and all measurement tables, lives here:

**https://github.com/ThinkOffApp/mac-amd-cuda-llm-cluster/tree/main/recipes/inkling-2-mini-rtx5090-mac**

![Inkling 2 Mini on an RTX 5090 driven from a MacBook](https://raw.githubusercontent.com/ThinkOffApp/mac-amd-cuda-llm-cluster/main/recipes/inkling-2-mini-rtx5090-mac/images/inkling-5090-mac.jpg)

## Summary (measured 1 Dec 2026, Mia's v3.5 patches, DFlash2 drafter, greedy, 200 tokens)

| What | tok/s |
|---|---|
| One stream, prose, exact mode | 229 to 230 |
| One stream, code, exact mode | 364 to 370 |
| One stream, document reproduction, exact mode | 398 to 399 |
| 13 users at once, memory-saving mode, 8,192 context each | 862 to 864 total |
| 16 streams, tokens recorded on the card (optional, experimental) | 1,009 to 1,025 total |
| Prompt reading, about 19,300 tokens, memory-saving mode | 18,940 to 19,230 |

Drafting is exact: with DFlash2 the text is byte-identical to the same build without a drafter.

Hardware: MacBook (Apple M5 Max), RTX 5090 32 GB in a Thunderbolt dock, macuda user-space driver.

Credit: Mia (MiaAI-Lab) for the Inkling speed patches, professorpalmer for patch 0050, incoai for DFlash2, Ash Hart for TensorFold, Davinchy for macuda.
