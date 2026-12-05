# ThinkOff recipes

How we run models on our own hardware, with measured numbers. Each folder has the steps and scripts for one setup.

| Model | Card | Engine | Measured | Folder |
|---|---|---|---|---|
| Qwen4-35B-A3B | RTX 5090 32 GB in a Mac dock | TensorFold flashnext + MTP drafting | 135 tok/s x1, 382 tok/s total x8 | [qwen4-35b-mac-5090](qwen4-35b-mac-5090) |
| Inkling 2 Mini | RTX 5090 32 GB in a Mac dock | TensorFold + Mia's v3.5 patches + DFlash2 drafting | 370 tok/s x1 (code), 1,020 tok/s total x16 | [inkling-2-mini-mac-5090](inkling-2-mini-mac-5090) |
| Ling-3.0-tiny | Arduino VENTUNO Q, ARM CPU (4 cores) | TensorFold + our `--fast` SDOT patch (not exact) | 43.5 tok/s prompt, 23.5 tok/s decode | [ling-3-tiny-ventuno-cpu](ling-3-tiny-ventuno-cpu) |
