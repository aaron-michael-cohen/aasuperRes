## v1.1.0 — Opt-In Two-Layer Sequential Bottleneck Self-Attention (`--attention`)

### What's New
* **Opt-In Bottleneck Self-Attention (`--attention`):** Added a two-layer sequential windowed self-attention module (`window_size = 16`, 1 head per layer, learned per-layer temperature `log_scale` and residual weight `alpha`) at the U-Net bottleneck.
  * Recovers finer repeating micro-textures (feather barbules, fur, foliage, fabric) via two-hop non-local patch refinement while preserving 100% single-capture zero-shot integrity (zero external weights or synthetic priors).
  * **Default remains fast Standard mode (`v1.0`):** Standard mode runs in ~57s per 2K frame; `--attention` runs in ~2.5–3× Standard runtime with ~5.2 GB peak GPU memory (fits cleanly on 8 GB+ GPUs).
* **darktable Lua Integration (`aasuperres.lua`):** Added the **`aaSuperRes: enable self-attention (~2.5-3x slower)`** checkbox under **Settings → Lua options** (unchecked by default).
* **Training Loop Cleanups:** Moved `model.train()` outside the per-batch step and accumulated detached loss tensors per epoch to avoid per-step CPU–GPU synchronization stalls.

### Benchmark Highlights (Apple M5, `bfloat16`)
* **Test2K (100-Image 2K Benchmark):**
  * **Bicubic (2×):** `28.637 dB` (`SSIM 0.879`)
  * **aaSuperRes (Standard):** `29.856 dB` (`SSIM 0.907`, `57.2s` avg)
  * **aaSuperRes (`--attention`):** **`29.913 dB`** (`SSIM 0.908`, **`+0.058 dB`** mean gain over Standard, **93 / 100 win rate**, peak gain **`+0.240 dB`**, `173.7s` avg)
* **16-Bit Wildlife Crops:**
  * **Woodpecker:** `31.486 dB` → **`31.523 dB`** (`+0.037 dB` over Standard, `+1.159 dB` over Bicubic)
  * **Wolf:** `31.926 dB` → **`31.967 dB`** (`+0.041 dB` over Standard)
