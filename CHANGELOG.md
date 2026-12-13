# Changelog

All notable changes to **aaSuperRes** are documented in this file.

---

## [v1.1.0] - 2026-12-12

### Added
* **Opt-In Bottleneck Self-Attention (`--attention`):** Added a two-layer sequential windowed self-attention module (`window_size = 16`, 1 head per layer, learned per-layer temperature `log_scale` and residual weight `alpha`) at the U-Net bottleneck for finer micro-detail recovery on clean, texture-rich photos without external training data.
* **darktable Lua Preference (`aasuperres.lua`):** Added **`aaSuperRes: enable self-attention (~2.5-3x slower)`** under **Settings → Lua options** (unchecked by default).

### Changed
* **Training Loop Optimization:** Moved `model.train()` outside the per-batch step and accumulated detached loss tensors per epoch to avoid per-step CPU–GPU synchronization stalls.

### Benchmarks (Apple M5, `bfloat16`)
* **Test2K (100-Image 2K Benchmark):** `29.913 dB` / `SSIM 0.908` (**`+0.058 dB`** mean gain over Standard, **93 / 100 win rate**, peak gain **`+0.240 dB`**, `173.7s` avg, `~5.2 GB` peak GPU memory).
* **16-Bit Wildlife Crops:** Woodpecker `31.486 dB` → **`31.523 dB`** (`+0.037 dB`); Wolf `31.926 dB` → **`31.967 dB`** (`+0.041 dB`).

---

## [v1.0.0] - 2026-12-10

### Added
* **Initial Public Release:** Zero-shot, single-capture `2×` super-resolution CLI (`aasuperres.py`) and darktable Lua storage plugin (`aasuperres.lua`).
* **Architecture & Training:** Lightweight 2-level mirror-padded RGB U-Net (`32 → 64 → 128`), `bfloat16` mixed precision, `L1WithGradientLoss` (`grad_weight = 0.10`), contrast-biased multi-scale crop sampling, `CosineAnnealingLR`, 2-way self-ensemble inference, and pure PyTorch Iterative Back-Projection (`iterations = 3`, `alpha = 0.50`).
* **Benchmarks (Apple M5, `bfloat16`):** `29.856 dB` / `SSIM 0.907` on Test2K (`+1.219 dB` over Bicubic, `100 / 100` win rate, `57.2s` avg).
