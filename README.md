# aaSuperRes

**Current Release: `v1.1.0`** — Zero-shot, single-image 2× super-resolution built specifically for photographers and darktable users—with zero external training data, zero hallucinated textures, and full 16-bit tonal integrity.**

**aaSuperRes** is designed for wildlife, nature, documentary, landscape, and fine-art print photographers who need clean, honest magnification for heavy crops or large-format prints without surrendering the photographic truth of their original capture to an external AI dataset.

---

## Built for Photographers Who Care About Optical Truth

When you crop deep into a wildlife frame or prepare a 16-bit master file for large-format gallery printing, traditional upscalers force a frustrating compromise:

* **Classical Interpolation (Bicubic / Lanczos):** Preserves complete honesty and smooth tonal transitions, but leaves recoverable micro-contrast, fine feather barbules, and optical edge definition locked inside the sensor's point-spread blur.
* **Commercial & Dataset-Trained AI Upscalers (Topaz, Adobe Super Resolution, Real-ESRGAN, Upscayl, SwinIR, darktable's `RealPLKSR`/`BSRGAN`):** Rely on neural networks pre-trained on thousands of *other people's photographs* and synthetic degradation models. When these models encounter fine fur, plumage, or foliage, they fill in missing detail using statistical guesses learned from external images—creating synthetic textures that never existed in front of your lens.

**aaSuperRes takes a fundamentally different path.** Every single pixel in your upscaled image comes exclusively from the light captured by your camera sensor during that single exposure.

### What Makes `aaSuperRes` Unique for Serious Photography

1. **100% Single-Capture Provenance (Potentially More Competition & Editorial Safe, check contest rules):**
   `aaSuperRes` ships with **zero pre-trained weights** and downloads **zero external models**. Every time you export a photo, a fresh, lightweight neural network is initialized from scratch, trained exclusively on the internal cross-scale structure of *that single image*, used to upscale it, and immediately discarded. Nothing from any external photograph ever touches your file. It is essentially a scaling filter trained specifically on and for your single image.
2. **Deterministic Optical Deconvolution—Not Generative Synthesis:**
   Unlike generative models (including diffusion upscalers or noise-driven GANs) that synthesize plausible-looking replacement textures, `aaSuperRes` uses **no random noise injection** and **no adversarial texture generation**. Instead, it learns a deterministic spatial deconvolution filter (`0.5× → 1.0×`) tailored specifically to your lens's diffraction profile, micro-contrast, and sensor demosaicing characteristics, and enforces **Iterative Back-Projection (IBP)**—mathematically guaranteeing that when the `2×` output is downscaled back to `1.0×`, it matches your exact original capture.
3. **Bokeh-Safe Contrast-Biased Training:**
   Wildlife and portrait photographs combine razor-sharp subjects with creamy, out-of-focus backgrounds. During its `30`-epoch training cycle, `aaSuperRes` samples multi-scale crops (`48×48` to `128×128`) using a precomputed spatial edge-energy map (selecting the highest-detail patch out of 3 random candidates 80% of the time, while keeping a 20% uniform random floor). This concentrates learning on real subject edges while keeping out-of-focus bokeh free of ringing, grain amplification, or plastic artifacts.
4. **Native 16-Bit Master-File Pipeline:**
   The entire pipeline—from TIFF/PNG ingestion through normalized `float32` tensor processing, `2`-way (`Identity + Transpose`) self-ensemble inference, Iterative Back-Projection, and anti-aliased `cv2.INTER_AREA` downscaling—preserves full **16-bit (`uint16`)** tonal continuity so your upscaled file can return straight to darktable for final soft-proofing and print sharpening without banding.

---

## Real-World Comparison & Expectations

In side-by-side 16-bit comparisons on cropped wildlife captures (high-detail fur and feather subjects against smooth out-of-focus backgrounds):

* **Pre-trained `RealPLKSR 2x` (the current neural upscaler in darktable):** Produces an overly aggressive, artificially sharpened look along high-contrast edges and introduces subtle ringing artifacts into smooth bokeh backgrounds.
* **`aaSuperRes`:** Preserves natural, organic micro-texture with **no background ringing** and **no edge haloing**. The resulting `2×` image looks slightly softer than RealPLKSR and more photographic out of the box—giving you a clean, artifact-free 16-bit master file that responds predictably to gentle, controlled output sharpening in darktable (such as *diffuse or sharpen* or *contrast equalizer*).

### Benchmarks

#### Test2K (100-Image 2K Photographic Benchmark — Apple M5, `bfloat16`)

| Method | Mean PSNR | Mean SSIM | Gain vs. Bicubic | Gain vs. Standard | Avg Runtime |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Bicubic (2× Baseline)** | 28.637&nbsp;dB | 0.879 | — | — | < 0.1s |
| **aaSuperRes (Standard)** | 29.856&nbsp;dB | 0.907 | +1.219&nbsp;dB | — | 57.2s |
| **aaSuperRes&nbsp;(<code>&#8209;&#8209;attention</code>)** | **29.913&nbsp;dB** | **0.908** | **+1.277&nbsp;dB** | **+0.058&nbsp;dB** (93% wins) | 173.7s |

* **Per-image consistency (--attention vs. Standard):** Outperformed Standard mode on **93 / 100** images (median **+0.051&nbsp;dB**, peak gain **+0.240&nbsp;dB** on dense repeating textures).
* **Peak GPU memory:** **~5.2 GB** on real-world 16-bit darktable exports (fits comfortably within 8 GB+ GPUs via `1024 × 1024` tiled inference).

---

#### 16-Bit Wildlife Crops (`bfloat16`)

| Test Image | Bicubic (2×) | aaSuperRes (Standard) | aaSuperRes (<code>&#8209;&#8209;attention</code>) | Gain vs. Standard |
| :--- | :---: | :---: | :---: | :---: |
| **Woodpecker (16-bit TIFF)** | 30.364&nbsp;dB | 31.486&nbsp;dB | **31.523&nbsp;dB** | **+0.037&nbsp;dB** |
| **Wolf (16-bit TIFF)** | — | 31.926&nbsp;dB | **31.967&nbsp;dB** | **+0.041&nbsp;dB** |


### When Results Shine (and When They Will Vary)
Because `aaSuperRes` refuses to invent detail that isn't physically present in your capture, **results will vary depending on your source image**:

* **Where it shines:** Clean, well-focused captures with rich natural micro-texture (feathers, fur, bark, foliage, rock, weathered wood, woven fabric) and low-to-moderate noise—especially on cameras without an optical anti-aliasing filter, where crisp high-frequency edge structure extends right up to the Nyquist limit. Use it as a post-processing step after editing before printing to get the best possible output quality. If desired, applying gentle sharpening on the upscaled image before sending to the printer works well.
* **Where gains are subtle:** Heavily noisy high-ISO files, motion-blurred or missed-focus subjects, severe diffraction blur, or low-resolution web JPEGs lacking recurring detail across scales. If fine structure is completely absent from the source photo, `aaSuperRes` conservatively preserves the capture without hallucinating artificial sharpness. Denoising high-ISO files before scaling may greatly improve results. 
* **Runtime:** Training a fresh network per image takes about a minute per 2K frame on Apple M5, making it ideal for favorite images you wish to print and select crops rather than high-volume batch exports.
---

## How It Works Under the Hood

1. **Internal Cross-Scale Pair Construction:** Constructs a `0.5×` downscaled training ground truth directly from your input photograph so the network learns the exact inverse mapping from `0.5× → 1.0×` before applying that learned operator from `1.0× → 2.0×`.
2. **2-Level Mirror-Padded Residual U-Net:** Predicts high-frequency RGB residuals on top of a `2×` bicubic baseline (`32 → 64 → 32 → 3` channels with `LeakyReLU(0.4)` and reflection/mirror padding to eliminate border seams).
3. **Tuned Cosine Annealing Schedule (`30` Epochs, `T_max = 34`):** Trains in `bfloat16` mixed precision over `30` epochs (`3,840` gradient steps) with `COSINE_ANNEALING_TMAX = 34`, keeping late-epoch learning rates slightly above the `bfloat16` precision floor for optimal convergence without overfitting sensor grain.
4. **Edge-Gradient-Aware Loss + 2-Way Self-Ensemble + IBP:** Optimizes a combined pixel `L1` and spatial edge-gradient loss (`L1WithGradientLoss`), averages `Identity` and `Transpose` inference passes across overlapping `1024×1024` tiles (`896×896` core + `64px` margin), and finishes with 3 passes of Iterative Back-Projection.

---

## Key Features

* **100% Single-Capture Provenance:** Zero external weights, zero model downloads, and zero hallucinated detail.
* **End-to-End 16-Bit & 8-Bit Precision:** Preserves full 16-bit tonal depth (`uint16`) across TIFF and PNG, plus 8-bit JPEG support.
* **Optional Target Long-Edge Resizing (`--longedge`):** Supersamples by `2×` and downscales cleanly using anti-aliased `cv2.INTER_AREA` when you want a specific output resolution (for example, restoring a heavily cropped subject back to a full 20MP print resolution) rather than a full `4×` pixel count.
* **Optional Bottleneck Self-Attention (`--attention`):** Two-layer sequential non-local windowed self-attention (16 × 16 bottleneck windows = 32 × 32 input pixels, 1 head per layer, learned per-layer temperature log_scale and residual weight alpha) for recovering fine repeating micro-textures (feathers, fur, foliage, fabric) without external training data.
* **Multi-Megapixel Tiled Inference:** Processes large images in overlapping `1024×1024` tiles to prevent memory spikes and 32-bit convolution indexing limits.
* **Hardware Accelerated:** Supports Apple Silicon (`MPS` with `bfloat16`), NVIDIA (`CUDA`), Intel (`XPU`), and `CPU`.
* **Native darktable Integration (`aasuperres.lua`):**
  * Appears directly inside darktable's **Export** module as **`aaSuperRes Super-Resolution`**.
  * Displays a live percentage progress bar in darktable's bottom-left job monitor and reports wall-clock completion time.
  * Saves non-destructive `<filename>_aasuperres.<ext>` files next to your original image (with automatic `_01`, `_02` collision numbering).
  * Automatically imports the upscaled image into your active film roll, groups it with the source capture, and copies your star rating, color labels, and user tags.

---

## Repository Layout

    aaSuperRes/
    ├── aasuperres.py       # Standalone cross-platform Python CLI
    ├── aasuperres.lua      # darktable custom export storage plugin
    ├── requirements.txt    # Python dependencies
    ├── .gitignore
    ├── LICENSE
    └── README.md

---

## Installation (with `uv`)

### Option A: Install Directly Into darktable (Recommended)

Clone the repository into darktable's `lua/contrib/` folder so `aasuperres.lua` automatically detects both `aasuperres.py` and its local `.venv`:

1. **Locate your darktable Lua `contrib` folder:**
   * **macOS / Linux:** `~/.config/darktable/lua/contrib/`
   * **Windows:** `%LOCALAPPDATA%\darktable\lua\contrib\`

2. **Clone the repo and create the `.venv` inside it using [uv](https://astral.sh):**

       cd ~/.config/darktable/lua/contrib
       git clone https://github.com/aaron-michael-cohen/aaSuperRes.git
       cd aaSuperRes
       uv venv
       uv pip install -r requirements.txt

3. **Enable the plugin in darktable:**
   * Open darktable → **lighttable** → **script manager** (bottom-left panel).
   * Select **`contrib`** → click **`aaSuperRes/aasuperres`** to start it.
   * *(Optional)* Open **Settings (`Cmd+,` / `Ctrl+,`) → Lua options** to set **`aaSuperRes: Target long edge`** (leave `0` for full `2×` output, and leave `Python executable` empty to use the local `.venv` automatically).
   * *(Optional)*: Open **Settings (`Cmd+,` / `Ctrl+,`) → Lua options** to set <strong><code>aaSuperRes: enable self&#8209;attention (~2.5&#8209;3x slower)</code></strong> (default: unchecked): Enables the 2-layer sequential bottleneck attention for finer micro-detail on clean, texture-rich best exports (~5.2 GB peak GPU memory; works cleanly on 8 GB+ GPUs).


### Option B: Standalone CLI Only

    git clone https://github.com/aaron-michael-cohen/aaSuperRes.git
    cd aaSuperRes
    uv venv
    uv pip install -r requirements.txt

**Note for Intel GPU (`XPU`) Users on Windows/Linux:** The default `pip` / `uv` install pulls the CPU-only PyTorch build on Windows. To enable Intel Arc / Core Ultra / Iris GPU acceleration (`xpu`), install PyTorch from the official Intel XPU wheel index before (or after) installing `requirements.txt`:

    uv pip install torch --index-url https://download.pytorch.org/whl/xpu
  
---

## Usage

### 1. Inside darktable
1. Edit and crop your photo in darkroom (apply RAW denoising and tone/color grading first).
2. In **lighttable → export**:
   * Set **target storage** to **`aaSuperRes Super-Resolution`**.
   * Set **file format** to **`TIFF (8/16-bit)`** at **`16 bit`** (or `PNG` / `JPEG`).
3. Click **export**. Watch progress in darktable's bottom-left job bar; when finished, `<filename>_aasuperres.tif` is automatically imported into your film roll, grouped with the original capture, and tagged with your star rating, color labels, and keywords.
4. *(Tip)* Launch darktable from a terminal with `darktable -d common` if you want to monitor live Python training metrics in the console.

### 2. Command-Line Interface

    # Full 2x upscale
    .venv/bin/python aasuperres.py --input photo.tif --output photo_aasuperres.tif

    # Upscale 2x and resize down to a 5472px long edge via anti-aliased INTER_AREA
    .venv/bin/python aasuperres.py -i photo.tif -o photo_aasuperres.tif --longedge 5472

#### CLI Arguments

| Flag    | Description |
| :------ | :---- |
| <code>&#8209;i</code>,&nbsp;<code>&#8209;&#8209;input</code> | Path to input image (16-bit/8-bit TIFF, PNG, JPEG, etc.) |
| <code>&#8209;o</code>,&nbsp;<code>&#8209;&#8209;output</code> | Path to output image |
| <code>&#8209;&#8209;longedge</code> | Optional target maximum long-edge dimension in pixels (ignored if omitted or `0`) |
| <code>&#8209;&#8209;attention</code> | Enable 2-layer sequential bottleneck windowed self-attention for higher micro-detail at ~2.5–3× longer runtime (ignored if omitted) |

---

## Recommended Photographic Workflow
1. **Denoise & Grade First:** Run RAW denoising (e.g., darktable *denoise (profiled)*) and crop/color-grade before upscaling so high-ISO sensor grain isn't treated as fine micro-texture.
2. **Upscale with `aaSuperRes`:** Export as 16-bit TIFF via `aaSuperRes Super-Resolution` (optionally setting **Target long edge** in Lua options to match your target print dimensions).
3. **Gentle Final Output Sharpening:** Because `aaSuperRes` delivers a natural, halo-free 16-bit master image, apply final print or display sharpening in darktable (*diffuse or sharpen* or *contrast equalizer*) conservatively at the very end to taste.

---

## License

**aaSuperRes** is dual-licensed under the **GNU General Public License v3.0 (GPL-3.0)** and a **Commercial License**:

* **Open-Source, Personal, & darktable Integration ([GNU GPLv3](LICENSE)):** You may use, modify, and distribute this software for free under the terms of the GNU General Public License v3.0, including direct integration into open-source projects such as [darktable](https://darktable.org). Under the GPLv3, any software, plugin, or derivative work that incorporates **aaSuperRes** must also be licensed and distributed in full under the GPLv3.
* **Proprietary / Commercial License:** Incorporating **aaSuperRes** (in whole or in part) into any closed-source, proprietary, or commercial software product, plugin, or service—without releasing the entire combined work under the GPLv3—is strictly prohibited unless you obtain a separate paid commercial license from the author (aaron.michael.cohen@gmail.com).
