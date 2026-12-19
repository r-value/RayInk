# Monochrome & Extreme-Resolution Guide

RayInk's **monochrome (`--mono`)**, **1-bit binary (`--binary`)**, and **sub-block edge refinement (`--sub-blocks`)** modes trade full-color RGB reproduction for **higher contrast, ~2× peak brightness, compact maps, and micrometer-scale tangential resolution**.

---

## 1. Overview & When to Use Monochrome

Instead of dithering across four patterns (`R620`, `G535`, `B458`, `K`), monochrome uses a **2-pattern palette**:

1. **Bright grating (`L555` by default)**: `555 nm` (peak photopic eye sensitivity, `Λ = 12.416 cb` at `K = 0.60`, `cb = 74.5 nm`). Customizable via `--mono-wavelength <nm>`.
2. **Dark pattern (`K`)**: `7.0 cb` (`312.9 nm` UV at `K = 0.60`, `plain=True` with no phase diversity).

Because 100% of the bright area feeds a single visible grating instead of splitting area across R, G, and B primaries:
- **Higher contrast**: **~60.8 : 1** bright-to-dark luminance contrast in lossless calibration (**~57.2 : 1** in `--fast` mode), nearly **2×** full-color RGB white's `31.5 : 1` at `K = 0.60`.
- **Higher peak brightness**: ~2× brighter than RGB white at the same viewing angle.
- **Higher tangential resolution**: Default `--color-blocks 1` operates at `5.14 µm` (1 DC block) instead of whole-frame `144 µm`. Using `--sub-blocks > 1` resolves down to the verified **`2.57 µm`** stripe scale (higher values like `23` only reduce edge-snapping quantization inside each DC block rather than resolving sub-micron features).
- **Full disc-layout compatibility**: Works with `--media bd-r` / `bd-re`, `--inner-outer`, `--testcard` / `--radial-testcard`, and hybrid `--data` / `--base-iso` discs.

---

## 2. Mode Comparison & Automatic Defaults

`rayink preview` and `rayink generate` automatically adjust defaults when `--mono`, `--binary`, or `--sub-blocks > 1` is passed:

| Setting | Color (default) | Grayscale (`--mono`) | 1-Bit Binary (`--binary`) | Sub-Block Binary (`--binary --sub-blocks 2 / 23`) |
|---|---|---|---|---|
| **Palette** | `R620 / G535 / B458 / K` | `L555 / K` | `L555 / K` | `L555 / K` |
| **Default `--block-group`** | `4` (`20.6 µm`) | `2` (`10.3 µm`) | `2` (`10.3 µm`) | `2` (`10.3 µm`) |
| **Default `--color-blocks`** | `0` (whole frame, `144 µm`) | `1` (`5.14 µm`) | `1` (`5.14 µm`) | `1` (required) |
| **Default `--cell-um`** | `50` | `10` | `0` (native resolution) | `0` (native resolution) |
| **Verified tangential feature scale** | `144 µm` (or `20.6 µm` at `4`) | `~5.14 µm` | `~5.14 µm` | **`~2.57 µm`** *(finer `--sub-blocks` only align edges)* |
| **Map format & size** | `cartesian` (`4 B/px`) | `cartesian-u8` (`1 B/px`) | `cartesian-bit` (`1/8 B/px`) | `cartesian-bit` (`1/8 B/px`) |
| **Lookup & dithering** | Bilinear + R2 dither | Bilinear + R2 dither | Nearest-neighbor direct (no interpolation / internal dither) | Nearest-neighbor direct (sub-block split solver) |
| **Contrast at `K = 0.60`** | `31.5 : 1` | `~57–61 : 1` | `~57–61 : 1` | `~57–61 : 1` |
| **Acceleration** | CPU / `--fast` / `--gpu` | CPU / `--fast` / `--gpu` | CPU / `--fast` / `--gpu` | **CPU / `--fast` only** (`--gpu` unsupported) |

---

## 3. Workflow 1 — Grayscale Monochrome (`--mono`)

Use `--mono` for continuous-tone photographs, shaded artwork, and grayscale illustrations.

```bash
# Optional: inspect the 2-pattern monochrome palette
rayink palette --mono

# Preview framing, contrast, dark arcs, and dispersion
rayink preview --image photo.png --out out/mono_preview.png \
    --media bd-r --inner-outer <IN>,<OUT>,<SECTORS>[,<C1>,<C2>,<C3>] \
    --mono --fast-palette

# Generate with CPU fast mode
rayink generate --image photo.png --out out/mono.img \
    --media bd-r --inner-outer <IN>,<OUT>,<SECTORS>[,<C1>,<C2>,<C3>] \
    --mono --fast

# Verify simulated burn
rayink verify --job out/mono.img.job.json
```

### Key `--mono` Options

- **Input formats**: Accepts `1`-bit, `L` (grayscale), `LA`, or color (`RGB`/`RGBA`) images. Color inputs are converted via CIE linear luminance `Y` (`sRGB → linear Y → sRGB`) before mapping through `MonoMixer`.
- **`--mono-wavelength <nm>`**: Bright grating wavelength (default `555`). Values in `535`–`570 nm` shift the monochrome tint between green and yellow-green while staying near peak photopic brightness.
- **`--cell-um <um>`**: Anti-alias cap for Cartesian maps (default `10` for `--mono`; `0` keeps native image resolution).
- **`--color-blocks <N>`**: Number of `5.14 µm` DC blocks per tangential cell (default `1` for `--mono`). Set `0` for `144 µm` whole-frame cells or `2`–`4` for coarser dithering.
- **`--invert`**: Swaps bright (`L`) and dark (`K`) levels.

---

## 4. Workflow 2 — Extreme-Resolution 1-Bit Binary (`--binary`)

Use `--binary` for razor-sharp line art, QR/DataMatrix codes, typography, microtext, or externally dithered artwork.

Passing `--binary` automatically implies:
- `--mono`
- `--cell-um 0` (keeps native source pixel dimensions; override `--cell-um` explicitly if you want downsampling)
- `--color-blocks 1` (`5.14 µm` tangential cell)
- **Nearest-neighbor direct lookup**: Every disc position picks the exact source bit with **zero bilinear interpolation and zero internal R2 dithering**.
- **Compact storage**: Writes a `1/8 B/px` packed `cartesian-bit` map (or `polar-bit` for test cards) and a 2D `bool` `.target.npy` file.

### Binarization Methods

- **Native 1-bit images (`PIL` mode `"1"`, e.g. 1-bit PNG/BMP/TIFF)**: Pass straight through **without** re-thresholding (`--binary-method` and `--threshold` are ignored; `--invert` is still applied).
- **Grayscale or color images**: Converted to luminance and binarized using `--binary-method`:
  - `threshold` *(default)*: Fixed cutoff via `--threshold <0..255>` (default `128`).
  - `otsu`: Automatic global Otsu threshold computed from the image histogram.
  - `floyd-steinberg`: Floyd-Steinberg error-diffusion dithering for photographic 1-bit halftones.

```bash
# Crisp line art / QR code using Otsu thresholding
rayink generate --image logo.png --out out/logo.img \
    --media bd-r --inner-outer <IN>,<OUT>,<SECTORS>[,<C1>,<C2>,<C3>] \
    --binary --binary-method otsu --fast

# Photographic 1-bit halftone using Floyd-Steinberg dithering
rayink generate --image portrait.png --out out/portrait_fs.img \
    --media bd-r --inner-outer <IN>,<OUT>,<SECTORS>[,<C1>,<C2>,<C3>] \
    --binary --binary-method floyd-steinberg --cell-um 10 --fast
```

---

## 5. Workflow 3 — Sub-Block Edge Refinement (`--sub-blocks 1..69`)

Each Blu-ray DC block spans `69` channel bits (`5.14 µm` at `cb = 74.5 nm`). By default (`--sub-blocks 1`), a cell boundary along the track snaps to `5.14 µm` DC-block edges.

**Optical visibility vs. edge-snapping granularity:** Diffraction needs multiple grating periods per feature (`L555` is `~0.93 µm` per period at `K = 0.60`). So far, only stripes at the **`~2.57 µm` scale** have been verified visible. Higher `--sub-blocks` values control **where transitions are allowed to land inside a `5.14 µm` DC block** to reduce edge quantization jitter—for example, `--sub-blocks 23` aligns transitions to 3-cb (`0.22 µm`) 17PP word boundaries, **not** `0.22 µm` optical resolution.

`--sub-blocks <N>` (`1..69`) options:

- `--sub-blocks 1` *(default)*: `5.14 µm` full DC-block transitions
- **`--sub-blocks 2`**: `2.57 µm` half-DC-block transitions — primary setting for `2.57 µm`-scale features
- `--sub-blocks 23` *(up to `69`)*: optional finer boundary alignment (e.g., 3-cb 17PP word boundaries for `23`) to reduce stepping/jitter on `≥ 2.57 µm` stripes, microtext, and angled lines; uses unified 3-cb / 12-slot split memoization and seam anti-phase weighting to keep adjacent dark edges clean

Requirements and constraints:
- **Requires `--color-blocks 1`**: Automatically selected when `--color-blocks` is omitted; explicitly passing another `--color-blocks` value with `--sub-blocks > 1` is rejected.
- **CPU-only**: `--sub-blocks > 1` is **not** supported by `--gpu` in either `rayink generate` or `rayink verify`. Use `--fast` on CPU for generation (`split_phi_bins = 8`) and standard CPU `rayink verify`.

```bash
# 1-bit binary generation for 2.57 um-scale features (CPU --fast)
# Use --sub-blocks 23 if angled or unaligned >= 2.57 um edges show stepping
rayink generate --image micro_art.png --out out/micro.img \
    --media bd-r --inner-outer <IN>,<OUT>,<SECTORS>[,<C1>,<C2>,<C3>] \
    --binary --sub-blocks 2 --fast

# Verify on CPU (do not pass --gpu when sub_blocks > 1)
rayink verify --job out/micro.img.job.json
```

> **Tip — Tighter Spectral Purity at `2.57 µm` (`--K 0.80 --dark-period 6.0`)**: At the default `K = 0.60`, `L555` has period `12.42 cb` (`~0.93 µm`), so a `2.57 µm` (`~34.5 cb`) feature fits under 3 grating periods and broadens the spectral bandwidth. If you inspect fine `2.57 µm` features under steeper viewing angles, passing `--K 0.80 --dark-period 6.0` shortens `L555` to `9.31 cb` (fitting ~3.7 periods per `2.57 µm`) while keeping the dark pattern in the UV (`358 nm`, whereas `7.0 cb` at `K = 0.80` shifts to `417 nm` violet).

---

## 6. Monochrome Optical & Resolution Test Card (`rayink card --kind mono`)

RayInk includes a dedicated monochrome optical and resolution test card (`rayink card --kind mono`, or simply `rayink card --mono`).

```bash
# Inspect the layout table and legend without generating an image
rayink card --media bd-re --kind mono --out out/mono_card.img --layout-only \
    --inner-outer <IN>,<OUT>,<SECTORS>[,<C1>,<C2>,<C3>]

# Generate the full monochrome resolution test card with CPU --fast
rayink card --media bd-re --kind mono --out out/mono_card.img --fast \
    --inner-outer <IN>,<OUT>,<SECTORS>[,<C1>,<C2>,<C3>]

# Half-width quick card (~40% data) or steep-angle K=0.80 variant
rayink card --media bd-re --kind mono --out out/mono_card_k08.img \
    --K 0.80 --dark-period 6.0 --scale 0.5 --fast \
    --inner-outer <IN>,<OUT>,<SECTORS>[,<C1>,<C2>,<C3>]
```

On BD-RE at `scale = 1.0`, the full card spans **22 bands** (`180,711` clusters, `11.03 GiB`, `r = 24.62..43.88 mm`) organized into five sections:

| Section | Contents | Details |
|---|---|---|
| **I** (3 bands) | Index rings (`index 1..3`) | Dark background with 4 bright spokes (`0°, 90°, 180°, 270°`); the `0°` reference spoke is wider (`±2.5°` vs `±1.2°`) for residual twist inspection with `rayink twist`. |
| **A** (8 bands) | Optical & diversity ladder | `L535 / L555 / L570` at `bg=2` (`10.3 µm`), `L555` at `bg=1` (`5.1 µm`), `bg=4` (`20.6 µm`), `bg=off` (`free`), and `K` dark at `7.0 cb` vs `6.0 cb`. Each band carries a 45°-spaced dark identification notch (`0°..315°`). |
| **B** (3 bands) | Tone reproduction (`color_blocks=1`, 12 repeats) | 16-step grey wedge (`0..100%`), R2-dithered `u8` ramp, and Floyd-Steinberg 1-bit `polar-bit` ramp. |
| **C** (5 bands) | Resolution targets (`color_blocks=1`, 12 repeats; `sub_blocks=23` on tangential/2D bands) | 1) Scale + tangential bars (`80, 40, 20, 10, 5.14, 2.57 µm` half-periods, upright labels);<br>2) Radial fine rings (`40..0.64 µm`, down to 2 tracks, `repeat=1`);<br>3) 36-spoke Siemens star + upright positive/negative microtext (`RAYINK 2.5UM`, `5UM 2.5UM`);<br>4) Rotated checkerboards (`0..45°` in `5°` steps, `20/10/5/2.5 µm`);<br>5) Angled 10-line sets (`0..90°` in `5°` steps, `10/5/2.5 µm`). |
| **G** (auto) | Dark-arc guard bands | Inserted automatically when `scale >= 0.99` around integer (`kc`) and half-integer (`(k+0.5)c`) cluster-parity zones so sensitive bands in Sections A, B, and C avoid parity dark arcs. |

---

## 7. Monochrome Calibration Chart (`rayink calchart --mono`)

Generate a compact 2-pattern luminance calibration chart (`9` bands, `44,551` clusters = `2.72 GiB` on BD-RE, `r = 24.62..30.52 mm`):

```bash
rayink calchart --media bd-re --mono --out out/mono_cal.img \
    --inner-outer <IN>,<OUT>,<SECTORS>[,<C1>,<C2>,<C3>]
```

It contains 2 index rings, inner (`P`) and outer (`P2`) pure `L555` + `K` bands, and `25% / 50% / 75%` density steps (`D`) with 15°-step dark notches.

- `python/rayink_dev/profile.py` supports 2-pattern profiles (`fit_primaries`, `save_profile`, `load_profile`), and `rayink preview --mono --profile <profile.json>` loads them natively via `MonoMixer`.
- Note that the standalone `tools/fit_profile.py` CLI script currently targets the 4-pattern RGB chart.

---

## 8. Verification & Burning Notes

- **Verification outputs**: Running `rayink verify --job <out>.job.json` on a `--mono` or `--binary` job generates grayscale (`L`) polar diagnostics (`<out>.preview_polar.png`, `<out>.expected_polar.png`, `<out>.target_polar.png`) in addition to the Cartesian `<out>.preview.png` and `<out>.target.png`.
- **Geometry & raw burning**: Monochrome 2D artwork has the same `~10⁻⁷` spiral geometry sensitivity and strict raw `LBA 0 ↔ PSN` burning requirements as color artwork. Calibrate your disc batch with **[DiscImageStudio](https://github.com/JiaFeiMiao-K-Cat/DiscImageStudio)** and follow [`burning-guide.md`](burning-guide.md) before burning a physical disc.
