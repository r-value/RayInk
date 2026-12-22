<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/rayink-banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/rayink-banner-light.svg" />
    <img src="docs/assets/rayink-banner-light.svg" alt="RayInk" width="100%" />
  </picture>
</p>

<p align="center">
  <em>Paint full-color diffraction artwork onto standard Blu-ray discs using ordinary user data.</em>
</p>

<p align="center">
  <a href="README.md">English</a> | <a href="README_zh.md">简体中文</a>
</p>

<p align="center">
  <img src="docs/assets/art_target.png" width="46%" alt="Target artwork" />
  <img src="docs/assets/art_preview.png" width="46%" alt="Simulated Blu-ray burn preview" />
</p>
<p align="center">
  <em>Left: target sRGB artwork. Right: independent full-disc burn simulation reconstructed solely from the generated raw user-data image (BD-RE, 369,568 clusters).</em>
</p>

<p align="center">
  <img src="docs/assets/art_photo.jpg" width="72%" alt="Real photograph of a physically burned BD-RE disc" />
</p>
<p align="center">
  <em>Real photograph of the physically burned BD-RE disc showing the two opposite bright diffraction sectors visible at a fixed viewing angle.</em>
</p>

RayInk synthesizes a standard Blu-ray user-data image (64 KiB per cluster, starting at LBA 0) so that when an ordinary BD-R / BD-RE writer applies the standard Blu-ray channel pipeline—EDC, scrambling, LDC/BIS Reed-Solomon ECC, interleaving, frame sync, greedy DC control, 17PP modulation, and NRZI—the resulting marks form phase-controlled tangential diffraction gratings. Different grating periods diffract red, green, blue, and UV-dark light at the same viewing angle, reproducing full-color sRGB images via track-by-track area mixing.

---

## Key Features

- **100% Standard User Data**: No modified drive firmware or custom writing hardware—burn the generated `.img` raw from LBA 0 on a standard Blu-ray writer.
- **Wide Color Gamut & Contrast**: **99.96% sRGB** chromaticity coverage and **31.5 : 1** white-to-dark contrast at `K = 0.60` (620 / 535 / 458 nm primaries + 313 nm UV-dark pattern).
- **High-Contrast Monochrome & Extreme-Resolution Binary Mode**: 2-pattern `L555` + UV `K` diffraction (`--mono` / `--binary`) delivers **~60.8 : 1** luminance contrast lossless (**~57.2 : 1** in `--fast`, nearly 2× RGB white), ~2× peak brightness, 1-bit nearest-neighbor direct lookup (`--binary`), and sub-block refinement (`--sub-blocks`) verified down to `2.57 µm`-scale stripes. See [`docs/monochrome.md`](docs/monochrome.md).
- **DC-Locked & Drive-Robust**: Locks the drive's greedy DC control bits (`--gm 3`), achieving ~94.8% of the ideal binary grating bound (`2/π`) while remaining bit-identical across all 8 block-end greedy DC drive variants (and within `~10⁻⁶` across all 16 variants including peak/sum-of-squares).
- **Speckle-Suppressed Phase Diversity**: Tangential phase diversity (`--radial free --block-jitter 1 --block-group 4`, verified on real BD-RE burns) produces fine isotropic grain under point-like light sources without requiring track-to-track phase alignment or knowing the drive's exact DC algorithm.
- **Fast Rust Solver + Optional CUDA Acceleration**:
  - Full 25 GB disc generation (381,856 clusters): **~45–53 min** lossless on 16 CPU threads (~350 MB RAM, **~2.7×** steady-state with `--bis-suffix`), **~2.7–2.8 min (~20×–22×)** end-to-end in CPU `--fast` mode (measured **2.69 min** for 25.0 GB BD-R / **2.79 min** for 22.56 GiB BD-RE at `--color-blocks 4`, **-0.18%** weighted diffraction efficiency loss, **99.83%** sRGB gamut coverage, `Δxy ≤ 0.0022`, `W:K` `31.5:1 → 29.8:1`, **0/16** drive-variant bit diffs; see [`docs/performance.md`](docs/performance.md#cpu-fast-mode-rayink-generate---fast--measured-trade-offs)), and **~3.1×–4.7× faster** steady-state with optional CUDA generation (`--gpu`, optionally adding `--gpu-bis-suffix`).
  - Independent full-disc burn verifier (reads only the final user-data image): **~18.1 min** on CPU, or **~4.2 min (4.3×)** with optional CUDA acceleration.
- **Diagnostic & Tuning Helpers**: Built-in ring test cards (`rayink card --kind default|red|mono`), optional residual twist fine-tuning (`rayink twist`) on top of [DiscImageStudio](https://github.com/JiaFeiMiao-K-Cat/DiscImageStudio) geometry calibration, and RAW color/luminance calibration charts (`rayink calchart [--mono]` + `tools/fit_profile.py`).

---

## Quick Start

### Prerequisites

- **Rust** toolchain (`cargo`, stable) or **Nix** with flakes enabled
- **[DiscImageStudio](https://github.com/JiaFeiMiao-K-Cat/DiscImageStudio)** — **required** for calibrating the spiral geometry of your target disc batch (and optionally for raw BD-RE writing)
- *(Optional)* NVIDIA CUDA Toolkit (`nvcc`) for in-process GPU-accelerated generation and verification (`--gpu`)
- *(Optional, dev only)* **Python 3.10+** (`numpy`, `pillow`) for reference-spec cross-checks (`python/rayink_dev/`) and plotting/profiling scripts (`tools/`)

### 1. Build & Install

**Nix**

The flake supports Linux (x86-64 and ARM64) and macOS (Apple Silicon). Run `nix build` to build the default package, `rayink`, and use `./result/bin/rayink` for the commands below. You can also try `nix run . -- --help` directly.

Run `nix flake check` to build the CLI, run the Rust workspace tests, and verify the installed version.

**Cargo**

```bash
# Build the pure-Rust CLI binary (target/release/rayink)
cargo build --release -p rayink-cli

# Or install into Cargo's bin directory
cargo install --path crates/rayink-cli
```

Or on Linux/macOS with `make`:

```bash
make build
```

### 2. Calibrate Disc Geometry with DiscImageStudio (Required for 2D Artwork)

RayInk does **not** include a standalone full spiral calibrator. Do not burn 2D artwork using RayInk's nominal defaults or another disc batch's example parameters—2D images require `~10⁻⁷` spiral accuracy (a `1 µm` error in `r₀` twists the outer rim by ~1.8 turns).

1. Use **[DiscImageStudio](https://github.com/JiaFeiMiao-K-Cat/DiscImageStudio)** to calibrate your target disc batch (or select and verify a matching preset for your exact disc stamper).
2. Read the calibrated geometry parameters from DiscImageStudio:
   - `innerRadiusMm`, `outerRadiusMm`, `totalSectors`
   - *(Optional)* cubic track-pitch coefficients: `pitchLinear`, `pitchQuadratic`, `pitchCubic`
3. Format them for RayInk's `--inner-outer` flag as `<IN>,<OUT>,<SECTORS>` (or `<IN>,<OUT>,<SECTORS>,<C1>,<C2>,<C3>`).

See [`docs/burning-guide.md`](docs/burning-guide.md) for the full geometry calibration and media-layout guide.

### 3. Preview & Generate a Disc Image

Pass your calibrated `--inner-outer` geometry from Step 2 along with `--media` (`bd-r` or `bd-re`) to every preview and generation command:

```bash
# (Optional) Inspect / calibrate the default diffraction palette
rayink palette

# Fast pre-generation preview: framing, predicted colors, gamut clipping, viewing-angle dispersion & dark arcs
rayink preview --image pic.png --out out/preview.png \
    --media bd-re \
    --inner-outer <IN>,<OUT>,<SECTORS>[,<C1>,<C2>,<C3>]

# Generate a full-disc BD-R image (unformatted, no spare area, LBA 0 = PSN 0x100000)
rayink generate --image pic.png --out out/art.img \
    --media bd-r \
    --inner-outer <IN>,<OUT>,<SECTORS>[,<C1>,<C2>,<C3>]

# Fast CPU mode (~2.7–2.8 min full-disc e2e on 16 threads, -0.18% weighted efficiency / -0.52% worst R620, 0/16 variant diffs)
rayink generate --image pic.png --out out/art.img \
    --media bd-r \
    --inner-outer <IN>,<OUT>,<SECTORS>[,<C1>,<C2>,<C3>] --fast

# Generate a BD-RE image (default spare area, LBA 0 = PSN 0x120000)
rayink generate --image pic.png --out out/art.img \
    --media bd-re \
    --inner-outer <IN>,<OUT>,<SECTORS>[,<C1>,<C2>,<C3>]

# High-contrast monochrome grayscale (--mono) or 1-bit binary (--binary; add --sub-blocks 2 for 2.57 um features)
rayink generate --image pic.png --out out/mono.img \
    --media bd-r --inner-outer <IN>,<OUT>,<SECTORS>[,<C1>,<C2>,<C3>] --mono --fast
rayink generate --image lineart.png --out out/bin.img \
    --media bd-r --inner-outer <IN>,<OUT>,<SECTORS>[,<C1>,<C2>,<C3>] --binary --sub-blocks 2 --fast

# Monochrome optical + resolution test card (80..2.57 um bars, radial rings, Siemens star, angled lines)
rayink card --media bd-re --kind mono --out out/mono_card.img \
    --inner-outer <IN>,<OUT>,<SECTORS>[,<C1>,<C2>,<C3>] --fast
```

See [`docs/monochrome.md`](docs/monochrome.md) for `--mono`, `--binary`, `--sub-blocks`, and `card --kind mono` details.

Replace `<IN>,<OUT>,<SECTORS>[,<C1>,<C2>,<C3>]` with the values calibrated in Step 2 (for example, `24.6025323062103,58.246001370414724,12219392` for a specific calibrated disc batch).

### 4. Hybrid Data + Artwork Discs (Optional)

You can reserve a concentric ring on the disc for ordinary readable files (videos, photos, archives, or a `BDMV/` folder) while filling the remaining disc area with diffraction artwork. RayInk includes a zero-dependency **UDF 2.01** image builder (supports Unicode filenames and files > 4 GiB, readable on Windows, macOS, and Linux) and also supports appending artwork after an existing `--base-iso`:

```bash
# Preview where the reserved data ring and artwork ring sit before generating
rayink preview --image pic.png --data ./my_videos --out out/preview.png \
    --media bd-r --inner-outer <IN>,<OUT>,<SECTORS>[,<C1>,<C2>,<C3>] \
    --data-ring inner --volume-label MY_DISC

# Generate a hybrid UDF 2.01 image (data on inner ring, artwork on outer ring)
rayink generate --image pic.png --data ./my_videos --out out/hybrid.iso \
    --media bd-r --inner-outer <IN>,<OUT>,<SECTORS>[,<C1>,<C2>,<C3>] \
    --data-ring inner --volume-label MY_DISC

# Or place user files on the outer border so the artwork fills the inner/middle disc
rayink generate --image pic.png --data ./my_videos --out out/hybrid.iso \
    --media bd-r --inner-outer <IN>,<OUT>,<SECTORS>[,<C1>,<C2>,<C3>] \
    --data-ring outer --volume-label MY_DISC

# Or fill unused outer space of a pre-built ISO/UDF image with artwork
rayink generate --image pic.png --base-iso existing.iso --out out/hybrid.iso \
    --media bd-r --inner-outer <IN>,<OUT>,<SECTORS>[,<C1>,<C2>,<C3>]
```

Pass `--data` multiple times to include several files or directories. `rayink verify --job out/hybrid.iso.job.json` verifies the Blu-ray diffraction artwork as well as the UDF 2.01 filesystem structure (for `--data` images).

> **Warning — Burn `--media bd-r` Hybrid `.iso` Images Without Spare Areas:** Even though `--data` / `--base-iso` produces a mountable `.iso`, when generated with `--media bd-r` it **must still be burned to an unformatted BD-R without spare areas** (`LBA 0 = PSN 0x100000`, e.g., via `cdrskin` or `xorrecord` rather than GUI ISO burners or `growisofs` defaults). Otherwise, the UDF/ISO files will still mount normally while the shifted PSNs scramble every diffraction artwork cluster into random noise.

### 5. Verify & Burn Raw

```bash
# Independently simulate the burn and render out/art.img.preview.png
rayink verify --job out/art.img.job.json

# With optional CUDA verifier (see cuda/README.md to build rayink_cuda.dll / librayink_cuda.so)
rayink verify --job out/art.img.job.json --gpu
```

Burn both artwork-only `.img` files (raw user data, no filesystem) and hybrid `.iso` images (embedded UDF/ISO starting at LBA 0) **raw starting at LBA 0** with the exact `LBA 0 ↔ PSN` layout matching `--media` (keeping `--media bd-r` discs unformatted with no spare areas). See [`docs/burning-guide.md`](docs/burning-guide.md) before burning your first physical disc.

---

## CLI Overview

| Command | Purpose |
|---|---|
| `rayink preview` | Fast pre-generation preview of disc layout, palette/gamut prediction, dark-arc guides, and viewing-angle dispersion (`--mono` / `--binary` supported) |
| `rayink generate` | Render an image (`--image`) or built-in test card (`--testcard` / `--radial-testcard`) to a raw user-data `.img` (`--mono`, `--binary`, `--sub-blocks`) |
| `rayink verify` | Independently re-encode the generated `.img`, check 16 drive variants, and output simulated burn previews |
| `rayink palette` | Calibrate and print the diffraction palette (`--mono` for 2-pattern `L555`/`K`, or 4-pattern RGB/K) |
| `rayink card` | Generate a multi-band diagnostic ring test card with index rings (`--kind default`, `red`, or `mono`) |
| `rayink calchart` | Generate a 47-band color calibration chart (or 9-band 2-pattern chart with `--mono`) |
| `rayink twist` | Fit spiral geometry corrections from index-ring spoke rotations measured on a burnt test card |

---

## Documentation

- [**Burning & Geometry Calibration Guide**](docs/burning-guide.md) — [DiscImageStudio](https://github.com/JiaFeiMiao-K-Cat/DiscImageStudio) geometry calibration, `--inner-outer` generation, raw BD-R / BD-RE burning, optional `rayink twist` fine-tuning, and viewing tips.
- [**Monochrome & Extreme-Resolution Guide**](docs/monochrome.md) — Grayscale `--mono`, 1-bit `--binary` direct mode, `--sub-blocks` refinement (verified at 2.57 µm stripes), and the monochrome resolution test card (`rayink card --kind mono`).
- [**How RayInk Works**](docs/how-it-works.md) — Blu-ray channel controllability, DC lock, Viterbi trellis, tangential phase diversity, and color synthesis.
- [**Color Calibration**](docs/color-calibration.md) — Linear area-mixing model, angle/illuminant tolerances, and RAW photography workflow.
- [**Blu-ray Physical Format Reference**](docs/bd-format.md) — Public patent sources, verbatim excerpts, and programmatic invariant checks.
- [**Performance & CUDA Acceleration**](docs/performance.md) — CPU solver optimizations, profiling (`RAYINK_PROF=1`), and CUDA verifier benchmarks (`cuda/README.md`).

---

## Known Limitations & Honest Notes

RayInk's channel model and defaults have been validated across full-disc simulations and physical test burns, with the following boundaries:

1. **Single-layer discs only (HTL BD-R & BD-RE tested)**: Currently supports only single-layer (25 GB) Blu-ray discs. Physical burns have been tested on **HTL BD-R** and **BD-RE**; **LTH BD-R** has not been tested.
2. **Exact `LBA 0 ↔ PSN` required**: Because scrambling and BIS addresses depend on PSN, writing the image with a filesystem header or mismatched spare-area layout scrambles all gratings into noise.
3. **High sensitivity to spiral geometry**: For 2D artwork, `r₀ / track_pitch` and `cb / track_pitch` must be accurate to `~10⁻⁷` (a 1 µm `r₀` error twists the outer rim by 1.8 turns). RayInk does not include a standalone full spiral calibrator: initial spiral calibration **must** be performed with **[DiscImageStudio](https://github.com/JiaFeiMiao-K-Cat/DiscImageStudio)** and passed via `--inner-outer` (with `rayink twist` only for small residual fine-tuning). Concentric ring test cards are unaffected.
4. **Viewing angle & azimuthal hue shift**: Tangential gratings satisfy `λ = K · Λ · cos(d)`. Design colors appear in two opposite bright sectors around the plane of incidence and shift smoothly toward blue away from those sectors; rotate the disc to view the full picture.
5. **Faint dark arcs at integer-cluster radii**: At `r ≈ 34.22, 45.63, 57.04 mm` (circumference = 3, 4, 5 cluster lengths), uncontrollable LDC parity frames align into narrow (~0.06 mm) dark arcs. This is inherent to the Blu-ray ECC layout.

---

## Development & Testing

```bash
# Run the full Rust test suite (core, UDF, CLI library & E2E tests)
cargo test --workspace --release

# Check formatting and lint
cargo fmt --check
cargo clippy --workspace --all-targets

# Optional: run Python reference-vs-Rust cross-checks and dev tools
cargo build --release -p rayink-ffi
pytest
ruff check python tools tests
```

---

## Acknowledgments

- [@zzh1996](https://github.com/zzh1996) for generously supporting the project with AI reasoning model resources and helping run key research and development tasks.
- Public Blu-ray format documentation from US patents (US 6,496,541; US 7,065,030; US 7,321,320; US 7,542,393; US 7,555,698; US 7,607,074; US 7,836,375; US 2010/0214898) and the BDA White Paper.
- [redumper](https://github.com/superg/redumper) for real-disc verification of Blu-ray scrambling and EDC.
- **[DiscImageStudio](https://github.com/JiaFeiMiao-K-Cat/DiscImageStudio)**, which inspired this project in the first place, and provided the spiral geometry calibration presets and raw BD-RE writing workflow that most of our physical disc parameters rely on.
- Collaborators who performed physical BD-RE test burns and optical inspection.

## License

Licensed under the [MIT License](LICENSE).
