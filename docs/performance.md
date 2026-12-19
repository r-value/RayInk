# Performance Benchmarks & Acceleration

RayInk is engineered to generate and verify full 25 GB Blu-ray images (381,856 clusters on BD-R; 369,568 clusters on BD-RE) on a single workstation with modest memory usage (~350 MB RSS).

---

## 1. End-to-End Benchmarks

Measured on a 16-thread AMD Zen 3 workstation (`--threads 16`) with an NVIDIA RTX 3060 Ti (optional CUDA verifier):

| Workload | Clusters / Size | Wall Time | Throughput | Memory (RSS) |
|---|---:|---:|---:|---:|
| **Full-disc generation (CPU baseline)** (`rayink generate`) | 381,856 (25.0 GB) | **53.5 min** (3210 s) | **119.2 clusters/s** | ~350 MB |
| **2,048-cluster artwork generation (CPU, 16T lossless)** | 2,048 | **18.4 s** *(was 19.7 s)* | **111.3 clusters/s** *(was 104.0)* | ~350 MB |
| **2,048-cluster artwork generation (CPU + BIS suffix)** (`--bis-suffix`) | 2,048 | **11.42 s** *(incl. cold warmup)* | **179.5 clusters/s** (**~245 c/s** steady-state, **~2.4×**) | ~450 MB |
| **Full-disc generation (CPU fast mode, BD-R)** (`rayink generate --media bd-r --fast`, 16T Ryzen 7 5700X) | 381,856 (25.0 GB) | **2.69 min** *(161.1 s e2e; 148.8 s core)* | **2,566 clusters/s** core *(~2,600 c/s steady, **~21.5×**)* | ~500–600 MB |
| **Full-disc generation (CPU fast mode, BD-RE 20 µm)** (`--media bd-re --color-blocks 4 --cell-um 20 --fast`, 16T Ryzen 7 5700X) | 369,568 (22.56 GiB) | **2.79 min** *(167.6 s e2e; 158.0 s core)* | **2,339 clusters/s** core (**~19.6×**) | ~500–600 MB |
| **2,048-cluster artwork generation (CUDA)** (`--gpu`) | 2,048 | **8.22 s** pipeline (+2.74 s warmup) | **249.3 clusters/s** (**~366 c/s** steady-state, **~3.5×**) | ~2.7 GB VRAM |
| **2,048-cluster artwork generation (CUDA + BIS suffix)** (`--gpu --gpu-bis-suffix`) | 2,048 | **6.18 s** pipeline (+2.67 s warmup, +0.35 s suffix) | **331.5 clusters/s** (**~517 c/s** steady-state, **~5.0×**) | ~2.8 GB VRAM |
| **Full-disc verification (CPU)** (`rayink verify`) | 369,568 (22.56 GiB) | **18.1 min** (1084 s) | **341 clusters/s** | ~250 MB |
| **Full-disc verification (CUDA)** (`rayink verify --gpu`) | 369,568 (22.56 GiB) | **4.2 min** (250.7 s) | **1474 clusters/s** (**4.3×**) | ~1.2 GB VRAM |

Generation scales linearly with cluster count: rendering a smaller radial band (e.g., `--r-out 30`, ~44k clusters) takes ~6–7 minutes.

---

## 2. CPU Solver Architecture & Optimizations

The Rust solver (`crates/rayink-core/src/block.rs`, `crates/rayink-core/src/plan.rs`, `crates/rayink-core/src/gen.rs`) achieves ~2.6× speedup over the initial implementation while producing **bit-identical** output:

1. **Precomputed 17PP Transition Tables**: All 128 parser state classes `(prev, level, a, need, fl)` and RDS bound checks are precomputed into bitmasks (`CLASSMASK`, `W_BASE`, `W_END`). Each Viterbi state transition reduces to a bitmask intersection and table lookup (~8–10 instructions).
2. **L1-Resident Compact `BlockSolver` & Generation-Stamped `EndDedup`**: Folds `rds_max <= 12` DP states into 26 reachable classes × 13 parity-locked RDS entries (`338` states/layer, ~21 KiB 8-slot ring fitting in L1d) with a 1,024-slot generation-stamped end-state dedup table (automatically falling back to the wide `2¹⁴` solver for `rds_max > 12` bridge blocks).
3. **Thread-Local Read-Through `Arc<[Trans]>` Memo Cache**: Stores compact `Arc<[Trans]>` slices in 256 sharded `RwLock` maps and mirrors hits into each worker thread's private map so hot blocks run completely lock-free.
4. **Exact Descending Early-Break & Parallel Finisher Prep**: Direct-solve endpoints sort descending and stop at `b_clean - beam` (skipping dead repairs), `sin_cos` angle-addition recurrence fills phase cosines without per-bit `cos()` calls, and worker threads run `solve_user` + `ecc_cluster` in parallel before passing to `Finisher::finish_prepared` (exact frame-0 bridge in lossless mode or 16-bin phase-aware cached bridge with `--bis-suffix`, `apply_bridge_delta`, and allocation-free `pp17::modulate_tail_fast`, with zero coherent-amplitude loss).
5. **Opt-In CPU BIS Suffix Memo (`rayink generate --bis-suffix` / `rayink-core gen --bis-suffix`)**: Off by default. Lazily builds & shares split-layer (`L_split ∈ {9, 7, 6}`) top-8 suffix tables (`BisSuffixTable`) across threads so non-zero BIS blocks solve only a 6–9 layer prefix (`solve` time drops `154.3 s -> 45.6 s` CPU-sum, yielding **~245 c/s** steady-state / **179.5 c/s** incl. cold warmup on 16 threads with `0/16` variant bit differences and `amp_coherent` within `≤ 0.10%` of lossless CPU), falling back to exact 23-layer DP for repairs or unsupported blocks.
6. **Speculative Parallel Cluster Finishing**: On high-core-count machines (enabled automatically at `>= 48` threads, or configurable via `--finish-mode auto|serial|parallel`, `--finish-chain`, and `--batch-clusters`), worker threads also finish independent prepared cluster chains in parallel starting from the nominal channel state (sharing a process-wide `shared_bridge_cache` across workers). The ordered writer verifies all four components of each candidate's incoming channel state against the actual state from the preceding cluster and recomputes only mismatched prefixes, handing completed chunks to a dedicated async disk-writer thread and guaranteeing bit-identical images and state sidecars.
7. **Zero-Loss Pipeline & ECC Optimizations**: Direct bit-packed LDC extraction (`plan_range_ldc`) eliminates the intermediate `1268`-byte/frame expansion and re-packing pass; `ecc::prepare_user_and_tail` solves user data and builds only tail parity frames `430..495` in a single pass with slice-by-8 CRC32 EDC and a byte-wise LFSR scrambler table; `ecc::apply_bridge_delta_b20` replaces 5-sector/24-column RS re-encoding with a precomputed GF(2) linear lookup table; and `pp17::modulate_tail_fast` uses a 12-bit word-encoding LUT (`ENC_LUT12`) with a specialized `Criterion::End` fast path.

### CPU Fast Mode (`rayink generate --fast`) & Measured Trade-Offs

For fast full-disc generation on CPU without requiring a CUDA GPU, `rayink generate --fast` (or `rayink-core gen <job.json> --fast`) applies an opt-in preset that trades a tiny, bounded amount of diffraction efficiency for a **~20×–22×** full-disc speedup on an 8C/16T Ryzen 7 5700X: **2.69 min (161.1 s e2e / 148.8 s core)** for a 25.0 GB BD-R (`color_blocks = 0`, **2,566 c/s**) and **2.79 min (167.6 s e2e / 158.0 s core)** for a 22.56 GiB BD-RE at 20 µm cell pitch (`--color-blocks 4 --cell-um 20`, **2,339 c/s**), including cold palette calibration, PNG decode, and full-disc write—both independently verified across the entire disc via `rayink verify --gpu` with `0` chain breaks and `0/16` drive-variant bit diffs.

- **What `--fast` enables**:
  - **Inter-block DP narrowing & exact in-block trellis**: `keep = 4`, `tkeep = 4`, `beam = 3.0`, `beam_in = 0.0` (exact 69-cb trellis inside memoized blocks eliminates the boundary drive-variant regressions seen when combining narrow `keep` with `beam_in = 5.0`).
  - **Discrete 8-bin group phase snapping (`phase.block_phi_bins = 8`)**: When `--radial free` and `--block-jitter > 0` are active (the default), each `block_group`'s starting phase is snapped to 8 uniformly spaced grid points while preserving exact linear phase advance (`69 * dphase`) inside the group.
  - **Full BIS memoization (`bis_phi_bins = 128`, `bis_suffix = true`)**: Non-zero BIS blocks (`j ∈ {7, 14, 21}`) are cached in a shard-capped (`8,192` entries/shard) `shared_bis_memo` table (with `--bis-suffix` accelerating cold misses). If `--block-jitter 0` or `--radial != free` is selected (continuous-phase fallback), `--fast` omits `block_phi_bins` and uses `bis_phi_bins = 16`.
  - **2..4-block super-block memoization (`super_block = true`)**: Collapses BIS-free contiguous 2–4 block spans into a single lookup, reducing DP steps per frame from 28 to 12. For `--sub-blocks > 1` monochrome jobs, `--fast` also enables 8-bin split-block memoization (`split_phi_bins = 8`), and `rayink card --kind mono --fast` applies the same fast-mode preset across test-card bands.
  - **Parallel finishing (`finish_mode = parallel`, `batch_clusters = 1024`)**: Runs tail modulation and bridge application across all CPU threads (`96.7%` speculative chain hit rate).

Controlled ablation on 8,192-cluster cold-start slices (`color_blocks = 4`, `first_cluster = 120000`, 16 threads, verified with `rayink-core verify --variants-every 32`) against the lossless CPU baseline (`keep = 24, tkeep = 12, beam = 6.0, beam_in = 5.0`); full-disc runs amortize cold cache warmup further to reach the **2.69–2.79 min** end-to-end times above:

| Metric | Lossless Baseline (`A0`) | `--fast` Default (`block_phi_bins=8`) | `--fast` 16-bin (`block_phi_bins=16`) | `--fast` Continuous Fallback (`bis_phi_bins=16`) |
|---|---:|---:|---:|---:|
| **Mean Throughput (incl. cold warmup)** | 104.3 c/s (2k) | **1,569.6 c/s** (8k, 5.22 s) | 1,394.2 c/s (8k, 5.88 s) | 1,219.7 c/s (8k, 6.72 s) |
| **Extrapolated 25 GB Time (381,856 c)** | ~55–61 min | **~4.05 min** | ~4.56 min | ~5.22 min *(incl. warmup)* |
| **Weighted Diffraction Efficiency ($\Delta\eta$)** | 0.000% | **`-0.182%`** *(amp `-0.091%`)* | `-0.244%` | `-0.293%` |
| **R (620 nm) $\Delta\eta$** | 0.000% | **`-0.522%`** | `-0.610%` | `-0.672%` |
| **G (535 nm) $\Delta\eta$** | 0.000% | **`-0.219%`** | `-0.316%` | `-0.376%` |
| **B (458 nm) $\Delta\eta$** | 0.000% | **`+0.091%`** | `-0.139%` | `-0.228%` |
| **K (313 nm UV-dark) $\Delta\eta$** | 0.000% | **`-0.134%`** | `-0.128%` | `-0.159%` |
| **16-Variant Diff Bits (`variant_diff_bits`)** | 0 / 16 (0.00 ppm) | **0 / 16 (0.00 ppm)** | 0 / 16 (0.00 ppm) | 0 / 16 (0.00 ppm) |
| **Chain Breaks / Bridge Failures** | 0 / 0 | **0 / 0** | 0 / 0 | 0 / 0 |

Color gamut, chromaticity, and spectral purity measured from Welch PSD (`nfft = 16384`) of full 48-cluster single-pattern runs (`R620`, `G535`, `B458`, `K` at `K = 0.60`, `planck:6500`, `block_jitter = 1.0`, `block_group = 4`, adapted to D65):

| Optical / Color Metric | Lossless Baseline | `--fast` Default (`block_phi_bins=8`) | `--fast` 16-bin (`block_phi_bins=16`) | `--fast` Continuous Fallback |
|---|---:|---:|---:|---:|
| **sRGB Gamut Coverage (`n=400`)** | 99.95% | **99.83%** *(-0.11 pp)* | 99.90% | 99.92% |
| **CIE `xy` Triangle Area (vs. Baseline)** | 100.00% | **99.63%** | 99.47% | 99.60% |
| **White : Dark Luminance Contrast (`W:K`)** | 31.47:1 | **29.84:1** *(-5.2%)* | 29.76:1 | 29.98:1 |
| **Max Primary Shift $\Delta xy$ / $\Delta u'v'$** | 0.0000 / 0.0000 | **0.0022 / 0.0028** | 0.0014 / 0.0014 | 0.0011 / 0.0010 |
| **Excitation Purity $p_e$ (R / G / B)** | 91.29% / 85.81% / 95.03% | **91.33% / 86.16% / 95.23%** | 91.12% / 85.66% / 95.00% | 91.15% / 85.70% / 94.97% |
| **Spectral FWHM (R / G / B)** | 27.19 / 20.00 / 14.95 nm | **27.41 / 20.53 / 15.07 nm** | 27.45 / 20.13 / 14.95 nm | 26.65 / 20.23 / 14.96 nm |
| **$\pm 25\text{ nm}$ In-Band Power (R / G / B)** | 84.60% / 86.38% / 89.03% | **84.41% / 86.31% / 89.07%** | 84.46% / 86.26% / 88.97% | 84.47% / 86.29% / 88.95% |
| **Max OOB Peak (> $\pm 40\text{ nm}$)** | -12.12 / -14.97 / -17.18 dB | **-11.92 / -14.84 / -16.86 dB** | -11.90 / -14.76 / -16.98 dB | -12.12 / -14.86 / -17.16 dB |

With `--block-jitter 0` (narrow-line fallback, 24 clusters), `--fast` preserves `99.98%` sRGB coverage, identical FWHM (`0.81 / 0.53 / 0.39 nm`), `Δxy ≤ 0.0006`, and `W:K = 31.41:1` vs. `32.92:1` baseline.

Summary of known trade-offs in `--fast` mode:
- **Diffraction efficiency**: Weighted efficiency loss is **0.18%** across the 4-color artwork (worst primary R620 is **-0.52%**, i.e., **-0.26%** coherent amplitude), well within a 1% budget.
- **Color gamut & spectral purity**: 8-bin phase quantization introduces **no spurious harmonic sidebands** (`max OOB` stays within `0.32 dB` of baseline at the same broadened spectral skirts), keeping sRGB coverage at **99.83%**, excitation purity within `+0.04..+0.35 pp` of baseline, FWHM within `+0.12..+0.53 nm`, and D65 chromaticity shifts below **$\Delta u'v' \le 0.0028$** (below a 1-step JND).
- **White : dark luminance contrast (`W:K`)**: Moves from **31.47:1** to **29.84:1** (**-5.2%** / `-0.23 dB`) because `super_block` + narrow `keep=4` slightly elevates the visible residual haze floor (`DarkY`) of the 313 nm UV `K` pattern by **+5.78%** (rising from ~`3.18%` to ~`3.35%` of white luminance, i.e., **+0.17%** of white luminance; `K`'s median/max visible PSD stays at `-39.79 / -30.12 dB` vs. `-39.84 / -30.51 dB` baseline, with no colored sheen, and `rayink generate --fast` automatically calibrates the palette using `--fast` itself).
- **Phase diversity quantization**: Under default `--radial free --block-jitter 1`, per-group starting phases are quantized to 8 equally spaced values (`0, 1/8, ..., 7/8` cycle) instead of continuous `U[0, 1)`. Because circular moments $\mathbb{E}[e^{i 2\pi k \phi}] = 0$ for all $1 \le k < 8$ and intra-group phase advance remains exact, spectral broadening and isotropic speckle suppression are preserved.
- **RAM usage**: ~500–600 MB RSS (vs ~350 MB baseline) due to `bis_memo`/`super_memo` caches and `batch_clusters = 1024` parallel finishing buffers; `shared_bis_memo` is capped at 8,192 entries per shard (`2M` max entries) to bound memory on non-`free` radial modes.
- **CPU-only**: `--fast` cannot be combined with `--gpu` (for GPU acceleration, use `--gpu --gpu-bis-suffix`). Conversely, `--sub-blocks > 1` monochrome refinement is CPU-only (`--fast` supported, `--gpu` unsupported).

### Profiling Breakdown (`RAYINK_PROF=1`)

Set `RAYINK_PROF=1` to print per-stage timings to stderr during generation or verification:

```bash
RAYINK_PROF=1 target/release/rayink generate --testcard --out out/art.img
```

Typical CPU time breakdown during generation:
- Intra-block Viterbi DP (`solve`): ~63%
- Memoization lookup & boundary merge: ~17%
- Direct-solve endpoint enumeration (`path` + `fail_mask`): ~10%
- Serial finishing (bridge, ECC, modulation): ~4%

### Speed vs. Quality Knobs

Default solver parameters (`keep = 24`, `tkeep = 12`, `beam_in = 5.0`, `g_m = 3`) are chosen to preserve zero bit differences across all 8 block-end greedy DC variants and near-optimal diffraction amplitude. Lowering `beam_in` below `5.0` introduces non-robust DC decisions and is not recommended.

---

## 3. Optional CUDA Generation & Verification Accelerators

### CUDA Generator (`rayink generate --gpu`, in-process)

To accelerate image generation on an NVIDIA GPU (`rds_max <= 12`, `keep <= 24`, `--sub-blocks 1`, including `--mono` and `--binary`), `crates/rayink-core/src/gpu.rs` loads `rayink_gpugen.{dll,so}` (`cuda/gpugen.cu`) in-process inside `rayink` and restructures `plan_range` and `Finisher` for GPU execution:

- **Spaced Warmup & Read-Only VRAM Memo Table**: Warms up 256 spaced clusters on CPU (~134k entries, ~32 MB VRAM) and runs `memo_span_kernel` with 1 warp per cluster and shared-memory Top-24 merging (~2,320 clusters/s across the 93.7% memo-hit blocks; ~0.14% miss fallback).
- **234-State Shared-Memory Pull-DP (`direct_bis_kernel`)**: Folds the 17PP parser state space down to 18 reachable classes × 13 parity-locked RDS values (`234` states/layer) with 9-group source-state max collapse, running exact in-block trellis (`beam_in = 0.0`) with parallel traceback and `b_clean - beam` filtered inline robustness repair (`0` differing bits across all 16 drive variants on 2,048 real-artwork clusters).
- **Opt-In BIS Suffix Memo (`--bis-suffix` / `--gpu-bis-suffix`)**: Off by default. Precomputes an SoA suffix table (`SuffixKey` + `SuffixPayload`, `0.31 s` once for 4 period bins) after the BIS byte's last fixed bit (`L_split ∈ {9, 7, 6}`), trimming BIS Pull-DP from 23 layers to a 6–9 layer prefix (`direct_bis_kernel` drops from `2,448 ms` to `1,482 ms` per 1024 clusters; extrapolated 25 GB disc drops from `24.5 min` to `18.3 min`, `0/16` variant bit diffs, and `amp_coherent` within `≤ 0.10%` of default GPU), with automatic fallback to exact 23-layer DP whenever uncached or unrepaired.
- **Refactored 3-Stage `Finisher`**: Overlaps GPU batch solving with parallel CPU baseline ECC (`solve_user` + `ecc_cluster`), then runs a serial finisher with a 16-bin phase-aware cached 20-byte frame-0 bridge, GF(2) delta ECC (`apply_bridge_delta`, touching only 5 sectors), and an allocation-free codeword-step tail modulator.

### CUDA Verifier (`rayink verify --gpu`, in-process)

Unlike generation, **verification** is embarrassingly parallel across clusters: every cluster is verified independently from its starting channel state recorded in `<image>.states` (supports color, `--mono`, and `--binary` jobs at `--sub-blocks 1`; jobs with `--sub-blocks > 1` must be verified on CPU).

- **CPU producer (`crates/rayink-core/src/gpu.rs`)**: Reads 8192-cluster batches, computes ECC rows and per-block target phases in parallel via Rayon, and overlaps preparation with GPU execution via a double-buffered channel.
- **GPU consumer (`cuda/vverify.cu`)**: Runs two separate kernels (`vverify_kernel` for 17PP encoding + coherent amplitude + RDS/run-length stats + polar preview accumulation, and `vverify_variants_kernel` for the 16 greedy DC drive variants).
- **Accuracy**: Matches CPU verification on chain breaks (0), RDS range, run-length histogram, and all 16 variant bit counts; coherent amplitudes agree within `≤ 2 × 10⁻⁶` (f32 accumulation).

See [`cuda/README.md`](../cuda/README.md) for Windows and Linux `nvcc` build instructions.
