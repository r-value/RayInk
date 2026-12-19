//! RayInk command-line interface (pure Rust).
//!
//!   rayink palette  [--mono] [--K 0.60] [--save palette.json]
//!   rayink preview  --image pic.png --out preview.png [disc / view options]
//!   rayink generate --image pic.png --out art.img [disc / view options]
//!   rayink generate --testcard      --out card.img --r-out 27
//!   rayink card     --media bd-re --out card.img [--kind default|red|mono]
//!   rayink calchart --media bd-re --out cal.img [--mono]
//!   rayink twist    --media bd-re --inner-outer IN,OUT,SECTORS --measure 24.9:0,33.5:4,...
//!   rayink verify   --job art.img.job.json [--gpu]

use clap::{ArgAction, ArgGroup, Args, Parser, Subcommand, ValueEnum};
use rayink_cli::npy::{self, TargetArray};
use rayink_cli::{art, card, img, preview, profile};
use rayink_core::consts::{
    CHANNEL_BIT_NM, CLUSTER_USER, DATA_ZONE_FIRST_PSN, DATA_ZONE_R0_MM, TRACK_PITCH_NM, WOBBLE_CBS,
};
use rayink_core::gen::{self, FinishMode, Job, LockSpec, StrategySpec};
use rayink_core::geom::{fit_twist, zone_offset, Geometry, Media, Pattern, PhaseModel};
use rayink_core::gpu;
use rayink_core::optics::{self, PaletteMixer};
use rayink_core::verify::{self, AccGrid};
use rayink_udf::{format_size, plan_hybrid_layout, verify_udf_image, write_base_iso, write_udf_image, HybridSummary};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

const STRATS: [(&str, u8, u8); 16] = [
    ("end", 0, 0),
    ("pre", 0, 0),
    ("peak", 0, 0),
    ("sumsq", 0, 0),
    ("end", 1, 0),
    ("pre", 1, 0),
    ("peak", 1, 0),
    ("sumsq", 1, 0),
    ("end", 0, 1),
    ("pre", 0, 1),
    ("peak", 0, 1),
    ("sumsq", 0, 1),
    ("end", 1, 1),
    ("pre", 1, 1),
    ("peak", 1, 1),
    ("sumsq", 1, 1),
];

fn default_gpugen_lib() -> String {
    if cfg!(windows) {
        "out/rayink_gpugen.dll".into()
    } else {
        "out/librayink_gpugen.so".into()
    }
}

fn default_cuda_lib() -> String {
    if cfg!(windows) {
        "out/rayink_cuda.dll".into()
    } else {
        "out/librayink_cuda.so".into()
    }
}

fn parse_u32_auto(s: &str) -> Result<u32, String> {
    let t = s.trim();
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16).map_err(|e| format!("invalid hex integer {s:?}: {e}"))
    } else if let Some(bin) = t.strip_prefix("0b").or_else(|| t.strip_prefix("0B")) {
        u32::from_str_radix(bin, 2).map_err(|e| format!("invalid binary integer {s:?}: {e}"))
    } else if let Some(oct) = t.strip_prefix("0o").or_else(|| t.strip_prefix("0O")) {
        u32::from_str_radix(oct, 8).map_err(|e| format!("invalid octal integer {s:?}: {e}"))
    } else {
        t.parse::<u32>().map_err(|e| format!("invalid integer {s:?}: {e}"))
    }
}

fn parse_wavelengths(s: &str) -> Result<[f64; 3], String> {
    let parts: Vec<&str> = s.split(',').collect();
    if parts.len() != 3 {
        return Err(format!("--wavelengths expects 3 comma-separated nm values, got {s:?}"));
    }
    Ok([
        parts[0].trim().parse::<f64>().map_err(|e| format!("bad R wavelength: {e}"))?,
        parts[1].trim().parse::<f64>().map_err(|e| format!("bad G wavelength: {e}"))?,
        parts[2].trim().parse::<f64>().map_err(|e| format!("bad B wavelength: {e}"))?,
    ])
}

fn parse_inner_outer(s: &str) -> Result<(f64, f64, u64, [f64; 3]), String> {
    let vals: Vec<f64> = s
        .split(',')
        .map(|t| t.trim().parse::<f64>().map_err(|e| format!("bad --inner-outer value {t:?}: {e}")))
        .collect::<Result<_, _>>()?;
    if vals.len() != 3 && vals.len() != 6 {
        return Err("--inner-outer takes IN,OUT,SECTORS or IN,OUT,SECTORS,C1,C2,C3".into());
    }
    let coeffs = if vals.len() == 6 { [vals[3], vals[4], vals[5]] } else { [0.0, 0.0, 0.0] };
    if !(vals[2] >= 0.0) {
        return Err("SECTORS must be non-negative".into());
    }
    Ok((vals[0], vals[1], vals[2] as u64, coeffs))
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
enum MediaArg {
    #[value(name = "bd-r")]
    BdR,
    #[value(name = "bd-re")]
    BdRe,
}

impl MediaArg {
    fn to_media(self) -> Media {
        match self {
            MediaArg::BdR => Media::BdR,
            MediaArg::BdRe => Media::BdRe,
        }
    }
    fn as_str(self) -> &'static str {
        self.to_media().as_str()
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
enum FinishModeArg {
    Auto,
    Serial,
    Parallel,
}

impl FinishModeArg {
    fn to_mode(self) -> FinishMode {
        match self {
            FinishModeArg::Auto => FinishMode::Auto,
            FinishModeArg::Serial => FinishMode::Serial,
            FinishModeArg::Parallel => FinishMode::Parallel,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
enum PreviewModeArg {
    Sheet,
    Predict,
    Target,
    Gamut,
    View,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
enum CardKindArg {
    Default,
    Red,
    Mono,
}

#[derive(Parser, Debug)]
#[command(
    name = "rayink",
    version,
    about = "Blu-ray diffraction artwork generator, previewer, test-card builder, and verifier"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Calibrate and print the pattern palette
    Palette {
        #[command(flatten)]
        common: CommonArgs,
        /// Also write the calibration (JSON) to this file, e.g. for tools/plot_gamut.py
        #[arg(long)]
        save: Option<PathBuf>,
    },
    /// Fast pre-generation disc layout diagnostics and visual preview
    Preview {
        #[command(flatten)]
        common: CommonArgs,
        #[command(flatten)]
        artwork: ArtworkArgs,
        /// Output view: 2x2 contact sheet (default), palette prediction, target framing, gamut clipping, or viewing-angle dispersion
        #[arg(long, value_enum, default_value_t = PreviewModeArg::Sheet, help_heading = "preview options")]
        mode: PreviewModeArg,
        /// Draw physical disc guides, LBA 0 / end radii, dark arcs, and azimuth ticks on all panels
        #[arg(long, action = ArgAction::SetTrue, overrides_with = "no_overlay", help_heading = "preview options")]
        overlay: bool,
        /// Disable physical guide overlays
        #[arg(long = "no-overlay", action = ArgAction::SetTrue, help_heading = "preview options")]
        no_overlay: bool,
        /// Viewing azimuth (deg) for the dispersion sector preview
        #[arg(long = "view-deg", default_value_t = 0.0, help_heading = "preview options")]
        view_deg: f64,
        /// Disc canvas width/height in pixels per panel
        #[arg(long, default_value_t = 1200, help_heading = "preview options")]
        size: usize,
        /// Half width of the rendered disc view (mm)
        #[arg(long = "view-mm", default_value_t = 60.0, help_heading = "preview options")]
        view_mm: f64,
        /// Use fast analytic palette approximation (no full cluster calibration needed)
        #[arg(long = "fast-palette", help_heading = "preview options")]
        fast_palette: bool,
        /// Optional measured colour profile JSON from tools/fit_profile.py
        #[arg(long, help_heading = "preview options")]
        profile: Option<PathBuf>,
        /// Also save individual target/predict/view/gamut PNGs next to --out
        #[arg(long = "save-all", help_heading = "preview options")]
        save_all: bool,
        /// Write layout and diagnostic metrics to a JSON file
        #[arg(long, help_heading = "preview options")]
        report: Option<PathBuf>,
    },
    /// Image or test card -> user data image
    Generate {
        #[command(flatten)]
        common: CommonArgs,
        #[command(flatten)]
        artwork: ArtworkArgs,
        /// CPU fast mode (~15x faster, ~4 min/25 GB on 16 threads, 0/16 variant diffs)
        #[arg(long)]
        fast: bool,
        /// Enable opt-in split-layer suffix memo for fixed-BIS blocks (CPU or GPU)
        #[arg(long = "bis-suffix")]
        bis_suffix: bool,
        /// Use CUDA generator in-process via shared library
        #[arg(long)]
        gpu: bool,
        /// Path to CUDA generator shared library
        #[arg(long = "gpu-dll", default_value_t = default_gpugen_lib())]
        gpu_dll: String,
        /// Clusters per GPU batch (0 = auto)
        #[arg(long = "gpu-batch", default_value_t = 0)]
        gpu_batch: usize,
        /// CPU warmup clusters for memo table (0 = auto)
        #[arg(long = "gpu-warmup", default_value_t = 0)]
        gpu_warmup: usize,
        /// Enable precomputed suffix-memo acceleration for BIS blocks on GPU
        #[arg(long = "gpu-bis-suffix")]
        gpu_bis_suffix: bool,
    },
    /// Ring test card: modes, drive models and index rings side by side
    Card {
        #[command(flatten)]
        common: CommonArgs,
        #[arg(long)]
        out: String,
        /// default: full diagnostic ring card; red: pure-red phase-cell ladder; mono: monochrome optical + resolution test card
        #[arg(long, value_enum, default_value_t = CardKindArg::Default)]
        kind: CardKindArg,
        /// With --kind red: how often the ladder is repeated at other radii
        #[arg(long, default_value_t = 2)]
        runs: usize,
        /// Inner radius of the card (mm), default: radius of LBA 0
        #[arg(long = "r-in", default_value_t = 0.0)]
        r_in: f64,
        /// Outer radius of the card (mm), default: end of user area
        #[arg(long = "r-out", default_value_t = 0.0)]
        r_out: f64,
        /// Skip the simulated-burn check of every band
        #[arg(long = "no-verify")]
        no_verify: bool,
        /// Multiply all band widths (0.5: half the radial extent)
        #[arg(long, default_value_t = 1.0)]
        scale: f64,
        /// Plan the card, write .card.json / .card.md / .legend.png; generate no image
        #[arg(long = "layout-only")]
        layout_only: bool,
        /// Use CPU fast mode lock preset when generating the card
        #[arg(long)]
        fast: bool,
    },
    /// Colour-calibration chart: patches of known area fraction to fit primaries from a photo
    Calchart {
        #[command(flatten)]
        common: CommonArgs,
        #[arg(long)]
        out: String,
        /// Inner radius of the chart (mm), default: radius of LBA 0
        #[arg(long = "r-in", default_value_t = 0.0)]
        r_in: f64,
        /// Outer radius of the chart (mm), default: end of user area
        #[arg(long = "r-out", default_value_t = 0.0)]
        r_out: f64,
        /// Skip the simulated-burn check of every patch
        #[arg(long = "no-verify")]
        no_verify: bool,
        /// Multiply all patch widths
        #[arg(long, default_value_t = 1.0)]
        scale: f64,
        /// Plan the chart, write the layout table and legend; generate no image
        #[arg(long = "layout-only")]
        layout_only: bool,
    },
    /// Correct the geometry from the index rings of a burnt test card
    Twist {
        #[arg(long, value_enum, default_value_t = MediaArg::BdR)]
        media: MediaArg,
        #[arg(long = "lba0-psn", value_parser = parse_u32_auto)]
        lba0_psn: Option<u32>,
        #[arg(long, default_value_t = CHANNEL_BIT_NM)]
        cb: f64,
        /// The preset the card was generated with: IN,OUT,SECTORS[,C1,C2,C3]
        #[arg(long = "inner-outer", value_name = "IN,OUT,SECTORS[,C1,C2,C3]")]
        inner_outer: String,
        /// For every index ring: R:DEG,R:DEG,...
        #[arg(long, value_name = "R:DEG,R:DEG,...")]
        measure: String,
        /// Also fit the linear pitch coefficient (needs 4 rings)
        #[arg(long = "fit-linear")]
        fit_linear: bool,
    },
    /// Simulate the burn of a generated image and analyse it
    Verify {
        #[arg(long)]
        job: PathBuf,
        /// Check all 16 drive variants on every n-th cluster
        #[arg(long = "variants-every", default_value_t = 64)]
        variants_every: u64,
        #[arg(long, default_value_t = 0)]
        clusters: u64,
        #[arg(long = "cell-um", default_value_t = 100.0)]
        cell_um: f64,
        /// Angular preview cells (keep cells >= one frame = 144 um long)
        #[arg(long, default_value_t = 720)]
        nt: usize,
        #[arg(long, default_value_t = 1200)]
        size: usize,
        /// Half width of the rendered view (mm)
        #[arg(long = "view-mm", default_value_t = 60.0)]
        view_mm: f64,
        /// Use CUDA verifier in-process via shared library
        #[arg(long)]
        gpu: bool,
        /// Path to CUDA verifier shared library
        #[arg(long = "gpu-dll", default_value_t = default_cuda_lib())]
        gpu_dll: String,
        /// Clusters per GPU batch (0 = auto)
        #[arg(long = "gpu-batch", default_value_t = 0)]
        gpu_batch: usize,
    },
}

#[derive(Args, Debug, Clone)]
struct CommonArgs {
    /// Disc layout preset: bd-r (PSN 0x100000, 381856 cl) or bd-re (PSN 0x120000, 369568 cl)
    #[arg(long, value_enum, default_value_t = MediaArg::BdR, help_heading = "disc parameters")]
    media: MediaArg,
    /// Radius (mm) where the data zone (PSN 0x100000) starts
    #[arg(long, default_value_t = DATA_ZONE_R0_MM, help_heading = "disc parameters")]
    r0: f64,
    /// Track pitch (um)
    #[arg(long, default_value_t = TRACK_PITCH_NM / 1000.0, help_heading = "disc parameters")]
    pitch: f64,
    /// Channel bit length (nm)
    #[arg(long, default_value_t = CHANNEL_BIT_NM, help_heading = "disc parameters")]
    cb: f64,
    /// Calibrated DiscImageStudio preset: IN,OUT,SECTORS[,C1,C2,C3]
    #[arg(long = "inner-outer", value_name = "IN,OUT,SECTORS[,C1,C2,C3]", help_heading = "disc parameters")]
    inner_outer: Option<String>,
    /// Azimuth of the first channel bit (turns)
    #[arg(long, default_value_t = 0.0, help_heading = "disc parameters")]
    theta0: f64,
    /// PSN of LBA 0 of the image (decimal or 0x hex; default from --media)
    #[arg(long = "lba0-psn", value_parser = parse_u32_auto, help_heading = "disc parameters")]
    lba0_psn: Option<u32>,
    /// Size of the user data area in clusters (default from --media)
    #[arg(long = "user-clusters", help_heading = "disc parameters")]
    user_clusters: Option<u64>,

    /// Random phase per group of DC blocks (cycles); 0 = off
    #[arg(
        long = "block-jitter",
        default_value_t = 1.0,
        help_heading = "phase diversity (defaults verified on real discs)"
    )]
    block_jitter: f64,
    /// DC blocks (5.1 um each) per phase group (default: 4 colour, 2 --mono)
    #[arg(long = "block-group", help_heading = "phase diversity (defaults verified on real discs)")]
    block_group: Option<u32>,

    /// Radial phase mode: aligned, free (default), or track
    #[arg(long, default_value = "free", help_heading = "advanced / experimental phase options")]
    radial: String,
    /// Aligned: radial width of constant-line-count zones (um)
    #[arg(long = "zone-um", default_value_t = 50.0, help_heading = "advanced / experimental phase options")]
    zone_um: f64,
    /// Extra phase step between neighbouring tracks growing by this many cycles per track
    #[arg(long, default_value_t = 0.0, help_heading = "advanced / experimental phase options")]
    chirp: f64,
    /// Random phase per track (cycles)
    #[arg(long = "track-jitter", default_value_t = 0.0, help_heading = "advanced / experimental phase options")]
    track_jitter: f64,
    /// Random phase per frame (144 um) (cycles)
    #[arg(long = "frame-jitter", default_value_t = 0.0, help_heading = "advanced / experimental phase options")]
    frame_jitter: f64,

    /// Monochrome bright/dark diffraction mode (2 patterns: bright grating + UV dark)
    #[arg(long, help_heading = "viewing geometry / palette")]
    mono: bool,
    /// Bright grating wavelength (nm) in --mono mode
    #[arg(long = "mono-wavelength", default_value_t = art::DEFAULT_MONO_WAVELENGTH, help_heading = "viewing geometry / palette")]
    mono_wavelength: f64,
    /// Viewing factor sin(theta_in)+sin(theta_out) along the track
    #[arg(short = 'K', long = "K", default_value_t = art::DEFAULT_K, help_heading = "viewing geometry / palette")]
    k: f64,
    /// R,G,B primaries in nm
    #[arg(long, default_value = "620,535,458", help_heading = "viewing geometry / palette")]
    wavelengths: String,
    /// Period (channel bits) of the dark pattern
    #[arg(long = "dark-period", default_value_t = art::DEFAULT_DARK_PERIOD, help_heading = "viewing geometry / palette")]
    dark_period: f64,
    /// Light source: planck:<K> or E
    #[arg(long, default_value = "planck:6500", help_heading = "viewing geometry / palette")]
    light: String,

    /// DC-lock margin (mirror point >= gm at every DC control point)
    #[arg(long, default_value_t = 3, help_heading = "drive model / lock")]
    gm: i32,
    /// Greedy DC criterion: end, pre, peak, sumsq
    #[arg(long, default_value = "end", help_heading = "drive model / lock")]
    criterion: String,
    #[arg(long, default_value_t = 0, help_heading = "drive model / lock")]
    placeholder: u8,
    #[arg(long, default_value_t = 0, help_heading = "drive model / lock")]
    tie: u8,
    #[arg(long, default_value = "continuous", help_heading = "drive model / lock")]
    link: String,

    /// Cache directory for palette calibration
    #[arg(long, default_value = "out/cal")]
    workdir: PathBuf,
    #[arg(long, default_value_t = 0)]
    threads: usize,
    /// Cluster finishing mode: auto, serial, or parallel
    #[arg(long = "finish-mode", value_enum, default_value_t = FinishModeArg::Auto)]
    finish_mode: FinishModeArg,
    /// Clusters per speculative chain in parallel finishing (0 = auto)
    #[arg(long = "finish-chain", default_value_t = 0)]
    finish_chain: usize,
    /// Clusters per design/finish batch (0 = auto)
    #[arg(long = "batch-clusters", default_value_t = 0)]
    batch_clusters: usize,
}

#[derive(Args, Debug, Clone)]
#[command(group(ArgGroup::new("source").required(true).args(["image", "testcard", "radial_testcard"])))]
struct ArtworkArgs {
    #[arg(long)]
    image: Option<PathBuf>,
    /// Built-in test card (colour bands, hue wheel, grey wedge, saturation ramps)
    #[arg(long)]
    testcard: bool,
    /// Full-circle ring test card; needs >=25.5 mm radial extent
    #[arg(long = "radial-testcard")]
    radial_testcard: bool,
    #[arg(long)]
    out: String,
    /// Inner radius of the picture (mm), default: radius of LBA 0
    #[arg(long = "r-in", default_value_t = 0.0)]
    r_in: f64,
    /// Outer radius of the picture (mm), default: end of user area
    #[arg(long = "r-out", default_value_t = 0.0)]
    r_out: f64,
    /// Disc radius that touches the image border (mm)
    #[arg(long = "fit-radius")]
    fit_radius: Option<f64>,
    #[arg(long)]
    mirror: bool,
    /// Rotate the picture (turns)
    #[arg(long, default_value_t = 0.0)]
    rotate: f64,
    /// Number of clusters to write (default: up to r-out)
    #[arg(long, default_value_t = 0)]
    clusters: u64,
    /// Target pixel size (um); default: 50 colour, 10 --mono, 0 --binary
    #[arg(long = "cell-um")]
    cell_um: Option<f64>,
    /// Angular resolution of the mixture map
    #[arg(long, default_value_t = 4096)]
    nt: usize,
    /// DC blocks (5.14 um each) per colour/brightness cell along the track
    #[arg(long = "color-blocks")]
    color_blocks: Option<usize>,
    /// Sub-divisions per DC block along the track (1..69)
    #[arg(long = "sub-blocks", default_value_t = 1)]
    sub_blocks: usize,

    /// Extreme-resolution 1-bit binary mode (implies --mono, --cell-um 0, --color-blocks 1)
    #[arg(long, help_heading = "monochrome binary options (extreme resolution)")]
    binary: bool,
    /// How non-1-bit images are converted in --binary mode: threshold, otsu, floyd-steinberg
    #[arg(
        long = "binary-method",
        default_value = "threshold",
        help_heading = "monochrome binary options (extreme resolution)"
    )]
    binary_method: String,
    /// 0..255 brightness cutoff for --binary --binary-method threshold
    #[arg(long, default_value_t = 128, help_heading = "monochrome binary options (extreme resolution)")]
    threshold: u16,
    /// Invert bright and dark in --mono / --binary mode
    #[arg(long, help_heading = "monochrome binary options (extreme resolution)")]
    invert: bool,

    /// 0 = mix colours track by track (dither, default); n > 0 = contiguous colour stripes
    #[arg(long = "stripe-tracks", default_value_t = 0, help_heading = "advanced / experimental layout options")]
    stripe_tracks: u64,
    /// > 0: make brightness by switching blocks of this arc length to the dark pattern
    #[arg(long = "gate-um", default_value_t = 0.0, help_heading = "advanced / experimental layout options")]
    gate_um: f64,

    /// File or directory to pack into a readable UDF 2.01 filesystem (repeatable)
    #[arg(long = "data", value_name = "PATH", help_heading = "hybrid data + artwork (reserve a ring for real files)")]
    data: Vec<PathBuf>,
    /// Existing ISO/UDF image to place at LBA 0 and fill the outer ring with artwork
    #[arg(
        long = "base-iso",
        value_name = "ISO",
        help_heading = "hybrid data + artwork (reserve a ring for real files)"
    )]
    base_iso: Option<PathBuf>,
    /// Where to place user files: inner (default) or outer
    #[arg(
        long = "data-ring",
        default_value = "inner",
        help_heading = "hybrid data + artwork (reserve a ring for real files)"
    )]
    data_ring: String,
    /// UDF volume label when using --data
    #[arg(
        long = "volume-label",
        default_value = "RAYINK",
        help_heading = "hybrid data + artwork (reserve a ring for real files)"
    )]
    volume_label: String,
}

struct ResolvedArtwork {
    color_blocks: usize,
    sub_blocks: usize,
    cell_um: f64,
    threshold: u8,
}

fn validate_common(c: &mut CommonArgs) -> Result<(), String> {
    if !matches!(c.radial.as_str(), "aligned" | "free" | "track") {
        return Err(format!("--radial must be aligned, free, or track, got {:?}", c.radial));
    }
    if !matches!(c.criterion.as_str(), "end" | "pre" | "peak" | "sumsq") {
        return Err(format!("--criterion must be end, pre, peak, or sumsq, got {:?}", c.criterion));
    }
    if !matches!(c.link.as_str(), "continuous" | "reset") {
        return Err(format!("--link must be continuous or reset, got {:?}", c.link));
    }
    if c.block_group.is_none() {
        c.block_group = Some(if c.mono { art::DEFAULT_MONO_BLOCK_GROUP } else { 4 });
    }
    Ok(())
}

fn resolve_artwork(c: &mut CommonArgs, a: &ArtworkArgs) -> Result<ResolvedArtwork, String> {
    if a.binary {
        c.mono = true;
    }
    validate_common(c)?;
    let sub_blocks = a.sub_blocks;
    if !(1..=WOBBLE_CBS).contains(&sub_blocks) {
        return Err(format!("--sub-blocks must be in 1..={WOBBLE_CBS}"));
    }
    let color_blocks = a.color_blocks.unwrap_or(if c.mono || sub_blocks > 1 { 1 } else { 0 });
    if sub_blocks > 1 && color_blocks != 1 {
        return Err("--sub-blocks > 1 requires --color-blocks 1".into());
    }
    if !matches!(a.binary_method.as_str(), "threshold" | "otsu" | "floyd-steinberg") {
        return Err(format!("--binary-method must be threshold, otsu, or floyd-steinberg, got {:?}", a.binary_method));
    }
    if a.threshold > 255 {
        return Err("--threshold must be in 0..=255".into());
    }
    let cell_um = a.cell_um.unwrap_or(if a.binary {
        0.0
    } else if c.mono {
        10.0
    } else {
        50.0
    });
    Ok(ResolvedArtwork { color_blocks, sub_blocks, cell_um, threshold: a.threshold as u8 })
}

fn disc_setup(c: &CommonArgs) -> Result<(Geometry, u32, u64), String> {
    let m = c.media.to_media();
    let lba0 = c.lba0_psn.unwrap_or_else(|| m.lba0_psn());
    let user = if let Some(u) = c.user_clusters {
        u
    } else {
        let delta = zone_offset(lba0)? as i64 - zone_offset(m.lba0_psn())? as i64;
        (m.clusters() as i64 - delta).max(0) as u64
    };
    let geo = if let Some(ref io) = c.inner_outer {
        let (inner, outer, sectors, coeffs) = parse_inner_outer(io)?;
        Geometry::from_inner_outer(inner, outer, sectors, coeffs, lba0, c.cb, c.theta0)?
    } else {
        let mut g = Geometry::nominal();
        g.r0_mm = c.r0;
        g.track_pitch_um = c.pitch;
        g.cb_nm = c.cb;
        g.theta0_turns = c.theta0;
        g
    };
    Ok((geo, lba0, user))
}

fn phase_model(c: &CommonArgs, fast: bool) -> PhaseModel {
    let mut ph = PhaseModel { zone_um: c.zone_um, ..PhaseModel::default() };
    if c.radial != "aligned" {
        ph.mode = c.radial.clone();
    }
    ph.chirp = c.chirp;
    ph.track_jitter = c.track_jitter;
    ph.frame_jitter = c.frame_jitter;
    ph.block_jitter = c.block_jitter;
    let bg = c.block_group.unwrap_or(if c.mono { art::DEFAULT_MONO_BLOCK_GROUP } else { 4 });
    if c.block_jitter > 0.0 && bg > 1 {
        ph.block_group = bg;
    }
    if fast && c.block_jitter > 0.0 && c.radial == "free" {
        ph.block_phi_bins = 8;
    }
    ph
}

fn build_palette(c: &CommonArgs) -> Result<Vec<Pattern>, String> {
    if c.mono {
        Ok(art::mono_patterns_for(c.k, c.mono_wavelength, c.dark_period, c.cb))
    } else {
        let wl = parse_wavelengths(&c.wavelengths)?;
        Ok(art::patterns_for(c.k, wl, c.dark_period, c.cb))
    }
}

fn setup(
    c: &CommonArgs,
    fast: bool,
) -> Result<(Geometry, Vec<Pattern>, LockSpec, StrategySpec, Vec<art::CalEntry>, PaletteMixer), String> {
    let (geo, _lba0, _user) = disc_setup(c)?;
    let palette = build_palette(c)?;
    let lock = if fast {
        let snapped = c.block_jitter > 0.0 && c.radial == "free";
        art::fast_lock(c.gm, snapped)
    } else {
        art::default_lock(c.gm)
    };
    let strategy = StrategySpec { criterion: c.criterion.clone(), placeholder: c.placeholder, tie: c.tie };
    let mut cal_geo = Geometry::nominal();
    cal_geo.r0_mm = DATA_ZONE_R0_MM;
    cal_geo.track_pitch_um = TRACK_PITCH_NM / 1000.0;
    cal_geo.cb_nm = c.cb;
    cal_geo.theta0_turns = 0.0;
    let cal = art::calibrate_palette(
        &palette,
        c.k,
        &cal_geo,
        &lock,
        &strategy,
        &c.light,
        &c.workdir,
        12,
        &phase_model(c, fast),
    )?;
    let mixer = art::mixer_from_calibration(&cal, &c.light, 1.0)?;
    Ok((geo, palette, lock, strategy, cal, mixer))
}

fn print_palette(cal: &[art::CalEntry], mixer: &PaletteMixer) -> (f64, f64) {
    let two_over_pi = 2.0 / std::f64::consts::PI;
    println!("pattern  period(cb)  lambda(nm)  amplitude  /(2/pi)   vs binary bound  robust(16 drive variants)   xy");
    for c in cal {
        let rob =
            if c.variant_diff_bits == 0 { "yes".to_string() } else { format!("{} bits differ", c.variant_diff_bits) };
        let [x, y] = optics::xy(c.xyz);
        println!(
            "  {:<5}  {:8.3}   {:8.1}   {:.4}    {:.3}      {:.4}          {:<14}      ({:.3}, {:.3})",
            c.name,
            c.period_cb,
            c.wavelength_nm,
            c.amp_designed,
            c.amp_designed / two_over_pi,
            c.eff_vs_binary_bound,
            rob,
            x,
            y
        );
    }
    match mixer {
        PaletteMixer::Mono(m) => {
            let contrast = m.contrast();
            println!("monochrome luminance contrast bright : dark pattern = {contrast:.1} : 1");
            (1.0, contrast)
        }
        PaletteMixer::Rgb(m) => {
            let (cov, _pr) = m.gamut_coverage(200);
            let w = m.fractions([1.0, 1.0, 1.0]);
            let white = [
                w[0] * cal[0].xyz[0] + w[1] * cal[1].xyz[0] + w[2] * cal[2].xyz[0] + w[3] * cal[3].xyz[0],
                w[0] * cal[0].xyz[1] + w[1] * cal[1].xyz[1] + w[2] * cal[2].xyz[1] + w[3] * cal[3].xyz[1],
                w[0] * cal[0].xyz[2] + w[1] * cal[1].xyz[2] + w[2] * cal[2].xyz[2] + w[3] * cal[3].xyz[2],
            ];
            let contrast = white[1] / cal[3].xyz[1].max(1e-18);
            println!("sRGB chromaticity triangle covered: {:.1} %", 100.0 * cov);
            println!("area fractions for sRGB white: R {:.3}  G {:.3}  B {:.3}  (dark {:.3})", w[0], w[1], w[2], w[3]);
            println!("luminance contrast white : dark pattern = {contrast:.1} : 1");
            (cov, contrast)
        }
    }
}

fn cmd_palette(mut common: CommonArgs, save: Option<PathBuf>) -> Result<(), String> {
    validate_common(&mut common)?;
    let (_geo, _pal, _lock, _strat, cal, mixer) = setup(&common, false)?;
    println!(
        "viewing factor K = {:.3}   (e.g. light at {:.1} deg from the normal, viewed along the normal)",
        common.k,
        common.k.min(1.0).asin().to_degrees()
    );
    print_palette(&cal, &mixer);
    if let Some(p) = save {
        let json = serde_json::to_string_pretty(&cal).map_err(|e| format!("serialize palette: {e}"))?;
        fs::write(&p, json).map_err(|e| format!("write {}: {e}", p.display()))?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_preview(
    mut common: CommonArgs,
    artwork: ArtworkArgs,
    mode: PreviewModeArg,
    overlay: bool,
    no_overlay: bool,
    view_deg: f64,
    size: usize,
    view_mm: f64,
    fast_palette: bool,
    profile_path: Option<PathBuf>,
    save_all: bool,
    report_path: Option<PathBuf>,
) -> Result<(), String> {
    let ra = resolve_artwork(&mut common, &artwork)?;
    let (geo, lba0, user) = disc_setup(&common)?;
    let hybrid = if !artwork.data.is_empty() || artwork.base_iso.is_some() {
        let data_opt = if artwork.data.is_empty() { None } else { Some(artwork.data.as_slice()) };
        Some(plan_hybrid_layout(
            &geo,
            lba0,
            user,
            data_opt,
            artwork.base_iso.as_deref(),
            &artwork.data_ring,
            artwork.r_in,
            artwork.r_out,
            artwork.clusters,
            &artwork.volume_label,
            None,
        )?)
    } else {
        None
    };

    let palette = build_palette(&common)?;
    let phase = phase_model(&common, false);
    let (mixer, light, k_eff, pal_kind) = if let Some(ref pp) = profile_path {
        let (m, l, k) = profile::load_profile(pp, &common.light, common.k)?;
        (m, l, k, "profile")
    } else if fast_palette {
        let cal = preview::fast_calibrate_palette(&palette, common.k, geo.cb_nm, &common.light, &phase)?;
        let m = art::mixer_from_calibration(&cal, &common.light, 1.0)?;
        (m, common.light.clone(), common.k, "fast-analytic")
    } else {
        let (_g, _p, _l, _s, _c, m) = setup(&common, false)?;
        (m, common.light.clone(), common.k, "calibrated")
    };

    let source_kind = if artwork.image.is_some() {
        "image"
    } else if artwork.testcard {
        "testcard"
    } else {
        "radial-testcard"
    };
    let loaded_img = if let Some(ref ip) = artwork.image { Some(img::load_image(ip)?) } else { None };
    let img_size = loaded_img.as_ref().map(|im| im.size());
    let bytes_per_px = if artwork.binary {
        0.125
    } else if common.mono {
        1.0
    } else {
        4.0
    };
    let hyb_sum: Option<&HybridSummary> = hybrid.as_ref().map(|h| &h.summary);
    let info = preview::plan_layout(
        &geo,
        lba0,
        user,
        artwork.r_in,
        artwork.r_out,
        artwork.clusters,
        common.media.as_str(),
        ra.color_blocks,
        ra.cell_um,
        artwork.nt as u64,
        artwork.stripe_tracks,
        img_size,
        artwork.fit_radius,
        source_kind,
        hyb_sum,
        bytes_per_px,
        ra.sub_blocks,
    )?;

    let (target_rgb, active, covered) = if let Some(ref im) = loaded_img {
        preview::sample_disc_cartesian(
            im,
            size,
            info.r_in_mm,
            info.r_out_mm,
            info.r_fit_mm.unwrap_or(info.r_out_mm),
            artwork.mirror,
            artwork.rotate,
            ra.cell_um,
            view_mm,
            common.mono,
            artwork.binary,
            &artwork.binary_method,
            ra.threshold,
            artwork.invert,
        )?
    } else {
        preview::sample_disc_testcard(
            source_kind,
            size,
            info.r_in_mm,
            info.r_out_mm,
            view_mm,
            common.mono,
            artwork.binary,
            &artwork.binary_method,
            ra.threshold,
            artwork.invert,
        )?
    };

    let data_ring_mm = hyb_sum.map(|h| (h.data_r_in_mm, h.data_r_out_mm));
    let meta_ring_mm = hyb_sum.and_then(|h| {
        if h.data_ring == "outer" && h.meta_r_out_mm > h.meta_r_in_mm {
            Some((h.meta_r_in_mm, h.meta_r_out_mm))
        } else {
            None
        }
    });
    let res = preview::evaluate_disc(
        size,
        &target_rgb,
        &active,
        &covered,
        &mixer,
        &palette,
        k_eff,
        geo.cb_nm,
        &light,
        &phase,
        view_deg,
        view_mm,
        data_ring_mm,
        meta_ring_mm,
    )?;

    let (is_mono, cov, contrast) = match &mixer {
        PaletteMixer::Mono(m) => (true, 1.0, m.contrast()),
        PaletteMixer::Rgb(m) => {
            let (c, _) = m.gamut_coverage(200);
            let w = m.fractions([1.0, 1.0, 1.0]);
            let wy = w[0] * m.p[0][1] + w[1] * m.p[1][1] + w[2] * m.p[2][1] + w[3] * m.dark[1];
            (false, c, wy / m.dark[1].max(1e-18))
        }
    };

    let overlay_opt: Option<bool> = if overlay {
        Some(true)
    } else if no_overlay {
        Some(false)
    } else {
        None
    };
    let target_panel = if overlay_opt != Some(false) {
        preview::draw_overlays(size, &res.target, &info, view_mm)
    } else {
        res.target.clone()
    };
    let predict_panel = if overlay_opt == Some(true) {
        preview::draw_overlays(size, &res.predict, &info, view_mm)
    } else {
        res.predict.clone()
    };
    let gamut_panel = if overlay_opt == Some(true) {
        preview::draw_overlays(size, &res.gamut, &info, view_mm)
    } else {
        res.gamut.clone()
    };
    let view_panel = if overlay_opt == Some(true) {
        preview::draw_overlays(size, &res.view, &info, view_mm)
    } else {
        res.view.clone()
    };

    let out_path = Path::new(&artwork.out);
    match mode {
        PreviewModeArg::Sheet => {
            let data_tag = hyb_sum
                .map(|h| {
                    format!(
                        "  data({})={} (r={:.2}..{:.2} mm)",
                        h.data_ring,
                        format_size(h.data_bytes),
                        h.data_r_in_mm,
                        h.data_r_out_mm
                    )
                })
                .unwrap_or_default();
            let sub = if is_mono {
                let mode_tag = if artwork.binary { "binary" } else { "mono" };
                if hyb_sum.is_some() {
                    format!(
                        "{} [{mode_tag}]  art r={:.2}..{:.2} mm  {} art cl ({:.2} GiB total, ~{:.0} min @16t){data_tag}  contrast {contrast:.1}:1",
                        common.media.as_str().to_uppercase(),
                        info.r_in_mm,
                        info.r_out_mm,
                        info.clusters,
                        info.gib,
                        info.est_minutes_16t
                    )
                } else {
                    format!(
                        "{} [{mode_tag}]  art r={:.2}..{:.2} mm  {} cl ({:.2} GiB, ~{:.0} min @16t){data_tag}  contrast {contrast:.1}:1",
                        common.media.as_str().to_uppercase(),
                        info.r_in_mm,
                        info.r_out_mm,
                        info.clusters,
                        info.gib,
                        info.est_minutes_16t
                    )
                }
            } else if hyb_sum.is_some() {
                format!(
                    "{}  art r={:.2}..{:.2} mm  {} art cl ({:.2} GiB total, ~{:.0} min @16t){data_tag}  gamut {:.1}%  OOG {:.1}%",
                    common.media.as_str().to_uppercase(),
                    info.r_in_mm,
                    info.r_out_mm,
                    info.clusters,
                    info.gib,
                    info.est_minutes_16t,
                    100.0 * cov,
                    res.stats.out_of_gamut_pct
                )
            } else {
                format!(
                    "{}  art r={:.2}..{:.2} mm  {} cl ({:.2} GiB, ~{:.0} min @16t){data_tag}  gamut {:.1}%  OOG {:.1}%",
                    common.media.as_str().to_uppercase(),
                    info.r_in_mm,
                    info.r_out_mm,
                    info.clusters,
                    info.gib,
                    info.est_minutes_16t,
                    100.0 * cov,
                    res.stats.out_of_gamut_pct
                )
            };
            let titles = [
                "Target + Physical Guides".to_string(),
                format!("Palette Prediction ({pal_kind})"),
                format!("Viewing Angle ({view_deg:.0} deg, K={k_eff:.2})"),
                if is_mono {
                    "Coverage & Contrast".to_string()
                } else {
                    "Gamut Clipping (intensity ~ sRGB delta) & Uncovered".to_string()
                },
            ];
            let (sw, sh, sheet) = preview::make_contact_sheet(
                size,
                [&target_panel, &predict_panel, &view_panel, &gamut_panel],
                [&titles[0], &titles[1], &titles[2], &titles[3]],
                &sub,
            );
            art::save_png_rgb(out_path, sw, sh, &sheet)?;
        }
        PreviewModeArg::Target => art::save_png_rgb(out_path, size, size, &target_panel)?,
        PreviewModeArg::Predict => art::save_png_rgb(out_path, size, size, &predict_panel)?,
        PreviewModeArg::Gamut => art::save_png_rgb(out_path, size, size, &gamut_panel)?,
        PreviewModeArg::View => art::save_png_rgb(out_path, size, size, &view_panel)?,
    }

    let mut saved = vec![artwork.out.clone()];
    if save_all {
        let (stem, ext) = match artwork.out.rsplit_once('.') {
            Some((s, e)) if !e.contains('/') && !e.contains('\\') => (s.to_string(), format!(".{e}")),
            _ => (artwork.out.clone(), ".png".to_string()),
        };
        for (key, panel) in
            [("target", &target_panel), ("predict", &predict_panel), ("gamut", &gamut_panel), ("view", &view_panel)]
        {
            let p_out = format!("{stem}.{key}{ext}");
            art::save_png_rgb(Path::new(&p_out), size, size, panel)?;
            saved.push(p_out);
        }
    }

    if let Some(rp) = report_path {
        if let Some(parent) = rp.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        #[derive(Serialize)]
        struct Report<'a> {
            layout: &'a preview::LayoutInfo,
            palette_mode: &'a str,
            mono: bool,
            binary: bool,
            #[serde(rename = "K")]
            k: f64,
            light: &'a str,
            gamut_coverage: f64,
            white_dark_contrast: f64,
            stats: &'a preview::PreviewStats,
            outputs: &'a [String],
        }
        let rep = Report {
            layout: &info,
            palette_mode: pal_kind,
            mono: common.mono,
            binary: artwork.binary,
            k: k_eff,
            light: &light,
            gamut_coverage: cov,
            white_dark_contrast: contrast,
            stats: &res.stats,
            outputs: &saved,
        };
        fs::write(&rp, serde_json::to_string_pretty(&rep).map_err(|e| e.to_string())?)
            .map_err(|e| format!("write report {}: {e}", rp.display()))?;
    }

    println!("== preview ({}, {pal_kind} palette, K={k_eff:.3}, {light}) ==", common.media.as_str());
    println!(
        "disc geometry  : r0={:.4} mm, LBA 0 (PSN 0x{:06X}) at {:.4} mm, user end {:.4} mm",
        info.r0_mm, info.lba0_psn, info.r_first_mm, info.r_last_mm
    );
    if let Some(h) = hyb_sum {
        if h.mode == "udf" {
            println!(
                "hybrid data    : UDF 2.01 label={:?} ({} ring), {} file(s), {} dir(s), {} -> r={:.3} .. {:.3} mm ({} clusters)",
                h.volume_label,
                h.data_ring,
                h.file_count,
                h.dir_count,
                format_size(h.data_bytes),
                h.data_r_in_mm,
                h.data_r_out_mm,
                h.data_clusters
            );
        } else {
            println!(
                "hybrid data    : base ISO ({}) -> r={:.3} .. {:.3} mm ({} clusters)",
                format_size(h.data_bytes),
                h.data_r_in_mm,
                h.data_r_out_mm,
                h.data_clusters
            );
        }
    }
    println!(
        "active burn    : r={:.3} .. {:.3} mm, {} art clusters (total {:.2} GiB), written to {:.3} mm (~{:.1} min on 16 threads)",
        info.r_in_mm, info.r_out_mm, info.clusters, info.gib, info.r_written_mm, info.est_minutes_16t
    );
    if !info.dark_arcs.is_empty() {
        let arcs_str =
            info.dark_arcs.iter().map(|x| format!("{}c: {:.2} mm", x.k, x.r_mm)).collect::<Vec<_>>().join(", ");
        println!("parity dark arcs: {arcs_str}");
    }
    if source_kind == "image" {
        if let (Some([sw, sh]), Some([mw, mh]), Some(eff), Some(mib)) =
            (info.src_size, info.map_size, info.eff_um, info.map_mib)
        {
            let sub_tag = if info.sub_blocks > 1 { format!(", sub_blocks={}", info.sub_blocks) } else { String::new() };
            println!(
                "cartesian map  : {sw}x{sh} -> {mw}x{mh} ({eff:.1} um/px, {mib:.1} MiB), r_fit={:.2} mm, dither_cells={}, color_blocks={}{sub_tag}",
                info.r_fit_mm.unwrap_or(info.r_out_mm),
                info.dither_cells.unwrap_or(0),
                info.color_blocks
            );
        }
    }
    if is_mono {
        println!(
            "palette / mono : contrast {contrast:.1}:1, mean/p95 sRGB err {:.3} / {:.3}",
            res.stats.mean_abs_err_srgb, res.stats.p95_abs_err_srgb
        );
        let maf = &res.stats.mean_area_fractions;
        println!(
            "coverage       : uncovered {:.2}%, mean area L {:.3} K {:.3}",
            res.stats.uncovered_pct,
            maf.first().copied().unwrap_or(0.0),
            maf.get(1).copied().unwrap_or(0.0)
        );
    } else {
        println!(
            "palette / color: gamut {:.1}% sRGB, contrast {contrast:.1}:1, mean/p95 sRGB err {:.3} / {:.3}",
            100.0 * cov,
            res.stats.mean_abs_err_srgb,
            res.stats.p95_abs_err_srgb
        );
        let maf = &res.stats.mean_area_fractions;
        println!(
            "coverage / OOG : uncovered {:.2}%, out-of-gamut {:.2}% (max clip {:.3}), mean area R {:.3} G {:.3} B {:.3} K {:.3}",
            res.stats.uncovered_pct,
            res.stats.out_of_gamut_pct,
            res.stats.max_gamut_clip_srgb,
            maf.first().copied().unwrap_or(0.0),
            maf.get(1).copied().unwrap_or(0.0),
            maf.get(2).copied().unwrap_or(0.0),
            maf.get(3).copied().unwrap_or(0.0)
        );
    }
    if ra.sub_blocks > 1 && common.k < 0.70 {
        println!(
            "NOTE: at K={:.2}, 2.57 um half-blocks broaden spectral bandwidth; --K 0.80 --dark-period 6.0 tightens line purity at steeper angles",
            common.k
        );
    }
    for w in &info.warnings {
        println!("WARNING: {w}");
    }
    println!("saved: {}", saved.join(", "));
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_generate(
    mut common: CommonArgs,
    artwork: ArtworkArgs,
    fast: bool,
    bis_suffix: bool,
    use_gpu: bool,
    gpu_dll: String,
    gpu_batch: usize,
    gpu_warmup: usize,
    gpu_bis_suffix: bool,
) -> Result<(), String> {
    let ra = resolve_artwork(&mut common, &artwork)?;
    if fast && use_gpu {
        return Err(
            "--fast is a CPU-only mode; for GPU acceleration use --gpu (optionally with --gpu-bis-suffix)".into()
        );
    }
    if ra.sub_blocks > 1 && use_gpu {
        return Err("--sub-blocks > 1 is a CPU-only mode; use --fast for accelerated CPU generation".into());
    }
    let finish_mode = if fast && common.finish_mode == FinishModeArg::Auto {
        FinishMode::Parallel
    } else {
        common.finish_mode.to_mode()
    };
    let batch_clusters = if fast && common.batch_clusters == 0 { 1024 } else { common.batch_clusters };

    let (geo, lba0, user) = disc_setup(&common)?;
    let off = zone_offset(lba0)?;
    let r_first = geo.radius_of_cluster(off as f64);
    let r_last = geo.radius_of_cluster((off + user) as f64);

    let out_path = Path::new(&artwork.out);
    if let Some(parent) = fs::canonicalize(out_path.parent().unwrap_or_else(|| Path::new(".")))
        .ok()
        .or_else(|| out_path.parent().map(|p| p.to_path_buf()))
    {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(&parent);
        }
    }

    let hybrid = if !artwork.data.is_empty() || artwork.base_iso.is_some() {
        let data_opt = if artwork.data.is_empty() { None } else { Some(artwork.data.as_slice()) };
        let plan = plan_hybrid_layout(
            &geo,
            lba0,
            user,
            data_opt,
            artwork.base_iso.as_deref(),
            &artwork.data_ring,
            artwork.r_in,
            artwork.r_out,
            artwork.clusters,
            &artwork.volume_label,
            Some(out_path),
        )?;
        for w in &plan.summary.warnings {
            println!("WARNING: {w}");
        }
        Some(plan)
    } else {
        None
    };

    let (first_cluster, clusters, r_in, r_out) = if let Some(ref h) = hybrid {
        (h.summary.art_first_cluster, h.summary.art_clusters, h.summary.art_r_in_mm, h.summary.art_r_out_mm)
    } else {
        let ri = if artwork.r_in > 0.0 { artwork.r_in.max(r_first) } else { r_first };
        let ro = if artwork.r_out > 0.0 { artwork.r_out.min(r_last) } else { r_last };
        let cl = if artwork.clusters > 0 {
            artwork.clusters.min(user)
        } else {
            art::clusters_for_radius(&geo, ro, lba0, user)?.min(user)
        };
        (0u64, cl, ri, ro)
    };

    let (_g, palette, lock, strategy, cal, mixer) = setup(&common, fast)?;
    let phase = phase_model(&common, fast);

    let (job, target_arr) = if let Some(ref img_path) = artwork.image {
        let loaded = img::load_image(img_path)?;
        let r_fit = artwork.fit_radius.unwrap_or(r_out);
        let dither_cells = if ra.color_blocks > 0 {
            let cell_len_um = (ra.color_blocks * WOBBLE_CBS) as f64 * geo.cb_nm * 1e-3 / ra.sub_blocks.max(1) as f64;
            ((std::f64::consts::TAU * r_out * 1000.0 / cell_len_um).ceil() as u64).max(4096)
        } else {
            (artwork.nt as u64).max(4096)
        };
        let (job, (mw, mh), im_used) = art::make_cartesian_job(
            &artwork.out,
            &loaded,
            &mixer,
            &palette,
            &geo,
            r_in,
            r_out,
            clusters,
            lba0,
            r_fit,
            artwork.mirror,
            artwork.rotate,
            ra.cell_um,
            artwork.stripe_tracks,
            &lock,
            &strategy,
            &common.link,
            first_cluster,
            common.threads,
            artwork.gate_um,
            &phase,
            ra.color_blocks,
            ra.sub_blocks,
            dither_cells,
            finish_mode,
            common.finish_chain,
            batch_clusters,
            artwork.binary,
            &artwork.binary_method,
            ra.threshold,
            artwork.invert,
        )?;
        let nr_t = (((r_out - r_in) / 0.1).ceil() as usize).clamp(64, 1024);
        let nt_t = 1024usize;
        let polar_rgb = art::sample_image_polar(
            &im_used,
            nr_t,
            nt_t,
            r_in,
            r_out,
            r_fit,
            artwork.mirror,
            artwork.rotate,
            artwork.binary,
        );
        let target_arr = if artwork.binary {
            let bits = polar_rgb.iter().map(|c| (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) >= 0.5).collect();
            TargetArray::Bool2D { nr: nr_t, nt: nt_t, data: bits }
        } else if common.mono {
            let gray = polar_rgb
                .iter()
                .map(|c| {
                    let lin = optics::srgb_to_linear(*c);
                    let y = (optics::M_RGB2XYZ[1][0] * lin[0]
                        + optics::M_RGB2XYZ[1][1] * lin[1]
                        + optics::M_RGB2XYZ[1][2] * lin[2])
                        .clamp(0.0, 1.0);
                    optics::linear_to_srgb_scalar(y) as f32
                })
                .collect();
            TargetArray::GrayF32 { nr: nr_t, nt: nt_t, data: gray }
        } else {
            let mut f = Vec::with_capacity(nr_t * nt_t * 3);
            for c in polar_rgb {
                f.push(c[0] as f32);
                f.push(c[1] as f32);
                f.push(c[2] as f32);
            }
            TargetArray::RgbF32 { nr: nr_t, nt: nt_t, data: f }
        };
        let eff_um = 2.0 * r_fit * 1000.0 / mw.min(mh) as f64;
        let bpp = if artwork.binary {
            0.125
        } else if common.mono {
            1.0
        } else {
            palette.len() as f64
        };
        let sub_tag = if ra.sub_blocks > 1 { format!(", sub_blocks={}", ra.sub_blocks) } else { String::new() };
        println!(
            "cartesian map: {mw} x {mh} ({eff_um:.1} um/px, {:.1} MiB), dither_cells={dither_cells}, color_blocks={}{sub_tag}",
            mw as f64 * mh as f64 * bpp / (1u64 << 20) as f64,
            ra.color_blocks
        );
        (job, target_arr)
    } else {
        let (cell, g_in) = if artwork.stripe_tracks > 0 {
            (artwork.stripe_tracks as f64 * geo.track_pitch_um / 1000.0, geo.r0_mm)
        } else {
            let cu = if ra.cell_um > 0.0 { ra.cell_um } else { 50.0 };
            (cu / 1000.0, r_in)
        };
        let nr = (((r_out - g_in) / cell).ceil() as usize).max(1);
        let g_out = g_in + nr as f64 * cell;
        let nt = artwork.nt;
        let ss = 2usize;
        let mut fine = if artwork.testcard {
            art::testcard(nr * ss, nt * ss, g_in, g_out, r_in, r_out)?
        } else {
            art::testcard_radial(nr * ss, nt * ss, g_in, g_out, r_in, r_out)?
        };
        let nrf = nr * ss;
        let ntf = nt * ss;
        let radii: Vec<f64> = (0..nrf).map(|i| g_in + (i as f64 + 0.5) / nrf as f64 * (g_out - g_in)).collect();
        let first = radii.partition_point(|&r| r < r_in);
        let last_excl = radii.partition_point(|&r| r <= r_out);
        if first > 0 && first < nrf {
            let src_row = fine[first * ntf..(first + 1) * ntf].to_vec();
            for row in 0..first {
                fine[row * ntf..(row + 1) * ntf].copy_from_slice(&src_row);
            }
        }
        if last_excl > 0 && last_excl < nrf {
            let src_row = fine[(last_excl - 1) * ntf..last_excl * ntf].to_vec();
            for row in last_excl..nrf {
                fine[row * ntf..(row + 1) * ntf].copy_from_slice(&src_row);
            }
        }
        let mut srgb = vec![[0.0f64; 3]; nr * nt];
        for r in 0..nr {
            for c in 0..nt {
                let mut acc = [0.0f64; 3];
                for dr in 0..ss {
                    for dc in 0..ss {
                        let px = optics::srgb_to_linear(fine[(r * ss + dr) * ntf + (c * ss + dc)]);
                        acc[0] += px[0];
                        acc[1] += px[1];
                        acc[2] += px[2];
                    }
                }
                let norm = 1.0 / (ss * ss) as f64;
                let lr = acc[0] * norm;
                let lg = acc[1] * norm;
                let lb = acc[2] * norm;
                if common.mono {
                    let y =
                        (optics::M_RGB2XYZ[1][0] * lr + optics::M_RGB2XYZ[1][1] * lg + optics::M_RGB2XYZ[1][2] * lb)
                            .clamp(0.0, 1.0);
                    let g = optics::linear_to_srgb_scalar(y);
                    srgb[r * nt + c] = [g, g, g];
                } else {
                    srgb[r * nt + c] = optics::linear_to_srgb([lr, lg, lb]);
                }
            }
        }
        let mask_in: Vec<bool> = (0..nr)
            .map(|r| {
                let rr = g_in + (r as f64 + 0.5) * cell;
                rr >= r_in && rr <= r_out
            })
            .collect();
        if artwork.binary {
            let u8_gray: Vec<u8> = srgb.iter().map(|c| (c[0].clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8).collect();
            let loaded = img::LoadedImage::Luma8 { w: nt, h: nr, data: u8_gray };
            let bin = img::binarize_to_1bit(&loaded, &artwork.binary_method, ra.threshold, artwork.invert)?;
            let mut bits = vec![false; nr * nt];
            if let img::LoadedImage::Bit1 { row_stride, data, .. } = bin {
                for r in 0..nr {
                    if !mask_in[r] {
                        continue;
                    }
                    for c in 0..nt {
                        bits[r * nt + c] = (data[r * row_stride + (c / 8)] & (0x80 >> (c % 8))) != 0;
                    }
                }
            }
            let job = art::make_polar_job(
                &artwork.out,
                nr,
                nt,
                None,
                Some(&bits),
                &mixer,
                &palette,
                &geo,
                g_in,
                g_out,
                clusters,
                lba0,
                artwork.stripe_tracks,
                &lock,
                &strategy,
                &common.link,
                first_cluster,
                common.threads,
                artwork.gate_um,
                &phase,
                ra.color_blocks,
                ra.sub_blocks,
                (nt as u64).max(4096),
                finish_mode,
                common.finish_chain,
                batch_clusters,
                false,
            )?;
            (job, TargetArray::Bool2D { nr, nt, data: bits })
        } else {
            for r in 0..nr {
                for c in 0..nt {
                    if !mask_in[r] {
                        srgb[r * nt + c] = [0.0, 0.0, 0.0];
                    } else if common.mono && artwork.invert {
                        let g = 1.0 - srgb[r * nt + c][0];
                        srgb[r * nt + c] = [g, g, g];
                    }
                }
            }
            let job = art::make_polar_job(
                &artwork.out,
                nr,
                nt,
                Some(&srgb),
                None,
                &mixer,
                &palette,
                &geo,
                g_in,
                g_out,
                clusters,
                lba0,
                artwork.stripe_tracks,
                &lock,
                &strategy,
                &common.link,
                first_cluster,
                common.threads,
                artwork.gate_um,
                &phase,
                ra.color_blocks,
                ra.sub_blocks,
                (nt as u64).max(4096),
                finish_mode,
                common.finish_chain,
                batch_clusters,
                false,
            )?;
            let target_arr = if common.mono {
                TargetArray::GrayF32 { nr, nt, data: srgb.iter().map(|c| c[0] as f32).collect() }
            } else {
                let mut f = Vec::with_capacity(nr * nt * 3);
                for c in &srgb {
                    f.push(c[0] as f32);
                    f.push(c[1] as f32);
                    f.push(c[2] as f32);
                }
                TargetArray::RgbF32 { nr, nt, data: f }
            };
            (job, target_arr)
        }
    };

    #[derive(Serialize)]
    struct MetaFile<'a> {
        #[serde(rename = "K")]
        k: f64,
        light: &'a str,
        calibration: &'a [art::CalEntry],
        cell_um: f64,
        mono: bool,
        binary: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        hybrid: Option<&'a HybridSummary>,
    }
    let meta = MetaFile {
        k: common.k,
        light: &common.light,
        calibration: &cal,
        cell_um: ra.cell_um,
        mono: common.mono,
        binary: artwork.binary,
        hybrid: hybrid.as_ref().map(|h| &h.summary),
    };
    let meta_path = format!("{}.meta.json", artwork.out);
    fs::write(&meta_path, serde_json::to_string_pretty(&meta).map_err(|e| e.to_string())?)
        .map_err(|e| format!("write {meta_path}: {e}"))?;
    let target_path = format!("{}.target.npy", artwork.out);
    npy::save_target(Path::new(&target_path), &target_arr)?;

    println!("palette:");
    print_palette(&cal, &mixer);
    println!(
        "{}: LBA 0 = PSN 0x{lba0:06X} at r = {r_first:.4} mm, user area {user} clusters up to r = {r_last:.4} mm",
        common.media.as_str()
    );
    if let Some(ref h) = hybrid {
        if h.summary.mode == "udf" {
            println!(
                "writing UDF 2.01 filesystem ({:?}, {} ring): {} file(s), {} dir(s), {} (r = {:.3} .. {:.3} mm) -> {}",
                h.summary.volume_label,
                h.summary.data_ring,
                h.summary.file_count,
                h.summary.dir_count,
                format_size(h.summary.data_bytes),
                h.summary.data_r_in_mm,
                h.summary.data_r_out_mm,
                artwork.out
            );
            write_udf_image(out_path, h)?;
        } else {
            println!(
                "copying base ISO ({}, r = {:.3} .. {:.3} mm) -> {}",
                format_size(h.summary.data_bytes),
                h.summary.data_r_in_mm,
                h.summary.data_r_out_mm,
                artwork.out
            );
            write_base_iso(out_path, h)?;
        }
    }
    println!(
        "generating {clusters} artwork clusters starting at cluster {first_cluster} ({:.2} GiB, radius {:.3} .. {:.3} mm) -> {}",
        clusters as f64 * CLUSTER_USER as f64 / (1u64 << 30) as f64,
        geo.radius_of_cluster((off + first_cluster) as f64),
        geo.radius_of_cluster((off + first_cluster + clusters) as f64),
        artwork.out
    );

    let mut job = job;
    let use_bis = if use_gpu { gpu_bis_suffix || bis_suffix } else { bis_suffix };
    let stats = if use_gpu {
        gpu::generate_gpu(&job, &gpu_dll, gpu_batch, gpu_warmup, use_bis, true)?
    } else {
        if use_bis {
            job.lock.bis_suffix = true;
        }
        gen::generate(&job, true)
    };
    if let Some(ref h) = hybrid {
        if h.summary.mode == "udf" {
            let u = verify_udf_image(out_path)?;
            println!(
                "UDF 2.01 verified: label={:?}, {} file(s), {} dir(s), {} (AVDP@256 + backup AVDP@{} OK)",
                u.volume_label,
                u.file_count,
                u.dir_count,
                format_size(u.data_bytes),
                u.total_sectors - 1
            );
        }
    }
    let stats_json = serde_json::to_string_pretty(&stats).map_err(|e| e.to_string())?;
    println!("{stats_json}");
    let gen_path = format!("{}.gen.json", artwork.out);
    fs::write(&gen_path, stats_json).map_err(|e| format!("write {gen_path}: {e}"))?;
    Ok(())
}

fn card_finish(out: &str, info: &card::CardInfo, layout_only: bool) -> Result<(), String> {
    let md = card::table(info);
    let md_path = format!("{out}.card.md");
    fs::write(&md_path, format!("{md}\n")).map_err(|e| format!("write {md_path}: {e}"))?;
    let leg_path = format!("{out}.legend.png");
    card::legend(info, Path::new(&leg_path), 1400)?;
    println!("{md}");
    let gib = info.clusters as f64 * CLUSTER_USER as f64 / (1u64 << 30) as f64;
    if layout_only {
        println!("layout only, nothing generated: the full image would be {} clusters = {gib:.2} GiB", info.clusters);
    } else {
        println!(
            "image: {out} ({} clusters = {gib:.2} GiB), layout: {out}.card.json / .card.md / .legend.png",
            info.clusters
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_card(
    mut common: CommonArgs,
    out: String,
    kind: CardKindArg,
    runs: usize,
    r_in: f64,
    r_out: f64,
    no_verify: bool,
    scale: f64,
    layout_only: bool,
    fast: bool,
) -> Result<(), String> {
    if kind == CardKindArg::Mono {
        common.mono = true;
    }
    validate_common(&mut common)?;
    let (geo, lba0, user) = disc_setup(&common)?;
    let wl = parse_wavelengths(&common.wavelengths)?;
    let d = geo.describe(lba0, user)?;
    println!(
        "{}: LBA 0 = PSN 0x{lba0:06X} at r = {:.4} mm, user area {user} clusters up to r = {:.4} mm",
        common.media.as_str(),
        d.r_lba0_mm,
        d.r_end_mm
    );
    let lock = if fast { art::fast_lock(common.gm, true) } else { art::default_lock(common.gm) };
    let (palette, bands, min_last_mm) = if kind == CardKindArg::Red {
        (art::patterns_for(common.k, wl, common.dark_period, common.cb), card::red_bands(wl, runs), 1.0)
    } else if kind == CardKindArg::Mono || (common.mono && kind == CardKindArg::Default) {
        let pal = art::mono_patterns_for(common.k, common.mono_wavelength, common.dark_period, common.cb);
        let b = card::mono_bands(
            common.k,
            common.mono_wavelength,
            common.dark_period,
            common.cb,
            Some(&geo),
            lba0,
            Some(user),
            r_in,
            r_out,
            scale,
        )?;
        (pal, b, 0.5)
    } else {
        (art::patterns_for(common.k, wl, common.dark_period, common.cb), card::default_bands(), 0.5)
    };
    let info = card::build(
        &out,
        &geo,
        lba0,
        user,
        common.k,
        &palette,
        &common.light,
        &lock,
        &common.workdir,
        &bands,
        r_in,
        r_out,
        common.threads,
        !no_verify,
        min_last_mm,
        scale,
        layout_only,
        common.finish_mode.to_mode(),
        common.finish_chain,
        common.batch_clusters,
        fast,
    )?;
    card_finish(&out, &info, layout_only)
}

#[allow(clippy::too_many_arguments)]
fn cmd_calchart(
    mut common: CommonArgs,
    out: String,
    r_in: f64,
    r_out: f64,
    no_verify: bool,
    scale: f64,
    layout_only: bool,
) -> Result<(), String> {
    validate_common(&mut common)?;
    let (geo, lba0, user) = disc_setup(&common)?;
    let wl = parse_wavelengths(&common.wavelengths)?;
    let d = geo.describe(lba0, user)?;
    println!(
        "{}: LBA 0 = PSN 0x{lba0:06X} at r = {:.4} mm, user area {user} clusters up to r = {:.4} mm",
        common.media.as_str(),
        d.r_lba0_mm,
        d.r_end_mm
    );
    let (palette, bands) = if common.mono {
        (
            art::mono_patterns_for(common.k, common.mono_wavelength, common.dark_period, common.cb),
            card::cal_bands_mono(common.mono_wavelength),
        )
    } else {
        (art::patterns_for(common.k, wl, common.dark_period, common.cb), card::cal_bands())
    };
    let lock = art::default_lock(common.gm);
    let info = card::build(
        &out,
        &geo,
        lba0,
        user,
        common.k,
        &palette,
        &common.light,
        &lock,
        &common.workdir,
        &bands,
        r_in,
        r_out,
        common.threads,
        !no_verify,
        0.5,
        scale,
        layout_only,
        common.finish_mode.to_mode(),
        common.finish_chain,
        common.batch_clusters,
        false,
    )?;
    card_finish(&out, &info, layout_only)
}

fn cmd_twist(
    media: MediaArg,
    lba0_psn: Option<u32>,
    cb: f64,
    inner_outer: String,
    measure: String,
    fit_linear: bool,
) -> Result<(), String> {
    let (v_in, v_out, sectors, coeffs) = parse_inner_outer(&inner_outer)?;
    let lba0 = lba0_psn.unwrap_or_else(|| media.to_media().lba0_psn());
    let mut radii = Vec::new();
    let mut angles = Vec::new();
    for pair in measure.split(',') {
        let parts: Vec<&str> = pair.split(':').collect();
        if parts.len() != 2 {
            return Err(format!("bad --measure entry {pair:?}, expected R:DEG"));
        }
        radii.push(parts[0].trim().parse::<f64>().map_err(|e| format!("bad radius: {e}"))?);
        angles.push(parts[1].trim().parse::<f64>().map_err(|e| format!("bad angle: {e}"))?);
    }
    let (inner, outer, c, res) = fit_twist(v_in, v_out, sectors, &radii, &angles, coeffs, lba0, cb, fit_linear)?;
    println!("generated with : inner {v_in:.9} mm, outer {v_out:.9} mm, {sectors} sectors, coefficients {:?}", coeffs);
    println!(
        "fitted         : inner {inner:.9} mm ({:+.1} nm), outer {outer:.9} mm ({:+.1} nm), coefficients [{:.6}, {:.6}, {:.6}]",
        (inner - v_in) * 1e6,
        (outer - v_out) * 1e6,
        c[0],
        c[1],
        c[2]
    );
    println!("ring radius (mm)   seen (deg)   left over after the fit (deg)");
    for ((&r, &m), &e) in radii.iter().zip(angles.iter()).zip(res.iter()) {
        println!("   {r:8.3}        {:+7.2}        {e:+6.2}", m - angles[0]);
    }
    let tail =
        if c.iter().any(|&x| x != 0.0) { format!(",{:.10},{:.10},{:.10}", c[0], c[1], c[2]) } else { String::new() };
    println!("next card: --inner-outer {inner:.9},{outer:.9},{sectors}{tail}");
    Ok(())
}

#[derive(Deserialize)]
struct MetaRead {
    light: String,
    calibration: Vec<art::CalEntry>,
    #[serde(default)]
    hybrid: Option<HybridMeta>,
}

#[derive(Deserialize)]
struct HybridMeta {
    #[serde(default)]
    mode: String,
}

fn transpose_polar_rgb(rgb: &[[f64; 3]], nr: usize, nt: usize) -> Vec<[f64; 3]> {
    let mut out = vec![[0.0; 3]; nr * nt];
    for r in 0..nr {
        for t in 0..nt {
            out[t * nr + r] = rgb[r * nt + t];
        }
    }
    out
}

fn transpose_polar_gray(gray: &[f64], nr: usize, nt: usize) -> Vec<f64> {
    let mut out = vec![0.0; nr * nt];
    for r in 0..nr {
        for t in 0..nt {
            out[t * nr + r] = gray[r * nt + t];
        }
    }
    out
}

fn percentile_95(vals: &mut [f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = ((vals.len() - 1) as f64 * 0.95).round() as usize;
    vals[idx.min(vals.len() - 1)]
}

#[allow(clippy::too_many_arguments)]
fn cmd_verify(
    job_path: PathBuf,
    variants_every: u64,
    clusters_override: u64,
    cell_um_arg: f64,
    nt: usize,
    size: usize,
    view_mm: f64,
    use_gpu: bool,
    gpu_dll: String,
    gpu_batch: usize,
) -> Result<(), String> {
    let job_text = fs::read_to_string(&job_path).map_err(|e| format!("read {}: {e}", job_path.display()))?;
    let mut job: Job = serde_json::from_str(&job_text).map_err(|e| format!("parse {}: {e}", job_path.display()))?;
    let meta_path = format!("{}.meta.json", job.out);
    let meta_text = fs::read_to_string(&meta_path).map_err(|e| format!("read {meta_path}: {e}"))?;
    let meta: MetaRead = serde_json::from_str(&meta_text).map_err(|e| format!("parse {meta_path}: {e}"))?;
    let mixer = art::mixer_from_calibration(&meta.calibration, &meta.light, 1.0)?;
    let is_mono = matches!(mixer, PaletteMixer::Mono(_));
    let map = job.map.as_ref().ok_or_else(|| "job has no map section".to_string())?.clone();
    let g = &job.geometry;

    let stripe_um = job.stripe_tracks as f64 * g.track_pitch_um;
    let cell_um = if stripe_um > 0.0 { stripe_um * (cell_um_arg / stripe_um).round().max(1.0) } else { cell_um_arg };
    let first_c = job.first_cluster;
    let lba0_off = (job.lba0_psn.saturating_sub(DATA_ZONE_FIRST_PSN) / 32) as u64;
    let written_r = art::radius_of_cluster(g, (first_c + job.clusters + lba0_off) as f64);
    let r_in = g.r0_mm;
    let nr = (((map.r_out_mm.min(written_r) - r_in) * 1000.0 / cell_um) as isize).max(1) as usize;
    let r_out = r_in + nr as f64 * cell_um / 1000.0;
    if clusters_override > 0 {
        job.clusters = clusters_override;
    }

    let vo = if use_gpu {
        if job.sub_divisions() > 1 {
            return Err("CUDA verifier does not support sub_blocks > 1; rerun verify without --gpu".into());
        }
        gpu::verify_gpu(&job, &gpu_dll, variants_every, gpu_batch, Some((nr, nt, r_in, r_out)), true)?
    } else {
        verify::verify_mem(&job, variants_every, Some((nr, nt, r_in, r_out)), None, true)
    };
    let grid: AccGrid = vo.acc.ok_or_else(|| "verify did not return an accumulation grid".to_string())?;
    let rgb = art::preview_polar(&grid, &meta.calibration, &mixer);

    let prev_path = format!("{}.preview.png", job.out);
    let prev_cart = art::polar_to_cartesian(&rgb, nr, nt, r_in, r_out, size, view_mm, [0.0; 3], None, None, "inner");
    art::save_png_rgb(Path::new(&prev_path), size, size, &prev_cart)?;

    let prev_polar_path = format!("{}.preview_polar.png", job.out);
    if is_mono {
        let g_vals: Vec<f64> = rgb.iter().map(|c| c[0]).collect();
        art::save_png_gray(Path::new(&prev_polar_path), nr, nt, &transpose_polar_gray(&g_vals, nr, nt))?;
    } else {
        art::save_png_rgb(Path::new(&prev_polar_path), nr, nt, &transpose_polar_rgb(&rgb, nr, nt))?;
    }

    let tgt_path = format!("{}.target.npy", job.out);
    let tgt = npy::load_target(Path::new(&tgt_path))?;
    let (tnr, tnt, tgt_is_2d, tgt_f) = match tgt {
        TargetArray::Bool2D { nr, nt, data } => {
            let v: Vec<[f64; 3]> = data.iter().map(|&b| if b { [1.0; 3] } else { [0.0; 3] }).collect();
            (nr, nt, true, v)
        }
        TargetArray::GrayF32 { nr, nt, data } => {
            let v: Vec<[f64; 3]> = data.iter().map(|&x| [x as f64; 3]).collect();
            (nr, nt, true, v)
        }
        TargetArray::RgbF32 { nr, nt, data } => {
            let v: Vec<[f64; 3]> = data.chunks_exact(3).map(|c| [c[0] as f64, c[1] as f64, c[2] as f64]).collect();
            (nr, nt, false, v)
        }
    };
    let tgt_cart = art::polar_to_cartesian(
        &tgt_f,
        tnr,
        tnt,
        map.r_in_mm,
        map.r_out_mm,
        size,
        view_mm,
        [0.0; 3],
        None,
        None,
        "inner",
    );
    art::save_png_rgb(Path::new(&format!("{}.target.png", job.out)), size, size, &tgt_cart)?;

    let mut out_json = serde_json::to_value(&vo.stats).map_err(|e| e.to_string())?;
    if meta.hybrid.as_ref().is_some_and(|h| h.mode == "udf") {
        let u = verify_udf_image(Path::new(&job.out))?;
        println!(
            "== UDF 2.01 filesystem verified : label={:?}, {} file(s), {} dir(s), {} (AVDP@256 + backup AVDP@{} OK) ==",
            u.volume_label,
            u.file_count,
            u.dir_count,
            format_size(u.data_bytes),
            u.total_sectors - 1
        );
        if let Some(obj) = out_json.as_object_mut() {
            obj.insert(
                "udf".into(),
                serde_json::json!({
                    "volume_label": u.volume_label,
                    "file_count": u.file_count,
                    "dir_count": u.dir_count,
                    "data_bytes": u.data_bytes,
                    "total_sectors": u.total_sectors,
                }),
            );
        }
    }

    println!("== verification of {} : user data -> EDC/scramble/LDC/BIS -> 17PP with greedy DC control ==", job.out);
    println!(
        "clusters {}, hand-over chain breaks {}, RDS range {}..{}",
        vo.stats.clusters, vo.stats.chain_breaks, vo.stats.rds_min, vo.stats.rds_max
    );
    println!("pattern   frames      coherent amplitude   /(2/pi)   vs binary bound   incl. parity+linking");
    let two_over_pi = 2.0 / std::f64::consts::PI;
    for p in &vo.stats.patterns {
        if p.frames > 0 {
            println!(
                "  {:<6} {:9}      {:.4}             {:.3}      {:.4}            {:.4}",
                p.name,
                p.frames,
                p.amp_coherent,
                p.amp_coherent / two_over_pi,
                p.eff_vs_binary_bound,
                p.amp_coherent_all
            );
        }
    }
    if vo.stats.variant_clusters > 0 {
        let worst = vo.stats.variant_diff_bits.iter().copied().max().unwrap_or(0);
        println!(
            "drive-variant check on {} clusters ({} designed channel bits each run):",
            vo.stats.variant_clusters, vo.stats.designed_bits_checked
        );
        for ((crit, ph, tie), &d) in STRATS.iter().zip(vo.stats.variant_diff_bits.iter()) {
            println!("   {crit:<5} placeholder={ph} tie={tie} : {d} differing bits");
        }
        let base_max = STRATS
            .iter()
            .zip(vo.stats.variant_diff_bits.iter())
            .filter(|((c, _, _), _)| *c == "end" || *c == "pre")
            .map(|(_, &d)| d)
            .max()
            .unwrap_or(0);
        if worst == 0 {
            println!("   -> designed frames are IDENTICAL under all 16 greedy variants");
        } else {
            let btxt = if base_max == 0 { "IDENTICAL".to_string() } else { format!("{base_max} bits differ") };
            println!(
                "   -> block-end criteria (end/pre): {btxt}; worst variant differs in {worst} of {} bits ({:.1e}) = {} DC blocks that flip and are re-locked at the next DC point",
                vo.stats.designed_bits_checked,
                worst as f64 / vo.stats.designed_bits_checked.max(1) as f64,
                worst / 69
            );
        }
    }

    // Compare simulated burn vs requested target and palette prediction
    let k = grid.k;
    let n_prim = meta.calibration.len().saturating_sub(1);
    let mut ok = vec![false; nr * nt];
    for i in 0..nr * nt {
        let mut s = 0.0f32;
        for p in 0..k {
            s += grid.n[i * k + p];
        }
        ok[i] = s > 0.0;
    }
    if ok.iter().any(|&v| v) {
        let mut t2 = vec![[0.0f64; 3]; nr * nt];
        let mut exp = vec![[0.0f64; 3]; nr * nt];
        let mut ok_cmp = vec![false; nr * nt];

        if nr > tnr || nt > tnt {
            let ti_c: Vec<usize> =
                (0..nt).map(|j| (((j as f64 + 0.5) / nt as f64 * tnt as f64).floor() as usize).min(tnt - 1)).collect();
            for i in 0..nr {
                let pr = r_in + (i as f64 + 0.5) / nr as f64 * (r_out - r_in);
                let ti_r = ((pr - map.r_in_mm) / (map.r_out_mm - map.r_in_mm) * tnr as f64).floor() as isize;
                if ti_r < 0 || ti_r >= tnr as isize {
                    continue;
                }
                let tr = ti_r as usize;
                for j in 0..nt {
                    let px = tgt_f[tr * tnt + ti_c[j]];
                    t2[i * nt + j] = px;
                    let fr = mixer.fractions_srgb(px);
                    exp[i * nt + j] = mixer.render_primaries(&fr[..n_prim]);
                    ok_cmp[i * nt + j] = ok[i * nt + j];
                }
            }
        } else {
            let mut acc_t = vec![[0.0f64; 3]; nr * nt];
            let mut cnt_t = vec![0.0f64; nr * nt];
            let cj: Vec<usize> =
                (0..tnt).map(|j| (((j as f64 + 0.5) / tnt as f64 * nt as f64).floor() as usize).min(nt - 1)).collect();
            for r in 0..tnr {
                let tr = map.r_in_mm + (r as f64 + 0.5) / tnr as f64 * (map.r_out_mm - map.r_in_mm);
                let ci = ((tr - r_in) / (r_out - r_in) * nr as f64).floor() as isize;
                if ci < 0 || ci >= nr as isize {
                    continue;
                }
                let pi = ci as usize;
                for c in 0..tnt {
                    let px = optics::srgb_to_linear(tgt_f[r * tnt + c]);
                    let dst = pi * nt + cj[c];
                    acc_t[dst][0] += px[0];
                    acc_t[dst][1] += px[1];
                    acc_t[dst][2] += px[2];
                    cnt_t[dst] += 1.0;
                }
            }
            for i in 0..nr * nt {
                if cnt_t[i] > 0.0 {
                    let inv = 1.0 / cnt_t[i];
                    t2[i] = optics::linear_to_srgb([acc_t[i][0] * inv, acc_t[i][1] * inv, acc_t[i][2] * inv]);
                }
            }
            let mut acc_f = vec![vec![0.0f64; n_prim]; nr * nt];
            let mut cnt_f = vec![0.0f64; nr * nt];
            if stripe_um > 0.0 {
                let ncell = ((r_out - r_in) * 1000.0 / stripe_um).round() as usize;
                for s_i in 0..ncell {
                    let rc = r_in + (s_i as f64 + 0.5) * stripe_um / 1000.0;
                    let row = (((rc - map.r_in_mm) / (map.r_out_mm - map.r_in_mm) * tnr as f64) as isize)
                        .clamp(0, tnr as isize - 1) as usize;
                    let pc = ((rc - r_in) / (r_out - r_in) * nr as f64).floor() as isize;
                    if pc < 0 || pc >= nr as isize {
                        continue;
                    }
                    let pi = pc as usize;
                    for c in 0..tnt {
                        let fr = mixer.fractions_srgb(tgt_f[row * tnt + c]);
                        let dst = pi * nt + cj[c];
                        for p in 0..n_prim {
                            acc_f[dst][p] += fr[p];
                        }
                        cnt_f[dst] += 1.0;
                    }
                }
            } else {
                for r in 0..tnr {
                    let tr = map.r_in_mm + (r as f64 + 0.5) / tnr as f64 * (map.r_out_mm - map.r_in_mm);
                    let ci = ((tr - r_in) / (r_out - r_in) * nr as f64).floor() as isize;
                    if ci < 0 || ci >= nr as isize {
                        continue;
                    }
                    let pi = ci as usize;
                    for c in 0..tnt {
                        let fr = mixer.fractions_srgb(tgt_f[r * tnt + c]);
                        let dst = pi * nt + cj[c];
                        for p in 0..n_prim {
                            acc_f[dst][p] += fr[p];
                        }
                        cnt_f[dst] += 1.0;
                    }
                }
            }
            let mut mean_fr = vec![0.0f64; n_prim];
            for i in 0..nr * nt {
                let d = cnt_f[i].max(1.0);
                for p in 0..n_prim {
                    mean_fr[p] = acc_f[i][p] / d;
                }
                exp[i] = mixer.render_primaries(&mean_fr);
                ok_cmp[i] = ok[i] && cnt_t[i] > 0.0;
            }
        }

        let tp_path = format!("{}.target_polar.png", job.out);
        if tgt_is_2d {
            let g_vals: Vec<f64> = t2.iter().map(|c| c[0]).collect();
            art::save_png_gray(Path::new(&tp_path), nr, nt, &transpose_polar_gray(&g_vals, nr, nt))?;
        } else {
            art::save_png_rgb(Path::new(&tp_path), nr, nt, &transpose_polar_rgb(&t2, nr, nt))?;
        }
        let ep_path = format!("{}.expected_polar.png", job.out);
        if is_mono {
            let g_vals: Vec<f64> = exp.iter().map(|c| c[0]).collect();
            art::save_png_gray(Path::new(&ep_path), nr, nt, &transpose_polar_gray(&g_vals, nr, nt))?;
        } else {
            art::save_png_rgb(Path::new(&ep_path), nr, nt, &transpose_polar_rgb(&exp, nr, nt))?;
        }

        let mut e1 = Vec::new();
        let mut e2 = Vec::new();
        for i in 0..nr * nt {
            if !ok_cmp[i] {
                continue;
            }
            for ch in 0..3 {
                e1.push((rgb[i][ch] - exp[i][ch]).abs());
            }
            if tgt_is_2d {
                e2.push((rgb[i][0] - t2[i][0]).abs());
            } else {
                for ch in 0..3 {
                    e2.push((rgb[i][ch] - t2[i][ch]).abs());
                }
            }
        }
        if !e1.is_empty() {
            let m1 = e1.iter().sum::<f64>() / e1.len() as f64;
            let p95_1 = percentile_95(&mut e1);
            let m2 = e2.iter().sum::<f64>() / e2.len() as f64;
            let p95_2 = percentile_95(&mut e2);
            println!(
                "simulated burn vs palette prediction (sRGB units): mean abs error {m1:.3}, 95th percentile {p95_1:.3}"
            );
            println!("simulated burn vs requested picture      : mean abs error {m2:.3}, 95th percentile {p95_2:.3}  (includes the black-level lift)");
            if let Some(obj) = out_json.as_object_mut() {
                obj.insert("err_vs_expected".into(), serde_json::json!(m1));
                obj.insert("err_vs_target".into(), serde_json::json!(m2));
            }
        }
    }

    println!("preview: {prev_path}   target: {}.target.png", job.out);
    if let Some(obj) = out_json.as_object_mut() {
        obj.insert("preview".into(), serde_json::json!(prev_path));
    }
    let ver_path = format!("{}.verify.json", job.out);
    fs::write(&ver_path, serde_json::to_string_pretty(&out_json).map_err(|e| e.to_string())?)
        .map_err(|e| format!("write {ver_path}: {e}"))?;
    Ok(())
}

fn main() {
    let cli = Cli::parse();
    let res = match cli.cmd {
        Command::Palette { common, save } => cmd_palette(common, save),
        Command::Preview {
            common,
            artwork,
            mode,
            overlay,
            no_overlay,
            view_deg,
            size,
            view_mm,
            fast_palette,
            profile,
            save_all,
            report,
        } => cmd_preview(
            common,
            artwork,
            mode,
            overlay,
            no_overlay,
            view_deg,
            size,
            view_mm,
            fast_palette,
            profile,
            save_all,
            report,
        ),
        Command::Generate {
            common,
            artwork,
            fast,
            bis_suffix,
            gpu,
            gpu_dll,
            gpu_batch,
            gpu_warmup,
            gpu_bis_suffix,
        } => cmd_generate(common, artwork, fast, bis_suffix, gpu, gpu_dll, gpu_batch, gpu_warmup, gpu_bis_suffix),
        Command::Card { common, out, kind, runs, r_in, r_out, no_verify, scale, layout_only, fast } => {
            cmd_card(common, out, kind, runs, r_in, r_out, no_verify, scale, layout_only, fast)
        }
        Command::Calchart { common, out, r_in, r_out, no_verify, scale, layout_only } => {
            cmd_calchart(common, out, r_in, r_out, no_verify, scale, layout_only)
        }
        Command::Twist { media, lba0_psn, cb, inner_outer, measure, fit_linear } => {
            cmd_twist(media, lba0_psn, cb, inner_outer, measure, fit_linear)
        }
        Command::Verify { job, variants_every, clusters, cell_um, nt, size, view_mm, gpu, gpu_dll, gpu_batch } => {
            cmd_verify(job, variants_every, clusters, cell_um, nt, size, view_mm, gpu, gpu_dll, gpu_batch)
        }
    };
    if let Err(e) = res {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
