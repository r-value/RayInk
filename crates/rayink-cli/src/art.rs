//! Front-end: palette calibration (in-memory), image -> mixture map, testcards, job builders, preview.

use crate::img::{self, LoadedImage};
use rayink_core::consts::*;
use rayink_core::gen::{self, FinishMode, Job, LockSpec, MapSpec, StrategySpec};
use rayink_core::geom::{zone_offset, Geometry, Pattern, PhaseModel};
use rayink_core::optics::{self, MonoMixer, PaletteMixer, RgbMixer};
use rayink_core::verify::{self, AccGrid};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha1::{Digest, Sha1};
use std::f64::consts::TAU;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

pub const DEFAULT_WAVELENGTHS: [f64; 3] = [620.0, 535.0, 458.0];
pub const DEFAULT_K: f64 = 0.60;
pub const DEFAULT_DARK_PERIOD: f64 = 7.0;
pub const DEFAULT_MONO_WAVELENGTH: f64 = 555.0;
pub const DEFAULT_MONO_BLOCK_GROUP: u32 = 2;
pub const DESIGNED_FRACTION: f64 = (431 * FRAME_CBS) as f64 / RUB_CBS as f64;

pub const RADIAL_PURE: [([f64; 3], f64); 8] = [
    ([1.0, 0.0, 0.0], 1.0),
    ([0.0, 1.0, 0.0], 1.0),
    ([0.0, 0.0, 1.0], 1.0),
    ([0.0, 0.0, 0.0], 0.5),
    ([1.0, 1.0, 1.0], 0.5),
    ([0.0, 1.0, 1.0], 0.5),
    ([1.0, 0.0, 1.0], 0.5),
    ([1.0, 1.0, 0.0], 0.5),
];
pub const RADIAL_PURE_W: f64 = 5.5;
pub const RADIAL_GREY_W: f64 = 10.0;
pub const RADIAL_COLOUR_W: f64 = 10.0;
pub const RADIAL_MIN_W: f64 = RADIAL_PURE_W + RADIAL_GREY_W + RADIAL_COLOUR_W;

pub fn default_lock(g_m: i32) -> LockSpec {
    LockSpec { g_m, beam_in: 5.0, ..Default::default() }
}

pub fn fast_lock(g_m: i32, snapped: bool) -> LockSpec {
    LockSpec::fast(g_m, snapped)
}

pub fn patterns_for(k: f64, wavelengths: [f64; 3], dark_period: f64, cb_nm: f64) -> Vec<Pattern> {
    let names = ["R", "G", "B"];
    let mut pal = Vec::with_capacity(4);
    for (n, w) in names.iter().zip(wavelengths.iter()) {
        pal.push(Pattern { name: format!("{n}{}", w.round() as i64), period_cb: w / (k * cb_nm), plain: false });
    }
    pal.push(Pattern { name: "K".into(), period_cb: dark_period, plain: true });
    pal
}

pub fn mono_patterns_for(k: f64, wavelength: f64, dark_period: f64, cb_nm: f64) -> Vec<Pattern> {
    vec![
        Pattern { name: format!("L{}", wavelength.round() as i64), period_cb: wavelength / (k * cb_nm), plain: false },
        Pattern { name: "K".into(), period_cb: dark_period, plain: true },
    ]
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CalEntry {
    pub name: String,
    pub period_cb: f64,
    pub wavelength_nm: f64,
    pub amp_designed: f64,
    pub amp_all: f64,
    pub eff_vs_binary_bound: f64,
    pub variant_diff_bits: u64,
    pub bits_checked: u64,
    pub nonrobust: u64,
    pub xyz: [f64; 3],
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub approx: bool,
}

/// Simulate `clusters` of each pattern alone (using in-memory verify level extraction)
/// and cache the calibration result under `workdir/palette_<sha1>.json`.
#[allow(clippy::too_many_arguments)]
pub fn calibrate_palette(
    palette: &[Pattern],
    k: f64,
    geo: &Geometry,
    lock: &LockSpec,
    strategy: &StrategySpec,
    light: &str,
    workdir: &Path,
    clusters: u64,
    phase: &PhaseModel,
) -> Result<Vec<CalEntry>, String> {
    fs::create_dir_all(workdir).map_err(|e| format!("mkdir {}: {e}", workdir.display()))?;
    let key_json = serde_json::to_string(&(palette, k, geo, lock, strategy, light, clusters, phase))
        .map_err(|e| format!("serialize cache key: {e}"))?;
    let mut hasher = Sha1::new();
    hasher.update(key_json.as_bytes());
    let digest = hasher.finalize();
    let hex: String = digest[..6].iter().map(|b| format!("{b:02x}")).collect();
    let cache = workdir.join(format!("palette_rs_{hex}.json"));
    if cache.exists() {
        let text = fs::read_to_string(&cache).map_err(|e| format!("read cache {}: {e}", cache.display()))?;
        if let Ok(parsed) = serde_json::from_str::<Vec<CalEntry>>(&text) {
            return Ok(parsed);
        }
    }

    let mut out = Vec::with_capacity(palette.len());
    for pat in palette {
        let img_path = workdir.join(format!("cal_{hex}_{}.img", pat.name));
        let job = Job {
            geometry: geo.clone(),
            lba0_psn: DATA_ZONE_FIRST_PSN,
            first_cluster: 0,
            clusters,
            palette: vec![pat.clone()],
            phase: phase.clone(),
            map: None,
            fallback: 0,
            lock: lock.clone(),
            strategy: strategy.clone(),
            link: "continuous".into(),
            dither_cells: 4096,
            stripe_tracks: 0,
            gate_um: 0.0,
            color_blocks: 0,
            sub_blocks: 0,
            out: img_path.to_string_lossy().into_owned(),
            states: None,
            threads: 0,
            finish_mode: FinishMode::Auto,
            finish_chain: 0,
            batch_clusters: 0,
            bis_flags: 0,
        };
        let g = gen::generate(&job, false);
        let ve = (clusters / 4).max(1);
        let v = verify::verify_mem(&job, ve, None, Some((0, clusters)), false);
        let levels = v.levels.as_deref().unwrap_or(&[]);
        let (f, p) = optics::psd(levels, 1 << 14);
        let xyz = optics::pattern_xyz(&f, &p, k, geo.cb_nm, light, true)?;
        let ps = &v.stats.patterns[0];
        let lam = k * geo.cb_nm * pat.period_cb;
        out.push(CalEntry {
            name: pat.name.clone(),
            period_cb: pat.period_cb,
            wavelength_nm: lam,
            amp_designed: ps.amp_coherent,
            amp_all: ps.amp_coherent_all,
            eff_vs_binary_bound: ps.eff_vs_binary_bound,
            variant_diff_bits: v.stats.variant_diff_bits.iter().sum(),
            bits_checked: v.stats.designed_bits_checked,
            nonrobust: g.nonrobust_decisions,
            xyz,
            approx: false,
        });
        let _ = fs::remove_file(&img_path);
        let _ = fs::remove_file(format!("{}.states", img_path.display()));
    }
    let text = serde_json::to_string_pretty(&out).map_err(|e| format!("serialize cal: {e}"))?;
    let _ = fs::write(&cache, text);
    Ok(out)
}

pub fn mixer_from_calibration(cal: &[CalEntry], light: &str, gamma: f64) -> Result<PaletteMixer, String> {
    if cal.len() == 2 {
        Ok(PaletteMixer::Mono(MonoMixer::new(cal[0].xyz, cal[1].xyz, light, gamma)?))
    } else if cal.len() == 4 {
        Ok(PaletteMixer::Rgb(RgbMixer::new([cal[0].xyz, cal[1].xyz, cal[2].xyz], cal[3].xyz, light, gamma)?))
    } else {
        Err(format!("expected 2 or 4 calibration entries, got {}", cal.len()))
    }
}

/// Convert area fractions to uint8 weights summing to exact 255 (largest-remainder rounding).
pub fn fractions_to_weights(frac: &[f64]) -> Vec<u8> {
    let k = frac.len();
    let mut f: Vec<f64> = frac.iter().map(|&v| v.clamp(0.0, 1.0)).collect();
    let s: f64 = f.iter().sum();
    if s > 0.0 {
        for v in &mut f {
            *v /= s;
        }
    }
    let mut w: Vec<i32> = f.iter().map(|&v| (v * 255.0).floor() as i32).collect();
    let rem = (255 - w.iter().sum::<i32>()).max(0) as usize;
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&a, &b| {
        let ra = f[a] * 255.0 - w[a] as f64;
        let rb = f[b] * 255.0 - w[b] as f64;
        rb.partial_cmp(&ra).unwrap_or(std::cmp::Ordering::Equal)
    });
    for &idx in order.iter().take(rem) {
        w[idx] += 1;
    }
    w.into_iter().map(|v| v.clamp(0, 255) as u8).collect()
}

/// Build the polar sRGB test card `(nr, nt)` flattened `[f64; 3]`.
pub fn testcard(
    nr: usize,
    nt: usize,
    r_in: f64,
    r_out: f64,
    pattern_in: f64,
    pattern_out: f64,
) -> Result<Vec<[f64; 3]>, String> {
    let width = pattern_out - pattern_in;
    if !(width > 0.0) {
        return Err("test card pattern annulus must have positive width".into());
    }
    let bands: [[f64; 3]; 8] = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
    ];
    let ramp_base: [[f64; 3]; 6] =
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]];
    let mut out = vec![[0.0; 3]; nr * nt];
    out.par_chunks_mut(nt).enumerate().for_each(|(ri, row)| {
        let r = r_in + (ri as f64 + 0.5) / nr as f64 * (r_out - r_in);
        let u = (r - pattern_in) / width;
        if !(0.0..1.0).contains(&u) {
            return;
        }
        if u < 0.4 {
            let bi = ((u / 0.4 * 8.0) as isize).clamp(0, 7) as usize;
            let c = bands[bi];
            for px in row.iter_mut() {
                *px = c;
            }
        } else if u < 0.7 {
            for (ti, px) in row.iter_mut().enumerate() {
                let t = (ti as f64 + 0.5) / nt as f64;
                let h6 = t * 6.0;
                let r_c = 1.0 - ((5.0 + h6) % 6.0).min(4.0 - ((5.0 + h6) % 6.0)).clamp(0.0, 1.0);
                let g_c = 1.0 - ((3.0 + h6) % 6.0).min(4.0 - ((3.0 + h6) % 6.0)).clamp(0.0, 1.0);
                let b_c = 1.0 - ((1.0 + h6) % 6.0).min(4.0 - ((1.0 + h6) % 6.0)).clamp(0.0, 1.0);
                *px = [r_c, g_c, b_c];
            }
        } else if u < 0.85 {
            for (ti, px) in row.iter_mut().enumerate() {
                let t = (ti as f64 + 0.5) / nt as f64;
                let g = (t * 16.0).floor() / 15.0;
                *px = [g, g, g];
            }
        } else {
            for (ti, px) in row.iter_mut().enumerate() {
                let t = (ti as f64 + 0.5) / nt as f64;
                let sect = ((t * 6.0) as isize).clamp(0, 5) as usize;
                let s = (t * 6.0) % 1.0;
                let b = ramp_base[sect];
                *px = [b[0] * s + (1.0 - s), b[1] * s + (1.0 - s), b[2] * s + (1.0 - s)];
            }
        }
    });
    Ok(out)
}

#[inline]
fn hsv_to_rgb(h: f64, s: f64, v: f64) -> [f64; 3] {
    let h6 = h * 6.0;
    let ch = |off: f64| {
        let k = (off + h6) % 6.0;
        v - v * s * k.min(4.0 - k).clamp(0.0, 1.0)
    };
    [ch(5.0), ch(3.0), ch(1.0)]
}

/// Build the rotationally symmetric radial ring test card `(nr, nt)`.
pub fn testcard_radial(
    nr: usize,
    nt: usize,
    r_in: f64,
    r_out: f64,
    pattern_in: f64,
    pattern_out: f64,
) -> Result<Vec<[f64; 3]>, String> {
    let width = pattern_out - pattern_in;
    if width < RADIAL_MIN_W - 1e-9 {
        return Err(format!(
            "radial test card needs at least {RADIAL_MIN_W:.1} mm radial extent (R/G/B 1 mm, grey 10 mm, colour 10 mm); got {width:.2} mm -- increase --r-out"
        ));
    }
    let mut out = vec![[0.0; 3]; nr * nt];
    for ri in 0..nr {
        let x = r_in + (ri as f64 + 0.5) / nr as f64 * (r_out - r_in) - pattern_in;
        let mut col = [0.0; 3];
        let mut start = 0.0;
        let mut found = false;
        for &(c, w) in &RADIAL_PURE {
            if x >= start && x < start + w {
                col = c;
                found = true;
                break;
            }
            start += w;
        }
        if !found {
            if x >= RADIAL_PURE_W && x < RADIAL_PURE_W + RADIAL_GREY_W {
                let g = (((x - RADIAL_PURE_W) / RADIAL_GREY_W * 16.0).floor() / 15.0).clamp(0.0, 1.0);
                col = [g, g, g];
            } else if x >= RADIAL_PURE_W + RADIAL_GREY_W && x < RADIAL_PURE_W + RADIAL_GREY_W + RADIAL_COLOUR_W {
                let v = (x - RADIAL_PURE_W - RADIAL_GREY_W) / RADIAL_COLOUR_W;
                let hue = ((v * 6.0) as isize).clamp(0, 5) as f64;
                let sat = ((v * 6.0 - hue) * 8.0).floor().min(7.0) / 7.0;
                col = hsv_to_rgb(hue / 6.0, sat, 1.0);
            }
        }
        for px in &mut out[ri * nt..(ri + 1) * nt] {
            *px = col;
        }
    }
    Ok(out)
}

pub fn clusters_for_radius(geo: &Geometry, r_out_mm: f64, lba0_psn: u32, user_clusters: u64) -> Result<u64, String> {
    let off = zone_offset(lba0_psn)?;
    let n = (geo.cluster_of_radius(r_out_mm) - 1e-9).ceil() as i64 - off as i64;
    Ok(n.clamp(0, user_clusters as i64) as u64)
}

#[inline]
pub fn radius_of_cluster(geo: &Geometry, n: f64) -> f64 {
    geo.radius_of_cluster(n)
}

/// Resample a `LoadedImage` onto a polar `(nr, nt)` grid (flattened RGB or grayscale in `[0..1]`).
#[allow(clippy::too_many_arguments)]
pub fn sample_image_polar(
    img: &LoadedImage,
    nr: usize,
    nt: usize,
    r_in: f64,
    r_out: f64,
    r_fit: f64,
    mirror: bool,
    rotate_turns: f64,
    nearest: bool,
) -> Vec<[f64; 3]> {
    let (w, h) = img.size();
    let scale = w.min(h) as f64 * 0.5 / r_fit;
    let msign = if mirror { -1.0 } else { 1.0 };
    let mut out = vec![[0.0; 3]; nr * nt];
    out.par_chunks_mut(nt).enumerate().for_each(|(ri, row)| {
        let r = r_in + (ri as f64 + 0.5) / nr as f64 * (r_out - r_in);
        for (ti, px_out) in row.iter_mut().enumerate() {
            let t = (ti as f64 + 0.5) / nt as f64;
            let ang = TAU * (t + rotate_turns);
            let x = r * ang.cos() * msign;
            let y = r * ang.sin();
            if nearest || w < 2 || h < 2 {
                let (xi, yi, inside) = if nearest {
                    let xi = (w as f64 * 0.5 + x * scale).floor() as isize;
                    let yi = (h as f64 * 0.5 + y * scale).floor() as isize;
                    (xi, yi, xi >= 0 && yi >= 0 && xi < w as isize && yi < h as isize)
                } else {
                    let px = w as f64 * 0.5 + x * scale - 0.5;
                    let py = h as f64 * 0.5 + y * scale - 0.5;
                    let inside = px >= -0.5 && py >= -0.5 && px < w as f64 - 0.5 && py < h as f64 - 0.5;
                    (0, 0, inside)
                };
                if inside {
                    let xc = xi.clamp(0, w.saturating_sub(1) as isize) as usize;
                    let yc = yi.clamp(0, h.saturating_sub(1) as isize) as usize;
                    *px_out = sample_loaded_pixel(img, yc, xc);
                }
            } else {
                let px = w as f64 * 0.5 + x * scale - 0.5;
                let py = h as f64 * 0.5 + y * scale - 0.5;
                let x0 = px.floor() as isize;
                let y0 = py.floor() as isize;
                if x0 >= 0 && y0 >= 0 && x0 < (w - 1) as isize && y0 < (h - 1) as isize {
                    let fx = px - x0 as f64;
                    let fy = py - y0 as f64;
                    let x0 = x0 as usize;
                    let y0 = y0 as usize;
                    let p00 = sample_loaded_pixel(img, y0, x0);
                    let p10 = sample_loaded_pixel(img, y0, x0 + 1);
                    let p01 = sample_loaded_pixel(img, y0 + 1, x0);
                    let p11 = sample_loaded_pixel(img, y0 + 1, x0 + 1);
                    let w00 = (1.0 - fx) * (1.0 - fy);
                    let w10 = fx * (1.0 - fy);
                    let w01 = (1.0 - fx) * fy;
                    let w11 = fx * fy;
                    *px_out = [
                        p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11,
                        p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11,
                        p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11,
                    ];
                }
            }
        }
    });
    out
}

#[inline]
pub fn sample_loaded_pixel(img: &LoadedImage, y: usize, x: usize) -> [f64; 3] {
    match img {
        LoadedImage::Bit1 { row_stride, data, .. } => {
            let v = if ((data[y * row_stride + (x >> 3)] >> (7 - (x & 7))) & 1) != 0 { 1.0 } else { 0.0 };
            [v, v, v]
        }
        LoadedImage::Luma8 { w, data, .. } => {
            let v = data[y * w + x] as f64 / 255.0;
            [v, v, v]
        }
        LoadedImage::Rgb8 { w, data, .. } => {
            let o = (y * w + x) * 3;
            [data[o] as f64 / 255.0, data[o + 1] as f64 / 255.0, data[o + 2] as f64 / 255.0]
        }
    }
}

/// Write a polar mixture map (`polar` or `polar-bit`) and return the `Job`.
#[allow(clippy::too_many_arguments)]
pub fn make_polar_job(
    out: &str,
    nr: usize,
    nt: usize,
    srgb_opt: Option<&[[f64; 3]]>,
    bits_opt: Option<&[bool]>,
    mixer: &PaletteMixer,
    palette: &[Pattern],
    geo: &Geometry,
    r_in: f64,
    r_out: f64,
    clusters: u64,
    lba0_psn: u32,
    stripe_tracks: u64,
    lock: &LockSpec,
    strategy: &StrategySpec,
    link: &str,
    first_cluster: u64,
    threads: usize,
    gate_um: f64,
    phase: &PhaseModel,
    color_blocks: usize,
    sub_blocks: usize,
    dither_cells: u64,
    finish_mode: FinishMode,
    finish_chain: usize,
    batch_clusters: usize,
    invert: bool,
) -> Result<Job, String> {
    let map_path = format!("{out}.map");
    let map_spec = if let Some(bits) = bits_opt {
        if palette.len() != 2 {
            return Err("binary mode requires a 2-pattern monochrome palette".into());
        }
        let packed = img::pack_bits(bits);
        fs::write(&map_path, packed).map_err(|e| format!("write {map_path}: {e}"))?;
        MapSpec {
            path: map_path,
            kind: "polar-bit".into(),
            nr,
            nt,
            repeat: 0,
            w: 0,
            h: 0,
            r_in_mm: r_in,
            r_out_mm: r_out,
            r_fit_mm: 0.0,
            mirror: false,
            rotate_turns: 0.0,
        }
    } else {
        let srgb = srgb_opt.ok_or_else(|| "missing srgb polar data".to_string())?;
        let k = palette.len();
        let is_mono = k == 2;
        let mut buf = Vec::with_capacity(nr * nt * k);
        for &c in srgb {
            let src = if is_mono && invert { [1.0 - c[0], 1.0 - c[1], 1.0 - c[2]] } else { c };
            let frac = mixer.fractions_srgb(src);
            buf.extend_from_slice(&fractions_to_weights(&frac));
        }
        fs::write(&map_path, buf).map_err(|e| format!("write {map_path}: {e}"))?;
        MapSpec {
            path: map_path,
            kind: String::new(),
            nr,
            nt,
            repeat: 0,
            w: 0,
            h: 0,
            r_in_mm: r_in,
            r_out_mm: r_out,
            r_fit_mm: 0.0,
            mirror: false,
            rotate_turns: 0.0,
        }
    };
    let job = Job {
        geometry: geo.clone(),
        lba0_psn,
        first_cluster,
        clusters,
        palette: palette.to_vec(),
        phase: phase.clone(),
        map: Some(map_spec),
        fallback: palette.len() - 1,
        lock: lock.clone(),
        strategy: strategy.clone(),
        link: link.into(),
        dither_cells,
        stripe_tracks,
        gate_um,
        color_blocks,
        sub_blocks: if sub_blocks > 1 { sub_blocks } else { 0 },
        out: out.into(),
        states: None,
        threads,
        finish_mode,
        finish_chain,
        batch_clusters,
        bis_flags: 0,
    };
    let jpath = format!("{out}.job.json");
    fs::write(&jpath, serde_json::to_string_pretty(&job).unwrap()).map_err(|e| format!("write {jpath}: {e}"))?;
    Ok(job)
}

/// Write a Cartesian map (`cartesian`, `cartesian-u8`, or `cartesian-bit`) from `src_img`
/// and return `(job, (w, h), im_used)`.
#[allow(clippy::too_many_arguments)]
pub fn make_cartesian_job(
    out: &str,
    src_img: &LoadedImage,
    mixer: &PaletteMixer,
    palette: &[Pattern],
    geo: &Geometry,
    r_in: f64,
    r_out: f64,
    clusters: u64,
    lba0_psn: u32,
    r_fit: f64,
    mirror: bool,
    rotate_turns: f64,
    cell_um: f64,
    stripe_tracks: u64,
    lock: &LockSpec,
    strategy: &StrategySpec,
    link: &str,
    first_cluster: u64,
    threads: usize,
    gate_um: f64,
    phase: &PhaseModel,
    color_blocks: usize,
    sub_blocks: usize,
    dither_cells: u64,
    finish_mode: FinishMode,
    finish_chain: usize,
    batch_clusters: usize,
    binary: bool,
    binary_method: &str,
    threshold: u8,
    invert: bool,
) -> Result<(Job, (usize, usize), LoadedImage), String> {
    let is_mono = palette.len() == 2;
    if binary && !is_mono {
        return Err("binary mode requires a 2-pattern monochrome palette".into());
    }
    let im = img::prepare_cartesian_image(src_img, r_fit, cell_um, binary, is_mono)?;
    let (w, h) = im.size();
    let map_path = format!("{out}.map");
    let (map_kind, im_used) = if binary {
        let im_1 = img::binarize_to_1bit(&im, binary_method, threshold, invert)?;
        let packed = im_1.pack_1bit_contiguous();
        fs::write(&map_path, packed).map_err(|e| format!("write {map_path}: {e}"))?;
        ("cartesian-bit", im_1)
    } else if is_mono {
        let PaletteMixer::Mono(mm) = mixer else { unreachable!() };
        let lut: Vec<u8> = (0..256u32)
            .map(|i| {
                let s = i as f64 / 255.0;
                (mm.fractions_gray(s)[0] * 255.0 + 0.5).floor().clamp(0.0, 255.0) as u8
            })
            .collect();
        let mut f = File::create(&map_path).map_err(|e| format!("create {map_path}: {e}"))?;
        let im_used = match &im {
            LoadedImage::Bit1 { row_stride, data, .. } => {
                let used = if invert { im.invert() } else { im.clone() };
                let lut01 = [lut[0], lut[255]];
                let mut row_buf = vec![0u8; w];
                let src_data = match &used {
                    LoadedImage::Bit1 { data, .. } => data,
                    _ => data,
                };
                for y in 0..h {
                    let row = &src_data[y * row_stride..(y + 1) * row_stride];
                    for (x, dst) in row_buf.iter_mut().enumerate() {
                        let b = ((row[x >> 3] >> (7 - (x & 7))) & 1) as usize;
                        *dst = lut01[b];
                    }
                    f.write_all(&row_buf).map_err(|e| format!("write map: {e}"))?;
                }
                used
            }
            LoadedImage::Luma8 { data, .. } => {
                let mut row_buf = vec![0u8; w];
                for y in 0..h {
                    for (x, dst) in row_buf.iter_mut().enumerate() {
                        let v = data[y * w + x] as usize;
                        *dst = lut[if invert { 255 - v } else { v }];
                    }
                    f.write_all(&row_buf).map_err(|e| format!("write map: {e}"))?;
                }
                if invert {
                    im.invert()
                } else {
                    im.clone()
                }
            }
            LoadedImage::Rgb8 { data, .. } => {
                let mut luma_u8 = vec![0u8; w * h];
                let mut out_buf = vec![0u8; w * h];
                let gamma = mm.gamma;
                for (i, px) in data.chunks_exact(3).enumerate() {
                    let s = if invert {
                        [(255 - px[0]) as f64 / 255.0, (255 - px[1]) as f64 / 255.0, (255 - px[2]) as f64 / 255.0]
                    } else {
                        [px[0] as f64 / 255.0, px[1] as f64 / 255.0, px[2] as f64 / 255.0]
                    };
                    let y_lin = mm.luma_rgb(s);
                    luma_u8[i] = (optics::linear_to_srgb_scalar(y_lin) * 255.0 + 0.5).floor().clamp(0.0, 255.0) as u8;
                    let a = if (gamma - 1.0).abs() > 0.0 { y_lin.powf(1.0 / gamma) } else { y_lin };
                    out_buf[i] = (a * 255.0 + 0.5).floor().clamp(0.0, 255.0) as u8;
                }
                f.write_all(&out_buf).map_err(|e| format!("write map: {e}"))?;
                LoadedImage::Luma8 { w, h, data: luma_u8 }
            }
        };
        ("cartesian-u8", im_used)
    } else {
        let LoadedImage::Rgb8 { data, .. } = &im else { unreachable!() };
        let k = palette.len();
        let mut f = File::create(&map_path).map_err(|e| format!("create {map_path}: {e}"))?;
        let strip_h = 256usize;
        let mut y0 = 0usize;
        while y0 < h {
            let y1 = (y0 + strip_h).min(h);
            let rows_n = y1 - y0;
            let mut strip_out = vec![0u8; rows_n * w * k];
            strip_out.par_chunks_mut(w * k).enumerate().for_each(|(dy, dst_row)| {
                let src_off = (y0 + dy) * w * 3;
                for x in 0..w {
                    let p = src_off + x * 3;
                    let srgb = [data[p] as f64 / 255.0, data[p + 1] as f64 / 255.0, data[p + 2] as f64 / 255.0];
                    let frac = mixer.fractions_srgb(srgb);
                    let wts = fractions_to_weights(&frac);
                    dst_row[x * k..(x + 1) * k].copy_from_slice(&wts);
                }
            });
            f.write_all(&strip_out).map_err(|e| format!("write map: {e}"))?;
            y0 = y1;
        }
        ("cartesian", im)
    };

    let job = Job {
        geometry: geo.clone(),
        lba0_psn,
        first_cluster,
        clusters,
        palette: palette.to_vec(),
        phase: phase.clone(),
        map: Some(MapSpec {
            path: map_path,
            kind: map_kind.into(),
            nr: 0,
            nt: 0,
            repeat: 0,
            w,
            h,
            r_in_mm: r_in,
            r_out_mm: r_out,
            r_fit_mm: r_fit,
            mirror,
            rotate_turns,
        }),
        fallback: palette.len() - 1,
        lock: lock.clone(),
        strategy: strategy.clone(),
        link: link.into(),
        dither_cells,
        stripe_tracks,
        gate_um,
        color_blocks,
        sub_blocks: if sub_blocks > 1 { sub_blocks } else { 0 },
        out: out.into(),
        states: None,
        threads,
        finish_mode,
        finish_chain,
        batch_clusters,
        bis_flags: 0,
    };
    let jpath = format!("{out}.job.json");
    fs::write(&jpath, serde_json::to_string_pretty(&job).unwrap()).map_err(|e| format!("write {jpath}: {e}"))?;
    Ok((job, (w, h), im_used))
}

/// Predicted appearance on the polar grid from the verifier's accumulation grid.
pub fn preview_polar(grid: &AccGrid, cal: &[CalEntry], mixer: &PaletteMixer) -> Vec<[f64; 3]> {
    let nr = grid.nr;
    let nt = grid.nt;
    let k = grid.k;
    let n_prim = cal.len() - 1;
    let mut out = vec![[0.0; 3]; nr * nt];
    let mut area = vec![0.0f64; n_prim];
    for c in 0..(nr * nt) {
        let mut ntot = 0.0f64;
        for p in 0..k {
            ntot += grid.n[c * k + p] as f64;
        }
        if ntot <= 0.0 {
            continue;
        }
        for p in 0..n_prim {
            let np = grid.n[c * k + p] as f64;
            let re = grid.acc[(c * k + p) * 2] as f64;
            let im = grid.acc[(c * k + p) * 2 + 1] as f64;
            let denom = np * ntot;
            let pw = if denom > 0.0 { (re * re + im * im) / denom } else { 0.0 };
            area[p] = pw / (cal[p].amp_all * cal[p].amp_all).max(1e-18);
        }
        out[c] = mixer.render_primaries(&area);
    }
    out
}

pub const DATA_RING_COLOR: [f64; 3] = [0.25, 0.32, 0.42];
pub const DATA_RING_EDGE: [f64; 3] = [0.43, 0.72, 1.0];

pub fn paint_reserved_ring(canvas: &mut [[f64; 3]], r_grid: &[f64], r0: f64, r1: f64, px_mm: f64, side: &str) {
    if r1 <= r0 {
        return;
    }
    let min_w = 2.0 * px_mm;
    if r1 - r0 >= min_w {
        for (px, &r) in canvas.iter_mut().zip(r_grid.iter()) {
            if r >= r0 && r < r1 {
                *px = if r < r0 + px_mm || r >= r1 - px_mm { DATA_RING_EDGE } else { DATA_RING_COLOR };
            }
        }
    } else {
        let (v0, v1) = if side == "outer" { (r0, (r0 + min_w).min(60.0)) } else { ((r1 - min_w).max(7.5), r1) };
        for (px, &r) in canvas.iter_mut().zip(r_grid.iter()) {
            if r >= v0 && r < v1 {
                *px = DATA_RING_EDGE;
            }
        }
    }
}

pub fn polar_to_cartesian(
    polar: &[[f64; 3]],
    nr: usize,
    nt: usize,
    r_in: f64,
    r_out: f64,
    size: usize,
    r_view: f64,
    bg: [f64; 3],
    data_ring_mm: Option<(f64, f64)>,
    meta_ring_mm: Option<(f64, f64)>,
    data_ring_side: &str,
) -> Vec<[f64; 3]> {
    let mut out = vec![bg; size * size];
    let mut r_grid = vec![0.0f64; size * size];
    let half = size as f64 * 0.5;
    for y_i in 0..size {
        let y = (y_i as f64 + 0.5 - half) / half * r_view;
        for x_i in 0..size {
            let x = (x_i as f64 + 0.5 - half) / half * r_view;
            let r = x.hypot(y);
            let idx = y_i * size + x_i;
            r_grid[idx] = r;
            let t = (y.atan2(x) / TAU).rem_euclid(1.0);
            let ri = ((r - r_in) / (r_out - r_in) * nr as f64).floor() as isize;
            if ri >= 0 && (ri as usize) < nr {
                let ti = ((t * nt as f64) as usize).min(nt - 1);
                out[idx] = polar[ri as usize * nt + ti];
            }
        }
    }
    let px_mm = 2.0 * r_view / size as f64;
    if let Some((r0, r1)) = meta_ring_mm {
        paint_reserved_ring(&mut out, &r_grid, r0, r1, px_mm, "inner");
    }
    if let Some((r0, r1)) = data_ring_mm {
        paint_reserved_ring(&mut out, &r_grid, r0, r1, px_mm, data_ring_side);
    }
    for (px, &r) in out.iter_mut().zip(r_grid.iter()) {
        if r < 7.5 {
            *px = [0.0, 0.0, 0.0];
        }
    }
    out
}

pub fn save_png_rgb(path: &Path, w: usize, h: usize, rgb: &[[f64; 3]]) -> Result<(), String> {
    if let Some(p) = path.parent() {
        if !p.as_os_str().is_empty() {
            let _ = fs::create_dir_all(p);
        }
    }
    let mut buf = Vec::with_capacity(w * h * 3);
    for c in rgb {
        buf.push((c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
        buf.push((c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
        buf.push((c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
    }
    let im = image::RgbImage::from_raw(w as u32, h as u32, buf).ok_or_else(|| "invalid rgb buffer".to_string())?;
    im.save(path).map_err(|e| format!("save PNG {}: {e}", path.display()))
}

pub fn save_png_gray(path: &Path, w: usize, h: usize, gray: &[f64]) -> Result<(), String> {
    if let Some(p) = path.parent() {
        if !p.as_os_str().is_empty() {
            let _ = fs::create_dir_all(p);
        }
    }
    let buf: Vec<u8> = gray.iter().map(|&v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8).collect();
    let im = image::GrayImage::from_raw(w as u32, h as u32, buf).ok_or_else(|| "invalid gray buffer".to_string())?;
    im.save(path).map_err(|e| format!("save PNG {}: {e}", path.display()))
}
