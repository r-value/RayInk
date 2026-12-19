//! Fast pre-generation disc layout diagnostics and visual previews.

use crate::art::{self, CalEntry, DESIGNED_FRACTION};
use crate::draw::Canvas;
use crate::img::{self, LoadedImage};
use rayink_core::consts::{CLUSTER_USER, RUB_CBS, WOBBLE_CBS};
use rayink_core::geom::{zone_offset, Geometry, Pattern, PhaseModel};
use rayink_core::optics::{self, PaletteMixer, RgbMixer};
use rayink_udf::{format_size, HybridSummary};
use serde::Serialize;
use std::f64::consts::{PI, TAU};

pub const BG_OUTER: [f64; 3] = [0.10, 0.10, 0.12];
pub const BG_DISC: [f64; 3] = [0.20, 0.21, 0.24];
pub const BG_DATA: [f64; 3] = art::DATA_RING_COLOR;
pub const BG_HOLE: [f64; 3] = [0.05, 0.05, 0.06];
pub const REF_CLUSTERS_PER_SEC: f64 = 119.2;

#[derive(Clone, Debug, Serialize)]
pub struct DarkArc {
    pub k: usize,
    pub r_mm: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct DarkArcZone {
    pub k: f64,
    pub kind: String,
    pub label: String,
    pub r_mm: f64,
    pub r_lo: f64,
    pub r_hi: f64,
}

pub fn dark_arc_radii(geo: &Geometry, r_in_mm: f64, r_out_mm: f64) -> Vec<DarkArc> {
    let rub_mm = RUB_CBS as f64 * geo.cb_nm * 1e-6;
    let mut arcs = Vec::new();
    let mut k = 1usize;
    loop {
        let r_mm = k as f64 * rub_mm / TAU;
        if r_mm > r_out_mm + 1e-9 {
            break;
        }
        if r_mm >= r_in_mm - 1e-9 {
            arcs.push(DarkArc { k, r_mm });
        }
        k += 1;
    }
    arcs
}

pub fn dark_arc_zones(
    geo: &Geometry,
    r_in_mm: f64,
    r_out_mm: f64,
    int_half_mm: f64,
    half_half_mm: f64,
) -> Vec<DarkArcZone> {
    let rub_mm = RUB_CBS as f64 * geo.cb_nm * 1e-6;
    let r_1c = rub_mm / TAU;
    let mut zones = Vec::new();
    let mut m = 2usize;
    loop {
        let k = 0.5 * m as f64;
        let is_int = (m % 2) == 0;
        let half = if is_int { int_half_mm } else { half_half_mm };
        let r_mm = k * r_1c;
        let r_lo = r_mm - half;
        let r_hi = r_mm + half;
        if r_lo > r_out_mm + 1e-9 {
            break;
        }
        if r_hi >= r_in_mm - 1e-9 {
            zones.push(DarkArcZone {
                k,
                kind: if is_int { "int" } else { "half" }.into(),
                label: if is_int { format!("{}c", m / 2) } else { format!("{k:.1}c") },
                r_mm,
                r_lo,
                r_hi,
            });
        }
        m += 1;
    }
    zones
}

#[derive(Clone, Debug, Serialize)]
pub struct LayoutInfo {
    pub media: String,
    pub lba0_psn: u32,
    pub user_clusters: u64,
    pub r0_mm: f64,
    pub r_first_mm: f64,
    pub r_last_mm: f64,
    pub r_in_mm: f64,
    pub r_out_mm: f64,
    pub r_written_mm: f64,
    pub first_cluster: u64,
    pub clusters: u64,
    pub total_clusters: u64,
    pub gib: f64,
    pub est_minutes_16t: f64,
    pub dark_arcs: Vec<DarkArc>,
    pub source_kind: String,
    pub stripe_tracks: u64,
    pub color_blocks: usize,
    pub sub_blocks: usize,
    pub warnings: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hybrid: Option<HybridSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub r_fit_mm: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub src_size: Option<[usize; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub map_size: Option<[usize; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eff_um: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub map_mib: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dither_cells: Option<u64>,
}

#[allow(clippy::too_many_arguments)]
pub fn plan_layout(
    geo: &Geometry,
    lba0_psn: u32,
    user_clusters: u64,
    r_in: f64,
    r_out: f64,
    clusters: u64,
    media: &str,
    color_blocks: usize,
    cell_um: f64,
    nt: u64,
    stripe_tracks: u64,
    img_size: Option<(usize, usize)>,
    r_fit: Option<f64>,
    source_kind: &str,
    hybrid_plan: Option<&HybridSummary>,
    bytes_per_px: f64,
    sub_blocks: usize,
) -> Result<LayoutInfo, String> {
    let off = zone_offset(lba0_psn)?;
    let r_first = geo.radius_of_cluster(off as f64);
    let r_last = geo.radius_of_cluster((off + user_clusters) as f64);
    let mut warnings = Vec::new();

    let (r_in_eff, r_out_eff, first_cluster, clusters_eff, total_clusters, r_written) = if let Some(hyb) = hybrid_plan {
        warnings.extend(hyb.warnings.clone());
        let rw = geo.radius_of_cluster((off + hyb.total_clusters) as f64);
        (hyb.art_r_in_mm, hyb.art_r_out_mm, hyb.art_first_cluster, hyb.art_clusters, hyb.total_clusters, rw)
    } else {
        let ri = if r_in > 0.0 { r_in.max(r_first) } else { r_first };
        let ro = if r_out > 0.0 { r_out.min(r_last) } else { r_last };
        if r_in > 0.0 && r_in < r_first - 1e-6 {
            warnings.push(format!("--r-in {r_in:.3} mm is inside LBA 0 ({r_first:.3} mm); clamped to {ri:.3} mm"));
        }
        if r_out > 0.0 && r_out > r_last + 1e-6 {
            warnings.push(format!("--r-out {r_out:.3} mm exceeds user area ({r_last:.3} mm); clamped to {ro:.3} mm"));
        }
        let ce = if clusters > 0 {
            clusters.min(user_clusters)
        } else {
            art::clusters_for_radius(geo, ro, lba0_psn, user_clusters)?
        };
        let rw = geo.radius_of_cluster((off + ce) as f64);
        if rw < ro - 0.05 {
            warnings.push(format!(
                "clusters={ce} stops at r={rw:.3} mm before --r-out {ro:.3} mm; outer annulus will stay unwritten"
            ));
        }
        (ri, ro, 0, ce, ce, rw)
    };

    if r_out_eff <= r_in_eff {
        return Err(format!(
            "effective outer radius {r_out_eff:.3} mm must be larger than inner radius {r_in_eff:.3} mm"
        ));
    }
    if source_kind == "radial-testcard" && (r_out_eff - r_in_eff) < art::RADIAL_MIN_W - 1e-9 {
        return Err(format!(
            "radial test card needs at least {:.1} mm radial extent (R/G/B 1 mm, grey 10 mm, colour 10 mm); got {:.2} mm -- increase --r-out",
            art::RADIAL_MIN_W,
            r_out_eff - r_in_eff
        ));
    }

    let mut info = LayoutInfo {
        media: media.into(),
        lba0_psn,
        user_clusters,
        r0_mm: geo.r0_mm,
        r_first_mm: r_first,
        r_last_mm: r_last,
        r_in_mm: r_in_eff,
        r_out_mm: r_out_eff,
        r_written_mm: r_written,
        first_cluster,
        clusters: clusters_eff,
        total_clusters,
        gib: total_clusters as f64 * CLUSTER_USER as f64 / (1u64 << 30) as f64,
        est_minutes_16t: clusters_eff as f64 / REF_CLUSTERS_PER_SEC / 60.0,
        dark_arcs: dark_arc_radii(geo, r_in_eff, r_out_eff),
        source_kind: source_kind.into(),
        stripe_tracks,
        color_blocks,
        sub_blocks,
        warnings: Vec::new(),
        hybrid: hybrid_plan.cloned(),
        r_fit_mm: None,
        src_size: None,
        map_size: None,
        eff_um: None,
        map_mib: None,
        dither_cells: None,
    };

    if source_kind == "image" {
        if let Some((src_w, src_h)) = img_size {
            let r_fit_eff = r_fit.unwrap_or(r_out_eff);
            let (mut mw, mut mh) = (src_w, src_h);
            if cell_um > 0.0 {
                let max_short = (2.0 * r_fit_eff * 1000.0 / cell_um).round() as usize;
                let short = mw.min(mh);
                if max_short > 0 && short > max_short {
                    let s = max_short as f64 / short as f64;
                    mw = (mw as f64 * s).round().max(2.0) as usize;
                    mh = (mh as f64 * s).round().max(2.0) as usize;
                }
            }
            let eff_um = 2.0 * r_fit_eff * 1000.0 / mw.min(mh).max(1) as f64;
            let map_mib = mw as f64 * mh as f64 * bytes_per_px / (1u64 << 20) as f64;
            let dither_cells = if color_blocks > 0 {
                let sub_div = sub_blocks.max(1);
                let cell_len_um = (color_blocks * WOBBLE_CBS) as f64 * geo.cb_nm * 1e-3 / sub_div as f64;
                if eff_um > cell_len_um * 1.2 {
                    if sub_div > 1 {
                        warnings.push(format!(
                            "image resolution ({eff_um:.1} um/px) is coarser than --color-blocks={color_blocks} --sub-blocks={sub_div} cell ({cell_len_um:.2} um)"
                        ));
                    } else {
                        warnings.push(format!(
                            "image resolution ({eff_um:.1} um/px) is coarser than --color-blocks={color_blocks} cell ({cell_len_um:.1} um)"
                        ));
                    }
                }
                ((TAU * r_out_eff * 1000.0 / cell_len_um).ceil() as u64).max(4096)
            } else {
                nt.max(4096)
            };
            if eff_um > 100.0 {
                warnings.push(format!(
                    "effective image resolution is coarse ({eff_um:.1} um/px); consider a higher-res image"
                ));
            }
            if r_fit_eff < r_out_eff - 0.1 {
                warnings.push(format!(
                    "r_fit ({r_fit_eff:.2} mm) < r_out ({r_out_eff:.2} mm): outer corners/annulus outside image borders fall back to dark"
                ));
            }
            info.r_fit_mm = Some(r_fit_eff);
            info.src_size = Some([src_w, src_h]);
            info.map_size = Some([mw, mh]);
            info.eff_um = Some(eff_um);
            info.map_mib = Some(map_mib);
            info.dither_cells = Some(dither_cells);
        }
    }
    info.warnings = warnings;
    Ok(info)
}

/// Fast analytic approximation of `art::calibrate_palette` (supports 4-pattern RGB and 2-pattern mono).
pub fn fast_calibrate_palette(
    palette: &[Pattern],
    k: f64,
    cb_nm: f64,
    light: &str,
    phase: &PhaseModel,
) -> Result<Vec<CalEntry>, String> {
    let block_jitter = phase.block_jitter;
    let block_group = phase.block_group.max(1);
    let amp_designed = if block_jitter > 0.0 { 0.594 } else { 0.598 };
    let amp_all = amp_designed * DESIGNED_FRACTION;

    let nf = 2048usize;
    let f: Vec<f64> = (0..nf).map(|i| 0.02 + (0.45 - 0.02) * i as f64 / (nf - 1) as f64).collect();
    let n_prim = palette.len() - 1;
    let mut prim_lines = Vec::with_capacity(n_prim);
    for pat in &palette[..n_prim] {
        let xyz_line = if block_jitter > 0.0 {
            let l_cell = (WOBBLE_CBS as u32 * block_group) as f64;
            let mut p_line: Vec<f64> = f
                .iter()
                .map(|&fi| {
                    let s = optics::sinc((fi - 1.0 / pat.period_cb) * l_cell);
                    s * s
                })
                .collect();
            let sum: f64 = p_line.iter().sum::<f64>().max(1e-30);
            let scale = (2.0 * amp_all * amp_all) / sum;
            for v in &mut p_line {
                *v *= scale;
            }
            optics::pattern_xyz(&f, &p_line, k, cb_nm, light, true)?
        } else {
            optics::line_xyz(pat.period_cb, amp_all, k, cb_nm, light)?
        };
        prim_lines.push(xyz_line);
    }

    let f_sq: Vec<f64> = f.iter().map(|&v| v * v).collect();
    let haze_dir = optics::pattern_xyz(&f, &f_sq, k, cb_nm, light, true)?;
    let (y_white, target_contrast) = if n_prim == 1 {
        let c = if block_jitter <= 0.0 {
            72.0
        } else if block_group <= 1 {
            60.0
        } else {
            65.0
        };
        (prim_lines[0][1], c)
    } else {
        let tmp = RgbMixer::new([prim_lines[0], prim_lines[1], prim_lines[2]], [0.0; 3], light, 1.0)?;
        let w = tmp.fractions([1.0, 1.0, 1.0]);
        let yw = w[0] * tmp.p[0][1] + w[1] * tmp.p[1][1] + w[2] * tmp.p[2][1];
        let c = if block_jitter <= 0.0 {
            35.0
        } else if block_group <= 2 {
            30.0
        } else {
            31.5
        };
        (yw, c)
    };
    let hscale = y_white / (haze_dir[1] * (target_contrast - 1.0)).max(1e-18);
    let dark_xyz = [haze_dir[0] * hscale, haze_dir[1] * hscale, haze_dir[2] * hscale];

    let two_over_pi = 2.0 / PI;
    let mut out = Vec::with_capacity(palette.len());
    for (i, pat) in palette.iter().enumerate() {
        let lam = k * cb_nm * pat.period_cb;
        let xyz = if pat.plain {
            dark_xyz
        } else {
            [prim_lines[i][0] + dark_xyz[0], prim_lines[i][1] + dark_xyz[1], prim_lines[i][2] + dark_xyz[2]]
        };
        out.push(CalEntry {
            name: pat.name.clone(),
            period_cb: pat.period_cb,
            wavelength_nm: lam,
            amp_designed,
            amp_all,
            eff_vs_binary_bound: amp_designed / two_over_pi,
            variant_diff_bits: 0,
            bits_checked: 0,
            nonrobust: 0,
            xyz,
            approx: true,
        });
    }
    Ok(out)
}

#[derive(Clone, Debug, Serialize)]
pub struct PreviewStats {
    pub active_pixels: usize,
    pub uncovered_pct: f64,
    pub out_of_gamut_pct: f64,
    pub max_gamut_clip_srgb: f64,
    pub mean_abs_err_srgb: f64,
    pub p95_abs_err_srgb: f64,
    pub mean_area_fractions: Vec<f64>,
}

pub struct EvalResult {
    pub target: Vec<[f64; 3]>,
    pub predict: Vec<[f64; 3]>,
    pub gamut: Vec<[f64; 3]>,
    pub view: Vec<[f64; 3]>,
    pub stats: PreviewStats,
}

#[allow(clippy::too_many_arguments)]
pub fn sample_disc_cartesian(
    src_img: &LoadedImage,
    size: usize,
    r_in: f64,
    r_out: f64,
    r_fit: f64,
    mirror: bool,
    rotate_turns: f64,
    cell_um: f64,
    view_mm: f64,
    mono: bool,
    binary: bool,
    binary_method: &str,
    threshold: u8,
    invert: bool,
) -> Result<(Vec<[f64; 3]>, Vec<bool>, Vec<bool>), String> {
    let im = img::prepare_cartesian_image(src_img, r_fit, cell_um, binary, mono)?;
    let im_bin = if binary { Some(img::binarize_to_1bit(&im, binary_method, threshold, invert)?) } else { None };
    let (w, h) = im.size();
    let half = size as f64 * 0.5;
    let msign = if mirror { -1.0 } else { 1.0 };
    let scale = w.min(h) as f64 * 0.5 / r_fit;

    let mut rgb = vec![[0.0; 3]; size * size];
    let mut active = vec![false; size * size];
    let mut covered = vec![false; size * size];
    if w == 0 || h == 0 || r_fit <= 0.0 {
        return Ok((rgb, active, covered));
    }

    for yi in 0..size {
        let y = (yi as f64 + 0.5 - half) / half * view_mm;
        for xi in 0..size {
            let x = (xi as f64 + 0.5 - half) / half * view_mm;
            let r = x.hypot(y);
            if r < r_in || r >= r_out {
                continue;
            }
            let idx = yi * size + xi;
            active[idx] = true;
            let az = (y.atan2(x) / TAU).rem_euclid(1.0);
            let ang = TAU * (az + rotate_turns);
            let sx = r * ang.cos() * msign;
            let sy = r * ang.sin();
            if let Some(bm) = &im_bin {
                let pxi = (w as f64 * 0.5 + sx * scale).floor() as isize;
                let pyi = (h as f64 * 0.5 + sy * scale).floor() as isize;
                if pxi >= 0 && pyi >= 0 && pxi < w as isize && pyi < h as isize {
                    covered[idx] = true;
                    let v = if bm.get_bit(pyi as usize, pxi as usize) { 1.0 } else { 0.0 };
                    rgb[idx] = [v, v, v];
                }
            } else {
                let px = w as f64 * 0.5 + sx * scale - 0.5;
                let py = h as f64 * 0.5 + sy * scale - 0.5;
                if w < 2 || h < 2 {
                    if px >= -0.5 && py >= -0.5 && px < w as f64 - 0.5 && py < h as f64 - 0.5 {
                        covered[idx] = true;
                        let mut v = art::sample_loaded_pixel(&im, 0, 0);
                        if mono {
                            if invert {
                                v = [1.0 - v[0], 1.0 - v[1], 1.0 - v[2]];
                            }
                            let g = if im.is_1bit() || im.is_luma() {
                                v[0]
                            } else {
                                let lin = optics::srgb_to_linear(v);
                                let y = (lin[0] * optics::M_RGB2XYZ[1][0]
                                    + lin[1] * optics::M_RGB2XYZ[1][1]
                                    + lin[2] * optics::M_RGB2XYZ[1][2])
                                    .clamp(0.0, 1.0);
                                optics::linear_to_srgb_scalar(y)
                            };
                            v = [g, g, g];
                        }
                        rgb[idx] = v;
                    }
                } else if px >= 0.0 && py >= 0.0 && px < (w - 1) as f64 && py < (h - 1) as f64 {
                    covered[idx] = true;
                    let x0 = px.floor() as usize;
                    let y0 = py.floor() as usize;
                    let fx = px - x0 as f64;
                    let fy = py - y0 as f64;
                    let p00 = art::sample_loaded_pixel(&im, y0, x0);
                    let p10 = art::sample_loaded_pixel(&im, y0, x0 + 1);
                    let p01 = art::sample_loaded_pixel(&im, y0 + 1, x0);
                    let p11 = art::sample_loaded_pixel(&im, y0 + 1, x0 + 1);
                    let w00 = (1.0 - fx) * (1.0 - fy);
                    let w10 = fx * (1.0 - fy);
                    let w01 = (1.0 - fx) * fy;
                    let w11 = fx * fy;
                    let mut v = [
                        p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11,
                        p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11,
                        p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11,
                    ];
                    if mono {
                        if invert {
                            v = [1.0 - v[0], 1.0 - v[1], 1.0 - v[2]];
                        }
                        let g = if im.is_1bit() || im.is_luma() {
                            v[0]
                        } else {
                            let lin = optics::srgb_to_linear(v);
                            let y = (lin[0] * optics::M_RGB2XYZ[1][0]
                                + lin[1] * optics::M_RGB2XYZ[1][1]
                                + lin[2] * optics::M_RGB2XYZ[1][2])
                                .clamp(0.0, 1.0);
                            optics::linear_to_srgb_scalar(y)
                        };
                        v = [g, g, g];
                    }
                    rgb[idx] = v;
                }
            }
        }
    }
    Ok((rgb, active, covered))
}

#[allow(clippy::too_many_arguments)]
pub fn sample_disc_testcard(
    kind: &str,
    size: usize,
    r_in: f64,
    r_out: f64,
    view_mm: f64,
    mono: bool,
    binary: bool,
    binary_method: &str,
    threshold: u8,
    invert: bool,
) -> Result<(Vec<[f64; 3]>, Vec<bool>, Vec<bool>), String> {
    let mono = mono || binary;
    let nr = (((r_out - r_in) / 0.05).ceil() as usize).clamp(256, 1024);
    let nt = 1024usize;
    let polar = match kind {
        "testcard" => art::testcard(nr, nt, r_in, r_out, r_in, r_out)?,
        "radial-testcard" => art::testcard_radial(nr, nt, r_in, r_out, r_in, r_out)?,
        other => return Err(format!("unknown testcard kind: {other}")),
    };
    let bin_opt = if binary {
        let mut luma = vec![0u8; nr * nt];
        for (i, &c) in polar.iter().enumerate() {
            let lin = optics::srgb_to_linear(c);
            let y = (lin[0] * optics::M_RGB2XYZ[1][0]
                + lin[1] * optics::M_RGB2XYZ[1][1]
                + lin[2] * optics::M_RGB2XYZ[1][2])
                .clamp(0.0, 1.0);
            luma[i] = (optics::linear_to_srgb_scalar(y) * 255.0 + 0.5).floor().clamp(0.0, 255.0) as u8;
        }
        Some(img::binarize_to_1bit(&LoadedImage::Luma8 { w: nt, h: nr, data: luma }, binary_method, threshold, invert)?)
    } else {
        None
    };

    let half = size as f64 * 0.5;
    let mut rgb = vec![[0.0; 3]; size * size];
    let mut active = vec![false; size * size];
    for yi in 0..size {
        let y = (yi as f64 + 0.5 - half) / half * view_mm;
        for xi in 0..size {
            let x = (xi as f64 + 0.5 - half) / half * view_mm;
            let r = x.hypot(y);
            if r < r_in || r >= r_out {
                continue;
            }
            let idx = yi * size + xi;
            active[idx] = true;
            let az = (y.atan2(x) / TAU).rem_euclid(1.0);
            let ri = (((r - r_in) / (r_out - r_in) * nr as f64) as usize).min(nr - 1);
            let ti = ((az * nt as f64) as usize).min(nt - 1);
            if let Some(bm) = &bin_opt {
                let v = if bm.get_bit(ri, ti) { 1.0 } else { 0.0 };
                rgb[idx] = [v, v, v];
            } else if mono {
                let mut c = polar[ri * nt + ti];
                if invert {
                    c = [1.0 - c[0], 1.0 - c[1], 1.0 - c[2]];
                }
                let lin = optics::srgb_to_linear(c);
                let yl = (lin[0] * optics::M_RGB2XYZ[1][0]
                    + lin[1] * optics::M_RGB2XYZ[1][1]
                    + lin[2] * optics::M_RGB2XYZ[1][2])
                    .clamp(0.0, 1.0);
                let g = optics::linear_to_srgb_scalar(yl);
                rgb[idx] = [g, g, g];
            } else {
                rgb[idx] = polar[ri * nt + ti];
            }
        }
    }
    let covered = active.clone();
    Ok((rgb, active, covered))
}

fn base_disc_canvas(
    size: usize,
    view_mm: f64,
    data_ring_mm: Option<(f64, f64)>,
    meta_ring_mm: Option<(f64, f64)>,
) -> Vec<[f64; 3]> {
    let half = size as f64 * 0.5;
    let mut canvas = vec![BG_OUTER; size * size];
    for yi in 0..size {
        let y = (yi as f64 + 0.5 - half) / half * view_mm;
        for xi in 0..size {
            let x = (xi as f64 + 0.5 - half) / half * view_mm;
            let r = x.hypot(y);
            let idx = yi * size + xi;
            if r < 7.5 {
                canvas[idx] = BG_HOLE;
            } else {
                let mut col = if r <= 60.0 { BG_DISC } else { BG_OUTER };
                for ring in [data_ring_mm, meta_ring_mm].into_iter().flatten() {
                    if ring.1 > ring.0 && r >= ring.0 && r < ring.1 {
                        col = BG_DATA;
                    }
                }
                canvas[idx] = col;
            }
        }
    }
    canvas
}

#[allow(clippy::too_many_arguments)]
pub fn evaluate_disc(
    size: usize,
    target_rgb: &[[f64; 3]],
    active: &[bool],
    covered: &[bool],
    mixer: &PaletteMixer,
    palette: &[Pattern],
    k: f64,
    cb_nm: f64,
    light: &str,
    phase: &PhaseModel,
    view_deg: f64,
    view_mm: f64,
    data_ring_mm: Option<(f64, f64)>,
    meta_ring_mm: Option<(f64, f64)>,
) -> Result<EvalResult, String> {
    let mut target_img = base_disc_canvas(size, view_mm, data_ring_mm, meta_ring_mm);
    let mut predict_img = target_img.clone();
    let mut gamut_img = target_img.clone();
    let mut view_img = target_img.clone();

    let is_mono = mixer.is_mono();
    let n_prim = mixer.n_primaries();
    let n_active = active.iter().filter(|&&b| b).count();
    if n_active == 0 {
        return Ok(EvalResult {
            target: target_img,
            predict: predict_img,
            gamut: gamut_img,
            view: view_img,
            stats: PreviewStats {
                active_pixels: 0,
                uncovered_pct: 0.0,
                out_of_gamut_pct: 0.0,
                max_gamut_clip_srgb: 0.0,
                mean_abs_err_srgb: 0.0,
                p95_abs_err_srgb: 0.0,
                mean_area_fractions: if is_mono { vec![0.0, 1.0] } else { vec![0.0, 0.0, 0.0, 1.0] },
            },
        });
    }

    // Build tangential dispersion LUT across cos_d in [0, 1]
    let block_jitter = phase.block_jitter;
    let block_group = phase.block_group.max(1);
    let amp_all = (if block_jitter > 0.0 { 0.594 } else { 0.598 }) * DESIGNED_FRACTION;
    let f_grid: Vec<f64> = if block_jitter > 0.0 {
        (0..1024).map(|i| 0.02 + (0.45 - 0.02) * i as f64 / 1023.0).collect()
    } else {
        Vec::new()
    };
    let mut p_lut = vec![vec![[0.0; 3]; n_prim]; 256];
    let mut dark_lut = vec![[0.0; 3]; 256];
    let (mixer_p, mixer_dark, a_inv) = match mixer {
        PaletteMixer::Rgb(m) => (vec![m.p[0], m.p[1], m.p[2]], m.dark, m.a_inv),
        PaletteMixer::Mono(m) => (vec![m.p], m.dark, optics::mat3_inv(&m.a)),
    };
    for kp in 0..n_prim {
        let pat = &palette[kp];
        let mut raw_lut = [[0.0; 3]; 256];
        if block_jitter > 0.0 {
            let l_cell = (WOBBLE_CBS as u32 * block_group) as f64;
            let mut p_line: Vec<f64> = f_grid
                .iter()
                .map(|&fi| {
                    let s = optics::sinc((fi - 1.0 / pat.period_cb) * l_cell);
                    s * s
                })
                .collect();
            let sum: f64 = p_line.iter().sum::<f64>().max(1e-30);
            let scale = (2.0 * amp_all * amp_all) / sum;
            for v in &mut p_line {
                *v *= scale;
            }
            for i in 0..256 {
                let k_eff = k * (i as f64 / 255.0);
                if k_eff <= 0.0 {
                    continue;
                }
                let mut acc = [0.0; 3];
                for (&fi, &pi) in f_grid.iter().zip(p_line.iter()) {
                    let lam = k_eff * cb_nm / fi;
                    if (380.0..=780.0).contains(&lam) {
                        let w = pi * optics::zoh(fi) * lam * optics::illuminant(lam, light)?;
                        let c = optics::cmf(lam);
                        acc[0] += c[0] * w;
                        acc[1] += c[1] * w;
                        acc[2] += c[2] * w;
                    }
                }
                raw_lut[i] = acc;
            }
        } else {
            for i in 0..256 {
                let k_eff = k * (i as f64 / 255.0);
                let lam = k_eff * cb_nm * pat.period_cb;
                if (380.0..=780.0).contains(&lam) {
                    raw_lut[i] = optics::line_xyz(pat.period_cb, amp_all, k_eff, cb_nm, light)?;
                }
            }
        }
        let ref_y = raw_lut[255][1];
        for i in 0..256 {
            let c = i as f64 / 255.0;
            if ref_y > 1e-18 {
                let sc = mixer_p[kp][1] / ref_y;
                p_lut[i][kp] = [raw_lut[i][0] * sc, raw_lut[i][1] * sc, raw_lut[i][2] * sc];
            } else {
                let c2 = c * c;
                p_lut[i][kp] = [mixer_p[kp][0] * c2, mixer_p[kp][1] * c2, mixer_p[kp][2] * c2];
            }
        }
    }
    for i in 0..256 {
        let c = i as f64 / 255.0;
        let c2 = c * c;
        dark_lut[i] = [mixer_dark[0] * c2, mixer_dark[1] * c2, mixer_dark[2] * c2];
    }
    let m_xyz2rgb = optics::m_xyz2rgb();
    let disp_scale = match mixer {
        PaletteMixer::Rgb(m) => 1.0 / m.scale,
        PaletteMixer::Mono(m) => {
            let ref_rgb = optics::mat3_mul_vec(&m_xyz2rgb, optics::mat3_mul_vec(&a_inv, m.p));
            let mx = ref_rgb[0].max(ref_rgb[1]).max(ref_rgb[2]).max(1e-18);
            1.0 / mx
        }
    };

    let half = size as f64 * 0.5;
    let view_rad = view_deg.to_radians();
    let gamma = mixer.gamma();

    let mut errs = Vec::with_capacity(n_active * 3);
    let mut area_sum = vec![0.0f64; n_prim + 1];
    let mut uncovered = 0usize;
    let mut covered_cnt = 0usize;
    let mut oog_cnt = 0usize;
    let mut max_clip = 0.0f64;

    for yi in 0..size {
        let y = (yi as f64 + 0.5 - half) / half * view_mm;
        for xi in 0..size {
            let idx = yi * size + xi;
            if !active[idx] {
                continue;
            }
            let x = (xi as f64 + 0.5 - half) / half * view_mm;
            let az = (y.atan2(x) / TAU).rem_euclid(1.0);
            let pts = target_rgb[idx];
            let is_cov = covered[idx];
            if is_cov {
                covered_cnt += 1;
            } else {
                uncovered += 1;
            }
            let lin = optics::srgb_to_linear(pts);
            let luma = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2];
            let frac = mixer.fractions_srgb(pts);
            for (i, &fv) in frac.iter().enumerate() {
                area_sum[i] += fv;
            }
            let pred = mixer.render_primaries(&frac[..n_prim]);
            let diag = match mixer {
                PaletteMixer::Mono(_) => {
                    if is_cov {
                        let g = optics::linear_to_srgb_scalar(luma * 0.85);
                        [g, g, g]
                    } else {
                        [0.55, 0.38, 0.10]
                    }
                }
                PaletteMixer::Rgb(m) => {
                    let raw_a = m.raw_scaled_srgb(pts);
                    let is_oog = is_cov
                        && (raw_a[0].min(raw_a[1]).min(raw_a[2]) < -1e-4
                            || raw_a[0] + raw_a[1] + raw_a[2] > 1.0 + 1e-4);
                    if !is_cov {
                        [0.55, 0.38, 0.10]
                    } else if is_oog {
                        let uncl = m.render_raw_scaled(raw_a);
                        let ce =
                            (pred[0] - uncl[0]).abs().max((pred[1] - uncl[1]).abs()).max((pred[2] - uncl[2]).abs());
                        oog_cnt += 1;
                        if ce > max_clip {
                            max_clip = ce;
                        }
                        let sev = (ce / 0.15).clamp(0.0, 1.0);
                        let base = optics::linear_to_srgb_scalar(luma * 0.35);
                        [base * (1.0 - sev) + sev, base * (1.0 - sev) + 0.15 * sev, base * (1.0 - sev) + 0.55 * sev]
                    } else {
                        let base = optics::linear_to_srgb_scalar(luma * 0.35);
                        [base, base, base]
                    }
                }
            };

            let cos_d = (TAU * az - view_rad).cos().abs().clamp(0.0, 1.0);
            let pos = cos_d * 255.0;
            let i0 = (pos as usize).min(254);
            let t = pos - i0 as f64;
            let d_px = [
                dark_lut[i0][0] * (1.0 - t) + dark_lut[i0 + 1][0] * t,
                dark_lut[i0][1] * (1.0 - t) + dark_lut[i0 + 1][1] * t,
                dark_lut[i0][2] * (1.0 - t) + dark_lut[i0 + 1][2] * t,
            ];
            let mut xyz = d_px;
            for kp in 0..n_prim {
                let a_k = frac[kp].powf(gamma);
                let p0 = p_lut[i0][kp];
                let p1 = p_lut[i0 + 1][kp];
                for c in 0..3 {
                    let pk = p0[c] * (1.0 - t) + p1[c] * t;
                    xyz[c] += a_k * (pk - d_px[c]);
                }
            }
            let lin_v = optics::mat3_mul_vec(&m_xyz2rgb, optics::mat3_mul_vec(&a_inv, xyz));
            let v_rgb = optics::linear_to_srgb([lin_v[0] * disp_scale, lin_v[1] * disp_scale, lin_v[2] * disp_scale]);

            target_img[idx] = pts;
            predict_img[idx] = pred;
            gamut_img[idx] = diag;
            view_img[idx] = v_rgb;
            for c in 0..3 {
                errs.push((pred[c] - pts[c]).abs());
            }
        }
    }

    let mean_err = errs.iter().sum::<f64>() / errs.len().max(1) as f64;
    errs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p95_idx = ((errs.len() as f64 * 0.95) as usize).min(errs.len().saturating_sub(1));
    let p95_err = errs.get(p95_idx).copied().unwrap_or(0.0);
    let mean_area_fractions = area_sum.into_iter().map(|s| s / n_active as f64).collect();

    Ok(EvalResult {
        target: target_img,
        predict: predict_img,
        gamut: gamut_img,
        view: view_img,
        stats: PreviewStats {
            active_pixels: n_active,
            uncovered_pct: uncovered as f64 / n_active as f64 * 100.0,
            out_of_gamut_pct: oog_cnt as f64 / covered_cnt.max(1) as f64 * 100.0,
            max_gamut_clip_srgb: max_clip,
            mean_abs_err_srgb: mean_err,
            p95_abs_err_srgb: p95_err,
            mean_area_fractions,
        },
    })
}

pub fn draw_overlays(size: usize, rgb: &[[f64; 3]], info: &LayoutInfo, view_mm: f64) -> Vec<[f64; 3]> {
    let mut canvas = Canvas::from_rgb_f64(size, size, rgb);
    let c = size as f32 * 0.5;
    let px_per_mm = (size as f64 * 0.5 / view_mm) as f32;
    let font_px = (size / 70).max(11) as f32;
    let stroke_bg = [15u8, 16, 20];

    canvas.stroke_circle(c, c, 7.5 * px_per_mm, [145, 145, 155], 1.0);
    canvas.stroke_circle(c, c, 60.0 * px_per_mm, [130, 130, 145], 1.0);

    for (r_mm, label) in [(info.r_first_mm, "LBA0"), (info.r_last_mm, "END")] {
        let rp = r_mm as f32 * px_per_mm;
        canvas.stroke_dashed_circle(c, c, rp, [90, 210, 235], 1.0, 6.0, 4.0);
        canvas.draw_text(
            c + rp * 0.707 + 3.0,
            c - rp * 0.707 - 12.0,
            &format!("{label} {r_mm:.1}"),
            font_px,
            [90, 210, 235],
            Some(stroke_bg),
            2,
            false,
        );
    }

    if (info.r_in_mm - info.r_first_mm).abs() > 0.05 {
        canvas.stroke_circle(c, c, info.r_in_mm as f32 * px_per_mm, [110, 255, 140], 1.0);
    }
    if (info.r_out_mm - info.r_last_mm).abs() > 0.05 {
        canvas.stroke_circle(c, c, info.r_out_mm as f32 * px_per_mm, [110, 255, 140], 1.0);
    }

    if let Some(hyb) = &info.hybrid {
        if hyb.data_r_out_mm > hyb.data_r_in_mm {
            canvas.stroke_circle(c, c, hyb.data_r_in_mm as f32 * px_per_mm, [110, 185, 255], 2.0);
            canvas.stroke_circle(c, c, hyb.data_r_out_mm as f32 * px_per_mm, [110, 185, 255], 2.0);
            if hyb.data_ring == "outer" && hyb.meta_r_out_mm > hyb.meta_r_in_mm {
                canvas.stroke_circle(c, c, hyb.meta_r_in_mm as f32 * px_per_mm, [110, 185, 255], 1.0);
            }
            let r_mid = 0.5 * (hyb.data_r_in_mm + hyb.data_r_out_mm) as f32 * px_per_mm;
            let lbl = format!("DATA {}", format_size(hyb.data_bytes));
            canvas.draw_text(c, c + r_mid, &lbl, font_px, [165, 215, 255], Some(stroke_bg), 2, true);
        }
    }

    for arc in &info.dark_arcs {
        let rp = arc.r_mm as f32 * px_per_mm;
        canvas.stroke_dashed_circle(c, c, rp, [245, 200, 75], 1.0, 3.0, 5.0);
        canvas.draw_text(
            c - rp * 0.707 + 3.0,
            c - rp * 0.707 - 12.0,
            &format!("{}c {:.2}", arc.k, arc.r_mm),
            font_px,
            [245, 200, 75],
            Some(stroke_bg),
            2,
            false,
        );
    }

    let mut r_outer_content = info.r_out_mm;
    if let Some(hyb) = &info.hybrid {
        if hyb.data_r_out_mm > hyb.data_r_in_mm {
            r_outer_content = r_outer_content.max(hyb.data_r_out_mm);
        }
    }
    let r_tick0 = (r_outer_content + 0.4).min(59.4) as f32 * px_per_mm;
    let r_tick1 = (r_outer_content + 2.2).min(59.8) as f32 * px_per_mm;
    let r_in_tick0 = 20.5 * px_per_mm;
    let r_in_tick1 = (info.r_in_mm - 0.5).min(23.2) as f32 * px_per_mm;
    let r_lbl = 15.5 * px_per_mm;
    let spokes = [
        (0.0f32, [240u8, 80, 80], "0\u{00b0}"),
        (90.0f32, [80u8, 220, 100], "90\u{00b0}"),
        (180.0f32, [90u8, 130, 255], "180\u{00b0}"),
        (270.0f32, [235u8, 235, 235], "270\u{00b0}"),
    ];
    for (deg, col, txt) in spokes {
        let rad = deg.to_radians();
        let (sa, ca) = rad.sin_cos();
        canvas.draw_line(c + r_tick0 * ca, c + r_tick0 * sa, c + r_tick1 * ca, c + r_tick1 * sa, col, 2.0);
        if r_in_tick1 > r_in_tick0 {
            canvas.draw_line(
                c + r_in_tick0 * ca,
                c + r_in_tick0 * sa,
                c + r_in_tick1 * ca,
                c + r_in_tick1 * sa,
                col,
                2.0,
            );
        }
        canvas.draw_text(c + r_lbl * ca, c + r_lbl * sa, txt, font_px, col, Some(stroke_bg), 2, true);
    }
    canvas.into_rgb_f64()
}

pub fn make_contact_sheet(
    size: usize,
    panels: [&[[f64; 3]]; 4],
    titles: [&str; 4],
    subtitle: &str,
) -> (usize, usize, Vec<[f64; 3]>) {
    let pad = (size / 48).max(12);
    let hdr = (size / 18).max(28);
    let ftr = if !subtitle.is_empty() { (size / 16).max(30) } else { pad };
    let sheet_w = 2 * size + 3 * pad;
    let sheet_h = 2 * (size + hdr) + 3 * pad + ftr;
    let mut canvas = Canvas::new(sheet_w as u32, sheet_h as u32, [24, 25, 29]);
    let tpx = (hdr / 2).max(13) as f32;
    let spx = (ftr / 2).saturating_sub(1).max(12) as f32;
    let positions = [(0usize, 0usize), (1, 0), (0, 1), (1, 1)];
    for (((col, row), panel), title) in positions.iter().zip(panels.iter()).zip(titles.iter()) {
        let x0 = pad + col * (size + pad);
        let y0 = pad + row * (size + hdr + pad);
        canvas.draw_text(
            x0 as f32 + 4.0,
            y0 as f32 + (hdr as f32 - tpx) * 0.5,
            title,
            tpx,
            [230, 234, 240],
            None,
            0,
            false,
        );
        canvas.paste_rgb_f64(x0, y0 + hdr, size, size, panel);
    }
    if !subtitle.is_empty() {
        canvas.draw_text(pad as f32 + 4.0, (sheet_h - ftr + 4) as f32, subtitle, spx, [175, 182, 195], None, 0, false);
    }
    (sheet_w, sheet_h, canvas.into_rgb_f64())
}
