//! Disc geometry, grating phase fields and the image (mixture) map.

use crate::consts::*;
use serde::{Deserialize, Serialize};
use std::sync::{Arc, OnceLock};

/// Single-layer 25 GB Blu-ray disc layout presets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Media {
    /// BD-R written sequentially without spare areas (PSN 0x100000, 381,856 clusters).
    BdR,
    /// BD-RE formatted with default spare areas: 4,096 inner + 8,192 outer clusters.
    BdRe,
}

impl Media {
    pub fn as_str(self) -> &'static str {
        match self {
            Media::BdR => "bd-r",
            Media::BdRe => "bd-re",
        }
    }
    pub fn lba0_psn(self) -> u32 {
        match self {
            Media::BdR => DATA_ZONE_FIRST_PSN,
            Media::BdRe => DATA_ZONE_FIRST_PSN + 4096 * 32,
        }
    }
    pub fn clusters(self) -> u64 {
        match self {
            Media::BdR => USER_CLUSTERS_25GB,
            Media::BdRe => USER_CLUSTERS_25GB - 4096 - 8192,
        }
    }
}

/// Data-zone cluster index of the cluster at `lba0_psn`.
pub fn zone_offset(lba0_psn: u32) -> Result<u64, String> {
    if lba0_psn < DATA_ZONE_FIRST_PSN {
        return Err("lba0_psn must be a cluster start at or after 0x100000".into());
    }
    let off = lba0_psn - DATA_ZONE_FIRST_PSN;
    if off % 32 != 0 {
        return Err("lba0_psn must be a cluster start at or after 0x100000".into());
    }
    Ok((off / 32) as u64)
}

#[derive(Clone, Debug, Serialize)]
pub struct DiscDescription {
    pub r_lba0_mm: f64,
    pub r_end_mm: f64,
    pub turns: f64,
    pub pitch_in_um: f64,
    pub pitch_out_um: f64,
}

/// The spiral.  `rayink/geometry.py` implements the same model (see its docstring).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Geometry {
    /// radius (mm) of the channel bit that starts the RUB of cluster 0 of the data zone
    pub r0_mm: f64,
    /// radial pitch; with a profile: the pitch at radius `poly_r_in_mm`
    pub track_pitch_um: f64,
    /// channel bit length in nm (74.5 for 25 GB)
    pub cb_nm: f64,
    /// azimuth (in turns) of that first channel bit
    #[serde(default)]
    pub theta0_turns: f64,
    /// optional pitch profile: pitch(r) = track_pitch_um * (1 + c1 u + c2 u^2 + c3 u^3),
    /// u = (r - poly_r_in_mm) / (poly_r_out_mm - poly_r_in_mm)
    #[serde(default)]
    pub pitch_poly: Option<[f64; 3]>,
    #[serde(default)]
    pub poly_r_in_mm: f64,
    #[serde(default)]
    pub poly_r_out_mm: f64,
    #[serde(skip)]
    table: OnceLock<Arc<SpiralTable>>,
}

/// arc length and turns from r0 to the nodes r0 + j * TABLE_STEP_MM
#[derive(Debug)]
struct SpiralTable {
    s: Vec<f64>,
    t: Vec<f64>,
}

const TABLE_STEP_MM: f64 = 0.02;
const TABLE_END_MM: f64 = 60.5;
const GL_X: [f64; 8] = [
    -0.9602898564975363,
    -0.7966664774136267,
    -0.5255324099163290,
    -0.1834346424956498,
    0.1834346424956498,
    0.5255324099163290,
    0.7966664774136267,
    0.9602898564975363,
];
const GL_W: [f64; 8] = [
    0.1012285362903763,
    0.2223810344533745,
    0.3137066458778873,
    0.3626837833783620,
    0.3626837833783620,
    0.3137066458778873,
    0.2223810344533745,
    0.1012285362903763,
];

impl Geometry {
    fn profile(&self) -> Option<[f64; 3]> {
        self.pitch_poly.filter(|c| c.iter().any(|&v| v != 0.0))
    }
    /// radial pitch (mm) at radius r
    pub fn pitch_mm(&self, r: f64) -> f64 {
        let p0 = self.track_pitch_um * 1e-3;
        match self.profile() {
            None => p0,
            Some([c1, c2, c3]) => {
                let u = (r - self.poly_r_in_mm) / (self.poly_r_out_mm - self.poly_r_in_mm);
                p0 * (1.0 + u * (c1 + u * (c2 + u * c3)))
            }
        }
    }
    /// (arc length, turns) between two radii; thin spiral: ds = 2 pi r dr / pitch
    fn integrate(&self, lo: f64, hi: f64) -> (f64, f64) {
        let (mid, half) = ((lo + hi) / 2.0, (hi - lo) / 2.0);
        let (mut s, mut t) = (0.0, 0.0);
        for k in 0..8 {
            let r = mid + half * GL_X[k];
            let inv = 1.0 / self.pitch_mm(r);
            s += GL_W[k] * r * inv;
            t += GL_W[k] * inv;
        }
        (std::f64::consts::TAU * s * half, t * half)
    }
    fn table(&self) -> &SpiralTable {
        self.table.get_or_init(|| {
            let n = ((TABLE_END_MM - self.r0_mm) / TABLE_STEP_MM).ceil() as usize;
            let (mut s, mut t) = (vec![0.0; n + 1], vec![0.0; n + 1]);
            for j in 0..n {
                let (ds, dt) = self.integrate(self.node(j), self.node(j + 1));
                s[j + 1] = s[j] + ds;
                t[j + 1] = t[j] + dt;
            }
            Arc::new(SpiralTable { s, t })
        })
    }
    #[inline]
    fn node(&self, j: usize) -> f64 {
        self.r0_mm + TABLE_STEP_MM * j as f64
    }
    /// radius (mm) of channel bit x
    #[inline]
    pub fn radius_mm(&self, x: f64) -> f64 {
        if self.profile().is_none() {
            return self.r0_mm + self.track_pitch_um * 1e-3 * self.turns(x);
        }
        let tb = self.table();
        let s = x * self.cb_nm * 1e-6;
        let j = tb.s.partition_point(|&v| v <= s).clamp(1, tb.s.len() - 1) - 1;
        let rj = self.node(j);
        let target = s - tb.s[j];
        let mut d = target * self.pitch_mm(rj) / (std::f64::consts::TAU * rj);
        for _ in 0..4 {
            let f = self.integrate(rj, rj + d).0;
            d -= (f - target) * self.pitch_mm(rj + d) / (std::f64::consts::TAU * (rj + d));
        }
        rj + d
    }
    /// cumulative turns of the spiral at channel bit x (may be fractional)
    #[inline]
    pub fn turns(&self, x: f64) -> f64 {
        if self.profile().is_some() {
            return self.turns_of_radius(self.radius_mm(x));
        }
        let p = self.track_pitch_um * 1e-3;
        let s = x * self.cb_nm * 1e-6;
        // (sqrt(r0^2 + p s / pi) - r0) / p, written to avoid cancellation
        let d = p * s / std::f64::consts::PI;
        d / (p * ((self.r0_mm * self.r0_mm + d).sqrt() + self.r0_mm))
    }
    /// radius (mm) after `tau` turns
    pub fn radius_of_turns(&self, tau: f64) -> f64 {
        if self.profile().is_none() {
            return self.r0_mm + self.track_pitch_um * 1e-3 * tau;
        }
        let tb = self.table();
        let j = tb.t.partition_point(|&v| v <= tau).clamp(1, tb.t.len() - 1) - 1;
        let rj = self.node(j);
        let target = tau - tb.t[j];
        let mut d = target * self.pitch_mm(rj);
        for _ in 0..4 {
            d -= (self.integrate(rj, rj + d).1 - target) * self.pitch_mm(rj + d);
        }
        rj + d
    }
    /// channel bit index after `tau` turns (inverse of `turns`)
    pub fn x_of_turns(&self, tau: f64) -> f64 {
        let a = self.cb_nm * 1e-6;
        if self.profile().is_none() {
            return std::f64::consts::PI * tau * (2.0 * self.r0_mm + self.track_pitch_um * 1e-3 * tau) / a;
        }
        let r = self.radius_of_turns(tau);
        let tb = self.table();
        let j = (((r - self.r0_mm) / TABLE_STEP_MM).max(0.0) as usize).min(tb.s.len() - 2);
        (tb.s[j] + self.integrate(self.node(j), r).0) / a
    }
    /// channel bit index of the first bit of frame `f` of data-zone cluster `n`
    #[inline]
    pub fn frame_x(&self, n: u64, f: usize) -> f64 {
        (n as f64) * RUB_CBS as f64 + RUN_IN_CBS as f64 + (f * FRAME_CBS) as f64
    }
    /// Nominal 25 GB single-layer BD-R geometry (r0 = 24 mm, pitch = 0.32 um, cb = 74.5 nm).
    pub fn nominal() -> Self {
        Geometry {
            r0_mm: DATA_ZONE_R0_MM,
            track_pitch_um: TRACK_PITCH_NM / 1000.0,
            cb_nm: CHANNEL_BIT_NM,
            theta0_turns: 0.0,
            pitch_poly: None,
            poly_r_in_mm: 0.0,
            poly_r_out_mm: 0.0,
            table: OnceLock::new(),
        }
    }
    /// Cumulative turns of the spiral at radius `r` (mm).
    pub fn turns_of_radius(&self, r: f64) -> f64 {
        if self.profile().is_none() {
            return (r - self.r0_mm) / (self.track_pitch_um * 1e-3);
        }
        let tb = self.table();
        let j = (((r - self.r0_mm) / TABLE_STEP_MM).max(0.0) as usize).min(tb.t.len() - 2);
        tb.t[j] + self.integrate(self.node(j), r).1
    }
    /// Channel bit index at radius `r` (mm).
    pub fn x_of_radius(&self, r: f64) -> f64 {
        let a = self.cb_nm * 1e-6;
        if self.profile().is_none() {
            return std::f64::consts::PI * (r * r - self.r0_mm * self.r0_mm) / (self.track_pitch_um * 1e-3 * a);
        }
        let tb = self.table();
        let j = (((r - self.r0_mm) / TABLE_STEP_MM).max(0.0) as usize).min(tb.s.len() - 2);
        (tb.s[j] + self.integrate(self.node(j), r).0) / a
    }
    /// Radius (mm) at the start of the RUB of data-zone cluster `zone_cluster` (may be fractional).
    #[inline]
    pub fn radius_of_cluster(&self, zone_cluster: f64) -> f64 {
        self.radius_mm(zone_cluster * RUB_CBS as f64)
    }
    /// Data-zone cluster (fractional) whose RUB starts at radius `r_mm`.
    #[inline]
    pub fn cluster_of_radius(&self, r_mm: f64) -> f64 {
        self.x_of_radius(r_mm) / RUB_CBS as f64
    }
    /// Geometry from a DiscImageStudio-style preset (`inner_mm`, `outer_mm`, `sectors`, optional cubic `coeffs`).
    pub fn from_inner_outer(
        inner_mm: f64,
        outer_mm: f64,
        sectors: u64,
        coeffs: [f64; 3],
        lba0_psn: u32,
        cb_nm: f64,
        theta0_turns: f64,
    ) -> Result<Self, String> {
        if !(outer_mm > inner_mm && inner_mm > 0.0) {
            return Err("need outer radius > inner radius > 0".into());
        }
        let length = (sectors as f64 / 32.0) * RUB_CBS as f64 * cb_nm * 1e-6;
        let has_poly = coeffs.iter().any(|&v| v != 0.0);
        let mut g = Geometry {
            r0_mm: inner_mm,
            track_pitch_um: 1.0,
            cb_nm,
            theta0_turns,
            pitch_poly: if has_poly { Some(coeffs) } else { None },
            poly_r_in_mm: if has_poly { inner_mm } else { 0.0 },
            poly_r_out_mm: if has_poly { outer_mm } else { 0.0 },
            table: OnceLock::new(),
        };
        for i in 0..=1000 {
            let r = inner_mm + (outer_mm - inner_mm) * (i as f64 / 1000.0);
            if g.pitch_mm(r) <= 0.0 {
                return Err("pitch profile is not positive between the two radii".into());
            }
        }
        let unit = g.x_of_radius(outer_mm) * (cb_nm * 1e-6);
        g.track_pitch_um = unit / length;
        g.table = OnceLock::new();
        let off = zone_offset(lba0_psn)?;
        if off > 0 {
            let g_back = Geometry {
                r0_mm: inner_mm - 2.0,
                track_pitch_um: g.track_pitch_um,
                cb_nm,
                theta0_turns,
                pitch_poly: g.pitch_poly,
                poly_r_in_mm: g.poly_r_in_mm,
                poly_r_out_mm: g.poly_r_out_mm,
                table: OnceLock::new(),
            };
            let x_in = g_back.x_of_radius(inner_mm);
            g.r0_mm = g_back.radius_mm(x_in - (off * RUB_CBS as u64) as f64);
            g.table = OnceLock::new();
        }
        Ok(g)
    }
    /// Key radii, turn count, and pitches for log output.
    pub fn describe(&self, lba0_psn: u32, clusters: u64) -> Result<DiscDescription, String> {
        let off = zone_offset(lba0_psn)?;
        let r_a = self.radius_of_cluster(off as f64);
        let r_b = self.radius_of_cluster((off + clusters) as f64);
        let turns = self.turns(((off + clusters) as f64) * RUB_CBS as f64) - self.turns((off as f64) * RUB_CBS as f64);
        Ok(DiscDescription {
            r_lba0_mm: r_a,
            r_end_mm: r_b,
            turns,
            pitch_in_um: self.pitch_mm(r_a) * 1e3,
            pitch_out_um: self.pitch_mm(r_b) * 1e3,
        })
    }
}

/// How far (in turns) content placed at `r_mm` under `model` rotates on a disc with geometry `true_geo`.
pub fn twist(model: &Geometry, true_geo: &Geometry, r_mm: &[f64]) -> Vec<f64> {
    r_mm.iter()
        .map(|&r| {
            let x = model.x_of_radius(r);
            (true_geo.turns(x) + true_geo.theta0_turns) - (model.turns(x) + model.theta0_turns)
        })
        .collect()
}

/// Solve a small symmetric positive-definite linear system `A x = b` (n <= 3) via Gaussian elimination with pivoting.
fn solve_linear(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Result<Vec<f64>, String> {
    let n = b.len();
    for i in 0..n {
        let mut piv = i;
        let mut best = a[i][i].abs();
        for r in (i + 1)..n {
            let v = a[r][i].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if best < 1e-30 {
            return Err("singular Jacobian in fit_twist".into());
        }
        if piv != i {
            a.swap(i, piv);
            b.swap(i, piv);
        }
        let diag = a[i][i];
        for r in (i + 1)..n {
            let f = a[r][i] / diag;
            a[r][i] = 0.0;
            for c in (i + 1)..n {
                a[r][c] -= f * a[i][c];
            }
            b[r] -= f * b[i];
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for c in (i + 1)..n {
            s -= a[i][c] * x[c];
        }
        x[i] = s / a[i][i];
    }
    Ok(x)
}

/// Fit `(inner_mm, outer_mm, coeffs, residuals_deg)` from index-ring spoke angle measurements.
#[allow(clippy::too_many_arguments)]
pub fn fit_twist(
    inner_mm: f64,
    outer_mm: f64,
    sectors: u64,
    radii_mm: &[f64],
    angles_deg: &[f64],
    coeffs: [f64; 3],
    lba0_psn: u32,
    cb_nm: f64,
    fit_linear: bool,
) -> Result<(f64, f64, [f64; 3], Vec<f64>), String> {
    if radii_mm.len() != angles_deg.len() {
        return Err("radii_mm and angles_deg must have the same length".into());
    }
    let npar = if fit_linear { 3 } else { 2 };
    if radii_mm.len() < npar + 1 {
        return Err(format!("need at least {} rings", npar + 1));
    }
    let m = radii_mm.len() - 1;
    let meas0 = angles_deg[0] / 360.0;
    let meas: Vec<f64> = angles_deg.iter().map(|&a| a / 360.0 - meas0).collect();
    let model = Geometry::from_inner_outer(inner_mm, outer_mm, sectors, coeffs, lba0_psn, cb_nm, 0.0)?;
    let x: Vec<f64> = radii_mm.iter().map(|&r| model.x_of_radius(r)).collect();
    let base_turns: Vec<f64> = x.iter().map(|&xi| model.turns(xi)).collect();

    let predicted = |p: &[f64]| -> Result<Vec<f64>, String> {
        let c = [coeffs[0] + if fit_linear { p[2] } else { 0.0 }, coeffs[1], coeffs[2]];
        let g = Geometry::from_inner_outer(inner_mm + p[0], outer_mm + p[1], sectors, c, lba0_psn, cb_nm, 0.0)?;
        let t: Vec<f64> = x.iter().zip(base_turns.iter()).map(|(&xi, &bt)| g.turns(xi) - bt).collect();
        let t0 = t[0];
        Ok(t.into_iter().map(|v| v - t0).collect())
    };

    let scale = [1e-6, 1e-6, 1e-7];
    let mut p = vec![0.0; npar];
    for _ in 0..30 {
        let pred = predicted(&p)?;
        let res: Vec<f64> = pred.iter().zip(meas.iter()).map(|(&pr, &me)| pr - me).collect();
        // jac[row][col] for rows 1..=m, cols 0..npar
        let mut jac = vec![vec![0.0; npar]; m];
        for k in 0..npar {
            let mut pk = p.clone();
            pk[k] += scale[k];
            let prk = predicted(&pk)?;
            for r in 0..m {
                jac[r][k] = (prk[r + 1] - pred[r + 1]) / scale[k];
            }
        }
        // Normal equations (J^T J) step = -J^T res
        let mut ata = vec![vec![0.0; npar]; npar];
        let mut atb = vec![0.0; npar];
        for i in 0..npar {
            for r in 0..m {
                atb[i] -= jac[r][i] * res[r + 1];
                for j in 0..npar {
                    ata[i][j] += jac[r][i] * jac[r][j];
                }
            }
        }
        let step = solve_linear(ata, atb)?;
        let mut max_step = 0.0f64;
        for k in 0..npar {
            p[k] += step[k];
            max_step = max_step.max(step[k].abs());
        }
        if max_step < 1e-12 {
            break;
        }
    }
    let pred = predicted(&p)?;
    let res_deg: Vec<f64> = pred.iter().zip(meas.iter()).map(|(&pr, &me)| (pr - me) * 360.0).collect();
    let c = [coeffs[0] + if fit_linear { p[2] } else { 0.0 }, coeffs[1], coeffs[2]];
    Ok((inner_mm + p[0], outer_mm + p[1], c, res_deg))
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Pattern {
    pub name: String,
    /// nominal grating period in channel bits
    pub period_cb: f64,
    /// no phase diversity along the track for this pattern (frame_jitter / block_jitter):
    /// used for the dark pattern, whose line must stay narrow and out of the visible band
    #[serde(default)]
    pub plain: bool,
}

fn d_zone_um() -> f64 {
    50.0
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PhaseModel {
    /// radial width (um) of the zones inside which the number of grating lines
    /// per revolution is constant (lines are exactly radial inside a zone)
    #[serde(default = "d_zone_um")]
    pub zone_um: f64,
    /// "aligned" (default): an integer number of lines per revolution inside every zone, i.e. the
    /// lines of neighbouring tracks coincide -- if the geometry given to the generator is exact.
    /// "free": the grating simply runs on along the spiral with exactly `period_cb` channel bits
    /// per line.  No geometry is involved; the phase step from one track to the next is whatever
    /// the real circumference makes it and grows by 2*pi*pitch/Lambda cycles per track.
    /// "track": exactly `period_cb` channel bits per line as well, but the phase restarts at
    /// azimuth 0 of every revolution.  The step between neighbouring tracks then grows only by
    /// `chirp` cycles per track (plus 2*pi*pitch/Lambda times the relative error of pitch/cb).
    #[serde(default)]
    pub mode: String,
    /// per-track pseudo-random phase offset of this amplitude in cycles
    /// (1.0 = fully random radial phase: a radial diffuser, but one that speckles)
    #[serde(default)]
    pub track_jitter: f64,
    /// extra phase step between neighbouring tracks that grows by this many cycles per track
    /// (a designed quadratic sequence on top of `mode`)
    #[serde(default)]
    pub chirp: f64,
    /// pseudo-random phase offset per frame of this amplitude in cycles (phase diversity along
    /// the track; widens the spectral line to about period/frame length)
    #[serde(default)]
    pub frame_jitter: f64,
    /// pseudo-random phase offset of this amplitude (cycles) per group of `block_group` DC blocks
    /// (one DC block = 69 channel bits = 5.1 um).  Fine-grained phase diversity along the track:
    /// the speckle of a small light source then averages out over the widened spectral line
    /// (relative width about period / (69 * block_group)).
    #[serde(default)]
    pub block_jitter: f64,
    #[serde(default)]
    pub block_group: u32,
    /// If > 0, snap each `block_group` start phase to `block_phi_bins` discrete grid points
    /// in [0, 1) while preserving exact linear phase advance within the group.
    #[serde(default)]
    pub block_phi_bins: u32,
    #[serde(default)]
    pub seed: u64,
}

impl Default for PhaseModel {
    fn default() -> Self {
        Self {
            zone_um: d_zone_um(),
            mode: String::new(),
            track_jitter: 0.0,
            chirp: 0.0,
            frame_jitter: 0.0,
            block_jitter: 0.0,
            block_group: 0,
            block_phi_bins: 0,
            seed: 0,
        }
    }
}

#[inline]
fn hash64(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51afd7ed558ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ceb9fe1a85ec53);
    x ^ (x >> 33)
}

#[inline]
fn unit(h: u64) -> f64 {
    (h >> 11) as f64 / (1u64 << 53) as f64
}

/// Linearised target of one frame for pattern `pat`:
/// phase(n) = phase0 + dphase * n  [cycles], n = channel bit inside the frame.
/// `x0` = index of the frame's first channel bit, counted from the start of the data zone.
pub fn frame_phase(g: &Geometry, pm: &PhaseModel, pat: &Pattern, x0: f64) -> (f64, f64) {
    let nc = (FRAME_CBS / 2) as f64;
    let xc = x0 + nc + 0.5;
    let t = g.turns(xc);
    let tau = t + g.theta0_turns;
    let (mut u, dphase) = if pm.mode == "free" {
        ((xc / pat.period_cb).fract(), 1.0 / pat.period_cb)
    } else if pm.mode == "track" {
        let start = g.x_of_turns((tau.floor() - g.theta0_turns).max(0.0));
        (((xc - start) / pat.period_cb).fract(), 1.0 / pat.period_cb)
    } else {
        let r = g.radius_mm(xc);
        let w = pm.zone_um * 1e-3;
        let z = (r / w).floor();
        let rz = (z + 0.5) * w;
        let lambda_mm = pat.period_cb * g.cb_nm * 1e-6;
        let n_lines = (std::f64::consts::TAU * rz / lambda_mm).round();
        (n_lines * tau.fract(), n_lines * g.cb_nm * 1e-6 / (std::f64::consts::TAU * r))
    };
    let track = tau.floor().max(0.0) as u64;
    if pm.track_jitter > 0.0 {
        u += pm.track_jitter * unit(hash64(track ^ pm.seed.wrapping_mul(0x9E3779B97F4A7C15)));
    }
    if pm.chirp != 0.0 {
        let n = track as f64;
        u += (0.5 * pm.chirp * n * n).fract();
    }
    if pm.frame_jitter > 0.0 && !pat.plain {
        u += pm.frame_jitter * unit(hash64((x0 as u64) ^ pm.seed.wrapping_mul(0xD6E8FEB86659FD93)));
    }
    ((u - dphase * nc).rem_euclid(1.0), dphase)
}

/// Phase offsets (cycles) of the 28 DC blocks of the frame starting at channel bit `x0`.
pub fn block_offsets(pm: &PhaseModel, pat: &Pattern, x0: f64) -> [f32; DC_PER_FRAME] {
    let mut off = [0f32; DC_PER_FRAME];
    if pm.block_jitter > 0.0 && !pat.plain {
        let group = pm.block_group.max(1) as usize;
        let key = (x0 as u64).wrapping_mul(0x9E3779B97F4A7C15) ^ pm.seed.wrapping_mul(0xC2B2AE3D27D4EB4F);
        for (j, o) in off.iter_mut().enumerate() {
            *o = (pm.block_jitter * unit(hash64(key ^ ((j / group) as u64 + 1).wrapping_mul(0xFF51AFD7ED558CCD))))
                as f32;
        }
    }
    off
}

/// Exact per-block starting phases (cycles) for a uniform-pattern frame starting at `x0`.
/// When `pm.block_phi_bins > 0` and phase diversity is active for `pat`, each `block_group`
/// snaps its starting block phase to one of `block_phi_bins` uniform grid points while
/// preserving exact linear advance `dp * 69` across blocks inside the group.
pub fn frame_block_phases(pm: &PhaseModel, pat: &Pattern, x0: f64, p0: f64, dp: f64) -> [f64; DC_PER_FRAME] {
    let mut phb = [0.0f64; DC_PER_FRAME];
    if pm.block_phi_bins > 0 && pm.block_jitter > 0.0 && !pat.plain {
        let group = pm.block_group.max(1) as usize;
        let key = (x0 as u64).wrapping_mul(0x9E3779B97F4A7C15) ^ pm.seed.wrapping_mul(0xC2B2AE3D27D4EB4F);
        let nbins = pm.block_phi_bins as u64;
        let mut j0 = 0usize;
        while j0 < DC_PER_FRAME {
            let j1 = (j0 + group).min(DC_PER_FRAME);
            let g = (j0 / group) as u64;
            let bin = hash64(key ^ (g + 1).wrapping_mul(0xFF51AFD7ED558CCD)) % nbins;
            let base = bin as f64 / nbins as f64;
            for j in j0..j1 {
                phb[j] = base + dp * ((j - j0) * BLOCK_CBS) as f64;
            }
            j0 = j1;
        }
    } else {
        let boff = block_offsets(pm, pat, x0);
        for j in 0..DC_PER_FRAME {
            phb[j] = p0 + dp * (j * BLOCK_CBS) as f64 + boff[j] as f64;
        }
    }
    phb
}

/// Spatial layout of a mixture map.
pub enum MapLayout {
    Polar { nr: usize, nt: usize, repeat: u32 },
    PolarBit { nr: usize, nt: usize, repeat: u32 },
    Cartesian { w: usize, h: usize, r_fit: f64, mirror: bool, rotate_turns: f64 },
    CartesianU8 { w: usize, h: usize, r_fit: f64, mirror: bool, rotate_turns: f64 },
    CartesianBit { w: usize, h: usize, r_fit: f64, mirror: bool, rotate_turns: f64 },
}

/// Mixture map: weights (u8) of every palette entry on a polar or Cartesian grid.
pub struct MixMap {
    pub layout: MapLayout,
    pub k: usize,
    pub r_in: f64,
    pub r_out: f64,
    pub data: Vec<u8>,
    /// pattern used outside the map / where all weights are zero
    pub fallback: usize,
}

impl MixMap {
    /// Choose the pattern of a frame/block centred at (r mm, azimuth turns) on track `track`.
    ///
    /// `stripe_tracks` > 0: every radial cell of that many tracks is split into
    /// contiguous sub-stripes (keeps each colour coherent across neighbouring tracks).
    ///   * `gate_cells` == 0: stripe widths are proportional to all mixture weights,
    ///     including the dark pattern (last palette entry).
    ///   * `gate_cells` > 0 (azimuthal cells per turn): the stripes share the cell among
    ///     the chromatic patterns only, and brightness is produced by switching whole
    ///     (radial cell x azimuth cell) blocks to the dark pattern.  Stripes then stay
    ///     wide for dark tones, so their radial diffraction lobe stays narrow.
    /// `stripe_tracks` == 0: low-discrepancy dither over (track, angular cell).
    pub fn choose(&self, r: f64, az: f64, track: u64, cell: u64, stripe_tracks: u64, gate_cells: u64) -> usize {
        if r < self.r_in || r >= self.r_out {
            return self.fallback;
        }
        debug_assert!(self.k <= 16);
        let mut wbuf = [0.0f64; 16];
        match self.layout {
            MapLayout::Polar { nr, nt, repeat } => {
                let ri = ((((r - self.r_in) / (self.r_out - self.r_in)) * nr as f64) as usize).min(nr - 1);
                let az_w = if repeat > 1 { (az.rem_euclid(1.0) * repeat as f64).fract() } else { az.rem_euclid(1.0) };
                let ti = (az_w * nt as f64) as usize % nt;
                let slice = &self.data[(ri * nt + ti) * self.k..][..self.k];
                for i in 0..self.k {
                    wbuf[i] = slice[i] as f64;
                }
            }
            MapLayout::PolarBit { nr, nt, repeat } => {
                let ri = ((((r - self.r_in) / (self.r_out - self.r_in)) * nr as f64) as usize).min(nr - 1);
                let az_w = if repeat > 1 { (az.rem_euclid(1.0) * repeat as f64).fract() } else { az.rem_euclid(1.0) };
                let ti = (az_w * nt as f64) as usize % nt;
                let idx = ri * nt + ti;
                let bit = (self.data[idx >> 3] >> (7 - (idx & 7))) & 1;
                return if bit != 0 { 0 } else { 1 };
            }
            MapLayout::CartesianBit { w, h, r_fit, mirror, rotate_turns } => {
                if w == 0 || h == 0 || r_fit <= 0.0 {
                    return self.fallback;
                }
                let scale = (w.min(h) as f64) * 0.5 / r_fit;
                let ang = std::f64::consts::TAU * (az + rotate_turns);
                let (sin_a, cos_a) = ang.sin_cos();
                let x = r * cos_a * if mirror { -1.0 } else { 1.0 };
                let y = r * sin_a;
                let px = (w as f64 * 0.5 + x * scale).floor() as isize;
                let py = (h as f64 * 0.5 + y * scale).floor() as isize;
                if px < 0 || py < 0 || px >= w as isize || py >= h as isize {
                    return self.fallback;
                }
                let idx = py as usize * w + px as usize;
                let bit = (self.data[idx >> 3] >> (7 - (idx & 7))) & 1;
                return if bit != 0 { 0 } else { 1 };
            }
            MapLayout::CartesianU8 { w, h, r_fit, mirror, rotate_turns } => {
                if w == 0 || h == 0 || r_fit <= 0.0 {
                    return self.fallback;
                }
                let scale = (w.min(h) as f64) * 0.5 / r_fit;
                let ang = std::f64::consts::TAU * (az + rotate_turns);
                let (sin_a, cos_a) = ang.sin_cos();
                let x = r * cos_a * if mirror { -1.0 } else { 1.0 };
                let y = r * sin_a;
                let px = w as f64 * 0.5 + x * scale - 0.5;
                let py = h as f64 * 0.5 + y * scale - 0.5;
                let bright_w = if w < 2 || h < 2 {
                    if px < -0.5 || py < -0.5 || px >= w as f64 - 0.5 || py >= h as f64 - 0.5 {
                        return self.fallback;
                    }
                    self.data[0] as f64
                } else {
                    if px < 0.0 || py < 0.0 || px >= (w - 1) as f64 || py >= (h - 1) as f64 {
                        return self.fallback;
                    }
                    let x0 = px.floor() as usize;
                    let y0 = py.floor() as usize;
                    let fx = px - x0 as f64;
                    let fy = py - y0 as f64;
                    let c00 = (1.0 - fx) * (1.0 - fy);
                    let c10 = fx * (1.0 - fy);
                    let c01 = (1.0 - fx) * fy;
                    let c11 = fx * fy;
                    let o00 = y0 * w + x0;
                    let o10 = o00 + 1;
                    let o01 = (y0 + 1) * w + x0;
                    let o11 = o01 + 1;
                    self.data[o00] as f64 * c00
                        + self.data[o10] as f64 * c10
                        + self.data[o01] as f64 * c01
                        + self.data[o11] as f64 * c11
                };
                wbuf[0] = bright_w;
                wbuf[1] = 255.0 - bright_w;
            }
            MapLayout::Cartesian { w, h, r_fit, mirror, rotate_turns } => {
                if w == 0 || h == 0 || r_fit <= 0.0 {
                    return self.fallback;
                }
                let scale = (w.min(h) as f64) * 0.5 / r_fit; // pixels per mm
                let ang = std::f64::consts::TAU * (az + rotate_turns);
                let (sin_a, cos_a) = ang.sin_cos();
                let x = r * cos_a * if mirror { -1.0 } else { 1.0 };
                let y = r * sin_a;
                let px = w as f64 * 0.5 + x * scale - 0.5;
                let py = h as f64 * 0.5 + y * scale - 0.5;
                if w < 2 || h < 2 {
                    if px < -0.5 || py < -0.5 || px >= w as f64 - 0.5 || py >= h as f64 - 0.5 {
                        return self.fallback;
                    }
                    let slice = &self.data[..self.k];
                    for i in 0..self.k {
                        wbuf[i] = slice[i] as f64;
                    }
                } else {
                    if px < 0.0 || py < 0.0 || px >= (w - 1) as f64 || py >= (h - 1) as f64 {
                        return self.fallback;
                    }
                    let x0 = px.floor() as usize;
                    let y0 = py.floor() as usize;
                    let fx = px - x0 as f64;
                    let fy = py - y0 as f64;
                    let c00 = (1.0 - fx) * (1.0 - fy);
                    let c10 = fx * (1.0 - fy);
                    let c01 = (1.0 - fx) * fy;
                    let c11 = fx * fy;
                    let o00 = (y0 * w + x0) * self.k;
                    let o10 = o00 + self.k;
                    let o01 = ((y0 + 1) * w + x0) * self.k;
                    let o11 = o01 + self.k;
                    for i in 0..self.k {
                        wbuf[i] = self.data[o00 + i] as f64 * c00
                            + self.data[o10 + i] as f64 * c10
                            + self.data[o01 + i] as f64 * c01
                            + self.data[o11 + i] as f64 * c11;
                    }
                }
            }
        }
        let w = &wbuf[..self.k];
        let total: f64 = w.iter().sum();
        if total <= 0.0 {
            return self.fallback;
        }
        let mut nk = self.k;
        if stripe_tracks > 0 && gate_cells > 0 {
            let chroma: f64 = w[..self.k - 1].iter().sum();
            if chroma <= 0.0 {
                return self.k - 1;
            }
            let rcell = track / stripe_tracks;
            let acell = (az.rem_euclid(1.0) * gate_cells as f64) as u64;
            let gate = (rcell as f64 * 0.754_877_666_246_693 + acell as f64 * 0.569_840_290_998_053 + 0.5).fract();
            if gate * total >= chroma {
                return self.k - 1;
            }
            nk = self.k - 1;
        }
        let sum: f64 = w[..nk].iter().sum();
        let thr = if stripe_tracks > 0 {
            ((track % stripe_tracks) as f64 + 0.5) / stripe_tracks as f64
        } else {
            (track as f64 * 0.754_877_666_246_693 + cell as f64 * 0.569_840_290_998_053).fract()
        };
        let target = thr * sum;
        let mut acc = 0.0f64;
        for (i, &x) in w[..nk].iter().enumerate() {
            acc += x;
            if acc > target {
                return i;
            }
        }
        nk - 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CUBIC: [f64; 3] = [-3.9e-5, 7.0e-5, -4.7e-5];

    #[test]
    fn test_media_layouts() {
        let nom = Geometry::nominal();
        let r = nom.describe(Media::BdR.lba0_psn(), Media::BdR.clusters()).unwrap();
        assert!((r.r_lba0_mm - 24.0).abs() < 1e-12);
        assert!((r.r_end_mm - 58.0).abs() < 2e-5);
        let e = nom.describe(Media::BdRe.lba0_psn(), Media::BdRe.clusters()).unwrap();
        assert!((e.r_lba0_mm - 24.615150).abs() < 1e-6);
        assert!((e.r_end_mm - 57.482056).abs() < 1e-6);
        assert_eq!(Media::BdRe.clusters() * 32, 11_826_176);
        assert_eq!(Media::BdRe.lba0_psn(), 0x120000);
    }

    #[test]
    fn test_preset_conversion() {
        let g =
            Geometry::from_inner_outer(24.6025323062103, 58.246001370414724, 12_219_392, [0.0; 3], 0x120000, 74.5, 0.0)
                .unwrap();
        assert!((g.track_pitch_um - 0.319921268502).abs() < 1e-11);
        assert!((g.r0_mm - 23.987211906997).abs() < 1e-10);
        let d = g.describe(Media::BdRe.lba0_psn(), Media::BdRe.clusters()).unwrap();
        assert!((d.r_lba0_mm - 24.6025323062103).abs() < 1e-10);
        assert!((d.r_end_mm - 57.470878653639).abs() < 1e-9);
    }

    #[test]
    fn test_preset_endpoints_with_pitch_profile() {
        for lba0 in [0x100000u32, 0x120000] {
            let off = zone_offset(lba0).unwrap();
            let g = Geometry::from_inner_outer(24.1, 57.9, 12_219_392, CUBIC, lba0, 74.5, 0.0).unwrap();
            assert!((g.radius_of_cluster(off as f64) - 24.1).abs() < 1e-9);
            assert!((g.radius_of_cluster((off + 12_219_392 / 32) as f64) - 57.9).abs() < 1e-9);
            for i in 0..50 {
                let r = 24.1 + (57.9 - 24.1) * (i as f64 / 49.0);
                assert!(g.pitch_mm(r) > 0.0);
            }
        }
    }

    #[test]
    fn test_table_agrees_with_closed_form_and_inverts() {
        let sp = Geometry::nominal();
        let tab = Geometry {
            pitch_poly: Some([1e-300, 0.0, 0.0]),
            poly_r_in_mm: 24.0,
            poly_r_out_mm: 58.0,
            table: OnceLock::new(),
            ..sp.clone()
        };
        let x_max = 381_856.0 * RUB_CBS as f64;
        for i in 0..=400 {
            let x = x_max * (i as f64 / 400.0);
            assert!((tab.turns(x) - sp.turns(x)).abs() < 1e-8);
            assert!((tab.radius_mm(x) - sp.radius_mm(x)).abs() < 1e-11);
        }
        let cub = Geometry::from_inner_outer(24.0, 58.0, 12_219_392, CUBIC, 0x100000, 74.5, 0.0).unwrap();
        for s in [&sp, &tab, &cub] {
            for i in 0..=200 {
                let x = x_max * (i as f64 / 200.0);
                assert!((s.x_of_turns(s.turns(x)) - x).abs() < 1e-3);
                assert!((s.x_of_radius(s.radius_mm(x)) - x).abs() < 1e-3);
            }
        }
    }

    #[test]
    fn test_twist_fit_recovers_the_spiral() {
        let (mi, mo, sec) = (24.6025323, 58.2460014, 12_219_392u64);
        let (ti, to) = (mi + 40e-6, mo - 25e-6);
        let gm = Geometry::from_inner_outer(mi, mo, sec, [0.0; 3], 0x120000, 74.5, 0.0).unwrap();
        let gt = Geometry::from_inner_outer(ti, to, sec, [0.0; 3], 0x120000, 74.5, 0.0).unwrap();
        let rings = [24.9, 33.5, 42.1, 51.9, 56.8];
        let t = twist(&gm, &gt, &rings);
        let max_dt = t.iter().map(|&v| (v - t[0]).abs()).fold(0.0f64, f64::max);
        assert!(0.02 < max_dt && max_dt < 0.5);
        let angles: Vec<f64> = t.iter().map(|&v| ((v - t[0]) * 360.0).round()).collect();
        let (inner, outer, _c, res) = fit_twist(mi, mo, sec, &rings, &angles, [0.0; 3], 0x120000, 74.5, false).unwrap();
        assert!(res.iter().map(|v| v.abs()).fold(0.0f64, f64::max) < 1.0);
        let gf = Geometry::from_inner_outer(inner, outer, sec, [0.0; 3], 0x120000, 74.5, 0.0).unwrap();
        let rs: Vec<f64> = (0..200).map(|i| 24.7 + (57.4 - 24.7) * (i as f64 / 199.0)).collect();
        let left = twist(&gf, &gt, &rs);
        let max_left = left.iter().map(|&v| (v - left[0]).abs()).fold(0.0f64, f64::max);
        assert!(max_left < 0.01, "max_left={max_left}");
    }
}
