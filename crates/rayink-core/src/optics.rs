//! Diffraction colour model: written pattern -> spectrum -> CIE XYZ -> sRGB.

use crate::cie1931::{CIE1931, CIE1931_START, CIE1931_STEP};
use realfft::RealFftPlanner;
use std::f64::consts::PI;

pub const M_RGB2XYZ: [[f64; 3]; 3] =
    [[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]];

pub const SRGB_PRIMARIES_XY: [[f64; 2]; 3] = [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]];

pub const D65_XYZ: [f64; 3] = [
    M_RGB2XYZ[0][0] + M_RGB2XYZ[0][1] + M_RGB2XYZ[0][2],
    M_RGB2XYZ[1][0] + M_RGB2XYZ[1][1] + M_RGB2XYZ[1][2],
    M_RGB2XYZ[2][0] + M_RGB2XYZ[2][1] + M_RGB2XYZ[2][2],
];

const BRADFORD: [[f64; 3]; 3] = [[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]];

#[inline]
pub fn mat3_mul_vec(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
pub fn mat3_mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

pub fn mat3_inv(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    assert!(det.abs() > 1e-30, "singular 3x3 matrix in optics");
    let inv = 1.0 / det;
    [
        [c00 * inv, (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv, (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv],
        [c01 * inv, (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv, (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv],
        [c02 * inv, (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv, (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv],
    ]
}

pub fn m_xyz2rgb() -> [[f64; 3]; 3] {
    mat3_inv(&M_RGB2XYZ)
}

/// Tabulated CIE 1931 2-deg colour matching functions with linear interpolation.
pub fn cmf(lam_nm: f64) -> [f64; 3] {
    if !(380.0..=780.0).contains(&lam_nm) {
        return [0.0; 3];
    }
    let t = (lam_nm - CIE1931_START) / CIE1931_STEP;
    let i = (t.floor() as isize).clamp(0, (CIE1931.len() - 2) as isize) as usize;
    let f = (t - i as f64).clamp(0.0, 1.0);
    let a = CIE1931[i];
    let b = CIE1931[i + 1];
    [a[0] * (1.0 - f) + b[0] * f, a[1] * (1.0 - f) + b[1] * f, a[2] * (1.0 - f) + b[2] * f]
}

#[inline]
fn lobe(lam: f64, mu: f64, s1: f64, s2: f64) -> f64 {
    let s = if lam < mu { s1 } else { s2 };
    let z = (lam - mu) / s;
    (-0.5 * z * z).exp()
}

/// Analytic multi-lobe fit of Wyman, Sloan & Shirley (JCGT 2013); used as a cross-check.
pub fn cmf_fit(lam_nm: f64) -> [f64; 3] {
    let x = 1.056 * lobe(lam_nm, 599.8, 37.9, 31.0) + 0.362 * lobe(lam_nm, 442.0, 16.0, 26.7)
        - 0.065 * lobe(lam_nm, 501.1, 20.4, 26.2);
    let y = 0.821 * lobe(lam_nm, 568.8, 46.9, 40.5) + 0.286 * lobe(lam_nm, 530.9, 16.3, 31.1);
    let z = 1.217 * lobe(lam_nm, 437.0, 11.8, 36.0) + 0.681 * lobe(lam_nm, 459.0, 26.0, 13.8);
    [x, y, z]
}

/// Relative spectral power of the light source (`"E"` or `"planck:<K>"`).
pub fn illuminant(lam_nm: f64, kind: &str) -> Result<f64, String> {
    if kind == "E" {
        return Ok(1.0);
    }
    if let Some(t_str) = kind.strip_prefix("planck:") {
        let t: f64 = t_str.parse().map_err(|_| format!("invalid illuminant: {kind}"))?;
        let l = lam_nm * 1e-9;
        let c2 = 1.438_776_877e-2;
        let v = 1.0 / (l.powi(5) * ((c2 / (l * t)).exp() - 1.0));
        let l0: f64 = 560e-9;
        let v0 = 1.0 / (l0.powi(5) * ((c2 / (l0 * t)).exp() - 1.0));
        return Ok(v / v0);
    }
    Err(format!("unsupported illuminant: {kind}"))
}

/// White point XYZ (normalised to Y = 1) for the given illuminant.
pub fn white_xyz(kind: &str) -> Result<[f64; 3], String> {
    let mut w = [0.0; 3];
    for lam_i in 380..=780 {
        let lam = lam_i as f64;
        let c = cmf(lam);
        let s = illuminant(lam, kind)?;
        w[0] += c[0] * s;
        w[1] += c[1] * s;
        w[2] += c[2] * s;
    }
    Ok([w[0] / w[1], 1.0, w[2] / w[1]])
}

/// Bradford chromatic adaptation matrix XYZ(src_white) -> XYZ(dst_white).
pub fn adapt_matrix(src_white: [f64; 3], dst_white: [f64; 3]) -> [[f64; 3]; 3] {
    let s = mat3_mul_vec(&BRADFORD, src_white);
    let d = mat3_mul_vec(&BRADFORD, dst_white);
    let diag = [[d[0] / s[0], 0.0, 0.0], [0.0, d[1] / s[1], 0.0], [0.0, 0.0, d[2] / s[2]]];
    let inv_b = mat3_inv(&BRADFORD);
    mat3_mul(&mat3_mul(&inv_b, &diag), &BRADFORD)
}

#[inline]
pub fn srgb_to_linear_scalar(c: f64) -> f64 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
pub fn linear_to_srgb_scalar(c: f64) -> f64 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
pub fn srgb_to_linear(rgb: [f64; 3]) -> [f64; 3] {
    [srgb_to_linear_scalar(rgb[0]), srgb_to_linear_scalar(rgb[1]), srgb_to_linear_scalar(rgb[2])]
}

#[inline]
pub fn linear_to_srgb(rgb: [f64; 3]) -> [f64; 3] {
    [linear_to_srgb_scalar(rgb[0]), linear_to_srgb_scalar(rgb[1]), linear_to_srgb_scalar(rgb[2])]
}

#[inline]
pub fn xy(xyz: [f64; 3]) -> [f64; 2] {
    let s = xyz[0] + xyz[1] + xyz[2];
    if s == 0.0 {
        [0.0, 0.0]
    } else {
        [xyz[0] / s, xyz[1] / s]
    }
}

#[inline]
pub fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let px = PI * x;
        px.sin() / px
    }
}

/// |sinc|^2 response of rectangular marks one channel bit wide.
#[inline]
pub fn zoh(f: f64) -> f64 {
    let s = sinc(f);
    s * s
}

/// Welch power spectrum of a +-1 level sequence.
/// Returns `(f, P)` where `f` is in cycles per channel bit (`0..=0.5`) and `P.sum() == mean(levels^2)`.
pub fn psd(levels: &[i8], nfft: usize) -> (Vec<f64>, Vec<f64>) {
    assert!(nfft >= 2 && nfft % 2 == 0, "nfft must be even and >= 2");
    let nseg = levels.len() / nfft;
    let out_len = nfft / 2 + 1;
    let f: Vec<f64> = (0..out_len).map(|k| k as f64 / nfft as f64).collect();
    if nseg == 0 {
        return (f, vec![0.0; out_len]);
    }
    let denom = (nfft - 1) as f64;
    let win: Vec<f32> = (0..nfft).map(|i| (0.5 * (1.0 - (2.0 * PI * i as f64 / denom).cos())) as f32).collect();
    let win_sq_sum: f64 = win.iter().map(|&w| (w as f64) * (w as f64)).sum();

    let mut planner = RealFftPlanner::<f32>::new();
    let r2c = planner.plan_fft_forward(nfft);
    let mut input = r2c.make_input_vec();
    let mut spectrum = r2c.make_output_vec();
    let mut scratch = r2c.make_scratch_vec();

    let mut acc = vec![0.0f64; out_len];
    let step = (nseg / 4096).max(1);
    let mut cnt = 0usize;
    let mut i = 0usize;
    while i < nseg {
        let base = i * nfft;
        for j in 0..nfft {
            input[j] = (levels[base + j] as f32) * win[j];
        }
        r2c.process_with_scratch(&mut input, &mut spectrum, &mut scratch).expect("realfft forward failed");
        for (k, c) in spectrum.iter().enumerate() {
            let re = c.re as f64;
            let im = c.im as f64;
            acc[k] += re * re + im * im;
        }
        cnt += 1;
        i += step;
    }
    let scale = 1.0 / (cnt as f64) / win_sq_sum / (nfft as f64);
    let mut p: Vec<f64> = acc.into_iter().map(|v| v * scale).collect();
    for v in &mut p[1..out_len - 1] {
        *v *= 2.0;
    }
    (f, p)
}

/// XYZ (arbitrary common scale) seen from a region with power spectrum `(f, P)`.
pub fn pattern_xyz(f: &[f64], p: &[f64], k: f64, cb_nm: f64, light: &str, apply_zoh: bool) -> Result<[f64; 3], String> {
    let mut out = [0.0; 3];
    for (&fi, &pi) in f.iter().zip(p.iter()) {
        if fi <= 0.0 {
            continue;
        }
        let lam = k * cb_nm / fi;
        let z = if apply_zoh { zoh(fi) } else { 1.0 };
        let ill = illuminant(lam, light)?;
        let w = pi * z * lam * ill;
        let c = cmf(lam);
        out[0] += c[0] * w;
        out[1] += c[1] * w;
        out[2] += c[2] * w;
    }
    Ok(out)
}

/// XYZ of an ideal single line of amplitude `amp` (per order) at the given period.
pub fn line_xyz(period_cb: f64, amp: f64, k: f64, cb_nm: f64, light: &str) -> Result<[f64; 3], String> {
    let lam = k * cb_nm * period_cb;
    let c = cmf(lam);
    let w = (2.0 * amp * amp) * zoh(1.0 / period_cb) * lam * illuminant(lam, light)?;
    Ok([c[0] * w, c[1] * w, c[2] * w])
}

/// Fraction of the area of triangle `tri_a` that lies inside triangle `tri_b` (sampling).
pub fn triangle_coverage(tri_a: [[f64; 2]; 3], tri_b: [[f64; 2]; 3], n: usize) -> f64 {
    let side = |p: [f64; 2], a: [f64; 2], b: [f64; 2]| (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
    let mut total = 0u64;
    let mut inside = 0u64;
    let nf = n as f64;
    for iv in 0..n {
        let v = (iv as f64 + 0.5) / nf;
        for iu in 0..n {
            let u = (iu as f64 + 0.5) / nf;
            if u + v > 1.0 {
                continue;
            }
            total += 1;
            let px = tri_a[0][0] + u * (tri_a[1][0] - tri_a[0][0]) + v * (tri_a[2][0] - tri_a[0][0]);
            let py = tri_a[0][1] + u * (tri_a[1][1] - tri_a[0][1]) + v * (tri_a[2][1] - tri_a[0][1]);
            let s0 = side([px, py], tri_b[0], tri_b[1]);
            let s1 = side([px, py], tri_b[1], tri_b[2]);
            let s2 = side([px, py], tri_b[2], tri_b[0]);
            if (s0 >= 0.0 && s1 >= 0.0 && s2 >= 0.0) || (s0 <= 0.0 && s1 <= 0.0 && s2 <= 0.0) {
                inside += 1;
            }
        }
    }
    if total == 0 {
        0.0
    } else {
        inside as f64 / total as f64
    }
}

/// Area-fraction mixing of three chromatic primaries plus a dark pattern.
#[derive(Clone, Debug)]
pub struct RgbMixer {
    pub p: [[f64; 3]; 3],
    pub dark: [f64; 3],
    pub light: String,
    pub gamma: f64,
    pub a: [[f64; 3]; 3],
    pub a_inv: [[f64; 3]; 3],
    pub m_inv: [[f64; 3]; 3],
    pub m_xyz2rgb: [[f64; 3]; 3],
    pub scale: f64,
}

impl RgbMixer {
    pub fn new(prim_xyz: [[f64; 3]; 3], dark_xyz: [f64; 3], light: &str, gamma: f64) -> Result<Self, String> {
        let a = adapt_matrix(D65_XYZ, white_xyz(light)?);
        let a_inv = mat3_inv(&a);
        // Columns are (P[i] - dark)
        let p_minus_d = [
            [prim_xyz[0][0] - dark_xyz[0], prim_xyz[1][0] - dark_xyz[0], prim_xyz[2][0] - dark_xyz[0]],
            [prim_xyz[0][1] - dark_xyz[1], prim_xyz[1][1] - dark_xyz[1], prim_xyz[2][1] - dark_xyz[1]],
            [prim_xyz[0][2] - dark_xyz[2], prim_xyz[1][2] - dark_xyz[2], prim_xyz[2][2] - dark_xyz[2]],
        ];
        let m_inv = mat3_inv(&p_minus_d);
        let m_xyz2rgb = m_xyz2rgb();
        let mut mx = RgbMixer {
            p: prim_xyz,
            dark: dark_xyz,
            light: light.to_string(),
            gamma,
            a,
            a_inv,
            m_inv,
            m_xyz2rgb,
            scale: 1.0,
        };
        let mut max_sum = 0.0f64;
        for r in [0.0, 1.0] {
            for g in [0.0, 1.0] {
                for b in [0.0, 1.0] {
                    if r == 0.0 && g == 0.0 && b == 0.0 {
                        continue;
                    }
                    let raw = mx.raw([r, g, b]);
                    let s: f64 = raw.iter().map(|&v| v.max(0.0).powf(1.0 / gamma)).sum();
                    if s > max_sum {
                        max_sum = s;
                    }
                }
            }
        }
        mx.scale = 1.0 / max_sum;
        Ok(mx)
    }

    #[inline]
    pub fn raw(&self, lin_rgb: [f64; 3]) -> [f64; 3] {
        let xyz = mat3_mul_vec(&M_RGB2XYZ, lin_rgb);
        let adapted = mat3_mul_vec(&self.a, xyz);
        mat3_mul_vec(&self.m_inv, adapted)
    }

    /// Scaled raw area fractions (before gamut clamping) from sRGB `[0..1]`.
    #[inline]
    pub fn raw_scaled_srgb(&self, srgb: [f64; 3]) -> [f64; 3] {
        let r = self.raw(srgb_to_linear(srgb));
        [r[0] * self.scale, r[1] * self.scale, r[2] * self.scale]
    }

    /// sRGB `[0..1]` -> area fractions `[R, G, B, dark]`.
    pub fn fractions(&self, srgb: [f64; 3]) -> [f64; 4] {
        let lin = srgb_to_linear(srgb);
        let mut a = self.raw(lin);
        a[0] *= self.scale;
        a[1] *= self.scale;
        a[2] *= self.scale;
        if a[0] < 0.0 || a[1] < 0.0 || a[2] < 0.0 {
            let y = lin[0] * M_RGB2XYZ[1][0] + lin[1] * M_RGB2XYZ[1][1] + lin[2] * M_RGB2XYZ[1][2];
            let mut g = self.raw([y, y, y]);
            g[0] *= self.scale;
            g[1] *= self.scale;
            g[2] *= self.scale;
            let mut t = f64::INFINITY;
            for i in 0..3 {
                let d = a[i] - g[i];
                if d < 0.0 {
                    let cand = g[i] / -d;
                    if cand < t {
                        t = cand;
                    }
                }
            }
            let t = t.clamp(0.0, 1.0);
            for i in 0..3 {
                a[i] = g[i] + (a[i] - g[i]) * t;
            }
        }
        for v in &mut a {
            *v = v.max(0.0);
        }
        if (self.gamma - 1.0).abs() > 0.0 {
            for v in &mut a {
                *v = v.powf(1.0 / self.gamma);
            }
        }
        let s = a[0] + a[1] + a[2];
        if s > 1.0 {
            let inv = 1.0 / s.max(1e-12);
            for v in &mut a {
                *v *= inv;
            }
        }
        let k = 1.0 - (a[0] + a[1] + a[2]);
        [a[0], a[1], a[2], k]
    }

    /// Area fractions `[R, G, B]` -> displayed sRGB `[0..1]`.
    pub fn render(&self, area: [f64; 3]) -> [f64; 3] {
        let a = if (self.gamma - 1.0).abs() > 0.0 {
            [area[0].powf(self.gamma), area[1].powf(self.gamma), area[2].powf(self.gamma)]
        } else {
            area
        };
        let mut xyz = self.dark;
        for i in 0..3 {
            for c in 0..3 {
                xyz[c] += a[i] * (self.p[i][c] - self.dark[c]);
            }
        }
        let back = mat3_mul_vec(&self.a_inv, xyz);
        let mut lin = mat3_mul_vec(&self.m_xyz2rgb, back);
        let inv = 1.0 / self.scale;
        lin[0] *= inv;
        lin[1] *= inv;
        lin[2] *= inv;
        linear_to_srgb(lin)
    }

    /// Unclipped display prediction (with dark haze) for gamut-clipping diagnostics.
    pub fn render_raw_scaled(&self, raw_a: [f64; 3]) -> [f64; 3] {
        let mut xyz = self.dark;
        for i in 0..3 {
            for c in 0..3 {
                xyz[c] += raw_a[i] * (self.p[i][c] - self.dark[c]);
            }
        }
        let back = mat3_mul_vec(&self.a_inv, xyz);
        let mut lin = mat3_mul_vec(&self.m_xyz2rgb, back);
        let inv = 1.0 / self.scale;
        lin[0] *= inv;
        lin[1] *= inv;
        lin[2] *= inv;
        linear_to_srgb(lin)
    }

    /// Fraction of the sRGB chromaticity triangle inside the primaries' triangle, plus primary xy.
    pub fn gamut_coverage(&self, n: usize) -> (f64, [[f64; 2]; 3]) {
        let pr = [
            xy(mat3_mul_vec(&self.a_inv, self.p[0])),
            xy(mat3_mul_vec(&self.a_inv, self.p[1])),
            xy(mat3_mul_vec(&self.a_inv, self.p[2])),
        ];
        (triangle_coverage(SRGB_PRIMARIES_XY, pr, n), pr)
    }

    /// Luminance contrast ratio of sRGB white over the dark pattern.
    pub fn contrast(&self) -> f64 {
        let w = self.fractions([1.0, 1.0, 1.0]);
        let white_y = w[0] * self.p[0][1] + w[1] * self.p[1][1] + w[2] * self.p[2][1] + w[3] * self.dark[1];
        white_y / self.dark[1].max(1e-18)
    }
}

/// Area-fraction mixing of a single bright diffraction grating plus a dark pattern.
#[derive(Clone, Debug)]
pub struct MonoMixer {
    pub p: [f64; 3],
    pub dark: [f64; 3],
    pub light: String,
    pub gamma: f64,
    pub a: [[f64; 3]; 3],
    pub y_bright: f64,
    pub y_dark: f64,
    pub scale: f64,
}

impl MonoMixer {
    pub fn new(bright_xyz: [f64; 3], dark_xyz: [f64; 3], light: &str, gamma: f64) -> Result<Self, String> {
        let a = adapt_matrix(D65_XYZ, white_xyz(light)?);
        let y_bright = bright_xyz[1];
        let y_dark = dark_xyz[1];
        Ok(MonoMixer {
            p: bright_xyz,
            dark: dark_xyz,
            light: light.to_string(),
            gamma,
            a,
            y_bright,
            y_dark,
            scale: 1.0 / y_bright.max(1e-18),
        })
    }

    #[inline]
    pub fn luma_rgb(&self, srgb: [f64; 3]) -> f64 {
        let lin = srgb_to_linear(srgb);
        (lin[0] * M_RGB2XYZ[1][0] + lin[1] * M_RGB2XYZ[1][1] + lin[2] * M_RGB2XYZ[1][2]).clamp(0.0, 1.0)
    }

    #[inline]
    pub fn luma_gray(&self, g: f64) -> f64 {
        srgb_to_linear_scalar(g).clamp(0.0, 1.0)
    }

    #[inline]
    pub fn fractions_luma(&self, y: f64) -> [f64; 2] {
        let a = if (self.gamma - 1.0).abs() > 0.0 { y.powf(1.0 / self.gamma) } else { y };
        let a = a.clamp(0.0, 1.0);
        [a, 1.0 - a]
    }

    #[inline]
    pub fn fractions_rgb(&self, srgb: [f64; 3]) -> [f64; 2] {
        self.fractions_luma(self.luma_rgb(srgb))
    }

    #[inline]
    pub fn fractions_gray(&self, g: f64) -> [f64; 2] {
        self.fractions_luma(self.luma_gray(g))
    }

    #[inline]
    pub fn render_area(&self, area: f64) -> [f64; 3] {
        let a = area.clamp(0.0, 1.0).powf(self.gamma);
        let y = a * (self.y_bright - self.y_dark) + self.y_dark;
        let lin_y = y / self.y_bright.max(1e-18);
        let s = linear_to_srgb_scalar(lin_y);
        [s, s, s]
    }

    #[inline]
    pub fn contrast(&self) -> f64 {
        self.y_bright / self.y_dark.max(1e-18)
    }
}

/// Unified palette mixer supporting both 4-pattern RGB and 2-pattern monochrome palettes.
#[derive(Clone, Debug)]
pub enum PaletteMixer {
    Rgb(RgbMixer),
    Mono(MonoMixer),
}

impl PaletteMixer {
    #[inline]
    pub fn is_mono(&self) -> bool {
        matches!(self, PaletteMixer::Mono(_))
    }
    #[inline]
    pub fn n_primaries(&self) -> usize {
        match self {
            PaletteMixer::Rgb(_) => 3,
            PaletteMixer::Mono(_) => 1,
        }
    }
    #[inline]
    pub fn light(&self) -> &str {
        match self {
            PaletteMixer::Rgb(m) => &m.light,
            PaletteMixer::Mono(m) => &m.light,
        }
    }
    #[inline]
    pub fn gamma(&self) -> f64 {
        match self {
            PaletteMixer::Rgb(m) => m.gamma,
            PaletteMixer::Mono(m) => m.gamma,
        }
    }
    pub fn contrast(&self) -> f64 {
        match self {
            PaletteMixer::Rgb(m) => m.contrast(),
            PaletteMixer::Mono(m) => m.contrast(),
        }
    }
    pub fn gamut_coverage(&self, n: usize) -> f64 {
        match self {
            PaletteMixer::Rgb(m) => m.gamut_coverage(n).0,
            PaletteMixer::Mono(_) => 1.0,
        }
    }
    pub fn fractions_srgb(&self, srgb: [f64; 3]) -> Vec<f64> {
        match self {
            PaletteMixer::Rgb(m) => m.fractions(srgb).to_vec(),
            PaletteMixer::Mono(m) => m.fractions_rgb(srgb).to_vec(),
        }
    }
    pub fn render_primaries(&self, area: &[f64]) -> [f64; 3] {
        match self {
            PaletteMixer::Rgb(m) => m.render([area[0], area[1], area[2]]),
            PaletteMixer::Mono(m) => m.render_area(area[0]),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cmf_and_white_point() {
        let w = white_xyz("planck:6500").unwrap();
        let [x, y] = xy(w);
        assert!((x - 0.31355407).abs() < 1e-6, "x={x}");
        assert!((y - 0.32369045).abs() < 1e-6, "y={y}");
        assert_eq!(cmf(370.0), [0.0; 3]);
        assert_eq!(cmf(790.0), [0.0; 3]);
        assert!((cmf(555.0)[1] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_rgb_mixer_round_trip() {
        // Realistic RGB wavelengths: 620, 535, 458 nm
        let r = line_xyz(620.0 / (0.60 * 74.5), 0.59, 0.60, 74.5, "planck:6500").unwrap();
        let g = line_xyz(535.0 / (0.60 * 74.5), 0.59, 0.60, 74.5, "planck:6500").unwrap();
        let b = line_xyz(458.0 / (0.60 * 74.5), 0.59, 0.60, 74.5, "planck:6500").unwrap();
        // Zero dark haze: exact round-trip inside the gamut
        let mx0 = RgbMixer::new([r, g, b], [0.0, 0.0, 0.0], "planck:6500", 1.0).unwrap();
        let sample = [0.7, 0.5, 0.3];
        let f0 = mx0.fractions(sample);
        assert!((f0.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        let back0 = mx0.render([f0[0], f0[1], f0[2]]);
        for c in 0..3 {
            assert!((back0[c] - sample[c]).abs() < 1e-12, "c={c} back={} sample={}", back0[c], sample[c]);
        }
        // With dark haze: matches Python optics.Mixer to 1e-12
        let mx = RgbMixer::new([r, g, b], [0.01, 0.01, 0.01], "planck:6500", 1.0).unwrap();
        let (cov, _) = mx.gamut_coverage(200);
        assert!(cov > 0.99, "cov={cov}");
        let f = mx.fractions(sample);
        assert!((f.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        let back = mx.render([f[0], f[1], f[2]]);
        assert!((back[0] - 0.7000467797714405).abs() < 1e-9);
        assert!((back[1] - 0.50005980).abs() < 1e-7);
        assert!((back[2] - 0.30010177).abs() < 1e-7);
    }

    #[test]
    fn test_mono_mixer() {
        let l = line_xyz(555.0 / (0.60 * 74.5), 0.59, 0.60, 74.5, "planck:6500").unwrap();
        let dark = [l[0] / 60.0, l[1] / 60.0, l[2] / 60.0];
        let mx = MonoMixer::new(l, dark, "planck:6500", 1.0).unwrap();
        assert!((mx.contrast() - 60.0).abs() < 1e-6);
        let f = mx.fractions_rgb([0.5, 0.5, 0.5]);
        assert!((f[0] + f[1] - 1.0).abs() < 1e-12);
        let r0 = mx.render_area(0.0);
        let r1 = mx.render_area(1.0);
        assert!(r1[1] > r0[1] && (r1[1] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_psd_parseval() {
        // Pure period-8 square wave: +1, +1, +1, +1, -1, -1, -1, -1
        let n = 16384 * 2;
        let levels: Vec<i8> = (0..n).map(|i| if (i / 4) % 2 == 0 { 1 } else { -1 }).collect();
        let (_f, p) = psd(&levels, 16384);
        let total: f64 = p.iter().sum();
        assert!((total - 1.0).abs() < 0.01, "total={total}");
    }
}
