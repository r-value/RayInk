//! Measured colour profile loader (supports 4-pattern RGB and 2-pattern monochrome profiles).

use rayink_core::optics::{MonoMixer, PaletteMixer, RgbMixer};
use serde::Deserialize;
use std::fs;
use std::path::Path;

#[derive(Clone, Debug, Deserialize)]
pub struct ProfileFile {
    pub primaries_xyz: Vec<[f64; 3]>,
    pub dark_xyz: [f64; 3],
    pub light: Option<String>,
    #[serde(rename = "K")]
    pub k: Option<f64>,
}

/// Load a measured profile JSON produced by `tools/fit_profile.py` or `profile.py`.
pub fn load_profile(path: &Path, default_light: &str, default_k: f64) -> Result<(PaletteMixer, String, f64), String> {
    let text = fs::read_to_string(path).map_err(|e| format!("read profile {}: {e}", path.display()))?;
    let pf: ProfileFile = serde_json::from_str(&text).map_err(|e| format!("parse profile {}: {e}", path.display()))?;
    let light = pf.light.unwrap_or_else(|| default_light.to_string());
    let k_eff = pf.k.unwrap_or(default_k);
    let mixer = match pf.primaries_xyz.as_slice() {
        [l] => PaletteMixer::Mono(MonoMixer::new(*l, pf.dark_xyz, &light, 1.0)?),
        [r, g, b] => PaletteMixer::Rgb(RgbMixer::new([*r, *g, *b], pf.dark_xyz, &light, 1.0)?),
        other => {
            return Err(format!("expected 1 (mono) or 3 (RGB) primaries in profile, got {}", other.len()));
        }
    };
    Ok((mixer, light, k_eff))
}
