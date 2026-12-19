//! Ring test cards (default, red, monochrome resolution) and colour/mono calibration charts.

use crate::art;
use crate::draw::Canvas;
use crate::img;
use crate::preview;
use rayink_core::consts::*;
use rayink_core::gen::{self, FinishMode, Job, LockSpec, MapSpec, StrategySpec};
use rayink_core::geom::{zone_offset, Geometry, Pattern, PhaseModel};
use rayink_core::optics::{self, PaletteMixer};
use rayink_core::verify;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::f64::consts::TAU;
use std::fs;
use std::path::Path;

pub const MARK_STEP_TURNS: f64 = 0.125;
pub const MARK_HALF_WIDTH: f64 = 2.0 / 360.0;
pub const CAL_MARK_STEP: f64 = 1.0 / 24.0;
pub const INDEX_HALF_WIDTH: f64 = 1.5 / 360.0;
pub const INDEX_NT: usize = 1440;
pub const INDEX_SPOKES: [(f64, [u8; 4]); 4] =
    [(0.0, [255, 0, 0, 0]), (0.25, [0, 255, 0, 0]), (0.5, [0, 0, 255, 0]), (0.75, [85, 85, 85, 0])];
pub const RED_LEVELS: [(u32, Option<u32>); 7] =
    [(0, None), (1, Some(1)), (2, Some(2)), (3, Some(3)), (4, Some(4)), (5, Some(6)), (6, Some(8))];
pub const RED_WIDTH_MM: f64 = 2.0;
pub const DARK_Y_FRAC: f64 = 1.0 / 31.5;

fn div_phase() -> PhaseModel {
    PhaseModel { zone_um: 50.0, mode: "free".into(), block_jitter: 1.0, block_group: 4, ..PhaseModel::default() }
}

fn mono_div_phase() -> PhaseModel {
    PhaseModel { zone_um: 50.0, mode: "free".into(), block_jitter: 1.0, block_group: 2, ..PhaseModel::default() }
}

fn det_phase() -> PhaseModel {
    PhaseModel { zone_um: 50.0, mode: "track".into(), chirp: 0.008, ..PhaseModel::default() }
}

fn drive_spec(crit: &str, ph: u8, tie: u8, link: &str) -> (Option<StrategySpec>, String) {
    (Some(StrategySpec { criterion: crit.into(), placeholder: ph, tie }), link.into())
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum BandContent {
    Tag(Vec<serde_json::Value>),
}

#[derive(Clone, Debug)]
pub struct BandOpts {
    pub palette: Option<Vec<Pattern>>,
    pub color_blocks: usize,
    pub sub_blocks: usize,
    pub repeat: u32,
    pub dither_cells: u64,
}

impl Default for BandOpts {
    fn default() -> Self {
        BandOpts { palette: None, color_blocks: 0, sub_blocks: 1, repeat: 12, dither_cells: 0 }
    }
}

#[derive(Clone, Debug)]
pub enum ContentSpec {
    Index,
    Pattern(usize),
    Srgb([f64; 3]),
    Area(Vec<f64>),
    MonoRes(String),
}

impl ContentSpec {
    pub fn to_json(&self) -> serde_json::Value {
        match self {
            ContentSpec::Index => serde_json::json!(["index"]),
            ContentSpec::Pattern(i) => serde_json::json!(["pattern", i]),
            ContentSpec::Srgb(c) => serde_json::json!(["srgb", c]),
            ContentSpec::Area(f) => serde_json::json!(["area", f]),
            ContentSpec::MonoRes(k) => serde_json::json!([k]),
        }
    }
    pub fn kind_name(&self) -> &str {
        match self {
            ContentSpec::Index => "index",
            ContentSpec::Pattern(_) => "pattern",
            ContentSpec::Srgb(_) => "srgb",
            ContentSpec::Area(_) => "area",
            ContentSpec::MonoRes(k) => k.as_str(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct BandDef {
    pub section: String,
    pub name: String,
    pub width_mm: f64,
    pub content: ContentSpec,
    pub phase: PhaseModel,
    pub strategy: Option<StrategySpec>,
    pub link: String,
    pub mark: Option<u32>,
    pub mark_step: f64,
    pub opts: BandOpts,
}

impl BandDef {
    fn simple(section: &str, name: &str, width_mm: f64, content: ContentSpec, phase: PhaseModel) -> Self {
        BandDef {
            section: section.into(),
            name: name.into(),
            width_mm,
            content,
            phase,
            strategy: None,
            link: "continuous".into(),
            mark: None,
            mark_step: MARK_STEP_TURNS,
            opts: BandOpts::default(),
        }
    }
}

fn red_name(code: u32) -> &'static str {
    match code {
        0 => "no phase diversity (free-running)",
        1 => "one phase per DC block, 5.1 um",
        2 => "one per 2 DC blocks, 10.3 um",
        3 => "one per 3 DC blocks, 15.4 um",
        4 => "one per 4 DC blocks, 20.6 um",
        5 => "one per 6 DC blocks, 30.9 um",
        6 => "one per 8 DC blocks, 41.1 um",
        _ => "unknown",
    }
}

pub fn default_bands() -> Vec<BandDef> {
    let div = div_phase();
    let det = det_phase();
    let mut b = vec![BandDef::simple("I", "index 1", 0.6, ContentSpec::Index, div.clone())];
    for (nm, c) in [("R", 0), ("G", 1), ("B", 2), ("dark", 3)] {
        b.push(BandDef::simple("A", &format!("pure {nm}"), 1.0, ContentSpec::Pattern(c), div.clone()));
    }
    for (nm, c) in [
        ("white", [1.0, 1.0, 1.0]),
        ("cyan", [0.0, 1.0, 1.0]),
        ("magenta", [1.0, 0.0, 1.0]),
        ("yellow", [1.0, 1.0, 0.0]),
    ] {
        b.push(BandDef::simple("A", nm, 1.0, ContentSpec::Srgb(c), div.clone()));
    }
    b.push(BandDef::simple("I", "index 2", 0.6, ContentSpec::Index, div.clone()));
    for i in 0..8 {
        let v = (i + 1) as f64 / 8.0;
        b.push(BandDef::simple("B", &format!("grey {}/8", i + 1), 0.5, ContentSpec::Srgb([v, v, v]), div.clone()));
    }
    for (nm, c) in [("red", [1.0, 0.0, 0.0]), ("green", [0.0, 1.0, 0.0]), ("blue", [0.0, 0.0, 1.0])] {
        for i in 0..4 {
            let s = (i + 1) as f64 / 4.0;
            let rgb = [1.0 - s + s * c[0], 1.0 - s + s * c[1], 1.0 - s + s * c[2]];
            b.push(BandDef::simple(
                "B",
                &format!("{nm} saturation {}/4", i + 1),
                1.0 / 3.0,
                ContentSpec::Srgb(rgb),
                div.clone(),
            ));
        }
    }
    b.push(BandDef::simple("I", "index 3", 0.6, ContentSpec::Index, div.clone()));
    let sec_c = [
        (
            "random phase per track on aligned zones (first card)",
            PhaseModel { zone_um: 50.0, track_jitter: 1.0, ..PhaseModel::default() },
        ),
        (
            "random phase per frame, 144 um",
            PhaseModel { zone_um: 50.0, mode: "free".into(), frame_jitter: 1.0, ..PhaseModel::default() },
        ),
        (
            "random phase per 8 DC blocks, 41 um",
            PhaseModel {
                zone_um: 50.0,
                mode: "free".into(),
                block_jitter: 1.0,
                block_group: 8,
                ..PhaseModel::default()
            },
        ),
        (
            "random phase per 4 DC blocks, 21 um",
            PhaseModel {
                zone_um: 50.0,
                mode: "free".into(),
                block_jitter: 1.0,
                block_group: 4,
                ..PhaseModel::default()
            },
        ),
        (
            "random phase per 2 DC blocks, 10 um",
            PhaseModel {
                zone_um: 50.0,
                mode: "free".into(),
                block_jitter: 1.0,
                block_group: 2,
                ..PhaseModel::default()
            },
        ),
        (
            "random phase per DC block, 5 um",
            PhaseModel {
                zone_um: 50.0,
                mode: "free".into(),
                block_jitter: 1.0,
                block_group: 1,
                ..PhaseModel::default()
            },
        ),
    ];
    for (nm, ph) in sec_c {
        b.push(BandDef::simple("C", &format!("G, {nm}"), 0.7, ContentSpec::Pattern(1), ph));
    }
    let sec_d = [
        ("block-end |RDS|, tie -> 0, continuous", drive_spec("end", 0, 0, "continuous")),
        ("block-end |RDS|, tie -> 1", drive_spec("end", 0, 1, "continuous")),
        ("block-end |RDS|, placeholder 1", drive_spec("end", 1, 0, "continuous")),
        ("|RDS| before the next DC bit", drive_spec("pre", 0, 0, "continuous")),
        ("peak |RDS|", drive_spec("peak", 0, 0, "continuous")),
        ("sum of squares", drive_spec("sumsq", 0, 0, "continuous")),
        ("block-end |RDS|, reset at every RUB", drive_spec("end", 0, 0, "reset")),
        ("sum of squares, reset at every RUB", drive_spec("sumsq", 0, 0, "reset")),
    ];
    for (nm, (st, lk)) in sec_d {
        let mut bd =
            BandDef::simple("D", &format!("G deterministic, drive: {nm}"), 0.5, ContentSpec::Pattern(1), det.clone());
        bd.strategy = st;
        bd.link = lk;
        b.push(bd);
    }
    b.push(BandDef::simple(
        "D",
        "G free-running, no diversity",
        0.5,
        ContentSpec::Pattern(1),
        PhaseModel { zone_um: 50.0, mode: "free".into(), ..PhaseModel::default() },
    ));
    b.push(BandDef::simple(
        "D",
        "G aligned zones",
        0.5,
        ContentSpec::Pattern(1),
        PhaseModel { zone_um: 50.0, ..PhaseModel::default() },
    ));
    b.push(BandDef::simple("I", "index 4", 0.6, ContentSpec::Index, div.clone()));
    b.push(BandDef::simple("I", "index 5", 0.0, ContentSpec::Index, div));
    b
}

pub fn red_bands(wavelengths: [f64; 3], runs: usize) -> Vec<BandDef> {
    let red = wavelengths[0].round() as i64;
    let div = div_phase();
    let run_labels = ['A', 'B', 'C'];
    let mut b = vec![BandDef::simple("I", "index 1", 0.6, ContentSpec::Index, div.clone())];
    for run in 0..runs {
        let rlbl = run_labels.get(run).copied().unwrap_or('X');
        for &(code, group) in &RED_LEVELS {
            let phase = match group {
                None => PhaseModel { zone_um: 50.0, mode: "free".into(), ..PhaseModel::default() },
                Some(g) => PhaseModel {
                    zone_um: 50.0,
                    mode: "free".into(),
                    block_jitter: 1.0,
                    block_group: g,
                    ..PhaseModel::default()
                },
            };
            let mut bd = BandDef::simple(
                "L",
                &format!("R{red}, {}, run {rlbl}", red_name(code)),
                RED_WIDTH_MM,
                ContentSpec::Pattern(0),
                phase,
            );
            bd.mark = Some(code);
            b.push(bd);
        }
        b.push(BandDef::simple("I", &format!("index {}", run + 2), 0.6, ContentSpec::Index, div.clone()));
    }
    b
}

fn neutral_frac(l_star: f64) -> Vec<f64> {
    let y = ((l_star + 16.0) / 116.0).powi(3);
    let a = ((y - DARK_Y_FRAC) / (1.0 - DARK_Y_FRAC)).clamp(0.0, 1.0);
    vec![a / 3.0, a / 3.0, a / 3.0, 1.0 - a]
}

const CAL_CC: [(&str, [u8; 3]); 18] = [
    ("dark skin", [115, 82, 68]),
    ("light skin", [194, 150, 130]),
    ("blue sky", [98, 122, 157]),
    ("foliage", [87, 108, 67]),
    ("blue flower", [133, 128, 177]),
    ("bluish green", [103, 189, 170]),
    ("orange", [214, 126, 44]),
    ("purplish blue", [80, 91, 166]),
    ("moderate red", [193, 90, 99]),
    ("purple", [94, 60, 108]),
    ("yellow green", [157, 188, 64]),
    ("orange yellow", [224, 163, 46]),
    ("blue", [56, 61, 150]),
    ("green", [70, 148, 73]),
    ("red", [175, 54, 60]),
    ("yellow", [231, 199, 31]),
    ("magenta", [187, 86, 149]),
    ("cyan", [8, 133, 161]),
];

pub fn cal_bands() -> Vec<BandDef> {
    let div = div_phase();
    let mut patches: Vec<(&str, String, f64, ContentSpec)> = Vec::new();
    for (i, nm) in ["R", "G", "B", "dark (fog)"].iter().enumerate() {
        patches.push(("P", format!("pure {nm}"), 0.8, ContentSpec::Pattern(i)));
    }
    for (i, nm) in ["R", "G", "B"].iter().enumerate() {
        for pct in [25, 50, 75] {
            let mut f = vec![0.0, 0.0, 0.0, 1.0 - pct as f64 / 100.0];
            f[i] = pct as f64 / 100.0;
            patches.push(("D", format!("{nm} {pct} %, dark {} %", 100 - pct), 0.5, ContentSpec::Area(f)));
        }
    }
    for l in [96.0, 81.0, 66.0, 51.0, 36.0] {
        patches.push(("N", format!("neutral L* {}", l as i32), 0.5, ContentSpec::Area(neutral_frac(l))));
    }
    for (nm, f) in [
        ("cyan (G+B)", vec![0.0, 0.5, 0.5, 0.0]),
        ("magenta (R+B)", vec![0.5, 0.0, 0.5, 0.0]),
        ("yellow (R+G)", vec![0.5, 0.5, 0.0, 0.0]),
        ("white (R=G=B)", vec![1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0]),
    ] {
        patches.push(("M", nm.into(), 0.5, ContentSpec::Area(f)));
    }
    for (nm, rgb) in CAL_CC {
        patches.push((
            "C",
            format!("ColorChecker {nm}"),
            0.6,
            ContentSpec::Srgb([rgb[0] as f64 / 255.0, rgb[1] as f64 / 255.0, rgb[2] as f64 / 255.0]),
        ));
    }
    for (i, nm) in ["R", "G", "B", "dark (fog)"].iter().enumerate() {
        patches.push(("P2", format!("pure {nm}, outer repeat"), 0.8, ContentSpec::Pattern(i)));
    }

    let mut b = vec![{
        let mut bd = BandDef::simple("I", "index 1", 0.6, ContentSpec::Index, div.clone());
        bd.mark_step = CAL_MARK_STEP;
        bd
    }];
    let mut code = 0u32;
    let mut seen = Vec::new();
    let mut rings = 1u32;
    for (sec, name, width, content) in patches {
        if !seen.contains(&sec) {
            seen.push(sec);
            if sec == "M" || sec == "P2" {
                rings += 1;
                let mut bd = BandDef::simple("I", &format!("index {rings}"), 0.6, ContentSpec::Index, div.clone());
                bd.mark_step = CAL_MARK_STEP;
                b.push(bd);
            }
        }
        let mut bd = BandDef::simple(sec, &name, width, content, div.clone());
        bd.mark_step = CAL_MARK_STEP;
        if matches!(sec, "P" | "D" | "N" | "M") {
            code += 1;
            bd.mark = Some(code);
        }
        b.push(bd);
    }
    b
}

pub fn cal_bands_mono(wavelength: f64) -> Vec<BandDef> {
    let bright_nm = format!("L{}", wavelength.round() as i64);
    let mdiv = mono_div_phase();
    let mut b = vec![{
        let mut bd = BandDef::simple("I", "index 1", 0.6, ContentSpec::Index, mdiv.clone());
        bd.mark_step = CAL_MARK_STEP;
        bd
    }];
    let mut code = 0u32;
    for (name, idx) in [(bright_nm.as_str(), 0), ("dark (fog)", 1)] {
        code += 1;
        let mut bd = BandDef::simple("P", &format!("pure {name}"), 0.8, ContentSpec::Pattern(idx), mdiv.clone());
        bd.mark = Some(code);
        bd.mark_step = CAL_MARK_STEP;
        b.push(bd);
    }
    for pct in [25, 50, 75] {
        code += 1;
        let f = vec![pct as f64 / 100.0, 1.0 - pct as f64 / 100.0];
        let mut bd = BandDef::simple(
            "D",
            &format!("{bright_nm} {pct} %, dark {} %", 100 - pct),
            0.5,
            ContentSpec::Area(f),
            mdiv.clone(),
        );
        bd.mark = Some(code);
        bd.mark_step = CAL_MARK_STEP;
        b.push(bd);
    }
    let mut idx2 = BandDef::simple("I", "index 2", 0.6, ContentSpec::Index, mdiv.clone());
    idx2.mark_step = CAL_MARK_STEP;
    b.push(idx2);
    for (name, idx) in [(bright_nm.as_str(), 0), ("dark (fog)", 1)] {
        let mut bd =
            BandDef::simple("P2", &format!("pure {name}, outer repeat"), 0.8, ContentSpec::Pattern(idx), mdiv.clone());
        bd.mark_step = CAL_MARK_STEP;
        b.push(bd);
    }
    b
}

// ------------------------------------------------------------------ 5x7 microtext font ----

fn font_5x7(ch: char) -> [&'static str; 7] {
    match ch.to_ascii_uppercase() {
        '0' => ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
        '1' => ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
        '2' => ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
        '3' => ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
        '4' => ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
        '5' => ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
        '6' => ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
        '7' => ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
        '8' => ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
        '9' => ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
        'A' => ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
        'I' => ["01110", "00100", "00100", "00100", "00100", "00100", "01110"],
        'K' => ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
        'M' => ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
        'N' => ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
        'R' => ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
        'U' => ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
        'Y' => ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
        '.' => ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
        '-' => ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
        _ => ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
    }
}

fn render_text(
    mask: &mut [bool],
    nr: usize,
    nt: usize,
    text: &str,
    r0: isize,
    c0: isize,
    sr: usize,
    sc: usize,
    val: bool,
) {
    let sr = sr.max(1);
    let sc = sc.max(1);
    let mut cur_c = c0;
    for ch in text.chars() {
        let glyph = font_5x7(ch);
        for (gy, row_s) in glyph.iter().enumerate() {
            let y0 = r0 + (gy * sr) as isize;
            let y1 = (y0 + sr as isize).min(nr as isize);
            if y1 <= 0 || y0 >= nr as isize {
                continue;
            }
            let y0c = y0.max(0) as usize;
            let y1c = y1 as usize;
            for (gx, b) in row_s.bytes().enumerate() {
                if b == b'1' {
                    let x0 = cur_c + (gx * sc) as isize;
                    let x1 = (x0 + sc as isize).min(nt as isize);
                    if x1 > 0 && x0 < nt as isize {
                        let x0c = x0.max(0) as usize;
                        let x1c = x1 as usize;
                        for y in y0c..y1c {
                            let base = y * nt;
                            for x in x0c..x1c {
                                mask[base + x] = val;
                            }
                        }
                    }
                }
            }
        }
        cur_c += (6 * sc) as isize;
    }
}

#[allow(clippy::too_many_arguments)]
fn stamp_label_um(
    mask: &mut [bool],
    nr: usize,
    nt: usize,
    text: &str,
    cx_um: f64,
    cy_um: f64,
    max_w_um: f64,
    max_h_um: f64,
    row_px_um: f64,
    col_px_um: f64,
    val: bool,
) {
    let w_units = (text.len() * 6).saturating_sub(1).max(1) as f64;
    let h_units = 7.0f64;
    let dot_um = (max_w_um / w_units).min(max_h_um / h_units);
    let sr = (dot_um / row_px_um.max(1e-9)).round().max(1.0) as usize;
    let sc = (dot_um / col_px_um.max(1e-9)).round().max(1.0) as usize;
    let r0 = (cy_um / row_px_um.max(1e-9) - 0.5 * h_units * sr as f64).round() as isize;
    let c0 = (cx_um / col_px_um.max(1e-9) - 0.5 * w_units * sc as f64).round() as isize;
    render_text(mask, nr, nt, text, r0, c0, sr, sc, val);
}

fn flip_rows_vertical(bits: &[bool], nr: usize, nt: usize) -> Vec<bool> {
    let mut out = vec![false; nr * nt];
    for r in 0..nr {
        out[r * nt..(r + 1) * nt].copy_from_slice(&bits[(nr - 1 - r) * nt..(nr - r) * nt]);
    }
    out
}

/// Build polar map `(data_bytes, map_kind, nr, nt, repeat)` for a Section B/C mono band.
pub fn mono_res_target(
    kind: &str,
    r_in_mm: f64,
    r_out_mm: f64,
    geo: &Geometry,
    repeat: u32,
) -> Result<(Vec<u8>, String, usize, usize, u32), String> {
    let r_mid = 0.5 * (r_in_mm + r_out_mm);
    let dr_um = ((r_out_mm - r_in_mm) * 1000.0).max(1.0);
    let sector_arc_um = TAU * r_mid * 1000.0 / repeat.max(1) as f64;
    let pitch_um = geo.pitch_mm(r_mid) * 1000.0;
    let dc_um = WOBBLE_CBS as f64 * geo.cb_nm * 1e-3;

    if kind == "mono-wedge" {
        let mut w = Vec::with_capacity(32);
        for i in 0..16 {
            let v = (i as f64 / 15.0 * 255.0 + 0.5).floor() as u8;
            w.push(v);
            w.push(255 - v);
        }
        return Ok((w, "polar".into(), 1, 16, repeat));
    }

    if kind == "mono-ramp-r2" {
        let nt = 256usize;
        let mut w = Vec::with_capacity(nt * 2);
        for i in 0..nt {
            let x = (i as f64 + 0.5) / nt as f64;
            let t = ((x - 0.1) / 0.8).clamp(0.0, 1.0);
            let v = (t * 255.0 + 0.5).floor() as u8;
            w.push(v);
            w.push(255 - v);
        }
        return Ok((w, "polar".into(), 1, nt, repeat));
    }

    if kind == "mono-ramp-fs" {
        let cell_um = WOBBLE_CBS.max(1) as f64 * geo.cb_nm * 1e-3;
        let nr = ((dr_um / cell_um).round() as usize).clamp(8, 512);
        let nt = ((sector_arc_um / cell_um).ceil() as usize).clamp(128, 8192);
        let mut ramp = vec![0u8; nr * nt];
        for ti in 0..nt {
            let x = (ti as f64 + 0.5) / nt as f64;
            let t = ((x - 0.1) / 0.8).clamp(0.0, 1.0);
            let v = (t * 255.0 + 0.5) as u8;
            for ri in 0..nr {
                ramp[ri * nt + ti] = v;
            }
        }
        let bits = img::floyd_steinberg_bits(&ramp, nt, nr);
        return Ok((img::pack_bits(&bits), "polar-bit".into(), nr, nt, repeat));
    }

    if kind == "mono-rings" {
        let nr = ((dr_um / pitch_um).round() as usize).max(16);
        let half_periods = [40.0, 20.0, 10.0, 5.0, 2.5, 1.28, 0.64];
        let grp_w = dr_um / half_periods.len() as f64;
        let pad = grp_w * 0.12;
        let mut bits = vec![false; nr];
        for ri in 0..nr {
            let r_um = (ri as f64 + 0.5) / nr as f64 * dr_um;
            for (i, &hp) in half_periods.iter().enumerate() {
                let y0 = i as f64 * grp_w + pad;
                let y1 = (i + 1) as f64 * grp_w - pad;
                if r_um >= y0 && r_um < y1 {
                    bits[ri] = (((r_um - y0) / hp).floor() as i64 % 2) == 0;
                    break;
                }
            }
        }
        return Ok((img::pack_bits(&bits), "polar-bit".into(), nr, 1, 1));
    }

    if kind == "mono-angle-bars" || kind == "mono-angle-checker" {
        let nr = ((dr_um / pitch_um).round() as usize).clamp(32, 16384);
        let nt = ((sector_arc_um / (0.125 * dc_um)).ceil() as usize).clamp(240, 65536);
        let r_um: Vec<f64> = (0..nr).map(|r| (r as f64 + 0.5) / nr as f64 * dr_um).collect();
        let a_um: Vec<f64> = (0..nt).map(|c| (c as f64 + 0.5) / nt as f64 * sector_arc_um).collect();
        let r_scale_all: Vec<f64> = r_um.iter().map(|&ru| (r_out_mm - ru * 1e-3) / r_mid.max(1e-6)).collect();
        let row_px_um = dr_um / nr as f64;
        let col_px_um = sector_arc_um / nt as f64;
        let mut bits = vec![false; nr * nt];

        if kind == "mono-angle-bars" {
            let angles: Vec<i32> = (0..=90).step_by(5).collect();
            let m_left = sector_arc_um * 0.045;
            let m_right = sector_arc_um * 0.020;
            let col_span = (sector_arc_um - m_left - m_right) / angles.len() as f64;
            let r_lbl_end = 0.15 * dr_um;
            for (i, &deg) in angles.iter().enumerate() {
                let cx = m_left + (i as f64 + 0.5) * col_span;
                stamp_label_um(
                    &mut bits,
                    nr,
                    nt,
                    &deg.to_string(),
                    cx,
                    0.5 * r_lbl_end,
                    0.72 * col_span,
                    0.72 * r_lbl_end,
                    row_px_um,
                    col_px_um,
                    true,
                );
            }
            let rows_spec = [
                (2.0 * dc_um, "10", 200.0, 0.17, 0.49),
                (dc_um, "5", 160.0, 0.50, 0.75),
                (0.5 * dc_um, "2.5", 140.0, 0.76, 0.98),
            ];
            for &(_, lbl, _, y0f, y1f) in &rows_spec {
                stamp_label_um(
                    &mut bits,
                    nr,
                    nt,
                    lbl,
                    0.5 * m_left,
                    0.5 * (y0f + y1f) * dr_um,
                    0.78 * m_left,
                    (0.50 * (y1f - y0f) * dr_um).min(150.0),
                    row_px_um,
                    col_px_um,
                    true,
                );
            }
            for (i, &deg) in angles.iter().enumerate() {
                let cx = m_left + (i as f64 + 0.5) * col_span;
                let col_x0 = m_left + (i as f64 + 0.06) * col_span;
                let col_x1 = m_left + (i as f64 + 0.94) * col_span;
                let th = (deg as f64).to_radians();
                let (sin_t, cos_t) = th.sin_cos();
                for &(hp, _, line_len_um, y0f, y1f) in &rows_spec {
                    let sy0 = y0f * dr_um;
                    let sy1 = y1f * dr_um;
                    let cy = 0.5 * (sy0 + sy1);
                    let w_box: f64 = 19.0 * hp;
                    let l_box = w_box.max(line_len_um);
                    let half_x =
                        (0.5 * (w_box * sin_t.abs() + l_box * cos_t.abs()) + col_px_um) * (r_mid / r_in_mm.max(1e-6));
                    let half_y = 0.5 * (w_box * cos_t.abs() + l_box * sin_t.abs()) + row_px_um;
                    let r0 = r_um.partition_point(|&v| v < sy0.max(cy - half_y));
                    let r1 = r_um.partition_point(|&v| v <= sy1.min(cy + half_y));
                    let c0 = a_um.partition_point(|&v| v < col_x0.max(cx - half_x));
                    let c1 = a_um.partition_point(|&v| v <= col_x1.min(cx + half_x));
                    if r1 <= r0 || c1 <= c0 {
                        continue;
                    }
                    for r in r0..r1 {
                        let dy = cy - r_um[r];
                        let rs = r_scale_all[r];
                        let row_off = r * nt;
                        for c in c0..c1 {
                            let dx = (a_um[c] - cx) * rs;
                            let u = -dx * sin_t + dy * cos_t;
                            let v = dx * cos_t + dy * sin_t;
                            let u_pos = u + 0.5 * w_box;
                            if u_pos >= 0.0
                                && u_pos < w_box
                                && v.abs() <= 0.5 * l_box
                                && ((u_pos / hp).floor() as i64 % 2) == 0
                            {
                                bits[row_off + c] = true;
                            }
                        }
                    }
                }
            }
            return Ok((img::pack_bits(&flip_rows_vertical(&bits, nr, nt)), "polar-bit".into(), nr, nt, repeat));
        }

        // mono-angle-checker
        let angles: Vec<i32> = (0..=45).step_by(5).collect();
        let m_left = sector_arc_um * 0.045;
        let m_right = sector_arc_um * 0.025;
        let col_span = (sector_arc_um - m_left - m_right) / angles.len() as f64;
        let col_gap = col_span * 0.08;
        let r_lbl_end = 0.16 * dr_um;
        for (i, &deg) in angles.iter().enumerate() {
            let cx = m_left + (i as f64 + 0.5) * col_span;
            stamp_label_um(
                &mut bits,
                nr,
                nt,
                &deg.to_string(),
                cx,
                0.5 * r_lbl_end,
                0.72 * col_span,
                0.72 * r_lbl_end,
                row_px_um,
                col_px_um,
                true,
            );
        }
        let checker_pitches = [(20.0, "20"), (2.0 * dc_um, "10"), (dc_um, "5"), (0.5 * dc_um, "2.5")];
        let row_span = (0.96 - 0.18) * dr_um / checker_pitches.len() as f64;
        let row_gap = row_span * 0.10;
        for (k, &(hp, lbl)) in checker_pitches.iter().enumerate() {
            let ry0 = 0.18 * dr_um + k as f64 * row_span + row_gap;
            let ry1 = 0.18 * dr_um + (k + 1) as f64 * row_span - row_gap;
            let cy = 0.5 * (ry0 + ry1);
            stamp_label_um(
                &mut bits,
                nr,
                nt,
                lbl,
                0.5 * m_left,
                cy,
                0.78 * m_left,
                (0.55 * (ry1 - ry0)).min(150.0),
                row_px_um,
                col_px_um,
                true,
            );
            let r0 = r_um.partition_point(|&v| v < ry0);
            let r1 = r_um.partition_point(|&v| v <= ry1);
            if r1 <= r0 {
                continue;
            }
            for (i, &deg) in angles.iter().enumerate() {
                let x0 = m_left + i as f64 * col_span + col_gap;
                let x1 = m_left + (i + 1) as f64 * col_span - col_gap;
                let c0 = a_um.partition_point(|&v| v < x0);
                let c1 = a_um.partition_point(|&v| v <= x1);
                if c1 <= c0 {
                    continue;
                }
                let cx = 0.5 * (x0 + x1);
                let (sin_t, cos_t) = (deg as f64).to_radians().sin_cos();
                for r in r0..r1 {
                    let dy = cy - r_um[r];
                    let rs = r_scale_all[r];
                    let row_off = r * nt;
                    for c in c0..c1 {
                        let dx = (a_um[c] - cx) * rs;
                        let u = dx * cos_t + dy * sin_t;
                        let v = -dx * sin_t + dy * cos_t;
                        let s = (u / hp).floor() as i64 + (v / hp).floor() as i64;
                        bits[row_off + c] = s.rem_euclid(2) == 0;
                    }
                }
            }
        }
        return Ok((img::pack_bits(&flip_rows_vertical(&bits, nr, nt)), "polar-bit".into(), nr, nt, repeat));
    }

    let pitches = [80.0, 40.0, 20.0, 2.0 * dc_um, dc_um, 0.5 * dc_um];
    let labels = ["80", "40", "20", "10", "5", "2.5"];

    if kind == "mono-bars" || kind == "mono-checker" {
        let is_bars = kind == "mono-bars";
        let nr = if is_bars {
            ((dr_um / 2.0).round() as usize).clamp(32, 2048)
        } else {
            ((dr_um / (2.0 * pitch_um)).round() as usize).clamp(32, 8192)
        };
        let nt = if is_bars {
            ((sector_arc_um / (0.0625 * dc_um)).ceil() as usize).clamp(240, 131072)
        } else {
            ((sector_arc_um / (0.125 * dc_um)).ceil() as usize).clamp(240, 65536)
        };
        let r_um: Vec<f64> = (0..nr).map(|r| (r as f64 + 0.5) / nr as f64 * dr_um).collect();
        let a_um: Vec<f64> = (0..nt).map(|c| (c as f64 + 0.5) / nt as f64 * sector_arc_um).collect();
        let r_row_mm: Vec<f64> =
            r_um.iter().map(|&ru| if is_bars { r_out_mm - ru * 1e-3 } else { r_in_mm + ru * 1e-3 }).collect();
        let mut bits = vec![false; nr * nt];
        let m_arc = sector_arc_um * 0.08;
        let col_span = (sector_arc_um - 2.0 * m_arc) / pitches.len() as f64;
        let col_gap = col_span * 0.10;
        let row_px_um = dr_um / nr as f64;
        let col_px_um = sector_arc_um / nt as f64;
        for (i, (&hp, &lbl)) in pitches.iter().zip(labels.iter()).enumerate() {
            let x0 = m_arc + i as f64 * col_span + col_gap;
            let x1 = m_arc + (i + 1) as f64 * col_span - col_gap;
            let c0 = a_um.partition_point(|&v| v < x0);
            let c1 = a_um.partition_point(|&v| v < x1);
            if c1 <= c0 {
                continue;
            }
            let cx_col = 0.5 * (x0 + x1);
            if is_bars {
                let r_lbl_end = 0.30 * dr_um;
                let r_bar_start = 0.36 * dr_um;
                let r_bar_end = 0.94 * dr_um;
                let lbl_w_chars = (lbl.len() * 6 - 1).max(1) as f64;
                let sc = (((x1 - x0) * 0.55 / (lbl_w_chars * col_px_um).max(1.0)) as usize).max(1);
                let sr = (((r_lbl_end * 0.72) / (7.0 * row_px_um)) as usize).max(1);
                let char_r0 = (((r_lbl_end - 7.0 * sr as f64 * row_px_um) * 0.5 / row_px_um) as isize).max(1);
                let char_c0 =
                    ((0.5 * (x0 + x1) / sector_arc_um) * nt as f64 - 0.5 * lbl_w_chars * sc as f64).round() as isize;
                render_text(&mut bits, nr, nt, lbl, char_r0, char_c0, sr, sc, true);
                let r0 = r_um.partition_point(|&v| v < r_bar_start);
                let r1 = r_um.partition_point(|&v| v < r_bar_end);
                for r in r0..r1 {
                    let rs = r_row_mm[r] / r_mid.max(1e-6);
                    let row_off = r * nt;
                    for c in c0..c1 {
                        let dx = (a_um[c] - cx_col) * rs;
                        let q = ((dx + 0.5 * (x1 - x0)) / hp).floor() as i64;
                        bits[row_off + c] = q.rem_euclid(2) == 0;
                    }
                }
            } else {
                let r0 = r_um.partition_point(|&v| v < 0.08 * dr_um);
                let r1 = r_um.partition_point(|&v| v < 0.92 * dr_um);
                for r in r0..r1 {
                    let rs = r_row_mm[r] / r_mid.max(1e-6);
                    let rr = ((r_um[r] - 0.08 * dr_um) / hp).floor() as i64;
                    let row_off = r * nt;
                    for c in c0..c1 {
                        let dx = (a_um[c] - cx_col) * rs;
                        let cc = ((dx + 0.5 * (x1 - x0)) / hp).floor() as i64;
                        bits[row_off + c] = (rr + cc).rem_euclid(2) == 0;
                    }
                }
            }
        }
        let final_bits = if is_bars { flip_rows_vertical(&bits, nr, nt) } else { bits };
        return Ok((img::pack_bits(&final_bits), "polar-bit".into(), nr, nt, repeat));
    }

    if kind == "mono-star-text" {
        let nr = ((dr_um / (2.0 * pitch_um)).round() as usize).clamp(32, 8192);
        let nt = ((sector_arc_um / (0.125 * dc_um)).ceil() as usize).clamp(240, 65536);
        let r_um: Vec<f64> = (0..nr).map(|r| (r as f64 + 0.5) / nr as f64 * dr_um).collect();
        let a_um: Vec<f64> = (0..nt).map(|c| (c as f64 + 0.5) / nt as f64 * sector_arc_um).collect();
        let r_row_mm: Vec<f64> = r_um.iter().map(|&ru| r_out_mm - ru * 1e-3).collect();
        let mut bits = vec![false; nr * nt];
        let row_px_um = dr_um / nr as f64;
        let col_px_um = sector_arc_um / nt as f64;

        let cx_um = sector_arc_um * 0.28;
        let cy_um = dr_um * 0.50;
        let r_star = (dr_um * 0.44).min(sector_arc_um * 0.20);
        let half_x_s = (r_star + col_px_um) * (r_mid / r_in_mm.max(1e-6));
        let r0 = r_um.partition_point(|&v| v < cy_um - r_star - row_px_um);
        let r1 = r_um.partition_point(|&v| v <= cy_um + r_star + row_px_um);
        let c0 = a_um.partition_point(|&v| v < cx_um - half_x_s);
        let c1 = a_um.partition_point(|&v| v <= cx_um + half_x_s);
        let r_inner_s = (r_star * 0.05).min(12.0);
        for r in r0..r1 {
            let dy = r_um[r] - cy_um;
            let rs = r_row_mm[r] / r_mid.max(1e-6);
            let row_off = r * nt;
            for c in c0..c1 {
                let dx = (a_um[c] - cx_um) * rs;
                let rad = dx.hypot(dy);
                if rad <= r_star && rad >= r_inner_s {
                    let ang = (dy.atan2(dx) / TAU).rem_euclid(1.0);
                    bits[row_off + c] = ((ang * 72.0).floor() as i64 % 2) == 0;
                }
            }
        }

        let rx0 = (nt as f64 * 0.52).round() as usize;
        let rx1 = (nt as f64 * 0.94).round() as usize;
        let sr_big = ((0.16 * dr_um / (7.0 * row_px_um)).round() as usize).max(1);
        let mut sc_big = ((sr_big as f64 * row_px_um / col_px_um).round() as usize).max(1);
        let cap_big = ((rx1.saturating_sub(rx0 + 2)) as f64 * 0.92 / ("RAYINK 2.5UM".len() * 6) as f64) as usize;
        sc_big = sc_big.min(cap_big.max(1));
        let sr_sm = (sr_big / 2).max(1);
        let cap_sm = ((rx1.saturating_sub(rx0 + 2)) as f64 * 0.92 / ("5UM 2.5UM".len() * 6) as f64) as usize;
        let sc_sm = (sc_big / 2).max(1).min(cap_sm.max(1));
        render_text(&mut bits, nr, nt, "RAYINK 2.5UM", (nr as f64 * 0.06) as isize, rx0 as isize, sr_big, sc_big, true);
        render_text(&mut bits, nr, nt, "5UM 2.5UM", (nr as f64 * 0.30) as isize, rx0 as isize, sr_sm, sc_sm, true);

        let y_neg0 = (nr as f64 * 0.52).round() as usize;
        let y_neg1 = (nr as f64 * 0.96).round() as usize;
        if y_neg1 > y_neg0 && rx1 > rx0 {
            for y in y_neg0..y_neg1 {
                for x in rx0..rx1 {
                    bits[y * nt + x] = true;
                }
            }
            render_text(
                &mut bits,
                nr,
                nt,
                "RAYINK 2.5UM",
                (nr as f64 * 0.56) as isize,
                (rx0 + sc_big) as isize,
                sr_big,
                sc_big,
                false,
            );
            render_text(
                &mut bits,
                nr,
                nt,
                "5UM 2.5UM",
                (nr as f64 * 0.80) as isize,
                (rx0 + sc_big) as isize,
                sr_sm,
                sc_sm,
                false,
            );
        }
        return Ok((img::pack_bits(&flip_rows_vertical(&bits, nr, nt)), "polar-bit".into(), nr, nt, repeat));
    }

    Err(format!("unknown mono target kind: {kind}"))
}

#[allow(clippy::too_many_arguments)]
pub fn mono_bands(
    k: f64,
    wavelength: f64,
    dark_period: f64,
    cb_nm: f64,
    geo: Option<&Geometry>,
    lba0_psn: u32,
    user_clusters: Option<u64>,
    r_in: f64,
    r_out: f64,
    scale: f64,
) -> Result<Vec<BandDef>, String> {
    let pal_main = art::mono_patterns_for(k, wavelength, dark_period, cb_nm);
    let mdiv = mono_div_phase();
    let wl_i = wavelength.round() as i64;
    let mk =
        |sec: &str, name: &str, w: f64, content: ContentSpec, phase: PhaseModel, mark: Option<u32>, opts: BandOpts| {
            BandDef {
                section: sec.into(),
                name: name.into(),
                width_mm: w,
                content,
                phase,
                strategy: None,
                link: "continuous".into(),
                mark,
                mark_step: MARK_STEP_TURNS,
                opts,
            }
        };
    let pal_opts = |pal: Vec<Pattern>| BandOpts { palette: Some(pal), ..BandOpts::default() };
    let b_opts = BandOpts { palette: Some(pal_main.clone()), color_blocks: 1, repeat: 12, ..BandOpts::default() };
    let c_opts = BandOpts {
        palette: Some(pal_main.clone()),
        color_blocks: 1,
        sub_blocks: 23,
        repeat: 12,
        ..BandOpts::default()
    };

    let all_bands = vec![
        mk("I", "index 1", 0.5, ContentSpec::Index, mdiv.clone(), None, pal_opts(pal_main.clone())),
        mk(
            "A",
            "L535, bg=2 (10.3 um)",
            0.6,
            ContentSpec::Pattern(0),
            mdiv.clone(),
            Some(0),
            pal_opts(art::mono_patterns_for(k, 535.0, dark_period, cb_nm)),
        ),
        mk(
            "A",
            &format!("L{wl_i}, bg=2 (10.3 um)"),
            0.6,
            ContentSpec::Pattern(0),
            mdiv.clone(),
            Some(1),
            pal_opts(pal_main.clone()),
        ),
        mk(
            "A",
            "L570, bg=2 (10.3 um)",
            0.6,
            ContentSpec::Pattern(0),
            mdiv.clone(),
            Some(2),
            pal_opts(art::mono_patterns_for(k, 570.0, dark_period, cb_nm)),
        ),
        mk(
            "A",
            &format!("L{wl_i}, bg=1 (5.1 um)"),
            0.6,
            ContentSpec::Pattern(0),
            PhaseModel {
                zone_um: 50.0,
                mode: "free".into(),
                block_jitter: 1.0,
                block_group: 1,
                ..PhaseModel::default()
            },
            Some(3),
            pal_opts(pal_main.clone()),
        ),
        mk(
            "A",
            &format!("K dark 7.0 cb ({} nm)", (k * 7.0 * cb_nm).round() as i64),
            0.6,
            ContentSpec::Pattern(1),
            mdiv.clone(),
            Some(4),
            pal_opts(art::mono_patterns_for(k, wavelength, 7.0, cb_nm)),
        ),
        mk(
            "A",
            &format!("K dark 6.0 cb ({} nm)", (k * 6.0 * cb_nm).round() as i64),
            0.6,
            ContentSpec::Pattern(1),
            mdiv.clone(),
            Some(5),
            pal_opts(art::mono_patterns_for(k, wavelength, 6.0, cb_nm)),
        ),
        mk(
            "A",
            &format!("L{wl_i}, bg=4 (20.6 um)"),
            0.6,
            ContentSpec::Pattern(0),
            PhaseModel {
                zone_um: 50.0,
                mode: "free".into(),
                block_jitter: 1.0,
                block_group: 4,
                ..PhaseModel::default()
            },
            Some(6),
            pal_opts(pal_main.clone()),
        ),
        mk(
            "A",
            &format!("L{wl_i}, bg=off (free)"),
            0.6,
            ContentSpec::Pattern(0),
            PhaseModel { zone_um: 50.0, mode: "free".into(), ..PhaseModel::default() },
            Some(7),
            pal_opts(pal_main.clone()),
        ),
        mk(
            "B",
            "16-step grey wedge (0..100%)",
            0.8,
            ContentSpec::MonoRes("mono-wedge".into()),
            mdiv.clone(),
            None,
            b_opts.clone(),
        ),
        mk(
            "B",
            "grey ramp: R2 dither (u8)",
            0.6,
            ContentSpec::MonoRes("mono-ramp-r2".into()),
            mdiv.clone(),
            None,
            b_opts.clone(),
        ),
        mk(
            "B",
            "grey ramp: Floyd-Steinberg (1-bit)",
            0.6,
            ContentSpec::MonoRes("mono-ramp-fs".into()),
            mdiv.clone(),
            None,
            b_opts,
        ),
        mk("I", "index 2", 0.5, ContentSpec::Index, mdiv.clone(), None, pal_opts(pal_main.clone())),
        mk(
            "C",
            "scale + tangential bars (80..2.57 um)",
            1.2,
            ContentSpec::MonoRes("mono-bars".into()),
            mdiv.clone(),
            None,
            c_opts.clone(),
        ),
        mk(
            "C",
            "radial fine rings (40..0.64 um)",
            1.2,
            ContentSpec::MonoRes("mono-rings".into()),
            mdiv.clone(),
            None,
            BandOpts { palette: Some(pal_main.clone()), color_blocks: 1, repeat: 1, ..BandOpts::default() },
        ),
        mk(
            "C",
            "Siemens star + pos/neg microtext",
            1.4,
            ContentSpec::MonoRes("mono-star-text".into()),
            mdiv.clone(),
            None,
            c_opts.clone(),
        ),
        mk(
            "C",
            "rotated checkerboards (0..45 deg, 5 deg)",
            1.4,
            ContentSpec::MonoRes("mono-angle-checker".into()),
            mdiv.clone(),
            None,
            c_opts.clone(),
        ),
        mk(
            "C",
            "angled 10-line sets (0..90 deg, 5 deg)",
            1.5,
            ContentSpec::MonoRes("mono-angle-bars".into()),
            mdiv.clone(),
            None,
            c_opts,
        ),
        mk("I", "index 3", 0.5, ContentSpec::Index, mdiv.clone(), None, pal_opts(pal_main.clone())),
    ];

    if scale >= 0.99 {
        if let (Some(g), Some(uc)) = (geo, user_clusters) {
            let off = zone_offset(lba0_psn)?;
            let r_first = g.radius_of_cluster(off as f64);
            let r_last = g.radius_of_cluster((off + uc) as f64);
            let r_start = if r_in > 0.0 { r_in.max(r_first) } else { r_first };
            let r_limit = if r_out > 0.0 { r_out.min(r_last) } else { r_last };
            let zones = preview::dark_arc_zones(g, r_start, r_limit, 1.25, 0.55);
            let mut rem_after = vec![0.0; all_bands.len()];
            let mut acc = 0.0;
            for i in (0..all_bands.len()).rev() {
                rem_after[i] = acc;
                acc += all_bands[i].width_mm;
            }
            let mut out_bands = Vec::with_capacity(all_bands.len() + 4);
            let mut r_cur = r_start;
            for (i, band) in all_bands.into_iter().enumerate() {
                let w = band.width_mm;
                let is_sensitive = matches!(band.section.as_str(), "A" | "B" | "C")
                    && !matches!(band.content, ContentSpec::Pattern(1));
                if is_sensitive {
                    loop {
                        let hit = zones
                            .iter()
                            .filter(|z| r_cur < z.r_hi - 1e-6 && r_cur + w > z.r_lo + 1e-6)
                            .min_by(|a, b| a.r_hi.partial_cmp(&b.r_hi).unwrap());
                        let Some(z) = hit else { break };
                        let guard_w = z.r_hi - r_cur;
                        if guard_w <= 0.05 || (r_cur + guard_w + w + rem_after[i]) > r_limit + 1e-6 {
                            break;
                        }
                        out_bands.push(mk(
                            "G",
                            &format!("dark arc guard ({})", z.label),
                            guard_w,
                            ContentSpec::Pattern(1),
                            mdiv.clone(),
                            None,
                            pal_opts(pal_main.clone()),
                        ));
                        r_cur += guard_w;
                    }
                }
                out_bands.push(band);
                r_cur += w;
            }
            return Ok(out_bands);
        }
    }
    Ok(all_bands)
}

#[derive(Clone, Debug, Serialize)]
pub struct CardBandInfo {
    pub section: String,
    pub name: String,
    pub r_in_mm: f64,
    pub r_out_mm: f64,
    pub first_cluster: u64,
    pub clusters: u64,
    pub content: serde_json::Value,
    pub phase: PhaseModel,
    pub mark: Option<u32>,
    pub mark_step: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weights: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub job: Option<Job>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gen: Option<gen::GenStats>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verify: Option<serde_json::Value>,
}

#[derive(Clone, Debug, Serialize)]
pub struct CardInfo {
    pub image: String,
    pub clusters: u64,
    pub lba0_psn: u32,
    pub geometry: Geometry,
    #[serde(rename = "K")]
    pub k: f64,
    pub palette: Vec<Pattern>,
    pub index_spokes_turns: Vec<f64>,
    pub bands: Vec<CardBandInfo>,
}

fn weights_4(frac: &[f64]) -> Vec<u8> {
    let mut w: Vec<i64> = frac.iter().map(|&x| (255.0 * x + 0.5).floor() as i64).collect();
    for v in &mut w[..3] {
        *v = (*v).clamp(0, 255);
    }
    w[3] = 255 - w[..3].iter().sum::<i64>();
    while w[3] < 0 {
        let mut mx_i = 0;
        for i in 1..3 {
            if w[i] > w[mx_i] {
                mx_i = i;
            }
        }
        w[mx_i] -= 1;
        w[3] += 1;
    }
    w.into_iter().map(|v| v as u8).collect()
}

fn mark_map(code: u32, base: &[u8], step: f64) -> Vec<u8> {
    let n_pat = base.len();
    let mut out = Vec::with_capacity(INDEX_NT * n_pat);
    let a0 = code as f64 * step;
    for i in 0..INDEX_NT {
        let az = (i as f64 + 0.5) / INDEX_NT as f64;
        let d = ((az - a0 + 0.5).rem_euclid(1.0) - 0.5).abs();
        if d <= MARK_HALF_WIDTH {
            for k in 0..n_pat {
                out.push(if k + 1 == n_pat { 255 } else { 0 });
            }
        } else {
            out.extend_from_slice(base);
        }
    }
    out
}

fn index_map(n_pat: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(INDEX_NT * n_pat);
    if n_pat == 2 {
        let spokes = [(0.0, 2.5 / 360.0), (0.25, 1.2 / 360.0), (0.5, 1.2 / 360.0), (0.75, 1.2 / 360.0)];
        for i in 0..INDEX_NT {
            let az = (i as f64 + 0.5) / INDEX_NT as f64;
            let mut hit = false;
            for &(a0, hw) in &spokes {
                if ((az - a0 + 0.5).rem_euclid(1.0) - 0.5).abs() <= hw {
                    hit = true;
                    break;
                }
            }
            if hit {
                out.extend_from_slice(&[255, 0]);
            } else {
                out.extend_from_slice(&[0, 255]);
            }
        }
    } else {
        for i in 0..INDEX_NT {
            let az = (i as f64 + 0.5) / INDEX_NT as f64;
            let mut px = [0u8, 0, 0, 255];
            for &(a0, wts) in &INDEX_SPOKES {
                if ((az - a0 + 0.5).rem_euclid(1.0) - 0.5).abs() <= INDEX_HALF_WIDTH {
                    px = wts;
                }
            }
            out.extend_from_slice(&px);
        }
    }
    out
}

pub fn layout(
    geo: &Geometry,
    lba0_psn: u32,
    user_clusters: u64,
    defs: &[BandDef],
    r_in: f64,
    r_out: f64,
    min_last_mm: f64,
    scale: f64,
) -> Result<Vec<CardBandInfo>, String> {
    let off = zone_offset(lba0_psn)?;
    let r_first = geo.radius_of_cluster(off as f64);
    let r_last = geo.radius_of_cluster((off + user_clusters) as f64);
    let mut r = if r_in > 0.0 { r_in.max(r_first) } else { r_first };
    let fixed: f64 = defs.iter().map(|b| b.width_mm).sum::<f64>() * scale;
    let req_last = if defs.last().is_some_and(|b| b.width_mm <= 0.0) { min_last_mm * scale } else { 0.0 };
    let r_end = if r_out > 0.0 {
        r_out.min(r_last)
    } else if (scale - 1.0).abs() < 1e-12 {
        r_last
    } else {
        (r + fixed + req_last).min(r_last)
    };
    if r + fixed + req_last > r_end + 1e-9 {
        return Err(format!("the card needs {:.2} mm, only {:.2} mm available", fixed + req_last, r_end - r));
    }
    let mut out = Vec::with_capacity(defs.len());
    let mut c0 = ((geo.cluster_of_radius(r) - 1e-9).ceil() as i64 - off as i64).max(0) as u64;
    for b in defs {
        let r1 = if b.width_mm > 0.0 { r + b.width_mm * scale } else { r_end };
        let c1 = (((geo.cluster_of_radius(r1) - 1e-9).ceil() as i64 - off as i64).max(0) as u64).min(user_clusters);
        out.push(CardBandInfo {
            section: b.section.clone(),
            name: b.name.clone(),
            r_in_mm: geo.radius_of_cluster((off + c0) as f64),
            r_out_mm: geo.radius_of_cluster((off + c1) as f64),
            first_cluster: c0,
            clusters: c1.saturating_sub(c0),
            content: b.content.to_json(),
            phase: b.phase.clone(),
            mark: b.mark,
            mark_step: b.mark_step,
            weights: None,
            job: None,
            gen: None,
            verify: None,
        });
        r = r1;
        c0 = c1;
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn build(
    out: &str,
    geo: &Geometry,
    lba0_psn: u32,
    user_clusters: u64,
    k: f64,
    palette: &[Pattern],
    light: &str,
    lock: &LockSpec,
    workdir: &Path,
    defs: &[BandDef],
    r_in: f64,
    r_out: f64,
    threads: usize,
    do_verify: bool,
    min_last_mm: f64,
    scale: f64,
    layout_only: bool,
    finish_mode: FinishMode,
    finish_chain: usize,
    batch_clusters: usize,
    fast: bool,
) -> Result<CardInfo, String> {
    let mut plan = layout(geo, lba0_psn, user_clusters, defs, r_in, r_out, min_last_mm, scale)?;
    let total_cl = plan.last().map(|b| b.first_cluster + b.clusters).unwrap_or(0);
    let mut info = CardInfo {
        image: out.into(),
        clusters: total_cl,
        lba0_psn,
        geometry: geo.clone(),
        k,
        palette: palette.to_vec(),
        index_spokes_turns: INDEX_SPOKES.iter().map(|s| s.0).collect(),
        bands: Vec::new(),
    };
    if layout_only {
        info.bands = plan;
        let json_path = format!("{out}.card.json");
        if let Some(p) = Path::new(&json_path).parent() {
            if !p.as_os_str().is_empty() {
                let _ = fs::create_dir_all(p);
            }
        }
        fs::write(&json_path, serde_json::to_string_pretty(&info).unwrap())
            .map_err(|e| format!("write {json_path}: {e}"))?;
        return Ok(info);
    }

    let side = format!("{out}.card");
    fs::create_dir_all(&side).map_err(|e| format!("mkdir {side}: {e}"))?;
    fs::File::create(out).map_err(|e| format!("create {out}: {e}"))?;
    let mut cal_geo = Geometry::nominal();
    cal_geo.r0_mm = DATA_ZONE_R0_MM;
    cal_geo.track_pitch_um = TRACK_PITCH_NM / 1000.0;
    cal_geo.cb_nm = geo.cb_nm;
    let mut mixers: HashMap<String, PaletteMixer> = HashMap::new();
    let total_work: u64 = plan.iter().map(|b| b.clusters).sum();
    let mut done = 0u64;

    let plan_len = plan.len();
    for (i, (bi, def)) in plan.iter_mut().zip(defs.iter()).enumerate() {
        let b_pal = def.opts.palette.as_deref().unwrap_or(palette);
        let n_pat = b_pal.len();
        println!(
            "[{:2}/{}] r = {:.3} .. {:.3} mm  {:6} clusters  {}: {}",
            i + 1,
            plan_len,
            bi.r_in_mm,
            bi.r_out_mm,
            bi.clusters,
            bi.section,
            bi.name
        );
        if bi.clusters == 0 {
            continue;
        }
        let mut phase = def.phase.clone();
        phase.zone_um = 50.0;
        phase.seed = (i + 1) as u64;
        if fast && phase.block_jitter > 0.0 && phase.mode == "free" && phase.block_phi_bins == 0 {
            phase.block_phi_bins = 8;
        }
        let strat = def.strategy.clone().unwrap_or_default();
        let map_path = Path::new(&side).join(format!("{i:02}.map"));
        let map_path_s = map_path.to_string_lossy().into_owned();
        let mut map_spec = MapSpec {
            path: map_path_s.clone(),
            kind: String::new(),
            nr: 1,
            nt: 1,
            repeat: 0,
            w: 0,
            h: 0,
            r_in_mm: 0.0,
            r_out_mm: 100.0,
            r_fit_mm: 0.0,
            mirror: false,
            rotate_turns: 0.0,
        };
        match &def.content {
            ContentSpec::Pattern(pi) => {
                let mut base = vec![0u8; n_pat];
                base[*pi] = 255;
                let data = match def.mark {
                    None => base.clone(),
                    Some(code) => {
                        map_spec.nt = INDEX_NT;
                        mark_map(code, &base, def.mark_step)
                    }
                };
                bi.weights = Some(serde_json::json!(&data[..n_pat]));
                fs::write(&map_path, data).map_err(|e| format!("write {map_path_s}: {e}"))?;
            }
            ContentSpec::Area(f) => {
                let base = if n_pat == 4 { weights_4(f) } else { art::fractions_to_weights(f) };
                let data = match def.mark {
                    None => base.clone(),
                    Some(code) => {
                        map_spec.nt = INDEX_NT;
                        mark_map(code, &base, def.mark_step)
                    }
                };
                bi.weights = Some(serde_json::json!(&data[..n_pat]));
                fs::write(&map_path, data).map_err(|e| format!("write {map_path_s}: {e}"))?;
            }
            ContentSpec::Index => {
                let data = index_map(n_pat);
                map_spec.nt = INDEX_NT;
                bi.weights = Some(serde_json::json!("index"));
                fs::write(&map_path, data).map_err(|e| format!("write {map_path_s}: {e}"))?;
            }
            ContentSpec::MonoRes(mkind) => {
                let (data, kind_s, nr, nt, rep) =
                    mono_res_target(mkind, bi.r_in_mm, bi.r_out_mm, geo, def.opts.repeat)?;
                fs::write(&map_path, data).map_err(|e| format!("write {map_path_s}: {e}"))?;
                bi.weights = Some(serde_json::json!(format!("{kind_s}({nr}x{nt}x{rep})")));
                map_spec.kind = kind_s;
                map_spec.nr = nr;
                map_spec.nt = nt;
                map_spec.repeat = rep;
                map_spec.r_in_mm = bi.r_in_mm;
                map_spec.r_out_mm = bi.r_out_mm;
            }
            ContentSpec::Srgb(rgb) => {
                let key = serde_json::to_string(&(b_pal, &def.phase, &def.strategy)).unwrap();
                if !mixers.contains_key(&key) {
                    let mut cphase = def.phase.clone();
                    cphase.zone_um = 50.0;
                    let cal = art::calibrate_palette(b_pal, k, &cal_geo, lock, &strat, light, workdir, 12, &cphase)?;
                    let mx = art::mixer_from_calibration(&cal, light, 1.0)?;
                    mixers.insert(key.clone(), mx);
                }
                let mx = mixers.get(&key).unwrap();
                let wts = art::fractions_to_weights(&mx.fractions_srgb(*rgb));
                bi.weights = Some(serde_json::json!(wts));
                fs::write(&map_path, wts).map_err(|e| format!("write {map_path_s}: {e}"))?;
            }
        }

        let mut dither_cells = if def.opts.dither_cells > 0 { def.opts.dither_cells } else { 4096 };
        if def.opts.color_blocks > 0 && map_spec.nt > 1 && def.opts.dither_cells == 0 {
            let sub_div = def.opts.sub_blocks.max(1);
            let cell_len_um = (def.opts.color_blocks * WOBBLE_CBS) as f64 * geo.cb_nm * 1e-3 / sub_div as f64;
            dither_cells = ((TAU * bi.r_out_mm * 1000.0 / cell_len_um).ceil() as u64).max(4096);
        }
        let stripe_tracks = if phase.mode.is_empty() || phase.mode == "aligned" { 300 } else { 0 };
        let states_path = Path::new(&side).join(format!("{i:02}.states")).to_string_lossy().into_owned();
        let mut job = Job {
            geometry: geo.clone(),
            lba0_psn,
            first_cluster: bi.first_cluster,
            clusters: bi.clusters,
            palette: b_pal.to_vec(),
            phase,
            map: Some(map_spec),
            fallback: n_pat - 1,
            lock: lock.clone(),
            strategy: strat,
            link: def.link.clone(),
            dither_cells,
            stripe_tracks,
            gate_um: 0.0,
            color_blocks: def.opts.color_blocks,
            sub_blocks: if def.opts.sub_blocks > 1 { def.opts.sub_blocks } else { 0 },
            out: out.into(),
            states: Some(states_path),
            threads,
            finish_mode,
            finish_chain,
            batch_clusters,
            bis_flags: 0,
        };
        if fast {
            gen::apply_fast_preset(&mut job);
        }
        let g = gen::generate(&job, false);
        if do_verify {
            let ve = (bi.clusters / 8).max(1);
            let v = verify::verify_mem(&job, ve, None, None, false);
            let pats: Vec<_> = v
                .stats
                .patterns
                .iter()
                .filter(|p| p.frames > 0)
                .map(|p| {
                    serde_json::json!({
                        "name": p.name,
                        "frames": p.frames,
                        "amp_frame": p.amp_frame,
                        "amp_coherent": p.amp_coherent,
                    })
                })
                .collect();
            bi.verify = Some(serde_json::json!({
                "chain_breaks": v.stats.chain_breaks,
                "variant_diff_bits": v.stats.variant_diff_bits,
                "designed_bits_checked": v.stats.designed_bits_checked,
                "patterns": pats,
            }));
        }
        done += bi.clusters;
        println!(
            "        done: {done} of {total_work} clusters, {:.0} clusters/s, non-robust decisions {}, bridge failures {}",
            bi.clusters as f64 / g.seconds.max(1e-9),
            g.nonrobust_decisions,
            g.bridge_failures
        );
        bi.gen = Some(g);
        bi.job = Some(job);
    }
    info.bands = plan;
    let json_path = format!("{out}.card.json");
    fs::write(&json_path, serde_json::to_string_pretty(&info).unwrap())
        .map_err(|e| format!("write {json_path}: {e}"))?;
    Ok(info)
}

pub fn mark_text(code: Option<u32>, step: f64) -> String {
    match code {
        None => "-".into(),
        Some(c) => format!("{}\u{00b0}", (c as f64 * step * 360.0).round() as i64),
    }
}

pub fn table(info: &CardInfo) -> String {
    let mut rows =
        vec!["| # | 半径 (mm) | 宽 (mm) | 区 | 内容 | 暗标记 |".to_string(), "|---|---|---|---|---|---|".to_string()];
    for (i, b) in info.bands.iter().enumerate() {
        rows.push(format!(
            "| {} | {:.2} – {:.2} | {:.2} | {} | {} | {} |",
            i + 1,
            b.r_in_mm,
            b.r_out_mm,
            b.r_out_mm - b.r_in_mm,
            b.section,
            b.name,
            mark_text(b.mark, b.mark_step)
        ));
    }
    rows.join("\n")
}

fn line_display_colour(lam: f64) -> [u8; 3] {
    if !(380.0..=700.0).contains(&lam) {
        return [30, 30, 34];
    }
    let m = optics::m_xyz2rgb();
    let rgb = optics::mat3_mul_vec(&m, optics::cmf(lam));
    let mx = rgb[0].max(rgb[1]).max(rgb[2]).max(1e-9);
    [
        (255.0 * (rgb[0] / mx).clamp(0.0, 1.0).powf(1.0 / 2.2)) as u8,
        (255.0 * (rgb[1] / mx).clamp(0.0, 1.0).powf(1.0 / 2.2)) as u8,
        (255.0 * (rgb[2] / mx).clamp(0.0, 1.0).powf(1.0 / 2.2)) as u8,
    ]
}

fn display_colour(b: &CardBandInfo, pal: &[Pattern], k: f64, cb_nm: f64) -> [u8; 3] {
    let Some(arr) = b.content.as_array() else { return [30, 30, 34] };
    let kind = arr.first().and_then(|v| v.as_str()).unwrap_or("");
    match kind {
        "pattern" => {
            let idx = arr.get(1).and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            line_display_colour(k * cb_nm * pal.get(idx).map(|p| p.period_cb).unwrap_or(7.0))
        }
        "area" => {
            let fr: Vec<f64> = arr
                .get(1)
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_f64()).collect())
                .unwrap_or_default();
            let mut cols: Vec<[u8; 3]> = pal[..pal.len().saturating_sub(1)]
                .iter()
                .map(|p| line_display_colour(k * cb_nm * p.period_cb))
                .collect();
            cols.push([30, 30, 34]);
            let mut lin = [0.0f64; 3];
            for (&fv, c) in fr.iter().zip(cols.iter()) {
                for ch in 0..3 {
                    lin[ch] += fv * (c[ch] as f64 / 255.0).powf(2.2);
                }
            }
            [
                (255.0 * lin[0].clamp(0.0, 1.0).powf(1.0 / 2.2)) as u8,
                (255.0 * lin[1].clamp(0.0, 1.0).powf(1.0 / 2.2)) as u8,
                (255.0 * lin[2].clamp(0.0, 1.0).powf(1.0 / 2.2)) as u8,
            ]
        }
        "srgb" => {
            let c: Vec<f64> = arr
                .get(1)
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_f64()).collect())
                .unwrap_or_default();
            let mx = c.iter().copied().fold(0.0f64, f64::max);
            let s = if mx > 1.0 { 255.0 } else { 1.0 };
            [
                (255.0 * c.first().copied().unwrap_or(0.0) / s) as u8,
                (255.0 * c.get(1).copied().unwrap_or(0.0) / s) as u8,
                (255.0 * c.get(2).copied().unwrap_or(0.0) / s) as u8,
            ]
        }
        "mono-wedge" | "mono-ramp-r2" | "mono-ramp-fs" => {
            let c = line_display_colour(k * cb_nm * pal[0].period_cb);
            [
                (0.55 * c[0] as f64 + 0.45 * 32.0).round() as u8,
                (0.55 * c[1] as f64 + 0.45 * 32.0).round() as u8,
                (0.55 * c[2] as f64 + 0.45 * 32.0).round() as u8,
            ]
        }
        "mono-bars" | "mono-rings" | "mono-checker" | "mono-angle-bars" | "mono-angle-checker" | "mono-star-text" => {
            let c = line_display_colour(k * cb_nm * pal[0].period_cb);
            [
                (0.75 * c[0] as f64 + 0.25 * 32.0).round() as u8,
                (0.75 * c[1] as f64 + 0.25 * 32.0).round() as u8,
                (0.75 * c[2] as f64 + 0.25 * 32.0).round() as u8,
            ]
        }
        _ => [30, 30, 34],
    }
}

pub fn legend(info: &CardInfo, path: &Path, size: u32) -> Result<(), String> {
    let cb = info.geometry.cb_nm;
    let scale = (size as f64 * 0.5 / 60.0) as f32;
    let c = size as f32 * 0.5;
    let mut canvas = Canvas::new(size, size, [248, 248, 248]);
    canvas.fill_circle(c, c, 60.0 * scale, [205, 205, 210]);
    for b in info.bands.iter().rev() {
        canvas.fill_circle(c, c, b.r_out_mm as f32 * scale, display_colour(b, &info.palette, info.k, cb));
        if let Some(code) = b.mark {
            let ang = TAU * (code as f64 * b.mark_step);
            let da = TAU * MARK_HALF_WIDTH;
            let ri = b.r_in_mm as f32 * scale;
            let ro = b.r_out_mm as f32 * scale;
            let pts = [
                (c + ri * (ang - da).cos() as f32, c + ri * (ang - da).sin() as f32),
                (c + ri * (ang + da).cos() as f32, c + ri * (ang + da).sin() as f32),
                (c + ro * (ang + da).cos() as f32, c + ro * (ang + da).sin() as f32),
                (c + ro * (ang - da).cos() as f32, c + ro * (ang - da).sin() as f32),
            ];
            canvas.fill_polygon(&pts, [28, 28, 32]);
        }
    }
    if let Some(first) = info.bands.first() {
        canvas.fill_circle(c, c, first.r_in_mm as f32 * scale, [205, 205, 210]);
    }
    canvas.fill_circle(c, c, 7.5 * scale, [248, 248, 248]);

    let spoke_cols: [[u8; 3]; 4] = if info.palette.len() == 2 {
        let cm = line_display_colour(info.k * cb * info.palette[0].period_cb);
        [cm, cm, cm, cm]
    } else {
        [[230, 40, 40], [40, 200, 60], [60, 80, 240], [240, 240, 240]]
    };
    for b in &info.bands {
        let kind = b.content.as_array().and_then(|a| a.first()).and_then(|v| v.as_str()).unwrap_or("");
        if kind != "index" {
            continue;
        }
        for (&(a0, _), &col) in INDEX_SPOKES.iter().zip(spoke_cols.iter()) {
            for s in 0..9 {
                let da = -INDEX_HALF_WIDTH + 2.0 * INDEX_HALF_WIDTH * (s as f64 / 8.0);
                let ang = TAU * (a0 + da);
                let (sa, ca) = (ang.sin() as f32, ang.cos() as f32);
                let ri = b.r_in_mm as f32 * scale;
                let ro = b.r_out_mm as f32 * scale;
                canvas.draw_line(c + ri * ca, c + ri * sa, c + ro * ca, c + ro * sa, col, 3.0);
            }
        }
    }
    for (i, b) in info.bands.iter().enumerate() {
        let rm = 0.5 * (b.r_in_mm + b.r_out_mm) as f32;
        let ang = (200.0 + 55.0 * ((i % 6) as f64 / 5.0)).to_radians();
        let x = c + rm * scale * ang.cos() as f32;
        let y = c + rm * scale * ang.sin() as f32;
        let dc = display_colour(b, &info.palette, info.k, cb);
        let tcol = if dc[0] as u32 + dc[1] as u32 + (dc[2] as u32) < 380 { [255, 255, 255] } else { [0, 0, 0] };
        canvas.draw_text(x, y, &(i + 1).to_string(), 13.0, tcol, None, 0, true);
    }
    canvas.save_png(path)
}
