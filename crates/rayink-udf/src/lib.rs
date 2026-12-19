//! Pure-Rust UDF 2.01 (ECMA-167) builder and hybrid data + artwork disc planner.
//!
//! Allows reserving a concentric ring (inner or outer) on a Blu-ray disc for ordinary
//! user files (videos, photos, BDMV folders, archives) or an existing ISO/UDF image,
//! while RayInk synthesizes diffraction artwork in the remaining annulus.
//!
//! Every RayInk artwork cluster is aligned on a 64 KiB (32-sector) cluster boundary
//! so its logical block address maps 1:1 to the physical sector number (PSN).

use rayink_core::consts::{CLUSTER_USER, SECTORS, SECTOR_USER};
use rayink_core::geom::{zone_offset, Geometry};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const SECTOR_BYTES: usize = SECTOR_USER; // 2048
pub const SECTORS_PER_CLUSTER: usize = SECTORS; // 32
pub const UDF_REV: u16 = 0x0201; // OSTA UDF 2.01
pub const MVDS_LBA: u32 = 32; // Cluster 1: 16 sectors (32..47)
pub const RVDS_LBA: u32 = 64; // Cluster 2: 16 sectors (64..79)
pub const VDS_SECTORS: u32 = 16;
pub const LVID_LBA: u32 = 96; // Cluster 3: 2 sectors (96..97)
pub const AVDP_LBA: u32 = 256; // Cluster 8: Primary Anchor VDP
pub const PART_START_LBA: u32 = 288; // Cluster 9 (exact 64 KiB boundary)
pub const MAX_SHORT_AD_BYTES: u64 = 0x3FFF_F800; // 1 GiB - 2048 B (30-bit extent len, sector-aligned)
pub const COPY_BUF_BYTES: usize = 4 * 1024 * 1024; // 4 MiB streaming buffer

// ECMA-167 / UDF descriptor tags
pub const TAG_PVD: u16 = 1;
pub const TAG_AVDP: u16 = 2;
pub const TAG_IUVD: u16 = 4;
pub const TAG_PD: u16 = 5;
pub const TAG_LVD: u16 = 6;
pub const TAG_USD: u16 = 7;
pub const TAG_TD: u16 = 8;
pub const TAG_LVID: u16 = 9;
pub const TAG_FSD: u16 = 256;
pub const TAG_FID: u16 = 257;
pub const TAG_FE: u16 = 261;

// ------------------------------------------------------------------ CRC-16 ----

const fn build_crc16_table() -> [u16; 256] {
    let mut tbl = [0u16; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = (i as u16) << 8;
        let mut b = 0;
        while b < 8 {
            c = if (c & 0x8000) != 0 { (c << 1) ^ 0x1021 } else { c << 1 };
            b += 1;
        }
        tbl[i] = c;
        i += 1;
    }
    tbl
}

const CRC16_TABLE: [u16; 256] = build_crc16_table();

/// ECMA-167 1/7.2.12 CRC-16-CCITT (polynomial 0x1021, init 0x0000).
pub fn crc16_itu(data: &[u8]) -> u16 {
    let mut crc = 0u16;
    for &b in data {
        crc = (crc << 8) ^ CRC16_TABLE[((crc >> 8) as u8 ^ b) as usize];
    }
    crc
}

// ------------------------------------------------------------------ OSTA CS0 / Primitives ----

/// Encode string as OSTA Compressed Unicode (CS0: ID 8 for Latin-1, ID 16 for UTF-16BE).
pub fn encode_osta_cs0(text: &str) -> Vec<u8> {
    if text.is_empty() {
        return Vec::new();
    }
    if text.chars().all(|c| (c as u32) <= 0xFF) {
        let mut out = Vec::with_capacity(1 + text.chars().count());
        out.push(8);
        for c in text.chars() {
            out.push(c as u8);
        }
        out
    } else {
        let units: Vec<u16> = text.encode_utf16().collect();
        let mut out = Vec::with_capacity(1 + units.len() * 2);
        out.push(16);
        for u in units {
            out.extend_from_slice(&u.to_be_bytes());
        }
        out
    }
}

/// Decode OSTA CS0 bytes back to a Rust `String`.
pub fn decode_osta_cs0(raw: &[u8]) -> Result<String, String> {
    if raw.is_empty() {
        return Ok(String::new());
    }
    match raw[0] {
        8 => Ok(raw[1..].iter().map(|&b| b as char).collect()),
        16 => {
            let body = &raw[1..];
            if body.len() % 2 != 0 {
                return Err("odd-length UTF-16BE OSTA CS0 payload".into());
            }
            let units: Vec<u16> = body.chunks_exact(2).map(|c| u16::from_be_bytes([c[0], c[1]])).collect();
            String::from_utf16(&units).map_err(|e| format!("invalid UTF-16BE OSTA CS0 payload: {e}"))
        }
        other => Err(format!("unsupported OSTA CS0 compression id: {other}")),
    }
}

/// Fixed-length ECMA-167 dstring: CS0 payload + zero padding + final length byte.
pub fn encode_dstring(text: &str, field_len: usize) -> Vec<u8> {
    let mut out = vec![0u8; field_len];
    if text.is_empty() || field_len <= 1 {
        return out;
    }
    let mut enc = encode_osta_cs0(text);
    let mut max_payload = field_len - 1;
    if enc.len() > max_payload {
        if enc[0] == 16 {
            max_payload = 1 + ((max_payload - 1) / 2) * 2;
            enc.truncate(max_payload);
            if enc.len() >= 3 && (0xD8..=0xDB).contains(&enc[enc.len() - 2]) {
                enc.truncate(enc.len() - 2);
            }
        } else {
            enc.truncate(max_payload);
        }
        if enc.len() == 1 {
            enc.clear();
        }
    }
    let n = enc.len();
    out[..n].copy_from_slice(&enc);
    out[field_len - 1] = n as u8;
    out
}

/// 64-byte OSTA Compressed Unicode charspec.
pub fn encode_charspec() -> [u8; 64] {
    let mut out = [0u8; 64];
    let s = b"OSTA Compressed Unicode";
    out[1..1 + s.len()].copy_from_slice(s);
    out
}

/// 32-byte ECMA-167 EntityID / regid.
pub fn encode_regid(ident: &[u8], suffix: &[u8], flags: u8) -> Result<[u8; 32], String> {
    if ident.len() > 23 {
        return Err(format!("regid identifier too long: {}", ident.len()));
    }
    if suffix.len() > 8 {
        return Err(format!("regid suffix too long: {}", suffix.len()));
    }
    let mut out = [0u8; 32];
    out[0] = flags;
    out[1..1 + ident.len()].copy_from_slice(ident);
    out[24..24 + suffix.len()].copy_from_slice(suffix);
    Ok(out)
}

/// Howard Hinnant's civil-from-days algorithm: days since 1970-01-01 -> (year, month 1..=12, day 1..=31).
fn civil_from_days(z: i64) -> (i16, u8, u8) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    let y = y + i64::from(m <= 2);
    (y as i16, m as u8, d as u8)
}

fn unix_now_f64() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs_f64()
}

fn mtime_f64(meta: &fs::Metadata) -> f64 {
    match meta.modified() {
        Ok(t) => match t.duration_since(UNIX_EPOCH) {
            Ok(d) => d.as_secs_f64(),
            Err(e) => -(e.duration().as_secs_f64()),
        },
        Err(_) => unix_now_f64(),
    }
}

/// 12-byte ECMA-167 timestamp (UTC).
pub fn encode_timestamp(unix_ts: f64) -> [u8; 12] {
    let whole_secs = unix_ts.floor() as i64;
    let frac = (unix_ts - whole_secs as f64).clamp(0.0, 0.999_999);
    let micros = (frac * 1_000_000.0).round() as u32;
    let (whole_secs, micros) = if micros >= 1_000_000 { (whole_secs + 1, 0) } else { (whole_secs, micros) };
    let days = whole_secs.div_euclid(86_400);
    let sod = whole_secs.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    let hour = (sod / 3600) as u8;
    let minute = ((sod % 3600) / 60) as u8;
    let second = (sod % 60) as u8;
    let centisec = (micros / 10_000) as u8;
    let hundred_us = ((micros % 10_000) / 100) as u8;
    let us = (micros % 100) as u8;

    let type_and_tz: u16 = 1u16 << 12; // Type 1 (local/offset), UTC+0
    let mut out = [0u8; 12];
    out[0..2].copy_from_slice(&type_and_tz.to_le_bytes());
    out[2..4].copy_from_slice(&year.to_le_bytes());
    out[4] = month;
    out[5] = day;
    out[6] = hour;
    out[7] = minute;
    out[8] = second;
    out[9] = centisec;
    out[10] = hundred_us;
    out[11] = us;
    out
}

pub fn encode_extent_ad(length: u32, loc: u32) -> [u8; 8] {
    let mut out = [0u8; 8];
    out[0..4].copy_from_slice(&length.to_le_bytes());
    out[4..8].copy_from_slice(&loc.to_le_bytes());
    out
}

pub fn encode_long_ad(length: u32, block: u32, part_ref: u16, unique_id: u32) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&length.to_le_bytes());
    out[4..8].copy_from_slice(&block.to_le_bytes());
    out[8..10].copy_from_slice(&part_ref.to_le_bytes());
    out[12..16].copy_from_slice(&unique_id.to_le_bytes());
    out
}

/// Fill the 16-byte ECMA-167 descriptor tag at the start of `buf`.
pub fn stamp_tag(buf: &mut [u8], tag_id: u16, location: u32, crc_len: Option<usize>, desc_version: u16, serial: u16) {
    let crc_len = crc_len.unwrap_or(buf.len() - 16);
    let crc = crc16_itu(&buf[16..16 + crc_len]);
    let mut hdr = [0u8; 16];
    hdr[0..2].copy_from_slice(&tag_id.to_le_bytes());
    hdr[2..4].copy_from_slice(&desc_version.to_le_bytes());
    hdr[6..8].copy_from_slice(&serial.to_le_bytes());
    hdr[8..10].copy_from_slice(&crc.to_le_bytes());
    hdr[10..12].copy_from_slice(&(crc_len as u16).to_le_bytes());
    hdr[12..16].copy_from_slice(&location.to_le_bytes());
    let sum: u32 = hdr[0..4].iter().chain(hdr[5..16].iter()).map(|&b| b as u32).sum();
    hdr[4] = (sum & 0xFF) as u8;
    buf[0..16].copy_from_slice(&hdr);
}

/// Validate an ECMA-167 descriptor tag checksum and CRC-16. Returns `(tag_id, loc, crc_len)`.
pub fn verify_tag(
    buf: &[u8],
    expected_tag_id: Option<u16>,
    expected_location: Option<u32>,
    expected_version: Option<u16>,
) -> Result<(u16, u32, usize), String> {
    if buf.len() < 16 {
        return Err("descriptor shorter than 16 bytes".into());
    }
    let tag_id = u16::from_le_bytes([buf[0], buf[1]]);
    let ver = u16::from_le_bytes([buf[2], buf[3]]);
    let cksum = buf[4];
    let crc = u16::from_le_bytes([buf[8], buf[9]]);
    let crc_len = u16::from_le_bytes([buf[10], buf[11]]) as usize;
    let loc = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]);
    let calc_sum = (buf[0..4].iter().chain(buf[5..16].iter()).map(|&b| b as u32).sum::<u32>() & 0xFF) as u8;
    if calc_sum != cksum {
        return Err(format!("UDF tag {tag_id} at {loc}: checksum mismatch ({calc_sum} != {cksum})"));
    }
    if 16 + crc_len > buf.len() {
        return Err(format!("UDF tag {tag_id} at {loc}: crc_len {crc_len} exceeds buffer {}", buf.len()));
    }
    let calc_crc = crc16_itu(&buf[16..16 + crc_len]);
    if calc_crc != crc {
        return Err(format!("UDF tag {tag_id} at {loc}: CRC mismatch (0x{calc_crc:04x} != 0x{crc:04x})"));
    }
    match expected_version {
        Some(ev) if ver != ev => {
            return Err(format!("expected UDF descriptor version {ev}, got {ver} (tag {tag_id} at {loc})"));
        }
        None if ver != 2 && ver != 3 => {
            return Err(format!("unsupported UDF descriptor version {ver} (tag {tag_id} at {loc})"));
        }
        _ => {}
    }
    if let Some(et) = expected_tag_id {
        if tag_id != et {
            return Err(format!("expected UDF tag {et}, got {tag_id} at {loc}"));
        }
    }
    if let Some(el) = expected_location {
        if loc != el {
            return Err(format!("expected UDF tag location {el}, got {loc} (tag {tag_id})"));
        }
    }
    Ok((tag_id, loc, crc_len))
}

// ------------------------------------------------------------------ Tree model ----

#[derive(Clone, Debug)]
struct Node {
    name: String,
    is_dir: bool,
    src_path: Option<PathBuf>,
    size: u64,
    mtime: f64,
    children: Vec<usize>,
    unique_id: u64,
    fe_block: u32,
    data_block: u32,
    data_blocks: u64,
    dir_bytes: u64,
}

#[derive(Clone, Debug)]
struct UdfTree {
    nodes: Vec<Node>,
    dirs: Vec<(usize, usize)>,  // (node_idx, parent_idx)
    files: Vec<(usize, usize)>, // (node_idx, parent_idx)
    next_uid: u64,
    source_paths: Vec<PathBuf>,
}

fn validate_udf_filename(name: &str, path: &Path) -> Result<Vec<u8>, String> {
    let fid_name = if name.is_empty() { Vec::new() } else { encode_osta_cs0(name) };
    if fid_name.len() > 255 {
        return Err(format!(
            "filename {:?} ({}) exceeds the 255-byte UDF CS0 limit ({} bytes; max 254 Latin-1 chars or 127 UTF-16 code units)",
            name,
            path.display(),
            fid_name.len()
        ));
    }
    Ok(fid_name)
}

fn canonical_or_abs(p: &Path) -> PathBuf {
    fs::canonicalize(p).unwrap_or_else(|_| {
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            std::env::current_dir().unwrap_or_default().join(p)
        }
    })
}

/// Reject `--out` paths that would overwrite `--base-iso` or overlap `--data` inputs.
pub fn validate_output_path(
    out_path: &Path,
    data_paths: Option<&[PathBuf]>,
    base_iso: Option<&Path>,
) -> Result<(), String> {
    let out_real = canonical_or_abs(out_path);
    let out_str = out_real.to_string_lossy().into_owned();
    let mut out_targets = HashSet::new();
    out_targets.insert(out_real.clone());
    for ext in [".map", ".job.json", ".meta.json", ".target.npy", ".gen.json", ".states"] {
        out_targets.insert(PathBuf::from(format!("{out_str}{ext}")));
    }
    if let Some(base) = base_iso {
        let base_real = canonical_or_abs(base);
        if out_real == base_real {
            return Err(format!("--out ({}) must not overwrite --base-iso ({})", out_path.display(), base.display()));
        }
    }
    if let Some(paths) = data_paths {
        for p in paths {
            let src_real = canonical_or_abs(p);
            if out_targets.contains(&src_real) {
                return Err(format!("--out ({}) overlaps --data path ({})", out_path.display(), p.display()));
            }
            if src_real.is_dir() && out_real.starts_with(&src_real) {
                return Err(format!(
                    "--out ({}) must not reside inside --data directory ({})",
                    out_path.display(),
                    p.display()
                ));
            }
        }
    }
    Ok(())
}

fn check_data_path(p: &Path) -> Result<fs::Metadata, String> {
    let sym = fs::symlink_metadata(p).map_err(|_| format!("data path does not exist: {}", p.display()))?;
    if sym.file_type().is_symlink() {
        fs::metadata(p).map_err(|_| format!("broken symbolic link in --data: {}", p.display()))
    } else {
        Ok(sym)
    }
}

fn scan_data_sources(paths: &[PathBuf]) -> Result<UdfTree, String> {
    if paths.is_empty() {
        return Err("at least one --data path is required".into());
    }
    let now = unix_now_f64();
    let mut nodes = vec![Node {
        name: String::new(),
        is_dir: true,
        src_path: None,
        size: 0,
        mtime: now,
        children: Vec::new(),
        unique_id: 0,
        fe_block: 0,
        data_block: 0,
        data_blocks: 0,
        dir_bytes: 0,
    }];
    let mut ancestors: HashSet<PathBuf> = HashSet::new();

    fn add_dir_contents(
        nodes: &mut Vec<Node>,
        ancestors: &mut HashSet<PathBuf>,
        parent_idx: usize,
        dir_path: &Path,
    ) -> Result<(), String> {
        let mut names = Vec::new();
        for entry in fs::read_dir(dir_path).map_err(|e| format!("read dir {}: {e}", dir_path.display()))? {
            let entry = entry.map_err(|e| format!("read dir entry {}: {e}", dir_path.display()))?;
            let nm =
                entry.file_name().into_string().map_err(|_| format!("non-UTF-8 filename in {}", dir_path.display()))?;
            names.push(nm);
        }
        names.sort();
        for nm in names {
            let full = dir_path.join(&nm);
            add_item(nodes, ancestors, parent_idx, &full, &nm)?;
        }
        Ok(())
    }

    fn add_item(
        nodes: &mut Vec<Node>,
        ancestors: &mut HashSet<PathBuf>,
        parent_idx: usize,
        path: &Path,
        name: &str,
    ) -> Result<(), String> {
        let meta = check_data_path(path)?;
        validate_udf_filename(name, path)?;
        if meta.is_dir() {
            let key = canonical_or_abs(path);
            if ancestors.contains(&key) {
                return Err(format!("symbolic link cycle detected in --data: {}", path.display()));
            }
            let idx = nodes.len();
            nodes.push(Node {
                name: name.to_string(),
                is_dir: true,
                src_path: Some(path.to_path_buf()),
                size: 0,
                mtime: mtime_f64(&meta),
                children: Vec::new(),
                unique_id: 0,
                fe_block: 0,
                data_block: 0,
                data_blocks: 0,
                dir_bytes: 0,
            });
            nodes[parent_idx].children.push(idx);
            ancestors.insert(key.clone());
            let res = add_dir_contents(nodes, ancestors, idx, path);
            ancestors.remove(&key);
            res?;
        } else if meta.is_file() {
            let idx = nodes.len();
            nodes.push(Node {
                name: name.to_string(),
                is_dir: false,
                src_path: Some(path.to_path_buf()),
                size: meta.len(),
                mtime: mtime_f64(&meta),
                children: Vec::new(),
                unique_id: 0,
                fe_block: 0,
                data_block: 0,
                data_blocks: 0,
                dir_bytes: 0,
            });
            nodes[parent_idx].children.push(idx);
        } else {
            return Err(format!("unsupported file type (not a regular file or directory): {}", path.display()));
        }
        Ok(())
    }

    let norm_paths: Vec<PathBuf> = paths
        .iter()
        .map(|p| if p.is_absolute() { p.clone() } else { std::env::current_dir().unwrap_or_default().join(p) })
        .collect();
    for p in &norm_paths {
        check_data_path(p)?;
    }

    if norm_paths.len() == 1 && norm_paths[0].is_dir() {
        let meta = fs::metadata(&norm_paths[0]).map_err(|e| format!("stat {}: {e}", norm_paths[0].display()))?;
        nodes[0].mtime = mtime_f64(&meta);
        let root_key = canonical_or_abs(&norm_paths[0]);
        ancestors.insert(root_key.clone());
        let res = add_dir_contents(&mut nodes, &mut ancestors, 0, &norm_paths[0]);
        ancestors.remove(&root_key);
        res?;
    } else {
        let mut seen = HashSet::new();
        for p in &norm_paths {
            let nm = p
                .file_name()
                .and_then(|s| s.to_str())
                .ok_or_else(|| format!("cannot derive root filename from path: {}", p.display()))?
                .to_string();
            if !seen.insert(nm.clone()) {
                return Err(format!("duplicate root entry name {:?} in --data paths", nm));
            }
            add_item(&mut nodes, &mut ancestors, 0, p, &nm)?;
        }
    }

    // Pre-order walk -> dirs, files
    let mut dirs = Vec::new();
    let mut files = Vec::new();
    fn walk(
        nodes: &[Node],
        idx: usize,
        parent: usize,
        dirs: &mut Vec<(usize, usize)>,
        files: &mut Vec<(usize, usize)>,
    ) {
        if nodes[idx].is_dir {
            dirs.push((idx, parent));
            for &ch in &nodes[idx].children {
                walk(nodes, ch, idx, dirs, files);
            }
        } else {
            files.push((idx, parent));
        }
    }
    walk(&nodes, 0, 0, &mut dirs, &mut files);

    let mut source_paths = Vec::new();
    let mut seen_p = HashSet::new();
    for p in &norm_paths {
        if seen_p.insert(p.clone()) {
            source_paths.push(p.clone());
        }
    }
    for n in &nodes {
        if let Some(sp) = &n.src_path {
            if seen_p.insert(sp.clone()) {
                source_paths.push(sp.clone());
            }
        }
    }

    Ok(UdfTree { nodes, dirs, files, next_uid: 16, source_paths })
}

#[inline]
fn fid_size(name: &str) -> u64 {
    let l_fi = if name.is_empty() { 0 } else { encode_osta_cs0(name).len() as u64 };
    ((38 + l_fi + 3) / 4) * 4
}

fn dir_stream_size(nodes: &[Node], idx: usize) -> u64 {
    let mut total = fid_size(""); // parent entry (..)
    for &ch in &nodes[idx].children {
        total += fid_size(&nodes[ch].name);
    }
    total
}

/// Build Short Allocation Descriptors (8 bytes each) for a contiguous extent of any size.
pub fn short_ads_for_extent(byte_len: u64, start_block: u32) -> Vec<u8> {
    if byte_len == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut rem = byte_len;
    let mut blk = start_block;
    let sb = SECTOR_BYTES as u64;
    while rem > 0 {
        let chunk = rem.min(MAX_SHORT_AD_BYTES);
        out.extend_from_slice(&(chunk as u32).to_le_bytes());
        out.extend_from_slice(&blk.to_le_bytes());
        rem -= chunk;
        blk += ((chunk + sb - 1) / sb) as u32;
    }
    out
}

fn compute_udf_metadata_blocks(tree: &mut UdfTree) -> Result<u64, String> {
    let mut next_uid = 16u64;
    for &(idx, _) in &tree.dirs {
        if idx == 0 {
            tree.nodes[idx].unique_id = 0;
        } else {
            tree.nodes[idx].unique_id = next_uid;
            next_uid += 1;
        }
    }
    for &(idx, _) in &tree.files {
        tree.nodes[idx].unique_id = next_uid;
        next_uid += 1;
    }
    tree.next_uid = next_uid;

    let sb = SECTOR_BYTES as u64;
    let mut cur = 1u64; // partition block 0 = FSD
    for &(idx, _) in &tree.dirs {
        tree.nodes[idx].fe_block = cur as u32;
        cur += 1;
        let db = dir_stream_size(&tree.nodes, idx);
        let d_blks = (db + sb - 1) / sb;
        tree.nodes[idx].dir_bytes = db;
        tree.nodes[idx].data_block = cur as u32;
        tree.nodes[idx].data_blocks = d_blks;
        cur += d_blks;
    }
    for &(idx, _) in &tree.files {
        let sz = tree.nodes[idx].size;
        tree.nodes[idx].fe_block = cur as u32;
        cur += 1;
        tree.nodes[idx].data_blocks = (sz + sb - 1) / sb;
        let n_ads = if sz > 0 { (sz + MAX_SHORT_AD_BYTES - 1) / MAX_SHORT_AD_BYTES } else { 0 };
        if 176 + n_ads * 8 > sb {
            return Err(format!("file {:?} ({sz} bytes) exceeds single-FE Short AD limit", tree.nodes[idx].name));
        }
    }
    Ok(cur)
}

fn clusters_for_radius(geo: &Geometry, r_out_mm: f64, lba0_psn: u32, user_clusters: u64) -> Result<u64, String> {
    let off = zone_offset(lba0_psn)?;
    let n = (geo.cluster_of_radius(r_out_mm) - 1e-9).ceil() as i64 - off as i64;
    Ok(n.clamp(0, user_clusters as i64) as u64)
}

fn read_sector(f: &mut File, lba: u64) -> Result<Vec<u8>, String> {
    f.seek(SeekFrom::Start(lba * SECTOR_BYTES as u64)).map_err(|e| format!("seek LBA {lba}: {e}"))?;
    let mut buf = vec![0u8; SECTOR_BYTES];
    f.read_exact(&mut buf).map_err(|e| format!("short read at LBA {lba}: {e}"))?;
    Ok(buf)
}

fn inspect_base_iso_udf(iso_path: &Path, iso_bytes: u64) -> Result<bool, String> {
    if iso_bytes < (AVDP_LBA as u64 + 1) * SECTOR_BYTES as u64 {
        return Ok(false);
    }
    let mut f = File::open(iso_path).map_err(|e| format!("open base ISO {}: {e}", iso_path.display()))?;
    let avdp = read_sector(&mut f, AVDP_LBA as u64)?;
    if verify_tag(&avdp, Some(TAG_AVDP), Some(AVDP_LBA), None).is_err() {
        return Ok(false);
    }
    let mvds_len = u32::from_le_bytes(avdp[16..20].try_into().unwrap()) as u64;
    let mvds_loc = u32::from_le_bytes(avdp[20..24].try_into().unwrap()) as u64;
    let rvds_len = u32::from_le_bytes(avdp[24..28].try_into().unwrap()) as u64;
    let rvds_loc = u32::from_le_bytes(avdp[28..32].try_into().unwrap()) as u64;

    for (seq_loc, seq_len) in [(mvds_loc, mvds_len), (rvds_loc, rvds_len)] {
        let n_sec = seq_len / SECTOR_BYTES as u64;
        if n_sec == 0 {
            continue;
        }
        let mut found_lvd = false;
        let mut seq_ok = true;
        for k in 0..n_sec {
            let lba = seq_loc + k;
            if (lba + 1) * SECTOR_BYTES as u64 > iso_bytes {
                seq_ok = false;
                break;
            }
            let sec = read_sector(&mut f, lba)?;
            let Ok((tag_id, _, _)) = verify_tag(&sec, None, Some(lba as u32), None) else {
                seq_ok = false;
                break;
            };
            if tag_id == TAG_TD {
                break;
            }
            if tag_id == TAG_LVD {
                found_lvd = true;
                let map_table_len = u32::from_le_bytes(sec[264..268].try_into().unwrap()) as usize;
                let num_maps = u32::from_le_bytes(sec[268..272].try_into().unwrap()) as usize;
                let mut pos = 440usize;
                let end = SECTOR_BYTES.min(440 + map_table_len);
                for _ in 0..num_maps {
                    if pos + 2 > end {
                        break;
                    }
                    let pm_type = sec[pos];
                    let pm_len = sec[pos + 1] as usize;
                    if pm_len < 2 || pos + pm_len > end {
                        break;
                    }
                    if pm_type == 2 && pm_len >= 36 {
                        let ident = &sec[pos + 5..pos + 28];
                        let trimmed = match ident.iter().rposition(|&b| b != 0) {
                            Some(i) => &ident[..=i],
                            None => &[],
                        };
                        if trimmed == b"*UDF Virtual Partition" || trimmed.windows(7).any(|w| w == b"Virtual") {
                            return Err(
                                "base ISO uses a UDF Virtual Allocation Table (VAT); appending artwork would break VAT lookup at the last sector. Rebuild as a non-VAT UDF 2.01 / ISO 9660 image or use --data instead."
                                    .into(),
                            );
                        }
                    }
                    pos += pm_len;
                }
            }
        }
        if seq_ok && found_lvd {
            break;
        }
    }
    Ok(true)
}

fn clamp_art_r_in(r_in_val: f64, r_inner_bound: f64, label: &str, warnings: &mut Vec<String>) -> f64 {
    if r_in_val > 0.0 && r_in_val < r_inner_bound - 1e-6 {
        warnings.push(format!(
            "--r-in {r_in_val:.3} mm overlaps {label} (ends at {r_inner_bound:.3} mm); shifted artwork start to {r_inner_bound:.3} mm"
        ));
    }
    if r_in_val > 0.0 {
        r_in_val.max(r_inner_bound)
    } else {
        r_inner_bound
    }
}

// ------------------------------------------------------------------ Public plan & summary ----

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HybridSummary {
    pub mode: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_iso: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_iso_udf: Option<bool>,
    pub data_ring: String,
    pub volume_label: String,
    pub file_count: usize,
    pub dir_count: usize,
    pub data_bytes: u64,
    pub meta_clusters: u64,
    pub meta_r_in_mm: f64,
    pub meta_r_out_mm: f64,
    pub data_first_cluster: u64,
    pub data_clusters: u64,
    pub data_r_in_mm: f64,
    pub data_r_out_mm: f64,
    pub art_first_cluster: u64,
    pub art_clusters: u64,
    pub art_r_in_mm: f64,
    pub art_r_out_mm: f64,
    pub total_clusters: u64,
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct HybridPlan {
    pub summary: HybridSummary,
    tree: Option<UdfTree>,
}

#[allow(clippy::too_many_arguments)]
pub fn plan_hybrid_layout(
    geo: &Geometry,
    lba0_psn: u32,
    user_clusters: u64,
    data_paths: Option<&[PathBuf]>,
    base_iso: Option<&Path>,
    data_ring: &str,
    r_in: f64,
    r_out: f64,
    clusters: u64,
    volume_label: &str,
    out_path: Option<&Path>,
) -> Result<HybridPlan, String> {
    let has_data = data_paths.is_some_and(|p| !p.is_empty());
    let has_iso = base_iso.is_some();
    if has_data && has_iso {
        return Err("cannot specify both --data and --base-iso".into());
    }
    if !has_data && !has_iso {
        return Err("specify either --data or --base-iso".into());
    }
    if data_ring != "inner" && data_ring != "outer" {
        return Err(format!("data_ring must be 'inner' or 'outer', got {data_ring:?}"));
    }
    if has_iso && data_ring != "inner" {
        return Err("--base-iso always starts at LBA 0 (inner ring); --data-ring outer is only for --data".into());
    }
    if r_in < 0.0 {
        return Err(format!("r_in must be >= 0, got {r_in}"));
    }
    if r_out < 0.0 {
        return Err(format!("r_out must be >= 0, got {r_out}"));
    }
    if let Some(op) = out_path {
        validate_output_path(op, data_paths, base_iso)?;
    }

    let off = zone_offset(lba0_psn)?;
    let r_first = geo.radius_of_cluster(off as f64);
    let r_last = geo.radius_of_cluster((off + user_clusters) as f64);
    let mut warnings = Vec::new();
    if r_out > 0.0 && r_out > r_last + 1e-6 {
        warnings.push(format!("--r-out {r_out:.3} mm exceeds user area ({r_last:.3} mm); clamped to {r_last:.3} mm"));
    }
    let r_out_eff = if r_out > 0.0 { r_out.min(r_last) } else { r_last };

    if let Some(iso_in) = base_iso {
        let iso_path = if iso_in.is_absolute() {
            iso_in.to_path_buf()
        } else {
            std::env::current_dir().unwrap_or_default().join(iso_in)
        };
        if !iso_path.is_file() {
            return Err(format!("base ISO does not exist: {}", iso_in.display()));
        }
        let iso_bytes = fs::metadata(&iso_path).map_err(|e| format!("stat {}: {e}", iso_in.display()))?.len();
        if iso_bytes == 0 {
            return Err(format!("base ISO is empty: {}", iso_in.display()));
        }
        let is_udf_iso = inspect_base_iso_udf(&iso_path, iso_bytes)?;
        let max_usable = if is_udf_iso { user_clusters.saturating_sub(1) } else { user_clusters };
        let data_clusters = (iso_bytes + CLUSTER_USER as u64 - 1) / CLUSTER_USER as u64;
        if data_clusters >= max_usable {
            return Err(format!(
                "base ISO needs {data_clusters} clusters ({:.2} GiB), leaving no space in {user_clusters}-cluster user area",
                iso_bytes as f64 / (1u64 << 30) as f64
            ));
        }
        let r_data_end = geo.radius_of_cluster((off + data_clusters) as f64);
        let art_first = data_clusters;
        let art_r_in = clamp_art_r_in(r_in, r_data_end, "--base-iso", &mut warnings);
        let mut art_end = clusters_for_radius(geo, r_out_eff, lba0_psn, user_clusters)?.min(max_usable);
        if clusters > 0 {
            art_end = art_end.min(art_first + clusters);
        }
        let art_clusters = art_end.saturating_sub(art_first);
        let art_r_out = geo.radius_of_cluster((off + art_end) as f64);
        if art_clusters == 0 {
            return Err(format!(
                "no clusters left for artwork after --base-iso (data ends at cluster {data_clusters})"
            ));
        }
        if art_r_out <= art_r_in || (r_out > 0.0 && r_out_eff <= art_r_in) {
            return Err(format!(
                "effective outer radius {art_r_out:.3} mm must be larger than inner radius {art_r_in:.3} mm"
            ));
        }
        let total_clusters = if is_udf_iso { art_end + 1 } else { art_end };
        return Ok(HybridPlan {
            summary: HybridSummary {
                mode: "base_iso".into(),
                base_iso: Some(iso_path.to_string_lossy().into_owned()),
                base_iso_udf: Some(is_udf_iso),
                data_ring: "inner".into(),
                volume_label: String::new(),
                file_count: 1,
                dir_count: 0,
                data_bytes: iso_bytes,
                meta_clusters: 0,
                meta_r_in_mm: r_first,
                meta_r_out_mm: r_first,
                data_first_cluster: 0,
                data_clusters,
                data_r_in_mm: r_first,
                data_r_out_mm: r_data_end,
                art_first_cluster: art_first,
                art_clusters,
                art_r_in_mm: art_r_in,
                art_r_out_mm: art_r_out,
                total_clusters,
                warnings,
            },
            tree: None,
        });
    }

    // UDF 2.01 mode (--data)
    let paths = data_paths.unwrap();
    let mut tree = scan_data_sources(paths)?;
    let meta_blocks = compute_udf_metadata_blocks(&mut tree)?;
    if let Some(op) = out_path {
        validate_output_path(op, Some(&tree.source_paths), None)?;
    }
    let file_count = tree.files.len();
    let dir_count = tree.dirs.len();
    let data_bytes: u64 = tree.files.iter().map(|&(i, _)| tree.nodes[i].size).sum();
    let payload_blocks: u64 = tree.files.iter().map(|&(i, _)| tree.nodes[i].data_blocks).sum();

    let max_usable = user_clusters.saturating_sub(1);
    if max_usable <= 10 {
        return Err(format!("user area too small ({user_clusters} clusters) for a UDF disc"));
    }
    let spc = SECTORS_PER_CLUSTER as u64;
    let meta_clusters = (PART_START_LBA as u64 + meta_blocks + spc - 1) / spc;
    let meta_r_in = r_first;
    let meta_r_out = geo.radius_of_cluster((off + meta_clusters) as f64);

    let (
        data_first_cluster,
        data_clusters,
        data_r_in,
        data_r_out,
        art_first,
        art_clusters,
        art_r_in,
        art_r_out,
        total_clusters,
    ) = if data_ring == "inner" {
        let total_inner_blocks = PART_START_LBA as u64 + meta_blocks + payload_blocks;
        let inner_end_cluster = (total_inner_blocks + spc - 1) / spc;
        if inner_end_cluster >= max_usable {
            return Err(format!(
                "UDF data needs {} clusters ({:.2} GiB), leaving no space in {user_clusters}-cluster user area",
                inner_end_cluster + 1,
                (inner_end_cluster + 1) as f64 * CLUSTER_USER as f64 / (1u64 << 30) as f64
            ));
        }
        let mut cur_blk = meta_blocks as u32;
        for &(idx, _) in &tree.files {
            let db = tree.nodes[idx].data_blocks;
            if db > 0 {
                tree.nodes[idx].data_block = cur_blk;
                cur_blk += db as u32;
            } else {
                tree.nodes[idx].data_block = 0;
            }
        }
        let r_data_end = geo.radius_of_cluster((off + inner_end_cluster) as f64);
        let art_first = inner_end_cluster;
        let art_r_in = clamp_art_r_in(r_in, r_data_end, "inner data ring", &mut warnings);
        let mut art_end = clusters_for_radius(geo, r_out_eff, lba0_psn, user_clusters)?.min(max_usable);
        if clusters > 0 {
            art_end = art_end.min(art_first + clusters);
        }
        let art_clusters = art_end.saturating_sub(art_first);
        let art_r_out = geo.radius_of_cluster((off + art_end) as f64);
        if art_clusters == 0 {
            return Err(format!(
                "no clusters left for artwork (inner data ends at cluster {inner_end_cluster} / {r_data_end:.3} mm)"
            ));
        }
        if art_r_out <= art_r_in || (r_out > 0.0 && r_out_eff <= art_r_in) {
            return Err(format!(
                "effective outer radius {art_r_out:.3} mm must be larger than inner radius {art_r_in:.3} mm"
            ));
        }
        (0, inner_end_cluster, r_first, r_data_end, art_first, art_clusters, art_r_in, art_r_out, art_end + 1)
    } else {
        let meta_end_cluster = meta_clusters;
        let payload_clusters = (payload_blocks + spc - 1) / spc;
        if meta_end_cluster + payload_clusters >= max_usable {
            return Err(format!(
                    "UDF metadata ({meta_end_cluster} cl) + data ({payload_clusters} cl) leaves no space in {user_clusters}-cluster user area"
                ));
        }
        let art_first = meta_end_cluster;
        let art_r_in = clamp_art_r_in(r_in, meta_r_out, "inner UDF metadata", &mut warnings);
        let cap_end = clusters_for_radius(geo, r_out_eff, lba0_psn, user_clusters)?.min(max_usable);
        let max_art_end = cap_end.saturating_sub(payload_clusters);
        let art_end = if clusters > 0 { (art_first + clusters).min(max_art_end) } else { max_art_end };
        let data_first_cluster = art_end;
        let data_end_cluster = data_first_cluster + payload_clusters;
        let art_clusters = art_end.saturating_sub(art_first);
        let art_r_out = geo.radius_of_cluster((off + art_end) as f64);
        if art_clusters == 0 {
            return Err(format!(
                    "outer data ring ({payload_clusters} clusters) leaves no space for artwork inside --r-out {r_out_eff:.3} mm"
                ));
        }
        if art_r_out <= art_r_in || (r_out > 0.0 && r_out_eff <= art_r_in) {
            return Err(format!(
                "effective outer radius {art_r_out:.3} mm must be larger than inner radius {art_r_in:.3} mm"
            ));
        }
        let mut cur_blk = (data_first_cluster * spc - PART_START_LBA as u64) as u32;
        for &(idx, _) in &tree.files {
            let db = tree.nodes[idx].data_blocks;
            if db > 0 {
                tree.nodes[idx].data_block = cur_blk;
                cur_blk += db as u32;
            } else {
                tree.nodes[idx].data_block = 0;
            }
        }
        let data_r_in = geo.radius_of_cluster((off + data_first_cluster) as f64);
        let data_r_out = geo.radius_of_cluster((off + data_end_cluster) as f64);
        (
            data_first_cluster,
            payload_clusters,
            data_r_in,
            data_r_out,
            art_first,
            art_clusters,
            art_r_in,
            art_r_out,
            data_end_cluster + 1,
        )
    };

    if art_r_out - art_r_in < 3.0 {
        warnings.push(format!(
            "artwork ring is very narrow ({art_r_in:.2} .. {art_r_out:.2} mm, width {:.2} mm)",
            art_r_out - art_r_in
        ));
    }
    let label = if volume_label.is_empty() { "RAYINK" } else { volume_label };
    Ok(HybridPlan {
        summary: HybridSummary {
            mode: "udf".into(),
            base_iso: None,
            base_iso_udf: None,
            data_ring: data_ring.into(),
            volume_label: label.into(),
            file_count,
            dir_count,
            data_bytes,
            meta_clusters,
            meta_r_in_mm: meta_r_in,
            meta_r_out_mm: meta_r_out,
            data_first_cluster,
            data_clusters,
            data_r_in_mm: data_r_in,
            data_r_out_mm: data_r_out,
            art_first_cluster: art_first,
            art_clusters,
            art_r_in_mm: art_r_in,
            art_r_out_mm: art_r_out,
            total_clusters,
            warnings,
        },
        tree: Some(tree),
    })
}

// ------------------------------------------------------------------ UDF writer ----

fn make_vrs_sector(ident: &[u8; 5]) -> Vec<u8> {
    let mut buf = vec![0u8; SECTOR_BYTES];
    buf[1..6].copy_from_slice(ident);
    buf[6] = 1;
    buf
}

fn make_pvd(loc: u32, label: &str, vol_set_id: &str, ts: &[u8; 12]) -> Result<Vec<u8>, String> {
    let mut buf = vec![0u8; SECTOR_BYTES];
    buf[24..56].copy_from_slice(&encode_dstring(label, 32));
    buf[56..58].copy_from_slice(&1u16.to_le_bytes());
    buf[58..60].copy_from_slice(&1u16.to_le_bytes());
    buf[60..62].copy_from_slice(&2u16.to_le_bytes());
    buf[62..64].copy_from_slice(&3u16.to_le_bytes());
    buf[64..68].copy_from_slice(&1u32.to_le_bytes());
    buf[68..72].copy_from_slice(&1u32.to_le_bytes());
    buf[72..200].copy_from_slice(&encode_dstring(vol_set_id, 128));
    buf[200..264].copy_from_slice(&encode_charspec());
    buf[264..328].copy_from_slice(&encode_charspec());
    buf[344..376].copy_from_slice(&encode_regid(b"*RayInk", b"", 0)?);
    buf[376..388].copy_from_slice(ts);
    buf[388..420].copy_from_slice(&encode_regid(b"*RayInk UDF", b"", 0)?);
    buf[488..490].copy_from_slice(&1u16.to_le_bytes());
    stamp_tag(&mut buf, TAG_PVD, loc, Some(512 - 16), 3, 1);
    Ok(buf)
}

fn make_iuvd(loc: u32, label: &str) -> Result<Vec<u8>, String> {
    let mut buf = vec![0u8; SECTOR_BYTES];
    buf[16..20].copy_from_slice(&1u32.to_le_bytes());
    let mut sfx = [0u8; 4];
    sfx[0..2].copy_from_slice(&UDF_REV.to_le_bytes());
    buf[20..52].copy_from_slice(&encode_regid(b"*UDF LV Info", &sfx, 0)?);
    buf[52..116].copy_from_slice(&encode_charspec());
    buf[116..244].copy_from_slice(&encode_dstring(label, 128));
    buf[244..280].copy_from_slice(&encode_dstring("RayInk Hybrid Disc", 36));
    buf[352..384].copy_from_slice(&encode_regid(b"*RayInk UDF", b"", 0)?);
    stamp_tag(&mut buf, TAG_IUVD, loc, Some(512 - 16), 3, 1);
    Ok(buf)
}

fn make_pd(loc: u32, part_start: u32, part_len: u32) -> Result<Vec<u8>, String> {
    let mut buf = vec![0u8; SECTOR_BYTES];
    buf[16..20].copy_from_slice(&2u32.to_le_bytes());
    buf[20..22].copy_from_slice(&1u16.to_le_bytes());
    buf[24..56].copy_from_slice(&encode_regid(b"+NSR03", b"", 0x02)?);
    buf[184..188].copy_from_slice(&1u32.to_le_bytes()); // Read-Only
    buf[188..192].copy_from_slice(&part_start.to_le_bytes());
    buf[192..196].copy_from_slice(&part_len.to_le_bytes());
    buf[196..228].copy_from_slice(&encode_regid(b"*RayInk UDF", b"", 0)?);
    stamp_tag(&mut buf, TAG_PD, loc, Some(512 - 16), 3, 1);
    Ok(buf)
}

fn make_lvd(loc: u32, label: &str) -> Result<Vec<u8>, String> {
    let mut buf = vec![0u8; SECTOR_BYTES];
    buf[16..20].copy_from_slice(&3u32.to_le_bytes());
    buf[20..84].copy_from_slice(&encode_charspec());
    buf[84..212].copy_from_slice(&encode_dstring(label, 128));
    buf[212..216].copy_from_slice(&(SECTOR_BYTES as u32).to_le_bytes());
    let mut sfx = [0u8; 4];
    sfx[0..2].copy_from_slice(&UDF_REV.to_le_bytes());
    sfx[2..4].copy_from_slice(&0x0003u16.to_le_bytes());
    buf[216..248].copy_from_slice(&encode_regid(b"*OSTA UDF Compliant", &sfx, 0)?);
    buf[248..264].copy_from_slice(&encode_long_ad(SECTOR_BYTES as u32, 0, 0, 0));
    buf[264..268].copy_from_slice(&6u32.to_le_bytes());
    buf[268..272].copy_from_slice(&1u32.to_le_bytes());
    buf[272..304].copy_from_slice(&encode_regid(b"*RayInk UDF", b"", 0)?);
    buf[432..440].copy_from_slice(&encode_extent_ad(2 * SECTOR_BYTES as u32, LVID_LBA));
    buf[440] = 1;
    buf[441] = 6;
    buf[442..444].copy_from_slice(&1u16.to_le_bytes());
    buf[444..446].copy_from_slice(&0u16.to_le_bytes());
    stamp_tag(&mut buf, TAG_LVD, loc, Some(446 - 16), 3, 1);
    Ok(buf)
}

fn make_usd(loc: u32) -> Vec<u8> {
    let mut buf = vec![0u8; SECTOR_BYTES];
    buf[16..20].copy_from_slice(&4u32.to_le_bytes());
    stamp_tag(&mut buf, TAG_USD, loc, Some(24 - 16), 3, 1);
    buf
}

fn make_td(loc: u32) -> Vec<u8> {
    let mut buf = vec![0u8; SECTOR_BYTES];
    stamp_tag(&mut buf, TAG_TD, loc, Some(512 - 16), 3, 1);
    buf
}

fn make_lvid(
    loc: u32,
    ts: &[u8; 12],
    next_uid: u64,
    part_len: u32,
    num_files: u32,
    num_dirs: u32,
) -> Result<Vec<u8>, String> {
    let mut buf = vec![0u8; SECTOR_BYTES];
    buf[16..28].copy_from_slice(ts);
    buf[28..32].copy_from_slice(&1u32.to_le_bytes()); // Close Integrity
    buf[40..48].copy_from_slice(&next_uid.to_le_bytes());
    buf[72..76].copy_from_slice(&1u32.to_le_bytes());
    buf[76..80].copy_from_slice(&46u32.to_le_bytes());
    buf[80..84].copy_from_slice(&0u32.to_le_bytes());
    buf[84..88].copy_from_slice(&part_len.to_le_bytes());
    buf[88..120].copy_from_slice(&encode_regid(b"*RayInk UDF", b"", 0)?);
    buf[120..124].copy_from_slice(&num_files.to_le_bytes());
    buf[124..128].copy_from_slice(&num_dirs.to_le_bytes());
    buf[128..130].copy_from_slice(&UDF_REV.to_le_bytes());
    buf[130..132].copy_from_slice(&UDF_REV.to_le_bytes());
    buf[132..134].copy_from_slice(&UDF_REV.to_le_bytes());
    stamp_tag(&mut buf, TAG_LVID, loc, Some(134 - 16), 3, 1);
    Ok(buf)
}

fn make_avdp(loc: u32) -> Vec<u8> {
    let mut buf = vec![0u8; SECTOR_BYTES];
    buf[16..24].copy_from_slice(&encode_extent_ad(VDS_SECTORS * SECTOR_BYTES as u32, MVDS_LBA));
    buf[24..32].copy_from_slice(&encode_extent_ad(VDS_SECTORS * SECTOR_BYTES as u32, RVDS_LBA));
    stamp_tag(&mut buf, TAG_AVDP, loc, Some(512 - 16), 3, 1);
    buf
}

fn make_fsd(label: &str, root_fe_block: u32, ts: &[u8; 12]) -> Result<Vec<u8>, String> {
    let mut buf = vec![0u8; SECTOR_BYTES];
    buf[16..28].copy_from_slice(ts);
    buf[28..30].copy_from_slice(&3u16.to_le_bytes());
    buf[30..32].copy_from_slice(&3u16.to_le_bytes());
    buf[32..36].copy_from_slice(&1u32.to_le_bytes());
    buf[36..40].copy_from_slice(&1u32.to_le_bytes());
    buf[48..112].copy_from_slice(&encode_charspec());
    buf[112..240].copy_from_slice(&encode_dstring(label, 128));
    buf[240..304].copy_from_slice(&encode_charspec());
    buf[304..336].copy_from_slice(&encode_dstring(label, 32));
    buf[400..416].copy_from_slice(&encode_long_ad(SECTOR_BYTES as u32, root_fe_block, 0, 0));
    let mut sfx = [0u8; 4];
    sfx[0..2].copy_from_slice(&UDF_REV.to_le_bytes());
    sfx[2..4].copy_from_slice(&0x0003u16.to_le_bytes());
    buf[416..448].copy_from_slice(&encode_regid(b"*OSTA UDF Compliant", &sfx, 0)?);
    stamp_tag(&mut buf, TAG_FSD, 0, Some(512 - 16), 3, 1);
    Ok(buf)
}

fn make_fid(fid_block: u32, characteristics: u8, name: &str, target_fe_block: u32, target_uid: u64) -> Vec<u8> {
    let fid_name = if name.is_empty() { Vec::new() } else { encode_osta_cs0(name) };
    let l_fi = fid_name.len();
    let total = ((38 + l_fi + 3) / 4) * 4;
    let mut buf = vec![0u8; total];
    buf[16..18].copy_from_slice(&1u16.to_le_bytes());
    buf[18] = characteristics;
    buf[19] = l_fi as u8;
    buf[20..36].copy_from_slice(&encode_long_ad(SECTOR_BYTES as u32, target_fe_block, 0, target_uid as u32));
    buf[38..38 + l_fi].copy_from_slice(&fid_name);
    stamp_tag(&mut buf, TAG_FID, fid_block, Some(total - 16), 3, 1);
    buf
}

fn make_dir_stream(nodes: &[Node], idx: usize, parent_idx: usize) -> Vec<u8> {
    let node = &nodes[idx];
    let parent = &nodes[parent_idx];
    let mut stream = Vec::new();
    let p_blk = node.data_block + (stream.len() / SECTOR_BYTES) as u32;
    stream.extend_from_slice(&make_fid(p_blk, 0x0A, "", parent.fe_block, parent.unique_id));
    for &ch_idx in &node.children {
        let ch = &nodes[ch_idx];
        let c_blk = node.data_block + (stream.len() / SECTOR_BYTES) as u32;
        let chars = if ch.is_dir { 0x02 } else { 0x00 };
        stream.extend_from_slice(&make_fid(c_blk, chars, &ch.name, ch.fe_block, ch.unique_id));
    }
    debug_assert_eq!(stream.len() as u64, node.dir_bytes);
    let rem = stream.len() % SECTOR_BYTES;
    if rem != 0 {
        stream.resize(stream.len() + (SECTOR_BYTES - rem), 0);
    }
    stream
}

fn make_fe(node: &Node, link_count: u16, byte_len: u64, data_block: u32, ts: &[u8; 12]) -> Result<Vec<u8>, String> {
    let mut buf = vec![0u8; SECTOR_BYTES];
    let file_type = if node.is_dir { 4u8 } else { 5u8 };
    buf[20..22].copy_from_slice(&4u16.to_le_bytes()); // strategy 4
    buf[24..26].copy_from_slice(&1u16.to_le_bytes()); // max_entries 1
    buf[27] = file_type;
    buf[36..40].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    buf[40..44].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    let perms = if node.is_dir { 0x14A5u32 } else { 0x1084u32 };
    buf[44..48].copy_from_slice(&perms.to_le_bytes());
    buf[48..50].copy_from_slice(&link_count.to_le_bytes());
    let n_blocks = (byte_len + SECTOR_BYTES as u64 - 1) / SECTOR_BYTES as u64;
    buf[56..64].copy_from_slice(&byte_len.to_le_bytes());
    buf[64..72].copy_from_slice(&n_blocks.to_le_bytes());
    buf[72..84].copy_from_slice(ts);
    buf[84..96].copy_from_slice(ts);
    buf[96..108].copy_from_slice(ts);
    buf[108..112].copy_from_slice(&1u32.to_le_bytes()); // checkpoint
    buf[128..160].copy_from_slice(&encode_regid(b"*RayInk UDF", b"", 0)?);
    let ads = short_ads_for_extent(byte_len, data_block);
    buf[160..168].copy_from_slice(&node.unique_id.to_le_bytes());
    buf[172..176].copy_from_slice(&(ads.len() as u32).to_le_bytes());
    buf[176..176 + ads.len()].copy_from_slice(&ads);
    stamp_tag(&mut buf, TAG_FE, node.fe_block, Some(176 + ads.len() - 16), 3, 1);
    Ok(buf)
}

fn write_sector(f: &mut File, lba: u64, data: &[u8]) -> Result<(), String> {
    debug_assert_eq!(data.len(), SECTOR_BYTES);
    f.seek(SeekFrom::Start(lba * SECTOR_BYTES as u64)).map_err(|e| format!("seek LBA {lba}: {e}"))?;
    f.write_all(data).map_err(|e| format!("write LBA {lba}: {e}"))
}

fn stream_file_to_lba(dst: &mut File, lba: u64, src_path: &Path, expected_size: u64) -> Result<(), String> {
    dst.seek(SeekFrom::Start(lba * SECTOR_BYTES as u64)).map_err(|e| format!("seek LBA {lba}: {e}"))?;
    let mut src = File::open(src_path).map_err(|e| format!("open {}: {e}", src_path.display()))?;
    let mut buf = vec![0u8; COPY_BUF_BYTES];
    let mut written = 0u64;
    loop {
        let n = src.read(&mut buf).map_err(|e| format!("read {}: {e}", src_path.display()))?;
        if n == 0 {
            break;
        }
        dst.write_all(&buf[..n]).map_err(|e| format!("write dst: {e}"))?;
        written += n as u64;
    }
    if written != expected_size {
        return Err(format!("file {} changed size during copy ({written} != {expected_size})", src_path.display()));
    }
    let rem = (written % SECTOR_BYTES as u64) as usize;
    if rem != 0 {
        dst.write_all(&vec![0u8; SECTOR_BYTES - rem]).map_err(|e| format!("pad dst: {e}"))?;
    }
    Ok(())
}

/// Write the UDF 2.01 filesystem (headers, metadata, user files, backup AVDP) to `out_path`.
pub fn write_udf_image(out_path: &Path, plan: &HybridPlan) -> Result<(), String> {
    if plan.summary.mode != "udf" {
        return Err(format!("expected a UDF plan, got {:?}", plan.summary.mode));
    }
    let tree = plan.tree.as_ref().ok_or_else(|| "missing UDF tree in plan".to_string())?;
    validate_output_path(out_path, Some(&tree.source_paths), None)?;
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
    }

    let label = &plan.summary.volume_label;
    let total_sectors = plan.summary.total_clusters * SECTORS_PER_CLUSTER as u64;
    let part_len = ((plan.summary.total_clusters - 1) * SECTORS_PER_CLUSTER as u64 - PART_START_LBA as u64) as u32;
    let now = unix_now_f64();
    let ts_now = encode_timestamp(now);
    let label_hash = crc16_itu(label.as_bytes()) as u32;
    let label_prefix: String = label.chars().take(16).collect();
    let vol_set_id = format!("{:08X}{:08X}{}", (now as u64) as u32, label_hash, label_prefix);

    let mut f = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(out_path)
        .map_err(|e| format!("create {}: {e}", out_path.display()))?;
    f.set_len(total_sectors * SECTOR_BYTES as u64).map_err(|e| format!("set_len: {e}"))?;

    // 1. VRS (LBA 16..18)
    write_sector(&mut f, 16, &make_vrs_sector(b"BEA01"))?;
    write_sector(&mut f, 17, &make_vrs_sector(b"NSR03"))?;
    write_sector(&mut f, 18, &make_vrs_sector(b"TEA01"))?;

    // 2. Main VDS & Reserve VDS
    for base in [MVDS_LBA, RVDS_LBA] {
        write_sector(&mut f, base as u64, &make_pvd(base, label, &vol_set_id, &ts_now)?)?;
        write_sector(&mut f, (base + 1) as u64, &make_iuvd(base + 1, label)?)?;
        write_sector(&mut f, (base + 2) as u64, &make_pd(base + 2, PART_START_LBA, part_len)?)?;
        write_sector(&mut f, (base + 3) as u64, &make_lvd(base + 3, label)?)?;
        write_sector(&mut f, (base + 4) as u64, &make_usd(base + 4))?;
        write_sector(&mut f, (base + 5) as u64, &make_td(base + 5))?;
    }

    // 3. LVID
    write_sector(
        &mut f,
        LVID_LBA as u64,
        &make_lvid(LVID_LBA, &ts_now, tree.next_uid, part_len, tree.files.len() as u32, tree.dirs.len() as u32)?,
    )?;
    write_sector(&mut f, (LVID_LBA + 1) as u64, &make_td(LVID_LBA + 1))?;

    // 4. Primary AVDP
    write_sector(&mut f, AVDP_LBA as u64, &make_avdp(AVDP_LBA))?;

    // 5. File Set Descriptor
    write_sector(&mut f, PART_START_LBA as u64, &make_fsd(label, tree.nodes[0].fe_block, &ts_now)?)?;

    // 6. Directory FEs and FID streams
    for &(d_idx, parent_idx) in &tree.dirs {
        let dnode = &tree.nodes[d_idx];
        let subdirs = dnode.children.iter().filter(|&&c| tree.nodes[c].is_dir).count() as u16;
        let links = 1 + subdirs;
        let ts = encode_timestamp(dnode.mtime);
        let fe = make_fe(dnode, links, dnode.dir_bytes, dnode.data_block, &ts)?;
        write_sector(&mut f, PART_START_LBA as u64 + dnode.fe_block as u64, &fe)?;
        let stream = make_dir_stream(&tree.nodes, d_idx, parent_idx);
        f.seek(SeekFrom::Start((PART_START_LBA as u64 + dnode.data_block as u64) * SECTOR_BYTES as u64))
            .map_err(|e| format!("seek dir stream: {e}"))?;
        f.write_all(&stream).map_err(|e| format!("write dir stream: {e}"))?;
    }

    // 7. File FEs and streamed file payloads
    for &(f_idx, _) in &tree.files {
        let fnode = &tree.nodes[f_idx];
        let ts = encode_timestamp(fnode.mtime);
        let fe = make_fe(fnode, 1, fnode.size, fnode.data_block, &ts)?;
        write_sector(&mut f, PART_START_LBA as u64 + fnode.fe_block as u64, &fe)?;
        if fnode.size > 0 {
            let src = fnode.src_path.as_ref().ok_or_else(|| "missing src_path for file".to_string())?;
            stream_file_to_lba(&mut f, PART_START_LBA as u64 + fnode.data_block as u64, src, fnode.size)?;
        }
    }

    // 8. Backup AVDP at last sector
    write_sector(&mut f, total_sectors - 1, &make_avdp((total_sectors - 1) as u32))?;
    Ok(())
}

/// Copy `plan.summary.base_iso` to `out_path` starting at LBA 0 and pre-size for the outer artwork.
pub fn write_base_iso(out_path: &Path, plan: &HybridPlan) -> Result<(), String> {
    if plan.summary.mode != "base_iso" {
        return Err(format!("expected a base_iso plan, got {:?}", plan.summary.mode));
    }
    let iso_str = plan.summary.base_iso.as_ref().ok_or_else(|| "missing base_iso in plan".to_string())?;
    let iso_path = Path::new(iso_str);
    validate_output_path(out_path, None, Some(iso_path))?;
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
    }
    let total_bytes = plan.summary.total_clusters * CLUSTER_USER as u64;
    let mut src = File::open(iso_path).map_err(|e| format!("open {}: {e}", iso_path.display()))?;
    let mut dst = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(out_path)
        .map_err(|e| format!("create {}: {e}", out_path.display()))?;
    let mut buf = vec![0u8; COPY_BUF_BYTES];
    loop {
        let n = src.read(&mut buf).map_err(|e| format!("read base ISO: {e}"))?;
        if n == 0 {
            break;
        }
        dst.write_all(&buf[..n]).map_err(|e| format!("write base ISO copy: {e}"))?;
    }
    dst.set_len(total_bytes).map_err(|e| format!("set_len: {e}"))?;
    if plan.summary.base_iso_udf.unwrap_or(false) {
        let mut orig_avdp = read_sector(&mut src, AVDP_LBA as u64)?;
        let ver = u16::from_le_bytes([orig_avdp[2], orig_avdp[3]]);
        let ser = u16::from_le_bytes([orig_avdp[6], orig_avdp[7]]);
        let crc_len = u16::from_le_bytes([orig_avdp[10], orig_avdp[11]]) as usize;
        let total_sectors = plan.summary.total_clusters * SECTORS_PER_CLUSTER as u64;
        stamp_tag(&mut orig_avdp, TAG_AVDP, (total_sectors - 1) as u32, Some(crc_len), ver, ser);
        write_sector(&mut dst, total_sectors - 1, &orig_avdp)?;
    }
    Ok(())
}

// ------------------------------------------------------------------ UDF verifier ----

#[derive(Clone, Debug, Serialize)]
pub struct VerifiedFile {
    pub size: u64,
    pub start_lba: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct VerifiedUdf {
    pub volume_label: String,
    pub total_sectors: u64,
    pub part_start: u32,
    pub part_len: u32,
    pub file_count: usize,
    pub dir_count: usize,
    pub data_bytes: u64,
    pub files: HashMap<String, VerifiedFile>,
}

fn read_fe_data(fe_buf: &[u8], part_start: u64) -> Result<(u8, u64, Vec<(u64, u64)>), String> {
    verify_tag(fe_buf, Some(TAG_FE), None, Some(3))?;
    let file_type = fe_buf[27];
    let icb_flags = u16::from_le_bytes([fe_buf[34], fe_buf[35]]);
    let ad_type = icb_flags & 7;
    if ad_type != 0 {
        return Err(format!("unsupported ICB allocation descriptor type: {ad_type}"));
    }
    let info_len = u64::from_le_bytes(fe_buf[56..64].try_into().unwrap());
    let l_ea = u32::from_le_bytes(fe_buf[168..172].try_into().unwrap()) as usize;
    let l_ad = u32::from_le_bytes(fe_buf[172..176].try_into().unwrap()) as usize;
    let mut pos = 176 + l_ea;
    let end = (pos + l_ad).min(fe_buf.len());
    let mut extents = Vec::new();
    while pos + 8 <= end {
        let ext_len = (u32::from_le_bytes(fe_buf[pos..pos + 4].try_into().unwrap()) & 0x3FFF_FFFF) as u64;
        let ext_blk = u32::from_le_bytes(fe_buf[pos + 4..pos + 8].try_into().unwrap()) as u64;
        if ext_len > 0 {
            extents.push((part_start + ext_blk, ext_len));
        }
        pos += 8;
    }
    Ok((file_type, info_len, extents))
}

fn read_extents_bytes(f: &mut File, extents: &[(u64, u64)], info_len: u64) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(info_len as usize);
    let mut rem = info_len;
    for &(lba, len) in extents {
        let take = rem.min(len) as usize;
        f.seek(SeekFrom::Start(lba * SECTOR_BYTES as u64)).map_err(|e| format!("seek LBA {lba}: {e}"))?;
        let mut chunk = vec![0u8; take];
        f.read_exact(&mut chunk).map_err(|e| format!("short read in extent at LBA {lba}: {e}"))?;
        out.extend_from_slice(&chunk);
        rem -= take as u64;
        if rem == 0 {
            break;
        }
    }
    Ok(out)
}

/// Independently parse and validate a UDF 2.01 image's structure, CRCs, and file tree.
pub fn verify_udf_image(img_path: &Path) -> Result<VerifiedUdf, String> {
    let total_size = fs::metadata(img_path).map_err(|e| format!("stat {}: {e}", img_path.display()))?.len();
    let sb = SECTOR_BYTES as u64;
    if total_size < (PART_START_LBA as u64 + 2) * sb || total_size % sb != 0 {
        return Err(format!("invalid UDF image size: {total_size} bytes"));
    }
    let total_sectors = total_size / sb;
    let mut f = File::open(img_path).map_err(|e| format!("open {}: {e}", img_path.display()))?;

    for (lba, ident) in [(16u64, b"BEA01"), (17, b"NSR03"), (18, b"TEA01")] {
        let sec = read_sector(&mut f, lba)?;
        if &sec[1..6] != ident {
            return Err(format!("missing VRS {:?} at LBA {lba}", String::from_utf8_lossy(ident)));
        }
    }

    let avdp = read_sector(&mut f, AVDP_LBA as u64)?;
    verify_tag(&avdp, Some(TAG_AVDP), Some(AVDP_LBA), Some(3))?;
    let mvds_len = u32::from_le_bytes(avdp[16..20].try_into().unwrap()) as u64;
    let mvds_loc = u32::from_le_bytes(avdp[20..24].try_into().unwrap()) as u64;
    let rvds_len = u32::from_le_bytes(avdp[24..28].try_into().unwrap()) as u64;
    let rvds_loc = u32::from_le_bytes(avdp[28..32].try_into().unwrap()) as u64;

    let backup_avdp = read_sector(&mut f, total_sectors - 1)?;
    verify_tag(&backup_avdp, Some(TAG_AVDP), Some((total_sectors - 1) as u32), Some(3))?;

    let mut part_start: Option<u32> = None;
    let mut part_len: Option<u32> = None;
    let mut fsd_block: Option<u32> = None;
    let mut lvid_loc: Option<u32> = None;
    let mut volume_label = String::new();

    for (seq_loc, seq_len) in [(mvds_loc, mvds_len), (rvds_loc, rvds_len)] {
        let n_sec = seq_len / sb;
        for k in 0..n_sec {
            let lba = seq_loc + k;
            let sec = read_sector(&mut f, lba)?;
            let (tag_id, _, _) = verify_tag(&sec, None, Some(lba as u32), Some(3))?;
            if tag_id == TAG_TD {
                break;
            }
            if seq_loc == mvds_loc {
                if tag_id == TAG_PD {
                    part_start = Some(u32::from_le_bytes(sec[188..192].try_into().unwrap()));
                    part_len = Some(u32::from_le_bytes(sec[192..196].try_into().unwrap()));
                } else if tag_id == TAG_LVD {
                    let dlen = sec[211] as usize;
                    volume_label = if dlen > 0 { decode_osta_cs0(&sec[84..84 + dlen])? } else { String::new() };
                    fsd_block = Some(u32::from_le_bytes(sec[252..256].try_into().unwrap()));
                    lvid_loc = Some(u32::from_le_bytes(sec[436..440].try_into().unwrap()));
                }
            }
        }
    }

    let (part_start, part_len, fsd_block, lvid_loc) = match (part_start, part_len, fsd_block, lvid_loc) {
        (Some(ps), Some(pl), Some(fb), Some(ll)) => (ps, pl, fb, ll),
        _ => return Err("incomplete UDF VDS (missing PD/LVD)".into()),
    };

    let lvid = read_sector(&mut f, lvid_loc as u64)?;
    verify_tag(&lvid, Some(TAG_LVID), Some(lvid_loc), Some(3))?;
    let lvid_files = u32::from_le_bytes(lvid[120..124].try_into().unwrap()) as usize;
    let lvid_dirs = u32::from_le_bytes(lvid[124..128].try_into().unwrap()) as usize;

    let fsd = read_sector(&mut f, part_start as u64 + fsd_block as u64)?;
    verify_tag(&fsd, Some(TAG_FSD), Some(fsd_block), Some(3))?;
    let root_fe_block = u32::from_le_bytes(fsd[404..408].try_into().unwrap());

    let mut files_out = HashMap::new();
    let mut dir_count = 0usize;

    fn walk_dir(
        f: &mut File,
        part_start: u64,
        fe_block: u32,
        prefix: &str,
        files_out: &mut HashMap<String, VerifiedFile>,
        dir_count: &mut usize,
    ) -> Result<(), String> {
        *dir_count += 1;
        let fe = read_sector(f, part_start + fe_block as u64)?;
        verify_tag(&fe, Some(TAG_FE), Some(fe_block), Some(3))?;
        let (ftype, info_len, extents) = read_fe_data(&fe, part_start)?;
        if ftype != 4 {
            return Err(format!("expected directory FE at block {fe_block}, got type {ftype}"));
        }
        let stream = read_extents_bytes(f, &extents, info_len)?;
        let mut off = 0usize;
        while off < stream.len() {
            let fid = &stream[off..];
            verify_tag(fid, Some(TAG_FID), None, Some(3))?;
            let chars = fid[18];
            let l_fi = fid[19] as usize;
            let child_fe_block = u32::from_le_bytes(fid[24..28].try_into().unwrap());
            let l_iu = u16::from_le_bytes([fid[36], fid[37]]) as usize;
            let fid_len = ((38 + l_iu + l_fi + 3) / 4) * 4;
            if off + fid_len > stream.len() {
                return Err(format!("truncated FID at offset {off}"));
            }
            if (chars & 0x08) == 0 {
                let name = decode_osta_cs0(&fid[38 + l_iu..38 + l_iu + l_fi])?;
                let rel = if prefix.is_empty() { name } else { format!("{prefix}/{name}") };
                if (chars & 0x02) != 0 {
                    walk_dir(f, part_start, child_fe_block, &rel, files_out, dir_count)?;
                } else {
                    let cfe = read_sector(f, part_start + child_fe_block as u64)?;
                    verify_tag(&cfe, Some(TAG_FE), Some(child_fe_block), Some(3))?;
                    let (cftype, csize, cext) = read_fe_data(&cfe, part_start)?;
                    if cftype != 5 {
                        return Err(format!("expected regular file FE for {rel}, got {cftype}"));
                    }
                    let start_lba = cext.first().map(|e| e.0).unwrap_or(0);
                    files_out.insert(rel, VerifiedFile { size: csize, start_lba });
                }
            }
            off += fid_len;
        }
        Ok(())
    }

    walk_dir(&mut f, part_start as u64, root_fe_block, "", &mut files_out, &mut dir_count)?;

    if files_out.len() != lvid_files || dir_count != lvid_dirs {
        return Err(format!(
            "LVID count mismatch: LVID=({lvid_files} files, {lvid_dirs} dirs) vs tree=({} files, {dir_count} dirs)",
            files_out.len()
        ));
    }

    let data_bytes = files_out.values().map(|v| v.size).sum();
    Ok(VerifiedUdf {
        volume_label,
        total_sectors,
        part_start,
        part_len,
        file_count: files_out.len(),
        dir_count,
        data_bytes,
        files: files_out,
    })
}

/// Human-readable byte size string.
pub fn format_size(n_bytes: u64) -> String {
    let mut n = n_bytes as f64;
    for unit in ["B", "KiB", "MiB", "GiB"] {
        if n < 1024.0 || unit == "GiB" {
            return if unit == "B" { format!("{} B", n as u64) } else { format!("{n:.2} {unit}") };
        }
        n /= 1024.0;
    }
    format!("{n:.2} GiB")
}
