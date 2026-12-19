//! Minimal zero-dependency NPY v1.0 writer & reader for `.target.npy` interoperability.
//! Supports C-contiguous:
//!   - 3D `<f4` `(nr, nt, 3)` (color target)
//!   - 2D `<f4` `(nr, nt)` (mono grayscale target)
//!   - 2D `|b1` `(nr, nt)` (binary 1-bit target)
//!   - 2D/3D `|u1` on read (legacy uint8 targets)

use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

#[derive(Clone, Debug)]
pub enum TargetArray {
    RgbF32 { nr: usize, nt: usize, data: Vec<f32> },
    GrayF32 { nr: usize, nt: usize, data: Vec<f32> },
    Bool2D { nr: usize, nt: usize, data: Vec<bool> },
}

impl TargetArray {
    pub fn nr(&self) -> usize {
        match self {
            TargetArray::RgbF32 { nr, .. } | TargetArray::GrayF32 { nr, .. } | TargetArray::Bool2D { nr, .. } => *nr,
        }
    }
    pub fn nt(&self) -> usize {
        match self {
            TargetArray::RgbF32 { nt, .. } | TargetArray::GrayF32 { nt, .. } | TargetArray::Bool2D { nt, .. } => *nt,
        }
    }
    pub fn is_2d(&self) -> bool {
        !matches!(self, TargetArray::RgbF32 { .. })
    }
    /// Sample element at `(ri, ti)` as `[f64; 3]` (grayscale/bool replicated across channels).
    #[inline]
    pub fn get_rgb(&self, ri: usize, ti: usize) -> [f64; 3] {
        match self {
            TargetArray::RgbF32 { nt, data, .. } => {
                let o = (ri * nt + ti) * 3;
                [data[o] as f64, data[o + 1] as f64, data[o + 2] as f64]
            }
            TargetArray::GrayF32 { nt, data, .. } => {
                let v = data[ri * nt + ti] as f64;
                [v, v, v]
            }
            TargetArray::Bool2D { nt, data, .. } => {
                let v = if data[ri * nt + ti] { 1.0 } else { 0.0 };
                [v, v, v]
            }
        }
    }
}

fn write_header(f: &mut File, descr: &str, shape: &[usize]) -> Result<(), String> {
    let shape_str = match shape {
        [a] => format!("({a},)"),
        [a, b] => format!("({a}, {b})"),
        [a, b, c] => format!("({a}, {b}, {c})"),
        _ => return Err("unsupported NPY shape rank".into()),
    };
    let mut dict = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_str}, }}");
    // Pad header length so (10 + header_len) is divisible by 64, ending with '\n'
    let prefix_len = 10usize;
    let total = prefix_len + dict.len() + 1;
    let pad = (64 - (total % 64)) % 64;
    for _ in 0..pad {
        dict.push(' ');
    }
    dict.push('\n');
    let hlen = dict.len() as u16;
    f.write_all(b"\x93NUMPY\x01\x00").map_err(|e| format!("write npy magic: {e}"))?;
    f.write_all(&hlen.to_le_bytes()).map_err(|e| format!("write npy hlen: {e}"))?;
    f.write_all(dict.as_bytes()).map_err(|e| format!("write npy header: {e}"))?;
    Ok(())
}

pub fn save_target(path: &Path, arr: &TargetArray) -> Result<(), String> {
    let mut f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    match arr {
        TargetArray::RgbF32 { nr, nt, data } => {
            debug_assert_eq!(data.len(), nr * nt * 3);
            write_header(&mut f, "<f4", &[*nr, *nt, 3])?;
            let mut buf = Vec::with_capacity(data.len() * 4);
            for &v in data {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            f.write_all(&buf).map_err(|e| format!("write npy data: {e}"))?;
        }
        TargetArray::GrayF32 { nr, nt, data } => {
            debug_assert_eq!(data.len(), nr * nt);
            write_header(&mut f, "<f4", &[*nr, *nt])?;
            let mut buf = Vec::with_capacity(data.len() * 4);
            for &v in data {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            f.write_all(&buf).map_err(|e| format!("write npy data: {e}"))?;
        }
        TargetArray::Bool2D { nr, nt, data } => {
            debug_assert_eq!(data.len(), nr * nt);
            write_header(&mut f, "|b1", &[*nr, *nt])?;
            let bytes: Vec<u8> = data.iter().map(|&b| u8::from(b)).collect();
            f.write_all(&bytes).map_err(|e| format!("write npy data: {e}"))?;
        }
    }
    Ok(())
}

fn parse_str_field(header: &str, key: &str) -> Result<String, String> {
    let needle = format!("'{key}':");
    let start = header.find(&needle).ok_or_else(|| format!("missing {key} in NPY header"))? + needle.len();
    let rest = header[start..].trim_start();
    let quote = rest.chars().next().ok_or_else(|| format!("invalid {key} in NPY header"))?;
    if quote != '\'' && quote != '"' {
        return Err(format!("expected quoted string for {key}"));
    }
    let inner = &rest[1..];
    let end = inner.find(quote).ok_or_else(|| format!("unterminated {key} in NPY header"))?;
    Ok(inner[..end].to_string())
}

fn parse_shape(header: &str) -> Result<Vec<usize>, String> {
    let needle = "'shape':";
    let start = header.find(needle).ok_or_else(|| "missing shape in NPY header".to_string())? + needle.len();
    let rest = header[start..].trim_start();
    let open = rest.find('(').ok_or_else(|| "missing '(' for shape".to_string())? + 1;
    let close = rest[open..].find(')').ok_or_else(|| "missing ')' for shape".to_string())? + open;
    let mut dims = Vec::new();
    for tok in rest[open..close].split(',') {
        let t = tok.trim();
        if !t.is_empty() {
            dims.push(t.parse::<usize>().map_err(|_| format!("invalid shape dim {t:?}"))?);
        }
    }
    Ok(dims)
}

pub fn load_target(path: &Path) -> Result<TargetArray, String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).map_err(|e| format!("read npy magic: {e}"))?;
    if &magic[..6] != b"\x93NUMPY" {
        return Err("invalid NPY magic".into());
    }
    let hlen = match magic[6] {
        1 => {
            let mut b = [0u8; 2];
            f.read_exact(&mut b).map_err(|e| format!("read npy hlen: {e}"))?;
            u16::from_le_bytes(b) as usize
        }
        2 => {
            let mut b = [0u8; 4];
            f.read_exact(&mut b).map_err(|e| format!("read npy hlen: {e}"))?;
            u32::from_le_bytes(b) as usize
        }
        v => return Err(format!("unsupported NPY version {v}")),
    };
    let mut hbuf = vec![0u8; hlen];
    f.read_exact(&mut hbuf).map_err(|e| format!("read npy header: {e}"))?;
    let header = std::str::from_utf8(&hbuf).map_err(|_| "non-UTF-8 NPY header".to_string())?;
    if header.contains("'fortran_order': True") {
        return Err("Fortran-order NPY arrays are not supported".into());
    }
    let descr = parse_str_field(header, "descr")?;
    let shape = parse_shape(header)?;
    let mut body = Vec::new();
    f.read_to_end(&mut body).map_err(|e| format!("read npy body: {e}"))?;

    match (descr.as_str(), shape.as_slice()) {
        ("<f4", [nr, nt, 3]) => {
            let expected = nr * nt * 3 * 4;
            if body.len() != expected {
                return Err(format!("NPY size mismatch: got {}, expected {expected}", body.len()));
            }
            let data = body.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            Ok(TargetArray::RgbF32 { nr: *nr, nt: *nt, data })
        }
        ("<f4", [nr, nt]) => {
            let expected = nr * nt * 4;
            if body.len() != expected {
                return Err(format!("NPY size mismatch: got {}, expected {expected}", body.len()));
            }
            let data = body.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            Ok(TargetArray::GrayF32 { nr: *nr, nt: *nt, data })
        }
        ("<f8", [nr, nt, 3]) => {
            let expected = nr * nt * 3 * 8;
            if body.len() != expected {
                return Err(format!("NPY size mismatch: got {}, expected {expected}", body.len()));
            }
            let data = body.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32).collect();
            Ok(TargetArray::RgbF32 { nr: *nr, nt: *nt, data })
        }
        ("<f8", [nr, nt]) => {
            let expected = nr * nt * 8;
            if body.len() != expected {
                return Err(format!("NPY size mismatch: got {}, expected {expected}", body.len()));
            }
            let data = body.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32).collect();
            Ok(TargetArray::GrayF32 { nr: *nr, nt: *nt, data })
        }
        ("|b1", [nr, nt]) => {
            let expected = nr * nt;
            if body.len() != expected {
                return Err(format!("NPY size mismatch: got {}, expected {expected}", body.len()));
            }
            let data = body.into_iter().map(|b| b != 0).collect();
            Ok(TargetArray::Bool2D { nr: *nr, nt: *nt, data })
        }
        ("|u1", [nr, nt, 3]) => {
            let expected = nr * nt * 3;
            if body.len() != expected {
                return Err(format!("NPY size mismatch: got {}, expected {expected}", body.len()));
            }
            let data = body.into_iter().map(|b| b as f32 / 255.0).collect();
            Ok(TargetArray::RgbF32 { nr: *nr, nt: *nt, data })
        }
        ("|u1", [nr, nt]) => {
            let expected = nr * nt;
            if body.len() != expected {
                return Err(format!("NPY size mismatch: got {}, expected {expected}", body.len()));
            }
            let data = body.into_iter().map(|b| b as f32 / 255.0).collect();
            Ok(TargetArray::GrayF32 { nr: *nr, nt: *nt, data })
        }
        _ => Err(format!("unsupported NPY descr={descr} shape={shape:?}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn npy_roundtrip_all_kinds() {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../out/tmp").join(format!("npy_{nanos}"));
        std::fs::create_dir_all(&dir).unwrap();

        let cases = [
            ("rgb.npy", TargetArray::RgbF32 { nr: 2, nt: 3, data: (0..18).map(|i| i as f32 / 18.0).collect() }),
            ("gray.npy", TargetArray::GrayF32 { nr: 3, nt: 4, data: (0..12).map(|i| i as f32 / 12.0).collect() }),
            ("bool.npy", TargetArray::Bool2D { nr: 2, nt: 5, data: (0..10).map(|i| i % 2 == 0).collect() }),
        ];
        for (nm, arr) in &cases {
            let p = dir.join(nm);
            save_target(&p, arr).unwrap();
            let back = load_target(&p).unwrap();
            assert_eq!(back.nr(), arr.nr());
            assert_eq!(back.nt(), arr.nt());
            assert_eq!(back.is_2d(), arr.is_2d());
            assert_eq!(back.get_rgb(1, 2), arr.get_rgb(1, 2));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
