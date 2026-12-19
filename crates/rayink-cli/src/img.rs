//! Native-representation image loading, resizing, binarization, and 1-bit packing.
//!
//! Explicitly detects native 1-bit PNG/BMP/TIFF files before decoding so `--binary`
//! passes them straight through without expanding to 24-bit RGB.

use fast_image_resize::images::Image as FirImage;
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use image::{ColorType, DynamicImage, ImageDecoder, ImageReader};
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

#[derive(Clone, Debug)]
pub enum LoadedImage {
    /// Tightly packed row-major MSB-first 1-bit pixels (`row_stride = (w + 7) / 8`).
    Bit1 {
        w: usize,
        h: usize,
        row_stride: usize,
        data: Vec<u8>,
    },
    Luma8 {
        w: usize,
        h: usize,
        data: Vec<u8>,
    },
    Rgb8 {
        w: usize,
        h: usize,
        data: Vec<u8>,
    },
}

impl LoadedImage {
    pub fn size(&self) -> (usize, usize) {
        match self {
            LoadedImage::Bit1 { w, h, .. } | LoadedImage::Luma8 { w, h, .. } | LoadedImage::Rgb8 { w, h, .. } => {
                (*w, *h)
            }
        }
    }
    pub fn is_1bit(&self) -> bool {
        matches!(self, LoadedImage::Bit1 { .. })
    }
    pub fn is_luma(&self) -> bool {
        matches!(self, LoadedImage::Luma8 { .. })
    }
    #[inline]
    pub fn get_bit(&self, y: usize, x: usize) -> bool {
        match self {
            LoadedImage::Bit1 { row_stride, data, .. } => ((data[y * row_stride + (x >> 3)] >> (7 - (x & 7))) & 1) != 0,
            LoadedImage::Luma8 { w, data, .. } => data[y * w + x] >= 128,
            LoadedImage::Rgb8 { w, data, .. } => {
                let o = (y * w + x) * 3;
                let yv = 0.299 * data[o] as f64 + 0.587 * data[o + 1] as f64 + 0.114 * data[o + 2] as f64;
                yv >= 128.0
            }
        }
    }
    /// Convert any image to 8-bit grayscale (`Luma8`), matching Pillow `img.convert("L")`.
    pub fn to_luma8(&self) -> LoadedImage {
        match self {
            LoadedImage::Luma8 { .. } => self.clone(),
            LoadedImage::Bit1 { w, h, row_stride, data } => {
                let mut out = vec![0u8; w * h];
                for y in 0..*h {
                    let row = &data[y * row_stride..(y + 1) * row_stride];
                    for x in 0..*w {
                        if ((row[x >> 3] >> (7 - (x & 7))) & 1) != 0 {
                            out[y * w + x] = 255;
                        }
                    }
                }
                LoadedImage::Luma8 { w: *w, h: *h, data: out }
            }
            LoadedImage::Rgb8 { w, h, data } => {
                // ITU-R 601-2 luma transform matching Pillow's convert("L")
                let mut out = Vec::with_capacity(w * h);
                for px in data.chunks_exact(3) {
                    let l = (px[0] as u32 * 299 + px[1] as u32 * 587 + px[2] as u32 * 114 + 500) / 1000;
                    out.push(l.min(255) as u8);
                }
                LoadedImage::Luma8 { w: *w, h: *h, data: out }
            }
        }
    }
    /// Invert all pixels in place (`Bit1` XOR, `Luma8`/`Rgb8` `255 - v`).
    pub fn invert(&self) -> LoadedImage {
        match self {
            LoadedImage::Bit1 { w, h, row_stride, data } => {
                let mut out = Vec::with_capacity(data.len());
                let rem = w % 8;
                let last_mask = if rem == 0 { 0xFF } else { 0xFFu8 << (8 - rem) };
                for y in 0..*h {
                    let row = &data[y * row_stride..(y + 1) * row_stride];
                    for (i, &b) in row.iter().enumerate() {
                        let inv = !b;
                        out.push(if i + 1 == *row_stride { inv & last_mask } else { inv });
                    }
                }
                LoadedImage::Bit1 { w: *w, h: *h, row_stride: *row_stride, data: out }
            }
            LoadedImage::Luma8 { w, h, data } => {
                LoadedImage::Luma8 { w: *w, h: *h, data: data.iter().map(|&v| 255 - v).collect() }
            }
            LoadedImage::Rgb8 { w, h, data } => {
                LoadedImage::Rgb8 { w: *w, h: *h, data: data.iter().map(|&v| 255 - v).collect() }
            }
        }
    }
    /// Tightly pack a `Bit1` image into contiguous MSB-first bytes (`ceil(w * h / 8)`).
    pub fn pack_1bit_contiguous(&self) -> Vec<u8> {
        let LoadedImage::Bit1 { w, h, row_stride, data } = self else {
            panic!("pack_1bit_contiguous called on non-Bit1 image");
        };
        if *w == 0 || *h == 0 {
            return Vec::new();
        }
        if *w % 8 == 0 {
            return data.clone();
        }
        let total_bits = w * h;
        let mut out = vec![0u8; (total_bits + 7) / 8];
        let mut bit_idx = 0usize;
        for y in 0..*h {
            let row = &data[y * row_stride..(y + 1) * row_stride];
            for x in 0..*w {
                let b = (row[x >> 3] >> (7 - (x & 7))) & 1;
                if b != 0 {
                    out[bit_idx >> 3] |= 1 << (7 - (bit_idx & 7));
                }
                bit_idx += 1;
            }
        }
        out
    }
}

/// Probe PNG header for native 1-bit grayscale depth and read packed rows directly.
fn try_load_1bit_png(path: &Path) -> Option<Result<LoadedImage, String>> {
    let f = File::open(path).ok()?;
    let decoder = png::Decoder::new(BufReader::new(f));
    let mut reader = decoder.read_info().ok()?;
    let info = reader.info();
    if info.color_type != png::ColorType::Grayscale || info.bit_depth != png::BitDepth::One {
        return None;
    }
    let w = info.width as usize;
    let h = info.height as usize;
    let row_stride = (w + 7) / 8;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let out_info = match reader.next_frame(&mut buf) {
        Ok(i) => i,
        Err(e) => return Some(Err(format!("decode 1-bit PNG {}: {e}", path.display()))),
    };
    let actual_stride = out_info.line_size;
    let data = if actual_stride == row_stride {
        buf[..row_stride * h].to_vec()
    } else {
        let mut packed = Vec::with_capacity(row_stride * h);
        for y in 0..h {
            packed.extend_from_slice(&buf[y * actual_stride..y * actual_stride + row_stride]);
        }
        packed
    };
    Some(Ok(LoadedImage::Bit1 { w, h, row_stride, data }))
}

/// Load an image from disk, preserving native 1-bit PNGs and 8-bit grayscale (`L` / `LA`).
pub fn load_image(path: &Path) -> Result<LoadedImage, String> {
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
    if ext == "png" {
        if let Some(res) = try_load_1bit_png(path) {
            return res;
        }
    }
    // Check image header without allocating limits (matching Pillow MAX_IMAGE_PIXELS = None)
    let mut reader = ImageReader::open(path).map_err(|e| format!("open image {}: {e}", path.display()))?;
    reader = reader.with_guessed_format().map_err(|e| format!("guess format {}: {e}", path.display()))?;
    reader.no_limits();
    let dec = reader.into_decoder().map_err(|e| format!("decode header {}: {e}", path.display()))?;
    let color = dec.color_type();
    let img = DynamicImage::from_decoder(dec).map_err(|e| format!("decode image {}: {e}", path.display()))?;
    let (w, h) = (img.width() as usize, img.height() as usize);
    match color {
        ColorType::L8 => Ok(LoadedImage::Luma8 { w, h, data: img.to_luma8().into_raw() }),
        ColorType::La8 => {
            // Match Pillow's `img.getchannel("L")` for LA mode
            let la = img.to_luma_alpha8().into_raw();
            let l: Vec<u8> = la.chunks_exact(2).map(|p| p[0]).collect();
            Ok(LoadedImage::Luma8 { w, h, data: l })
        }
        _ => Ok(LoadedImage::Rgb8 { w, h, data: img.to_rgb8().into_raw() }),
    }
}

/// Fast SIMD Lanczos3 resize for `Luma8` or `Rgb8`, or nearest-neighbor for `Bit1`.
pub fn resize_image(img: &LoadedImage, new_w: usize, new_h: usize) -> Result<LoadedImage, String> {
    match img {
        LoadedImage::Bit1 { w, h, row_stride, data } => {
            let new_stride = (new_w + 7) / 8;
            let mut out = vec![0u8; new_stride * new_h];
            for y in 0..new_h {
                let sy = ((y as f64 + 0.5) * (*h as f64 / new_h as f64)).floor() as usize;
                let sy = sy.min(h.saturating_sub(1));
                let srow = &data[sy * row_stride..(sy + 1) * row_stride];
                let drow = &mut out[y * new_stride..(y + 1) * new_stride];
                for x in 0..new_w {
                    let sx = ((x as f64 + 0.5) * (*w as f64 / new_w as f64)).floor() as usize;
                    let sx = sx.min(w.saturating_sub(1));
                    if ((srow[sx >> 3] >> (7 - (sx & 7))) & 1) != 0 {
                        drow[x >> 3] |= 1 << (7 - (x & 7));
                    }
                }
            }
            Ok(LoadedImage::Bit1 { w: new_w, h: new_h, row_stride: new_stride, data: out })
        }
        LoadedImage::Luma8 { w, h, data } => {
            let src = FirImage::from_vec_u8(*w as u32, *h as u32, data.clone(), PixelType::U8)
                .map_err(|e| format!("fir src: {e}"))?;
            let mut dst = FirImage::new(new_w as u32, new_h as u32, PixelType::U8);
            let mut resizer = Resizer::new();
            resizer
                .resize(&src, &mut dst, &ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Lanczos3)))
                .map_err(|e| format!("fir resize: {e}"))?;
            Ok(LoadedImage::Luma8 { w: new_w, h: new_h, data: dst.into_vec() })
        }
        LoadedImage::Rgb8 { w, h, data } => {
            let src = FirImage::from_vec_u8(*w as u32, *h as u32, data.clone(), PixelType::U8x3)
                .map_err(|e| format!("fir src: {e}"))?;
            let mut dst = FirImage::new(new_w as u32, new_h as u32, PixelType::U8x3);
            let mut resizer = Resizer::new();
            resizer
                .resize(&src, &mut dst, &ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Lanczos3)))
                .map_err(|e| format!("fir resize: {e}"))?;
            Ok(LoadedImage::Rgb8 { w: new_w, h: new_h, data: dst.into_vec() })
        }
    }
}

/// Match `art.py::make_cartesian_job` / `preview.py::_resize_like_cartesian_job`.
pub fn prepare_cartesian_image(
    img: &LoadedImage,
    r_fit: f64,
    cell_um: f64,
    binary: bool,
    mono: bool,
) -> Result<LoadedImage, String> {
    let mut cur = if binary {
        match img {
            LoadedImage::Bit1 { .. } | LoadedImage::Luma8 { .. } => img.clone(),
            LoadedImage::Rgb8 { .. } => img.to_luma8(),
        }
    } else if mono {
        img.clone()
    } else {
        match img {
            LoadedImage::Rgb8 { .. } => img.clone(),
            _ => {
                let l = img.to_luma8();
                let LoadedImage::Luma8 { w, h, data } = l else { unreachable!() };
                let mut rgb = Vec::with_capacity(w * h * 3);
                for v in data {
                    rgb.extend_from_slice(&[v, v, v]);
                }
                LoadedImage::Rgb8 { w, h, data: rgb }
            }
        }
    };
    let (w, h) = cur.size();
    if cell_um > 0.0 {
        let max_short = ((2.0 * r_fit * 1000.0 / cell_um).round()) as usize;
        let short = w.min(h);
        if max_short > 0 && short > max_short {
            let scale = max_short as f64 / short as f64;
            let nw = (w as f64 * scale).round().max(2.0) as usize;
            let nh = (h as f64 * scale).round().max(2.0) as usize;
            if cur.is_1bit() && !binary {
                cur = cur.to_luma8();
            }
            cur = resize_image(&cur, nw, nh)?;
        }
    }
    Ok(cur)
}

/// Compute Otsu's optimal global threshold (0..=255) from a 256-bin histogram.
pub fn otsu_from_hist(hist: &[u64; 256]) -> u8 {
    let total: f64 = hist.iter().map(|&c| c as f64).sum();
    if total <= 0.0 {
        return 128;
    }
    let sum_all: f64 = hist.iter().enumerate().map(|(i, &c)| i as f64 * c as f64).sum();
    let mut w_bg = 0.0f64;
    let mut sum_bg = 0.0f64;
    let mut best_var = -1.0f64;
    let mut best_t = 128u8;
    for (t, &c) in hist.iter().enumerate() {
        w_bg += c as f64;
        if w_bg <= 0.0 {
            continue;
        }
        let w_fg = total - w_bg;
        if w_fg <= 0.0 {
            break;
        }
        sum_bg += t as f64 * c as f64;
        let m_bg = sum_bg / w_bg;
        let m_fg = (sum_all - sum_bg) / w_fg;
        let var = w_bg * w_fg * (m_bg - m_fg) * (m_bg - m_fg);
        if var > best_var {
            best_var = var;
            best_t = if t < 255 { (t + 1) as u8 } else { 255 };
        }
    }
    best_t
}

/// Streaming Floyd-Steinberg error-diffusion dithering (O(W) rolling buffer).
pub fn floyd_steinberg_bits(gray: &[u8], w: usize, h: usize) -> Vec<bool> {
    let mut out = vec![false; w * h];
    if w == 0 || h == 0 {
        return out;
    }
    let mut cur = vec![0.0f32; w];
    let mut next = vec![0.0f32; w];
    for y in 0..h {
        let row = &gray[y * w..(y + 1) * w];
        for x in 0..w {
            cur[x] = row[x] as f32 + next[x];
            next[x] = 0.0;
        }
        for x in 0..w {
            let old = cur[x];
            let new_val = if old >= 128.0 {
                out[y * w + x] = true;
                255.0f32
            } else {
                0.0f32
            };
            let err = old - new_val;
            if x + 1 < w {
                cur[x + 1] += err * (7.0 / 16.0);
            }
            if y + 1 < h {
                if x > 0 {
                    next[x - 1] += err * (3.0 / 16.0);
                }
                next[x] += err * (5.0 / 16.0);
                if x + 1 < w {
                    next[x + 1] += err * (1.0 / 16.0);
                }
            }
        }
    }
    out
}

/// Pack a row-major boolean slice MSB-first into bytes matching `CartesianBit` / `PolarBit`.
pub fn pack_bits(bits: &[bool]) -> Vec<u8> {
    let mut out = vec![0u8; (bits.len() + 7) / 8];
    for (i, &b) in bits.iter().enumerate() {
        if b {
            out[i >> 3] |= 1 << (7 - (i & 7));
        }
    }
    out
}

/// Binarize a `LoadedImage` into a row-major `Bit1` image.
/// Native 1-bit images pass through unchanged (only `--invert` is applied).
pub fn binarize_to_1bit(img: &LoadedImage, method: &str, threshold: u8, invert: bool) -> Result<LoadedImage, String> {
    let base = if img.is_1bit() {
        img.clone()
    } else {
        let luma = img.to_luma8();
        let LoadedImage::Luma8 { w, h, data } = luma else { unreachable!() };
        let row_stride = (w + 7) / 8;
        let mut packed = vec![0u8; row_stride * h];
        match method {
            "threshold" => {
                for y in 0..h {
                    let srow = &data[y * w..(y + 1) * w];
                    let drow = &mut packed[y * row_stride..(y + 1) * row_stride];
                    for x in 0..w {
                        if srow[x] >= threshold {
                            drow[x >> 3] |= 1 << (7 - (x & 7));
                        }
                    }
                }
            }
            "otsu" => {
                let mut hist = [0u64; 256];
                for &v in &data {
                    hist[v as usize] += 1;
                }
                let thr = otsu_from_hist(&hist);
                for y in 0..h {
                    let srow = &data[y * w..(y + 1) * w];
                    let drow = &mut packed[y * row_stride..(y + 1) * row_stride];
                    for x in 0..w {
                        if srow[x] >= thr {
                            drow[x >> 3] |= 1 << (7 - (x & 7));
                        }
                    }
                }
            }
            "floyd-steinberg" => {
                let bits = floyd_steinberg_bits(&data, w, h);
                for y in 0..h {
                    let drow = &mut packed[y * row_stride..(y + 1) * row_stride];
                    for x in 0..w {
                        if bits[y * w + x] {
                            drow[x >> 3] |= 1 << (7 - (x & 7));
                        }
                    }
                }
            }
            other => return Err(format!("unknown binary method: {other}")),
        }
        LoadedImage::Bit1 { w, h, row_stride, data: packed }
    };
    Ok(if invert { base.invert() } else { base })
}
