//! 2D vector & text drawing helpers backed by `tiny-skia` + `ab_glyph` + embedded DejaVu Sans.

use ab_glyph::{Font, FontRef, PxScale, ScaleFont};
use std::sync::OnceLock;
use tiny_skia::{Color, FillRule, LineCap, Paint, PathBuilder, Pixmap, Stroke, StrokeDash, Transform};

fn sans_font() -> &'static FontRef<'static> {
    static FONT: OnceLock<FontRef<'static>> = OnceLock::new();
    FONT.get_or_init(|| FontRef::try_from_slice(dejavu::sans::regular()).expect("embedded DejaVuSans"))
}

pub struct Canvas {
    pub pixmap: Pixmap,
}

impl Canvas {
    pub fn new(w: u32, h: u32, bg: [u8; 3]) -> Self {
        let mut pixmap = Pixmap::new(w, h).expect("create pixmap");
        pixmap.fill(Color::from_rgba8(bg[0], bg[1], bg[2], 255));
        Canvas { pixmap }
    }

    /// Create a canvas from `[h][w][3]` float RGB values in `[0..1]`.
    pub fn from_rgb_f64(w: usize, h: usize, rgb: &[[f64; 3]]) -> Self {
        let mut pixmap = Pixmap::new(w as u32, h as u32).expect("create pixmap");
        let data = pixmap.data_mut();
        for (i, c) in rgb.iter().enumerate() {
            let o = i * 4;
            data[o] = (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            data[o + 1] = (c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            data[o + 2] = (c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            data[o + 3] = 255;
        }
        Canvas { pixmap }
    }

    pub fn into_rgb_f64(self) -> Vec<[f64; 3]> {
        self.pixmap
            .data()
            .chunks_exact(4)
            .map(|p| [p[0] as f64 / 255.0, p[1] as f64 / 255.0, p[2] as f64 / 255.0])
            .collect()
    }

    pub fn save_png(&self, path: &std::path::Path) -> Result<(), String> {
        let w = self.pixmap.width();
        let h = self.pixmap.height();
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for p in self.pixmap.data().chunks_exact(4) {
            rgb.push(p[0]);
            rgb.push(p[1]);
            rgb.push(p[2]);
        }
        let img = image::RgbImage::from_raw(w, h, rgb).ok_or_else(|| "invalid rgb buffer".to_string())?;
        img.save(path).map_err(|e| format!("save PNG {}: {e}", path.display()))
    }

    pub fn paste_rgb_f64(&mut self, x0: usize, y0: usize, w: usize, h: usize, src: &[[f64; 3]]) {
        let cw = self.pixmap.width() as usize;
        let ch = self.pixmap.height() as usize;
        let data = self.pixmap.data_mut();
        for y in 0..h {
            let dy = y0 + y;
            if dy >= ch {
                break;
            }
            for x in 0..w {
                let dx = x0 + x;
                if dx >= cw {
                    break;
                }
                let c = src[y * w + x];
                let o = (dy * cw + dx) * 4;
                data[o] = (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                data[o + 1] = (c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                data[o + 2] = (c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                data[o + 3] = 255;
            }
        }
    }

    pub fn fill_circle(&mut self, cx: f32, cy: f32, r: f32, col: [u8; 3]) {
        if r <= 0.0 {
            return;
        }
        if let Some(path) = PathBuilder::from_circle(cx, cy, r) {
            let mut paint = Paint::default();
            paint.set_color_rgba8(col[0], col[1], col[2], 255);
            paint.anti_alias = true;
            self.pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
        }
    }

    pub fn stroke_circle(&mut self, cx: f32, cy: f32, r: f32, col: [u8; 3], width: f32) {
        if r <= 0.0 {
            return;
        }
        if let Some(path) = PathBuilder::from_circle(cx, cy, r) {
            let mut paint = Paint::default();
            paint.set_color_rgba8(col[0], col[1], col[2], 255);
            paint.anti_alias = true;
            let stroke = Stroke { width, ..Stroke::default() };
            self.pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
        }
    }

    pub fn stroke_dashed_circle(
        &mut self,
        cx: f32,
        cy: f32,
        r: f32,
        col: [u8; 3],
        width: f32,
        dash_deg: f32,
        gap_deg: f32,
    ) {
        if r <= 1.0 {
            return;
        }
        if let Some(path) = PathBuilder::from_circle(cx, cy, r) {
            let mut paint = Paint::default();
            paint.set_color_rgba8(col[0], col[1], col[2], 255);
            paint.anti_alias = true;
            let circum = std::f32::consts::TAU * r;
            let dash_px = (dash_deg / 360.0 * circum).max(1.0);
            let gap_px = (gap_deg / 360.0 * circum).max(1.0);
            let stroke = Stroke { width, dash: StrokeDash::new(vec![dash_px, gap_px], 0.0), ..Stroke::default() };
            self.pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
        }
    }

    pub fn draw_line(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, col: [u8; 3], width: f32) {
        let mut pb = PathBuilder::new();
        pb.move_to(x0, y0);
        pb.line_to(x1, y1);
        if let Some(path) = pb.finish() {
            let mut paint = Paint::default();
            paint.set_color_rgba8(col[0], col[1], col[2], 255);
            paint.anti_alias = true;
            let stroke = Stroke { width, line_cap: LineCap::Butt, ..Stroke::default() };
            self.pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
        }
    }

    pub fn fill_polygon(&mut self, pts: &[(f32, f32)], col: [u8; 3]) {
        if pts.len() < 3 {
            return;
        }
        let mut pb = PathBuilder::new();
        pb.move_to(pts[0].0, pts[0].1);
        for &(x, y) in &pts[1..] {
            pb.line_to(x, y);
        }
        pb.close();
        if let Some(path) = pb.finish() {
            let mut paint = Paint::default();
            paint.set_color_rgba8(col[0], col[1], col[2], 255);
            paint.anti_alias = true;
            self.pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
        }
    }

    fn blend_pixel(&mut self, x: i32, y: i32, col: [u8; 3], alpha: f32) {
        let w = self.pixmap.width() as i32;
        let h = self.pixmap.height() as i32;
        if x < 0 || y < 0 || x >= w || y >= h || alpha <= 0.0 {
            return;
        }
        let a = alpha.clamp(0.0, 1.0);
        let o = ((y * w + x) * 4) as usize;
        let data = self.pixmap.data_mut();
        data[o] = (data[o] as f32 * (1.0 - a) + col[0] as f32 * a).round().clamp(0.0, 255.0) as u8;
        data[o + 1] = (data[o + 1] as f32 * (1.0 - a) + col[1] as f32 * a).round().clamp(0.0, 255.0) as u8;
        data[o + 2] = (data[o + 2] as f32 * (1.0 - a) + col[2] as f32 * a).round().clamp(0.0, 255.0) as u8;
        data[o + 3] = 255;
    }

    /// Render text at `(x, y)` (top-left, or centered if `center=true`) with optional outline stroke.
    pub fn draw_text(
        &mut self,
        x: f32,
        y: f32,
        text: &str,
        px: f32,
        col: [u8; 3],
        stroke_col: Option<[u8; 3]>,
        stroke_w: i32,
        center: bool,
    ) {
        let font = sans_font();
        let scale = PxScale::from(px);
        let sf = font.as_scaled(scale);
        let mut total_w = 0.0f32;
        let mut glyphs = Vec::with_capacity(text.len());
        let mut prev = None;
        for ch in text.chars() {
            let gid = sf.glyph_id(ch);
            if let Some(p) = prev {
                total_w += sf.kern(p, gid);
            }
            glyphs.push((gid, total_w));
            total_w += sf.h_advance(gid);
            prev = Some(gid);
        }
        let ascent = sf.ascent();
        let origin_x = if center { x - total_w * 0.5 } else { x };
        let origin_y = if center { y + (ascent + sf.descent()) * 0.5 } else { y + ascent };

        let mut render_pass = |ox: f32, oy: f32, pass_col: [u8; 3]| {
            for &(gid, gx) in &glyphs {
                let g = gid.with_scale_and_position(scale, ab_glyph::point(ox + gx, oy));
                if let Some(og) = font.outline_glyph(g) {
                    let bb = og.px_bounds();
                    let bx0 = bb.min.x.floor() as i32;
                    let by0 = bb.min.y.floor() as i32;
                    og.draw(|dx, dy, cov| {
                        self.blend_pixel(bx0 + dx as i32, by0 + dy as i32, pass_col, cov);
                    });
                }
            }
        };

        if let Some(sc) = stroke_col {
            let sw = stroke_w.max(1);
            for dy in -sw..=sw {
                for dx in -sw..=sw {
                    if dx * dx + dy * dy <= sw * sw + 1 && (dx != 0 || dy != 0) {
                        render_pass(origin_x + dx as f32, origin_y + dy as f32, sc);
                    }
                }
            }
        }
        render_pass(origin_x, origin_y, col);
    }
}
