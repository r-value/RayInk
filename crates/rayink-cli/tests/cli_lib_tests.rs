//! Integration tests for `rayink-cli` library modules (color + mono).
//! All temporary files are written under `<repo>/out/tmp/cli_lib_tests/...`
//! because `std::env::temp_dir()` is restricted on some Windows environments.

use rayink_cli::{art, card, img, preview, profile};
use rayink_core::consts::DATA_ZONE_FIRST_PSN;
use rayink_core::gen::{self, FinishMode, LockSpec, StrategySpec};
use rayink_core::geom::{Geometry, Media, PhaseModel};
use rayink_core::optics::PaletteMixer;
use rayink_core::verify;
use std::fs;
use std::path::{Path, PathBuf};

fn test_dir(name: &str) -> PathBuf {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest.parent().unwrap().parent().unwrap();
    let dir = root.join("out").join("tmp").join("cli_lib_tests").join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create test dir under out/tmp");
    dir
}

fn pack_rows(w: usize, h: usize, bits: &[bool]) -> (usize, Vec<u8>) {
    let stride = w.div_ceil(8);
    let mut data = vec![0u8; stride * h];
    for y in 0..h {
        for x in 0..w {
            if bits[y * w + x] {
                data[y * stride + (x / 8)] |= 0x80 >> (x % 8);
            }
        }
    }
    (stride, data)
}

fn unpack_rows(w: usize, h: usize, stride: usize, data: &[u8]) -> Vec<bool> {
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            out.push((data[y * stride + (x / 8)] & (0x80 >> (x % 8))) != 0);
        }
    }
    out
}

fn write_1bit_png(path: &Path, w: u32, h: u32, bits: &[bool]) {
    assert_eq!(bits.len(), (w * h) as usize);
    let file = fs::File::create(path).expect("create 1-bit png");
    let mut enc = png::Encoder::new(file, w, h);
    enc.set_color(png::ColorType::Grayscale);
    enc.set_depth(png::BitDepth::One);
    let mut writer = enc.write_header().expect("write png header");
    let (_stride, packed) = pack_rows(w as usize, h as usize, bits);
    writer.write_image_data(&packed).expect("write 1-bit png data");
}

#[test]
fn img_otsu_floyd_steinberg_pack_and_native_1bit_png() {
    let dir = test_dir("img_1bit");

    // 1. Otsu on a bimodal histogram splits cleanly between modes
    let mut hist = [0u64; 256];
    for b in &mut hist[30..60] {
        *b = 100;
    }
    for b in &mut hist[180..220] {
        *b = 100;
    }
    let t = img::otsu_from_hist(&hist);
    assert!((60..180).contains(&t), "unexpected otsu threshold {t}");

    // 2. Floyd-Steinberg preserves mean brightness within tolerance
    let (w, h) = (64usize, 64usize);
    let mid = vec![128u8; w * h];
    let dither = img::floyd_steinberg_bits(&mid, w, h);
    let ones = dither.iter().filter(|&&b| b).count();
    let frac = ones as f64 / (w * h) as f64;
    assert!((0.40..0.60).contains(&frac), "FS mean fraction {frac}");

    // 3. pack_bits MSB-first packing
    let sample_bits = [true, false, true, false, false, false, false, true, true];
    let packed = img::pack_bits(&sample_bits);
    assert_eq!(packed, vec![0b1010_0001, 0b1000_0000]);

    // 4. Native 1-bit PNG round-trips as LoadedImage::Bit1 (no RGB bloat)
    let p1 = dir.join("checker_1bit.png");
    let bits: Vec<bool> = (0..16 * 20).map(|i| ((i / 20) + (i % 20)) % 2 == 0).collect();
    write_1bit_png(&p1, 20, 16, &bits);
    let loaded = img::load_image(&p1).expect("load 1-bit png");
    match &loaded {
        img::LoadedImage::Bit1 { w, h, row_stride, data } => {
            assert_eq!((*w, *h), (20, 16));
            assert_eq!(unpack_rows(*w, *h, *row_stride, data), bits);
        }
        other => panic!("expected Bit1, got {other:?}"),
    }

    // 5. Invert flips every bit
    let inv = img::binarize_to_1bit(&loaded, "threshold", 128, true).expect("invert 1-bit");
    match inv {
        img::LoadedImage::Bit1 { w, h, row_stride, data } => {
            let got = unpack_rows(w, h, row_stride, &data);
            assert!(got.iter().zip(bits.iter()).all(|(&a, &b)| a == !b));
        }
        other => panic!("expected Bit1, got {other:?}"),
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn mono_calibrate_palette_and_contrast() {
    let dir = test_dir("mono_cal");
    let geo = Geometry::nominal();
    let pal = art::mono_patterns_for(0.60, 555.0, 5.0, geo.cb_nm);
    assert_eq!(pal.len(), 2);
    let lock = LockSpec::fast(3, true);
    let strat = StrategySpec::default();
    let phase = PhaseModel { mode: "free".into(), block_jitter: 1.0, block_group: 2, ..PhaseModel::default() };
    let cal = art::calibrate_palette(&pal, 0.60, &geo, &lock, &strat, "planck:6500", &dir.join("cal"), 8, &phase)
        .expect("calibrate mono palette");
    assert_eq!(cal.len(), 2);
    let mixer = art::mixer_from_calibration(&cal, "planck:6500", 2.2).expect("mono mixer");
    match &mixer {
        PaletteMixer::Mono(m) => {
            assert!(m.contrast() > 45.0, "expected mono contrast > 45:1, got {:.2}", m.contrast());
        }
        _ => panic!("expected Mono mixer"),
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn mono_bands_dark_arc_avoidance_and_dynamic_labels() {
    let geo = Geometry::nominal();
    let lba0 = Media::BdR.lba0_psn();
    let clusters = Media::BdR.clusters();
    let bands_060 = card::mono_bands(0.60, 555.0, 5.0, geo.cb_nm, Some(&geo), lba0, Some(clusters), 0.0, 0.0, 1.0)
        .expect("mono_bands K=0.60");
    let plan_060 = card::layout(&geo, lba0, clusters, &bands_060, 0.0, 0.0, 0.5, 1.0).expect("layout K=0.60");
    assert!(!plan_060.is_empty());

    // Dark-arc zones (both k*c and (k+0.5)*c) must not overlap sensitive Section A/B/C bands
    let r_lo = plan_060.first().unwrap().r_in_mm;
    let r_hi = plan_060.last().unwrap().r_out_mm;
    let zones = preview::dark_arc_zones(&geo, r_lo, r_hi, 0.20, 0.12);
    assert!(!zones.is_empty(), "expected dark-arc zones across 25GB disc");
    for bi in &plan_060 {
        let is_sensitive = matches!(bi.section.as_str(), "A" | "B" | "C");
        if is_sensitive && !bi.name.contains("guard") && !bi.name.contains("dark-arc") {
            for z in &zones {
                let overlap = bi.r_out_mm.min(z.r_hi) - bi.r_in_mm.max(z.r_lo);
                assert!(
                    overlap <= 0.05,
                    "sensitive band {} ({:.2}..{:.2}) overlaps dark-arc zone {} ({:.2}..{:.2}) by {:.3} mm",
                    bi.name,
                    bi.r_in_mm,
                    bi.r_out_mm,
                    z.label,
                    z.r_lo,
                    z.r_hi,
                    overlap
                );
            }
        }
    }

    // Dynamic dark-period wavelength labels differ between K=0.60 and K=0.80
    let bands_080 = card::mono_bands(0.80, 555.0, 6.0, geo.cb_nm, Some(&geo), lba0, Some(clusters), 0.0, 0.0, 1.0)
        .expect("mono_bands K=0.80");
    let names_060 = bands_060.iter().map(|b| b.name.as_str()).collect::<Vec<_>>().join(" | ");
    let names_080 = bands_080.iter().map(|b| b.name.as_str()).collect::<Vec<_>>().join(" | ");
    assert!(names_060.contains("L555"), "expected L555 in K=0.60 bands");
    assert_ne!(names_060, names_080, "expected K=0.60 and K=0.80 labels to differ");

    // cal_bands_mono & table & legend
    let cbm = card::cal_bands_mono(555.0);
    assert_eq!(cbm.len(), 9);
    let patch_count = cbm.iter().filter(|b| matches!(b.section.as_str(), "P" | "D")).count();
    assert_eq!(patch_count, 5);
    let pal = art::mono_patterns_for(0.60, 555.0, 5.0, geo.cb_nm);
    let info = card::CardInfo {
        image: "test.img".into(),
        clusters: plan_060.iter().map(|b| b.clusters).sum(),
        lba0_psn: lba0,
        geometry: geo,
        k: 0.60,
        palette: pal,
        index_spokes_turns: vec![0.0, 0.5],
        bands: plan_060,
    };
    let md = card::table(&info);
    assert!(md.contains("L555"));
    let dir = test_dir("card_legend");
    let leg = dir.join("legend.png");
    card::legend(&info, &leg, 400).expect("render legend");
    assert!(fs::metadata(&leg).unwrap().len() > 1000);
    let _ = fs::remove_dir_all(&dir);
}

fn unpack_target_bits(data: &[u8], kind: &str, nr: usize, nt: usize) -> Vec<bool> {
    if kind == "polar-bit" {
        assert_eq!(data.len(), (nr * nt).div_ceil(8), "packed polar-bit length mismatch");
        (0..nr * nt).map(|i| (data[i / 8] & (0x80 >> (i % 8))) != 0).collect()
    } else {
        assert_eq!(data.len(), nr * nt, "unpacked polar length mismatch");
        data.iter().map(|&b| b > 127).collect()
    }
}

#[test]
fn mono_res_targets_fidelity_and_upright_orientation() {
    let geo = Geometry::nominal();

    // 1. mono-bars produces non-trivial binary/u8 bars
    let (bars, kind, nr, nt, _) = card::mono_res_target("mono-bars", 30.0, 31.0, &geo, 12).expect("mono-bars");
    assert!(!bars.is_empty() && nr > 0 && nt > 0 && !kind.is_empty());

    // 2. mono-rings produces non-trivial concentric rings
    let (rings, r_kind, r_nr, r_nt, _) = card::mono_res_target("mono-rings", 30.0, 31.0, &geo, 12).expect("mono-rings");
    let r_bits = unpack_target_bits(&rings, &r_kind, r_nr, r_nt);
    let ones = r_bits.iter().filter(|&&b| b).count();
    assert!(ones > 0 && ones < r_bits.len());

    // 3. mono-star-text has upright 'A'/'Y' orientation (non-empty glyph pixels)
    let (st, s_kind, s_nr, s_nt, _) =
        card::mono_res_target("mono-star-text", 32.0, 34.0, &geo, 12).expect("mono-star-text");
    let s_bits = unpack_target_bits(&st, &s_kind, s_nr, s_nt);
    let st_ones = s_bits.iter().filter(|&&b| b).count();
    assert!(st_ones > 0 && st_ones < s_bits.len());

    // 4. mono-angle-bars: 0° column should contain at least 10 horizontal bars
    let (ab, ab_kind, ab_nr, ab_nt, _) =
        card::mono_res_target("mono-angle-bars", 32.0, 33.5, &geo, 12).expect("mono-angle-bars");
    let ab_bits = unpack_target_bits(&ab, &ab_kind, ab_nr, ab_nt);
    let col0_max_transitions = (0..ab_nt / 3)
        .map(|c| {
            let mut tr = 0usize;
            let mut prev = false;
            for r in 0..ab_nr {
                let on = ab_bits[r * ab_nt + c];
                if on && !prev {
                    tr += 1;
                }
                prev = on;
            }
            tr
        })
        .max()
        .unwrap_or(0);
    assert!(col0_max_transitions >= 10, "expected >= 10 horizontal bars in 0° column, got {col0_max_transitions}");

    // 5. mono-angle-checker: 0°/45° checkerboard has balanced lit/dark fill
    let (ac, ac_kind, ac_nr, ac_nt, _) =
        card::mono_res_target("mono-angle-checker", 32.0, 33.5, &geo, 12).expect("mono-angle-checker");
    let ac_bits = unpack_target_bits(&ac, &ac_kind, ac_nr, ac_nt);
    let ac_ones = ac_bits.iter().filter(|&&b| b).count();
    assert!(ac_ones > ac_bits.len() / 20 && ac_ones < ac_bits.len() * 19 / 20);
}

#[test]
fn preview_fast_palette_layout_overlays_sheet_and_profile() {
    let dir = test_dir("preview_profile");
    let geo = Geometry::nominal();
    let lba0 = Media::BdR.lba0_psn();
    let clusters = Media::BdR.clusters();
    let phase = PhaseModel { mode: "free".into(), block_jitter: 1.0, block_group: 2, ..PhaseModel::default() };

    // Fast analytic palette for mono and color
    let pal_m = art::mono_patterns_for(0.60, 555.0, 5.0, geo.cb_nm);
    let cal_m = preview::fast_calibrate_palette(&pal_m, 0.60, geo.cb_nm, "planck:6500", &phase).expect("fast cal mono");
    let mix_m = art::mixer_from_calibration(&cal_m, "planck:6500", 2.2).expect("mono mixer");
    assert!(matches!(mix_m, PaletteMixer::Mono(_)));

    let pal_c = art::patterns_for(0.60, [630.0, 532.0, 455.0], 5.0, geo.cb_nm);
    let cal_c =
        preview::fast_calibrate_palette(&pal_c, 0.60, geo.cb_nm, "planck:6500", &phase).expect("fast cal color");
    let mix_c = art::mixer_from_calibration(&cal_c, "planck:6500", 2.2).expect("rgb mixer");
    assert!(matches!(mix_c, PaletteMixer::Rgb(_)));

    // plan_layout reports bytes/px and sub_blocks
    let info = preview::plan_layout(
        &geo,
        lba0,
        clusters,
        0.0,
        0.0,
        0,
        "bd-r",
        1,
        0.0,
        4096,
        0,
        Some((1000, 1000)),
        None,
        "image",
        None,
        0.125,
        2,
    )
    .expect("plan_layout");
    assert_eq!(info.sub_blocks, 2);
    assert!(info.map_mib.unwrap() < 0.25);

    // sample_disc_testcard + evaluate_disc + draw_overlays + make_contact_sheet
    let size = 120usize;
    let (target, active, covered) = preview::sample_disc_testcard(
        "testcard",
        size,
        info.r_in_mm,
        info.r_out_mm,
        60.0,
        true,
        true,
        "otsu",
        128,
        false,
    )
    .expect("sample testcard");
    let res = preview::evaluate_disc(
        size,
        &target,
        &active,
        &covered,
        &mix_m,
        &pal_m,
        0.60,
        geo.cb_nm,
        "planck:6500",
        &phase,
        0.0,
        60.0,
        None,
        None,
    )
    .expect("evaluate_disc");
    let ov = preview::draw_overlays(size, &res.target, &info, 60.0);
    let (sw, sh, sheet) = preview::make_contact_sheet(
        size,
        [&ov, &res.predict, &res.view, &res.gamut],
        ["Target", "Predict", "View", "Coverage"],
        "test",
    );
    assert_eq!(sheet.len(), sw * sh);
    assert!(sw >= size * 2 && sh >= size * 2);

    // profile::load_profile for 2-pattern mono and 4-pattern RGB
    let mono_prof = dir.join("mono_prof.json");
    fs::write(
        &mono_prof,
        r#"{"primaries_xyz": [[0.30, 0.45, 0.05]], "dark_xyz": [0.006, 0.008, 0.007], "light": "planck:6500", "K": 0.6}"#,
    )
    .unwrap();
    let (pm, light, k) = profile::load_profile(&mono_prof, "E", 0.5).expect("load mono profile");
    assert!(matches!(pm, PaletteMixer::Mono(_)) && light == "planck:6500" && (k - 0.6).abs() < 1e-12);

    let rgb_prof = dir.join("rgb_prof.json");
    fs::write(
        &rgb_prof,
        r#"{"primaries_xyz": [[0.3,0.1,0.0],[0.1,0.4,0.05],[0.05,0.05,0.3]], "dark_xyz": [0.01,0.01,0.01], "light": "planck:6500", "K": 0.6}"#,
    )
    .unwrap();
    let (pr, _, _) = profile::load_profile(&rgb_prof, "E", 0.5).expect("load rgb profile");
    assert!(matches!(pr, PaletteMixer::Rgb(_)));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn sub_blocks_2_and_23_end_to_end() {
    let dir = test_dir("sub_blocks_e2e");
    let geo = Geometry::nominal();
    let pal = art::mono_patterns_for(0.80, 555.0, 6.0, geo.cb_nm);
    let phase = PhaseModel { mode: "free".into(), block_jitter: 1.0, block_group: 2, ..PhaseModel::default() };
    let cal = preview::fast_calibrate_palette(&pal, 0.80, geo.cb_nm, "planck:6500", &phase).expect("fast cal");
    let mixer = art::mixer_from_calibration(&cal, "planck:6500", 2.2).expect("mono mixer");
    let lock = LockSpec::fast(3, true);
    let strat = StrategySpec::default();
    let (w, h) = (32usize, 32usize);
    let bits: Vec<bool> = (0..w * h).map(|i| ((i / w) + (i % w)) % 2 == 0).collect();
    let (row_stride, data) = pack_rows(w, h, &bits);
    let src = img::LoadedImage::Bit1 { w, h, row_stride, data };

    for &sb in &[2usize, 23usize] {
        let out = dir.join(format!("sb{sb}.img"));
        let out_s = out.to_str().unwrap();
        let (job, _, _) = art::make_cartesian_job(
            out_s,
            &src,
            &mixer,
            &pal,
            &geo,
            24.0,
            24.5,
            4,
            DATA_ZONE_FIRST_PSN,
            24.5,
            false,
            0.0,
            0.0,
            0,
            &lock,
            &strat,
            "continuous",
            0,
            0,
            0.0,
            &phase,
            1,
            sb,
            4096,
            FinishMode::Parallel,
            0,
            0,
            true,
            "threshold",
            128,
            false,
        )
        .expect("make_cartesian_job");
        assert_eq!(job.sub_blocks, sb);
        assert_eq!(job.map.as_ref().unwrap().kind, "cartesian-bit");
        let _gs = gen::generate(&job, false);
        let vo = verify::verify_mem(&job, 4, None, None, false);
        assert_eq!(vo.stats.chain_breaks, 0, "sub_blocks={sb} had chain breaks");
        assert_eq!(vo.stats.clusters, 4);
    }

    let _ = fs::remove_dir_all(&dir);
}
