use rayink_core::consts::CLUSTER_USER;
use rayink_core::geom::{Geometry, Media};
use rayink_udf::*;
use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_dir(name: &str) -> PathBuf {
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let d = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("out")
        .join("tmp")
        .join(format!("rayink_udf_test_{name}_{nanos}"));
    fs::create_dir_all(&d).unwrap();
    d
}

fn make_sample_tree(root: &std::path::Path) -> Vec<(String, Vec<u8>)> {
    fs::create_dir_all(root.join("videos")).unwrap();
    fs::create_dir_all(root.join("照片")).unwrap();
    let files = vec![
        ("README.txt".to_string(), b"Hello RayInk hybrid Blu-ray!\n".to_vec()),
        ("empty.dat".to_string(), Vec::new()),
        ("videos/clip.bin".to_string(), (0..9000).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect()),
        ("照片/测试.bin".to_string(), (0..5000).map(|i| ((i * 13 + 7) & 0xFF) as u8).collect()),
    ];
    for (rel, data) in &files {
        fs::write(root.join(rel), data).unwrap();
    }
    files
}

fn make_synthetic_vat_iso(path: &std::path::Path) {
    let mut buf = vec![0u8; 260 * SECTOR_BYTES];
    let mut lvd = vec![0u8; SECTOR_BYTES];
    lvd[16..20].copy_from_slice(&3u32.to_le_bytes());
    lvd[20..84].copy_from_slice(&encode_charspec());
    lvd[84..212].copy_from_slice(&encode_dstring("VAT_DISC", 128));
    lvd[212..216].copy_from_slice(&(SECTOR_BYTES as u32).to_le_bytes());
    let mut sfx = [0u8; 4];
    sfx[0..2].copy_from_slice(&0x0250u16.to_le_bytes());
    sfx[2..4].copy_from_slice(&0x0003u16.to_le_bytes());
    lvd[216..248].copy_from_slice(&encode_regid(b"*OSTA UDF Compliant", &sfx, 0).unwrap());
    lvd[248..264].copy_from_slice(&encode_long_ad(SECTOR_BYTES as u32, 0, 0, 0));
    lvd[264..268].copy_from_slice(&70u32.to_le_bytes());
    lvd[268..272].copy_from_slice(&2u32.to_le_bytes());
    lvd[272..304].copy_from_slice(&encode_regid(b"*RayInk UDF", b"", 0).unwrap());
    lvd[440] = 1;
    lvd[441] = 6;
    lvd[442..444].copy_from_slice(&1u16.to_le_bytes());
    lvd[446] = 2;
    lvd[447] = 64;
    let mut vsfx = [0u8; 4];
    vsfx[0..2].copy_from_slice(&0x0250u16.to_le_bytes());
    lvd[450..482].copy_from_slice(&encode_regid(b"*UDF Virtual Partition", &vsfx, 0).unwrap());
    lvd[482..484].copy_from_slice(&1u16.to_le_bytes());
    stamp_tag(&mut lvd, TAG_LVD, 32, Some(510 - 16), 3, 1);
    buf[32 * SECTOR_BYTES..33 * SECTOR_BYTES].copy_from_slice(&lvd);

    for td_lba in [33u32, 64] {
        let mut td = vec![0u8; SECTOR_BYTES];
        stamp_tag(&mut td, TAG_TD, td_lba, Some(512 - 16), 3, 1);
        buf[td_lba as usize * SECTOR_BYTES..(td_lba as usize + 1) * SECTOR_BYTES].copy_from_slice(&td);
    }
    let mut avdp = vec![0u8; SECTOR_BYTES];
    avdp[16..24].copy_from_slice(&encode_extent_ad(16 * SECTOR_BYTES as u32, 32));
    avdp[24..32].copy_from_slice(&encode_extent_ad(16 * SECTOR_BYTES as u32, 64));
    stamp_tag(&mut avdp, TAG_AVDP, AVDP_LBA, Some(512 - 16), 3, 1);
    buf[AVDP_LBA as usize * SECTOR_BYTES..(AVDP_LBA as usize + 1) * SECTOR_BYTES].copy_from_slice(&avdp);
    fs::write(path, buf).unwrap();
}

#[test]
fn test_crc16_and_osta_cs0() {
    assert_eq!(crc16_itu(b"123456789"), 0x31C3);
    for s in ["", "RAYINK_2026", "hello.mp4", "照片_BluRay_テスト.mkv"] {
        let enc = encode_osta_cs0(s);
        assert_eq!(decode_osta_cs0(&enc).unwrap(), s);
    }
    let ds = encode_dstring("MY_DISC", 32);
    assert_eq!(ds.len(), 32);
    assert_eq!(ds[31], 8);
}

#[test]
fn test_short_ads_large_file_over_4gib() {
    let size_5_5_gib: u64 = ((5.5 * (1u64 << 30) as f64) as u64) + 123;
    let ads = short_ads_for_extent(size_5_5_gib, 100);
    assert_eq!(ads.len() % 8, 0);
    let n_ads = ads.len() / 8;
    assert_eq!(n_ads, 6);
    assert!(176 + ads.len() <= SECTOR_BYTES);
    let mut total = 0u64;
    let mut expected_blk = 100u32;
    for k in 0..n_ads {
        let len = u32::from_le_bytes(ads[k * 8..k * 8 + 4].try_into().unwrap()) as u64;
        let blk = u32::from_le_bytes(ads[k * 8 + 4..k * 8 + 8].try_into().unwrap());
        assert_eq!(blk, expected_blk);
        assert!(len <= MAX_SHORT_AD_BYTES);
        total += len;
        expected_blk += ((len + SECTOR_BYTES as u64 - 1) / SECTOR_BYTES as u64) as u32;
    }
    assert_eq!(total, size_5_5_gib);
}

#[test]
fn test_udf_inner_and_outer_ring_roundtrip() {
    let dir = temp_dir("roundtrip");
    let data_dir = dir.join("payload");
    let expected = make_sample_tree(&data_dir);
    let geo = Geometry::nominal();

    for ring in ["inner", "outer"] {
        let plan = plan_hybrid_layout(
            &geo,
            Media::BdR.lba0_psn(),
            Media::BdR.clusters(),
            Some(&[data_dir.clone()]),
            None,
            ring,
            0.0,
            0.0,
            20,
            "HYBRID_TEST",
            None,
        )
        .unwrap();
        assert_eq!(plan.summary.mode, "udf");
        assert_eq!(plan.summary.art_clusters, 20);
        assert_eq!(plan.summary.file_count, expected.len());
        assert!(plan.summary.art_r_out_mm > plan.summary.art_r_in_mm);

        let iso_path = dir.join(format!("disc_{ring}.iso"));
        write_udf_image(&iso_path, &plan).unwrap();

        // Simulate overwriting artwork cluster range with non-zero bytes
        let fake_art: Vec<u8> =
            (0..(plan.summary.art_clusters as usize * CLUSTER_USER)).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
        let mut f = fs::OpenOptions::new().read(true).write(true).open(&iso_path).unwrap();
        f.seek(SeekFrom::Start(plan.summary.art_first_cluster * CLUSTER_USER as u64)).unwrap();
        f.write_all(&fake_art).unwrap();
        drop(f);

        let info = verify_udf_image(&iso_path).unwrap();
        assert_eq!(info.volume_label, "HYBRID_TEST");
        assert_eq!(info.file_count, expected.len());

        let mut rf = fs::File::open(&iso_path).unwrap();
        for (rel, exp_bytes) in &expected {
            let vf = info.files.get(rel).unwrap_or_else(|| panic!("missing {rel}"));
            assert_eq!(vf.size, exp_bytes.len() as u64);
            if !exp_bytes.is_empty() {
                let art_lba0 = plan.summary.art_first_cluster * SECTORS_PER_CLUSTER as u64;
                let art_lba1 =
                    (plan.summary.art_first_cluster + plan.summary.art_clusters) * SECTORS_PER_CLUSTER as u64;
                let f_lba0 = vf.start_lba;
                let f_lba1 = f_lba0 + (vf.size + SECTOR_BYTES as u64 - 1) / SECTOR_BYTES as u64;
                assert!(f_lba1 <= art_lba0 || f_lba0 >= art_lba1);

                let mut got = vec![0u8; exp_bytes.len()];
                rf.seek(SeekFrom::Start(f_lba0 * SECTOR_BYTES as u64)).unwrap();
                rf.read_exact(&mut got).unwrap();
                assert_eq!(&got, exp_bytes);
            }
        }
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_plan_validation_and_vat_rejection() {
    let dir = temp_dir("validate");
    let data_dir = dir.join("payload");
    make_sample_tree(&data_dir);
    let base_iso = dir.join("base.iso");
    fs::write(&base_iso, vec![b'X'; 100_000]).unwrap();
    let geo = Geometry::nominal();

    assert!(plan_hybrid_layout(
        &geo,
        Media::BdR.lba0_psn(),
        Media::BdR.clusters(),
        Some(&[data_dir.clone()]),
        Some(&base_iso),
        "inner",
        0.0,
        0.0,
        0,
        "TEST",
        None,
    )
    .is_err());

    assert!(plan_hybrid_layout(
        &geo,
        Media::BdR.lba0_psn(),
        Media::BdR.clusters(),
        None,
        Some(&base_iso),
        "outer",
        0.0,
        0.0,
        0,
        "TEST",
        None,
    )
    .is_err());

    let vat_iso = dir.join("vat.iso");
    make_synthetic_vat_iso(&vat_iso);
    let err = plan_hybrid_layout(
        &geo,
        Media::BdR.lba0_psn(),
        Media::BdR.clusters(),
        None,
        Some(&vat_iso),
        "inner",
        0.0,
        0.0,
        10,
        "TEST",
        None,
    )
    .unwrap_err();
    assert!(err.contains("VAT"), "unexpected err: {err}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_base_iso_copy_and_format_size() {
    assert_eq!(format_size(512), "512 B");
    assert_eq!(format_size(2048), "2.00 KiB");
    let dir = temp_dir("baseiso");
    let base_iso = dir.join("src.iso");
    let payload = vec![0x42u8; 3 * CLUSTER_USER + 1234];
    fs::write(&base_iso, &payload).unwrap();
    let geo = Geometry::nominal();
    let plan = plan_hybrid_layout(
        &geo,
        Media::BdR.lba0_psn(),
        Media::BdR.clusters(),
        None,
        Some(&base_iso),
        "inner",
        0.0,
        0.0,
        5,
        "",
        None,
    )
    .unwrap();
    assert_eq!(plan.summary.data_clusters, 4);
    assert_eq!(plan.summary.art_first_cluster, 4);
    assert_eq!(plan.summary.art_clusters, 5);
    assert_eq!(plan.summary.total_clusters, 9);
    let out = dir.join("out.img");
    write_base_iso(&out, &plan).unwrap();
    assert_eq!(fs::metadata(&out).unwrap().len(), 9 * CLUSTER_USER as u64);
    let mut got = vec![0u8; payload.len()];
    fs::File::open(&out).unwrap().read_exact(&mut got).unwrap();
    assert_eq!(got, payload);
    let _ = fs::remove_dir_all(&dir);
}
