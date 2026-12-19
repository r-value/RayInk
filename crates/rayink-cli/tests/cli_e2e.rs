//! End-to-end CLI tests invoking the compiled `rayink` binary.
//! All temporary files are stored under `<repo>/out/tmp/cli_e2e/...`.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

const BIN: &str = env!("CARGO_BIN_EXE_rayink");

fn test_dir(name: &str) -> PathBuf {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest.parent().unwrap().parent().unwrap();
    let dir = root.join("out").join("tmp").join("cli_e2e").join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create cli_e2e dir");
    dir
}

fn run_ok(args: &[&str]) -> String {
    let out = Command::new(BIN).args(args).output().expect("spawn rayink");
    if !out.status.success() {
        panic!(
            "rayink {:?} failed ({:?})\nSTDOUT:\n{}\nSTDERR:\n{}",
            args,
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
    String::from_utf8_lossy(&out.stdout).into_owned()
}

#[test]
fn cli_palette_color_and_mono() {
    let dir = test_dir("palette");
    let cal_dir = dir.join("cal");
    let color_json = dir.join("color.json");
    let mono_json = dir.join("mono.json");

    let stdout_c = run_ok(&["palette", "--workdir", cal_dir.to_str().unwrap(), "--save", color_json.to_str().unwrap()]);
    assert!(stdout_c.contains("R620") && stdout_c.contains("G535") && stdout_c.contains("B458"));
    let c_val: serde_json::Value = serde_json::from_str(&fs::read_to_string(&color_json).unwrap()).unwrap();
    assert_eq!(c_val.as_array().unwrap().len(), 4);

    let stdout_m =
        run_ok(&["palette", "--mono", "--workdir", cal_dir.to_str().unwrap(), "--save", mono_json.to_str().unwrap()]);
    assert!(stdout_m.contains("L555") && stdout_m.contains("monochrome luminance contrast"));
    let m_val: serde_json::Value = serde_json::from_str(&fs::read_to_string(&mono_json).unwrap()).unwrap();
    assert_eq!(m_val.as_array().unwrap().len(), 2);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_preview_color_mono_binary_and_hybrid() {
    let dir = test_dir("preview");
    let data = dir.join("data");
    fs::create_dir_all(&data).unwrap();
    fs::write(data.join("readme.txt"), "hello hybrid disc\n").unwrap();

    let out_c = dir.join("prev_c.png");
    let rep_c = dir.join("prev_c.json");
    run_ok(&[
        "preview",
        "--testcard",
        "--fast-palette",
        "--size",
        "160",
        "--out",
        out_c.to_str().unwrap(),
        "--report",
        rep_c.to_str().unwrap(),
    ]);
    assert!(out_c.exists());
    let rep: serde_json::Value = serde_json::from_str(&fs::read_to_string(&rep_c).unwrap()).unwrap();
    assert_eq!(rep["mono"], false);
    assert_eq!(rep["layout"]["clusters"], 381856);

    let out_b = dir.join("prev_b.png");
    let rep_b = dir.join("prev_b.json");
    run_ok(&[
        "preview",
        "--testcard",
        "--binary",
        "--binary-method",
        "otsu",
        "--fast-palette",
        "--size",
        "160",
        "--data",
        data.to_str().unwrap(),
        "--out",
        out_b.to_str().unwrap(),
        "--report",
        rep_b.to_str().unwrap(),
    ]);
    assert!(out_b.exists());
    let repb: serde_json::Value = serde_json::from_str(&fs::read_to_string(&rep_b).unwrap()).unwrap();
    assert_eq!(repb["mono"], true);
    assert_eq!(repb["binary"], true);
    assert!(repb["layout"]["hybrid"]["mode"] == "udf");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_generate_and_verify_color_mono_binary_and_hybrid() {
    let dir = test_dir("gen_ver");
    let cal_dir = dir.join("cal");
    let data = dir.join("data");
    fs::create_dir_all(&data).unwrap();
    fs::write(data.join("file.bin"), vec![0xA5u8; 4096]).unwrap();

    // Color fast
    let c_img = dir.join("color.img");
    run_ok(&[
        "generate",
        "--testcard",
        "--r-in",
        "24.0",
        "--r-out",
        "24.2",
        "--clusters",
        "8",
        "--fast",
        "--workdir",
        cal_dir.to_str().unwrap(),
        "--out",
        c_img.to_str().unwrap(),
    ]);
    let c_job = format!("{}.job.json", c_img.display());
    run_ok(&["verify", "--job", &c_job, "--variants-every", "4", "--size", "120"]);
    let cv: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(format!("{}.verify.json", c_img.display())).unwrap()).unwrap();
    assert_eq!(cv["chain_breaks"], 0);
    assert!(dir.join("color.img.preview.png").exists());
    assert!(dir.join("color.img.preview_polar.png").exists());

    // Mono binary + sub_blocks=2
    let m_img = dir.join("mono_sb2.img");
    run_ok(&[
        "generate",
        "--testcard",
        "--binary",
        "--sub-blocks",
        "2",
        "--r-in",
        "24.0",
        "--r-out",
        "24.2",
        "--clusters",
        "4",
        "--fast",
        "--workdir",
        cal_dir.to_str().unwrap(),
        "--out",
        m_img.to_str().unwrap(),
    ]);
    let m_job = format!("{}.job.json", m_img.display());
    run_ok(&["verify", "--job", &m_job, "--variants-every", "2", "--size", "120"]);
    let mv: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(format!("{}.verify.json", m_img.display())).unwrap()).unwrap();
    assert_eq!(mv["chain_breaks"], 0);

    // Reject --fast + --gpu and --sub-blocks 2 + --gpu
    let bad1 = Command::new(BIN)
        .args(["generate", "--testcard", "--fast", "--gpu", "--out", c_img.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!bad1.status.success());
    let bad2 = Command::new(BIN)
        .args(["generate", "--testcard", "--binary", "--sub-blocks", "2", "--gpu", "--out", m_img.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!bad2.status.success());

    // Hybrid UDF outer ring
    let h_img = dir.join("hybrid_outer.img");
    run_ok(&[
        "generate",
        "--testcard",
        "--data",
        data.to_str().unwrap(),
        "--data-ring",
        "outer",
        "--volume-label",
        "E2E_UDF",
        "--clusters",
        "4",
        "--fast",
        "--workdir",
        cal_dir.to_str().unwrap(),
        "--out",
        h_img.to_str().unwrap(),
    ]);
    let h_job = format!("{}.job.json", h_img.display());
    run_ok(&["verify", "--job", &h_job, "--variants-every", "2", "--size", "120"]);
    let hv: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(format!("{}.verify.json", h_img.display())).unwrap()).unwrap();
    assert_eq!(hv["chain_breaks"], 0);
    assert_eq!(hv["udf"]["volume_label"], "E2E_UDF");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_card_calchart_and_twist() {
    let dir = test_dir("card_twist");
    for (name, args) in [
        ("default", vec!["card", "--kind", "default", "--layout-only"]),
        ("red", vec!["card", "--kind", "red", "--layout-only"]),
        ("mono", vec!["card", "--mono", "--layout-only"]),
        ("cal_mono", vec!["calchart", "--mono", "--layout-only"]),
    ] {
        let out = dir.join(format!("{name}.img"));
        let mut full = args;
        full.push("--out");
        full.push(out.to_str().unwrap());
        run_ok(&full);
        assert!(dir.join(format!("{name}.img.card.json")).exists());
        assert!(dir.join(format!("{name}.img.card.md")).exists());
        assert!(dir.join(format!("{name}.img.legend.png")).exists());
    }

    let tw = run_ok(&[
        "twist",
        "--media",
        "bd-re",
        "--lba0-psn",
        "0x120000",
        "--inner-outer",
        "24.0,58.0,11826176",
        "--measure",
        "25.0:0.0,35.0:1.2,45.0:3.1",
    ]);
    assert!(tw.contains("next card: --inner-outer 23.999999157,57.999987400,11826176"));

    let _ = fs::remove_dir_all(&dir);
}
