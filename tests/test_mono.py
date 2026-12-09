"""Monochrome diffraction mode, extreme 1-bit binary mode, and mono resolution test card."""
import json
import os
import numpy as np
from PIL import Image

from rayink import art, card, geometry, optics, preview, runner
from rayink.__main__ import main
from rayink.ref.bdconst import CHANNEL_BIT_NM, CLUSTER_USER_BYTES


def test_mono_palette_contrast_and_mixer():
    pal = art.mono_patterns_for(art.DEFAULT_K, 555.0, art.DEFAULT_DARK_PERIOD, CHANNEL_BIT_NM)
    assert len(pal) == 2 and pal[0]["name"] == "L555" and pal[1]["plain"] is True
    phase = dict(zone_um=50.0, mode="free", block_jitter=1.0, block_group=2)
    cal = art.calibrate_palette(pal, art.DEFAULT_K, runner.NOMINAL_GEOMETRY, art.default_lock(),
                                workdir="out/cal", clusters=12, phase=phase)
    assert len(cal) == 2
    assert cal[0]["variant_diff_bits"] == 0
    mixer = art.mixer_from_calibration(cal)
    assert isinstance(mixer, optics.MonoMixer) and mixer.is_mono
    # Monochrome concentrates 100% area on 555 nm -> much higher contrast than RGB white (~31.5:1)
    assert mixer.contrast() > 45.0, mixer.contrast()

    # Round-trip luminance inside [dark_floor, 1.0]
    test_srgb = np.array([[0.2, 0.2, 0.2], [0.5, 0.5, 0.5], [0.9, 0.9, 0.9]])
    frac = mixer.fractions(test_srgb)
    assert frac.shape == (3, 2)
    assert np.allclose(frac.sum(axis=-1), 1.0)
    rendered = mixer.render(frac[..., :1])
    lin_in = optics.srgb_to_linear(test_srgb) @ optics.M_RGB2XYZ[1]
    lin_out = optics.srgb_to_linear(rendered) @ optics.M_RGB2XYZ[1]
    expected_y = lin_in * (1.0 - 1.0 / mixer.contrast()) + 1.0 / mixer.contrast()
    assert np.allclose(lin_out, expected_y, atol=1e-4)


def test_binarize_and_pack_bits():
    # Native 1-bit pass-through ignores threshold
    arr1 = np.array([[0, 255, 0], [255, 0, 255]], dtype=np.uint8)
    im1 = Image.fromarray(arr1, mode="L").convert("1", dither=Image.Dither.NONE)
    b_pass = art.binarize_image(im1, method="threshold", threshold=250)
    assert np.array_equal(b_pass, arr1 > 0)

    # Threshold, Otsu, Floyd-Steinberg, and invert
    grad = np.tile(np.linspace(0, 255, 17, dtype=np.uint8), (5, 1))
    im_g = Image.fromarray(grad, mode="L")
    b_t100 = art.binarize_image(im_g, method="threshold", threshold=100)
    b_t200 = art.binarize_image(im_g, method="threshold", threshold=200)
    assert b_t100.sum() > b_t200.sum()
    b_inv = art.binarize_image(im_g, method="threshold", threshold=100, invert=True)
    assert np.array_equal(b_inv, ~b_t100)
    b_otsu = art.binarize_image(im_g, method="otsu")
    assert 0 < b_otsu.sum() < grad.size
    b_fs = art.binarize_image(im_g, method="floyd-steinberg")
    assert 0 < b_fs.sum() < grad.size

    # Bit-packing MSB-first matches manual indexing on non-multiple-of-8 widths
    packed = art.pack_bits(b_t100)
    assert len(packed) == (b_t100.size + 7) // 8
    flat = b_t100.ravel()
    for idx, val in enumerate(flat):
        bit = (packed[idx >> 3] >> (7 - (idx & 7))) & 1
        assert bit == int(val)


def test_mono_u8_and_binary_bit_end_to_end(tmp_path):
    geo = runner.NOMINAL_GEOMETRY
    pal = art.mono_patterns_for(art.DEFAULT_K, 555.0, art.DEFAULT_DARK_PERIOD, CHANNEL_BIT_NM)
    phase = dict(zone_um=50.0, mode="free", block_jitter=1.0, block_group=2, seed=5)
    cal = preview.fast_calibrate_palette(pal, art.DEFAULT_K, CHANNEL_BIT_NM, phase=phase)
    mixer = art.mixer_from_calibration(cal)
    r0 = art.radius_of_cluster(geo, 0)
    r1 = r0 + 0.05

    # 1) Grayscale cartesian-u8 with color_blocks=1
    gray = np.tile(np.linspace(32, 224, 64, dtype=np.uint8), (64, 1))
    im_gray = Image.fromarray(gray, mode="L")
    out_u8 = str(tmp_path / "mono_u8.img")
    job_u8, (w, h), _ = art.make_cartesian_job(
        out_u8, im_gray, mixer, pal, geo, r0, r1, clusters=24, lba0_psn=0x100000,
        r_fit=r1, cell_um=0.0, stripe_tracks=0, color_blocks=1, dither_cells=16384,
        phase=phase, lock=art.default_lock(),
    )
    assert job_u8["map"]["kind"] == "cartesian-u8"
    assert os.path.getsize(job_u8["map"]["path"]) == w * h
    g_u8 = runner.generate(job_u8, quiet=True)
    v_u8 = runner.verify(job_u8, variants_every=6, quiet=True)
    assert g_u8["bridge_failures"] == 0 and g_u8["tail_mismatch"] == 0
    assert v_u8["chain_breaks"] == 0
    assert max(v_u8["variant_diff_bits"][k] for k in range(16) if k % 4 in (0, 1)) == 0
    assert all(p["amp_coherent"] > 0.56 for p in v_u8["patterns"] if p["frames"] > 100)

    # 2) Extreme binary cartesian-bit checkerboard (high-frequency L/K switching every 5.14 um)
    cb_arr = (((np.arange(63)[:, None] + np.arange(65)[None, :]) % 2) * 255).astype(np.uint8)
    im_cb = Image.fromarray(cb_arr, mode="L")
    out_bit = str(tmp_path / "mono_bit.img")
    job_bit, (wb, hb), _ = art.make_cartesian_job(
        out_bit, im_cb, mixer, pal, geo, r0, r1, clusters=24, lba0_psn=0x100000,
        r_fit=r1, cell_um=0.0, stripe_tracks=0, color_blocks=1, dither_cells=16384,
        phase=phase, lock=art.default_lock(), binary=True, threshold=128,
    )
    assert job_bit["map"]["kind"] == "cartesian-bit"
    assert (wb, hb) == (65, 63)
    assert os.path.getsize(job_bit["map"]["path"]) == (wb * hb + 7) // 8
    g_bit = runner.generate(job_bit, quiet=True)
    v_bit = runner.verify(job_bit, variants_every=6, quiet=True)
    assert g_bit["bridge_failures"] == 0 and g_bit["tail_mismatch"] == 0
    assert v_bit["chain_breaks"] == 0
    assert max(v_bit["variant_diff_bits"][k] for k in range(16) if k % 4 in (0, 1)) == 0
    used = {p["name"]: p for p in v_bit["patterns"] if p["frames"] > 50}
    assert set(used) == {"L555", "K"}
    assert all(p["amp_coherent"] > 0.55 for p in used.values())

    # 3) Fast mode on extreme binary cartesian-bit
    out_fast = str(tmp_path / "mono_fast.img")
    phase_fast = dict(phase, block_phi_bins=8)
    job_fast, _, _ = art.make_cartesian_job(
        out_fast, im_cb, mixer, pal, geo, r0, r1, clusters=24, lba0_psn=0x100000,
        r_fit=r1, cell_um=0.0, stripe_tracks=0, color_blocks=1, dither_cells=16384,
        phase=phase_fast, lock=art.fast_lock(g_m=3, snapped=True), binary=True, threshold=128,
    )
    g_fast = runner.generate(job_fast, quiet=True)
    v_fast = runner.verify(job_fast, variants_every=6, quiet=True)
    assert g_fast["bridge_failures"] == 0 and g_fast["tail_mismatch"] == 0
    assert v_fast["chain_breaks"] == 0
    assert max(v_fast["variant_diff_bits"]) == 0
    assert all(p["amp_coherent"] > 0.55 for p in v_fast["patterns"] if p["frames"] > 50)


def test_cli_mono_and_binary_preview_generate_verify(tmp_path):
    src = tmp_path / "pic.png"
    arr = np.zeros((128, 128, 3), dtype=np.uint8)
    arr[:64, :64] = (230, 230, 230)
    arr[:64, 64:] = (40, 180, 70)
    arr[64:, :64] = (20, 20, 20)
    arr[64:, 64:] = (140, 140, 140)
    Image.fromarray(arr).save(src)

    # Preview mono & binary
    prev_mono = tmp_path / "prev_mono.png"
    rep_mono = tmp_path / "rep_mono.json"
    main(["preview", "--image", str(src), "--out", str(prev_mono), "--mono", "--fast-palette",
          "--size", "160", "--report", str(rep_mono)])
    rep_m = json.loads(rep_mono.read_text(encoding="utf-8"))
    assert rep_m["mono"] is True and rep_m["binary"] is False
    assert rep_m["layout"]["color_blocks"] == 1
    assert len(rep_m["stats"]["mean_area_fractions"]) == 2

    prev_bin = tmp_path / "prev_bin.png"
    rep_bin = tmp_path / "rep_bin.json"
    main(["preview", "--image", str(src), "--out", str(prev_bin), "--binary", "--threshold", "100",
          "--fast-palette", "--size", "160", "--report", str(rep_bin)])
    rep_b = json.loads(rep_bin.read_text(encoding="utf-8"))
    assert rep_b["mono"] is True and rep_b["binary"] is True
    assert rep_b["layout"]["color_blocks"] == 1
    assert rep_b["layout"]["map_size"] == [128, 128]

    # Generate + verify --binary end-to-end
    img_out = tmp_path / "bin_art.img"
    main(["generate", "--image", str(src), "--out", str(img_out), "--binary", "--threshold", "100",
          "--clusters", "8", "--fast"])
    meta = json.loads((tmp_path / "bin_art.img.meta.json").read_text(encoding="utf-8"))
    assert meta["mono"] is True and meta["binary"] is True and len(meta["calibration"]) == 2
    main(["verify", "--job", str(tmp_path / "bin_art.img.job.json"), "--clusters", "8", "--variants-every", "4"])
    assert (tmp_path / "bin_art.img.preview.png").exists()
    ver = json.loads((tmp_path / "bin_art.img.verify.json").read_text(encoding="utf-8"))
    assert ver["chain_breaks"] == 0


def test_mono_card_plan_and_miniature_build(tmp_path):
    geo = runner.NOMINAL_GEOMETRY
    for media, lba0, clusters in (
        ("bd-r", geometry.MEDIA["bd-r"]["lba0_psn"], geometry.MEDIA["bd-r"]["clusters"]),
        ("bd-re", geometry.MEDIA["bd-re"]["lba0_psn"], geometry.MEDIA["bd-re"]["clusters"]),
    ):
        bands = card.mono_bands(geo=geo, lba0_psn=lba0, user_clusters=clusters)
        plan = card.layout(geo, lba0, clusters, bands)
        assert any(b["section"] == "A" for b in plan)
        assert any(b["section"] == "B" for b in plan)
        assert any(b["section"] == "C" for b in plan)
        assert sum(b["section"] == "I" for b in plan) == 3
        # Section C must not overlap any integer-cluster dark arc (3c/4c/5c)
        c_bands = [b for b in plan if b["section"] == "C"]
        c_in, c_out = c_bands[0]["r_in_mm"], c_bands[-1]["r_out_mm"]
        assert not preview.dark_arc_radii(geo, c_in - 0.15, c_out + 0.15), (media, c_in, c_out)

        info = dict(bands=plan, palette=art.mono_patterns_for(art.DEFAULT_K), K=art.DEFAULT_K, geometry=geo)
        assert card.table(info).count("\n") == len(plan) + 1
        leg_path = tmp_path / f"legend_{media}.png"
        card.legend(info, str(leg_path), size=400)
        assert leg_path.exists()

    # Miniature build of the full mono resolution test card (all 4 sections + polar-bit + fast)
    out = str(tmp_path / "mini_mono.img")
    raw_bands = card.mono_bands(geo=geo, lba0_psn=0x120000, user_clusters=geometry.MEDIA["bd-re"]["clusters"], scale=0.02)
    mini_bands = []
    for sec, name, w, content, phase, drive, mark, mstep, opts in raw_bands:
        mw = 0.008 if sec == "C" else 0.004
        mini_bands.append((sec, name, mw, content, phase, drive, mark, mstep, opts))
    pal = art.mono_patterns_for(art.DEFAULT_K, 555.0, art.DEFAULT_DARK_PERIOD, CHANNEL_BIT_NM)
    info = card.build(
        out, geo, 0x120000, geometry.MEDIA["bd-re"]["clusters"],
        bands=mini_bands, r_in=24.70, r_out=24.85, workdir="out/cal",
        log=lambda *_: None, min_last_mm=0.004, palette=pal, fast=True,
    )
    assert os.path.getsize(out) == info["clusters"] * CLUSTER_USER_BYTES
    for b in info["bands"]:
        v = b["verify"]
        assert v["chain_breaks"] == 0, b["name"]
        assert b["gen"]["bridge_failures"] == 0, b["name"]
        block_end = [d for k, d in enumerate(v["variant_diff_bits"]) if k % 4 in (0, 1)]
        assert max(block_end) == 0, (b["name"], v["variant_diff_bits"])
    c_bands = [b for b in info["bands"] if b["section"] == "C"]
    assert len(c_bands) == 4
    for b in c_bands:
        assert b["job"]["map"]["kind"] == "polar-bit"
        assert {p["name"] for p in b["verify"]["patterns"]} == {"L555", "K"}
