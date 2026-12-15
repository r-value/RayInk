"""Monochrome diffraction mode, extreme 1-bit binary mode, and mono resolution test card."""
import json
import os
import numpy as np
import pytest
from PIL import Image

from rayink import art, card, geometry, optics, preview, profile, runner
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
        # Every sensitive band in Sections A, B, C must avoid both kc and (k+0.5)c dark-arc zones
        for b in plan:
            if b["section"] in ("A", "B", "C") and b["content"] != ["pattern", 1]:
                ov = preview.dark_arc_zones(
                    geo, b["r_in_mm"] + 0.02, b["r_out_mm"] - 0.02,
                    int_half_mm=1.20, half_half_mm=0.50,
                )
                assert not ov, (media, b["name"], b["r_in_mm"], b["r_out_mm"], ov)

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
    assert len(c_bands) == 5
    assert {b["content"][0] for b in c_bands} == {
        "mono-bars", "mono-rings", "mono-angle-bars", "mono-angle-checker", "mono-star-text"
    }
    for b in c_bands:
        assert b["job"]["map"]["kind"] == "polar-bit"
        assert {p["name"] for p in b["verify"]["patterns"]} == {"L555", "K"}
        if b["content"][0] == "mono-rings":
            assert b["job"].get("sub_blocks", 1) == 1
        else:
            assert b["job"].get("sub_blocks") == 23


def test_subblock_2_57um_end_to_end(tmp_path):
    geo = runner.NOMINAL_GEOMETRY
    r0 = art.radius_of_cluster(geo, 0)
    r1 = r0 + 0.05

    # 1) Worst-case ~100% alternating half-DC-block (2.57 um) polar-bit bars under exact & --fast, K=0.60 & K=0.80
    nt_half = int(round(2.0 * np.pi * r0 * 1000.0 / 12.0 / 2.57025))
    bits = np.tile(np.array([[True, False]], dtype=bool), (1, nt_half // 2 + 1))[:, :nt_half]
    map_path = tmp_path / "half_alt.bit"
    map_path.write_bytes(art.pack_bits(bits))

    for K, dark_p, fast_mode in ((0.60, 7.0, False), (0.60, 7.0, True), (0.80, 6.0, True)):
        pal = art.mono_patterns_for(K, 555.0, dark_p, CHANNEL_BIT_NM)
        phase = dict(zone_um=50.0, mode="free", block_jitter=1.0, block_group=2, seed=5)
        if fast_mode:
            phase["block_phi_bins"] = 8
        lock = art.fast_lock(g_m=3, snapped=True) if fast_mode else art.default_lock()
        out_img = str(tmp_path / f"half_{K}_{dark_p}_{int(fast_mode)}.img")
        job = dict(
            geometry=geo, lba0_psn=0x100000, first_cluster=0, clusters=16, palette=pal,
            phase=phase, fallback=1, lock=lock, link="continuous", stripe_tracks=0,
            color_blocks=1, sub_blocks=2, out=out_img,
            map=dict(path=str(map_path), kind="polar-bit", nr=1, nt=nt_half, repeat=12, r_in_mm=r0, r_out_mm=r1),
        )
        g = runner.generate(job, quiet=True)
        v = runner.verify(job, variants_every=4, quiet=True)
        assert g["bridge_failures"] == 0 and g["tail_mismatch"] == 0, (K, dark_p, fast_mode, g)
        assert v["chain_breaks"] == 0, (K, dark_p, fast_mode, v)
        block_end = [v["variant_diff_bits"][k] for k in range(16) if k % 4 in (0, 1)]
        assert max(block_end) == 0, (K, dark_p, fast_mode, v["variant_diff_bits"])
        used = {p["name"]: p for p in v["patterns"] if p["frames"] > 100}
        assert set(used) == {"L555", "K"}
        for p in used.values():
            assert p["amp_coherent"] > 0.42, (K, dark_p, fast_mode, p)

    # 2) CLI --binary --sub-blocks 2 --fast end-to-end + --gpu rejection
    src = tmp_path / "src_257.png"
    cb_arr = (((np.arange(128)[:, None] + np.arange(128)[None, :]) % 2) * 255).astype(np.uint8)
    Image.fromarray(cb_arr, mode="L").save(src)

    rep_p = tmp_path / "prev_257.json"
    main(["preview", "--image", str(src), "--out", str(tmp_path / "prev_257.png"),
          "--binary", "--sub-blocks", "2", "--fast-palette", "--size", "160", "--report", str(rep_p)])
    rep = json.loads(rep_p.read_text(encoding="utf-8"))
    assert rep["layout"]["sub_blocks"] == 2 and rep["layout"]["color_blocks"] == 1

    out_cli = tmp_path / "cli_257.img"
    main(["generate", "--image", str(src), "--out", str(out_cli),
          "--binary", "--sub-blocks", "2", "--clusters", "8", "--fast"])
    job_cli = json.loads((tmp_path / "cli_257.img.job.json").read_text(encoding="utf-8"))
    assert job_cli["sub_blocks"] == 2 and job_cli["color_blocks"] == 1
    main(["verify", "--job", str(tmp_path / "cli_257.img.job.json"), "--clusters", "8", "--variants-every", "4"])
    ver = json.loads((tmp_path / "cli_257.img.verify.json").read_text(encoding="utf-8"))
    assert ver["chain_breaks"] == 0

    with pytest.raises(SystemExit):
        main(["generate", "--image", str(src), "--out", str(tmp_path / "bad.img"),
              "--binary", "--sub-blocks", "2", "--gpu"])


def test_mono_card_text_orientation_upright():
    geo = runner.NOMINAL_GEOMETRY

    def unpack_polar(kind, r_in_mm, r_out_mm):
        data, mkind, nr, nt, rep = card._mono_res_target(kind, r_in_mm, r_out_mm, geo, repeat=12)
        assert mkind == "polar-bit" and rep == 12
        bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="big")[: nr * nt].reshape(nr, nt).astype(bool)
        return bits, nr, nt, rep

    def sample_sector_upright(bits, r_in_mm, r_out_mm, rep, w_px=600, h_px=240):
        """Sample one complete sector (`az_w in 0..1`) rotated upright to 12 o'clock (top=outer, bottom=inner, left->right=cw)."""
        nr, nt = bits.shape
        r_mid = 0.5 * (r_in_mm + r_out_mm)
        half_w_mm = 2.0 * np.pi * r_mid / rep * 0.49
        xs = np.linspace(-half_w_mm, half_w_mm, w_px)
        # Screen row 0 = top = largest radius (r_out), row h_px-1 = bottom = smallest radius (r_in)
        ys_disc = -np.linspace(r_out_mm - 1e-4, r_in_mm + 1e-4, h_px)
        xg, yg = np.meshgrid(xs, ys_disc)
        r = np.hypot(xg, yg)
        # Put sector midpoint (az_w = 0.5) at straight up (12 o'clock)
        az = (np.arctan2(yg, xg) / (2.0 * np.pi) + 0.25 + 0.5 / rep) % 1.0
        az_w = (az * rep) % 1.0
        ri = np.clip(((r - r_in_mm) / (r_out_mm - r_in_mm) * nr).astype(int), 0, nr - 1)
        ti = (az_w * nt).astype(int) % nt
        return bits[ri, ti]

    # 1) mono-bars: labels must sit at outer radius (top of upright view) above the bars
    bits_bars, nr_b, nt_b, rep_b = unpack_polar("mono-bars", 34.5, 35.7)
    scr_bars = sample_sector_upright(bits_bars, 34.5, 35.7, rep_b)
    # Top 28% has labels ("80".."2.5"); middle/bottom has stripes across full column width
    lbl_rows = scr_bars[: int(0.28 * scr_bars.shape[0])]
    bar_rows = scr_bars[int(0.42 * scr_bars.shape[0]): int(0.90 * scr_bars.shape[0])]
    assert lbl_rows.mean() > 0.02 and bar_rows.mean() > lbl_rows.mean() * 1.5
    # Bottom band of polar array (ri < 0.6*nr) holds bars; outer band (ri > 0.72*nr) holds labels
    assert bits_bars[: int(0.55 * nr_b)].mean() > bits_bars[int(0.72 * nr_b):].mean() * 1.5

    # 2) mono-star-text: positive text in top half (outer), negative text in bottom half (inner), upright 'A'/'Y'
    bits_st, nr_s, nt_s, rep_s = unpack_polar("mono-star-text", 37.9, 39.3)
    scr_st = sample_sector_upright(bits_st, 37.9, 39.3, rep_s, w_px=800, h_px=280)
    right = scr_st[:, scr_st.shape[1] // 2:]
    top_half = right[: right.shape[0] // 2]
    bot_half = right[right.shape[0] // 2:]
    # Top half is dark background with bright text; bottom half is bright box with dark text
    assert 0.01 < top_half.mean() < 0.30
    assert bot_half.mean() > top_half.mean() * 5.0 and bot_half.mean() > 0.30

    # Check direct glyph orientation of "RAYINK 2.5UM" inside the top half:
    # 'Y' is the 3rd char; its top rows have 2 separated strokes (cols 0 & 4) and bottom rows have 1 center stem (col 2).
    # Verify in polar coordinates directly: larger `ri` corresponds to higher screen position (top of glyph).
    # Inside positive text region (outer half of bits_st: ri in [0.55*nr_s, 0.95*nr_s], cols > 0.52*nt_s),
    # find the big "RAYINK 2.5UM" line (topmost bright band in `scr_st` top half).
    # Verify upright glyph orientation of "RAYINK 2.5UM" both in 12-o'clock screen coords and raw polar rows:
    # Restrict x to the first ~6 characters so arc curvature doesn't smear rows across the sector.
    line_win = top_half[:, : top_half.shape[1] // 2]
    row_has = line_win.any(axis=1)
    row_spans = np.nonzero(np.diff(np.concatenate(([False], row_has, [False]))))[0].reshape(-1, 2)
    assert len(row_spans) >= 2  # line 1 ("RAYINK 2.5UM") + line 2 ("5UM 2.5UM")
    line1 = line_win[row_spans[0, 0]: row_spans[0, 1]]
    # Split line1 into character bounding boxes along x
    col_has = line1.any(axis=0)
    edges = np.nonzero(np.diff(np.concatenate(([False], col_has, [False]))))[0].reshape(-1, 2)
    assert len(edges) >= 5  # R, A, Y, I, N ...
    # Char 1 is 'A' ("01110", ..., "10001"): center apex at top, open legs at bottom
    char_a = line1[:, edges[1, 0]: edges[1, 1]]
    ra = np.nonzero(char_a.any(axis=1))[0]
    char_a = char_a[ra[0]: ra[-1] + 1]
    mid_a = char_a.shape[1] // 2
    assert char_a[0, mid_a] and not char_a[-1, mid_a] and char_a[-1, 0] and char_a[-1, -1]
    # Char 2 is 'Y' ("10001", "10001", ..., "00100"): top rows have pixels near edges, bottom rows centered
    char_y = line1[:, edges[2, 0]: edges[2, 1]]
    ry = np.nonzero(char_y.any(axis=1))[0]
    char_y = char_y[ry[0]: ry[-1] + 1]
    mid_c = char_y.shape[1] // 2
    assert char_y[0, mid_c] == 0 and char_y[-1, mid_c] == 1


def test_mono_card_angled_lines_and_checkerboards():
    geo = runner.NOMINAL_GEOMETRY
    dc_um = card.WOBBLE_CBS * float(geo["cb_nm"]) * 1e-3

    def unpack_top_down(kind, r_in_mm, r_out_mm):
        data, mkind, nr, nt, rep = card._mono_res_target(kind, r_in_mm, r_out_mm, geo, repeat=12)
        assert mkind == "polar-bit" and rep == 12
        bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="big")[: nr * nt].reshape(nr, nt).astype(bool)
        dr_um = (r_out_mm - r_in_mm) * 1000.0
        sector_arc_um = 2.0 * np.pi * (0.5 * (r_in_mm + r_out_mm)) * 1000.0 / rep
        # polar row 0 is r_in (bottom at 12 o'clock); top_down row 0 is r_out (top/outer)
        return bits, bits[::-1], nr, nt, dr_um, sector_arc_um

    def count_runs(arr):
        padded = np.concatenate(([False], np.asarray(arr, dtype=bool), [False]))
        return int(np.count_nonzero(np.diff(padded.astype(np.int8)) == 1))

    # 1) mono-angle-bars: 19 angles (0..90 deg, step 5), exact 10 bright lines per set
    bits_ab, top_ab, nr_ab, nt_ab, dr_ab, arc_ab = unpack_top_down("mono-angle-bars", 36.92, 38.42)
    assert dr_ab / nr_ab <= 0.65 and arc_ab / nt_ab <= 1.35
    # Top label band sits at outer radius (top of top_ab -> high ri in raw bits_ab)
    assert top_ab[: int(0.15 * nr_ab)].mean() > 0.005
    assert bits_ab[int(0.85 * nr_ab):].mean() > 0.005

    m_left = arc_ab * 0.045
    m_right = arc_ab * 0.020
    col_span = (arc_ab - m_left - m_right) / 19.0
    cy0 = 0.33 * dr_ab
    hp0 = 2.0 * dc_um

    def sample_ab(x_pts, y_pts):
        ri = np.clip(np.round(y_pts / dr_ab * nr_ab - 0.5).astype(int), 0, nr_ab - 1)
        ci = np.clip(np.round(x_pts / arc_ab * nt_ab - 0.5).astype(int), 0, nt_ab - 1)
        return top_ab[ri, ci]

    # Col 0 (0 deg: horizontal lines along track): vertical slice has 10 runs, horizontal slice is continuous >= 180 um
    cx0 = m_left + 0.5 * col_span
    ys0 = np.linspace(cy0 - 150.0, cy0 + 150.0, 601)
    prof0_v = sample_ab(np.full_like(ys0, cx0), ys0)
    assert count_runs(prof0_v) == 10
    y_bright0 = ys0[np.nonzero(prof0_v)[0][0]]
    xs0 = np.linspace(cx0 - 150.0, cx0 + 150.0, 601)
    prof0_h = sample_ab(xs0, np.full_like(xs0, y_bright0))
    assert prof0_h.sum() * (300.0 / 600.0) >= 180.0

    # Col 18 (90 deg: vertical lines perpendicular to track): horizontal slice has 10 runs, vertical slice >= 180 um
    cx18 = m_left + 18.5 * col_span
    xs18 = np.linspace(cx18 - 150.0, cx18 + 150.0, 601)
    prof18_h = sample_ab(xs18, np.full_like(xs18, cy0))
    assert count_runs(prof18_h) == 10
    x_bright18 = xs18[np.nonzero(prof18_h)[0][0]]
    ys18 = np.linspace(cy0 - 150.0, cy0 + 150.0, 601)
    prof18_v = sample_ab(np.full_like(ys18, x_bright18), ys18)
    assert prof18_v.sum() * (300.0 / 600.0) >= 180.0

    # Col 9 (45 deg): perpendicular diagonal slice (u = t, v = 0 -> dx = -t/sqrt(2), dy = -t/sqrt(2)) has 10 runs
    cx9 = m_left + 9.5 * col_span
    ts9 = np.linspace(-130.0, 130.0, 801)
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    prof9_perp = sample_ab(cx9 - ts9 * inv_sqrt2, cy0 - ts9 * inv_sqrt2)
    assert count_runs(prof9_perp) == 10
    # And a line along v (parallel to 45 deg stripe near center u = -0.5*W + 0.5*hp0) stays continuously bright >= 170 um
    u_line = -9.5 * hp0 + 0.5 * hp0
    vs9 = np.linspace(-95.0, 95.0, 401)
    prof9_par = sample_ab(cx9 + (vs9 - u_line) * inv_sqrt2, cy0 - (vs9 + u_line) * inv_sqrt2)
    assert prof9_par.mean() > 0.90

    # Miniature height check
    d_mini_b, mk_mb, nr_mb, nt_mb, _ = card._mono_res_target("mono-angle-bars", 24.70, 24.708, geo, repeat=12)
    assert mk_mb == "polar-bit"
    b_mb = np.unpackbits(np.frombuffer(d_mini_b, dtype=np.uint8), bitorder="big")[: nr_mb * nt_mb]
    assert b_mb.any() and not b_mb.all()

    # 2) mono-angle-checker: 10 angles (0..45 deg, step 5)
    bits_ac, top_ac, nr_ac, nt_ac, dr_ac, arc_ac = unpack_top_down("mono-angle-checker", 38.42, 39.82)
    assert dr_ac / nr_ac <= 0.65 and arc_ac / nt_ac <= 1.35
    assert top_ac[: int(0.16 * nr_ac)].mean() > 0.005
    assert bits_ac[int(0.84 * nr_ac):].mean() > 0.005

    m_left_c = arc_ac * 0.045
    m_right_c = arc_ac * 0.025
    col_span_c = (arc_ac - m_left_c - m_right_c) / 10.0
    col_gap_c = col_span_c * 0.08
    row_span_c = (0.96 - 0.18) * dr_ac / 4.0
    row_gap_c = row_span_c * 0.10
    ry0_c = 0.18 * dr_ac + row_gap_c
    ry1_c = 0.18 * dr_ac + row_span_c - row_gap_c
    cy_c = 0.5 * (ry0_c + ry1_c)
    hp_c = 20.0

    def sample_ac(x_pts, y_pts):
        ri = np.clip(np.round(y_pts / dr_ac * nr_ac - 0.5).astype(int), 0, nr_ac - 1)
        ci = np.clip(np.round(x_pts / arc_ac * nt_ac - 0.5).astype(int), 0, nt_ac - 1)
        return top_ac[ri, ci]

    # Col 0 (0 deg) and Col 9 (45 deg)
    for col_i, deg in ((0, 0.0), (9, 45.0)):
        x0_c = m_left_c + col_i * col_span_c + col_gap_c
        x1_c = m_left_c + (col_i + 1) * col_span_c - col_gap_c
        cx_c = 0.5 * (x0_c + x1_c)
        # Central patch fill fraction in (0.45, 0.55)
        gx = np.linspace(cx_c - 100.0, cx_c + 100.0, 121)
        gy = np.linspace(cy_c - 60.0, cy_c + 60.0, 81)
        xg, yg = np.meshgrid(gx, gy)
        fill = sample_ac(xg.ravel(), yg.ravel()).mean()
        assert 0.45 < fill < 0.55, (deg, fill)
        # Sampling along rotated +u axis with step hp_c alternates with >= 90% flip rate
        th = np.deg2rad(deg)
        ks = np.arange(-4, 5)
        u_pts = (ks + 0.5) * hp_c
        v_off = 0.5 * hp_c
        px = cx_c + u_pts * np.cos(th) - v_off * np.sin(th)
        py = cy_c - u_pts * np.sin(th) - v_off * np.cos(th)
        vals = sample_ac(px, py)
        flips = np.mean(vals[1:] != vals[:-1])
        assert flips >= 0.90, (deg, vals, flips)

    d_mini_c, mk_mc, nr_mc, nt_mc, _ = card._mono_res_target("mono-angle-checker", 24.70, 24.708, geo, repeat=12)
    assert mk_mc == "polar-bit"
    b_mc = np.unpackbits(np.frombuffer(d_mini_c, dtype=np.uint8), bitorder="big")[: nr_mc * nt_mc]
    assert b_mc.any() and not b_mc.all()


def test_mono_card_2_5um_resolution_fidelity(tmp_path):
    geo = runner.NOMINAL_GEOMETRY
    dc_um = card.WOBBLE_CBS * float(geo["cb_nm"]) * 1e-3
    hp_25 = 0.5 * dc_um

    def unpack_top_down(kind, r_in_mm, r_out_mm):
        data, mkind, nr, nt, rep = card._mono_res_target(kind, r_in_mm, r_out_mm, geo, repeat=12)
        assert mkind == "polar-bit" and rep == 12
        bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="big")[: nr * nt].reshape(nr, nt).astype(bool)
        dr_um = (r_out_mm - r_in_mm) * 1000.0
        r_mid = 0.5 * (r_in_mm + r_out_mm)
        arc_um = 2.0 * np.pi * r_mid * 1000.0 / rep
        return bits, bits[::-1], nr, nt, dr_um, r_mid, arc_um

    # 1) mono-bars at real Section C radius: not clamped at nt=8192, high half-block flip rate across inner..outer bars
    r_in_b, r_out_b = 34.524, 35.724
    bits_b, _top_b, nr_b, nt_b, dr_b, r_mid_b, arc_b = unpack_top_down("mono-bars", r_in_b, r_out_b)
    assert arc_b / nt_b <= 0.35
    m_arc_b = arc_b * 0.08
    col_span_b = (arc_b - 2.0 * m_arc_b) / 6.0
    col_gap_b = col_span_b * 0.10
    x0_25 = m_arc_b + 5.0 * col_span_b + col_gap_b
    x1_25 = m_arc_b + 6.0 * col_span_b - col_gap_b
    cx_25 = 0.5 * (x0_25 + x1_25)
    edges_cb = np.cumsum([0] + [34 if k % 2 == 0 else 35 for k in range(200)])
    centers_um = 0.5 * (edges_cb[:-1] + edges_cb[1:]) * float(geo["cb_nm"]) * 1e-3
    phases = np.linspace(0.0, 2.0 * hp_25, 16, endpoint=False)
    for r_eval in (r_in_b + 0.10, r_mid_b, r_out_b - 0.50):
        ri = min(int((r_eval - r_in_b) / (r_out_b - r_in_b) * nr_b), nr_b - 1)
        scale = r_eval / r_mid_b
        flips = []
        for ph in phases:
            x_map = cx_25 + (-250.0 + centers_um + ph) / scale
            ti = np.floor(x_map / arc_b * nt_b).astype(int) % nt_b
            vals = bits_b[ri, ti]
            flips.append(float(np.mean(vals[1:] != vals[:-1])))
        assert float(np.mean(flips)) >= 0.95, (r_eval, float(np.mean(flips)))

    # 2) mono-angle-bars 2.5 um row in physical disc coordinates
    r_in_ab, r_out_ab = 36.924, 38.424
    _bits_ab, top_ab, nr_ab, nt_ab, dr_ab, r_mid_ab, arc_ab = unpack_top_down("mono-angle-bars", r_in_ab, r_out_ab)
    assert dr_ab / nr_ab <= 0.35 and arc_ab / nt_ab <= 0.68
    m_left_ab = arc_ab * 0.045
    m_right_ab = arc_ab * 0.020
    col_span_ab = (arc_ab - m_left_ab - m_right_ab) / 19.0
    cy_25 = 0.5 * (0.76 + 0.98) * dr_ab
    W_25 = 19.0 * hp_25

    def sample_ab_phys(x_off_um, y_um, cx_um):
        r_row = r_out_ab - y_um * 1e-3
        x_map = cx_um + x_off_um * (r_mid_ab / r_row)
        ri = np.clip(np.floor(y_um / dr_ab * nr_ab).astype(int), 0, nr_ab - 1)
        ci = np.clip(np.floor(x_map / arc_ab * nt_ab).astype(int), 0, nt_ab - 1)
        return top_ab[ri, ci]

    ts = np.linspace(-0.5 * W_25 - 4.0, 0.5 * W_25 + 4.0, 1201)
    dt = float(ts[1] - ts[0])
    for col_i, deg in ((0, 0), (3, 15), (6, 30), (9, 45), (12, 60), (15, 75), (18, 90)):
        cx_um = m_left_ab + (col_i + 0.5) * col_span_ab
        th = np.deg2rad(deg)
        ct, st = float(np.cos(th)), float(np.sin(th))
        for v0 in (-40.0, 0.0, 40.0):
            x_off = v0 * ct - ts * st
            y_pts = cy_25 - (v0 * st + ts * ct)
            prof = sample_ab_phys(x_off, y_pts, cx_um)
            d = np.diff(np.concatenate(([False], prof, [False])).astype(int))
            starts = np.nonzero(d == 1)[0]
            ends = np.nonzero(d == -1)[0]
            assert len(starts) == 10, (deg, v0, len(starts))
            widths = (ends - starts) * dt
            assert float(widths.min()) >= 1.9 and float(widths.max()) <= 3.2, (deg, v0, widths.min(), widths.max())

    # 3) mono-angle-checker 2.5 um row (k = 3) in physical disc coordinates
    r_in_ac, r_out_ac = 38.424, 39.824
    _bits_ac, top_ac, nr_ac, nt_ac, dr_ac, r_mid_ac, arc_ac = unpack_top_down("mono-angle-checker", r_in_ac, r_out_ac)
    assert dr_ac / nr_ac <= 0.35 and arc_ac / nt_ac <= 0.68
    m_left_ac = arc_ac * 0.045
    m_right_ac = arc_ac * 0.025
    col_span_ac = (arc_ac - m_left_ac - m_right_ac) / 10.0
    col_gap_ac = col_span_ac * 0.08
    row_span_ac = (0.96 - 0.18) * dr_ac / 4.0
    row_gap_ac = row_span_ac * 0.10
    ry0_25 = 0.18 * dr_ac + 3.0 * row_span_ac + row_gap_ac
    ry1_25 = 0.18 * dr_ac + 4.0 * row_span_ac - row_gap_ac
    cy_ac = 0.5 * (ry0_25 + ry1_25)

    def sample_ac_phys(x_off_um, y_um, cx_um):
        r_row = r_out_ac - y_um * 1e-3
        x_map = cx_um + x_off_um * (r_mid_ac / r_row)
        ri = np.clip(np.floor(y_um / dr_ac * nr_ac).astype(int), 0, nr_ac - 1)
        ci = np.clip(np.floor(x_map / arc_ac * nt_ac).astype(int), 0, nt_ac - 1)
        return top_ac[ri, ci]

    for col_i, deg in ((0, 0.0), (9, 45.0)):
        x0_c = m_left_ac + col_i * col_span_ac + col_gap_ac
        x1_c = m_left_ac + (col_i + 1) * col_span_ac - col_gap_ac
        cx_c = 0.5 * (x0_c + x1_c)
        gx = np.linspace(-40.0, 40.0, 121)
        gy = np.linspace(cy_ac - 40.0, cy_ac + 40.0, 121)
        xg, yg = np.meshgrid(gx, gy)
        fill = float(sample_ac_phys(xg.ravel(), yg.ravel(), cx_c).mean())
        assert 0.45 < fill < 0.55, (deg, fill)
        th = np.deg2rad(deg)
        ks = np.arange(-8, 9)
        u_pts = (ks + 0.5) * hp_25
        v_off = 0.5 * hp_25
        x_off = u_pts * np.cos(th) - v_off * np.sin(th)
        y_pts = cy_ac - u_pts * np.sin(th) - v_off * np.cos(th)
        vals = sample_ac_phys(x_off, y_pts, cx_c)
        flips = float(np.mean(vals[1:] != vals[:-1]))
        assert flips >= 0.90, (deg, vals, flips)

    # 4) mono-star-text Siemens star at R=29.45 um (spoke half-width = 2.57 um = 5.0 deg)
    r_in_s, r_out_s = 39.824, 41.224
    _bits_s, top_s, nr_s, nt_s, dr_s, r_mid_s, arc_s = unpack_top_down("mono-star-text", r_in_s, r_out_s)
    assert dr_s / nr_s <= 0.68 and arc_s / nt_s <= 0.68
    cx_s, cy_s = arc_s * 0.28, dr_s * 0.50
    angs = np.linspace(0.0, 2.0 * np.pi, 3600, endpoint=False)
    py_s = cy_s + 29.45 * np.sin(angs)
    r_at_py = r_out_s - py_s * 1e-3
    px_s = cx_s + 29.45 * np.cos(angs) * (r_mid_s / r_at_py)
    ri_s = np.clip(np.floor(py_s / dr_s * nr_s).astype(int), 0, nr_s - 1)
    ci_s = np.clip(np.floor(px_s / arc_s * nt_s).astype(int), 0, nt_s - 1)
    star_ring = top_s[ri_s, ci_s]
    idx_ch = np.nonzero(star_ring != np.roll(star_ring, 1))[0]
    runs_deg = np.diff(np.concatenate((idx_ch, [idx_ch[0] + len(star_ring)]))) * 0.1
    assert len(idx_ch) // 2 == 36
    assert float(runs_deg.min()) >= 3.0 and float(runs_deg.max()) <= 7.0, (runs_deg.min(), runs_deg.max())

    # 5) Dynamic dark-pattern wavelength labels in mono_bands
    b_k06 = card.mono_bands(K=0.60)
    names_06 = [b[1] for b in b_k06]
    assert "K dark 7.0 cb (313 nm)" in names_06 and "K dark 6.0 cb (268 nm)" in names_06
    b_k08 = card.mono_bands(K=0.80)
    names_08 = [b[1] for b in b_k08]
    assert "K dark 7.0 cb (417 nm)" in names_08 and "K dark 6.0 cb (358 nm)" in names_08

    # 6) End-to-end Rust generation + verification of real mono-bars polar-bit map
    data_b, mk_b, nr_e, nt_e, rep_e = card._mono_res_target("mono-bars", r_in_b, r_out_b, geo, repeat=12)
    assert mk_b == "polar-bit"
    map_path = tmp_path / "mono_bars.bit"
    map_path.write_bytes(data_b)
    c_mid = int(round(geometry.Spiral(geo).cluster_of_radius(r_mid_b)))
    pal = art.mono_patterns_for(art.DEFAULT_K, 555.0, art.DEFAULT_DARK_PERIOD, CHANNEL_BIT_NM)
    phase = dict(zone_um=50.0, mode="free", block_jitter=1.0, block_group=2, block_phi_bins=8, seed=1)
    out_img = str(tmp_path / "mono_bars_e2e.img")
    job = dict(
        geometry=geo, lba0_psn=0x100000 + c_mid * 32, first_cluster=0, clusters=8,
        palette=pal, phase=phase, fallback=1, lock=art.fast_lock(g_m=3, snapped=True),
        link="continuous", stripe_tracks=0, color_blocks=1, sub_blocks=2, out=out_img,
        map=dict(path=str(map_path), kind="polar-bit", nr=nr_e, nt=nt_e, repeat=rep_e,
                 r_in_mm=r_in_b, r_out_mm=r_out_b),
    )
    g = runner.generate(job, fast=True, quiet=True)
    v = runner.verify(job, variants_every=4, quiet=True)
    assert g["bridge_failures"] == 0 and g["tail_mismatch"] == 0
    assert v["chain_breaks"] == 0
    block_end = [v["variant_diff_bits"][k] for k in range(16) if k % 4 in (0, 1)]
    assert max(block_end) == 0
    used = {p["name"]: p for p in v["patterns"] if p["frames"] > 50}
    assert set(used) == {"L555", "K"}


def test_exact_edge_subblock_23_end_to_end(tmp_path):
    from rayink import core
    from rayink.ref.bdconst import FRAME_CBS, FRAMES_PER_CLUSTER, RUB_CBS, RUN_IN_CBS, WOBBLE_CBS

    geo = runner.NOMINAL_GEOMETRY
    sp = geometry.Spiral(geo)
    cb_um = float(geo["cb_nm"]) * 1e-3
    hp_25 = 0.5 * WOBBLE_CBS * cb_um

    # Build a high-res polar-bit 2.57 um vertical bar grating at r = 34.524..35.724 mm
    r_in, r_out = 34.524, 35.724
    r_mid = 0.5 * (r_in + r_out)
    arc_mid = 2.0 * np.pi * r_mid * 1000.0 / 12.0
    nt = int(np.ceil(arc_mid / (0.0625 * WOBBLE_CBS * cb_um)))
    a_um = (np.arange(nt) + 0.5) / nt * arc_mid
    bits = ((np.floor(a_um / hp_25).astype(np.int64) % 2) == 0)[None, :]
    map_path = tmp_path / "bars_257.bit"
    map_path.write_bytes(art.pack_bits(bits))

    c_mid = int(round(float(sp.cluster_of_radius(r_mid))))
    lba0_psn = 0x100000 + c_mid * 32
    pal = art.mono_patterns_for(art.DEFAULT_K, 555.0, art.DEFAULT_DARK_PERIOD, CHANNEL_BIT_NM)
    period_L = pal[0]["period_cb"]

    def gauss_k(sig_cb):
        rad = int(np.ceil(3.0 * sig_cb))
        t = np.arange(-rad, rad + 1, dtype=np.float64)
        k = np.exp(-0.5 * (t / sig_cb) ** 2)
        return k / k.sum()

    k10 = gauss_k(10.0)
    k14 = gauss_k(14.0)

    def run_sub(sub_blocks, fast_mode):
        phase = dict(zone_um=50.0, mode="free", block_jitter=1.0, block_group=2, seed=7)
        if fast_mode:
            phase["block_phi_bins"] = 8
        lock = art.fast_lock(g_m=3, snapped=True) if fast_mode else art.default_lock()
        out_img = tmp_path / f"bars_s{sub_blocks}_f{int(fast_mode)}.img"
        n_cl = 16
        job = dict(
            geometry=geo, lba0_psn=lba0_psn, first_cluster=0, clusters=n_cl,
            palette=pal, phase=phase, fallback=1, lock=lock, link="continuous",
            stripe_tracks=0, color_blocks=1, sub_blocks=sub_blocks, out=str(out_img),
            map=dict(path=str(map_path), kind="polar-bit", nr=1, nt=nt, repeat=12,
                     r_in_mm=r_in, r_out_mm=r_out),
        )
        g = runner.generate(job, fast=fast_mode, quiet=True)
        v = runner.verify(job, variants_every=4, quiet=True)
        assert g["bridge_failures"] == 0 and g["tail_mismatch"] == 0
        assert v["chain_breaks"] == 0
        block_end = [v["variant_diff_bits"][k] for k in range(16) if k % 4 in (0, 1)]
        assert max(block_end) == 0

        # Decode physical NRZI channel-bit levels from disk and measure local L555 contrast
        states = np.fromfile(str(out_img) + ".states", dtype=np.int32).reshape(-1, 4)
        b10, d10, b14, d14 = [], [], [], []
        with open(out_img, "rb") as f_img:
            for ci in range(n_cl):
                user = f_img.read(CLUSTER_USER_BYTES)
                rows = core.ecc_cluster(user, lba0_psn + 32 * ci, 0)
                st = tuple(int(x) for x in states[ci])
                cbs, _, _, _ = core.modulate(rows, frame0=0, state=st, strategy=0, want_margin=False)
                lv = np.where((np.cumsum(cbs, dtype=np.int32) & 1) == 0, st[0], -st[0]).astype(np.float64)
                x_start = (c_mid + ci) * RUB_CBS + RUN_IN_CBS
                xs = np.arange(x_start, x_start + FRAMES_PER_CLUSTER * FRAME_CBS, dtype=np.float64)
                zL = lv * np.exp(-2j * np.pi * xs / period_L)
                I10 = np.abs(np.convolve(zL, k10, mode="same")) ** 2
                I14 = np.abs(np.convolve(zL, k14, mode="same")) ** 2
                # Evaluate across designed frames (excluding sync & outer margins)
                sl = slice(120, 430 * FRAME_CBS)
                az = (sp.turns_of_x(xs[sl]) * 12.0) % 1.0
                gt = bits[0, (az * nt).astype(int) % nt]
                b10.append(float(I10[sl][gt].mean()))
                d10.append(float(I10[sl][~gt].mean()))
                b14.append(float(I14[sl][gt].mean()))
                d14.append(float(I14[sl][~gt].mean()))
        bd10 = float(np.mean(b10) / np.mean(d10))
        bd14 = float(np.mean(b14) / np.mean(d14))
        mich14 = float((np.mean(b14) - np.mean(d14)) / (np.mean(b14) + np.mean(d14)))
        return bd10, bd14, mich14

    bd10_s2, bd14_s2, mich14_s2 = run_sub(2, True)
    bd10_s23_f, bd14_s23_f, mich14_s23_f = run_sub(23, True)
    bd10_s23_ex, bd14_s23_ex, mich14_s23_ex = run_sub(23, False)

    assert bd14_s2 < 2.7, (bd10_s2, bd14_s2, mich14_s2)
    assert bd14_s23_f >= 3.2 and bd10_s23_f >= 5.5, (bd10_s23_f, bd14_s23_f, mich14_s23_f)
    assert bd14_s23_ex >= 3.2 and mich14_s23_f - mich14_s2 >= 0.12, (
        (bd14_s2, mich14_s2), (bd14_s23_f, mich14_s23_f), (bd14_s23_ex, mich14_s23_ex)
    )

    # CLI --binary --sub-blocks 23 --fast end-to-end + invalid --sub-blocks 70 rejection
    src = tmp_path / "src_23.png"
    cb_arr = (((np.arange(128)[:, None] + np.arange(128)[None, :]) % 2) * 255).astype(np.uint8)
    Image.fromarray(cb_arr, mode="L").save(src)
    out_cli = tmp_path / "cli_23.img"
    main(["generate", "--image", str(src), "--out", str(out_cli),
          "--binary", "--sub-blocks", "23", "--clusters", "4", "--fast"])
    job_cli = json.loads((tmp_path / "cli_23.img.job.json").read_text(encoding="utf-8"))
    assert job_cli["sub_blocks"] == 23 and job_cli["color_blocks"] == 1
    main(["verify", "--job", str(tmp_path / "cli_23.img.job.json"), "--clusters", "4", "--variants-every", "2"])
    ver = json.loads((tmp_path / "cli_23.img.verify.json").read_text(encoding="utf-8"))
    assert ver["chain_breaks"] == 0

    with pytest.raises(SystemExit):
        main(["generate", "--image", str(src), "--out", str(tmp_path / "bad70.img"),
              "--binary", "--sub-blocks", "70"])


def test_mono_compact_formats_and_no_bloat(tmp_path):
    geo = runner.NOMINAL_GEOMETRY
    pal = art.mono_patterns_for(art.DEFAULT_K, 555.0, art.DEFAULT_DARK_PERIOD, CHANNEL_BIT_NM)
    phase = dict(zone_um=50.0, mode="free", block_jitter=1.0, block_group=2, seed=3)
    cal = preview.fast_calibrate_palette(pal, art.DEFAULT_K, CHANNEL_BIT_NM, phase=phase)
    mixer = art.mixer_from_calibration(cal)
    r0 = art.radius_of_cluster(geo, 0)
    r1 = r0 + 0.05

    # 1) Native 1-bit inputs (w % 8 == 0 and w % 8 != 0) keep mode "1" and pack identically to pack_bits
    for idx, (w, h) in enumerate(((64, 32), (65, 33))):
        bits = ((np.arange(h)[:, None] * 3 + np.arange(w)[None, :]) % 5) < 2
        im1 = Image.fromarray(bits)
        assert im1.mode == "1"
        for inv in (False, True):
            out = str(tmp_path / f"b1_{idx}_{int(inv)}.img")
            job, (jw, jh), im_used = art.make_cartesian_job(
                out, im1, mixer, pal, geo, r0, r1, clusters=4, cell_um=0.0,
                color_blocks=1, phase=phase, binary=True, invert=inv,
            )
            assert (jw, jh) == (w, h)
            assert im_used.mode == "1"
            expected_bits = ~bits if inv else bits
            with open(job["map"]["path"], "rb") as f:
                assert f.read() == art.pack_bits(expected_bits)
            samp = art.sample_image(im_used, 16, 32, r0, r1, nearest=True, mono=True)
            assert samp.shape == (16, 32) and samp.dtype == np.float64
            assert set(np.unique(samp)).issubset({0.0, 1.0})

    # 2) Grayscale "L" input under threshold / otsu / floyd-steinberg stays compact ("1" im_used)
    grad = np.tile(np.linspace(0, 255, 67, dtype=np.uint8), (31, 1))
    im_l = Image.fromarray(grad, mode="L")
    for method in ("threshold", "otsu", "floyd-steinberg"):
        for inv in (False, True):
            out = str(tmp_path / f"bin_{method}_{int(inv)}.img")
            job, _, im_used = art.make_cartesian_job(
                out, im_l, mixer, pal, geo, r0, r1, clusters=4, cell_um=0.0,
                color_blocks=1, phase=phase, binary=True, binary_method=method, threshold=120, invert=inv,
            )
            assert im_used.mode == "1"
            exp = art.binarize_image(im_l, method=method, threshold=120, invert=inv)
            with open(job["map"]["path"], "rb") as f:
                assert f.read() == art.pack_bits(exp)

    # 3) Non-binary mono mode ("1", "L", "LA", "RGB") never returns "RGB" im_used and matches reference weights
    im_1 = Image.fromarray((((np.arange(30)[:, None] + np.arange(35)[None, :]) % 2) == 0))
    job_m1, _, im_m1 = art.make_cartesian_job(
        str(tmp_path / "m1.img"), im_1, mixer, pal, geo, r0, r1, clusters=4, cell_um=0.0,
        color_blocks=1, phase=phase, invert=True,
    )
    assert im_m1.mode == "1"
    assert os.path.getsize(job_m1["map"]["path"]) == 35 * 30

    job_ml, _, im_ml = art.make_cartesian_job(
        str(tmp_path / "ml.img"), im_l, mixer, pal, geo, r0, r1, clusters=4, cell_um=0.0,
        color_blocks=1, phase=phase, invert=True,
    )
    assert im_ml.mode == "L"
    expected_u8 = np.clip(np.floor(mixer.fractions((255 - grad) / 255.0)[..., 0] * 255.0 + 0.5), 0, 255).astype(np.uint8)
    assert np.fromfile(job_ml["map"]["path"], dtype=np.uint8).reshape(31, 67).tolist() == expected_u8.tolist()

    la_arr = np.dstack([grad, np.full_like(grad, 255)])
    im_la = Image.fromarray(la_arr, mode="LA")
    job_mla, _, im_mla = art.make_cartesian_job(
        str(tmp_path / "mla.img"), im_la, mixer, pal, geo, r0, r1, clusters=4, cell_um=0.0,
        color_blocks=1, phase=phase,
    )
    assert im_mla.mode == "L"
    assert os.path.getsize(job_mla["map"]["path"]) == 67 * 31

    rgb_arr = np.zeros((32, 48, 3), dtype=np.uint8)
    rgb_arr[:, :24] = (220, 60, 40)
    rgb_arr[:, 24:] = (40, 180, 90)
    im_rgb = Image.fromarray(rgb_arr, mode="RGB")
    job_mrgb, _, im_mrgb = art.make_cartesian_job(
        str(tmp_path / "mrgb.img"), im_rgb, mixer, pal, geo, r0, r1, clusters=4, cell_um=0.0,
        color_blocks=1, phase=phase, invert=True,
    )
    assert im_mrgb.mode == "L"
    exp_rgb_u8 = np.clip(np.floor(mixer.fractions((255 - rgb_arr) / 255.0)[..., 0] * 255.0 + 0.5), 0, 255).astype(np.uint8)
    assert np.array_equal(np.fromfile(job_mrgb["map"]["path"], dtype=np.uint8).reshape(32, 48), exp_rgb_u8)

    # 4) Preview Cartesian sampling matches for "1" / "L" / "RGB" and 1x1 edge case
    rgb_b, _act_b, cov_b = preview.sample_disc_cartesian(
        im_l, 80, 24.0, 55.0, cell_um=0.0, mono=True, binary=True, binary_method="otsu", invert=True,
    )
    assert cov_b.any() and set(np.unique(rgb_b[cov_b])).issubset({0.0, 1.0})
    im_1px = Image.fromarray(np.array([[200]], dtype=np.uint8), mode="L")
    rgb_1px, _, cov_1px = preview.sample_disc_cartesian(im_1px, 64, 24.0, 55.0, r_fit=55.0, cell_um=0.0, mono=True)
    assert cov_1px.any()


def test_cli_mono_end_to_end_image_and_testcard(tmp_path):
    # 1) Colour RGB image -> --mono generate & verify (2D float32 .target.npy, grayscale polar PNGs)
    src = tmp_path / "color.png"
    arr = np.zeros((128, 128, 3), dtype=np.uint8)
    arr[:64, :64] = (230, 60, 40)
    arr[:64, 64:] = (40, 200, 70)
    arr[64:, :64] = (30, 80, 220)
    arr[64:, 64:] = (220, 220, 220)
    Image.fromarray(arr).save(src)

    out_mono = tmp_path / "mono_art.img"
    main(["generate", "--image", str(src), "--out", str(out_mono), "--mono", "--clusters", "8", "--fast"])
    tgt_m = np.load(str(out_mono) + ".target.npy")
    assert tgt_m.ndim == 2 and tgt_m.dtype == np.float32
    main(["verify", "--job", str(out_mono) + ".job.json", "--clusters", "8", "--variants-every", "4"])
    ver_m = json.loads((tmp_path / "mono_art.img.verify.json").read_text(encoding="utf-8"))
    assert ver_m["chain_breaks"] == 0 and ver_m["err_vs_target"] < 0.25
    for suf in (".preview_polar.png", ".expected_polar.png", ".target_polar.png"):
        with Image.open(str(out_mono) + suf) as im:
            assert im.mode == "L"

    # 2) --binary image -> 2D bool .target.npy (12x smaller than 3D float32)
    out_bin = tmp_path / "bin_art2.img"
    main(["generate", "--image", str(src), "--out", str(out_bin), "--binary", "--binary-method", "otsu",
          "--clusters", "8", "--fast"])
    tgt_b = np.load(str(out_bin) + ".target.npy")
    assert tgt_b.ndim == 2 and tgt_b.dtype == bool
    main(["verify", "--job", str(out_bin) + ".job.json", "--clusters", "8", "--variants-every", "4"])
    ver_b = json.loads((tmp_path / "bin_art2.img.verify.json").read_text(encoding="utf-8"))
    assert ver_b["chain_breaks"] == 0

    # 3) --mono --testcard --invert & --binary --testcard (polar-bit)
    out_tc_m = tmp_path / "tc_mono.img"
    main(["generate", "--testcard", "--out", str(out_tc_m), "--mono", "--invert",
          "--r-in", "24.0", "--r-out", "24.2", "--clusters", "8", "--fast"])
    tgt_tcm = np.load(str(out_tc_m) + ".target.npy")
    assert tgt_tcm.ndim == 2 and tgt_tcm.dtype == np.float32
    main(["verify", "--job", str(out_tc_m) + ".job.json", "--clusters", "8", "--variants-every", "4"])

    out_tc_b = tmp_path / "tc_bin.img"
    main(["generate", "--testcard", "--out", str(out_tc_b), "--binary",
          "--r-in", "24.0", "--r-out", "24.2", "--clusters", "8", "--fast"])
    job_tcb = json.loads((tmp_path / "tc_bin.img.job.json").read_text(encoding="utf-8"))
    assert job_tcb["map"]["kind"] == "polar-bit"
    tgt_tcb = np.load(str(out_tc_b) + ".target.npy")
    assert tgt_tcb.ndim == 2 and tgt_tcb.dtype == bool
    main(["verify", "--job", str(out_tc_b) + ".job.json", "--clusters", "8", "--variants-every", "4"])

    # 4) Preview --testcard --mono / --binary
    main(["preview", "--testcard", "--out", str(tmp_path / "prev_tcb.png"), "--binary",
          "--binary-method", "floyd-steinberg", "--fast-palette", "--size", "160"])
    assert (tmp_path / "prev_tcb.png").exists()


def test_mono_card_calchart_and_profile(tmp_path):
    # 1) card --mono --layout-only uses mono_bands
    mcard = tmp_path / "mcard.img"
    main(["card", "--mono", "--layout-only", "--out", str(mcard)])
    md_text = (tmp_path / "mcard.img.card.md").read_text(encoding="utf-8")
    assert "L555" in md_text and (tmp_path / "mcard.img.legend.png").exists()

    # 2) calchart --mono --layout-only + profile fit/save/load + preview --profile --mono
    mcal = tmp_path / "mcal.img"
    main(["calchart", "--mono", "--layout-only", "--out", str(mcal)])
    assert (tmp_path / "mcal.img.legend.png").exists()

    geo = runner.NOMINAL_GEOMETRY
    bands = card.cal_bands_mono()
    plan = card.layout(geo, 0x120000, geometry.MEDIA["bd-re"]["clusters"], bands)
    names, areas = profile.areas_of(plan)
    assert len(names) == 5 and areas.shape == (5, 2)
    P0 = np.array([[0.30, 0.45, 0.05], [0.006, 0.008, 0.007]])
    xyz = areas @ P0
    P_fit, err = profile.fit_primaries(xyz, areas)
    assert P_fit.shape == (2, 3) and np.allclose(P_fit, P0, atol=1e-9) and np.abs(err).max() < 1e-9

    prof_path = tmp_path / "mono_prof.json"
    profile.save_profile(str(prof_path), P_fit, "planck:6500", art.DEFAULT_K, media="bd-re")
    P_loaded, _ = profile.load_profile(str(prof_path))
    assert P_loaded.shape == (2, 3) and np.allclose(P_loaded, P0)

    rep_p = tmp_path / "prof_prev.json"
    main(["preview", "--testcard", "--mono", "--profile", str(prof_path),
          "--out", str(tmp_path / "prof_prev.png"), "--size", "160", "--report", str(rep_p)])
    rep = json.loads(rep_p.read_text(encoding="utf-8"))
    assert rep["palette_mode"] == "profile" and rep["mono"] is True




