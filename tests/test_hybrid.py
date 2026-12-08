"""Tests for hybrid data + artwork Blu-ray disc support (UDF 2.01 & --base-iso)."""
import hashlib
import json
import os
import shutil
import struct
import subprocess

import numpy as np
from PIL import Image
import pytest

from rayink import __main__ as cli
from rayink import art, geometry, preview, runner, udf


def _nominal_geo():
    return dict(r0_mm=24.0, track_pitch_um=0.32, cb_nm=74.5, theta0_turns=0.0)


def _read_sector(f, lba):
    f.seek(lba * udf.SECTOR_BYTES)
    data = f.read(udf.SECTOR_BYTES)
    assert len(data) == udf.SECTOR_BYTES
    return data


def _make_synthetic_vat_iso(path):
    """Build a minimal synthetic UDF ISO with a Type 2 *UDF Virtual Partition map."""
    buf = bytearray(260 * udf.SECTOR_BYTES)

    lvd = bytearray(udf.SECTOR_BYTES)
    struct.pack_into("<I", lvd, 16, 3)
    lvd[20:84] = udf.encode_charspec()
    lvd[84:212] = udf.encode_dstring("VAT_DISC", 128)
    struct.pack_into("<I", lvd, 212, udf.SECTOR_BYTES)
    lvd[216:248] = udf.encode_regid(b"*OSTA UDF Compliant", struct.pack("<HH", 0x0250, 0x0003))
    lvd[248:264] = udf.encode_long_ad(udf.SECTOR_BYTES, 0, 0)
    struct.pack_into("<II", lvd, 264, 70, 2)  # map_table_len=70 (6 + 64), num_maps=2
    lvd[272:304] = udf.encode_regid(b"*RayInk UDF")
    struct.pack_into("<BBHH", lvd, 440, 1, 6, 1, 0)  # Type 1 Partition Map (6 B)
    struct.pack_into("<BBH", lvd, 446, 2, 64, 0)     # Type 2 VAT Partition Map (64 B)
    lvd[450:482] = udf.encode_regid(b"*UDF Virtual Partition", struct.pack("<HBB", 0x0250, 0, 0))
    struct.pack_into("<HH", lvd, 482, 1, 0)
    udf.stamp_tag(lvd, udf.TAG_LVD, 32, crc_len=510 - 16)
    buf[32 * udf.SECTOR_BYTES:33 * udf.SECTOR_BYTES] = lvd

    for td_lba in (33, 64):
        td = bytearray(udf.SECTOR_BYTES)
        udf.stamp_tag(td, udf.TAG_TD, td_lba, crc_len=512 - 16)
        buf[td_lba * udf.SECTOR_BYTES:(td_lba + 1) * udf.SECTOR_BYTES] = td

    avdp = bytearray(udf.SECTOR_BYTES)
    avdp[16:24] = udf.encode_extent_ad(16 * udf.SECTOR_BYTES, 32)
    avdp[24:32] = udf.encode_extent_ad(16 * udf.SECTOR_BYTES, 64)
    udf.stamp_tag(avdp, udf.TAG_AVDP, udf.AVDP_LBA, crc_len=512 - 16)
    buf[udf.AVDP_LBA * udf.SECTOR_BYTES:(udf.AVDP_LBA + 1) * udf.SECTOR_BYTES] = avdp

    path.write_bytes(bytes(buf))


def _make_sample_tree(root):
    os.makedirs(root / "videos", exist_ok=True)
    os.makedirs(root / "照片", exist_ok=True)
    files = {
        "README.txt": b"Hello RayInk hybrid Blu-ray!\n",
        "empty.dat": b"",
        "videos/clip.bin": bytes((i * 37 + 11) & 0xFF for i in range(9000)),
        "照片/测试.bin": bytes((i * 13 + 7) & 0xFF for i in range(5000)),
    }
    hashes = {}
    for rel, content in files.items():
        p = root / rel
        p.write_bytes(content)
        hashes[rel] = (len(content), hashlib.sha256(content).hexdigest())
    return hashes


def _make_test_image(path, size=128):
    y, x = np.mgrid[0:size, 0:size] / float(size)
    rgb = np.stack([x, y, 1.0 - 0.5 * (x + y)], axis=-1)
    Image.fromarray((np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)).save(path)


def test_crc16_and_osta_cs0():
    assert udf.crc16_itu(b"123456789") == 0x31C3
    for s in ("", "RAYINK_2026", "hello.mp4", "照片_BluRay_テスト.mkv"):
        enc = udf.encode_osta_cs0(s)
        assert udf.decode_osta_cs0(enc) == s
    ds = udf.encode_dstring("MY_DISC", 32)
    assert len(ds) == 32
    assert ds[-1] == 8  # 1 compression byte + 7 ASCII bytes


def test_short_ads_large_file_over_4gib():
    size_5_5_gib = int(5.5 * (1 << 30)) + 123
    ads = udf._short_ads_for_extent(size_5_5_gib, 100)
    assert len(ads) % 8 == 0
    n_ads = len(ads) // 8
    assert n_ads == 6
    assert 176 + len(ads) <= udf.SECTOR_BYTES
    total = 0
    expected_blk = 100
    for k in range(n_ads):
        length = int.from_bytes(ads[k * 8:k * 8 + 4], "little")
        blk = int.from_bytes(ads[k * 8 + 4:k * 8 + 8], "little")
        assert blk == expected_blk
        assert length <= udf.MAX_SHORT_AD_BYTES
        total += length
        expected_blk += (length + udf.SECTOR_BYTES - 1) // udf.SECTOR_BYTES
    assert total == size_5_5_gib


@pytest.mark.parametrize("data_ring", ["inner", "outer"])
def test_udf_inner_and_outer_ring_roundtrip(tmp_path, data_ring):
    data_dir = tmp_path / "payload"
    expected = _make_sample_tree(data_dir)
    media = geometry.MEDIA["bd-r"]
    geo = dict(r0_mm=24.0, track_pitch_um=0.32, cb_nm=74.5, theta0_turns=0.0)

    plan = udf.plan_hybrid_layout(
        geo, media["lba0_psn"], media["clusters"],
        data_paths=[str(data_dir)], data_ring=data_ring,
        clusters=20, volume_label="HYBRID_TEST",
    )
    assert plan["mode"] == "udf"
    assert plan["art_clusters"] == 20
    assert plan["file_count"] == len(expected)
    assert plan["art_r_out_mm"] > plan["art_r_in_mm"]

    iso_path = tmp_path / f"disc_{data_ring}.iso"
    udf.write_udf_image(str(iso_path), plan)

    # Simulate RayInk writing non-zero artwork bytes into the exact reserved artwork cluster range
    rng = np.random.default_rng(123)
    fake_art = rng.integers(0, 256, size=plan["art_clusters"] * udf.CLUSTER_USER_BYTES, dtype=np.uint8).tobytes()
    with open(iso_path, "r+b") as f:
        f.seek(plan["art_first_cluster"] * udf.CLUSTER_USER_BYTES)
        f.write(fake_art)

    info = udf.verify_udf_image(str(iso_path), hash_files=True)
    assert info["volume_label"] == "HYBRID_TEST"
    assert info["file_count"] == len(expected)
    for rel, (exp_size, exp_sha) in expected.items():
        assert rel in info["files"]
        assert info["files"][rel]["size"] == exp_size
        assert info["files"][rel]["sha256"] == exp_sha
        # Ensure file payload never overlaps artwork cluster range
        if exp_size > 0:
            art_lba0 = plan["art_first_cluster"] * udf.SECTORS_PER_CLUSTER
            art_lba1 = (plan["art_first_cluster"] + plan["art_clusters"]) * udf.SECTORS_PER_CLUSTER
            f_lba0 = info["files"][rel]["start_lba"]
            f_lba1 = f_lba0 + (exp_size + udf.SECTOR_BYTES - 1) // udf.SECTOR_BYTES
            assert f_lba1 <= art_lba0 or f_lba0 >= art_lba1


def test_plan_validation_errors(tmp_path):
    data_dir = tmp_path / "payload"
    _make_sample_tree(data_dir)
    base_iso = tmp_path / "base.iso"
    base_iso.write_bytes(b"X" * 100000)
    media = geometry.MEDIA["bd-r"]
    geo = dict(r0_mm=24.0, track_pitch_um=0.32, cb_nm=74.5, theta0_turns=0.0)

    with pytest.raises(ValueError, match="cannot specify both"):
        udf.plan_hybrid_layout(geo, media["lba0_psn"], media["clusters"],
                               data_paths=[str(data_dir)], base_iso=str(base_iso))
    with pytest.raises(ValueError, match="inner ring"):
        udf.plan_hybrid_layout(geo, media["lba0_psn"], media["clusters"],
                               base_iso=str(base_iso), data_ring="outer")
    (data_dir / "big.bin").write_bytes(b"Z" * (4 * udf.CLUSTER_USER_BYTES))
    with pytest.raises(ValueError, match="leaving no space"):
        udf.plan_hybrid_layout(geo, media["lba0_psn"], 13,
                               data_paths=[str(data_dir)], data_ring="inner")


def test_cli_preview_hybrid_inner_outer_and_base_iso(tmp_path):
    data_dir = tmp_path / "payload"
    _make_sample_tree(data_dir)
    img_path = tmp_path / "cover.png"
    _make_test_image(img_path)

    for ring in ("inner", "outer"):
        out_png = tmp_path / f"preview_{ring}.png"
        rep_json = tmp_path / f"preview_{ring}.json"
        cli.main([
            "preview", "--image", str(img_path), "--data", str(data_dir),
            "--data-ring", ring, "--volume-label", "MY_BD",
            "--out", str(out_png), "--report", str(rep_json),
            "--fast-palette", "--size", "256",
        ])
        assert out_png.exists()
        rep = json.loads(rep_json.read_text(encoding="utf-8"))
        assert rep["layout"]["hybrid"]["mode"] == "udf"
        assert rep["layout"]["hybrid"]["data_ring"] == ring
        assert rep["layout"]["hybrid"]["file_count"] == 4

    base_iso = tmp_path / "existing.iso"
    base_iso.write_bytes(b"\x00" * (3 * udf.CLUSTER_USER_BYTES + 1234))
    out_iso_png = tmp_path / "preview_iso.png"
    rep_iso = tmp_path / "preview_iso.json"
    cli.main([
        "preview", "--image", str(img_path), "--base-iso", str(base_iso),
        "--out", str(out_iso_png), "--report", str(rep_iso),
        "--fast-palette", "--size", "256",
    ])
    rep = json.loads(rep_iso.read_text(encoding="utf-8"))
    assert rep["layout"]["hybrid"]["mode"] == "base_iso"
    assert rep["layout"]["hybrid"]["data_clusters"] == 4
    assert rep["layout"]["first_cluster"] == 4


@pytest.mark.parametrize("data_ring", ["inner", "outer"])
def test_cli_generate_and_verify_hybrid_udf_e2e(tmp_path, data_ring):
    data_dir = tmp_path / "payload"
    expected = _make_sample_tree(data_dir)
    img_path = tmp_path / "cover.png"
    _make_test_image(img_path)
    out_iso = tmp_path / f"hybrid_{data_ring}.iso"
    cal_dir = tmp_path / "cal"

    cli.main([
        "generate", "--image", str(img_path),
        "--data", str(data_dir), "--data-ring", data_ring,
        "--volume-label", "RAYINK_E2E",
        "--clusters", "16", "--threads", "4",
        "--workdir", str(cal_dir), "--out", str(out_iso),
    ])
    assert out_iso.exists()

    # Independently verify UDF filesystem + every user file's SHA-256
    u = udf.verify_udf_image(str(out_iso), hash_files=True)
    assert u["volume_label"] == "RAYINK_E2E"
    assert u["file_count"] == len(expected)
    for rel, (exp_size, exp_sha) in expected.items():
        assert u["files"][rel]["size"] == exp_size
        assert u["files"][rel]["sha256"] == exp_sha

    # Run rayink verify (verifies both UDF structure and Blu-ray diffraction artwork)
    cli.main(["verify", "--job", str(out_iso) + ".job.json", "--variants-every", "8", "--size", "128"])
    with open(str(out_iso) + ".verify.json", encoding="utf-8") as f:
        v = json.load(f)
    assert v["chain_breaks"] == 0
    assert v["udf"]["file_count"] == len(expected)


def test_cli_generate_base_iso_preserves_prefix(tmp_path):
    base_iso = tmp_path / "existing.iso"
    payload = bytes((i * 19 + 3) & 0xFF for i in range(2 * udf.CLUSTER_USER_BYTES + 4096))
    base_iso.write_bytes(payload)
    img_path = tmp_path / "cover.png"
    _make_test_image(img_path)
    out_iso = tmp_path / "combined.iso"
    cal_dir = tmp_path / "cal"

    cli.main([
        "generate", "--image", str(img_path), "--base-iso", str(base_iso),
        "--clusters", "12", "--threads", "4",
        "--workdir", str(cal_dir), "--out", str(out_iso),
    ])
    raw = out_iso.read_bytes()
    assert raw[:len(payload)] == payload
    assert len(raw) == (3 + 12) * udf.CLUSTER_USER_BYTES
    cli.main(["verify", "--job", str(out_iso) + ".job.json", "--variants-every", "6", "--size", "128"])
    with open(str(out_iso) + ".verify.json", encoding="utf-8") as f:
        v = json.load(f)
    assert v["chain_breaks"] == 0


def test_output_path_collision_protection(tmp_path):
    media = geometry.MEDIA["bd-r"]
    geo = _nominal_geo()
    img_path = tmp_path / "cover.png"
    _make_test_image(img_path, size=32)

    # --out == --base-iso must reject without modifying base_iso bytes
    base_iso = tmp_path / "disc.iso"
    original = b"KEEP_ME_INTACT_" * 8000
    base_iso.write_bytes(original)

    with pytest.raises(ValueError):
        udf.validate_output_path(str(base_iso), base_iso=str(base_iso))
    with pytest.raises(ValueError):
        udf.plan_hybrid_layout(
            geo, media["lba0_psn"], media["clusters"],
            base_iso=str(base_iso), out_path=str(base_iso),
        )
    assert base_iso.read_bytes() == original

    plan_base = udf.plan_hybrid_layout(
        geo, media["lba0_psn"], media["clusters"],
        base_iso=str(base_iso), clusters=4,
    )
    with pytest.raises(ValueError):
        udf.write_base_iso(str(base_iso), plan_base)
    assert base_iso.read_bytes() == original

    with pytest.raises(ValueError):
        cli.main([
            "generate", "--image", str(img_path), "--base-iso", str(base_iso),
            "--out", str(base_iso), "--workdir", str(tmp_path / "cal_base"),
        ])
    assert base_iso.read_bytes() == original

    # --out inside --data (or equal to a --data file) must raise ValueError and leave files untouched
    data_dir = tmp_path / "payload"
    _make_sample_tree(data_dir)
    out_inside = data_dir / "hybrid.iso"

    with pytest.raises(ValueError):
        udf.validate_output_path(str(out_inside), data_paths=[str(data_dir)])
    with pytest.raises(ValueError):
        udf.plan_hybrid_layout(
            geo, media["lba0_psn"], media["clusters"],
            data_paths=[str(data_dir)], out_path=str(out_inside),
        )

    plan_udf = udf.plan_hybrid_layout(
        geo, media["lba0_psn"], media["clusters"],
        data_paths=[str(data_dir)], clusters=4,
    )
    with pytest.raises(ValueError):
        udf.write_udf_image(str(out_inside), plan_udf)
    assert not out_inside.exists()

    out_inside.write_bytes(b"PRIOR_HYBRID_BYTES")
    with pytest.raises(ValueError):
        cli.main([
            "generate", "--image", str(img_path), "--data", str(data_dir),
            "--out", str(out_inside), "--workdir", str(tmp_path / "cal_data"),
        ])
    assert out_inside.read_bytes() == b"PRIOR_HYBRID_BYTES"

    single_file = tmp_path / "single.iso"
    single_file.write_bytes(b"PRECIOUS")
    with pytest.raises(ValueError):
        udf.validate_output_path(str(single_file), data_paths=[str(single_file)])
    assert single_file.read_bytes() == b"PRECIOUS"


def test_descriptor_version_3_ecc_layout_and_pvd_interchange(tmp_path):
    assert udf.MVDS_LBA == 32
    assert udf.RVDS_LBA == 64
    assert udf.LVID_LBA == 96
    assert udf.AVDP_LBA == 256
    assert udf.PART_START_LBA == 288
    assert udf.MVDS_LBA // udf.SECTORS_PER_CLUSTER == 1
    assert udf.RVDS_LBA // udf.SECTORS_PER_CLUSTER == 2
    assert udf.LVID_LBA // udf.SECTORS_PER_CLUSTER == 3

    # stamp_tag defaults to desc_version=3; verify_tag rejects desc_version=2 when expected_version=3
    tag_v3 = udf.stamp_tag(bytearray(64), udf.TAG_AVDP, udf.AVDP_LBA)
    assert struct.unpack_from("<H", tag_v3, 2)[0] == 3
    udf.verify_tag(tag_v3, udf.TAG_AVDP, udf.AVDP_LBA)

    tag_v2 = udf.stamp_tag(bytearray(64), udf.TAG_AVDP, udf.AVDP_LBA, desc_version=2)
    assert struct.unpack_from("<H", tag_v2, 2)[0] == 2
    with pytest.raises(ValueError):
        udf.verify_tag(tag_v2, udf.TAG_AVDP, udf.AVDP_LBA)
    with pytest.raises(ValueError):
        udf.verify_tag(tag_v2, udf.TAG_AVDP, udf.AVDP_LBA, expected_version=3)
    udf.verify_tag(tag_v2, udf.TAG_AVDP, udf.AVDP_LBA, expected_version=None)

    data_dir = tmp_path / "payload"
    _make_sample_tree(data_dir)
    media = geometry.MEDIA["bd-r"]
    plan = udf.plan_hybrid_layout(
        _nominal_geo(), media["lba0_psn"], media["clusters"],
        data_paths=[str(data_dir)], clusters=4,
    )
    iso_path = tmp_path / "v3.iso"
    udf.write_udf_image(str(iso_path), plan)
    total_sectors = plan["total_clusters"] * udf.SECTORS_PER_CLUSTER

    with open(iso_path, "rb") as f:
        avdp = _read_sector(f, udf.AVDP_LBA)
        assert struct.unpack_from("<H", avdp, 2)[0] == 3
        udf.verify_tag(avdp, udf.TAG_AVDP, udf.AVDP_LBA, expected_version=3)

        backup_avdp = _read_sector(f, total_sectors - 1)
        assert struct.unpack_from("<H", backup_avdp, 2)[0] == 3
        udf.verify_tag(backup_avdp, udf.TAG_AVDP, total_sectors - 1, expected_version=3)

        for seq_base in (udf.MVDS_LBA, udf.RVDS_LBA):
            for k in range(6):
                sec = _read_sector(f, seq_base + k)
                assert struct.unpack_from("<H", sec, 2)[0] == 3
                udf.verify_tag(sec, expected_location=seq_base + k, expected_version=3)
            pvd = _read_sector(f, seq_base)
            assert struct.unpack_from("<H", pvd, 62)[0] == 3  # MaximumInterchangeLevel

        for k in range(2):
            sec = _read_sector(f, udf.LVID_LBA + k)
            assert struct.unpack_from("<H", sec, 2)[0] == 3
            udf.verify_tag(sec, expected_location=udf.LVID_LBA + k, expected_version=3)

        fsd = _read_sector(f, udf.PART_START_LBA)
        assert struct.unpack_from("<H", fsd, 2)[0] == 3
        udf.verify_tag(fsd, udf.TAG_FSD, 0, expected_version=3)
        _root_len, root_fe_block = struct.unpack_from("<II", fsd, 400)

        root_fe = _read_sector(f, udf.PART_START_LBA + root_fe_block)
        assert struct.unpack_from("<H", root_fe, 2)[0] == 3
        udf.verify_tag(root_fe, udf.TAG_FE, root_fe_block, expected_version=3)
        info_len = struct.unpack_from("<Q", root_fe, 56)[0]
        l_ea, _l_ad = struct.unpack_from("<II", root_fe, 168)
        _ext_len, dir_blk = struct.unpack_from("<II", root_fe, 176 + l_ea)
        f.seek((udf.PART_START_LBA + dir_blk) * udf.SECTOR_BYTES)
        dir_stream = memoryview(f.read(info_len))

        off = 0
        checked_file_fe = 0
        while off < len(dir_stream):
            fid_slice = dir_stream[off:]
            assert struct.unpack_from("<H", fid_slice, 2)[0] == 3
            udf.verify_tag(fid_slice, udf.TAG_FID, expected_version=3)
            chars = fid_slice[18]
            l_fi = fid_slice[19]
            _icb_len, child_fe_block = struct.unpack_from("<II", fid_slice, 20)
            l_iu = struct.unpack_from("<H", fid_slice, 36)[0]
            if not (chars & 0x08) and not (chars & 0x02):
                file_fe = _read_sector(f, udf.PART_START_LBA + child_fe_block)
                assert struct.unpack_from("<H", file_fe, 2)[0] == 3
                udf.verify_tag(file_fe, udf.TAG_FE, child_fe_block, expected_version=3)
                checked_file_fe += 1
            off += ((38 + l_iu + l_fi + 3) // 4) * 4
        assert checked_file_fe >= 1


def test_filename_osta_cs0_length_limit(tmp_path):
    img_path = tmp_path / "cover.png"
    _make_test_image(img_path, size=32)

    # Boundary acceptance: 254 ASCII chars (255 CS0 bytes) and 127 UTF-16BE chars (255 CS0 bytes)
    ok_dir = tmp_path / "ok_names"
    ok_dir.mkdir()
    ok_ascii = "a" * 254
    ok_unicode = "测" + "a" * 126
    (ok_dir / ok_ascii).write_bytes(b"ascii_ok")
    (ok_dir / ok_unicode).write_bytes(b"unicode_ok")
    media = geometry.MEDIA["bd-r"]
    plan = udf.plan_hybrid_layout(
        _nominal_geo(), media["lba0_psn"], media["clusters"],
        data_paths=[str(ok_dir)], clusters=4,
    )
    ok_iso = tmp_path / "ok_names.iso"
    udf.write_udf_image(str(ok_iso), plan)
    info = udf.verify_udf_image(str(ok_iso), hash_files=True)
    assert set(info["files"]) == {ok_ascii, ok_unicode}

    # Over-limit rejection: 128-char non-Latin-1 (257 CS0 bytes) & 255-char ASCII (256 CS0 bytes)
    for idx, bad_name in enumerate(("测" + "a" * 127, "a" * 255)):
        bad_dir = tmp_path / f"bad_{idx}"
        bad_dir.mkdir()
        bad_file = bad_dir / bad_name
        bad_file.write_bytes(b"too_long")
        with pytest.raises(ValueError):
            udf.scan_data_sources([str(bad_dir)])
        with pytest.raises(ValueError):
            udf.scan_data_sources([str(bad_file)])
        with pytest.raises(ValueError):
            cli.main([
                "preview", "--image", str(img_path), "--data", str(bad_dir),
                "--out", str(tmp_path / f"prev_{idx}.png"), "--fast-palette", "--size", "128",
            ])


def test_clusters_and_radius_bounds_all_modes(tmp_path):
    media = geometry.MEDIA["bd-r"]
    geo = _nominal_geo()
    data_dir = tmp_path / "payload"
    _make_sample_tree(data_dir)
    base_iso = tmp_path / "base.iso"
    base_iso.write_bytes(b"\x00" * (2 * udf.CLUSTER_USER_BYTES))

    for bad_kw in (
        dict(clusters=-1),
        dict(r_in=-1.0),
        dict(r_out=-1.0),
        dict(r_in=35.0, r_out=30.0),
        dict(r_in=30.0, clusters=20),
    ):
        with pytest.raises(ValueError):
            udf.plan_hybrid_layout(
                geo, media["lba0_psn"], media["clusters"],
                data_paths=[str(data_dir)], **bad_kw,
            )

    r_cap_mm = 26.0
    cap_clusters = art.clusters_for_radius(geo, r_cap_mm, media["lba0_psn"], media["clusters"])

    plan_base = udf.plan_hybrid_layout(
        geo, media["lba0_psn"], media["clusters"],
        base_iso=str(base_iso), r_out=r_cap_mm, clusters=50000,
    )
    assert plan_base["art_clusters"] < 50000
    assert plan_base["art_first_cluster"] + plan_base["art_clusters"] <= cap_clusters
    assert plan_base["art_r_out_mm"] <= r_cap_mm + 0.002

    plan_inner = udf.plan_hybrid_layout(
        geo, media["lba0_psn"], media["clusters"],
        data_paths=[str(data_dir)], data_ring="inner", r_out=r_cap_mm, clusters=50000,
    )
    assert plan_inner["art_clusters"] < 50000
    assert plan_inner["art_first_cluster"] + plan_inner["art_clusters"] <= cap_clusters
    assert plan_inner["art_r_out_mm"] <= r_cap_mm + 0.002

    plan_outer = udf.plan_hybrid_layout(
        geo, media["lba0_psn"], media["clusters"],
        data_paths=[str(data_dir)], data_ring="outer", r_out=r_cap_mm, clusters=50000,
    )
    assert plan_outer["art_clusters"] < 50000
    assert plan_outer["data_first_cluster"] + plan_outer["data_clusters"] <= cap_clusters
    assert plan_outer["art_r_out_mm"] < plan_outer["data_r_out_mm"] <= r_cap_mm + 0.002


def test_base_iso_vat_rejection_and_udf_backup_avdp(tmp_path):
    media = geometry.MEDIA["bd-r"]
    geo = _nominal_geo()
    img_path = tmp_path / "cover.png"
    _make_test_image(img_path, size=32)

    # Synthetic VAT UDF ISO must be rejected
    vat_iso = tmp_path / "vat.iso"
    _make_synthetic_vat_iso(vat_iso)
    with pytest.raises(ValueError, match="VAT|Virtual"):
        udf.plan_hybrid_layout(geo, media["lba0_psn"], media["clusters"], base_iso=str(vat_iso))
    with pytest.raises(ValueError, match="VAT|Virtual"):
        cli.main([
            "preview", "--image", str(img_path), "--base-iso", str(vat_iso),
            "--out", str(tmp_path / "vat_prev.png"), "--fast-palette", "--size", "128",
        ])

    # Non-VAT UDF ISO sets base_iso_udf=True and mirrors re-stamped backup AVDP at total_sectors - 1
    data_dir = tmp_path / "payload"
    expected = _make_sample_tree(data_dir)
    inner_iso = tmp_path / "inner_udf.iso"
    inner_plan = udf.plan_hybrid_layout(
        geo, media["lba0_psn"], media["clusters"],
        data_paths=[str(data_dir)], clusters=2, volume_label="INNER_UDF",
    )
    udf.write_udf_image(str(inner_iso), inner_plan)

    plan_udf_base = udf.plan_hybrid_layout(
        geo, media["lba0_psn"], media["clusters"],
        base_iso=str(inner_iso), clusters=8,
    )
    assert plan_udf_base["base_iso_udf"] is True
    assert plan_udf_base["total_clusters"] == plan_udf_base["art_first_cluster"] + plan_udf_base["art_clusters"] + 1

    combined_iso = tmp_path / "combined_udf.iso"
    udf.write_base_iso(str(combined_iso), plan_udf_base)
    total_sectors = plan_udf_base["total_clusters"] * udf.SECTORS_PER_CLUSTER
    assert combined_iso.stat().st_size == total_sectors * udf.SECTOR_BYTES

    with open(combined_iso, "rb") as f:
        orig_avdp = _read_sector(f, udf.AVDP_LBA)
        backup_avdp = _read_sector(f, total_sectors - 1)
    udf.verify_tag(orig_avdp, udf.TAG_AVDP, udf.AVDP_LBA, expected_version=3)
    udf.verify_tag(backup_avdp, udf.TAG_AVDP, total_sectors - 1, expected_version=3)
    assert backup_avdp[16:32] == orig_avdp[16:32]

    verified = udf.verify_udf_image(str(combined_iso), hash_files=True)
    assert verified["volume_label"] == "INNER_UDF"
    assert verified["file_count"] == len(expected)

    # Non-UDF base ISO keeps base_iso_udf=False and does not add a backup AVDP cluster
    raw_iso = tmp_path / "raw.iso"
    raw_iso.write_bytes(b"RAWISO" * 20000)
    plan_raw = udf.plan_hybrid_layout(geo, media["lba0_psn"], media["clusters"], base_iso=str(raw_iso), clusters=6)
    assert plan_raw["base_iso_udf"] is False
    assert plan_raw["total_clusters"] == plan_raw["art_first_cluster"] + plan_raw["art_clusters"]


def test_symlinks_loop_broken_and_valid(tmp_path):
    media = geometry.MEDIA["bd-r"]
    geo = _nominal_geo()

    loop_dir = tmp_path / "loop_src"
    loop_dir.mkdir()
    (loop_dir / "ok.txt").write_bytes(b"ok")
    os.symlink(".", loop_dir / "loop")
    with pytest.raises(ValueError):
        udf.scan_data_sources([str(loop_dir)])

    broken_dir = tmp_path / "broken_src"
    broken_dir.mkdir()
    broken_link = broken_dir / "dangling.bin"
    os.symlink(str(tmp_path / "nonexistent_target"), broken_link)
    with pytest.raises(ValueError):
        udf.scan_data_sources([str(broken_dir)])
    with pytest.raises(ValueError):
        udf.scan_data_sources([str(broken_link)])

    target_file = tmp_path / "real_payload.bin"
    payload = bytes((i * 41 + 5) & 0xFF for i in range(4500))
    target_file.write_bytes(payload)
    target_sub = tmp_path / "real_sub"
    target_sub.mkdir()
    (target_sub / "nested.txt").write_bytes(b"nested_ok")

    valid_dir = tmp_path / "valid_src"
    valid_dir.mkdir()
    os.symlink(str(target_file), valid_dir / "linked.bin")
    os.symlink(str(target_sub), valid_dir / "sub_link")

    plan = udf.plan_hybrid_layout(
        geo, media["lba0_psn"], media["clusters"],
        data_paths=[str(valid_dir)], clusters=4,
    )
    iso_path = tmp_path / "symlinks.iso"
    udf.write_udf_image(str(iso_path), plan)
    info = udf.verify_udf_image(str(iso_path), hash_files=True)
    assert info["file_count"] == 2
    assert info["files"]["linked.bin"]["size"] == len(payload)
    assert info["files"]["linked.bin"]["sha256"] == hashlib.sha256(payload).hexdigest()
    assert info["files"]["sub_link/nested.txt"]["sha256"] == hashlib.sha256(b"nested_ok").hexdigest()


def test_r_in_keeps_art_first_cluster_anchored(tmp_path):
    media = geometry.MEDIA["bd-r"]
    geo = _nominal_geo()
    tiny_dir = tmp_path / "tiny"
    tiny_dir.mkdir()
    (tiny_dir / "tiny.bin").write_bytes(b"x" * 100)

    plan_inner = udf.plan_hybrid_layout(
        geo, media["lba0_psn"], media["clusters"],
        data_paths=[str(tiny_dir)], data_ring="inner", r_in=30.0, r_out=32.0,
    )
    assert plan_inner["art_first_cluster"] == plan_inner["data_clusters"]
    assert plan_inner["art_r_in_mm"] == pytest.approx(30.0)
    assert plan_inner["art_r_out_mm"] > plan_inner["art_r_in_mm"]
    assert plan_inner["meta_r_out_mm"] > plan_inner["meta_r_in_mm"]

    plan_outer = udf.plan_hybrid_layout(
        geo, media["lba0_psn"], media["clusters"],
        data_paths=[str(tiny_dir)], data_ring="outer", r_in=30.0, r_out=32.0,
    )
    assert plan_outer["art_first_cluster"] == plan_outer["meta_clusters"]
    assert plan_outer["art_r_in_mm"] == pytest.approx(30.0)
    assert plan_outer["art_r_out_mm"] > plan_outer["art_r_in_mm"]
    assert plan_outer["meta_r_out_mm"] > plan_outer["meta_r_in_mm"]

    raw_iso = tmp_path / "raw.iso"
    raw_iso.write_bytes(b"\x00" * (2 * udf.CLUSTER_USER_BYTES))
    plan_base = udf.plan_hybrid_layout(
        geo, media["lba0_psn"], media["clusters"],
        base_iso=str(raw_iso), r_in=30.0, r_out=32.0,
    )
    assert plan_base["art_first_cluster"] == plan_base["data_clusters"]
    assert plan_base["art_r_in_mm"] == pytest.approx(30.0)
    assert plan_base["art_r_out_mm"] > plan_base["art_r_in_mm"]
    assert plan_base["meta_r_in_mm"] == plan_base["meta_r_out_mm"]


def test_encode_dstring_emoji_surrogates_and_volume_label_roundtrip(tmp_path):
    ds_32 = udf.encode_dstring("🚀" * 20, 32)
    assert len(ds_32) == 32
    assert udf.decode_osta_cs0(ds_32[:ds_32[-1]]) == "🚀" * 7

    ds_128 = udf.encode_dstring("🚀" * 20, 128)
    assert len(ds_128) == 128
    assert udf.decode_osta_cs0(ds_128[:ds_128[-1]]) == "🚀" * 20

    ds_128_trunc = udf.encode_dstring("🚀" * 40, 128)
    assert len(ds_128_trunc) == 128
    assert udf.decode_osta_cs0(ds_128_trunc[:ds_128_trunc[-1]]) == "🚀" * 31

    ds_tiny = udf.encode_dstring("🚀", 4)
    assert ds_tiny[-1] == 0
    assert udf.decode_osta_cs0(ds_tiny[:ds_tiny[-1]]) == ""

    data_dir = tmp_path / "payload"
    _make_sample_tree(data_dir)
    media = geometry.MEDIA["bd-r"]
    plan = udf.plan_hybrid_layout(
        _nominal_geo(), media["lba0_psn"], media["clusters"],
        data_paths=[str(data_dir)], clusters=4, volume_label="🚀" * 40,
    )
    iso_path = tmp_path / "emoji_label.iso"
    udf.write_udf_image(str(iso_path), plan)
    info = udf.verify_udf_image(str(iso_path), hash_files=True)
    assert info["volume_label"] == "🚀" * 31

    with open(iso_path, "rb") as f:
        pvd = _read_sector(f, udf.MVDS_LBA)
        fsd = _read_sector(f, udf.PART_START_LBA)
    assert udf.decode_osta_cs0(pvd[24:24 + pvd[55]]) == "🚀" * 7
    assert udf.decode_osta_cs0(fsd[304:304 + fsd[335]]) == "🚀" * 7


def test_clamping_warnings_all_modes(tmp_path):
    media = geometry.MEDIA["bd-r"]
    geo = _nominal_geo()
    data_dir = tmp_path / "payload"
    _make_sample_tree(data_dir)
    base_iso = tmp_path / "base.iso"
    base_iso.write_bytes(b"\x00" * (2 * udf.CLUSTER_USER_BYTES))

    plan_base = udf.plan_hybrid_layout(
        geo, media["lba0_psn"], media["clusters"],
        base_iso=str(base_iso), r_out=70.0,
    )
    assert any("--r-out" in w for w in plan_base["warnings"])

    plan_inner = udf.plan_hybrid_layout(
        geo, media["lba0_psn"], media["clusters"],
        data_paths=[str(data_dir)], data_ring="inner", r_out=70.0,
    )
    assert any("--r-out" in w for w in plan_inner["warnings"])

    plan_outer_out = udf.plan_hybrid_layout(
        geo, media["lba0_psn"], media["clusters"],
        data_paths=[str(data_dir)], data_ring="outer", r_out=70.0,
    )
    assert any("--r-out" in w for w in plan_outer_out["warnings"])

    plan_outer_in = udf.plan_hybrid_layout(
        geo, media["lba0_psn"], media["clusters"],
        data_paths=[str(data_dir)], data_ring="outer", r_in=20.0, clusters=20,
    )
    assert any("--r-in" in w for w in plan_outer_in["warnings"])


@pytest.mark.parametrize("data_ring", ["inner", "outer"])
def test_multi_sector_directory_roundtrip(tmp_path, data_ring):
    many_dir = tmp_path / "many"
    many_dir.mkdir()
    expected = {}
    for i in range(65):
        name = f"file_{i:03d}.bin"
        content = bytes(((i * 17 + j) & 0xFF) for j in range(100 + i * 73))
        (many_dir / name).write_bytes(content)
        expected[name] = (len(content), hashlib.sha256(content).hexdigest())

    media = geometry.MEDIA["bd-r"]
    plan = udf.plan_hybrid_layout(
        _nominal_geo(), media["lba0_psn"], media["clusters"],
        data_paths=[str(many_dir)], data_ring=data_ring, clusters=10,
    )
    iso_path = tmp_path / f"many_{data_ring}.iso"
    udf.write_udf_image(str(iso_path), plan)

    with open(iso_path, "rb") as f:
        fsd = _read_sector(f, udf.PART_START_LBA)
        _root_len, root_fe_block = struct.unpack_from("<II", fsd, 400)
        root_fe = _read_sector(f, udf.PART_START_LBA + root_fe_block)
        root_dir_bytes = struct.unpack_from("<Q", root_fe, 56)[0]
    assert root_dir_bytes > udf.SECTOR_BYTES

    info = udf.verify_udf_image(str(iso_path), hash_files=True)
    assert info["file_count"] == 65
    for name, (exp_size, exp_sha) in expected.items():
        assert info["files"][name]["size"] == exp_size
        assert info["files"][name]["sha256"] == exp_sha


def test_bdre_hybrid_plan_preview_and_roundtrip(tmp_path):
    media = geometry.MEDIA["bd-re"]
    assert media["lba0_psn"] == 0x120000
    assert media["clusters"] == 369568

    data_dir = tmp_path / "payload"
    expected = _make_sample_tree(data_dir)
    plan = udf.plan_hybrid_layout(
        _nominal_geo(), media["lba0_psn"], media["clusters"],
        data_paths=[str(data_dir)], data_ring="inner", clusters=20, volume_label="BDRE_HYB",
    )
    assert plan["data_r_in_mm"] == pytest.approx(24.615, abs=0.02)
    iso_path = tmp_path / "bdre.iso"
    udf.write_udf_image(str(iso_path), plan)
    info = udf.verify_udf_image(str(iso_path), hash_files=True)
    assert info["volume_label"] == "BDRE_HYB"
    assert info["file_count"] == len(expected)
    for rel, (exp_size, exp_sha) in expected.items():
        assert info["files"][rel]["size"] == exp_size
        assert info["files"][rel]["sha256"] == exp_sha

    img_path = tmp_path / "cover.png"
    _make_test_image(img_path)
    out_png = tmp_path / "bdre_preview.png"
    rep_json = tmp_path / "bdre_preview.json"
    cli.main([
        "preview", "--media", "bd-re", "--image", str(img_path),
        "--data", str(data_dir), "--out", str(out_png), "--report", str(rep_json),
        "--fast-palette", "--size", "160",
    ])
    assert out_png.exists()
    rep = json.loads(rep_json.read_text(encoding="utf-8"))
    assert rep["layout"]["media"] == "bd-re"
    assert rep["layout"]["lba0_psn"] == 0x120000
    assert rep["layout"]["user_clusters"] == 369568
    assert rep["layout"]["hybrid"]["mode"] == "udf"


def test_multiple_data_paths_duplicate_names_and_empty_dirs(tmp_path):
    media = geometry.MEDIA["bd-r"]
    geo = _nominal_geo()

    file_a = tmp_path / "alpha.txt"
    file_a.write_bytes(b"alpha payload")
    dir_b = tmp_path / "bundle"
    (dir_b / "sub").mkdir(parents=True)
    (dir_b / "gamma.txt").write_bytes(b"gamma")
    (dir_b / "sub" / "beta.bin").write_bytes(b"\xab\xcd" * 300)
    file_c = tmp_path / "readme.md"
    file_c.write_bytes(b"# RayInk\n")

    expected = {
        "alpha.txt": b"alpha payload",
        "bundle/gamma.txt": b"gamma",
        "bundle/sub/beta.bin": b"\xab\xcd" * 300,
        "readme.md": b"# RayInk\n",
    }

    plan = udf.plan_hybrid_layout(
        geo, media["lba0_psn"], media["clusters"],
        data_paths=[str(file_a), str(dir_b), str(file_c)], clusters=10,
    )
    assert plan["file_count"] == 4
    assert plan["dir_count"] == 3
    iso_path = tmp_path / "multi.iso"
    udf.write_udf_image(str(iso_path), plan)
    info = udf.verify_udf_image(str(iso_path), hash_files=True)
    assert info["file_count"] == 4
    assert info["dir_count"] == 3
    for rel, content in expected.items():
        assert info["files"][rel]["size"] == len(content)
        assert info["files"][rel]["sha256"] == hashlib.sha256(content).hexdigest()

    img_path = tmp_path / "cover.png"
    _make_test_image(img_path, size=32)
    out_png = tmp_path / "multi_prev.png"
    rep_json = tmp_path / "multi_prev.json"
    cli.main([
        "preview", "--image", str(img_path),
        "--data", str(file_a), "--data", str(dir_b), "--data", str(file_c),
        "--out", str(out_png), "--report", str(rep_json),
        "--fast-palette", "--size", "160",
    ])
    assert out_png.exists()
    rep = json.loads(rep_json.read_text(encoding="utf-8"))
    assert rep["layout"]["hybrid"]["file_count"] == 4
    assert rep["layout"]["hybrid"]["dir_count"] == 3

    # Duplicate root basename must raise ValueError
    d1 = tmp_path / "d1"
    d2 = tmp_path / "d2"
    (d1 / "same").mkdir(parents=True)
    (d2 / "same").mkdir(parents=True)
    (d1 / "dup.txt").write_bytes(b"1")
    (d2 / "dup.txt").write_bytes(b"2")
    with pytest.raises(ValueError, match="duplicate"):
        udf.scan_data_sources([str(d1 / "dup.txt"), str(d2 / "dup.txt")])
    with pytest.raises(ValueError, match="duplicate"):
        udf.scan_data_sources([str(d1 / "same"), str(d2 / "same")])

    # Empty directory (0 files) succeeds in both inner and outer modes
    empty_dir = tmp_path / "empty_root"
    empty_dir.mkdir()
    for ring in ("inner", "outer"):
        e_plan = udf.plan_hybrid_layout(
            geo, media["lba0_psn"], media["clusters"],
            data_paths=[str(empty_dir)], data_ring=ring, clusters=10,
        )
        assert e_plan["file_count"] == 0
        assert e_plan["dir_count"] == 1
        assert e_plan["data_bytes"] == 0
        e_iso = tmp_path / f"empty_{ring}.iso"
        udf.write_udf_image(str(e_iso), e_plan)
        e_info = udf.verify_udf_image(str(e_iso), hash_files=True)
        assert e_info["file_count"] == 0
        assert e_info["dir_count"] == 1
        assert e_info["data_bytes"] == 0


def test_tiny_payload_preview_inner_and_outer(tmp_path):
    assert udf.format_size(100) == "100 B"
    tiny_dir = tmp_path / "tiny"
    tiny_dir.mkdir()
    (tiny_dir / "tiny.bin").write_bytes(b"A" * 100)
    img_path = tmp_path / "cover.png"
    _make_test_image(img_path)

    for ring in ("inner", "outer"):
        out_png = tmp_path / f"tiny_{ring}.png"
        rep_json = tmp_path / f"tiny_{ring}.json"
        cli.main([
            "preview", "--image", str(img_path), "--data", str(tiny_dir),
            "--data-ring", ring, "--out", str(out_png), "--report", str(rep_json),
            "--fast-palette", "--size", "160",
        ])
        assert out_png.exists()
        rep = json.loads(rep_json.read_text(encoding="utf-8"))
        assert rep["layout"]["hybrid"]["data_bytes"] == 100
        assert rep["layout"]["hybrid"]["data_ring"] == ring
        if ring == "outer":
            assert rep["layout"]["hybrid"]["meta_r_out_mm"] > rep["layout"]["hybrid"]["meta_r_in_mm"]


def test_external_udf_readers_optional(tmp_path):
    udfinfo_bin = shutil.which("udfinfo")
    sevenzip_bin = shutil.which("7z")
    if not udfinfo_bin and not sevenzip_bin:
        pytest.skip("neither udfinfo nor 7z is installed")

    data_dir = tmp_path / "payload"
    expected = _make_sample_tree(data_dir)
    media = geometry.MEDIA["bd-r"]
    plan = udf.plan_hybrid_layout(
        _nominal_geo(), media["lba0_psn"], media["clusters"],
        data_paths=[str(data_dir)], clusters=4, volume_label="EXT_UDF",
    )
    iso_path = tmp_path / "external_check.iso"
    udf.write_udf_image(str(iso_path), plan)

    if udfinfo_bin:
        res_info = subprocess.run([udfinfo_bin, str(iso_path)], capture_output=True, text=True, check=False)
        assert res_info.returncode == 0
        assert "2.01" in (res_info.stdout + res_info.stderr)

    if sevenzip_bin:
        res_list = subprocess.run([sevenzip_bin, "l", str(iso_path)], capture_output=True, text=True, check=False)
        assert res_list.returncode == 0
        assert "2.01" in res_list.stdout

        ext_dir = tmp_path / "extracted"
        ext_dir.mkdir()
        res_ext = subprocess.run(
            [sevenzip_bin, "x", "-y", f"-o{ext_dir}", str(iso_path)],
            capture_output=True, text=True, check=False,
        )
        assert res_ext.returncode == 0
        for rel, (exp_size, exp_sha) in expected.items():
            extracted_file = ext_dir / rel
            assert extracted_file.exists()
            raw = extracted_file.read_bytes()
            assert len(raw) == exp_size
            assert hashlib.sha256(raw).hexdigest() == exp_sha


def _count_rgb(arr_u8, target_rgb, tol=2):
    tgt = np.round(np.asarray(target_rgb, dtype=np.float64) * 255.0).astype(np.int16)
    return int((np.abs(arr_u8.astype(np.int16) - tgt).max(axis=-1) <= tol).sum())


def test_preview_renders_data_ring_pixels_tiny_and_large(tmp_path):
    img_path = tmp_path / "cover.png"
    arr = np.full((128, 128, 3), (30, 140, 60), dtype=np.uint8)
    Image.fromarray(arr).save(img_path)

    tiny_dir = tmp_path / "tiny"
    tiny_dir.mkdir()
    (tiny_dir / "tiny.bin").write_bytes(b"A" * 100)

    big_dir = tmp_path / "big"
    big_dir.mkdir()
    with open(big_dir / "movie.mkv", "wb") as f:
        f.truncate(5 * 1024 ** 3)

    size = 256
    _x, _y, r, _az = preview.disc_canvas_grid(size, 60.0)

    for ring in ("inner", "outer"):
        out_tiny = tmp_path / f"tiny_{ring}.png"
        rep_tiny = tmp_path / f"tiny_{ring}.json"
        cli.main([
            "preview", "--image", str(img_path), "--data", str(tiny_dir),
            "--data-ring", ring, "--out", str(out_tiny), "--report", str(rep_tiny),
            "--save-all", "--no-overlay", "--fast-palette", "--size", str(size),
        ])
        hyb_t = json.loads(rep_tiny.read_text(encoding="utf-8"))["layout"]["hybrid"]
        for suffix in ("target", "predict", "view", "gamut"):
            panel = np.asarray(Image.open(tmp_path / f"tiny_{ring}.{suffix}.png"))
            if ring == "inner":
                band = (r >= hyb_t["data_r_out_mm"] - 1.2) & (r <= hyb_t["data_r_out_mm"] + 0.1)
                assert _count_rgb(panel[band], preview.BG_DATA_EDGE) > 0, (ring, suffix)
            else:
                band = (r >= hyb_t["data_r_in_mm"] - 0.1) & (r <= hyb_t["data_r_in_mm"] + 1.2)
                assert _count_rgb(panel[band], preview.BG_DATA_EDGE) > 0, (ring, suffix)
                meta_band = (r >= hyb_t["meta_r_out_mm"] - 1.2) & (r <= hyb_t["meta_r_out_mm"] + 0.1)
                assert _count_rgb(panel[meta_band], preview.BG_DATA_EDGE) > 0, (ring, suffix)
            art_interior = (r >= hyb_t["art_r_in_mm"] + 0.8) & (r < hyb_t["art_r_out_mm"] - 0.8)
            assert _count_rgb(panel[art_interior], preview.BG_DATA_EDGE) == 0, (ring, suffix)

        out_big = tmp_path / f"big_{ring}.png"
        rep_big = tmp_path / f"big_{ring}.json"
        cli.main([
            "preview", "--image", str(img_path), "--data", str(big_dir),
            "--data-ring", ring, "--out", str(out_big), "--report", str(rep_big),
            "--save-all", "--fast-palette", "--size", str(size),
        ])
        hyb_b = json.loads(rep_big.read_text(encoding="utf-8"))["layout"]["hybrid"]
        interior = (r >= hyb_b["data_r_in_mm"] + 0.8) & (r < hyb_b["data_r_out_mm"] - 0.8)
        rim = (r >= hyb_b["data_r_in_mm"] - 0.4) & (r < hyb_b["data_r_out_mm"] + 0.4)
        for suffix in ("target", "predict", "view", "gamut"):
            panel = np.asarray(Image.open(tmp_path / f"big_{ring}.{suffix}.png"))
            assert _count_rgb(panel[interior], preview.BG_DATA) > 100, (ring, suffix)
            assert _count_rgb(panel[rim], preview.BG_DATA_EDGE) > 10, (ring, suffix)


def test_polar_to_cartesian_and_verify_preview_show_data_ring(tmp_path, monkeypatch):
    size = 256
    _x, _y, r, _az = preview.disc_canvas_grid(size, 60.0)

    # Direct polar_to_cartesian unit check: wide inner & narrow outer rings
    polar = np.zeros((32, 32, 3), dtype=np.float64)
    polar[16:, :] = (0.2, 0.8, 0.3)
    img_in = art.polar_to_cartesian(
        polar, 24.0, 58.0, size=size, r_view=60.0,
        data_ring_mm=(24.0, 34.0), data_ring="inner",
    )
    img_in_u8 = (np.clip(img_in, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    assert _count_rgb(img_in_u8[(r >= 24.6) & (r < 33.4)], art.DATA_RING_COLOR) > 500
    assert _count_rgb(img_in_u8[(r >= 23.8) & (r < 34.2)], art.DATA_RING_EDGE) > 20

    img_out = art.polar_to_cartesian(
        polar, 24.0, 57.95, size=size, r_view=60.0,
        data_ring_mm=(57.95, 58.0), meta_ring_mm=(24.0, 24.002), data_ring="outer",
    )
    img_out_u8 = (np.clip(img_out, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    assert _count_rgb(img_out_u8[(r >= 57.8) & (r < 59.2)], art.DATA_RING_EDGE) > 20
    assert _count_rgb(img_out_u8[(r >= 23.0) & (r < 24.2)], art.DATA_RING_EDGE) > 20

    # End-to-end cmd_verify image generation check with mocked Rust accumulator
    media = geometry.MEDIA["bd-r"]
    geo = _nominal_geo()
    pal = art.patterns_for(art.DEFAULT_K)
    cal = preview.fast_calibrate_palette(pal, art.DEFAULT_K, geo["cb_nm"], phase=dict(mode="free", block_jitter=1.0, block_group=4))

    big_dir = tmp_path / "big_verify"
    big_dir.mkdir()
    with open(big_dir / "payload.bin", "wb") as f:
        f.truncate(3 * 1024 ** 3)

    for ring in ("inner", "outer"):
        plan = udf.plan_hybrid_layout(
            geo, media["lba0_psn"], media["clusters"],
            data_paths=[str(big_dir)], data_ring=ring,
        )
        out_iso = tmp_path / f"verify_{ring}.iso"
        # Write valid tiny UDF image only up to minimal structure by mocking udf.verify_udf_image
        job = dict(
            geometry=geo,
            lba0_psn=media["lba0_psn"],
            first_cluster=plan["art_first_cluster"],
            clusters=plan["art_clusters"],
            palette=pal,
            phase=dict(mode="free", block_jitter=1.0, block_group=4),
            map=dict(
                path=str(out_iso) + ".map", kind="cartesian", w=16, h=16,
                r_in_mm=plan["art_r_in_mm"], r_out_mm=plan["art_r_out_mm"],
                r_fit_mm=plan["art_r_out_mm"], mirror=False, rotate_turns=0.0,
            ),
            out=str(out_iso),
        )
        meta = dict(
            K=art.DEFAULT_K,
            light="planck:6500",
            calibration=cal,
            hybrid=udf.public_plan_summary(plan),
        )
        with open(str(out_iso) + ".job.json", "w", encoding="utf-8") as f:
            json.dump(job, f)
        with open(str(out_iso) + ".meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f)
        tgt_polar = np.full((32, 64, 3), (0.15, 0.75, 0.25), dtype=np.float32)
        np.save(str(out_iso) + ".target.npy", tgt_polar)

        def fake_verify(j, variants_every=0, acc=None, dump=None, quiet=False, _plan=plan):
            acc_path, nr, nt, r_in_v, r_out_v = acc
            rr = r_in_v + (np.arange(nr) + 0.5) / nr * (r_out_v - r_in_v)
            in_art = (rr >= _plan["art_r_in_mm"]) & (rr < _plan["art_r_out_mm"])
            a_arr = np.zeros((nr, nt, len(pal), 2), dtype=np.float32)
            n_arr = np.zeros((nr, nt, len(pal)), dtype=np.float32)
            a_arr[in_art, :, 1, 0] = cal[1]["amp_all"] * 10.0
            n_arr[in_art, :, 1] = 10.0
            with open(acc_path, "wb") as af:
                af.write(a_arr.tobytes())
                af.write(n_arr.tobytes())
            return dict(
                clusters=j["clusters"], chain_breaks=0, rds_min=-10, rds_max=10,
                patterns=[], variant_clusters=0, variant_diff_bits=[], designed_bits_checked=0,
            )

        monkeypatch.setattr(runner, "verify", fake_verify)
        monkeypatch.setattr(
            udf, "verify_udf_image",
            lambda _p, _plan=plan: dict(
                volume_label="RAYINK", file_count=1, dir_count=1,
                data_bytes=_plan["data_bytes"], total_sectors=_plan["total_clusters"] * 32,
            ),
        )

        cli.main(["verify", "--job", str(out_iso) + ".job.json", "--size", str(size)])

        data_interior = (r >= plan["data_r_in_mm"] + 0.8) & (r < plan["data_r_out_mm"] - 0.8)
        data_rim = (r >= plan["data_r_in_mm"] - 0.4) & (r < plan["data_r_out_mm"] + 0.4)
        for ext in (".preview.png", ".target.png"):
            rendered = np.asarray(Image.open(str(out_iso) + ext))
            assert _count_rgb(rendered[data_interior], art.DATA_RING_COLOR) > 100, (ring, ext)
            assert _count_rgb(rendered[data_rim], art.DATA_RING_EDGE) > 10, (ring, ext)
