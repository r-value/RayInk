"""Colour-profile fitting: exact recovery from exact data (RGB and mono), and from a synthetic photograph."""
import os

import numpy as np

from rayink_dev import profile


def _synthetic_rgb_plan():
    bands = []
    r = 26.0
    mark_step = 0.05
    # 4 pure patches
    for i, name in enumerate(("pure R", "pure G", "pure B", "dark")):
        bands.append(dict(
            section="P", name=name, r_in_mm=r, r_out_mm=r + 1.0,
            content=["pattern", i], mark=i + 1, mark_step=mark_step,
        ))
        r += 1.0
    # 6 pairwise 50/50 mixtures + 1 white-ish mixture
    mixtures = [
        [0.5, 0.5, 0.0, 0.0],
        [0.5, 0.0, 0.5, 0.0],
        [0.0, 0.5, 0.5, 0.0],
        [0.5, 0.0, 0.0, 0.5],
        [0.0, 0.5, 0.0, 0.5],
        [0.0, 0.0, 0.5, 0.5],
        [0.25, 0.25, 0.25, 0.25],
    ]
    for j, f in enumerate(mixtures):
        bands.append(dict(
            section="D", name=f"mix {j}", r_in_mm=r, r_out_mm=r + 0.8,
            content=["area", f], mark=5 + j, mark_step=mark_step,
        ))
        r += 0.8
    return bands


def _synthetic_mono_plan():
    bands = []
    r = 26.0
    for i, name in enumerate(("pure L555", "dark")):
        bands.append(dict(section="P", name=name, r_in_mm=r, r_out_mm=r + 1.0, content=["pattern", i]))
        r += 1.0
    for pct in (25, 50, 75):
        f = [pct / 100.0, 1.0 - pct / 100.0]
        bands.append(dict(section="D", name=f"L555 {pct}%", r_in_mm=r, r_out_mm=r + 0.8, content=["area", f]))
        r += 0.8
    return bands


def _mark_azimuth(code, step):
    return (code * step) % 1.0


def test_fit_recovers_exact_rgb_and_mono_primaries():
    P0 = np.array([
        [0.36, 0.19, 0.02],
        [0.12, 0.40, 0.04],
        [0.13, 0.04, 0.68],
        [0.007, 0.007, 0.011],
    ])
    plan = _synthetic_rgb_plan()
    names, areas = profile.areas_of(plan)
    assert len(names) == 11 and areas.shape == (11, 4)
    assert np.allclose(areas.sum(axis=1), 1.0)
    xyz = areas @ P0
    P, err = profile.fit_primaries(xyz, areas)
    assert np.allclose(P, P0, rtol=1e-9, atol=1e-9)
    assert np.abs(err).max() < 1e-9
    rep = profile.reports(names, areas, xyz, P)
    assert rep["fit"]["max_duv"] < 1e-9

    # 2-pattern monochrome fit
    M0 = np.array([[0.30, 0.45, 0.05], [0.006, 0.008, 0.007]])
    mplan = _synthetic_mono_plan()
    mnames, mareas = profile.areas_of(mplan)
    assert len(mnames) == 5 and mareas.shape == (5, 2)
    mxyz = mareas @ M0
    M, merr = profile.fit_primaries(mxyz, mareas)
    assert M.shape == (2, 3) and np.allclose(M, M0, atol=1e-9) and np.abs(merr).max() < 1e-9


def test_sampler_and_fit_on_a_synthetic_photo():
    """Paint the chart with synthetic ProPhoto colours plus dark notches,
    then check that sampler + fit recover the primaries within 1/255 quantisation."""
    from PIL import Image

    P0 = np.array([
        [0.36, 0.19, 0.02],
        [0.12, 0.40, 0.04],
        [0.13, 0.04, 0.68],
        [0.007, 0.007, 0.011],
    ])
    plan = _synthetic_rgb_plan()
    size, centre, mm_per_px = 1600, (800, 800), 0.05
    yy, xx = np.mgrid[0:size, 0:size]
    r = np.hypot(xx - centre[0], yy - centre[1]) * mm_per_px
    az = (np.arctan2(yy - centre[1], xx - centre[0]) / (2 * np.pi)) % 1.0
    img = np.full((size, size, 3), 0.05)
    names, areas = profile.areas_of(plan, sections=None)
    by_name = dict(zip(names, areas))
    for b in plan:
        rgb = by_name[b["name"]] @ P0 @ np.linalg.inv(profile.PROPHOTO_XYZ).T
        sel = (r >= b["r_in_mm"]) & (r <= b["r_out_mm"])
        img[sel] = rgb
        if b.get("mark") is not None:
            m = _mark_azimuth(b["mark"], b["mark_step"])
            notch = np.abs((az - m + 0.5) % 1.0 - 0.5) <= 2.0 / 360
            img[sel & notch] = 0.0
    s = 0.98 / img.max()
    img = np.clip(img * s, 0, 1)
    P0 = P0 * s
    os.makedirs("out/tmp", exist_ok=True)
    path = "out/tmp/test_profile_photo.png"
    Image.fromarray((img * 255 + 0.5).astype(np.uint8)).save(path)
    try:
        photo = profile.load_photo(path, space="prophoto")
        names, rgb, counts, _clipped = profile.sample_bands(photo, centre, mm_per_px, plan)
        assert all(c > 100 for c in counts)
        xyz = profile.xyz_of(rgb, space="prophoto")
        fit_names, areas = profile.areas_of(plan)
        idx = {n: i for i, n in enumerate(names)}
        sel = [idx[n] for n in fit_names]
        P, _err = profile.fit_primaries(xyz[sel], areas)
        assert np.allclose(P / P[1].max(), P0 / P0[1].max(), atol=0.02), (P, P0)
        rep = profile.reports(fit_names, areas, xyz[sel], P)
        assert rep["fit"]["max_duv"] < 0.01, rep["fit"]
    finally:
        if os.path.exists(path):
            os.unlink(path)
