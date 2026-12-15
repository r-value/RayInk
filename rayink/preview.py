"""Fast pre-generation disc layout diagnostics and visual previews.

Provides geometry/cluster/size estimation, dark-arc radius checks, a fast
analytic palette approximation, coordinate-exact Cartesian disc sampling
(matching `core/src/geom.rs::MixMap::choose`), gamut clipping inspection,
physical overlay guides, and fixed viewing-angle tangential dispersion previews.
"""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import art, geometry, optics, udf
from .ref.bdconst import CLUSTER_USER_BYTES, RUB_CBS, WOBBLE_CBS

# Disc canvas palette (linear/sRGB display tones for non-artwork regions)
BG_OUTER = (0.10, 0.10, 0.12)
BG_DISC = (0.20, 0.21, 0.24)
BG_DATA = (0.25, 0.32, 0.42)
BG_HOLE = (0.05, 0.05, 0.06)

# Benchmark reference throughput from README (16-thread Zen 3 CPU)
REF_CLUSTERS_PER_SEC = 119.2


def dark_arc_radii(geo, r_in_mm, r_out_mm):
    """Radii (mm) inside [r_in_mm, r_out_mm] where circumference = k * RUB length.

    At these radii uncontrollable LDC parity frames align into faint dark arcs.
    """
    rub_mm = RUB_CBS * float(geo["cb_nm"]) * 1e-6
    arcs = []
    k = 1
    while True:
        r_mm = k * rub_mm / (2.0 * np.pi)
        if r_mm > r_out_mm + 1e-9:
            break
        if r_mm >= r_in_mm - 1e-9:
            arcs.append(dict(k=k, r_mm=float(r_mm)))
        k += 1
    return arcs


def dark_arc_zones(geo, r_in_mm, r_out_mm, int_half_mm=1.25, half_half_mm=0.55):
    """Exclusion zones `[r_lo, r_hi]` (mm) around integer (`kc`) and half-integer (`(k+0.5)c`)
    cluster-parity resonances overlapping `[r_in_mm, r_out_mm]`."""
    rub_mm = RUB_CBS * float(geo["cb_nm"]) * 1e-6
    r_1c = rub_mm / (2.0 * np.pi)
    zones = []
    m = 2
    while True:
        k = 0.5 * m
        is_int = (m % 2) == 0
        half = float(int_half_mm if is_int else half_half_mm)
        r_mm = k * r_1c
        r_lo = r_mm - half
        r_hi = r_mm + half
        if r_lo > r_out_mm + 1e-9:
            break
        if r_hi >= r_in_mm - 1e-9:
            zones.append(dict(
                k=float(k),
                kind="int" if is_int else "half",
                label=("%dc" % (m // 2)) if is_int else ("%.1fc" % k),
                r_mm=float(r_mm),
                r_lo=float(r_lo),
                r_hi=float(r_hi),
            ))
        m += 1
    return zones


def plan_layout(
    geo,
    lba0_psn,
    user_clusters,
    r_in=0.0,
    r_out=0.0,
    clusters=0,
    media="bd-r",
    color_blocks=0,
    cell_um=50.0,
    nt=4096,
    stripe_tracks=0,
    img_size=None,
    r_fit=None,
    source_kind="image",
    hybrid_plan=None,
    bytes_per_px=4.0,
    sub_blocks=1,
):
    """Compute effective disc layout, storage/runtime estimates, and pitfall warnings."""
    sp = geometry.Spiral(geo)
    off = geometry.zone_offset(lba0_psn)
    r_first = float(sp.radius_of_cluster(off))
    r_last = float(sp.radius_of_cluster(off + user_clusters))

    warnings = []
    if hybrid_plan is not None:
        r_in_eff = float(hybrid_plan["art_r_in_mm"])
        r_out_eff = float(hybrid_plan["art_r_out_mm"])
        first_cluster = int(hybrid_plan["art_first_cluster"])
        clusters_eff = int(hybrid_plan["art_clusters"])
        total_clusters = int(hybrid_plan["total_clusters"])
        r_written = float(sp.radius_of_cluster(off + total_clusters))
        warnings.extend(hybrid_plan.get("warnings", []))
    else:
        r_in_eff = max(float(r_in), r_first) if r_in else r_first
        r_out_eff = min(float(r_out), r_last) if r_out else r_last
        first_cluster = 0
        if r_in and float(r_in) < r_first - 1e-6:
            warnings.append("--r-in %.3f mm is inside LBA 0 (%.3f mm); clamped to %.3f mm" % (r_in, r_first, r_in_eff))
        if r_out and float(r_out) > r_last + 1e-6:
            warnings.append("--r-out %.3f mm exceeds user area (%.3f mm); clamped to %.3f mm" % (r_out, r_last, r_out_eff))
        clusters_eff = min(
            int(clusters) if clusters else art.clusters_for_radius(geo, r_out_eff, lba0_psn, user_clusters),
            int(user_clusters),
        )
        total_clusters = clusters_eff
        r_written = float(sp.radius_of_cluster(off + clusters_eff))
        if r_written < r_out_eff - 0.05:
            warnings.append(
                "clusters=%d stops at r=%.3f mm before --r-out %.3f mm; outer annulus will stay unwritten"
                % (clusters_eff, r_written, r_out_eff)
            )

    if r_out_eff <= r_in_eff:
        raise ValueError(
            "effective outer radius %.3f mm must be larger than inner radius %.3f mm" % (r_out_eff, r_in_eff)
        )

    if source_kind == "radial-testcard" and (r_out_eff - r_in_eff) < art.RADIAL_MIN_W - 1e-9:
        raise ValueError(
            "radial test card needs at least %.1f mm radial extent (R/G/B 1 mm, "
            "grey 10 mm, colour 10 mm); got %.2f mm -- increase --r-out"
            % (art.RADIAL_MIN_W, r_out_eff - r_in_eff)
        )

    gib = total_clusters * CLUSTER_USER_BYTES / (2 ** 30)
    est_minutes_16t = clusters_eff / REF_CLUSTERS_PER_SEC / 60.0
    dark_arcs = dark_arc_radii(geo, r_in_eff, r_out_eff)

    info = dict(
        media=media,
        lba0_psn=int(lba0_psn),
        user_clusters=int(user_clusters),
        r0_mm=float(geo["r0_mm"]),
        r_first_mm=r_first,
        r_last_mm=r_last,
        r_in_mm=r_in_eff,
        r_out_mm=r_out_eff,
        r_written_mm=r_written,
        first_cluster=first_cluster,
        clusters=int(clusters_eff),
        total_clusters=int(total_clusters),
        gib=float(gib),
        est_minutes_16t=float(est_minutes_16t),
        dark_arcs=dark_arcs,
        source_kind=source_kind,
        stripe_tracks=int(stripe_tracks),
        color_blocks=int(color_blocks),
        sub_blocks=int(sub_blocks),
        warnings=warnings,
    )
    if hybrid_plan is not None:
        info["hybrid"] = {k: v for k, v in hybrid_plan.items() if not k.startswith("_")}

    if source_kind == "image" and img_size is not None:
        src_w, src_h = int(img_size[0]), int(img_size[1])
        r_fit_eff = float(r_fit or r_out_eff)
        mw, mh = src_w, src_h
        if cell_um and float(cell_um) > 0:
            max_short = int(round(2.0 * r_fit_eff * 1000.0 / float(cell_um)))
            short = min(mw, mh)
            if max_short > 0 and short > max_short:
                scale = max_short / float(short)
                mw = max(2, int(round(mw * scale)))
                mh = max(2, int(round(mh * scale)))
        eff_um = 2.0 * r_fit_eff * 1000.0 / max(min(mw, mh), 1)
        map_mib = mw * mh * float(bytes_per_px) / (2 ** 20)
        if color_blocks > 0:
            sub_div = max(1, int(sub_blocks))
            cell_len_um = color_blocks * WOBBLE_CBS * float(geo["cb_nm"]) * 1e-3 / sub_div
            dither_cells = max(int(np.ceil(2.0 * np.pi * r_out_eff * 1000.0 / cell_len_um)), 4096)
            if eff_um > cell_len_um * 1.2:
                if sub_div > 1:
                    warnings.append(
                        "image resolution (%.1f um/px) is coarser than --color-blocks=%d --sub-blocks=%d cell (%.2f um)"
                        % (eff_um, color_blocks, sub_div, cell_len_um)
                    )
                else:
                    warnings.append(
                        "image resolution (%.1f um/px) is coarser than --color-blocks=%d cell (%.1f um)"
                        % (eff_um, color_blocks, cell_len_um)
                    )
        else:
            dither_cells = max(int(nt), 4096)
        if eff_um > 100.0:
            warnings.append("effective image resolution is coarse (%.1f um/px); consider a higher-res image" % eff_um)
        if r_fit_eff < r_out_eff - 0.1:
            warnings.append(
                "r_fit (%.2f mm) < r_out (%.2f mm): outer corners/annulus outside image borders fall back to dark"
                % (r_fit_eff, r_out_eff)
            )
        info.update(
            r_fit_mm=r_fit_eff,
            src_size=(src_w, src_h),
            map_size=(mw, mh),
            eff_um=float(eff_um),
            map_mib=float(map_mib),
            dither_cells=int(dither_cells),
        )
    return info


def fast_calibrate_palette(palette, K, cb_nm, light="planck:6500", phase=None):
    """Analytic approximation of `art.calibrate_palette` (no Rust binary needed).

    Captures phase-diversity spectral broadening (`block_jitter` / `block_group`)
    and broadband parity-frame haze for sub-millisecond previewing.
    """
    phase = phase or {}
    block_jitter = float(phase.get("block_jitter", 0.0))
    block_group = max(1, int(phase.get("block_group", 1)))
    amp_designed = 0.594 if block_jitter > 0.0 else 0.598
    amp_all = amp_designed * art.DESIGNED_FRACTION

    f = np.linspace(0.02, 0.45, 2048)
    n_prim = len(palette) - 1
    prim_lines = []
    for pat in palette[:n_prim]:
        if block_jitter > 0.0:
            l_cell = WOBBLE_CBS * block_group
            p_line = np.sinc((f - 1.0 / pat["period_cb"]) * l_cell) ** 2
            p_line = p_line / max(float(p_line.sum()), 1e-30) * (2.0 * amp_all ** 2)
            xyz_line = optics.pattern_xyz(f, p_line, K, cb_nm, light)
        else:
            xyz_line = optics.line_xyz(pat["period_cb"], amp_all, K, cb_nm, light)
        prim_lines.append(xyz_line)

    # DC-free 17PP broadband parity haze rises roughly as f^2 at low spatial frequencies
    haze_dir = optics.pattern_xyz(f, f ** 2, K, cb_nm, light)
    if n_prim == 1:
        y_white = float(prim_lines[0][1])
        target_contrast = 72.0 if block_jitter <= 0.0 else (60.0 if block_group <= 1 else 65.0)
    else:
        tmp_mixer = optics.Mixer(np.asarray(prim_lines, dtype=np.float64), dark_xyz=np.zeros(3), light=light)
        w_white = tmp_mixer.fractions(np.array([1.0, 1.0, 1.0]))[:3]
        y_white = float((w_white @ tmp_mixer.P)[1])
        target_contrast = 35.0 if block_jitter <= 0.0 else (30.0 if block_group <= 2 else 31.5)
    dark_xyz = haze_dir * (y_white / max(float(haze_dir[1]) * (target_contrast - 1.0), 1e-18))

    out = []
    two_over_pi = 2.0 / np.pi
    for i, pat in enumerate(palette):
        lam = float(K * cb_nm * pat["period_cb"])
        xyz = (dark_xyz if pat.get("plain") else prim_lines[i] + dark_xyz)
        out.append(
            dict(
                name=pat["name"],
                period_cb=float(pat["period_cb"]),
                wavelength_nm=lam,
                amp_designed=amp_designed,
                amp_all=amp_all,
                eff_vs_binary_bound=amp_designed / two_over_pi,
                variant_diff_bits=0,
                bits_checked=0,
                nonrobust=0,
                xyz=[float(x) for x in xyz],
                approx=True,
            )
        )
    return out


def disc_canvas_grid(size, view_mm=60.0):
    """Return `(x, y, r, az)` on a `(size, size)` disc view (`az` in turns 0..1)."""
    yy, xx = np.mgrid[0:size, 0:size]
    x = (xx + 0.5 - size * 0.5) / (size * 0.5) * float(view_mm)
    y = (yy + 0.5 - size * 0.5) / (size * 0.5) * float(view_mm)
    r = np.hypot(x, y)
    az = (np.arctan2(y, x) / (2.0 * np.pi)) % 1.0
    return x, y, r, az


def _resize_like_cartesian_job(img, r_fit, cell_um, binary=False, mono=False):
    if binary:
        im = img if img.mode in ("1", "L") else img.convert("L")
    elif mono:
        if img.mode in ("1", "L"):
            im = img
        elif img.mode == "LA":
            im = img.getchannel("L")
        else:
            im = img if img.mode == "RGB" else img.convert("RGB")
    else:
        im = img if img.mode == "RGB" else img.convert("RGB")
    w, h = im.size
    if cell_um and float(cell_um) > 0:
        max_short = int(round(2.0 * float(r_fit) * 1000.0 / float(cell_um)))
        short = min(w, h)
        if max_short > 0 and short > max_short:
            scale = max_short / float(short)
            w = max(2, int(round(w * scale)))
            h = max(2, int(round(h * scale)))
            if im.mode == "1" and not binary:
                im = im.convert("L")
            resamp = Image.Resampling.NEAREST if im.mode == "1" else Image.Resampling.LANCZOS
            im = im.resize((w, h), resamp)
    return im


def sample_disc_cartesian(img, size, r_in, r_out, r_fit=None, mirror=False, rotate_turns=0.0, cell_um=50.0, view_mm=60.0,
                          mono=False, binary=False, binary_method="threshold", threshold=128, invert=False):
    """Sample `img` onto a `(size, size)` disc grid using exact `geom.rs::MixMap::choose` coords.

    Returns `(rgb, active_mask, covered_mask)` where `active_mask = (r >= r_in) & (r < r_out)`
    and `covered_mask` additionally requires falling inside the image domain.
    """
    r_fit_eff = float(r_fit or r_out)
    im = _resize_like_cartesian_job(img, r_fit_eff, cell_um, binary=binary, mono=mono)
    w, h = im.size

    _x, _y, r, az = disc_canvas_grid(size, view_mm)
    active = (r >= r_in) & (r < r_out)
    rgb = np.zeros((size, size, 3), dtype=np.float64)
    covered = np.zeros((size, size), dtype=bool)
    if w == 0 or h == 0 or r_fit_eff <= 0.0 or not active.any():
        return rgb, active, covered

    scale = min(w, h) * 0.5 / r_fit_eff
    ang = 2.0 * np.pi * (az[active] + float(rotate_turns))
    sx = r[active] * np.cos(ang) * (-1.0 if mirror else 1.0)
    sy = r[active] * np.sin(ang)

    vals = np.zeros((active.sum(), 3), dtype=np.float64)
    if binary:
        px_i = np.floor(w * 0.5 + sx * scale).astype(np.int64)
        py_i = np.floor(h * 0.5 + sy * scale).astype(np.int64)
        inside = (px_i >= 0) & (py_i >= 0) & (px_i < w) & (py_i < h)
        if inside.any():
            if im.mode == "1":
                raw = np.frombuffer(im.tobytes(), dtype=np.uint8)
                b = art._sample_1bit_bytes(raw, (w + 7) // 8, py_i[inside], px_i[inside]).astype(bool)
            elif binary_method == "floyd-steinberg":
                im_1 = im.convert("1", dither=Image.Dither.FLOYDSTEINBERG)
                raw = np.frombuffer(im_1.tobytes(), dtype=np.uint8)
                b = art._sample_1bit_bytes(raw, (w + 7) // 8, py_i[inside], px_i[inside]).astype(bool)
            elif binary_method in ("threshold", "otsu"):
                arr_u8 = np.asarray(im, dtype=np.uint8)
                if binary_method == "otsu":
                    hist = np.zeros(256, dtype=np.int64)
                    for y0 in range(0, h, 256):
                        hist += np.bincount(arr_u8[y0:min(y0 + 256, h)].ravel(), minlength=256)
                    thr = art._otsu_from_hist(hist)
                else:
                    thr = int(threshold)
                b = arr_u8[py_i[inside], px_i[inside]] >= thr
            else:
                raise ValueError("unknown binary method: %s" % binary_method)
            if invert:
                b = ~b
            vals[inside] = b.astype(np.float64)[:, None]
    else:
        px = w * 0.5 + sx * scale - 0.5
        py = h * 0.5 + sy * scale - 0.5
        if w < 2 or h < 2:
            inside = (px >= -0.5) & (py >= -0.5) & (px < w - 0.5) & (py < h - 0.5)
            if inside.any():
                if im.mode == "1":
                    raw = np.frombuffer(im.tobytes(), dtype=np.uint8)
                    v = np.full(int(inside.sum()), float(art._sample_1bit_bytes(raw, (w + 7) // 8, 0, 0)), dtype=np.float64)
                    if mono and invert:
                        v = 1.0 - v
                    vals[inside] = v[:, None]
                elif im.mode == "L":
                    v = np.full(int(inside.sum()), float(np.asarray(im, dtype=np.uint8)[0, 0]) / 255.0, dtype=np.float64)
                    if mono and invert:
                        v = 1.0 - v
                    vals[inside] = v[:, None]
                else:
                    v = np.broadcast_to(np.asarray(im, dtype=np.uint8)[0, 0].astype(np.float64) / 255.0, (int(inside.sum()), 3)).copy()
                    if mono:
                        if invert:
                            v = 1.0 - v
                        y_lin = np.clip(optics.srgb_to_linear(v) @ optics.M_RGB2XYZ[1], 0.0, 1.0)
                        v = optics.linear_to_srgb(y_lin)[:, None]
                    vals[inside] = v
        else:
            inside = (px >= 0.0) & (py >= 0.0) & (px < w - 1) & (py < h - 1)
            if inside.any():
                pxi = px[inside]
                pyi = py[inside]
                x0 = np.floor(pxi).astype(np.int64)
                y0 = np.floor(pyi).astype(np.int64)
                fx = pxi - x0
                fy = pyi - y0
                if im.mode == "1":
                    raw = np.frombuffer(im.tobytes(), dtype=np.uint8)
                    stride = (w + 7) // 8
                    v = (
                        art._sample_1bit_bytes(raw, stride, y0, x0) * (1.0 - fx) * (1.0 - fy)
                        + art._sample_1bit_bytes(raw, stride, y0, x0 + 1) * fx * (1.0 - fy)
                        + art._sample_1bit_bytes(raw, stride, y0 + 1, x0) * (1.0 - fx) * fy
                        + art._sample_1bit_bytes(raw, stride, y0 + 1, x0 + 1) * fx * fy
                    )
                    if mono and invert:
                        v = 1.0 - v
                    vals[inside] = v[:, None]
                elif im.mode == "L":
                    arr_u8 = np.asarray(im, dtype=np.uint8)
                    v = (
                        arr_u8[y0, x0] * (1.0 - fx) * (1.0 - fy)
                        + arr_u8[y0, x0 + 1] * fx * (1.0 - fy)
                        + arr_u8[y0 + 1, x0] * (1.0 - fx) * fy
                        + arr_u8[y0 + 1, x0 + 1] * fx * fy
                    ) / 255.0
                    if mono and invert:
                        v = 1.0 - v
                    vals[inside] = v[:, None]
                else:
                    arr_u8 = np.asarray(im, dtype=np.uint8)
                    fx3 = fx[:, None]
                    fy3 = fy[:, None]
                    v = (
                        arr_u8[y0, x0] * (1.0 - fx3) * (1.0 - fy3)
                        + arr_u8[y0, x0 + 1] * fx3 * (1.0 - fy3)
                        + arr_u8[y0 + 1, x0] * (1.0 - fx3) * fy3
                        + arr_u8[y0 + 1, x0 + 1] * fx3 * fy3
                    ) / 255.0
                    if mono:
                        if invert:
                            v = 1.0 - v
                        y_lin = np.clip(optics.srgb_to_linear(v) @ optics.M_RGB2XYZ[1], 0.0, 1.0)
                        v = optics.linear_to_srgb(y_lin)[:, None]
                    vals[inside] = v
    rgb[active] = vals
    covered[active] = inside
    return rgb, active, covered


def sample_disc_testcard(kind, size, r_in, r_out, view_mm=60.0, mono=False, binary=False,
                         binary_method="threshold", threshold=128, invert=False):
    """Sample built-in `testcard` or `radial-testcard` onto a `(size, size)` disc canvas."""
    if binary:
        mono = True
    nr = min(max(int(np.ceil((r_out - r_in) / 0.05)), 256), 1024)
    nt = 1024
    if kind == "testcard":
        polar = art.testcard(nr, nt, r_in, r_out)
    elif kind == "radial-testcard":
        polar = art.testcard_radial(nr, nt, r_in, r_out)
    else:
        raise ValueError("unknown testcard kind: %s" % kind)
    _x, _y, r, az = disc_canvas_grid(size, view_mm)
    active = (r >= r_in) & (r < r_out)
    rgb = np.zeros((size, size, 3), dtype=np.float64)
    if active.any():
        ri = np.clip(((r[active] - r_in) / (r_out - r_in) * nr).astype(np.int64), 0, nr - 1)
        ti = np.clip((az[active] * nt).astype(np.int64), 0, nt - 1)
        if binary:
            y_lin = np.clip(optics.srgb_to_linear(polar) @ optics.M_RGB2XYZ[1], 0.0, 1.0)
            u8 = np.clip(np.floor(optics.linear_to_srgb(y_lin) * 255.0 + 0.5), 0, 255).astype(np.uint8)
            bits = art.binarize_image(Image.fromarray(u8, mode="L"), method=binary_method, threshold=threshold, invert=invert)
            rgb[active] = bits[ri, ti].astype(np.float64)[:, None]
        elif mono:
            src = (1.0 - polar) if invert else polar
            y_lin = np.clip(optics.srgb_to_linear(src) @ optics.M_RGB2XYZ[1], 0.0, 1.0)
            polar_g = optics.linear_to_srgb(y_lin)
            rgb[active] = polar_g[ri, ti][:, None]
        else:
            rgb[active] = polar[ri, ti]
    return rgb, active, active.copy()


def _base_disc_canvas(r, data_ring_mm=None, meta_ring_mm=None):
    """Create neutral physical disc background (hole / plastic / reserved data ring / outer frame)."""
    canvas = np.empty(r.shape + (3,), dtype=np.float64)
    canvas[:] = BG_OUTER
    canvas[(r >= 7.5) & (r <= 60.0)] = BG_DISC
    for ring_mm in (data_ring_mm, meta_ring_mm):
        if ring_mm is not None:
            r0, r1 = float(ring_mm[0]), float(ring_mm[1])
            if r1 > r0:
                canvas[(r >= r0) & (r < r1)] = BG_DATA
    canvas[r < 7.5] = BG_HOLE
    return canvas


def render_viewing_angle(frac_pts, az_turns, mixer, palette, K, cb_nm, light="planck:6500", phase=None, view_deg=0.0):
    """Simulate tangential grating dispersion at fixed viewing azimuth `view_deg`.

    First-order wavelength satisfies lambda(d) = K * Lambda * |cos(d - view_deg)|,
    producing two bright sectors around `view_deg` and `view_deg + 180` and
    a smooth blue-shift away from the sector centerlines.
    """
    phase = phase or {}
    block_jitter = float(phase.get("block_jitter", 0.0))
    block_group = max(1, int(phase.get("block_group", 1)))
    amp_all = (0.594 if block_jitter > 0.0 else 0.598) * art.DESIGNED_FRACTION

    n_prim = len(palette) - 1
    cos_grid = np.linspace(0.0, 1.0, 256)
    f = np.linspace(0.02, 0.45, 1024) if block_jitter > 0.0 else None
    raw_lut = np.zeros((256, n_prim, 3), dtype=np.float64)
    for k, pat in enumerate(palette[:n_prim]):
        if block_jitter > 0.0:
            l_cell = WOBBLE_CBS * block_group
            p_line = np.sinc((f - 1.0 / pat["period_cb"]) * l_cell) ** 2
            p_line = p_line / max(float(p_line.sum()), 1e-30) * (2.0 * amp_all ** 2)
            for i, c in enumerate(cos_grid):
                k_eff = K * c
                if k_eff <= 0.0:
                    continue
                lam_f = k_eff * cb_nm / f
                vis = (lam_f >= 380.0) & (lam_f <= 780.0)
                if vis.any():
                    raw_lut[i, k] = optics.pattern_xyz(f[vis], p_line[vis], k_eff, cb_nm, light)
        else:
            for i, c in enumerate(cos_grid):
                k_eff = K * c
                lam = k_eff * cb_nm * pat["period_cb"]
                if 380.0 <= lam <= 780.0:
                    raw_lut[i, k] = optics.line_xyz(pat["period_cb"], amp_all, k_eff, cb_nm, light)

    p_lut = np.zeros_like(raw_lut)
    for k in range(n_prim):
        ref_y = float(raw_lut[-1, k, 1])
        if ref_y > 1e-18:
            p_lut[:, k, :] = raw_lut[:, k, :] * (float(mixer.P[k, 1]) / ref_y)
        else:
            p_lut[:, k, :] = mixer.P[k][None, :] * (cos_grid[:, None] ** 2)
    dark_lut = (cos_grid[:, None] ** 2) * mixer.dark[None, :]

    cos_d = np.abs(np.cos(2.0 * np.pi * az_turns - np.deg2rad(view_deg)))
    pos = np.clip(cos_d, 0.0, 1.0) * 255.0
    i0 = np.minimum(pos.astype(np.int32), 254)
    t = pos - i0
    p_px = p_lut[i0] * (1.0 - t[:, None, None]) + p_lut[i0 + 1] * t[:, None, None]
    d_px = dark_lut[i0] * (1.0 - t[:, None]) + dark_lut[i0 + 1] * t[:, None]

    a_chr = frac_pts[:, :n_prim] ** mixer.gamma
    xyz = np.einsum("nk,nkc->nc", a_chr, p_px - d_px[:, None, :]) + d_px
    if getattr(mixer, "is_mono", False):
        ref_rgb = (mixer.P[0] @ np.linalg.inv(mixer.A).T) @ optics.M_XYZ2RGB.T
        scale_disp = 1.0 / max(float(ref_rgb.max()), 1e-18)
        lin = (xyz @ np.linalg.inv(mixer.A).T) @ optics.M_XYZ2RGB.T * scale_disp
    else:
        lin = (xyz @ np.linalg.inv(mixer.A).T) @ optics.M_XYZ2RGB.T / mixer.scale
    return optics.linear_to_srgb(lin)


def evaluate_disc(
    target_rgb,
    active_mask,
    covered_mask,
    mixer,
    palette,
    K,
    cb_nm,
    light="planck:6500",
    phase=None,
    view_deg=0.0,
    view_mm=60.0,
    data_ring_mm=None,
    meta_ring_mm=None,
):
    """Render target/predict/gamut/viewing-angle panels and collect diagnostic metrics."""
    size = target_rgb.shape[0]
    _x, _y, r, az = disc_canvas_grid(size, view_mm)

    target_img = _base_disc_canvas(r, data_ring_mm=data_ring_mm, meta_ring_mm=meta_ring_mm)
    predict_img = _base_disc_canvas(r, data_ring_mm=data_ring_mm, meta_ring_mm=meta_ring_mm)
    gamut_img = _base_disc_canvas(r, data_ring_mm=data_ring_mm, meta_ring_mm=meta_ring_mm)
    view_img = _base_disc_canvas(r, data_ring_mm=data_ring_mm, meta_ring_mm=meta_ring_mm)

    is_mono = getattr(mixer, "is_mono", False)
    n_active = int(active_mask.sum())
    if n_active == 0:
        stats = dict(
            active_pixels=0,
            uncovered_pct=0.0,
            out_of_gamut_pct=0.0,
            max_gamut_clip_srgb=0.0,
            mean_abs_err_srgb=0.0,
            p95_abs_err_srgb=0.0,
            mean_area_fractions=[0.0, 1.0] if is_mono else [0.0, 0.0, 0.0, 1.0],
        )
        return dict(target=target_img, predict=predict_img, gamut=gamut_img, view=view_img, stats=stats)

    pts = target_rgb[active_mask]
    cov_pts = covered_mask[active_mask]
    lin_pts = optics.srgb_to_linear(pts)
    frac_pts = mixer.fractions(pts)

    if is_mono:
        oog_pts = np.zeros(len(pts), dtype=bool)
        pred_pts = mixer.render(frac_pts[..., :1])
        clip_err = np.zeros(len(pts), dtype=np.float64)
        luma = (0.2126 * lin_pts[:, 0] + 0.7152 * lin_pts[:, 1] + 0.0722 * lin_pts[:, 2])[:, None]
        diag_pts = optics.linear_to_srgb(np.repeat(luma * 0.85, 3, axis=-1))
        diag_pts[~cov_pts] = np.array([0.55, 0.38, 0.10])
    else:
        raw_a = mixer._raw(lin_pts) * mixer.scale
        oog_pts = cov_pts & ((raw_a.min(axis=-1) < -1e-4) | (raw_a.sum(axis=-1) > 1.0 + 1e-4))
        pred_pts = mixer.render(frac_pts[..., :3])
        # Unclipped ideal display prediction (with the same dark haze) to isolate gamut-clipping delta
        unclipped_xyz = raw_a @ (mixer.P - mixer.dark) + mixer.dark
        unclipped_lin = (unclipped_xyz @ np.linalg.inv(mixer.A).T) @ optics.M_XYZ2RGB.T / mixer.scale
        unclipped_pts = optics.linear_to_srgb(unclipped_lin)
        clip_err = np.abs(pred_pts - unclipped_pts).max(axis=-1)

        # Gamut & coverage diagnostic: dim in-gamut context, blend OOG smoothly by clipping severity, uncovered in amber
        luma = (0.2126 * lin_pts[:, 0] + 0.7152 * lin_pts[:, 1] + 0.0722 * lin_pts[:, 2])[:, None]
        diag_pts = optics.linear_to_srgb(np.repeat(luma * 0.35, 3, axis=-1))
        if oog_pts.any():
            sev = np.clip(clip_err[oog_pts] / 0.15, 0.0, 1.0)[:, None]
            magenta = np.array([[1.0, 0.15, 0.55]])
            diag_pts[oog_pts] = diag_pts[oog_pts] * (1.0 - sev) + magenta * sev
        diag_pts[~cov_pts] = np.array([0.55, 0.38, 0.10])

    err = np.abs(pred_pts - pts)
    target_img[active_mask] = pts
    predict_img[active_mask] = pred_pts
    gamut_img[active_mask] = diag_pts

    view_pts = render_viewing_angle(frac_pts, az[active_mask], mixer, palette, K, cb_nm, light, phase, view_deg)
    view_img[active_mask] = view_pts

    cov_denom = max(int(cov_pts.sum()), 1)
    stats = dict(
        active_pixels=n_active,
        uncovered_pct=float((~cov_pts).sum() / n_active * 100.0),
        out_of_gamut_pct=float(oog_pts.sum() / cov_denom * 100.0),
        max_gamut_clip_srgb=float(clip_err[oog_pts].max()) if oog_pts.any() else 0.0,
        mean_abs_err_srgb=float(err.mean()),
        p95_abs_err_srgb=float(np.percentile(err, 95)),
        mean_area_fractions=[float(x) for x in frac_pts.mean(axis=0)],
    )
    return dict(target=target_img, predict=predict_img, gamut=gamut_img, view=view_img, stats=stats)


def _load_font(px):
    try:
        return ImageFont.load_default(size=px)
    except TypeError:
        return ImageFont.load_default()


def _draw_dashed_circle(draw, cx, cy, rad_px, colour, width=1, dash_deg=5.0, gap_deg=4.0):
    if rad_px <= 1.0:
        return
    step = dash_deg + gap_deg
    ang = 0.0
    box = [cx - rad_px, cy - rad_px, cx + rad_px, cy + rad_px]
    while ang < 360.0:
        draw.arc(box, start=ang, end=min(ang + dash_deg, 360.0), fill=colour, width=width)
        ang += step


def draw_overlays(rgb, layout_info, view_mm=60.0):
    """Draw physical disc circles, LBA 0 / artwork bounds, integer-cluster dark arcs, and azimuth ticks."""
    size = rgb.shape[0]
    im = Image.fromarray((np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))
    draw = ImageDraw.Draw(im)
    c = size * 0.5
    px_per_mm = size * 0.5 / float(view_mm)
    font = _load_font(max(11, size // 70))

    # Centre hole (7.5 mm) and physical disc outer rim (60 mm)
    for r_mm, col in ((7.5, (145, 145, 155)), (60.0, (130, 130, 145))):
        rp = r_mm * px_per_mm
        draw.ellipse([c - rp, c - rp, c + rp, c + rp], outline=col, width=1)

    # User-area bounds (LBA 0 and end of user area)
    for r_mm, label in ((layout_info["r_first_mm"], "LBA0"), (layout_info["r_last_mm"], "END")):
        rp = r_mm * px_per_mm
        _draw_dashed_circle(draw, c, c, rp, (90, 210, 235), width=1, dash_deg=6.0, gap_deg=4.0)
        draw.text(
            (c + rp * 0.707 + 3, c - rp * 0.707 - 12),
            "%s %.1f" % (label, r_mm),
            fill=(90, 210, 235),
            font=font,
            stroke_width=2,
            stroke_fill=(15, 16, 20),
        )

    # Active artwork inner/outer bounds if distinct from user area
    if abs(layout_info["r_in_mm"] - layout_info["r_first_mm"]) > 0.05:
        rp = layout_info["r_in_mm"] * px_per_mm
        draw.ellipse([c - rp, c - rp, c + rp, c + rp], outline=(110, 255, 140), width=1)
    if abs(layout_info["r_out_mm"] - layout_info["r_last_mm"]) > 0.05:
        rp = layout_info["r_out_mm"] * px_per_mm
        draw.ellipse([c - rp, c - rp, c + rp, c + rp], outline=(110, 255, 140), width=1)

    # Reserved real-data ring overlay (hybrid data + artwork discs)
    hyb = layout_info.get("hybrid")
    if hyb is not None and hyb["data_r_out_mm"] > hyb["data_r_in_mm"]:
        for r_mm in (hyb["data_r_in_mm"], hyb["data_r_out_mm"]):
            rp = r_mm * px_per_mm
            draw.ellipse([c - rp, c - rp, c + rp, c + rp], outline=(110, 185, 255), width=2)
        r_mid = 0.5 * (hyb["data_r_in_mm"] + hyb["data_r_out_mm"]) * px_per_mm
        lbl = "DATA %s" % udf.format_size(hyb["data_bytes"])
        draw.text(
            (c, c + r_mid),
            lbl,
            fill=(165, 215, 255),
            font=font,
            anchor="mm",
            stroke_width=2,
            stroke_fill=(15, 16, 20),
        )

    # Integer-cluster parity dark arcs (3c, 4c, 5c...)
    for arc in layout_info.get("dark_arcs", []):
        rp = arc["r_mm"] * px_per_mm
        _draw_dashed_circle(draw, c, c, rp, (245, 200, 75), width=1, dash_deg=3.0, gap_deg=5.0)
        draw.text(
            (c - rp * 0.707 + 3, c - rp * 0.707 - 12),
            "%dc %.2f" % (arc["k"], arc["r_mm"]),
            fill=(245, 200, 75),
            font=font,
            stroke_width=2,
            stroke_fill=(15, 16, 20),
        )

    # Cardinal azimuth ticks & labels (0=R, 90=G, 180=B, 270=W); labels sit in the unused
    # inner plastic ring (r = 15.5 mm) so they never clip at the canvas edge or cover artwork.
    r_tick0 = min(layout_info["r_out_mm"] + 0.4, 59.4) * px_per_mm
    r_tick1 = min(layout_info["r_out_mm"] + 2.2, 59.8) * px_per_mm
    r_in_tick0 = 20.5 * px_per_mm
    r_in_tick1 = min(layout_info["r_in_mm"] - 0.5, 23.2) * px_per_mm
    r_lbl = 15.5 * px_per_mm
    spokes = (
        (0.0, (240, 80, 80), "0\u00b0"),
        (90.0, (80, 220, 100), "90\u00b0"),
        (180.0, (90, 130, 255), "180\u00b0"),
        (270.0, (235, 235, 235), "270\u00b0"),
    )
    for deg, col, txt in spokes:
        rad = math.radians(deg)
        ca, sa = math.cos(rad), math.sin(rad)
        draw.line([c + r_tick0 * ca, c + r_tick0 * sa, c + r_tick1 * ca, c + r_tick1 * sa], fill=col, width=2)
        if r_in_tick1 > r_in_tick0:
            draw.line([c + r_in_tick0 * ca, c + r_in_tick0 * sa, c + r_in_tick1 * ca, c + r_in_tick1 * sa], fill=col, width=2)
        draw.text(
            (c + r_lbl * ca, c + r_lbl * sa),
            txt,
            fill=col,
            font=font,
            anchor="mm",
            stroke_width=2,
            stroke_fill=(15, 16, 20),
        )

    return np.asarray(im, dtype=np.float64) / 255.0


def make_contact_sheet(panels, titles, subtitle=""):
    """Arrange 4 `(H, W, 3)` float RGB panels into a 2x2 annotated contact sheet."""
    assert len(panels) == 4 and len(titles) == 4
    h, w = panels[0].shape[:2]
    pad = max(12, w // 48)
    hdr = max(28, h // 18)
    ftr = max(30, h // 16) if subtitle else pad
    sheet_w = 2 * w + 3 * pad
    sheet_h = 2 * (h + hdr) + 3 * pad + ftr
    im = Image.new("RGB", (sheet_w, sheet_h), (24, 25, 29))
    draw = ImageDraw.Draw(im)
    tfont = _load_font(max(13, hdr // 2))
    sfont = _load_font(max(12, ftr // 2 - 1))

    positions = [(0, 0), (1, 0), (0, 1), (1, 1)]
    for (col, row), arr, title in zip(positions, panels, titles):
        x0 = pad + col * (w + pad)
        y0 = pad + row * (h + hdr + pad)
        draw.text((x0 + 4, y0 + (hdr - 16) // 2), title, fill=(230, 234, 240), font=tfont)
        tile = Image.fromarray((np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))
        im.paste(tile, (x0, y0 + hdr))

    if subtitle:
        draw.text((pad + 4, sheet_h - ftr + 4), subtitle, fill=(175, 182, 195), font=sfont)

    return np.asarray(im, dtype=np.float64) / 255.0
