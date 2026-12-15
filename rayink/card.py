"""Ring test card (second version): every band is a full circle, so nothing depends on how well
the disc geometry is known -- except the five "index" rings, whose only purpose is to show it.

The card answers, on a real disc, the questions the simulation cannot:

  A  primaries and mixtures in the recommended mode (phase diversity along the track)
  B  tone reproduction: grey steps and saturation ramps
  C  the diversity ladder: one colour written with coarser and coarser phase cells
     -> where does grain (speckle of a point-like light source) become visible?
  D  deterministic modes: they are only clean if the drive chooses the DC bits of the parity
     frames exactly as assumed, so each band assumes another drive model
     -> a band that looks perfectly even identifies the drive
  I  index rings: four spokes at the same model azimuth in each of five rings
     -> spokes that line up along a radius confirm the geometry, a rotation measures the twist

Every band is generated as its own job (own phase model, own assumed drive) into one image.
At a band boundary the first cluster starts from a channel state the generator did not predict;
it re-locks within that cluster, at worst with the opposite polarity for the whole band, which is
invisible.  `<out>.card.json` records the layout, the jobs and the verification of every band.
"""
import json
import os

import numpy as np

from . import art, geometry, preview, runner
from .ref.bdconst import CHANNEL_BIT_NM, DATA_ZONE_FIRST_PSN, DATA_ZONE_R0_MM, TRACK_PITCH_NM, WOBBLE_CBS

DIV = dict(mode="free", block_jitter=1.0, block_group=4)          # the default since 2026-11-22
MONO_DIV = dict(mode="free", block_jitter=1.0, block_group=art.DEFAULT_MONO_BLOCK_GROUP)
DET = dict(mode="track", chirp=0.008)                             # deterministic radial diffuser


def _drive(crit="end", ph=0, tie=0, link="continuous"):
    return dict(strategy=dict(criterion=crit, placeholder=ph, tie=tie), link=link)


def default_bands():
    """[(section, name, width in mm, content, phase model, assumed drive)]

    content: ("pattern", palette index) | ("srgb", (r, g, b)) | ("area", (r, g, b, k)) | ("index",)"""
    b = [("I", "index 1", 0.6, ("index",), DIV, {})]
    for nm, c in (("R", 0), ("G", 1), ("B", 2), ("dark", 3)):
        b.append(("A", "pure " + nm, 1.0, ("pattern", c), DIV, {}))
    for nm, c in (("white", (1, 1, 1)), ("cyan", (0, 1, 1)), ("magenta", (1, 0, 1)), ("yellow", (1, 1, 0))):
        b.append(("A", nm, 1.0, ("srgb", c), DIV, {}))
    b.append(("I", "index 2", 0.6, ("index",), DIV, {}))
    for i in range(8):
        v = (i + 1) / 8
        b.append(("B", "grey %d/8" % (i + 1), 0.5, ("srgb", (v, v, v)), DIV, {}))
    for nm, c in (("red", (1, 0, 0)), ("green", (0, 1, 0)), ("blue", (0, 0, 1))):
        for i in range(4):
            s = (i + 1) / 4
            b.append(("B", "%s saturation %d/4" % (nm, i + 1), 1 / 3, ("srgb", tuple(1 - s + s * x for x in c)), DIV, {}))
    b.append(("I", "index 3", 0.6, ("index",), DIV, {}))
    for nm, ph in (("random phase per track on aligned zones (first card)", dict(zone_um=50.0, track_jitter=1.0)),
                   ("random phase per frame, 144 um", dict(mode="free", frame_jitter=1.0)),
                   ("random phase per 8 DC blocks, 41 um", dict(mode="free", block_jitter=1.0, block_group=8)),
                   ("random phase per 4 DC blocks, 21 um", dict(mode="free", block_jitter=1.0, block_group=4)),
                   ("random phase per 2 DC blocks, 10 um", dict(mode="free", block_jitter=1.0, block_group=2)),
                   ("random phase per DC block, 5 um", dict(mode="free", block_jitter=1.0, block_group=1))):
        b.append(("C", "G, " + nm, 0.7, ("pattern", 1), ph, {}))
    for nm, dr in (("block-end |RDS|, tie -> 0, continuous", _drive()),
                   ("block-end |RDS|, tie -> 1", _drive(tie=1)),
                   ("block-end |RDS|, placeholder 1", _drive(ph=1)),
                   ("|RDS| before the next DC bit", _drive("pre")),
                   ("peak |RDS|", _drive("peak")),
                   ("sum of squares", _drive("sumsq")),
                   ("block-end |RDS|, reset at every RUB", _drive(link="reset")),
                   ("sum of squares, reset at every RUB", _drive("sumsq", link="reset"))):
        b.append(("D", "G deterministic, drive: " + nm, 0.5, ("pattern", 1), DET, dr))
    b.append(("D", "G free-running, no diversity", 0.5, ("pattern", 1), dict(mode="free"), {}))
    b.append(("D", "G aligned zones", 0.5, ("pattern", 1), dict(zone_um=50.0), {}))
    b.append(("I", "index 4", 0.6, ("index",), DIV, {}))
    b.append(("I", "index 5", 0.0, ("index",), DIV, {}))            # width 0: takes what is left (at least 1 mm)
    return b


# ---- pure-red card: the phase-cell ladder ------------------------------------------------
# One variable only: how often the grating phase is re-randomised along the track
# (`block_group`).  Long cells keep the red saturated but speckle under a small light source,
# short cells are smooth but pale.  The bands are pure R620, 2 mm wide, two runs at two radii.
RED_LEVELS = ((0, None), (1, 1), (2, 2), (3, 3), (4, 4), (5, 6), (6, 8))     # (notch code, block_group)
RED_NAMES = {0: "no phase diversity (free-running)",
             1: "one phase per DC block, 5.1 um",
             2: "one per 2 DC blocks, 10.3 um",
             3: "one per 3 DC blocks, 15.4 um",
             4: "one per 4 DC blocks, 20.6 um",
             5: "one per 6 DC blocks, 30.9 um",
             6: "one per 8 DC blocks, 41.1 um"}
RED_WIDTH_MM = 2.0
RED_RUNS = 2

# ---- colour-calibration chart -----------------------------------------------------------
# One burn that measures several things at once (`docs/cal_card.md`):
#   P   the four primaries, from which the fit gets P_i              (1 mm, repeated at P2)
#   D   density steps per primary, to check that area mixing is linear
#   N   a neutral ramp spaced in L* (the ColorChecker's own neutral steps), for white balance
#   M   the three mixtures plus white, to cross-check the inverse
#   C   the 18 chromatic patches of an X-Rite ColorChecker, requested as sRGB: a standard
#       reference set (skin tones included) that also tests the whole mixer end to end
# The P/D/N/M patches carry a dark notch with their running number; the ColorChecker row does not
# (its colours identify it) and the outer repeat of the primaries does not either (it is the same
# content at another radius, there to expose camera vignetting).
CAL_MARK_STEP = 1.0 / 24               # 15 degrees: 24 codes, one notch per patch
DARK_Y_FRAC = 1 / 31.5                 # white:dark of the current default (docs/palette.txt)


def _neutral_frac(L):
    """(R, G, B, dark) area fractions of a neutral of lightness L* on this disc"""
    y = ((L + 16) / 116) ** 3
    a = float(np.clip((y - DARK_Y_FRAC) / (1 - DARK_Y_FRAC), 0.0, 1.0))
    return (a / 3, a / 3, a / 3, 1 - a)


# X-Rite ColorChecker Classic, rows 1-3 (sRGB 8-bit, BabelColor averages): the memory colours
# (skin, sky, foliage, flower) that decide whether a picture "looks right", plus primaries and
# secondaries.  The neutral row is covered by section N.
CAL_CC = (("dark skin", (115, 82, 68)), ("light skin", (194, 150, 130)), ("blue sky", (98, 122, 157)),
          ("foliage", (87, 108, 67)), ("blue flower", (133, 128, 177)), ("bluish green", (103, 189, 170)),
          ("orange", (214, 126, 44)), ("purplish blue", (80, 91, 166)), ("moderate red", (193, 90, 99)),
          ("purple", (94, 60, 108)), ("yellow green", (157, 188, 64)), ("orange yellow", (224, 163, 46)),
          ("blue", (56, 61, 150)), ("green", (70, 148, 73)), ("red", (175, 54, 60)), ("yellow", (231, 199, 31)),
          ("magenta", (187, 86, 149)), ("cyan", (8, 133, 161)))


def _cal_patches():
    p = []
    for i, nm in enumerate(("R", "G", "B", "dark (fog)")):
        p.append(("P", "pure " + nm, 0.8, ("pattern", i)))
    for i, nm in enumerate(("R", "G", "B")):
        for pct in (25, 50, 75):
            f = [0.0, 0.0, 0.0, 1 - pct / 100]
            f[i] = pct / 100
            p.append(("D", "%s %d %%, dark %d %%" % (nm, pct, 100 - pct), 0.5, ("area", tuple(f))))
    for L in (96, 81, 66, 51, 36):
        p.append(("N", "neutral L* %d" % L, 0.5, ("area", _neutral_frac(L))))
    for nm, f in (("cyan (G+B)", (0, 0.5, 0.5, 0)), ("magenta (R+B)", (0.5, 0, 0.5, 0)),
                  ("yellow (R+G)", (0.5, 0.5, 0, 0)), ("white (R=G=B)", (1 / 3, 1 / 3, 1 / 3, 0))):
        p.append(("M", nm, 0.5, ("area", f)))
    for nm, rgb in CAL_CC:
        p.append(("C", "ColorChecker " + nm, 0.6, ("srgb", rgb)))
    for i, nm in enumerate(("R", "G", "B", "dark (fog)")):
        p.append(("P2", "pure %s, outer repeat" % nm, 0.8, ("pattern", i)))
    return tuple(p)


CAL_PATCHES = _cal_patches()

INDEX_SPOKES = ((0.0, (255, 0, 0, 0)), (0.25, (0, 255, 0, 0)), (0.5, (0, 0, 255, 0)), (0.75, (85, 85, 85, 0)))
INDEX_HALF_WIDTH = 1.5 / 360          # turns
INDEX_NT = 1440

# band code written into the band itself: one dark notch at azimuth code * 45 degrees, so that a
# photograph says which band it is without counting rings.  One notch per band, never two, so
# neighbouring bands can never merge into a bar; the notches of neighbouring bands are 45 deg apart.
MARK_STEP_TURNS = 0.125
MARK_HALF_WIDTH = 2.0 / 360           # 4 degrees wide
MARK_CELLS = 12


def red_bands(K=art.DEFAULT_K, wavelengths=art.DEFAULT_WAVELENGTHS, runs=RED_RUNS, width_mm=RED_WIDTH_MM):
    """[(section, name, width, content, phase, drive, mark)] of the pure-red card.

    Every content band is `width_mm` of pure R620 at one `block_group`, and repeats the same
    ladder `runs` times at other radii (run A, B, ...) so that a reading at one radius can be
    checked at another.  `mark` is the band code the band writes into itself as a dark notch."""
    red = int(round(wavelengths[0]))
    b = [("I", "index 1", 0.6, ("index",), DIV, {}, None)]
    for run in range(runs):
        for code, group in RED_LEVELS:
            phase = dict(mode="free") if group is None else dict(mode="free", block_jitter=1.0, block_group=group)
            b.append(("L", "R%d, %s, run %s" % (red, RED_NAMES[code], "ABC"[run]), width_mm,
                      ("pattern", 0), phase, {}, code))
        b.append(("I", "index %d" % (run + 2), 0.6, ("index",), DIV, {}, None))
    return b


def _srgb01(c):
    """sRGB content as 0..1, whether it was given in 0..1 or as 8-bit values"""
    c = np.asarray(c, dtype=np.float64)
    return c / 255.0 if c.max() > 1.0 else c


def _weights(frac):
    """uint8 mixture weights summing to exactly 255 for area fractions (R, G, B, dark)"""
    w = np.floor(255 * np.asarray(frac, dtype=np.float64) + 0.5).astype(np.int64)
    w[:3] = np.clip(w[:3], 0, 255)
    w[3] = 255 - w[:3].sum()
    while w[3] < 0:                                        # rounding may overshoot by one count
        i = int(np.argmax(w[:3]))
        w[i] -= 1
        w[3] += 1
    return w.astype(np.uint8)


def mark_azimuth(code, step=MARK_STEP_TURNS):
    """azimuth (turns) of the dark notch that identifies a band"""
    return code * step


def _mark_map(code, base=(255, 0, 0, 0), nt=INDEX_NT, step=MARK_STEP_TURNS):
    """Mixture weights of one band: `base` everywhere except one solid dark notch at
    `mark_azimuth(code, step)`.  Nothing is dithered, so the notch is a clean dark sector and
    the rest of the band is exactly the requested mixture."""
    base = np.asarray(base, dtype=np.uint8)
    w = np.zeros((1, nt, base.size), dtype=np.uint8)
    w[...] = base
    az = (np.arange(nt) + 0.5) / nt
    d = np.abs((az - mark_azimuth(code, step) + 0.5) % 1.0 - 0.5)
    sel = d <= MARK_HALF_WIDTH
    w[0, sel] = 0
    w[0, sel, base.size - 1] = 255
    return w


def mark_text(code, step=MARK_STEP_TURNS):
    """azimuth of the dark notch of a band code, for the layout table"""
    return "-" if code is None else "%d°" % round(mark_azimuth(code, step) * 360)


def cal_bands():
    """[(section, name, width, content, phase, drive, mark, mark step)] of the colour-calibration
    chart.  Sections P/D/N/M are ("area", fractions) or ("pattern", i) with exact, known area
    fractions; section C is ("srgb", colour), the ColorChecker chromatic patches requested through
    the current palette.  `docs/cal_card.md` lists what every section is for."""
    b = [("I", "index 1", 0.6, ("index",), DIV, {}, None, CAL_MARK_STEP)]
    code, seen, rings = 0, set(), 1
    for sec, name, width, content in CAL_PATCHES:
        if sec not in seen:
            seen.add(sec)
            if sec in ("M", "P2"):                # separate the fit patches, the standard set and the repeat
                rings += 1
                b.append(("I", "index %d" % rings, 0.6, ("index",), DIV, {}, None, CAL_MARK_STEP))
        if sec in ("P", "D", "N", "M"):           # these carry their running number as a dark notch
            code += 1
            b.append((sec, name, width, content, DIV, {}, code, CAL_MARK_STEP))
        else:
            b.append((sec, name, width, content, DIV, {}, None, CAL_MARK_STEP))
    return b


def cal_bands_mono(K=art.DEFAULT_K, wavelength=art.DEFAULT_MONO_WAVELENGTH,
                   dark_period=art.DEFAULT_DARK_PERIOD, cb_nm=CHANNEL_BIT_NM):
    """[(section, name, width, content, phase, drive, mark, mark step)] of the 2-pattern
    monochrome calibration chart: pure bright/dark, 25/50/75% density steps, and outer repeat."""
    bright_nm = "L%d" % round(wavelength)
    b = [("I", "index 1", 0.6, ("index",), MONO_DIV, {}, None, CAL_MARK_STEP)]
    code = 0
    for name, pat_idx in ((bright_nm, 0), ("dark (fog)", 1)):
        code += 1
        b.append(("P", "pure " + name, 0.8, ("pattern", pat_idx), MONO_DIV, {}, code, CAL_MARK_STEP))
    for pct in (25, 50, 75):
        code += 1
        f = (pct / 100.0, 1.0 - pct / 100.0)
        b.append(("D", "%s %d %%, dark %d %%" % (bright_nm, pct, 100 - pct), 0.5,
                  ("area", f), MONO_DIV, {}, code, CAL_MARK_STEP))
    b.append(("I", "index 2", 0.6, ("index",), MONO_DIV, {}, None, CAL_MARK_STEP))
    for name, pat_idx in ((bright_nm, 0), ("dark (fog)", 1)):
        b.append(("P2", "pure %s, outer repeat" % name, 0.8, ("pattern", pat_idx), MONO_DIV, {}, None, CAL_MARK_STEP))
    return b


def _index_map(n_pat=4):
    """dark ring with four spokes: R/G/B/W for 4-pattern, or bright spokes (0 deg wider) for 2-pattern mono"""
    if n_pat == 2:
        w = np.zeros((1, INDEX_NT, 2), dtype=np.uint8)
        w[..., 1] = 255
        az = (np.arange(INDEX_NT) + 0.5) / INDEX_NT
        for a0, half_w in ((0.0, 2.5 / 360), (0.25, 1.2 / 360), (0.5, 1.2 / 360), (0.75, 1.2 / 360)):
            d = np.abs((az - a0 + 0.5) % 1.0 - 0.5)
            w[0, d <= half_w] = (255, 0)
        return w
    w = np.zeros((1, INDEX_NT, 4), dtype=np.uint8)
    w[..., 3] = 255
    az = (np.arange(INDEX_NT) + 0.5) / INDEX_NT
    for a0, weights in INDEX_SPOKES:
        d = np.abs((az - a0 + 0.5) % 1.0 - 0.5)
        w[0, d <= INDEX_HALF_WIDTH] = weights
    return w


# ---- monochrome resolution test card ----------------------------------------------------
_FONT_5X7 = {
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("00110", "01000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
}


def _render_text(mask, text, r0, c0, scale_r, scale_c, val=True):
    """Stamp crisp 5x7 bitmap text onto 2D bool array `mask`."""
    sr = max(1, int(round(scale_r)))
    sc = max(1, int(round(scale_c)))
    nr, nt = mask.shape
    cur_c = int(round(c0))
    for ch in text.upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for gy, row_s in enumerate(glyph):
            y0 = int(round(r0)) + gy * sr
            y1 = min(nr, y0 + sr)
            if y1 <= 0 or y0 >= nr:
                continue
            y0c = max(0, y0)
            for gx, bit_c in enumerate(row_s):
                if bit_c == "1":
                    x0 = cur_c + gx * sc
                    x1 = min(nt, x0 + sc)
                    if x1 > 0 and x0 < nt:
                        mask[y0c:y1, max(0, x0):x1] = val
        cur_c += 6 * sc


def _stamp_label_um(mask, text, cx_um, cy_um, max_w_um, max_h_um, row_px_um, col_px_um, val=True):
    """Stamp centered 5x7 text sized in physical um with uniform square-dot aspect ratio."""
    w_units = max(1, len(text) * 6 - 1)
    h_units = 7
    dot_um = min(max_w_um / w_units, max_h_um / h_units)
    sr = max(1, int(round(dot_um / max(row_px_um, 1e-9))))
    sc = max(1, int(round(dot_um / max(col_px_um, 1e-9))))
    r0 = int(round(cy_um / max(row_px_um, 1e-9) - 0.5 * h_units * sr))
    c0 = int(round(cx_um / max(col_px_um, 1e-9) - 0.5 * w_units * sc))
    _render_text(mask, text, r0, c0, sr, sc, val=val)


def _mono_res_target(kind, r_in_mm, r_out_mm, geo, repeat=12):
    """Build polar map `(data_bytes, map_kind, nr, nt, repeat)` for a Section B/C mono band."""
    from PIL import Image

    r_mid = 0.5 * (r_in_mm + r_out_mm)
    dr_um = max((r_out_mm - r_in_mm) * 1000.0, 1.0)
    sector_arc_um = 2.0 * np.pi * r_mid * 1000.0 / max(1, repeat)
    pitch_um = float(geometry.Spiral(geo).pitch(r_mid)) * 1000.0
    dc_um = WOBBLE_CBS * float(geo["cb_nm"]) * 1e-3

    if kind == "mono-wedge":
        steps = np.floor(np.arange(16) / 15.0 * 255.0 + 0.5).astype(np.uint8)
        w = np.stack([steps, 255 - steps], axis=-1)[None, :, :]
        return w.tobytes(), "polar", 1, 16, repeat

    if kind == "mono-ramp-r2":
        nt = 256
        x = (np.arange(nt) + 0.5) / nt
        t = np.clip((x - 0.1) / 0.8, 0.0, 1.0)
        u8 = np.floor(t * 255.0 + 0.5).astype(np.uint8)
        w = np.stack([u8, 255 - u8], axis=-1)[None, :, :]
        return w.tobytes(), "polar", 1, nt, repeat

    if kind == "mono-ramp-fs":
        cell_um = max(1, WOBBLE_CBS) * float(geo["cb_nm"]) * 1e-3
        nr = int(np.clip(round(dr_um / cell_um), 8, 512))
        nt = int(np.clip(np.ceil(sector_arc_um / cell_um), 128, 8192))
        x = (np.arange(nt) + 0.5) / nt
        t = np.clip((x - 0.1) / 0.8, 0.0, 1.0)
        ramp = np.repeat((t * 255.0 + 0.5).astype(np.uint8)[None, :], nr, axis=0)
        bits = np.asarray(Image.fromarray(ramp, mode="L").convert("1", dither=Image.Dither.FLOYDSTEINBERG), dtype=bool)
        return art.pack_bits(bits), "polar-bit", nr, nt, repeat

    if kind == "mono-rings":
        nr = max(16, int(round(dr_um / pitch_um)))
        half_periods = (40.0, 20.0, 10.0, 5.0, 2.5, 1.28, 0.64)
        n_grp = len(half_periods)
        r_um = (np.arange(nr) + 0.5) / nr * dr_um
        bits = np.zeros((nr, 1), dtype=bool)
        grp_w = dr_um / n_grp
        pad = grp_w * 0.12
        for i, hp in enumerate(half_periods):
            y0 = i * grp_w + pad
            y1 = (i + 1) * grp_w - pad
            sel = (r_um >= y0) & (r_um < y1)
            if sel.any():
                bits[sel, 0] = (np.floor((r_um[sel] - y0) / hp).astype(np.int64) % 2) == 0
        return art.pack_bits(bits), "polar-bit", nr, 1, 1

    if kind in ("mono-angle-bars", "mono-angle-checker"):
        nr = int(np.clip(round(dr_um / pitch_um), 32, 16384))
        nt = int(np.clip(np.ceil(sector_arc_um / (0.125 * dc_um)), 240, 65536))
        r_um = (np.arange(nr) + 0.5) / nr * dr_um
        a_um = (np.arange(nt) + 0.5) / nt * sector_arc_um
        r_row_mm = r_out_mm - r_um * 1e-3
        r_scale_all = r_row_mm / max(r_mid, 1e-6)
        row_px_um = dr_um / nr
        col_px_um = sector_arc_um / nt
        bits = np.zeros((nr, nt), dtype=bool)

        if kind == "mono-angle-bars":
            angles_deg = tuple(range(0, 91, 5))
            m_left = sector_arc_um * 0.045
            m_right = sector_arc_um * 0.020
            col_span = (sector_arc_um - m_left - m_right) / len(angles_deg)
            r_lbl_end = 0.15 * dr_um
            for i, deg in enumerate(angles_deg):
                cx_um = m_left + (i + 0.5) * col_span
                _stamp_label_um(
                    bits, str(deg), cx_um, 0.5 * r_lbl_end,
                    0.72 * col_span, 0.72 * r_lbl_end, row_px_um, col_px_um, val=True,
                )

            rows_spec = (
                (2.0 * dc_um, "10", 200.0, 0.17, 0.49),
                (dc_um, "5", 160.0, 0.50, 0.75),
                (0.5 * dc_um, "2.5", 140.0, 0.76, 0.98),
            )
            for _hp, lbl, _len, y0_f, y1_f in rows_spec:
                _stamp_label_um(
                    bits, lbl, 0.5 * m_left, 0.5 * (y0_f + y1_f) * dr_um,
                    0.78 * m_left, min(150.0, 0.50 * (y1_f - y0_f) * dr_um), row_px_um, col_px_um, val=True,
                )

            for i, deg in enumerate(angles_deg):
                cx_um = m_left + (i + 0.5) * col_span
                col_x0 = m_left + (i + 0.06) * col_span
                col_x1 = m_left + (i + 0.94) * col_span
                theta = np.deg2rad(deg)
                cos_t = float(np.cos(theta))
                sin_t = float(np.sin(theta))
                for hp, _lbl, line_len_um, y0_f, y1_f in rows_spec:
                    slot_y0 = y0_f * dr_um
                    slot_y1 = y1_f * dr_um
                    cy_um = 0.5 * (slot_y0 + slot_y1)
                    W = 19.0 * hp
                    L = max(W, line_len_um)
                    half_x = (0.5 * (W * abs(sin_t) + L * abs(cos_t)) + col_px_um) * (r_mid / max(r_in_mm, 1e-6))
                    half_y = 0.5 * (W * abs(cos_t) + L * abs(sin_t)) + row_px_um
                    r0 = int(np.searchsorted(r_um, max(slot_y0, cy_um - half_y), side="left"))
                    r1 = int(np.searchsorted(r_um, min(slot_y1, cy_um + half_y), side="right"))
                    c0 = int(np.searchsorted(a_um, max(col_x0, cx_um - half_x), side="left"))
                    c1 = int(np.searchsorted(a_um, min(col_x1, cx_um + half_x), side="right"))
                    if r1 <= r0 or c1 <= c0:
                        continue
                    dx = (a_um[c0:c1][None, :] - cx_um) * r_scale_all[r0:r1, None]
                    dy = cy_um - r_um[r0:r1][:, None]
                    u = -dx * sin_t + dy * cos_t
                    v = dx * cos_t + dy * sin_t
                    u_pos = u + 0.5 * W
                    in_box = (u_pos >= 0.0) & (u_pos < W) & (np.abs(v) <= 0.5 * L)
                    bits[r0:r1, c0:c1] |= in_box & ((np.floor(u_pos / hp).astype(np.int64) % 2) == 0)
            return art.pack_bits(bits[::-1]), "polar-bit", nr, nt, repeat

        # kind == "mono-angle-checker"
        angles_deg = tuple(range(0, 46, 5))
        m_left = sector_arc_um * 0.045
        m_right = sector_arc_um * 0.025
        col_span = (sector_arc_um - m_left - m_right) / len(angles_deg)
        col_gap = col_span * 0.08
        r_lbl_end = 0.16 * dr_um
        for i, deg in enumerate(angles_deg):
            cx_um = m_left + (i + 0.5) * col_span
            _stamp_label_um(
                bits, str(deg), cx_um, 0.5 * r_lbl_end,
                0.72 * col_span, 0.72 * r_lbl_end, row_px_um, col_px_um, val=True,
            )

        checker_pitches = ((20.0, "20"), (2.0 * dc_um, "10"), (dc_um, "5"), (0.5 * dc_um, "2.5"))
        row_span = (0.96 - 0.18) * dr_um / len(checker_pitches)
        row_gap = row_span * 0.10
        for k, (hp, lbl) in enumerate(checker_pitches):
            ry0 = 0.18 * dr_um + k * row_span + row_gap
            ry1 = 0.18 * dr_um + (k + 1) * row_span - row_gap
            cy_um = 0.5 * (ry0 + ry1)
            _stamp_label_um(
                bits, lbl, 0.5 * m_left, cy_um,
                0.78 * m_left, min(150.0, 0.55 * (ry1 - ry0)), row_px_um, col_px_um, val=True,
            )
            r0 = int(np.searchsorted(r_um, ry0, side="left"))
            r1 = int(np.searchsorted(r_um, ry1, side="right"))
            if r1 <= r0:
                continue
            dy = cy_um - r_um[r0:r1][:, None]
            r_scale = r_scale_all[r0:r1, None]
            for i, deg in enumerate(angles_deg):
                x0 = m_left + i * col_span + col_gap
                x1 = m_left + (i + 1) * col_span - col_gap
                c0 = int(np.searchsorted(a_um, x0, side="left"))
                c1 = int(np.searchsorted(a_um, x1, side="right"))
                if c1 <= c0:
                    continue
                cx_um = 0.5 * (x0 + x1)
                dx = (a_um[c0:c1][None, :] - cx_um) * r_scale
                theta = np.deg2rad(deg)
                cos_t = float(np.cos(theta))
                sin_t = float(np.sin(theta))
                u = dx * cos_t + dy * sin_t
                v = -dx * sin_t + dy * cos_t
                bits[r0:r1, c0:c1] = ((np.floor(u / hp).astype(np.int64) + np.floor(v / hp).astype(np.int64)) % 2) == 0
        return art.pack_bits(bits[::-1]), "polar-bit", nr, nt, repeat

    pitches = (80.0, 40.0, 20.0, 2.0 * dc_um, dc_um, 0.5 * dc_um)
    labels = ("80", "40", "20", "10", "5", "2.5")

    if kind in ("mono-bars", "mono-checker"):
        if kind == "mono-bars":
            nr = int(np.clip(round(dr_um / 2.0), 32, 2048))
            nt = int(np.clip(np.ceil(sector_arc_um / (0.0625 * dc_um)), 240, 131072))
        else:
            nr = int(np.clip(round(dr_um / (2.0 * pitch_um)), 32, 8192))
            nt = int(np.clip(np.ceil(sector_arc_um / (0.125 * dc_um)), 240, 65536))
        r_um = (np.arange(nr) + 0.5) / nr * dr_um
        a_um = (np.arange(nt) + 0.5) / nt * sector_arc_um
        r_row_mm = (r_out_mm - r_um * 1e-3) if kind == "mono-bars" else (r_in_mm + r_um * 1e-3)
        bits = np.zeros((nr, nt), dtype=bool)
        m_arc = sector_arc_um * 0.08
        col_span = (sector_arc_um - 2.0 * m_arc) / len(pitches)
        col_gap = col_span * 0.10
        row_px_um = dr_um / nr
        col_px_um = sector_arc_um / nt
        for i, (hp, lbl) in enumerate(zip(pitches, labels)):
            x0 = m_arc + i * col_span + col_gap
            x1 = m_arc + (i + 1) * col_span - col_gap
            c_idx = np.nonzero((a_um >= x0) & (a_um < x1))[0]
            if c_idx.size == 0:
                continue
            cx_col = 0.5 * (x0 + x1)
            if kind == "mono-bars":
                r_lbl_end = 0.30 * dr_um
                r_bar_start = 0.36 * dr_um
                r_bar_end = 0.94 * dr_um
                # stamp crisp numeric label above the bar column
                lbl_w_chars = len(lbl) * 6 - 1
                sc = max(1, int((x1 - x0) * 0.55 / max(1, lbl_w_chars * col_px_um)))
                sr = max(1, int((r_lbl_end * 0.72) / (7 * row_px_um)))
                char_r0 = max(1, int((r_lbl_end - 7 * sr * row_px_um) * 0.5 / row_px_um))
                char_c0 = int(round((0.5 * (x0 + x1) / sector_arc_um) * nt - 0.5 * lbl_w_chars * sc))
                _render_text(bits, lbl, char_r0, char_c0, sr, sc, val=True)
                r_idx = np.nonzero((r_um >= r_bar_start) & (r_um < r_bar_end))[0]
                if r_idx.size > 0:
                    dx_phys = (a_um[c_idx][None, :] - cx_col) * (r_row_mm[r_idx, None] / max(r_mid, 1e-6))
                    bits[r_idx[:, None], c_idx[None, :]] = (
                        np.floor((dx_phys + 0.5 * (x1 - x0)) / hp).astype(np.int64) % 2
                    ) == 0
            else:
                r_idx = np.nonzero((r_um >= 0.08 * dr_um) & (r_um < 0.92 * dr_um))[0]
                if r_idx.size > 0:
                    dx_phys = (a_um[c_idx][None, :] - cx_col) * (r_row_mm[r_idx, None] / max(r_mid, 1e-6))
                    rr = np.floor((r_um[r_idx] - 0.08 * dr_um) / hp).astype(np.int64)[:, None]
                    cc = np.floor((dx_phys + 0.5 * (x1 - x0)) / hp).astype(np.int64)
                    bits[r_idx[:, None], c_idx[None, :]] = ((rr + cc) % 2) == 0
        # `bits` is drawn top-down (row 0 = top/outer), whereas polar map row 0 is `r_in` (bottom at 12 o'clock).
        return art.pack_bits(bits[::-1] if kind == "mono-bars" else bits), "polar-bit", nr, nt, repeat

    if kind == "mono-star-text":
        nr = int(np.clip(round(dr_um / (2.0 * pitch_um)), 32, 8192))
        nt = int(np.clip(np.ceil(sector_arc_um / (0.125 * dc_um)), 240, 65536))
        r_um = (np.arange(nr) + 0.5) / nr * dr_um
        a_um = (np.arange(nt) + 0.5) / nt * sector_arc_um
        r_row_mm = r_out_mm - r_um * 1e-3
        bits = np.zeros((nr, nt), dtype=bool)
        row_px_um = dr_um / nr
        col_px_um = sector_arc_um / nt

        # Left half: 36-spoke circular Siemens star in physical um coordinates
        cx_um = sector_arc_um * 0.28
        cy_um = dr_um * 0.50
        r_star = min(dr_um * 0.44, sector_arc_um * 0.20)
        half_x_s = (r_star + col_px_um) * (r_mid / max(r_in_mm, 1e-6))
        r0 = int(np.searchsorted(r_um, cy_um - r_star - row_px_um, side="left"))
        r1 = int(np.searchsorted(r_um, cy_um + r_star + row_px_um, side="right"))
        c0 = int(np.searchsorted(a_um, cx_um - half_x_s, side="left"))
        c1 = int(np.searchsorted(a_um, cx_um + half_x_s, side="right"))
        if r1 > r0 and c1 > c0:
            dy = r_um[r0:r1, None] - cy_um
            dx = (a_um[None, c0:c1] - cx_um) * (r_row_mm[r0:r1, None] / max(r_mid, 1e-6))
            rad = np.hypot(dx, dy)
            ang = (np.arctan2(dy, dx) / (2.0 * np.pi)) % 1.0
            in_star = (rad <= r_star) & (rad >= min(12.0, r_star * 0.05))
            sub = bits[r0:r1, c0:c1]
            sub[in_star] = (np.floor(ang[in_star] * 72.0).astype(np.int64) % 2) == 0

        # Right half: positive (top) and negative (bottom) microtext
        rx0 = int(round(nt * 0.52))
        rx1 = int(round(nt * 0.94))
        # Top half (positive bright text on dark)
        sr_big = max(1, int(round(0.16 * dr_um / (7 * row_px_um))))
        sc_big = max(1, int(round(sr_big * row_px_um / col_px_um)))
        sc_big = min(sc_big, max(1, int((rx1 - rx0 - 2) * 0.92 / (len("RAYINK 2.5UM") * 6))))
        sr_sm = max(1, sr_big // 2)
        sc_sm = min(max(1, sc_big // 2), max(1, int((rx1 - rx0 - 2) * 0.92 / (len("5UM 2.5UM") * 6))))
        _render_text(bits, "RAYINK 2.5UM", int(nr * 0.06), rx0, sr_big, sc_big, val=True)
        _render_text(bits, "5UM 2.5UM", int(nr * 0.30), rx0, sr_sm, sc_sm, val=True)
        # Bottom half (negative dark text on bright rectangle)
        y_neg0 = int(round(nr * 0.52))
        y_neg1 = int(round(nr * 0.96))
        if y_neg1 > y_neg0 and rx1 > rx0:
            bits[y_neg0:y_neg1, rx0:rx1] = True
            _render_text(bits, "RAYINK 2.5UM", int(nr * 0.56), rx0 + sc_big, sr_big, sc_big, val=False)
            _render_text(bits, "5UM 2.5UM", int(nr * 0.80), rx0 + sc_big, sr_sm, sc_sm, val=False)
        return art.pack_bits(bits[::-1]), "polar-bit", nr, nt, repeat

    raise ValueError("unknown mono target kind: %s" % kind)


def mono_bands(
    K=art.DEFAULT_K,
    wavelength=art.DEFAULT_MONO_WAVELENGTH,
    dark_period=art.DEFAULT_DARK_PERIOD,
    cb_nm=CHANNEL_BIT_NM,
    geo=None,
    lba0_psn=DATA_ZONE_FIRST_PSN,
    user_clusters=None,
    r_in=None,
    r_out=None,
    scale=1.0,
):
    """Build the monochrome optical + resolution test card band list.

    When `scale == 1.0` and `geo` is supplied, avoids both integer (`kc`) and half-integer
    (`(k+0.5)c`) cluster-parity dark-arc resonance zones across sensitive bands in
    Sections A, B, and C by inserting dark guard bands whenever space permits.
    """
    pal_main = art.mono_patterns_for(K, wavelength, dark_period, cb_nm)
    idx_opts = dict(palette=pal_main)
    b_opts_u8 = dict(palette=pal_main, color_blocks=1, repeat=12)
    b_opts_fs = dict(palette=pal_main, color_blocks=1, repeat=12)
    c_opts = dict(palette=pal_main, color_blocks=1, sub_blocks=23, repeat=12)

    pre_c = [
        ("I", "index 1", 0.5, ("index",), MONO_DIV, {}, None, MARK_STEP_TURNS, idx_opts),
        ("A", "L535, bg=2 (10.3 um)", 0.6, ("pattern", 0), MONO_DIV, {}, 0, MARK_STEP_TURNS,
         dict(palette=art.mono_patterns_for(K, 535.0, dark_period, cb_nm))),
        ("A", "L%d, bg=2 (10.3 um)" % round(wavelength), 0.6, ("pattern", 0), MONO_DIV, {}, 1, MARK_STEP_TURNS,
         dict(palette=pal_main)),
        ("A", "L570, bg=2 (10.3 um)", 0.6, ("pattern", 0), MONO_DIV, {}, 2, MARK_STEP_TURNS,
         dict(palette=art.mono_patterns_for(K, 570.0, dark_period, cb_nm))),
        ("A", "L%d, bg=1 (5.1 um)" % round(wavelength), 0.6, ("pattern", 0),
         dict(mode="free", block_jitter=1.0, block_group=1), {}, 3, MARK_STEP_TURNS, dict(palette=pal_main)),
        ("A", "K dark 7.0 cb (%d nm)" % round(K * 7.0 * cb_nm), 0.6, ("pattern", 1), MONO_DIV, {}, 4, MARK_STEP_TURNS,
         dict(palette=art.mono_patterns_for(K, wavelength, 7.0, cb_nm))),
        ("A", "K dark 6.0 cb (%d nm)" % round(K * 6.0 * cb_nm), 0.6, ("pattern", 1), MONO_DIV, {}, 5, MARK_STEP_TURNS,
         dict(palette=art.mono_patterns_for(K, wavelength, 6.0, cb_nm))),
        ("A", "L%d, bg=4 (20.6 um)" % round(wavelength), 0.6, ("pattern", 0),
         dict(mode="free", block_jitter=1.0, block_group=4), {}, 6, MARK_STEP_TURNS, dict(palette=pal_main)),
        ("A", "L%d, bg=off (free)" % round(wavelength), 0.6, ("pattern", 0),
         dict(mode="free"), {}, 7, MARK_STEP_TURNS, dict(palette=pal_main)),
        ("B", "16-step grey wedge (0..100%)", 0.8, ("mono-wedge",), MONO_DIV, {}, None, MARK_STEP_TURNS, b_opts_u8),
        ("B", "grey ramp: R2 dither (u8)", 0.6, ("mono-ramp-r2",), MONO_DIV, {}, None, MARK_STEP_TURNS, b_opts_u8),
        ("B", "grey ramp: Floyd-Steinberg (1-bit)", 0.6, ("mono-ramp-fs",), MONO_DIV, {}, None, MARK_STEP_TURNS, b_opts_fs),
        ("I", "index 2", 0.5, ("index",), MONO_DIV, {}, None, MARK_STEP_TURNS, idx_opts),
    ]
    sec_c = [
        ("C", "scale + tangential bars (80..2.57 um)", 1.2, ("mono-bars",), MONO_DIV, {}, None, MARK_STEP_TURNS, c_opts),
        ("C", "radial fine rings (40..0.64 um)", 1.2, ("mono-rings",), MONO_DIV, {}, None, MARK_STEP_TURNS,
         dict(palette=pal_main, color_blocks=1, repeat=1)),
        ("C", "Siemens star + pos/neg microtext", 1.4, ("mono-star-text",), MONO_DIV, {}, None, MARK_STEP_TURNS, c_opts),
        ("C", "rotated checkerboards (0..45 deg, 5 deg)", 1.4, ("mono-angle-checker",), MONO_DIV, {}, None, MARK_STEP_TURNS, c_opts),
        ("C", "angled 10-line sets (0..90 deg, 5 deg)", 1.5, ("mono-angle-bars",), MONO_DIV, {}, None, MARK_STEP_TURNS, c_opts),
    ]
    post_c = [
        ("I", "index 3", 0.5, ("index",), MONO_DIV, {}, None, MARK_STEP_TURNS, idx_opts),
    ]

    all_bands = pre_c + sec_c + post_c
    if scale >= 0.99 and geo is not None and user_clusters is not None:
        sp = geometry.Spiral(geo)
        off = geometry.zone_offset(lba0_psn)
        r_start = max(r_in or float(sp.radius_of_cluster(off)), float(sp.radius_of_cluster(off)))
        r_limit = min(r_out or float(sp.radius_of_cluster(off + user_clusters)), float(sp.radius_of_cluster(off + user_clusters)))
        zones = preview.dark_arc_zones(geo, r_start, r_limit, int_half_mm=1.25, half_half_mm=0.55)
        rem_after = [0.0] * len(all_bands)
        acc = 0.0
        for i in range(len(all_bands) - 1, -1, -1):
            rem_after[i] = acc
            acc += all_bands[i][2]

        def _is_sensitive(band):
            return band[0] in ("A", "B", "C") and band[3] != ("pattern", 1)

        out_bands = []
        r_cur = r_start
        for i, band in enumerate(all_bands):
            w = band[2]
            if _is_sensitive(band):
                while True:
                    hit = [z for z in zones if r_cur < z["r_hi"] - 1e-6 and r_cur + w > z["r_lo"] + 1e-6]
                    if not hit:
                        break
                    z = min(hit, key=lambda item: item["r_hi"])
                    guard_w = z["r_hi"] - r_cur
                    if guard_w <= 0.05 or (r_cur + guard_w + w + rem_after[i]) > r_limit + 1e-6:
                        break
                    out_bands.append((
                        "G",
                        "dark arc guard (%s)" % z["label"],
                        guard_w,
                        ("pattern", 1),
                        MONO_DIV,
                        {},
                        None,
                        MARK_STEP_TURNS,
                        dict(palette=pal_main),
                    ))
                    r_cur += guard_w
            out_bands.append(band)
            r_cur += w
        return out_bands

    return all_bands


def layout(geo, lba0_psn, user_clusters, bands=None, r_in=None, r_out=None, min_last_mm=1.0, scale=1.0):
    """Place the bands: list of dicts with radii and cluster ranges (relative to LBA 0).
    A band of width 0 (the last one) takes the radial range that is left, at least `min_last_mm`.
    `scale` multiplies all band widths (0.5: a card of half the radial extent, quicker to generate
    and burn; the last index ring then ends where the card ends, not at the end of the user area)."""
    bands = default_bands() if bands is None else bands
    sp = geometry.Spiral(geo)
    off = geometry.zone_offset(lba0_psn)
    r_first, r_last = float(sp.radius_of_cluster(off)), float(sp.radius_of_cluster(off + user_clusters))
    r = max(r_in or r_first, r_first)
    fixed = sum(w for _s, _n, w, *_ in bands) * scale
    req_last = min_last_mm * scale if (bands and bands[-1][2] <= 0) else 0.0
    r_end = min(r_out or (r_last if scale == 1.0 else r + fixed + req_last), r_last)
    if r + fixed + req_last > r_end + 1e-9:
        raise ValueError("the card needs %.2f mm, only %.2f mm available" % (fixed + req_last, r_end - r))
    out = []
    c0 = int(np.ceil(float(sp.cluster_of_radius(r)) - 1e-9)) - off
    for sec, name, width, content, phase, drive, *rest in bands:
        r1 = r + width * scale if width > 0 else r_end
        c1 = min(int(np.ceil(float(sp.cluster_of_radius(r1)) - 1e-9)) - off, user_clusters)
        band = dict(section=sec, name=name, r_in_mm=float(sp.radius_of_cluster(off + c0)),
                    r_out_mm=float(sp.radius_of_cluster(off + c1)), first_cluster=c0, clusters=c1 - c0,
                    content=list(content), phase=phase, drive=drive,
                    mark=rest[0] if len(rest) > 0 else None,
                    mark_step=rest[1] if len(rest) > 1 else MARK_STEP_TURNS)
        if len(rest) > 2 and rest[2]:
            band["opts"] = dict(rest[2])
        out.append(band)
        r, c0 = r1, c1
    return out


def build(out, geo, lba0_psn, user_clusters, K=art.DEFAULT_K, wavelengths=art.DEFAULT_WAVELENGTHS,
          dark_period=art.DEFAULT_DARK_PERIOD, light="planck:6500", lock=None, workdir="out/cal", bands=None,
          r_in=None, r_out=None, threads=0, verify=True, log=print, min_last_mm=1.0, scale=1.0, layout_only=False,
          finish_mode="auto", finish_chain=0, batch_clusters=0, palette=None, fast=False):
    """Generate the card image `out` and `<out>.card.json` (`layout_only`: plan it, write nothing)."""
    lock = lock or art.default_lock()
    palette = palette if palette is not None else art.patterns_for(K, wavelengths, dark_period, geo["cb_nm"])
    cal_geo = dict(r0_mm=DATA_ZONE_R0_MM, track_pitch_um=TRACK_PITCH_NM / 1000, cb_nm=geo["cb_nm"], theta0_turns=0.0)
    plan = layout(geo, lba0_psn, user_clusters, bands, r_in, r_out, min_last_mm, scale)
    info = dict(image=out, clusters=plan[-1]["first_cluster"] + plan[-1]["clusters"], lba0_psn=lba0_psn, geometry=geo,
                K=K, palette=palette, index_spokes_turns=[a for a, _ in INDEX_SPOKES], bands=plan)
    if layout_only:
        return info
    side = out + ".card"
    os.makedirs(side, exist_ok=True)
    with open(out, "wb") as f:                                  # dark filler in front of the card is not needed:
        f.truncate(0)                                           # bands start at LBA 0 unless r_in was given
    mixers = {}
    total = sum(b["clusters"] for b in plan)
    done = 0
    for i, b in enumerate(plan):
        tag = "%02d" % i
        kind = b["content"][0]
        opts = b.get("opts") or {}
        b_palette = opts.get("palette") or palette
        n_pat = len(b_palette)
        log("[%2d/%d] r = %.3f .. %.3f mm  %6d clusters  %s: %s" % (
            i + 1, len(plan), b["r_in_mm"], b["r_out_mm"], b["clusters"], b["section"], b["name"]))
        if b["clusters"] <= 0:
            continue
        phase = dict(zone_um=50.0, seed=i + 1, **{k: v for k, v in b["phase"].items() if k != "zone_um"})
        if fast and phase.get("block_jitter", 0.0) > 0.0 and phase.get("mode", "aligned") == "free":
            phase.setdefault("block_phi_bins", 8)
        strategy = b["drive"].get("strategy")
        map_path = os.path.join(side, tag + ".map")
        map_spec = None
        if kind in ("pattern", "area"):
            base = np.zeros(n_pat, dtype=np.uint8)
            if kind == "pattern":
                base[b["content"][1]] = 255
            else:                                               # exact, known area fractions
                base = _weights(b["content"][1]) if n_pat == 4 else art.fractions_to_weights(b["content"][1])
            if b.get("mark") is None:
                weights = base.reshape(1, 1, n_pat)
            else:                                               # the band writes its own code
                weights = _mark_map(b["mark"], base, step=b.get("mark_step", MARK_STEP_TURNS))
            b["weights"] = [int(x) for x in weights.reshape(-1, n_pat)[0]]
            weights.tofile(map_path)
            map_spec = dict(path=map_path, nr=weights.shape[0], nt=weights.shape[1], r_in_mm=0.0, r_out_mm=100.0)
        elif kind == "index":
            weights = _index_map(n_pat=n_pat)
            b["weights"] = "index"
            weights.tofile(map_path)
            map_spec = dict(path=map_path, nr=weights.shape[0], nt=weights.shape[1], r_in_mm=0.0, r_out_mm=100.0)
        elif kind.startswith("mono-"):
            repeat = int(opts.get("repeat", 12))
            data_bytes, map_kind, nr, nt, repeat_eff = _mono_res_target(
                kind, b["r_in_mm"], b["r_out_mm"], geo, repeat=repeat
            )
            with open(map_path, "wb") as mf:
                mf.write(data_bytes)
            b["weights"] = "%s(%dx%dx%d)" % (map_kind, nr, nt, repeat_eff)
            map_spec = dict(path=map_path, kind=map_kind, nr=nr, nt=nt, repeat=repeat_eff,
                            r_in_mm=b["r_in_mm"], r_out_mm=b["r_out_mm"])
        else:
            key = json.dumps([b_palette, b["phase"], strategy], sort_keys=True)
            if key not in mixers:
                cal = art.calibrate_palette(b_palette, K, cal_geo, lock, strategy, light, workdir,
                                            phase=dict(zone_um=50.0, **{k: v for k, v in b["phase"].items() if k != "zone_um"}))
                mixers[key] = art.mixer_from_calibration(cal, light)
            rgb01 = _srgb01(b["content"][1])              # the chart stores 8-bit sRGB values
            weights = art.fractions_to_weights(mixers[key].fractions(rgb01))[None, None, :]
            b["weights"] = [int(x) for x in weights.reshape(-1, n_pat)[0]]
            weights.tofile(map_path)
            map_spec = dict(path=map_path, nr=weights.shape[0], nt=weights.shape[1], r_in_mm=0.0, r_out_mm=100.0)
        job = dict(geometry=geo, lba0_psn=lba0_psn, first_cluster=b["first_cluster"], clusters=b["clusters"],
                   palette=b_palette, phase=phase, fallback=n_pat - 1, lock=lock, out=out,
                   states=os.path.join(side, tag + ".states"), map=map_spec,
                   stripe_tracks=300 if phase.get("mode", "aligned") == "aligned" else 0, threads=threads,
                   link=b["drive"].get("link", "continuous"))
        if opts.get("sub_blocks", 1) > 1:
            job["sub_blocks"] = int(opts["sub_blocks"])
        if opts.get("color_blocks"):
            job["color_blocks"] = int(opts["color_blocks"])
            if map_spec["nt"] > 1:
                sub_div = max(1, int(job.get("sub_blocks", 1)))
                cell_len_um = job["color_blocks"] * WOBBLE_CBS * float(geo["cb_nm"]) * 1e-3 / sub_div
                job["dither_cells"] = max(int(np.ceil(2.0 * np.pi * b["r_out_mm"] * 1000.0 / cell_len_um)), 4096)
        if opts.get("dither_cells"):
            job["dither_cells"] = int(opts["dither_cells"])
        if finish_mode and finish_mode != "auto":
            job["finish_mode"] = finish_mode
        if finish_chain:
            job["finish_chain"] = int(finish_chain)
        if batch_clusters:
            job["batch_clusters"] = int(batch_clusters)
        if strategy:
            job["strategy"] = strategy
        b["job"] = job
        b["gen"] = runner.generate(job, fast=fast, quiet=True)
        if verify:
            v = runner.verify(job, variants_every=max(1, b["clusters"] // 8), quiet=True)
            b["verify"] = dict(chain_breaks=v["chain_breaks"], variant_diff_bits=v["variant_diff_bits"],
                               designed_bits_checked=v["designed_bits_checked"],
                               patterns=[dict(name=p["name"], frames=p["frames"], amp_frame=p["amp_frame"],
                                              amp_coherent=p["amp_coherent"]) for p in v["patterns"] if p["frames"]])
        done += b["clusters"]
        log("        done: %d of %d clusters, %.0f clusters/s, non-robust decisions %d, bridge failures %d" % (
            done, total, b["clusters"] / max(b["gen"]["seconds"], 1e-9), b["gen"]["nonrobust_decisions"], b["gen"]["bridge_failures"]))
    with open(out + ".card.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    return info


def table(info):
    """Markdown table of the layout (radii as the generator's geometry puts them)."""
    rows = ["| # | 半径 (mm) | 宽 (mm) | 区 | 内容 | 暗标记 |", "|---|---|---|---|---|---|"]
    for i, b in enumerate(info["bands"]):
        rows.append("| %d | %.2f – %.2f | %.2f | %s | %s | %s |" % (
            i + 1, b["r_in_mm"], b["r_out_mm"], b["r_out_mm"] - b["r_in_mm"], b["section"], b["name"],
            mark_text(b.get("mark"), b.get("mark_step", MARK_STEP_TURNS))))
    return "\n".join(rows)


def _display_colour(b, palette, K, cb_nm):
    """rough screen colour of a band at the design viewing angle (for the legend only)"""
    from . import optics

    pal = (b.get("opts") or {}).get("palette") or palette

    def line(lam):                       # monochromatic light of wavelength lam -> sRGB, clipped
        if not 380 <= lam <= 700:
            return (30, 30, 34)
        rgb = optics.cmf(np.array([lam]))[0] @ optics.M_XYZ2RGB.T
        rgb = np.clip(rgb / max(rgb.max(), 1e-9), 0, 1)
        return tuple(int(255 * v ** (1 / 2.2)) for v in rgb)

    kind = b["content"][0]
    if kind == "pattern":
        return line(K * cb_nm * pal[b["content"][1]]["period_cb"])
    if kind == "area":                                   # known area fractions: blend in linear light
        cols = [line(K * cb_nm * p["period_cb"]) for p in pal[:-1]] + [(30, 30, 34)]
        lin = sum(f * (np.asarray(c, dtype=np.float64) / 255.0) ** 2.2 for f, c in zip(b["content"][1], cols))
        return tuple(int(255 * v ** (1 / 2.2)) for v in np.clip(lin, 0, 1))
    if kind == "srgb":
        return tuple(int(255 * v) for v in _srgb01(b["content"][1]))
    if kind in ("mono-wedge", "mono-ramp-r2", "mono-ramp-fs"):
        c = line(K * cb_nm * pal[0]["period_cb"])
        return tuple(int(round(0.55 * v + 0.45 * 32)) for v in c)
    if kind in ("mono-bars", "mono-rings", "mono-checker", "mono-angle-bars", "mono-angle-checker", "mono-star-text"):
        c = line(K * cb_nm * pal[0]["period_cb"])
        return tuple(int(round(0.75 * v + 0.25 * 32)) for v in c)
    return (30, 30, 34)


def legend(info, path, size=1500):
    """Picture of the card as the generator's geometry lays it out: rings in their nominal
    colours at the design angle, index spokes, and band numbers along one radius."""
    from PIL import Image, ImageDraw
    cb = info["geometry"]["cb_nm"]
    scale = size / 2 / 60.0                                   # px per mm, disc radius 60 mm
    im = Image.new("RGB", (size, size), (248, 248, 248))
    d = ImageDraw.Draw(im)
    c = size / 2

    def circle(r, fill):
        d.ellipse([c - r * scale, c - r * scale, c + r * scale, c + r * scale], fill=fill)

    circle(60.0, (205, 205, 210))
    for b in reversed(info["bands"]):
        circle(b["r_out_mm"], _display_colour(b, info["palette"], info["K"], cb))
        if b.get("mark") is not None:                         # the band's own dark notch
            ang = 2 * np.pi * mark_azimuth(b["mark"], b.get("mark_step", MARK_STEP_TURNS))
            da = 2 * np.pi * MARK_HALF_WIDTH
            quad = [(c + b["r_in_mm"] * scale * np.cos(ang + s), c + b["r_in_mm"] * scale * np.sin(ang + s))
                    for s in (-da, da)] + [(c + b["r_out_mm"] * scale * np.cos(ang + s),
                                            c + b["r_out_mm"] * scale * np.sin(ang + s)) for s in (da, -da)]
            d.polygon(quad, fill=(28, 28, 32))
    circle(info["bands"][0]["r_in_mm"], (205, 205, 210))
    circle(7.5, (248, 248, 248))
    # index spokes: azimuth increases clockwise on screen when the disc is seen from the data side
    if len(info["palette"]) == 2:
        from . import optics
        lam0 = info["K"] * cb * info["palette"][0]["period_cb"]
        rgb0 = optics.cmf(np.array([lam0]))[0] @ optics.M_XYZ2RGB.T
        rgb0 = np.clip(rgb0 / max(rgb0.max(), 1e-9), 0, 1)
        c_mono = tuple(int(255 * v ** (1 / 2.2)) for v in rgb0)
        cols = (c_mono, c_mono, c_mono, c_mono)
    else:
        cols = ((230, 40, 40), (40, 200, 60), (60, 80, 240), (240, 240, 240))
    for b in info["bands"]:
        if b["content"][0] != "index":
            continue
        for (a0, _w), col in zip(INDEX_SPOKES, cols):
            for da in np.linspace(-INDEX_HALF_WIDTH, INDEX_HALF_WIDTH, 9):
                ang = 2 * np.pi * (a0 + da)
                p0 = (c + b["r_in_mm"] * scale * np.cos(ang), c + b["r_in_mm"] * scale * np.sin(ang))
                p1 = (c + b["r_out_mm"] * scale * np.cos(ang), c + b["r_out_mm"] * scale * np.sin(ang))
                d.line([p0, p1], fill=col, width=3)
    # band numbers on a staircase to the upper left
    for i, b in enumerate(info["bands"]):
        rm = (b["r_in_mm"] + b["r_out_mm"]) / 2
        ang = np.deg2rad(200 + 55 * ((i % 6) / 5))
        x, y = c + rm * scale * np.cos(ang), c + rm * scale * np.sin(ang)
        d.text((x - 6, y - 5), str(i + 1), fill=(255, 255, 255) if sum(_display_colour(b, info["palette"], info["K"], cb)) < 380 else (0, 0, 0))
    im.save(path)
