"""Pure-Python UDF 2.01 (ECMA-167) builder and hybrid data + artwork disc planner.

Allows reserving a concentric ring (inner or outer) on a Blu-ray disc for ordinary
user files (videos, photos, BDMV folders, archives) or an existing ISO/UDF image,
while RayInk synthesizes full-color diffraction artwork in the remaining annulus.

Every RayInk artwork cluster is aligned on a 64 KiB (32-sector) cluster boundary
so its logical block address maps 1:1 to the physical sector number (PSN) solved
by the Rust/CUDA generator.
"""
from dataclasses import dataclass, field
import datetime
import hashlib
import os
import shutil
import stat
import struct
import time

from . import art, geometry
from .ref.bdconst import CLUSTER_USER_BYTES, SECTOR_USER_BYTES

SECTOR_BYTES = SECTOR_USER_BYTES                          # 2048
SECTORS_PER_CLUSTER = CLUSTER_USER_BYTES // SECTOR_BYTES  # 32
UDF_REV = 0x0201                                          # OSTA UDF 2.01
MVDS_LBA = 32                                             # Cluster 1: 16 sectors (32..47)
RVDS_LBA = 64                                             # Cluster 2: 16 sectors (64..79)
VDS_SECTORS = 16
LVID_LBA = 96                                             # Cluster 3: 2 sectors (96..97)
AVDP_LBA = 256                                            # Cluster 8: Primary Anchor VDP
PART_START_LBA = 288                                      # Cluster 9 (exact 64 KiB boundary)
MAX_SHORT_AD_BYTES = 0x3FFFF800                           # 1 GiB - 2048 B (30-bit extent len, sector-aligned)
COPY_BUF_BYTES = 4 * 1024 * 1024                          # 4 MiB streaming buffer

# ECMA-167 / UDF descriptor tags
TAG_PVD = 1
TAG_AVDP = 2
TAG_IUVD = 4
TAG_PD = 5
TAG_LVD = 6
TAG_USD = 7
TAG_TD = 8
TAG_LVID = 9
TAG_FSD = 256
TAG_FID = 257
TAG_FE = 261


# ------------------------------------------------------------------ CRC-16 ----
def _build_crc16_table():
    tbl = []
    for i in range(256):
        c = i << 8
        for _ in range(8):
            c = ((c << 1) ^ 0x1021) & 0xFFFF if (c & 0x8000) else (c << 1) & 0xFFFF
        tbl.append(c)
    return tuple(tbl)


_CRC16_TABLE = _build_crc16_table()


def crc16_itu(data):
    """ECMA-167 1/7.2.12 CRC-16-CCITT (polynomial 0x1021, init 0x0000)."""
    crc = 0
    tbl = _CRC16_TABLE
    for b in data:
        crc = ((crc << 8) & 0xFFFF) ^ tbl[((crc >> 8) ^ b) & 0xFF]
    return crc


# ------------------------------------------------------------------ UDF primitives ----
def encode_osta_cs0(text):
    """Encode string as OSTA Compressed Unicode (CS0: ID 8 for Latin-1, ID 16 for UTF-16BE)."""
    if not text:
        return b""
    try:
        raw = text.encode("latin-1")
        return b"\x08" + raw
    except UnicodeEncodeError:
        return b"\x10" + text.encode("utf-16-be")


def decode_osta_cs0(raw):
    """Decode OSTA CS0 bytes back to a Python str."""
    if not raw:
        return ""
    cid = raw[0]
    body = bytes(raw[1:])
    if cid == 8:
        return body.decode("latin-1")
    if cid == 16:
        return body.decode("utf-16-be")
    raise ValueError("unsupported OSTA CS0 compression id: %d" % cid)


def encode_dstring(text, field_len):
    """Fixed-length ECMA-167 dstring: CS0 payload + zero padding + final length byte."""
    if not text or field_len <= 1:
        return bytes(field_len)
    enc = encode_osta_cs0(text)
    max_payload = field_len - 1
    if len(enc) > max_payload:
        if enc[0] == 16:
            # Keep UTF-16BE code units aligned (1 compression byte + even payload bytes)
            max_payload = 1 + ((max_payload - 1) // 2) * 2
            enc = enc[:max_payload]
            if len(enc) >= 3 and 0xD8 <= enc[-2] <= 0xDB:
                enc = enc[:-2]
        else:
            enc = enc[:max_payload]
        if len(enc) == 1:
            enc = b""
    return enc + bytes(field_len - 1 - len(enc)) + bytes([len(enc)])


def encode_charspec():
    """64-byte OSTA Compressed Unicode charspec."""
    s = b"OSTA Compressed Unicode"
    return b"\x00" + s + bytes(63 - len(s))


def encode_regid(ident, suffix=b"", flags=0):
    """32-byte ECMA-167 EntityID / regid."""
    if isinstance(ident, str):
        ident = ident.encode("ascii")
    if len(ident) > 23:
        raise ValueError("regid identifier too long: %r" % (ident,))
    if len(suffix) > 8:
        raise ValueError("regid suffix too long: %d" % len(suffix))
    return struct.pack("<B23s8s", flags, ident.ljust(23, b"\x00"), suffix.ljust(8, b"\x00"))


def encode_timestamp(unix_ts=None):
    """12-byte ECMA-167 timestamp (UTC)."""
    dt = datetime.datetime.fromtimestamp(
        time.time() if unix_ts is None else float(unix_ts),
        tz=datetime.timezone.utc,
    )
    type_and_tz = (1 << 12) | 0  # Type 1 (local/offset), UTC+0
    centisec = dt.microsecond // 10000
    hundred_us = (dt.microsecond % 10000) // 100
    us = dt.microsecond % 100
    return struct.pack(
        "<HhBBBBBBBB",
        type_and_tz, dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second,
        centisec, hundred_us, us,
    )


def encode_extent_ad(length, loc):
    return struct.pack("<II", int(length), int(loc))


def encode_long_ad(length, block, part_ref=0, unique_id=0):
    imp_use = struct.pack("<HI", 0, int(unique_id) & 0xFFFFFFFF)
    return struct.pack("<IIH6s", int(length), int(block), int(part_ref), imp_use)


def stamp_tag(buf, tag_id, location, crc_len=None, desc_version=3, serial=1):
    """Fill the 16-byte ECMA-167 descriptor tag at the start of `buf` (bytearray)."""
    if crc_len is None:
        crc_len = len(buf) - 16
    crc = crc16_itu(memoryview(buf)[16:16 + crc_len])
    hdr = bytearray(struct.pack("<HHBBHHHI", tag_id, desc_version, 0, 0, serial, crc, crc_len, int(location)))
    hdr[4] = (sum(hdr[0:4]) + sum(hdr[5:16])) & 0xFF
    buf[0:16] = hdr
    return buf


def verify_tag(buf, expected_tag_id=None, expected_location=None, expected_version=3):
    """Validate an ECMA-167 descriptor tag checksum and CRC-16. Returns `(tag_id, loc, crc_len)`."""
    if len(buf) < 16:
        raise ValueError("descriptor shorter than 16 bytes")
    tag_id, ver, cksum, _res, _ser, crc, crc_len, loc = struct.unpack_from("<HHBBHHHI", buf, 0)
    calc_sum = (sum(buf[0:4]) + sum(buf[5:16])) & 0xFF
    if calc_sum != cksum:
        raise ValueError("UDF tag %d at %d: checksum mismatch (%d != %d)" % (tag_id, loc, calc_sum, cksum))
    if 16 + crc_len > len(buf):
        raise ValueError("UDF tag %d at %d: crc_len %d exceeds buffer %d" % (tag_id, loc, crc_len, len(buf)))
    calc_crc = crc16_itu(memoryview(buf)[16:16 + crc_len])
    if calc_crc != crc:
        raise ValueError("UDF tag %d at %d: CRC mismatch (0x%04x != 0x%04x)" % (tag_id, loc, calc_crc, crc))
    if expected_version is not None and ver != expected_version:
        raise ValueError("expected UDF descriptor version %d, got %d (tag %d at %d)" % (expected_version, ver, tag_id, loc))
    if expected_version is None and ver not in (2, 3):
        raise ValueError("unsupported UDF descriptor version %d (tag %d at %d)" % (ver, tag_id, loc))
    if expected_tag_id is not None and tag_id != expected_tag_id:
        raise ValueError("expected UDF tag %d, got %d at %d" % (expected_tag_id, tag_id, loc))
    if expected_location is not None and loc != expected_location:
        raise ValueError("expected UDF tag location %d, got %d (tag %d)" % (expected_location, loc, tag_id))
    return tag_id, loc, crc_len


# ------------------------------------------------------------------ Tree model ----
@dataclass
class Entry:
    name: str
    is_dir: bool
    src_path: str = ""
    size: int = 0
    mtime: float = 0.0
    children: list = field(default_factory=list)
    # Assigned during layout
    unique_id: int = 0
    fe_block: int = 0
    data_block: int = 0
    data_blocks: int = 0
    dir_bytes: int = 0


def _validate_udf_filename(name, path=""):
    """Encode `name` as OSTA CS0 and ensure it fits in 255 bytes (FID LengthofFileIdentifier)."""
    fid_name = encode_osta_cs0(name) if name else b""
    l_fi = len(fid_name)
    if l_fi > 255:
        where = " (%s)" % path if path else ""
        raise ValueError(
            "filename %r%s exceeds the 255-byte UDF CS0 limit "
            "(%d bytes; max 254 Latin-1 chars or 127 UTF-16 code units)" % (name, where, l_fi)
        )
    return fid_name


def validate_output_path(out_path, *, data_paths=None, base_iso=None):
    """Reject `--out` paths that would overwrite `--base-iso` or overlap `--data` inputs."""
    out_real = os.path.realpath(out_path)
    out_targets = {out_real} | {
        out_real + ext
        for ext in (".map", ".job.json", ".meta.json", ".target.npy", ".gen.json", ".states")
    }
    if base_iso:
        base_real = os.path.realpath(base_iso)
        if out_real == base_real or (
            os.path.exists(out_path) and os.path.exists(base_iso) and os.path.samefile(out_path, base_iso)
        ):
            raise ValueError("--out (%s) must not overwrite --base-iso (%s)" % (out_path, base_iso))
    if data_paths:
        for p in data_paths:
            src_real = os.path.realpath(p)
            if src_real in out_targets:
                raise ValueError("--out (%s) overlaps --data path (%s)" % (out_path, p))
            if os.path.isdir(src_real):
                try:
                    inside = os.path.commonpath([src_real, out_real]) == src_real
                except ValueError:
                    inside = False
                if inside:
                    raise ValueError("--out (%s) must not reside inside --data directory (%s)" % (out_path, p))


def scan_data_sources(paths):
    """Build a deterministic in-memory tree from user `--data` file/directory paths.

    - A single directory path populates the disc root directly with that directory's contents.
    - A single file path, or multiple paths, places each item at the disc root by basename.
    """
    if not paths:
        raise ValueError("at least one --data path is required")
    now = time.time()
    root = Entry(name="", is_dir=True, mtime=now)
    ancestors = set()

    def _check_path(path):
        if not os.path.lexists(path):
            raise FileNotFoundError("data path does not exist: %s" % path)
        if os.path.islink(path) and not os.path.exists(path):
            raise ValueError("broken symbolic link in --data: %s" % path)

    def add_dir_contents(parent, dir_path):
        names = sorted(os.listdir(dir_path))
        for nm in names:
            full = os.path.join(dir_path, nm)
            add_item(parent, full, nm)

    def add_item(parent, path, name):
        _check_path(path)
        _validate_udf_filename(name, path)
        st = os.stat(path)
        if stat.S_ISDIR(st.st_mode):
            key = (st.st_dev, st.st_ino)
            if key in ancestors:
                raise ValueError("symbolic link cycle detected in --data: %s" % path)
            node = Entry(name=name, is_dir=True, src_path=path, mtime=st.st_mtime)
            parent.children.append(node)
            ancestors.add(key)
            try:
                add_dir_contents(node, path)
            finally:
                ancestors.discard(key)
        elif stat.S_ISREG(st.st_mode):
            node = Entry(name=name, is_dir=False, src_path=path, size=int(st.st_size), mtime=st.st_mtime)
            parent.children.append(node)
        else:
            raise ValueError("unsupported file type (not a regular file or directory): %s" % path)

    norm_paths = [os.path.abspath(p) for p in paths]
    for p in norm_paths:
        _check_path(p)

    if len(norm_paths) == 1 and os.path.isdir(norm_paths[0]):
        st_root = os.stat(norm_paths[0])
        root.mtime = st_root.st_mtime
        root_key = (st_root.st_dev, st_root.st_ino)
        ancestors.add(root_key)
        try:
            add_dir_contents(root, norm_paths[0])
        finally:
            ancestors.discard(root_key)
    else:
        seen = set()
        for p in norm_paths:
            nm = os.path.basename(p.rstrip(os.sep + (os.altsep or "")))
            if not nm:
                raise ValueError("cannot derive root filename from path: %s" % p)
            if nm in seen:
                raise ValueError("duplicate root entry name %r in --data paths" % nm)
            seen.add(nm)
            add_item(root, p, nm)

    return root


def _fid_size(name):
    l_fi = len(encode_osta_cs0(name)) if name else 0
    return ((38 + l_fi + 3) // 4) * 4


def _dir_stream_size(node):
    total = _fid_size("")  # Parent entry (..)
    for ch in node.children:
        total += _fid_size(ch.name)
    return total


def _walk_tree(root):
    """Pre-order traversal returning `(dirs, files)` with parent links."""
    dirs = []
    files = []

    def visit(node, parent):
        if node.is_dir:
            dirs.append((node, parent))
            for ch in node.children:
                visit(ch, node)
        else:
            files.append((node, parent))

    visit(root, root)
    return dirs, files


def _short_ads_for_extent(byte_len, start_block):
    """Build Short Allocation Descriptors (8 bytes each) for a contiguous extent of any size."""
    if byte_len == 0:
        return b""
    out = bytearray()
    rem = int(byte_len)
    blk = int(start_block)
    while rem > 0:
        chunk = min(rem, MAX_SHORT_AD_BYTES)
        out += struct.pack("<II", chunk, blk)
        rem -= chunk
        blk += (chunk + SECTOR_BYTES - 1) // SECTOR_BYTES
    return bytes(out)


def _compute_udf_metadata_blocks(root):
    """Assign unique IDs and partition-relative block numbers to FSD + all FEs + all dir FIDs.

    Returns `(dirs, files, meta_blocks, next_unique_id)` where `meta_blocks` is the number of
    2048-byte partition blocks occupied by FSD + directory/file metadata (not file payloads).
    """
    dirs, files = _walk_tree(root)
    # Assign unique IDs: root = 0, children start at 16 per UDF 2.01 3.2.1.1
    next_uid = 16
    for node, _parent in dirs:
        if node is root:
            node.unique_id = 0
        else:
            node.unique_id = next_uid
            next_uid += 1
    for node, _parent in files:
        node.unique_id = next_uid
        next_uid += 1

    # Partition block 0 = File Set Descriptor (FSD)
    cur = 1
    # Allocate Directory FEs and their FID streams
    for node, _parent in dirs:
        node.fe_block = cur
        cur += 1
        node.dir_bytes = _dir_stream_size(node)
        node.data_block = cur
        node.data_blocks = (node.dir_bytes + SECTOR_BYTES - 1) // SECTOR_BYTES
        cur += node.data_blocks
    # Allocate File FEs (file payloads are placed later according to data_ring)
    for node, _parent in files:
        node.fe_block = cur
        cur += 1
        node.data_blocks = (node.size + SECTOR_BYTES - 1) // SECTOR_BYTES
        # Verify Short ADs fit inside a single 2048-byte File Entry
        n_ads = (node.size + MAX_SHORT_AD_BYTES - 1) // MAX_SHORT_AD_BYTES if node.size > 0 else 0
        if 176 + n_ads * 8 > SECTOR_BYTES:
            raise ValueError("file %r (%d bytes) exceeds single-FE Short AD limit" % (node.name, node.size))

    return dirs, files, cur, next_uid


def _inspect_base_iso_udf(iso_path, iso_bytes):
    """Inspect whether `iso_path` has a UDF AVDP@256 and reject VAT-based UDF images."""
    if iso_bytes < (AVDP_LBA + 1) * SECTOR_BYTES:
        return dict(is_udf=False)
    with open(iso_path, "rb") as f:
        avdp = _read_sector(f, AVDP_LBA)
        try:
            verify_tag(avdp, TAG_AVDP, AVDP_LBA, expected_version=None)
        except ValueError:
            return dict(is_udf=False)
        mvds_len, mvds_loc = struct.unpack_from("<II", avdp, 16)
        rvds_len, rvds_loc = struct.unpack_from("<II", avdp, 24)
        for seq_loc, seq_len in ((mvds_loc, mvds_len), (rvds_loc, rvds_len)):
            n_sec = seq_len // SECTOR_BYTES
            if n_sec <= 0:
                continue
            found_lvd = False
            seq_ok = True
            for k in range(n_sec):
                if (seq_loc + k + 1) * SECTOR_BYTES > iso_bytes:
                    seq_ok = False
                    break
                sec = _read_sector(f, seq_loc + k)
                try:
                    tag_id, _loc, _clen = verify_tag(sec, expected_location=seq_loc + k, expected_version=None)
                except ValueError:
                    seq_ok = False
                    break
                if tag_id == TAG_TD:
                    break
                if tag_id == TAG_LVD:
                    found_lvd = True
                    map_table_len, num_maps = struct.unpack_from("<II", sec, 264)
                    pos = 440
                    end = min(SECTOR_BYTES, 440 + map_table_len)
                    for _ in range(num_maps):
                        if pos + 2 > end:
                            break
                        pm_type = sec[pos]
                        pm_len = sec[pos + 1]
                        if pm_len < 2 or pos + pm_len > end:
                            break
                        if pm_type == 2 and pm_len >= 36:
                            ident = sec[pos + 5:pos + 28].rstrip(b"\x00")
                            if ident == b"*UDF Virtual Partition" or b"Virtual" in ident:
                                raise ValueError(
                                    "base ISO uses a UDF Virtual Allocation Table (VAT); appending artwork "
                                    "would break VAT lookup at the last sector. Rebuild as a non-VAT "
                                    "UDF 2.01 / ISO 9660 image or use --data instead."
                                )
                        pos += pm_len
            if seq_ok and found_lvd:
                break
    return dict(is_udf=True)


def _clamp_art_r_in(r_in_val, r_inner_bound, label, warnings):
    """Clamp `r_in_val` to at least `r_inner_bound` and record a warning if it overlapped."""
    if r_in_val and r_in_val < r_inner_bound - 1e-6:
        warnings.append(
            "--r-in %.3f mm overlaps %s (ends at %.3f mm); shifted artwork start to %.3f mm"
            % (r_in_val, label, r_inner_bound, r_inner_bound)
        )
    return max(r_in_val, r_inner_bound) if r_in_val else r_inner_bound


# ------------------------------------------------------------------ Layout planner ----
def plan_hybrid_layout(
    geo,
    lba0_psn,
    user_clusters,
    *,
    data_paths=None,
    base_iso=None,
    data_ring="inner",
    r_in=0.0,
    r_out=0.0,
    clusters=0,
    volume_label="RAYINK",
    out_path=None,
):
    """Plan a cluster-aligned hybrid data + artwork disc layout.

    Returns a dict with exact cluster ranges, radii, file statistics, warnings,
    and internal metadata needed by `write_udf_image` or `write_base_iso`.
    """
    if data_paths and base_iso:
        raise ValueError("cannot specify both --data and --base-iso")
    if not data_paths and not base_iso:
        raise ValueError("specify either --data or --base-iso")
    if data_ring not in ("inner", "outer"):
        raise ValueError("data_ring must be 'inner' or 'outer', got %r" % (data_ring,))
    if base_iso and data_ring != "inner":
        raise ValueError("--base-iso always starts at LBA 0 (inner ring); --data-ring outer is only for --data")
    if int(clusters) < 0:
        raise ValueError("clusters must be >= 0, got %r" % (clusters,))
    if float(r_in) < 0.0:
        raise ValueError("r_in must be >= 0, got %r" % (r_in,))
    if float(r_out) < 0.0:
        raise ValueError("r_out must be >= 0, got %r" % (r_out,))
    if out_path:
        validate_output_path(out_path, data_paths=data_paths, base_iso=base_iso)

    sp = geometry.Spiral(geo)
    off = geometry.zone_offset(lba0_psn)
    r_first = float(sp.radius_of_cluster(off))
    r_last = float(sp.radius_of_cluster(off + user_clusters))
    warnings = []
    if r_out and float(r_out) > r_last + 1e-6:
        warnings.append(
            "--r-out %.3f mm exceeds user area (%.3f mm); clamped to %.3f mm"
            % (r_out, r_last, r_last)
        )
    r_out_eff = min(float(r_out), r_last) if r_out else r_last

    if base_iso:
        iso_path = os.path.abspath(base_iso)
        if not os.path.isfile(iso_path):
            raise FileNotFoundError("base ISO does not exist: %s" % base_iso)
        iso_bytes = int(os.path.getsize(iso_path))
        if iso_bytes <= 0:
            raise ValueError("base ISO is empty: %s" % base_iso)
        iso_info = _inspect_base_iso_udf(iso_path, iso_bytes)
        is_udf_iso = iso_info["is_udf"]
        max_usable_clusters = int(user_clusters) - 1 if is_udf_iso else int(user_clusters)
        data_clusters = (iso_bytes + CLUSTER_USER_BYTES - 1) // CLUSTER_USER_BYTES
        if data_clusters >= max_usable_clusters:
            raise ValueError(
                "base ISO needs %d clusters (%.2f GiB), leaving no space in %d-cluster user area"
                % (data_clusters, iso_bytes / (2 ** 30), user_clusters)
            )
        r_data_end = float(sp.radius_of_cluster(off + data_clusters))

        # Keep art_first anchored right after base ISO so Rust fills [r_data_end, art_r_in) with UV-dark K
        art_first = data_clusters
        art_r_in = _clamp_art_r_in(float(r_in), r_data_end, "--base-iso", warnings)

        art_end = min(art.clusters_for_radius(geo, r_out_eff, lba0_psn, user_clusters), max_usable_clusters)
        if clusters:
            art_end = min(art_end, art_first + int(clusters))
        art_clusters = art_end - art_first
        art_r_out = float(sp.radius_of_cluster(off + art_end))
        if art_clusters <= 0:
            raise ValueError("no clusters left for artwork after --base-iso (data ends at cluster %d)" % data_clusters)
        if art_r_out <= art_r_in or (r_out and r_out_eff <= art_r_in):
            raise ValueError(
                "effective outer radius %.3f mm must be larger than inner radius %.3f mm"
                % (art_r_out, art_r_in)
            )

        total_clusters = art_end + 1 if is_udf_iso else art_end
        return dict(
            mode="base_iso",
            base_iso=iso_path,
            base_iso_udf=bool(is_udf_iso),
            data_ring="inner",
            volume_label="",
            file_count=1,
            dir_count=0,
            data_bytes=iso_bytes,
            meta_clusters=0,
            meta_r_in_mm=r_first,
            meta_r_out_mm=r_first,
            data_first_cluster=0,
            data_clusters=int(data_clusters),
            data_r_in_mm=r_first,
            data_r_out_mm=r_data_end,
            art_first_cluster=int(art_first),
            art_clusters=int(art_clusters),
            art_r_in_mm=art_r_in,
            art_r_out_mm=art_r_out,
            total_clusters=int(total_clusters),
            warnings=warnings,
        )

    # UDF 2.01 mode (--data)
    root = scan_data_sources(data_paths)
    dirs, files, meta_blocks, next_uid = _compute_udf_metadata_blocks(root)
    source_paths = list(dict.fromkeys(
        [os.path.abspath(p) for p in data_paths]
        + [d.src_path for d, _ in dirs if d.src_path]
        + [f.src_path for f, _ in files if f.src_path]
    ))
    if out_path:
        validate_output_path(out_path, data_paths=source_paths)

    file_count = len(files)
    dir_count = len(dirs)
    data_bytes = sum(f.size for f, _ in files)
    payload_blocks = sum(f.data_blocks for f, _ in files)

    # Reserve 1 trailing cluster at the very end for the backup AVDP (LBA N - 1)
    max_usable_clusters = int(user_clusters) - 1
    if max_usable_clusters <= 10:
        raise ValueError("user area too small (%d clusters) for a UDF disc" % user_clusters)

    meta_clusters = (PART_START_LBA + meta_blocks + SECTORS_PER_CLUSTER - 1) // SECTORS_PER_CLUSTER
    meta_r_in = r_first
    meta_r_out = float(sp.radius_of_cluster(off + meta_clusters))

    if data_ring == "inner":
        # Cluster 0..8: VRS/VDS/LVID/AVDP@256; Cluster 9+: FSD + metadata + file payloads
        total_inner_blocks = PART_START_LBA + meta_blocks + payload_blocks
        inner_end_cluster = (total_inner_blocks + SECTORS_PER_CLUSTER - 1) // SECTORS_PER_CLUSTER
        if inner_end_cluster >= max_usable_clusters:
            raise ValueError(
                "UDF data needs %d clusters (%.2f GiB), leaving no space in %d-cluster user area"
                % (inner_end_cluster + 1, (inner_end_cluster + 1) * CLUSTER_USER_BYTES / (2 ** 30), user_clusters)
            )
        # Assign file payload partition blocks directly after metadata
        cur_blk = meta_blocks
        for fnode, _ in files:
            if fnode.data_blocks > 0:
                fnode.data_block = cur_blk
                cur_blk += fnode.data_blocks
            else:
                fnode.data_block = 0

        r_data_end = float(sp.radius_of_cluster(off + inner_end_cluster))
        # Keep art_first anchored at inner_end_cluster so Rust writes UV-dark K across [r_data_end, art_r_in)
        art_first = inner_end_cluster
        art_r_in = _clamp_art_r_in(float(r_in), r_data_end, "inner data ring", warnings)

        art_end = min(art.clusters_for_radius(geo, r_out_eff, lba0_psn, user_clusters), max_usable_clusters)
        if clusters:
            art_end = min(art_end, art_first + int(clusters))
        art_clusters = art_end - art_first
        art_r_out = float(sp.radius_of_cluster(off + art_end))
        if art_clusters <= 0:
            raise ValueError(
                "no clusters left for artwork (inner data ends at cluster %d / %.3f mm)"
                % (inner_end_cluster, r_data_end)
            )
        if art_r_out <= art_r_in or (r_out and r_out_eff <= art_r_in):
            raise ValueError(
                "effective outer radius %.3f mm must be larger than inner radius %.3f mm"
                % (art_r_out, art_r_in)
            )

        total_clusters = art_end + 1  # +1 trailing cluster for backup AVDP at LBA N-1
        data_first_cluster = 0
        data_clusters = inner_end_cluster
        data_r_in = r_first
        data_r_out = r_data_end
    else:
        # --data-ring outer:
        # Cluster 0..meta_end-1: VRS/VDS/LVID/AVDP@256 + FSD + dir/file metadata (tiny ~10 clusters)
        # Cluster art_first..art_end-1: artwork covering inner/middle disc
        # Cluster data_first..data_end-1: user file payloads on outer border
        # Cluster total_clusters-1: backup AVDP
        meta_end_cluster = meta_clusters
        payload_clusters = (payload_blocks + SECTORS_PER_CLUSTER - 1) // SECTORS_PER_CLUSTER
        if meta_end_cluster + payload_clusters >= max_usable_clusters:
            raise ValueError(
                "UDF metadata (%d cl) + data (%d cl) leaves no space in %d-cluster user area"
                % (meta_end_cluster, payload_clusters, user_clusters)
            )

        r_meta_end = meta_r_out
        # Keep art_first anchored at meta_end_cluster so Rust writes UV-dark K across [r_meta_end, art_r_in)
        art_first = meta_end_cluster
        art_r_in = _clamp_art_r_in(float(r_in), r_meta_end, "inner UDF metadata", warnings)

        cap_end = min(art.clusters_for_radius(geo, r_out_eff, lba0_psn, user_clusters), max_usable_clusters)
        max_art_end = cap_end - payload_clusters
        art_end = min(art_first + int(clusters), max_art_end) if clusters else max_art_end
        data_first_cluster = art_end
        data_end_cluster = data_first_cluster + payload_clusters

        art_clusters = art_end - art_first
        art_r_out = float(sp.radius_of_cluster(off + art_end))
        if art_clusters <= 0:
            raise ValueError(
                "outer data ring (%d clusters) leaves no space for artwork inside --r-out %.3f mm"
                % (payload_clusters, r_out_eff)
            )
        if art_r_out <= art_r_in or (r_out and r_out_eff <= art_r_in):
            raise ValueError(
                "effective outer radius %.3f mm must be larger than inner radius %.3f mm"
                % (art_r_out, art_r_in)
            )

        # Assign file payload partition blocks starting at data_first_cluster
        cur_blk = data_first_cluster * SECTORS_PER_CLUSTER - PART_START_LBA
        for fnode, _ in files:
            if fnode.data_blocks > 0:
                fnode.data_block = cur_blk
                cur_blk += fnode.data_blocks
            else:
                fnode.data_block = 0

        total_clusters = data_end_cluster + 1  # +1 trailing cluster for backup AVDP
        data_clusters = payload_clusters
        data_r_in = float(sp.radius_of_cluster(off + data_first_cluster))
        data_r_out = float(sp.radius_of_cluster(off + data_end_cluster))

    if art_r_out - art_r_in < 3.0:
        warnings.append(
            "artwork ring is very narrow (%.2f .. %.2f mm, width %.2f mm)"
            % (art_r_in, art_r_out, art_r_out - art_r_in)
        )

    return dict(
        mode="udf",
        data_ring=data_ring,
        volume_label=volume_label or "RAYINK",
        file_count=file_count,
        dir_count=dir_count,
        data_bytes=data_bytes,
        meta_clusters=int(meta_clusters),
        meta_r_in_mm=meta_r_in,
        meta_r_out_mm=meta_r_out,
        data_first_cluster=int(data_first_cluster),
        data_clusters=int(data_clusters),
        data_r_in_mm=data_r_in,
        data_r_out_mm=data_r_out,
        art_first_cluster=int(art_first),
        art_clusters=int(art_clusters),
        art_r_in_mm=art_r_in,
        art_r_out_mm=art_r_out,
        total_clusters=int(total_clusters),
        warnings=warnings,
        _udf=dict(
            root=root,
            dirs=dirs,
            files=files,
            meta_blocks=meta_blocks,
            next_uid=next_uid,
            source_paths=source_paths,
        ),
    )


def public_plan_summary(plan):
    """JSON-serializable summary of a hybrid layout (strips internal tree objects)."""
    return {k: v for k, v in plan.items() if not k.startswith("_")}


# ------------------------------------------------------------------ UDF writer ----
def _make_vrs_sector(ident):
    buf = bytearray(SECTOR_BYTES)
    struct.pack_into("<B5sB", buf, 0, 0, ident, 1)
    return buf


def _make_pvd(loc, label, vol_set_id, ts_bytes):
    buf = bytearray(SECTOR_BYTES)
    struct.pack_into("<II", buf, 16, 0, 0)
    buf[24:56] = encode_dstring(label, 32)
    struct.pack_into("<HHHHII", buf, 56, 1, 1, 2, 3, 1, 1)
    buf[72:200] = encode_dstring(vol_set_id, 128)
    buf[200:264] = encode_charspec()
    buf[264:328] = encode_charspec()
    buf[344:376] = encode_regid(b"*RayInk")
    buf[376:388] = ts_bytes
    buf[388:420] = encode_regid(b"*RayInk UDF")
    struct.pack_into("<IH", buf, 484, 0, 1)
    return stamp_tag(buf, TAG_PVD, loc, crc_len=512 - 16)


def _make_iuvd(loc, label):
    buf = bytearray(SECTOR_BYTES)
    struct.pack_into("<I", buf, 16, 1)
    buf[20:52] = encode_regid(b"*UDF LV Info", struct.pack("<HBB", UDF_REV, 0, 0))
    buf[52:116] = encode_charspec()
    buf[116:244] = encode_dstring(label, 128)
    buf[244:280] = encode_dstring("RayInk Hybrid Disc", 36)
    buf[352:384] = encode_regid(b"*RayInk UDF")
    return stamp_tag(buf, TAG_IUVD, loc, crc_len=512 - 16)


def _make_pd(loc, part_start, part_len):
    buf = bytearray(SECTOR_BYTES)
    struct.pack_into("<IHH", buf, 16, 2, 1, 0)
    buf[24:56] = encode_regid(b"+NSR03", flags=0x02)
    struct.pack_into("<III", buf, 184, 1, int(part_start), int(part_len))  # Access Type 1 = Read-Only
    buf[196:228] = encode_regid(b"*RayInk UDF")
    return stamp_tag(buf, TAG_PD, loc, crc_len=512 - 16)


def _make_lvd(loc, label):
    buf = bytearray(SECTOR_BYTES)
    struct.pack_into("<I", buf, 16, 3)
    buf[20:84] = encode_charspec()
    buf[84:212] = encode_dstring(label, 128)
    struct.pack_into("<I", buf, 212, SECTOR_BYTES)
    buf[216:248] = encode_regid(b"*OSTA UDF Compliant", struct.pack("<HH", UDF_REV, 0x0003))
    buf[248:264] = encode_long_ad(SECTOR_BYTES, 0, 0)  # FSD at partition block 0
    struct.pack_into("<II", buf, 264, 6, 1)
    buf[272:304] = encode_regid(b"*RayInk UDF")
    buf[432:440] = encode_extent_ad(2 * SECTOR_BYTES, LVID_LBA)
    struct.pack_into("<BBHH", buf, 440, 1, 6, 1, 0)  # Type 1 Partition Map
    return stamp_tag(buf, TAG_LVD, loc, crc_len=446 - 16)


def _make_usd(loc):
    buf = bytearray(SECTOR_BYTES)
    struct.pack_into("<II", buf, 16, 4, 0)
    return stamp_tag(buf, TAG_USD, loc, crc_len=24 - 16)


def _make_td(loc):
    buf = bytearray(SECTOR_BYTES)
    return stamp_tag(buf, TAG_TD, loc, crc_len=512 - 16)


def _make_lvid(loc, ts_bytes, next_uid, part_len, num_files, num_dirs):
    buf = bytearray(SECTOR_BYTES)
    buf[16:28] = ts_bytes
    struct.pack_into("<I", buf, 28, 1)  # Close Integrity
    struct.pack_into("<Q", buf, 40, int(next_uid))
    struct.pack_into("<II", buf, 72, 1, 46)
    struct.pack_into("<II", buf, 80, 0, int(part_len))  # free=0, size=part_len
    buf[88:120] = encode_regid(b"*RayInk UDF")
    struct.pack_into("<IIHHH", buf, 120, int(num_files), int(num_dirs), UDF_REV, UDF_REV, UDF_REV)
    return stamp_tag(buf, TAG_LVID, loc, crc_len=134 - 16)


def _make_avdp(loc):
    buf = bytearray(SECTOR_BYTES)
    buf[16:24] = encode_extent_ad(VDS_SECTORS * SECTOR_BYTES, MVDS_LBA)
    buf[24:32] = encode_extent_ad(VDS_SECTORS * SECTOR_BYTES, RVDS_LBA)
    return stamp_tag(buf, TAG_AVDP, loc, crc_len=512 - 16)


def _make_fsd(label, root_fe_block, ts_bytes):
    buf = bytearray(SECTOR_BYTES)
    buf[16:28] = ts_bytes
    struct.pack_into("<HHIIII", buf, 28, 3, 3, 1, 1, 0, 0)
    buf[48:112] = encode_charspec()
    buf[112:240] = encode_dstring(label, 128)
    buf[240:304] = encode_charspec()
    buf[304:336] = encode_dstring(label, 32)
    buf[400:416] = encode_long_ad(SECTOR_BYTES, root_fe_block, 0)
    buf[416:448] = encode_regid(b"*OSTA UDF Compliant", struct.pack("<HH", UDF_REV, 0x0003))
    return stamp_tag(buf, TAG_FSD, 0, crc_len=512 - 16)


def _make_fid(fid_block, characteristics, name, target_fe_block, target_uid):
    fid_name = _validate_udf_filename(name)
    l_fi = len(fid_name)
    total = ((38 + l_fi + 3) // 4) * 4
    buf = bytearray(total)
    struct.pack_into("<HBB", buf, 16, 1, int(characteristics), l_fi)
    buf[20:36] = encode_long_ad(SECTOR_BYTES, target_fe_block, 0, unique_id=target_uid)
    struct.pack_into("<H", buf, 36, 0)
    buf[38:38 + l_fi] = fid_name
    return stamp_tag(buf, TAG_FID, fid_block, crc_len=total - 16)


def _make_dir_stream(node, parent):
    """Build padded sector-multiple FID stream for directory `node`."""
    stream = bytearray()
    # Parent entry (..)
    p_blk = node.data_block + len(stream) // SECTOR_BYTES
    stream += _make_fid(p_blk, 0x0A, "", parent.fe_block, parent.unique_id)
    for ch in node.children:
        c_blk = node.data_block + len(stream) // SECTOR_BYTES
        chars = 0x02 if ch.is_dir else 0x00
        stream += _make_fid(c_blk, chars, ch.name, ch.fe_block, ch.unique_id)
    assert len(stream) == node.dir_bytes
    pad = (-len(stream)) % SECTOR_BYTES
    if pad:
        stream += bytes(pad)
    return stream


def _make_fe(node, link_count, byte_len, data_block, ts_bytes):
    buf = bytearray(SECTOR_BYTES)
    file_type = 4 if node.is_dir else 5
    # ICB Tag (20 bytes at offset 16..36): strategy 4, max_entries 1, Short ADs (flags=0)
    struct.pack_into("<IHHHBB", buf, 16, 0, 4, 0, 1, 0, file_type)
    # Parent ICB = 0, flags = 0 already zeroed
    perms = 0x14A5 if node.is_dir else 0x1084  # r-xr-xr-x / r--r--r--
    n_blocks = (byte_len + SECTOR_BYTES - 1) // SECTOR_BYTES
    struct.pack_into("<IIIHBB I Q Q", buf, 36, 0xFFFFFFFF, 0xFFFFFFFF, perms, int(link_count), 0, 0, 0,
                     int(byte_len), int(n_blocks))
    buf[72:84] = ts_bytes
    buf[84:96] = ts_bytes
    buf[96:108] = ts_bytes
    struct.pack_into("<I", buf, 108, 1)  # checkpoint
    buf[128:160] = encode_regid(b"*RayInk UDF")
    ads = _short_ads_for_extent(byte_len, data_block)
    struct.pack_into("<QII", buf, 160, int(node.unique_id), 0, len(ads))
    buf[176:176 + len(ads)] = ads
    return stamp_tag(buf, TAG_FE, node.fe_block, crc_len=176 + len(ads) - 16)


def _write_sector(f, lba, data):
    assert len(data) == SECTOR_BYTES
    f.seek(lba * SECTOR_BYTES)
    f.write(data)


def _stream_file_to_lba(dst_f, lba, src_path, expected_size):
    dst_f.seek(lba * SECTOR_BYTES)
    written = 0
    with open(src_path, "rb") as sf:
        while True:
            chunk = sf.read(COPY_BUF_BYTES)
            if not chunk:
                break
            dst_f.write(chunk)
            written += len(chunk)
    if written != expected_size:
        raise IOError("file %s changed size during copy (%d != %d)" % (src_path, written, expected_size))
    rem = written % SECTOR_BYTES
    if rem:
        dst_f.write(bytes(SECTOR_BYTES - rem))


def write_udf_image(out_path, plan):
    """Write the UDF 2.01 filesystem (headers, metadata, user files, backup AVDP) to `out_path`.

    Leaves the artwork cluster range `[art_first_cluster, art_first_cluster + art_clusters)`
    ready to be filled in-place by RayInk's Rust/CUDA generator.
    """
    if plan["mode"] != "udf":
        raise ValueError("expected a UDF plan, got %r" % (plan["mode"],))
    meta = plan["_udf"]
    validate_output_path(out_path, data_paths=meta.get("source_paths"))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    root = meta["root"]
    dirs = meta["dirs"]
    files = meta["files"]
    next_uid = meta["next_uid"]
    label = plan["volume_label"]

    total_sectors = plan["total_clusters"] * SECTORS_PER_CLUSTER
    # Partition spans from LBA 288 up to the start of the final backup-AVDP cluster
    part_len = (plan["total_clusters"] - 1) * SECTORS_PER_CLUSTER - PART_START_LBA
    now = time.time()
    ts_now = encode_timestamp(now)
    vol_set_id = "%08X%08X%s" % (int(now) & 0xFFFFFFFF, (hash(label) & 0xFFFFFFFF), label[:16])

    with open(out_path, "wb") as f:
        # Pre-size file to full image length so backup AVDP lands cleanly at LBA N-1
        f.truncate(total_sectors * SECTOR_BYTES)

        # 1. VRS (LBA 16..18)
        _write_sector(f, 16, _make_vrs_sector(b"BEA01"))
        _write_sector(f, 17, _make_vrs_sector(b"NSR03"))
        _write_sector(f, 18, _make_vrs_sector(b"TEA01"))

        # 2. Main VDS (LBA 32..37, Cluster 1) & Reserve VDS (LBA 64..69, Cluster 2)
        for base in (MVDS_LBA, RVDS_LBA):
            _write_sector(f, base + 0, _make_pvd(base + 0, label, vol_set_id, ts_now))
            _write_sector(f, base + 1, _make_iuvd(base + 1, label))
            _write_sector(f, base + 2, _make_pd(base + 2, PART_START_LBA, part_len))
            _write_sector(f, base + 3, _make_lvd(base + 3, label))
            _write_sector(f, base + 4, _make_usd(base + 4))
            _write_sector(f, base + 5, _make_td(base + 5))

        # 3. LVID (LBA 96..97, Cluster 3)
        _write_sector(f, LVID_LBA + 0, _make_lvid(LVID_LBA, ts_now, next_uid, part_len, len(files), len(dirs)))
        _write_sector(f, LVID_LBA + 1, _make_td(LVID_LBA + 1))

        # 4. Primary AVDP (LBA 256)
        _write_sector(f, AVDP_LBA, _make_avdp(AVDP_LBA))

        # 5. File Set Descriptor (Partition Block 0 -> LBA 288)
        _write_sector(f, PART_START_LBA, _make_fsd(label, root.fe_block, ts_now))

        # 6. Directory FEs and FID streams
        for dnode, parent in dirs:
            subdirs = sum(1 for ch in dnode.children if ch.is_dir)
            links = 1 + subdirs
            fe = _make_fe(dnode, links, dnode.dir_bytes, dnode.data_block, encode_timestamp(dnode.mtime))
            _write_sector(f, PART_START_LBA + dnode.fe_block, fe)
            f.seek((PART_START_LBA + dnode.data_block) * SECTOR_BYTES)
            f.write(_make_dir_stream(dnode, parent))

        # 7. File FEs and streamed file payloads
        for fnode, _parent in files:
            fe = _make_fe(fnode, 1, fnode.size, fnode.data_block, encode_timestamp(fnode.mtime))
            _write_sector(f, PART_START_LBA + fnode.fe_block, fe)
            if fnode.size > 0:
                _stream_file_to_lba(f, PART_START_LBA + fnode.data_block, fnode.src_path, fnode.size)

        # 8. Backup AVDP at last sector (LBA total_sectors - 1)
        _write_sector(f, total_sectors - 1, _make_avdp(total_sectors - 1))


def write_base_iso(out_path, plan):
    """Copy `plan["base_iso"]` to `out_path` starting at LBA 0 and pre-size for the outer artwork."""
    if plan["mode"] != "base_iso":
        raise ValueError("expected a base_iso plan, got %r" % (plan["mode"],))
    validate_output_path(out_path, base_iso=plan["base_iso"])
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    total_bytes = plan["total_clusters"] * CLUSTER_USER_BYTES
    with open(plan["base_iso"], "rb") as src, open(out_path, "wb") as dst:
        shutil.copyfileobj(src, dst, length=COPY_BUF_BYTES)
        cur = dst.tell()
        pad_end = plan["art_first_cluster"] * CLUSTER_USER_BYTES
        if cur < pad_end:
            dst.write(bytes(pad_end - cur))
        dst.truncate(total_bytes)
        if plan.get("base_iso_udf"):
            orig_avdp = _read_sector(src, AVDP_LBA)
            _tag_id, ver, _cksum, _res, ser, _crc, crc_len, _loc = struct.unpack_from("<HHBBHHHI", orig_avdp, 0)
            total_sectors = plan["total_clusters"] * SECTORS_PER_CLUSTER
            backup_avdp = stamp_tag(
                bytearray(orig_avdp),
                TAG_AVDP,
                total_sectors - 1,
                crc_len=crc_len,
                desc_version=ver,
                serial=ser,
            )
            _write_sector(dst, total_sectors - 1, backup_avdp)


# ------------------------------------------------------------------ UDF verifier ----
def _read_sector(f, lba):
    f.seek(lba * SECTOR_BYTES)
    data = f.read(SECTOR_BYTES)
    if len(data) != SECTOR_BYTES:
        raise ValueError("short read at LBA %d (%d bytes)" % (lba, len(data)))
    return data


def _read_fe_data(f, part_start, fe_buf):
    """Parse a Tag 261 File Entry and return `(file_type, info_len, extents)`."""
    verify_tag(fe_buf, TAG_FE)
    file_type = fe_buf[27]
    icb_flags = struct.unpack_from("<H", fe_buf, 34)[0]
    ad_type = icb_flags & 7
    if ad_type != 0:
        raise ValueError("unsupported ICB allocation descriptor type: %d" % ad_type)
    info_len = struct.unpack_from("<Q", fe_buf, 56)[0]
    l_ea, l_ad = struct.unpack_from("<II", fe_buf, 168)
    ad_off = 176 + l_ea
    extents = []
    pos = ad_off
    end = ad_off + l_ad
    while pos + 8 <= end:
        ext_len, ext_blk = struct.unpack_from("<II", fe_buf, pos)
        ext_len &= 0x3FFFFFFF
        if ext_len > 0:
            extents.append((part_start + ext_blk, ext_len))
        pos += 8
    return file_type, info_len, extents


def _read_extents_bytes(f, extents, info_len):
    out = bytearray()
    rem = int(info_len)
    for lba, length in extents:
        take = min(rem, length)
        f.seek(lba * SECTOR_BYTES)
        chunk = f.read(take)
        if len(chunk) != take:
            raise ValueError("short read in extent at LBA %d" % lba)
        out += chunk
        rem -= take
        if rem <= 0:
            break
    return bytes(out)


def verify_udf_image(img_path, *, hash_files=False):
    """Independently parse and validate a UDF 2.01 image's structure, CRCs, and file tree.

    Returns a summary dict: `volume_label`, `total_sectors`, `part_start`, `part_len`,
    `files` (`{rel_path: dict(size=..., sha256=...)}`), `file_count`, `dir_count`, `data_bytes`.
    """
    total_size = os.path.getsize(img_path)
    if total_size < (PART_START_LBA + 2) * SECTOR_BYTES or total_size % SECTOR_BYTES != 0:
        raise ValueError("invalid UDF image size: %d bytes" % total_size)
    total_sectors = total_size // SECTOR_BYTES

    with open(img_path, "rb") as f:
        # Check VRS
        for lba, ident in ((16, b"BEA01"), (17, b"NSR03"), (18, b"TEA01")):
            sec = _read_sector(f, lba)
            if sec[1:6] != ident:
                raise ValueError("missing VRS %r at LBA %d" % (ident, lba))

        # Check Primary AVDP (256) and Backup AVDP (N - 1)
        avdp = _read_sector(f, AVDP_LBA)
        verify_tag(avdp, TAG_AVDP, AVDP_LBA)
        mvds_len, mvds_loc = struct.unpack_from("<II", avdp, 16)
        rvds_len, rvds_loc = struct.unpack_from("<II", avdp, 24)
        backup_avdp = _read_sector(f, total_sectors - 1)
        verify_tag(backup_avdp, TAG_AVDP, total_sectors - 1)

        # Parse MVDS & check RVDS CRCs
        part_start = None
        part_len = None
        fsd_block = None
        lvid_loc = None
        volume_label = ""
        for seq_loc, seq_len in ((mvds_loc, mvds_len), (rvds_loc, rvds_len)):
            n_sec = seq_len // SECTOR_BYTES
            for k in range(n_sec):
                sec = _read_sector(f, seq_loc + k)
                tag_id, _loc, _clen = verify_tag(sec, expected_location=seq_loc + k)
                if tag_id == TAG_TD:
                    break
                if seq_loc == mvds_loc:
                    if tag_id == TAG_PD:
                        part_start, part_len = struct.unpack_from("<II", sec, 188)
                    elif tag_id == TAG_LVD:
                        dlen = sec[211]
                        volume_label = decode_osta_cs0(sec[84:84 + dlen]) if dlen else ""
                        _fsd_len, fsd_block = struct.unpack_from("<II", sec, 248)
                        _lvid_len, lvid_loc = struct.unpack_from("<II", sec, 432)

        if part_start is None or fsd_block is None or lvid_loc is None:
            raise ValueError("incomplete UDF VDS (missing PD/LVD)")

        # Check LVID
        lvid = _read_sector(f, lvid_loc)
        verify_tag(lvid, TAG_LVID, lvid_loc)
        lvid_files, lvid_dirs = struct.unpack_from("<II", lvid, 120)

        # Check FSD
        fsd = _read_sector(f, part_start + fsd_block)
        verify_tag(fsd, TAG_FSD, fsd_block)
        _root_len, root_fe_block = struct.unpack_from("<II", fsd, 400)

        # Walk directory tree
        files_out = {}
        dir_count = 0

        def walk_dir(fe_block, prefix):
            nonlocal dir_count
            dir_count += 1
            fe = _read_sector(f, part_start + fe_block)
            verify_tag(fe, TAG_FE, fe_block)
            ftype, info_len, extents = _read_fe_data(f, part_start, fe)
            if ftype != 4:
                raise ValueError("expected directory FE at block %d, got type %d" % (fe_block, ftype))
            stream = memoryview(_read_extents_bytes(f, extents, info_len))
            off = 0
            while off < len(stream):
                fid_slice = stream[off:]
                verify_tag(fid_slice, TAG_FID)
                chars = fid_slice[18]
                l_fi = fid_slice[19]
                _icb_len, child_fe_block = struct.unpack_from("<II", fid_slice, 20)
                l_iu = struct.unpack_from("<H", fid_slice, 36)[0]
                fid_len = ((38 + l_iu + l_fi + 3) // 4) * 4
                if off + fid_len > len(stream):
                    raise ValueError("truncated FID at offset %d" % off)
                if not (chars & 0x08):  # Skip parent (..) entry
                    name = decode_osta_cs0(bytes(fid_slice[38 + l_iu:38 + l_iu + l_fi]))
                    rel = "%s/%s" % (prefix, name) if prefix else name
                    if chars & 0x02:
                        walk_dir(child_fe_block, rel)
                    else:
                        cfe = _read_sector(f, part_start + child_fe_block)
                        verify_tag(cfe, TAG_FE, child_fe_block)
                        cftype, csize, cext = _read_fe_data(f, part_start, cfe)
                        if cftype != 5:
                            raise ValueError("expected regular file FE for %s, got %d" % (rel, cftype))
                        entry = dict(size=int(csize), start_lba=cext[0][0] if cext else 0)
                        if hash_files:
                            h = hashlib.sha256()
                            rem = int(csize)
                            for elba, elen in cext:
                                f.seek(elba * SECTOR_BYTES)
                                left = min(rem, elen)
                                while left > 0:
                                    buf = f.read(min(left, COPY_BUF_BYTES))
                                    if not buf:
                                        raise ValueError("unexpected EOF reading %s" % rel)
                                    h.update(buf)
                                    left -= len(buf)
                                    rem -= len(buf)
                            entry["sha256"] = h.hexdigest()
                        files_out[rel] = entry
                off += fid_len

        walk_dir(root_fe_block, "")

        if len(files_out) != lvid_files or dir_count != lvid_dirs:
            raise ValueError(
                "LVID count mismatch: LVID=(%d files, %d dirs) vs tree=(%d files, %d dirs)"
                % (lvid_files, lvid_dirs, len(files_out), dir_count)
            )

        return dict(
            volume_label=volume_label,
            total_sectors=total_sectors,
            part_start=part_start,
            part_len=part_len,
            file_count=len(files_out),
            dir_count=dir_count,
            data_bytes=sum(v["size"] for v in files_out.values()),
            files=files_out,
        )


def format_size(n_bytes):
    """Human-readable byte size string."""
    n = float(n_bytes)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024.0 or unit == "GiB":
            return "%.2f %s" % (n, unit) if unit != "B" else "%d B" % int(n)
        n /= 1024.0
    return "%.2f GiB" % n
