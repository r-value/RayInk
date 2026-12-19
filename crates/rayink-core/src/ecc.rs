//! EDC, scrambler, LDC/BIS interleaving and cluster assembly.
//! Mirrors `rayink/ref/bdecc.py` (the Python reference).

use crate::consts::*;
use crate::gf::{rs32, rs4};
use std::sync::OnceLock;

// ------------------------------------------------------------------ EDC ----
const EDC_POLY: u32 = 0x8000_0011; // x^32 + x^31 + x^4 + 1

fn edc_tables() -> &'static [[u32; 256]; 8] {
    static T: OnceLock<[[u32; 256]; 8]> = OnceLock::new();
    T.get_or_init(|| {
        let mut t = [[0u32; 256]; 8];
        for i in 0..256u32 {
            let mut c = i << 24;
            for _ in 0..8 {
                c = if c & 0x8000_0000 != 0 { (c << 1) ^ EDC_POLY } else { c << 1 };
            }
            t[0][i as usize] = c;
        }
        for k in 1..8 {
            for i in 0..256 {
                let prev = t[k - 1][i];
                t[k][i] = (prev << 8) ^ t[0][(prev >> 24) as usize];
            }
        }
        t
    })
}

#[inline]
fn edc_table() -> &'static [u32; 256] {
    &edc_tables()[0]
}

pub fn edc(data: &[u8]) -> u32 {
    let t = edc_tables();
    let mut c = 0u32;
    let mut chunks = data.chunks_exact(8);
    for ch in &mut chunks {
        let w = u64::from_be_bytes(ch.try_into().unwrap());
        let top = ((c as u64) << 32) ^ w;
        c = t[7][((top >> 56) & 0xFF) as usize]
            ^ t[6][((top >> 48) & 0xFF) as usize]
            ^ t[5][((top >> 40) & 0xFF) as usize]
            ^ t[4][((top >> 32) & 0xFF) as usize]
            ^ t[3][((top >> 24) & 0xFF) as usize]
            ^ t[2][((top >> 16) & 0xFF) as usize]
            ^ t[1][((top >> 8) & 0xFF) as usize]
            ^ t[0][(top & 0xFF) as usize];
    }
    for &b in chunks.remainder() {
        c = (c << 8) ^ t[0][((c >> 24) as u8 ^ b) as usize];
    }
    c
}

// ------------------------------------------------------------ scrambler ----
struct ScrambleLut {
    hi: [u16; 256],
    lo: [u16; 256],
}

fn scramble_lut() -> &'static ScrambleLut {
    static LUT: OnceLock<ScrambleLut> = OnceLock::new();
    LUT.get_or_init(|| {
        let step8 = |mut sr: u16| -> u16 {
            for _ in 0..8 {
                let lsb = ((sr >> 15) ^ (sr >> 14) ^ (sr >> 12) ^ (sr >> 3)) & 1;
                sr = (sr << 1) | lsb;
            }
            sr
        };
        let mut hi = [0u16; 256];
        let mut lo = [0u16; 256];
        for i in 0..256u16 {
            hi[i as usize] = step8(i << 8);
            lo[i as usize] = step8(i);
        }
        ScrambleLut { hi, lo }
    })
}

pub fn scramble_seq(psn: u32) -> [u8; SECTOR_BYTES] {
    let lut = scramble_lut();
    let mut sr: u16 = 0x8000 | ((psn >> 5) & 0x7FFF) as u16;
    let mut out = [0u8; SECTOR_BYTES];
    for o in out.iter_mut() {
        *o = sr as u8;
        sr = lut.hi[(sr >> 8) as usize] ^ lut.lo[(sr & 0xFF) as usize];
    }
    out
}

// ------------------------------------------------------------ positions ----
/// LDC block (row n 0..247, column l 0..303) -> LDC cluster (row u, column v)
#[inline]
pub fn ldc_pos(n: usize, l: usize) -> (usize, usize) {
    (2 * n + (l & 1), (l / 2 + 3 * LDC_COLS * 2 - 3 * n) % LDC_COLS)
}

/// data-block linear index k (0..65663) -> LDC cluster (row u, column v)
#[inline]
pub fn db_pos(k: usize) -> (usize, usize) {
    ldc_pos(k % LDC_K, k / LDC_K)
}

/// BIS block (row n 0..61, column c 0..23) -> (cluster row, BIS column)
#[inline]
pub fn bis_pos(n: usize, c: usize) -> (usize, usize) {
    let r = n / 2;
    let unit = (r + 8 * 8 - c / 3) % 8 + 8 * (n % 2);
    (FRAMES_PER_AU * unit + r, (c + r) % 3)
}

/// address field m (0..15), byte x (0..8) -> BIS block (row, column)
#[inline]
pub fn af_pos(m: usize, x: usize) -> (usize, usize) {
    let g = x / 3;
    (2 * g + m / 8, 3 * ((g + 16 - m) % 8) + (x % 3 + 3 - g) % 3)
}

// ------------------------------------------------------------------ BIS ----
/// The three BIS bytes of every frame of the cluster starting at `psn`.
pub fn bis_cluster(psn: u32, flags: u8) -> Vec<[u8; 3]> {
    let mut blk = [[0u8; BIS_CW]; BIS_N];
    for m in 0..16 {
        let aun = (psn & !31) + 2 * m as u32;
        let mut af = [0u8; 9];
        af[..4].copy_from_slice(&aun.to_be_bytes());
        af[4] = flags;
        let (info, par) = af.split_at_mut(5);
        rs4().parity(info.iter().copied(), par);
        for (x, &b) in af.iter().enumerate() {
            let (n, c) = af_pos(m, x);
            blk[n][c] = b;
        }
    }
    let mut par = [0u8; 32];
    for c in 0..BIS_CW {
        rs32().parity((0..BIS_K).map(|n| blk[n][c]), &mut par);
        for j in 0..32 {
            blk[BIS_K + j][c] = par[j];
        }
    }
    let mut out = vec![[0u8; 3]; FRAMES];
    for n in 0..BIS_N {
        for c in 0..BIS_CW {
            let (row, e) = bis_pos(n, c);
            out[row][e] = blk[n][c];
        }
    }
    out
}

// -------------------------------------------------------------- cluster ----
/// user data (65536 bytes) -> scrambled data block stream (65664 bytes)
pub fn scrambled_stream(user: &[u8], psn: u32) -> Vec<u8> {
    assert_eq!(user.len(), CLUSTER_USER);
    let seq = scramble_seq(psn);
    let mut out = vec![0u8; DATA_BLOCK_BYTES];
    for s in 0..SECTORS {
        let src = &user[s * SECTOR_USER..(s + 1) * SECTOR_USER];
        let dst = &mut out[s * SECTOR_BYTES..(s + 1) * SECTOR_BYTES];
        dst[..SECTOR_USER].copy_from_slice(src);
        dst[SECTOR_USER..].copy_from_slice(&edc(src).to_be_bytes());
        for (d, q) in dst.iter_mut().zip(seq.iter()) {
            *d ^= q;
        }
    }
    out
}

/// scrambled stream -> LDC cluster, row-major [496][152]
pub fn ldc_cluster(stream: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; FRAMES * LDC_COLS];
    let mut par = [0u8; 32];
    for l in 0..LDC_CW {
        let col = &stream[l * LDC_K..(l + 1) * LDC_K];
        for (n, &b) in col.iter().enumerate() {
            let (u, v) = ldc_pos(n, l);
            out[u * LDC_COLS + v] = b;
        }
        rs32().parity(col.iter().copied(), &mut par);
        for j in 0..32 {
            let (u, v) = ldc_pos(LDC_K + j, l);
            out[u * LDC_COLS + v] = par[j];
        }
    }
    out
}

/// merge LDC cluster and BIS columns into ECC cluster rows [496][155]
pub fn merge_rows(ldc: &[u8], bis: &[[u8; 3]]) -> Vec<u8> {
    let mut out = vec![0u8; FRAMES * FRAME_BYTES];
    for u in 0..FRAMES {
        let row = &mut out[u * FRAME_BYTES..(u + 1) * FRAME_BYTES];
        for v in 0..LDC_COLS {
            row[ldc_byte_pos(v)] = ldc[u * LDC_COLS + v];
        }
        for e in 0..3 {
            row[BIS_BYTE_POS[e]] = bis[u][e];
        }
    }
    out
}

/// Standard drive-side encoding: user data -> ECC cluster rows [496][155].
pub fn ecc_cluster(user: &[u8], psn: u32, flags: u8) -> Vec<u8> {
    merge_rows(&ldc_cluster(&scrambled_stream(user, psn)), &bis_cluster(psn, flags))
}

// ------------------------------------------------- inverse (generator) -----
/// Number of leading frames whose LDC bytes are fully controllable.
pub const DESIGN_FRAMES: usize = 431;

pub struct Fixers {
    /// per sector: offsets (inside the 2048 user bytes) of the 4 sacrificed bytes
    pub offs: [[usize; 4]; SECTORS],
    /// per sector: inverse of the 32x32 GF(2) map fixer bits -> EDC (row i = bitmask)
    inv: Vec<[u32; 32]>,
}

fn edc_shift_zero_bytes(mut c: u32, n: usize) -> u32 {
    let t = edc_table();
    for _ in 0..n {
        c = (c << 8) ^ t[(c >> 24) as usize];
    }
    c
}

fn invert32(m: &[u32; 32]) -> Option<[u32; 32]> {
    // m[j] = image (EDC) of unknown bit j; find inv with: x = XOR_{i: e bit i} inv[i]
    // Build rows: for output bit i, row_i = mask of unknowns j having bit i.
    let mut a = [0u64; 32];
    for i in 0..32 {
        let mut row = 0u64;
        for j in 0..32 {
            if (m[j] >> i) & 1 == 1 {
                row |= 1 << j;
            }
        }
        a[i] = row | (1u64 << (32 + i));
    }
    for col in 0..32 {
        let piv = (col..32).find(|&r| (a[r] >> col) & 1 == 1)?;
        a.swap(col, piv);
        for r in 0..32 {
            if r != col && (a[r] >> col) & 1 == 1 {
                a[r] ^= a[col];
            }
        }
    }
    // now unknown j = XOR of e bits in (a[j] >> 32)
    let mut inv = [0u32; 32];
    for j in 0..32 {
        let mask = (a[j] >> 32) as u32;
        for i in 0..32 {
            if (mask >> i) & 1 == 1 {
                inv[i] |= 1 << j;
            }
        }
    }
    Some(inv)
}

pub fn fixers() -> &'static Fixers {
    static F: OnceLock<Fixers> = OnceLock::new();
    F.get_or_init(|| {
        let mut offs = [[0usize; 4]; SECTORS];
        let mut inv = Vec::new();
        for s in 0..SECTORS {
            // candidates: user bytes of this sector that land in frame 431 (row 215, odd column)
            let cand: Vec<usize> =
                (0..SECTOR_USER).filter(|&j| db_pos(s * SECTOR_BYTES + j).0 == DESIGN_FRAMES).collect();
            assert!(cand.len() >= 4, "sector {} has only {} late bytes", s, cand.len());
            let mut found = false;
            'outer: for start in 0..=cand.len() - 4 {
                let o = [cand[start], cand[start + 1], cand[start + 2], cand[start + 3]];
                let mut m = [0u32; 32];
                for (q, &j) in o.iter().enumerate() {
                    for b in 0..8 {
                        let c = edc(&[1u8 << (7 - b)]);
                        m[q * 8 + b] = edc_shift_zero_bytes(c, SECTOR_USER - 1 - j);
                    }
                }
                if let Some(iv) = invert32(&m) {
                    offs[s] = o;
                    inv.push(iv);
                    found = true;
                    break 'outer;
                }
            }
            assert!(found, "no invertible fixer set for sector {}", s);
        }
        Fixers { offs, inv }
    })
}

/// Given the wanted LDC cluster (row-major [496][152]; only rows 0..=431 are read,
/// and the fixer bytes inside row 431 are ignored) return the user data whose
/// encoding reproduces every wanted byte of rows 0..=430 exactly.
pub fn solve_user(ldc_wanted: &[u8], psn: u32) -> Vec<u8> {
    let fx = fixers();
    let seq = scramble_seq(psn);
    let mut user = vec![0u8; CLUSTER_USER];
    for s in 0..SECTORS {
        solve_user_sector(ldc_wanted, fx, &seq, s, &mut user[s * SECTOR_USER..(s + 1) * SECTOR_USER]);
    }
    user
}

#[inline]
fn solve_user_sector(ldc_wanted: &[u8], fx: &Fixers, seq: &[u8; SECTOR_BYTES], s: usize, out_sector: &mut [u8]) {
    let mut sec = [0u8; SECTOR_BYTES];
    for j in 0..SECTOR_BYTES {
        let (u, v) = db_pos(s * SECTOR_BYTES + j);
        sec[j] = ldc_wanted[u * LDC_COLS + v] ^ seq[j];
    }
    for &o in &fx.offs[s] {
        sec[o] = 0;
    }
    let target = u32::from_be_bytes([sec[2048], sec[2049], sec[2050], sec[2051]]);
    let e = edc(&sec[..SECTOR_USER]) ^ target;
    let iv = &fx.inv[s];
    let mut x = 0u32;
    for i in 0..32 {
        if (e >> i) & 1 == 1 {
            x ^= iv[i];
        }
    }
    for (q, &o) in fx.offs[s].iter().enumerate() {
        let mut b = 0u8;
        for k in 0..8 {
            if (x >> (q * 8 + k)) & 1 == 1 {
                b |= 1 << (7 - k);
            }
        }
        sec[o] = b;
    }
    debug_assert_eq!(edc(&sec[..SECTOR_USER]), target);
    out_sector.copy_from_slice(&sec[..SECTOR_USER]);
}

/// Combined baseline Stage-2 ECC preparation:
/// computes `user_base[65536]` AND `rows_tail[(FRAMES - (DESIGN_FRAMES - 1)) * FRAME_BYTES]`
/// in one pass without recomputing `scramble_seq`, `edc`, `bis_cluster`, or frames `0..429`.
pub fn prepare_user_and_tail(ldc_base: &[u8], bis: &[[u8; 3]], psn: u32) -> (Vec<u8>, Vec<u8>) {
    let fx = fixers();
    let seq = scramble_seq(psn);
    let mut user = vec![0u8; CLUSTER_USER];
    let mut stream = vec![0u8; DATA_BLOCK_BYTES];
    for s in 0..SECTORS {
        let out_sec = &mut user[s * SECTOR_USER..(s + 1) * SECTOR_USER];
        solve_user_sector(ldc_base, fx, &seq, s, out_sec);
        let st_sec = &mut stream[s * SECTOR_BYTES..(s + 1) * SECTOR_BYTES];
        for j in 0..SECTOR_USER {
            st_sec[j] = out_sec[j] ^ seq[j];
        }
        for j in SECTOR_USER..SECTOR_BYTES {
            let (u, v) = db_pos(s * SECTOR_BYTES + j);
            st_sec[j] = ldc_base[u * LDC_COLS + v];
        }
    }
    let tail_frames = FRAMES - (DESIGN_FRAMES - 1);
    let mut rows_tail = vec![0u8; tail_frames * FRAME_BYTES];
    let mut par = [0u8; 32];
    for l in 0..LDC_CW {
        let col = &stream[l * LDC_K..(l + 1) * LDC_K];
        for (n, &b) in col.iter().enumerate() {
            let (u, v) = ldc_pos(n, l);
            if u >= DESIGN_FRAMES - 1 {
                rows_tail[(u - (DESIGN_FRAMES - 1)) * FRAME_BYTES + ldc_byte_pos(v)] = b;
            }
        }
        rs32().parity(col.iter().copied(), &mut par);
        for j in 0..32 {
            let (u, v) = ldc_pos(LDC_K + j, l);
            if u >= DESIGN_FRAMES - 1 {
                rows_tail[(u - (DESIGN_FRAMES - 1)) * FRAME_BYTES + ldc_byte_pos(v)] = par[j];
            }
        }
    }
    for u in (DESIGN_FRAMES - 1)..FRAMES {
        let row = &mut rows_tail[(u - (DESIGN_FRAMES - 1)) * FRAME_BYTES..][..FRAME_BYTES];
        for e in 0..3 {
            row[BIS_BYTE_POS[e]] = bis[u][e];
        }
    }
    (user, rows_tail)
}

pub struct BridgeDeltaInfo {
    pub sectors: Vec<usize>,
    pub cols: Vec<usize>,
}

struct BridgeColLut {
    user_offs: [usize; 5],
    user_vals: [[u8; 5]; 256],
    tail_offs: Vec<u16>,
    tail_vals: Vec<u8>, // [256 * tail_offs.len()]
}

fn bridge_delta_lut() -> &'static [BridgeColLut; 20] {
    static LUT: OnceLock<[BridgeColLut; 20]> = OnceLock::new();
    LUT.get_or_init(|| {
        let fx = fixers();
        let tail_len = (FRAMES - (DESIGN_FRAMES - 1)) * FRAME_BYTES;
        let out: Vec<BridgeColLut> = (0..20)
            .map(|k| {
                // Find which sector and offset byte `k` (frame 0, column k) belongs to.
                let mut found_s = None;
                let mut found_j = 0usize;
                for s in 0..SECTORS {
                    for j in 0..SECTOR_USER {
                        if db_pos(s * SECTOR_BYTES + j) == (0, k) {
                            found_s = Some(s);
                            found_j = j;
                            break;
                        }
                    }
                    if found_s.is_some() {
                        break;
                    }
                }
                let s = found_s.expect("bridge byte sector");
                let fo = fx.offs[s];
                let user_offs = [
                    s * SECTOR_USER + found_j,
                    s * SECTOR_USER + fo[0],
                    s * SECTOR_USER + fo[1],
                    s * SECTOR_USER + fo[2],
                    s * SECTOR_USER + fo[3],
                ];
                let mut cols = vec![(s * SECTOR_BYTES + found_j) / LDC_K];
                for &o in &fo {
                    cols.push((s * SECTOR_BYTES + o) / LDC_K);
                }
                cols.sort_unstable();
                cols.dedup();

                let mut tail_offs_set = Vec::new();
                for &l in &cols {
                    for n in 0..LDC_K {
                        let (u, v) = ldc_pos(n, l);
                        if u >= DESIGN_FRAMES - 1 {
                            tail_offs_set.push(((u - (DESIGN_FRAMES - 1)) * FRAME_BYTES + ldc_byte_pos(v)) as u16);
                        }
                    }
                    for j in 0..32 {
                        let (u, v) = ldc_pos(LDC_K + j, l);
                        if u >= DESIGN_FRAMES - 1 {
                            tail_offs_set.push(((u - (DESIGN_FRAMES - 1)) * FRAME_BYTES + ldc_byte_pos(v)) as u16);
                        }
                    }
                }
                tail_offs_set.sort_unstable();
                tail_offs_set.dedup();
                let nt = tail_offs_set.len();
                let mut tail_idx = vec![usize::MAX; tail_len];
                for (idx, &to) in tail_offs_set.iter().enumerate() {
                    tail_idx[to as usize] = idx;
                }

                let mut user_vals = [[0u8; 5]; 256];
                let mut tail_vals = vec![0u8; 256 * nt];
                let mut sec = [0u8; SECTOR_BYTES];
                let mut col = [0u8; LDC_K];
                let mut par = [0u8; 32];
                for val in 1..256usize {
                    sec.fill(0);
                    sec[found_j] = val as u8;
                    let e = edc(&sec[..SECTOR_USER]);
                    let iv = &fx.inv[s];
                    let mut x = 0u32;
                    for i in 0..32 {
                        if (e >> i) & 1 == 1 {
                            x ^= iv[i];
                        }
                    }
                    let mut fbytes = [0u8; 4];
                    for q in 0..4 {
                        let mut b = 0u8;
                        for bit in 0..8 {
                            if (x >> (q * 8 + bit)) & 1 == 1 {
                                b |= 1 << (7 - bit);
                            }
                        }
                        fbytes[q] = b;
                        sec[fo[q]] = b;
                    }
                    user_vals[val] = [val as u8, fbytes[0], fbytes[1], fbytes[2], fbytes[3]];

                    let dst = &mut tail_vals[val * nt..(val + 1) * nt];
                    for &l in &cols {
                        for n in 0..LDC_K {
                            let lin = l * LDC_K + n;
                            let cs = lin / SECTOR_BYTES;
                            let cj = lin % SECTOR_BYTES;
                            let b = if cs == s { sec[cj] } else { 0 };
                            col[n] = b;
                            if b != 0 {
                                let (u, v) = ldc_pos(n, l);
                                if u >= DESIGN_FRAMES - 1 {
                                    let to = (u - (DESIGN_FRAMES - 1)) * FRAME_BYTES + ldc_byte_pos(v);
                                    dst[tail_idx[to]] ^= b;
                                }
                            }
                        }
                        rs32().parity(col.iter().copied(), &mut par);
                        for j in 0..32 {
                            if par[j] != 0 {
                                let (u, v) = ldc_pos(LDC_K + j, l);
                                if u >= DESIGN_FRAMES - 1 {
                                    let to = (u - (DESIGN_FRAMES - 1)) * FRAME_BYTES + ldc_byte_pos(v);
                                    dst[tail_idx[to]] ^= par[j];
                                }
                            }
                        }
                    }
                }
                BridgeColLut { user_offs, user_vals, tail_offs: tail_offs_set, tail_vals }
            })
            .collect();
        out.try_into().ok().unwrap()
    })
}

/// Apply the 20-byte frame-0 bridge delta directly using precomputed GF(2) linear tables
/// (assuming the baseline `user`/`rows_tail` was solved with `ldc[0..20] == 0`).
#[inline]
pub fn apply_bridge_delta_b20(b20: &[u8; 20], user: &mut [u8], rows_tail: &mut [u8]) {
    let luts = bridge_delta_lut();
    for (k, &v) in b20.iter().enumerate() {
        if v == 0 {
            continue;
        }
        let lut = &luts[k];
        let uv = &lut.user_vals[v as usize];
        for i in 0..5 {
            user[lut.user_offs[i]] ^= uv[i];
        }
        let nt = lut.tail_offs.len();
        let tv = &lut.tail_vals[v as usize * nt..][..nt];
        for (idx, &to) in lut.tail_offs.iter().enumerate() {
            rows_tail[to as usize] ^= tv[idx];
        }
    }
}

pub fn bridge_delta_info() -> &'static BridgeDeltaInfo {
    static INFO: OnceLock<BridgeDeltaInfo> = OnceLock::new();
    INFO.get_or_init(|| {
        let fx = fixers();
        let mut sectors = Vec::new();
        let mut cols = Vec::new();
        for s in 0..SECTORS {
            let mut touched = false;
            for j in 0..SECTOR_BYTES {
                let (u, v) = db_pos(s * SECTOR_BYTES + j);
                if u == 0 && v < 20 {
                    assert!(j < SECTOR_USER, "bridge touched EDC byte");
                    touched = true;
                    cols.push((s * SECTOR_BYTES + j) / LDC_K);
                }
            }
            if touched {
                sectors.push(s);
                for &o in &fx.offs[s] {
                    cols.push((s * SECTOR_BYTES + o) / LDC_K);
                }
            }
        }
        cols.sort_unstable();
        cols.dedup();
        BridgeDeltaInfo { sectors, cols }
    })
}

/// Apply the 20-byte frame-0 bridge delta (`ldc_wanted[0..20]` updated) onto baseline
/// `user[65536]` and `rows_tail[(496 - 430) * 155]` (covering frames `430..496`).
pub fn apply_bridge_delta(ldc_wanted: &[u8], _psn: u32, user: &mut [u8], rows_tail: &mut [u8]) {
    let b20: &[u8; 20] = ldc_wanted[..20].try_into().unwrap();
    apply_bridge_delta_b20(b20, user, rows_tail);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bridge_delta_matches_full_ecc() {
        let mut ldc = vec![0u8; FRAMES * LDC_COLS];
        for (i, b) in ldc[..DESIGN_FRAMES * LDC_COLS].iter_mut().enumerate() {
            *b = ((i * 73 + 19) & 0xFF) as u8;
        }
        for k in 0..20 {
            ldc[k] = 0;
        }
        for psn in [0x100000u32, 0x100020, 0x120000, 0x154320] {
            let user_base = solve_user(&ldc, psn);
            let rows_base = ecc_cluster(&user_base, psn, 0);
            let mut user_delta = user_base;
            let mut rows_tail_delta = rows_base[(DESIGN_FRAMES - 1) * FRAME_BYTES..FRAMES * FRAME_BYTES].to_vec();

            let mut ldc_new = ldc.clone();
            for k in 0..20 {
                ldc_new[k] = ((k * 137 + psn as usize + 5) & 0xFF) as u8;
            }
            apply_bridge_delta(&ldc_new, psn, &mut user_delta, &mut rows_tail_delta);

            let user_ref = solve_user(&ldc_new, psn);
            let rows_ref = ecc_cluster(&user_ref, psn, 0);
            assert_eq!(user_delta, user_ref, "user mismatch for psn 0x{:x}", psn);
            assert_eq!(
                rows_tail_delta,
                &rows_ref[(DESIGN_FRAMES - 1) * FRAME_BYTES..FRAMES * FRAME_BYTES],
                "rows_tail mismatch for psn 0x{:x}",
                psn
            );
        }
    }

    #[test]
    fn prepare_user_and_tail_matches_full() {
        let mut ldc = vec![0u8; FRAMES * LDC_COLS];
        for (i, b) in ldc[..DESIGN_FRAMES * LDC_COLS].iter_mut().enumerate() {
            *b = ((i * 97 + 31) & 0xFF) as u8;
        }
        for k in 0..20 {
            ldc[k] = 0;
        }
        let psn = 0x104320u32;
        let bis = bis_cluster(psn, 0);
        let user_ref = solve_user(&ldc, psn);
        let rows_ref = ecc_cluster(&user_ref, psn, 0);
        let (user_fast, tail_fast) = prepare_user_and_tail(&ldc, &bis, psn);
        assert_eq!(user_fast, user_ref);
        assert_eq!(tail_fast, &rows_ref[(DESIGN_FRAMES - 1) * FRAME_BYTES..FRAMES * FRAME_BYTES]);
    }
}
