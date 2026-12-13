//! Dynamic programme over DC blocks for a span of frames, with memoised
//! single-colour block transfer functions.

use crate::block::*;
use crate::consts::*;
use crate::prof::{self, count};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::sync::{Arc, OnceLock, RwLock};

#[derive(Clone, Debug)]
pub struct LockParams {
    pub g_m: i32,
    pub g_s: i32,
    pub rds_max: i32,
    pub emargin: i32,
    /// max boundary states kept per DC block
    pub keep: usize,
    /// boundary states worse than best - beam are dropped
    pub beam: f32,
    /// try to repair transitions that are not robust under peak / sum-of-squares drives
    pub repair: bool,
    /// score penalty for a transition that stays non-robust
    pub penalty: f32,
    pub sigma0: i32,
    /// phase bins per cycle used for memoisation
    pub phi_bins: u32,
    /// max transitions stored per memoised (block, start state)
    pub tkeep: usize,
    /// in-block beam (score units; 0 = exact block trellis)
    pub beam_in: f32,
    /// opt-in split-layer suffix memo for fixed-BIS blocks (7, 14, 21)
    pub bis_suffix: bool,
    /// opt-in coarse phase memoization for non-zero BIS blocks (0 = disabled)
    pub bis_phi_bins: u32,
    /// opt-in 2..4-block super-block memoization for BIS-free spans
    pub super_block: bool,
    /// coarse phase bins for split half-DC-blocks (0 = exact direct solve)
    pub split_phi_bins: u32,
}

impl Default for LockParams {
    fn default() -> Self {
        LockParams {
            g_m: 3,
            g_s: 0,
            rds_max: 12,
            emargin: 2,
            keep: 24,
            beam: 6.0,
            repair: true,
            penalty: 30.0,
            sigma0: 1,
            phi_bins: 128,
            tkeep: 12,
            beam_in: 0.0,
            bis_suffix: false,
            bis_phi_bins: 0,
            super_block: false,
            split_phi_bins: 0,
        }
    }
}

/// Target of one DC block inside a frame.
#[derive(Clone, Copy, Debug)]
pub struct BlockTarget {
    /// phase (cycles) of the grating at the centre of the block's first channel bit
    pub phase_b: f64,
    /// phase advance per channel bit (cycles)
    pub dphase: f64,
    /// quantised phase advance per channel bit (memoisation) and its reconstruction
    pub dbin: i32,
    pub dq: f64,
    /// true when the DC block switches patterns internally
    pub split: bool,
    /// first transition channel bit in 1..BLOCK_CBS (0 when uniform or bitmask mode)
    pub split_cb: u8,
    /// second transition channel bit in (split_cb + 1)..BLOCK_CBS for 3-segment A|B|A blocks (0 otherwise)
    pub split_cb2: u8,
    /// when `split && split_cb == 0`, bit k (0..69) selects pattern 2 vs pattern 1
    pub mask: u128,
    /// phase (cycles) at `split_cb` (when `split_cb > 0`) or channel bit 0 of pattern 2 (when `mask` mode)
    pub phase_b2: f64,
    /// phase advance per channel bit for the second pattern (used when `split == true`)
    pub dphase2: f64,
    pub dbin2: i32,
    pub dq2: f64,
    pub plain0: bool,
    pub plain1: bool,
}

impl BlockTarget {
    #[inline]
    pub fn uniform(phase_b: f64, dphase: f64, dbin: i32, dq: f64) -> Self {
        Self {
            phase_b,
            dphase,
            dbin,
            dq,
            split: false,
            split_cb: 0,
            split_cb2: 0,
            mask: 0,
            phase_b2: 0.0,
            dphase2: 0.0,
            dbin2: 0,
            dq2: 0.0,
            plain0: false,
            plain1: false,
        }
    }

    #[inline]
    pub fn with_plain(mut self, plain0: bool, plain1: bool) -> Self {
        self.plain0 = plain0;
        self.plain1 = plain1;
        self
    }

    #[inline]
    pub fn split_at(
        phase_b: f64,
        dphase: f64,
        dbin: i32,
        dq: f64,
        split_cb: u8,
        split_cb2: u8,
        phase_b2: f64,
        dphase2: f64,
        dbin2: i32,
        dq2: f64,
    ) -> Self {
        debug_assert!(split_cb > 0 && (split_cb as usize) < BLOCK_CBS);
        debug_assert!(split_cb2 == 0 || (split_cb2 > split_cb && (split_cb2 as usize) < BLOCK_CBS));
        Self {
            phase_b,
            dphase,
            dbin,
            dq,
            split: true,
            split_cb,
            split_cb2,
            mask: 0,
            phase_b2,
            dphase2,
            dbin2,
            dq2,
            plain0: false,
            plain1: false,
        }
    }

    #[inline]
    pub fn split(
        phase_b: f64,
        dphase: f64,
        dbin: i32,
        dq: f64,
        phase_b2: f64,
        dphase2: f64,
        dbin2: i32,
        dq2: f64,
    ) -> Self {
        Self::split_at(phase_b, dphase, dbin, dq, HALF_BLOCK_CBS as u8, 0, phase_b2, dphase2, dbin2, dq2)
    }

    #[inline]
    pub fn masked(
        phase_b: f64,
        dphase: f64,
        dbin: i32,
        dq: f64,
        mask: u128,
        phase_b2: f64,
        dphase2: f64,
        dbin2: i32,
        dq2: f64,
    ) -> Self {
        Self {
            phase_b,
            dphase,
            dbin,
            dq,
            split: true,
            split_cb: 0,
            split_cb2: 0,
            mask,
            phase_b2,
            dphase2,
            dbin2,
            dq2,
            plain0: false,
            plain1: false,
        }
    }
}

/// Target of one frame: per-DC-block grating phase and frequency.
#[derive(Clone, Copy, Debug)]
pub struct FrameJob {
    pub frame_no: usize,
    pub bis: [u8; 3],
    pub blocks: [BlockTarget; DC_PER_FRAME],
}

impl FrameJob {
    /// Uniform frame target: one pattern across all 28 DC blocks (with optional per-block phase offsets).
    pub fn uniform(frame_no: usize, bis: [u8; 3], phase0: f64, dphase: f64, boff: [f32; DC_PER_FRAME]) -> FrameJob {
        let (dbin, dq) = phase_bin(dphase);
        let mut blocks = [BlockTarget::uniform(0.0, dphase, dbin, dq); DC_PER_FRAME];
        for j in 0..DC_PER_FRAME {
            let cb0 = block_range(j).2;
            blocks[j].phase_b = phase0 + dphase * cb0 as f64 + boff[j] as f64;
        }
        FrameJob { frame_no, bis, blocks }
    }
}

#[derive(Clone, Copy)]
struct Trans {
    end: BState,
    score: f32,
    bits: u64,
    fail: u8,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct MemoKey {
    dbin: i32,
    phi: u16,
    kind: u8,
    sig: i8,
    start: u32,
}

impl Hash for MemoKey {
    // only affects bucket choice: equality stays field-wise, so this is exact
    fn hash<H: Hasher>(&self, h: &mut H) {
        h.write_u32(self.start);
        h.write_u32(self.dbin as u32);
        h.write_u32((self.phi as u32) | ((self.kind as u32) << 16) | ((self.sig as u8 as u32) << 24));
    }
}

/// multiply-xor hasher for the memo keys (SipHash was a measurable share of a lookup)
#[derive(Default)]
struct FastHasher(u64);

impl FastHasher {
    #[inline]
    fn mix(&mut self, v: u64) {
        self.0 = (self.0 ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
    }
}

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut x = self.0;
        x ^= x >> 33;
        x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        x ^= x >> 33;
        x
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.mix(b as u64);
        }
    }
    #[inline]
    fn write_u8(&mut self, v: u8) {
        self.mix(v as u64);
    }
    #[inline]
    fn write_u16(&mut self, v: u16) {
        self.mix(v as u64);
    }
    #[inline]
    fn write_u32(&mut self, v: u32) {
        self.mix(v as u64);
    }
    #[inline]
    fn write_u64(&mut self, v: u64) {
        self.mix(v);
    }
    #[inline]
    fn write_usize(&mut self, v: usize) {
        self.mix(v as u64);
    }
}

#[derive(Clone, Copy)]
struct Node {
    st: BState,
    score: f32,
    from: u32,
    bits: u64,
    fail: u8,
    step_len: u8,
    sup_idx: u32,
}

#[derive(Clone, Copy)]
struct SuperStep {
    bits: [u64; 4],
    fail: [u8; 4],
}

pub struct PlanOut {
    /// modulator input bits of every frame (DC bits included, as planned)
    pub frames: Vec<[u8; FRAME_IN_BITS]>,
    pub score: f32,
    pub end: BState,
    /// boundary state after the last DC word of every frame
    pub frame_ends: Vec<BState>,
    /// number of DC decisions that are not robust under every drive variant
    pub nonrobust: u32,
    pub fail_or: u8,
}

pub struct PlanLdcOut {
    pub score: f32,
    pub end: BState,
    pub st429: BState,
    pub dc430_mask: u32,
    pub nonrobust: u32,
    pub fail_or: u8,
}

const SHARDS: usize = 256;
const MAX_SHARED_BIS_PER_SHARD: usize = 8192;
type MemoMap = HashMap<MemoKey, Arc<[Trans]>, BuildHasherDefault<FastHasher>>;
type Shard = RwLock<MemoMap>;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct SufKey {
    dbin: i32,
    phi: u16,
    sk: u8,
    sig: i8,
    lp_sig: u64,
}

type BisSufMap = HashMap<SufKey, Arc<BisSuffixTable>, BuildHasherDefault<FastHasher>>;
type BisSufShard = RwLock<BisSufMap>;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct BisMemoKey {
    dbin: i32,
    phi: u16,
    sk: u8,
    bis_byte: u8,
    start: u32,
    lp_sig: u32,
}

type BisMemoMap = HashMap<BisMemoKey, Arc<[Trans]>, BuildHasherDefault<FastHasher>>;
type BisMemoShard = RwLock<BisMemoMap>;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct SuperKey {
    dbin: i32,
    phi: u16,
    kind: u8,
    len: u8,
    sig: i8,
    lp_sig: u32,
    start: u32,
}

#[derive(Clone, Copy)]
struct SuperTrans {
    end: BState,
    score: f32,
    bits: [u64; 4],
    fail: [u8; 4],
}

type SuperMemoMap = HashMap<SuperKey, Arc<[SuperTrans]>, BuildHasherDefault<FastHasher>>;
type SuperMemoShard = RwLock<SuperMemoMap>;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct SplitMemoKey {
    dbin0: i32,
    dbin1: i32,
    phi0: u8,
    phi1: u8,
    shape: u16,
    kind: u8,
    sig: i8,
    lp_sig: u32,
    start: u32,
}

const MAX_SHARED_SPLIT_PER_SHARD: usize = 16384;
type SplitMemoMap = HashMap<SplitMemoKey, Arc<[Trans]>, BuildHasherDefault<FastHasher>>;
type SplitMemoShard = RwLock<SplitMemoMap>;

/// Process-wide memo of block transfer functions, shared by all planner threads.
/// (All planners of one run use the same lock parameters.)
fn shared_memo() -> &'static Vec<Shard> {
    static M: OnceLock<Vec<Shard>> = OnceLock::new();
    M.get_or_init(|| (0..SHARDS).map(|_| RwLock::new(MemoMap::default())).collect())
}

fn shared_bis_suffix() -> &'static Vec<BisSufShard> {
    static S: OnceLock<Vec<BisSufShard>> = OnceLock::new();
    S.get_or_init(|| (0..SHARDS).map(|_| RwLock::new(BisSufMap::default())).collect())
}

fn shared_bis_memo() -> &'static Vec<BisMemoShard> {
    static B: OnceLock<Vec<BisMemoShard>> = OnceLock::new();
    B.get_or_init(|| (0..SHARDS).map(|_| RwLock::new(BisMemoMap::default())).collect())
}

fn shared_super_memo() -> &'static Vec<SuperMemoShard> {
    static U: OnceLock<Vec<SuperMemoShard>> = OnceLock::new();
    U.get_or_init(|| (0..SHARDS).map(|_| RwLock::new(SuperMemoMap::default())).collect())
}

fn shared_split_memo() -> &'static Vec<SplitMemoShard> {
    static P: OnceLock<Vec<SplitMemoShard>> = OnceLock::new();
    P.get_or_init(|| (0..SHARDS).map(|_| RwLock::new(SplitMemoMap::default())).collect())
}

#[inline]
fn hash_lp_sig32(lp: &LockParams) -> u32 {
    let mut h = FastHasher::default();
    h.write_u32(lp.g_m as u32);
    h.write_u32(lp.g_s as u32);
    h.write_u32(lp.rds_max as u32);
    h.write_u32(lp.emargin as u32);
    h.write_u32(lp.keep as u32);
    h.write_u32(lp.tkeep as u32);
    h.write_u32(lp.beam.to_bits());
    h.write_u32(lp.beam_in.to_bits());
    h.write_u32(lp.penalty.to_bits());
    h.write_u32(lp.phi_bins);
    h.write_u32(lp.bis_phi_bins);
    h.write_u32(lp.split_phi_bins);
    h.write_u32(lp.sigma0 as u32);
    h.write_u8(lp.repair as u8);
    let v = h.finish();
    (v ^ (v >> 32)) as u32
}

#[inline]
fn hash_lp_sig(lp: &LockParams) -> u64 {
    let mut h = FastHasher::default();
    h.write_u32(lp.g_m as u32);
    h.write_u32(lp.g_s as u32);
    h.write_u32(lp.rds_max as u32);
    h.write_u32(lp.emargin as u32);
    h.write_u32(lp.beam.to_bits());
    h.write_u32(lp.penalty.to_bits());
    h.write_u32(lp.phi_bins);
    h.write_u32(lp.sigma0 as u32);
    h.finish()
}

/// Shard by the block identity only, so that every start state of one block uses
/// the same lock (one read guard per block instead of one per boundary state).
#[inline]
fn shard_of_block(dbin: i32, phi: u16, kind: u8, sig: i8) -> usize {
    let mut x = (dbin as u32 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= ((phi as u64) << 32) | ((kind as u64) << 8) | (sig as u8 as u64);
    x = (x ^ (x >> 29)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    ((x ^ (x >> 32)) as usize) & (SHARDS - 1)
}

pub fn shared_memo_len() -> usize {
    shared_memo().iter().map(|s| s.read().unwrap().len()).sum()
}

pub struct Planner {
    pub lp: LockParams,
    /// use the process-wide memo instead of a private one
    pub shared: bool,
    /// parameters used for the first `direct_first` blocks of a plan (bridge after garbage)
    pub wide: Option<LockParams>,
    solver: BlockSolver,
    memo: MemoMap,
    bis_suf_memo: BisSufMap,
    bis_memo: BisMemoMap,
    super_memo: SuperMemoMap,
    split_memo: SplitMemoMap,
    merge: MergeTable,
    sup_merge: MergeTable,
    /// kept boundary nodes of the current plan, one flat arena (a Vec per block made
    /// ~12 000 allocations and tens of MB of slack capacity per cluster)
    arena: Vec<Node>,
    super_arena: Vec<SuperStep>,
    steps: Vec<(usize, u32)>,
    cand: Vec<Node>,
    next: Vec<Node>,
    mids_buf: Vec<MidPrefix>,
    suf_cand_buf: Vec<(BState, f32, u16, u16)>,
    pathbuf: PathInfo,
    pub memo_hits: u64,
    pub memo_miss: u64,
    pub direct: u64,
}

/// Small open-addressing map from packed boundary state to an index in the next layer.
/// (std HashMap with SipHash was ~13 % of the run: ~1.2 M lookups per cluster.)
/// Sized well above the largest boundary set seen (a few hundred); the table
/// lives in L1 at this size.
const MERGE_SLOTS: usize = 1024;

struct MergeTable {
    /// (generation << 32) | packed state
    entries: Box<[u64; MERGE_SLOTS]>,
    vals: Box<[u32; MERGE_SLOTS]>,
    cur: u32,
}

impl MergeTable {
    fn new() -> MergeTable {
        MergeTable { entries: Box::new([0u64; MERGE_SLOTS]), vals: Box::new([0u32; MERGE_SLOTS]), cur: 0 }
    }

    #[inline]
    fn begin(&mut self) {
        self.cur = self.cur.wrapping_add(1);
        if self.cur == 0 {
            self.entries.fill(0);
            self.cur = 1;
        }
    }

    /// Returns (index in `next`, is_new).  A new key is assigned `next_len`.
    #[inline]
    fn slot(&mut self, key: u32, next_len: usize) -> (usize, bool) {
        let mut i = (key.wrapping_mul(0x9E37_79B1) >> 20) as usize & (MERGE_SLOTS - 1);
        let tag = (self.cur as u64) << 32;
        let mut probes = 0usize;
        loop {
            let e = self.entries[i];
            if (e >> 32) as u32 != self.cur {
                self.entries[i] = tag | key as u64;
                self.vals[i] = next_len as u32;
                return (next_len, true);
            }
            if e as u32 == key {
                return (self.vals[i] as usize, false);
            }
            i = (i + 1) & (MERGE_SLOTS - 1);
            probes += 1;
            debug_assert!(probes < MERGE_SLOTS, "merge table overflow (boundary set too wide)");
        }
    }
}

#[inline]
fn fill_cbuf_slice(dst: &mut [f32], p0: f64, dp: f64) {
    let two_pi = std::f64::consts::TAU;
    let (mut s, mut c) = (two_pi * p0).sin_cos();
    let (sd, cd) = (two_pi * dp).sin_cos();
    for x in dst.iter_mut() {
        *x = c as f32;
        let nc = c * cd - s * sd;
        s = s * cd + c * sd;
        c = nc;
    }
}

#[inline]
fn fill_cbuf(cbuf: &mut [f32; BLOCK_CBS], p0: f64, dp: f64) {
    fill_cbuf_slice(cbuf, p0, dp);
}

#[inline]
fn fill_cbuf_split_at(
    cbuf: &mut [f32; BLOCK_CBS],
    p0: f64,
    dp0: f64,
    s1: usize,
    s2: usize,
    p1: f64,
    dp1: f64,
) {
    if s2 == 0 {
        fill_cbuf_slice(&mut cbuf[..s1], p0, dp0);
        fill_cbuf_slice(&mut cbuf[s1..], p1, dp1);
    } else {
        fill_cbuf_slice(&mut cbuf[..s1], p0, dp0);
        fill_cbuf_slice(&mut cbuf[s1..s2], p1, dp1);
        fill_cbuf_slice(&mut cbuf[s2..], p0 + dp0 * s2 as f64, dp0);
    }
}

const SPLIT_SLOTS_12: [(usize, usize); 12] = [
    (0, 5), (5, 11), (11, 17), (17, 23), (23, 28), (28, 34),
    (34, 40), (40, 46), (46, 51), (51, 57), (57, 63), (63, 69),
];

#[inline]
fn fill_cbuf_mask12(
    cbuf: &mut [f32; BLOCK_CBS],
    p0: f64,
    dp0: f64,
    p1: f64,
    dp1: f64,
    mask12: u16,
) {
    fill_cbuf(cbuf, p0, dp0);
    if mask12 == 0 {
        return;
    }
    let mut c1 = [0f32; BLOCK_CBS];
    fill_cbuf(&mut c1, p1, dp1);
    for (k, &(a, b)) in SPLIT_SLOTS_12.iter().enumerate() {
        if ((mask12 >> k) & 1) != 0 {
            cbuf[a..b].copy_from_slice(&c1[a..b]);
        }
    }
}

const SEAM_SUPPRESS_CBS: usize = 6;
const SEAM_SUPPRESS_GAMMA: f32 = 0.35;

fn apply_dark_suppress(
    cbuf: &mut [f32; BLOCK_CBS],
    is_dark: &[bool; BLOCK_CBS],
    p_bright: f64,
    dp_bright: f64,
) {
    if dp_bright <= 0.0 {
        return;
    }
    let two_pi = std::f64::consts::TAU;
    let (mut s, mut c) = (two_pi * p_bright).sin_cos();
    let (sd, cd) = (two_pi * dp_bright).sin_cos();
    for i in 0..BLOCK_CBS {
        if is_dark[i] {
            let lo = i.saturating_sub(SEAM_SUPPRESS_CBS);
            let hi = (i + SEAM_SUPPRESS_CBS).min(BLOCK_CBS - 1);
            if (lo..=hi).any(|m| !is_dark[m]) {
                cbuf[i] -= SEAM_SUPPRESS_GAMMA * (c as f32);
            }
        }
        let nc = c * cd - s * sd;
        s = s * cd + c * sd;
        c = nc;
    }
}

#[inline]
fn fill_cbuf_split_shape(
    cbuf: &mut [f32; BLOCK_CBS],
    p0: f64,
    dp0: f64,
    p1: f64,
    dp1: f64,
    shape: u16,
    plain0: bool,
    plain1: bool,
) {
    if shape == 0 {
        fill_cbuf(cbuf, p0, dp0);
        return;
    }
    if (shape & 0x8000) != 0 {
        let s1 = (shape & 0x7FFF) as usize;
        fill_cbuf_split_at(cbuf, p0, dp0, s1, 0, p1 + dp1 * s1 as f64, dp1);
        if plain0 ^ plain1 {
            let mut is_dark = [false; BLOCK_CBS];
            for k in 0..BLOCK_CBS {
                is_dark[k] = (k >= s1) ^ plain0;
            }
            let (pb, dpb) = if plain1 { (p0, dp0) } else { (p1, dp1) };
            apply_dark_suppress(cbuf, &is_dark, pb, dpb);
        }
    } else {
        fill_cbuf_mask12(cbuf, p0, dp0, p1, dp1, shape);
        if plain0 ^ plain1 {
            let mut is_dark = [false; BLOCK_CBS];
            for (slot_i, &(a, b)) in SPLIT_SLOTS_12.iter().enumerate() {
                let dark = (((shape >> slot_i) & 1) != 0) ^ plain0;
                for k in a..b {
                    is_dark[k] = dark;
                }
            }
            let (pb, dpb) = if plain1 { (p0, dp0) } else { (p1, dp1) };
            apply_dark_suppress(cbuf, &is_dark, pb, dpb);
        }
    }
}

#[inline]
fn fill_cbuf_target(cbuf: &mut [f32; BLOCK_CBS], bt: &BlockTarget) {
    if !bt.split {
        fill_cbuf(cbuf, bt.phase_b, bt.dphase);
    } else if bt.split_cb > 0 {
        fill_cbuf_split_at(
            cbuf,
            bt.phase_b,
            bt.dphase,
            bt.split_cb as usize,
            bt.split_cb2 as usize,
            bt.phase_b2,
            bt.dphase2,
        );
        if bt.plain0 ^ bt.plain1 {
            let s1 = bt.split_cb as usize;
            let s2 = bt.split_cb2 as usize;
            let mut is_dark = [false; BLOCK_CBS];
            for k in 0..BLOCK_CBS {
                let is_1 = if s2 == 0 { k >= s1 } else { k >= s1 && k < s2 };
                is_dark[k] = is_1 ^ bt.plain0;
            }
            let (pb, dpb) = if bt.plain1 {
                (bt.phase_b, bt.dphase)
            } else {
                (bt.phase_b2 - bt.dphase2 * (bt.split_cb as f64), bt.dphase2)
            };
            apply_dark_suppress(cbuf, &is_dark, pb, dpb);
        }
    } else {
        fill_cbuf(cbuf, bt.phase_b, bt.dphase);
        let mut c1 = [0f32; BLOCK_CBS];
        fill_cbuf(&mut c1, bt.phase_b2, bt.dphase2);
        for k in 0..BLOCK_CBS {
            if ((bt.mask >> k) & 1) != 0 {
                cbuf[k] = c1[k];
            }
        }
        if bt.plain0 ^ bt.plain1 {
            let mut is_dark = [false; BLOCK_CBS];
            for k in 0..BLOCK_CBS {
                is_dark[k] = (((bt.mask >> k) & 1) != 0) ^ bt.plain0;
            }
            let (pb, dpb) = if bt.plain1 {
                (bt.phase_b, bt.dphase)
            } else {
                (bt.phase_b2, bt.dphase2)
            };
            apply_dark_suppress(cbuf, &is_dark, pb, dpb);
        }
    }
}

const DELTA_BIN: f64 = 5e-4;

/// (dbin, dq) pair used as the memo key / reconstructed phase advance of a frame.
pub fn phase_bin(dphase: f64) -> (i32, f64) {
    let dbin = (dphase.ln() / DELTA_BIN).round() as i32;
    (dbin, (dbin as f64 * DELTA_BIN).exp())
}

/// stream bit range [b0, b1) of block j and its first channel bit inside the frame
#[inline]
fn block_range(j: usize) -> (usize, usize, usize) {
    if j == 0 {
        (0, 26, 0)
    } else {
        let b0 = 26 + 46 * (j - 1);
        (b0, b0 + 46, SYNC_CBS + b0 * 3 / 2)
    }
}

#[inline]
fn sync_bits_for_order(sync_id: usize, terminated: bool) -> [u8; SYNC_CBS] {
    let mut s = [0u8; SYNC_CBS];
    s[0] = terminated as u8;
    s[1..24].copy_from_slice(&SYNC_BODY_TAIL);
    s[24..30].copy_from_slice(&SYNC_ID[sync_id]);
    s
}

impl Planner {
    pub fn new(lp: LockParams) -> Planner {
        Planner {
            lp,
            shared: false,
            wide: None,
            solver: BlockSolver::new(),
            memo: MemoMap::default(),
            bis_suf_memo: BisSufMap::default(),
            bis_memo: BisMemoMap::default(),
            super_memo: SuperMemoMap::default(),
            split_memo: SplitMemoMap::default(),
            merge: MergeTable::new(),
            sup_merge: MergeTable::new(),
            arena: Vec::with_capacity(1 << 15),
            super_arena: Vec::with_capacity(1 << 13),
            steps: Vec::with_capacity(1 << 13),
            cand: Vec::with_capacity(4096),
            next: Vec::with_capacity(512),
            mids_buf: Vec::with_capacity(MAX_MID_PREF),
            suf_cand_buf: Vec::with_capacity(256),
            pathbuf: PathInfo::new(),
            memo_hits: 0,
            memo_miss: 0,
            direct: 0,
        }
    }

    fn get_or_build_bis_suffix(&mut self, lp: &LockParams, key: SufKey, dq: f64) -> Arc<BisSuffixTable> {
        if let Some(t) = self.bis_suf_memo.get(&key) {
            return Arc::clone(t);
        }
        if self.shared {
            let sh_idx = shard_of_block(key.dbin, key.phi, 20 + key.sk, key.sig);
            let sh = &shared_bis_suffix()[sh_idx];
            if let Some(t) = sh.read().unwrap().get(&key) {
                let t = Arc::clone(t);
                if self.bis_suf_memo.len() < 16_384 {
                    self.bis_suf_memo.insert(key, Arc::clone(&t));
                }
                return t;
            }
            let mut c = [0f32; BLOCK_CBS];
            fill_cbuf(&mut c, key.phi as f64 / lp.phi_bins as f64, dq);
            let t = Arc::new(self.solver.build_suffix_table_for_phi(
                lp.g_m,
                lp.g_s,
                lp.rds_max.min(12),
                lp.emargin,
                lp.beam + lp.penalty + 4.0,
                lp.sigma0,
                key.sk as usize,
                &c,
            ));
            sh.write().unwrap().insert(key, Arc::clone(&t));
            if self.bis_suf_memo.len() < 16_384 {
                self.bis_suf_memo.insert(key, Arc::clone(&t));
            }
            t
        } else {
            let mut c = [0f32; BLOCK_CBS];
            fill_cbuf(&mut c, key.phi as f64 / lp.phi_bins as f64, dq);
            let t = Arc::new(self.solver.build_suffix_table_for_phi(
                lp.g_m,
                lp.g_s,
                lp.rds_max.min(12),
                lp.emargin,
                lp.beam + lp.penalty + 4.0,
                lp.sigma0,
                key.sk as usize,
                &c,
            ));
            if self.bis_suf_memo.len() < 16_384 {
                self.bis_suf_memo.insert(key, Arc::clone(&t));
            }
            t
        }
    }

    pub fn memo_len(&self) -> usize {
        self.memo.len()
    }

    /// Solve one block from a single start state, verify every transition
    /// against all drive variants and repair when possible.
    fn transfer(
        &mut self,
        lp: &LockParams,
        c: &[f32],
        sync: Option<[u8; SYNC_CBS]>,
        fixed: &[u8],
        sig: i32,
        start: BState,
        end_req: Option<BState>,
        end_level: Option<i32>,
    ) -> Vec<Trans> {
        let _tt = prof::timer(&prof::T_TRANSFER);
        count(&prof::N_TRANSFER);
        let lp = lp.clone();
        let m2_in = if start.m2 == NO_M2 { None } else { Some(start.m2 as i32) };
        let spec = BlockSpec {
            c,
            sync,
            fixed,
            sig,
            gm: lp.g_m,
            gs: lp.g_s,
            rds_max: lp.rds_max,
            cap: None,
            m2_in,
            emargin: lp.emargin,
            end_req,
            end_level,
            beam: lp.beam_in,
        };
        {
            let _tsc = prof::timer(&prof::T_SCALL_XFER);
            count(&prof::N_SCALL_XFER);
            self.solver.solve(&spec, &[(start, 0.0)]);
        }
        self.solver.ends.sort_unstable_by(|x, y| y.score.total_cmp(&x.score));
        let mut out: Vec<Trans> = Vec::with_capacity(self.solver.ends.len());
        let best = self.solver.ends.first().map_or(f32::NEG_INFINITY, |e| e.score);
        let mut b_clean = f32::NEG_INFINITY;
        let mut todo: Vec<(BState, usize)> = Vec::new();
        for (k, e) in self.solver.ends.iter().enumerate() {
            if e.score < best - 2.0 * lp.beam || e.score < b_clean - lp.beam {
                break;
            }
            let _tp = prof::timer(&prof::T_PATH);
            count(&prof::N_PATH);
            self.solver.path_into(k, &mut self.pathbuf);
            let p = &self.pathbuf;
            let fail = match m2_in {
                Some(m2) => fail_mask(m2, &p),
                None => 0,
            };
            if fail == 0 {
                b_clean = b_clean.max(e.score);
            } else if lp.repair {
                todo.push((e.st, out.len()));
            }
            out.push(Trans { end: e.st, score: e.score, bits: p.bits, fail });
        }
        // repair: forbid RDS beyond the incoming mirror point (sufficient for every criterion)
        if let Some(m2) = m2_in {
            for (st, oi) in todo {
                if out[oi].score < b_clean - lp.beam {
                    continue;
                }
                let side = if m2 > 0 { 1 } else { -1 };
                for extra in [1, 0] {
                    let spec = BlockSpec {
                        c,
                        sync,
                        fixed,
                        sig,
                        gm: lp.g_m,
                        gs: lp.g_s,
                        rds_max: lp.rds_max,
                        cap: Some((side, m2.abs() / 2 + extra)),
                        m2_in,
                        emargin: lp.emargin,
                        end_req: Some(st),
                        end_level,
                        beam: 0.0,
                    };
                    self.solver.solve(&spec, &[(start, 0.0)]);
                    if self.solver.ends.is_empty() {
                        continue;
                    }
                    let p = self.solver.path(0);
                    let fail = fail_mask(m2, &p);
                    if fail == 0 {
                        let sc = self.solver.ends[0].score;
                        b_clean = b_clean.max(sc);
                        out[oi] = Trans { end: st, score: sc, bits: p.bits, fail: 0 };
                        break;
                    }
                }
            }
        }
        for t in out.iter_mut() {
            if t.fail != 0 {
                t.score -= lp.penalty;
            }
        }
        let best = out.iter().fold(f32::NEG_INFINITY, |b, t| b.max(t.score));
        out.retain(|t| t.score >= best - lp.beam);
        if out.len() > lp.tkeep {
            out.sort_unstable_by(|x, y| y.score.partial_cmp(&x.score).unwrap());
            out.truncate(lp.tkeep);
        }
        out.shrink_to_fit();
        out
    }

    fn get_memo_trans(
        &mut self,
        lp: &LockParams,
        dbin: i32,
        dq: f64,
        phi: u16,
        kind: u8,
        sig: i32,
        sync: Option<[u8; SYNC_CBS]>,
        fixed: &[u8],
        end_level: Option<i32>,
        start: BState,
    ) -> Arc<[Trans]> {
        let key = MemoKey { dbin, phi, kind, sig: sig as i8, start: start.pack() };
        if let Some(t) = self.memo.get(&key) {
            count(&prof::N_MEMO_HIT);
            self.memo_hits += 1;
            return Arc::clone(t);
        }
        if self.shared {
            let sh_idx = shard_of_block(dbin, phi, kind, sig as i8);
            let sh = &shared_memo()[sh_idx];
            if let Some(t) = sh.read().unwrap().get(&key).map(Arc::clone) {
                count(&prof::N_MEMO_HIT);
                self.memo_hits += 1;
                if self.memo.len() < 262_144 {
                    self.memo.insert(key, Arc::clone(&t));
                }
                return t;
            }
            count(&prof::N_MEMO_MISS);
            let mut cbuf = [0f32; BLOCK_CBS];
            fill_cbuf(&mut cbuf, phi as f64 / lp.phi_bins as f64, dq);
            let t: Arc<[Trans]> = Arc::from(self.transfer(lp, &cbuf, sync, fixed, sig, start, None, end_level));
            sh.write().unwrap().insert(key, Arc::clone(&t));
            if self.memo.len() < 262_144 {
                self.memo.insert(key, Arc::clone(&t));
            }
            self.memo_miss += 1;
            t
        } else {
            count(&prof::N_MEMO_MISS);
            let mut cbuf = [0f32; BLOCK_CBS];
            fill_cbuf(&mut cbuf, phi as f64 / lp.phi_bins as f64, dq);
            let t: Arc<[Trans]> = Arc::from(self.transfer(lp, &cbuf, sync, fixed, sig, start, None, end_level));
            self.memo.insert(key, Arc::clone(&t));
            self.memo_miss += 1;
            t
        }
    }

    fn build_super_trans(
        &mut self,
        lp: &LockParams,
        dbin: i32,
        dq: f64,
        phi0: u16,
        skind: u8,
        len: usize,
        sig0: i32,
        start: BState,
    ) -> Arc<[SuperTrans]> {
        #[derive(Clone, Copy)]
        struct SupState {
            st: BState,
            score: f32,
            bits: [u64; 4],
            fail: [u8; 4],
        }

        let is_sync0 = (1..=7).contains(&skind);
        let is_end_frame = skind == 8;
        let nphi = lp.phi_bins as f64;
        let base_phase = phi0 as f64 / nphi;
        let free46 = [2u8; 46];
        let mut cur_s = vec![SupState { st: start, score: 0.0, bits: [0; 4], fail: [0; 4] }];
        let mut next_s: Vec<SupState> = Vec::with_capacity(lp.keep * 4);

        for k in 0..len {
            let sig_k = if k % 2 == 0 { sig0 } else { -sig0 };
            let pb_k = base_phase + (k * BLOCK_CBS) as f64 * dq;
            let phi_k = ((pb_k.rem_euclid(1.0) * nphi).round() as u32 % lp.phi_bins) as u16;
            let kind_k = if k == 0 && is_sync0 {
                skind
            } else if k + 1 == len && is_end_frame {
                12
            } else {
                0
            };
            let sync_k = if k == 0 && is_sync0 { Some(sync_bits_for_order((skind - 1) as usize, false)) } else { None };
            let end_level_k = if k + 1 == len && is_end_frame { Some(-sig_k) } else { None };
            let fixed_k = if k == 0 && is_sync0 { &free46[..26] } else { &free46[..] };

            self.sup_merge.begin();
            next_s.clear();
            let mut best = f32::NEG_INFINITY;
            for s in &cur_s {
                let ts = self.get_memo_trans(lp, dbin, dq, phi_k, kind_k, sig_k, sync_k, fixed_k, end_level_k, s.st);
                for tr in ts.iter() {
                    let sc = s.score + tr.score;
                    let (mi, is_new) = self.sup_merge.slot(tr.end.pack(), next_s.len());
                    let mut cand = SupState { st: tr.end, score: sc, bits: s.bits, fail: s.fail };
                    cand.bits[k] = tr.bits;
                    cand.fail[k] = tr.fail;
                    if is_new {
                        next_s.push(cand);
                    } else if sc > next_s[mi].score {
                        next_s[mi] = cand;
                    }
                    if sc > best {
                        best = sc;
                    }
                }
            }
            if next_s.is_empty() {
                return Arc::from(Vec::new());
            }
            next_s.retain(|s| s.score >= best - lp.beam);
            let lim = if k + 1 < len { lp.keep } else { lp.tkeep };
            if next_s.len() > lim {
                next_s.sort_unstable_by(|x, y| y.score.partial_cmp(&x.score).unwrap());
                next_s.truncate(lim);
            }
            std::mem::swap(&mut cur_s, &mut next_s);
        }

        let out: Vec<SuperTrans> =
            cur_s.into_iter().map(|s| SuperTrans { end: s.st, score: s.score, bits: s.bits, fail: s.fail }).collect();
        Arc::from(out)
    }

    fn transfer_bis(
        &mut self,
        lp: &LockParams,
        cbuf: &[f32; BLOCK_CBS],
        fixed: &[u8],
        sig: i32,
        start: BState,
        sk: usize,
        dbin: i32,
        dq: f64,
        phi_b: u16,
    ) -> Vec<Trans> {
        if lp.bis_suffix && lp.rds_max <= 12 {
            let nphi_b = lp.bis_phi_bins as f64;
            let phi_suf = ((phi_b as f64 / nphi_b) * lp.phi_bins as f64).round() as u32 % lp.phi_bins;
            let suf_key = SufKey { dbin, phi: phi_suf as u16, sk: sk as u8, sig: sig as i8, lp_sig: hash_lp_sig(lp) };
            let suf_table = self.get_or_build_bis_suffix(lp, suf_key, dq);
            let spec = BlockSpec {
                c: cbuf,
                sync: None,
                fixed,
                sig,
                gm: lp.g_m,
                gs: lp.g_s,
                rds_max: lp.rds_max,
                cap: None,
                m2_in: if start.m2 == NO_M2 { None } else { Some(start.m2 as i32) },
                emargin: lp.emargin,
                end_req: None,
                end_level: None,
                beam: lp.beam_in,
            };
            let l_split = BIS_SPLIT_L[sk];
            let mid_thr_margin = (lp.beam + 6.0).max(12.0);
            let mut mids = std::mem::take(&mut self.mids_buf);
            let p0_opt = self.solver.solve_prefix_compact(&spec, &[(start, 0.0)], l_split, mid_thr_margin, &mut mids);
            let j = (sk + 1) * 7;
            if p0_opt == Some((j & 1) as i32) && !mids.is_empty() {
                self.sup_merge.begin();
                self.suf_cand_buf.clear();
                for (mi, mp) in mids.iter().enumerate() {
                    for (ki, suf) in suf_table.entries_for(mp.mid_st).iter().enumerate() {
                        let tot_sc = mp.score + suf.score;
                        let (si, is_new) = self.sup_merge.slot(suf.end.pack(), self.suf_cand_buf.len());
                        let item = (suf.end, tot_sc, mi as u16, ki as u16);
                        if is_new {
                            self.suf_cand_buf.push(item);
                        } else if tot_sc > self.suf_cand_buf[si].1 {
                            self.suf_cand_buf[si] = item;
                        }
                    }
                }
                if !self.suf_cand_buf.is_empty() {
                    self.suf_cand_buf.sort_unstable_by(|x, y| y.1.total_cmp(&x.1));
                    let best_e = self.suf_cand_buf[0].1;
                    let suf_nbits = 46 - 2 * l_split;
                    let mut out: Vec<Trans> = Vec::with_capacity(self.suf_cand_buf.len().min(lp.tkeep * 2));
                    let mut b_clean = f32::NEG_INFINITY;
                    let mut repairs: Vec<(usize, BState)> = Vec::new();
                    for &(est, tot_sc, mi, ki) in &self.suf_cand_buf {
                        if tot_sc < best_e - lp.beam - lp.penalty || tot_sc < b_clean - lp.beam {
                            break;
                        }
                        let mp = &mids[mi as usize];
                        let suf = &suf_table.entries_for(mp.mid_st)[ki as usize];
                        let bits = ((mp.bits_pre as u64) << suf_nbits) | suf.bits_suf;
                        let fail = if start.m2 == NO_M2 { 0 } else { combined_fail_mask(start.m2 as i32, mp, suf) };
                        if fail == 0 {
                            b_clean = b_clean.max(tot_sc);
                        } else if lp.repair {
                            repairs.push((out.len(), est));
                        }
                        out.push(Trans { end: est, score: tot_sc, bits, fail });
                    }
                    if start.m2 != NO_M2 {
                        let m2 = start.m2 as i32;
                        let side = if m2 > 0 { 1 } else { -1 };
                        for (oi, est) in repairs {
                            if out[oi].score < b_clean - lp.beam {
                                out[oi].score -= lp.penalty;
                                continue;
                            }
                            for extra in [1, 0] {
                                let rspec = BlockSpec {
                                    c: cbuf,
                                    sync: None,
                                    fixed,
                                    sig,
                                    gm: lp.g_m,
                                    gs: lp.g_s,
                                    rds_max: lp.rds_max,
                                    cap: Some((side, m2.abs() / 2 + extra)),
                                    m2_in: Some(m2),
                                    emargin: lp.emargin,
                                    end_req: Some(est),
                                    end_level: None,
                                    beam: 0.0,
                                };
                                self.solver.solve(&rspec, &[(start, 0.0)]);
                                if self.solver.ends.is_empty() {
                                    continue;
                                }
                                self.solver.path_into(0, &mut self.pathbuf);
                                let p = &self.pathbuf;
                                if fail_mask(m2, p) == 0 {
                                    let sc = self.solver.ends[0].score;
                                    b_clean = b_clean.max(sc);
                                    out[oi] = Trans { end: est, score: sc, bits: p.bits, fail: 0 };
                                    break;
                                }
                            }
                            if out[oi].fail != 0 {
                                out[oi].score -= lp.penalty;
                            }
                        }
                    }
                    let best = out.iter().fold(f32::NEG_INFINITY, |b, t| b.max(t.score));
                    out.retain(|t| t.score >= best - lp.beam);
                    if out.len() > lp.tkeep {
                        out.sort_unstable_by(|x, y| y.score.partial_cmp(&x.score).unwrap());
                        out.truncate(lp.tkeep);
                    }
                    out.shrink_to_fit();
                    self.mids_buf = mids;
                    return out;
                }
            }
            self.mids_buf = mids;
        }
        self.transfer(lp, cbuf, None, fixed, sig, start, None, None)
    }

    /// Plan `jobs.len()` consecutive frames starting from `start`.
    /// `direct_first`: number of leading blocks solved directly with all boundary states at
    /// once and with the `wide` parameters (bridge after uncontrolled data).
    /// `free_first_sign`: let the first block end with either sign of the mirror point and
    /// solve the second block per start state with the exact test (bridge fallback).
    pub fn plan(
        &mut self,
        jobs: &[FrameJob],
        start: BState,
        end_req: Option<BState>,
        direct_first: usize,
        free_first_sign: bool,
    ) -> Option<PlanOut> {
        self.plan_range(jobs, start, end_req, direct_first, free_first_sign, 0, jobs.len() * DC_PER_FRAME)
    }

    /// Like `plan`, but only for DC blocks [bfirst, bend) (absolute block index = 28*frame + j).
    /// Bits of blocks outside the range are left zero.
    fn plan_range_dp(
        &mut self,
        jobs: &[FrameJob],
        start: BState,
        end_req: Option<BState>,
        direct_first: usize,
        free_first_sign: bool,
        bfirst: usize,
        bend: usize,
    ) -> Option<u32> {
        let lp_std = self.lp.clone();
        let lp_wide = self.wide.clone().unwrap_or_else(|| lp_std.clone());
        let lp_sig = hash_lp_sig32(&lp_std);
        let nb = bend;
        let mut arena = std::mem::take(&mut self.arena);
        let mut super_arena = std::mem::take(&mut self.super_arena);
        let mut steps = std::mem::take(&mut self.steps);
        let mut cand = std::mem::take(&mut self.cand);
        let mut next = std::mem::take(&mut self.next);
        arena.clear();
        super_arena.clear();
        steps.clear();
        cand.clear();
        next.clear();
        arena.push(Node { st: start, score: 0.0, from: 0, bits: 0, fail: 0, step_len: 1, sup_idx: 0 });
        let mut cur_start = 0u32;
        let mut cbuf = [0f32; BLOCK_CBS];
        let mut b = bfirst;
        while b < nb {
            let (f, j) = (b / DC_PER_FRAME, b % DC_PER_FRAME);
            let lp = if b - bfirst < direct_first { &lp_wide } else { &lp_std };
            let job = &jobs[f];
            let bt = &job.blocks[j];
            let sig = if j % 2 == 0 { lp.sigma0 } else { -lp.sigma0 };
            let cur = &arena[cur_start as usize..];
            let small_merge = cur.len() * lp.tkeep <= 32;
            if !small_merge {
                self.merge.begin();
            }
            next.clear();
            let mut best = f32::NEG_INFINITY;
            let mut step_len = 1usize;

            // ---- B3: 2..4-block Super-Block Memoization ----
            let mut used_super = false;
            if lp.super_block
                && !bt.split
                && b - bfirst >= direct_first
                && !(free_first_sign && b - bfirst <= 1)
                && j != 7
                && j != 14
                && j != 21
            {
                let max_len = 4.min(nb - b).min(DC_PER_FRAME - j);
                let mut len = 1usize;
                while len < max_len {
                    let jk = j + len;
                    if jk == 7 || jk == 14 || jk == 21 {
                        break;
                    }
                    let bk = &job.blocks[jk];
                    let exp_pb = bt.phase_b + bt.dphase * (len * BLOCK_CBS) as f64;
                    if bk.split || bk.dbin != bt.dbin || (bk.phase_b - exp_pb).abs() >= 1e-4 {
                        break;
                    }
                    len += 1;
                }
                if len >= 2 && (b + len < nb || end_req.is_none()) {
                    used_super = true;
                    step_len = len;
                    let dbin = bt.dbin;
                    let dq = bt.dq;
                    let nphi = lp.phi_bins as f64;
                    let phi0 = ((bt.phase_b.rem_euclid(1.0) * nphi).round() as u32 % lp.phi_bins) as u16;
                    let skind: u8 = if j == 0 {
                        1 + SYNC_ORDER[job.frame_no % FRAMES_PER_AU]
                    } else if j + len == DC_PER_FRAME {
                        8
                    } else {
                        0
                    };
                    let sh_idx = shard_of_block(dbin, phi0, 40 + skind, sig as i8);
                    macro_rules! offer_super {
                        ($sc0:expr, $from:expr, $ts:expr) => {{
                            for x in $ts.iter() {
                                let sc = $sc0 + x.score;
                                if small_merge {
                                    if let Some(mi) = next.iter().position(|y| y.st == x.end) {
                                        if sc > next[mi].score {
                                            let sup_idx = super_arena.len() as u32;
                                            super_arena.push(SuperStep { bits: x.bits, fail: x.fail });
                                            next[mi] = Node {
                                                st: x.end,
                                                score: sc,
                                                from: $from,
                                                bits: 0,
                                                fail: 0,
                                                step_len: len as u8,
                                                sup_idx,
                                            };
                                            if sc > best {
                                                best = sc;
                                            }
                                        }
                                    } else {
                                        let sup_idx = super_arena.len() as u32;
                                        super_arena.push(SuperStep { bits: x.bits, fail: x.fail });
                                        next.push(Node {
                                            st: x.end,
                                            score: sc,
                                            from: $from,
                                            bits: 0,
                                            fail: 0,
                                            step_len: len as u8,
                                            sup_idx,
                                        });
                                        if sc > best {
                                            best = sc;
                                        }
                                    }
                                } else {
                                    let (mi, is_new) = self.merge.slot(x.end.pack(), next.len());
                                    if is_new || sc > next[mi].score {
                                        let sup_idx = super_arena.len() as u32;
                                        super_arena.push(SuperStep { bits: x.bits, fail: x.fail });
                                        let node = Node {
                                            st: x.end,
                                            score: sc,
                                            from: $from,
                                            bits: 0,
                                            fail: 0,
                                            step_len: len as u8,
                                            sup_idx,
                                        };
                                        if is_new {
                                            next.push(node);
                                        } else {
                                            next[mi] = node;
                                        }
                                        if sc > best {
                                            best = sc;
                                        }
                                    }
                                }
                            }
                        }};
                    }
                    for (idx, n) in cur.iter().enumerate() {
                        let skey = SuperKey {
                            dbin,
                            phi: phi0,
                            kind: skind,
                            len: len as u8,
                            sig: sig as i8,
                            lp_sig,
                            start: n.st.pack(),
                        };
                        if let Some(ts) = self.super_memo.get(&skey) {
                            count(&prof::N_MEMO_HIT);
                            self.memo_hits += 1;
                            offer_super!(n.score, idx as u32, ts);
                            continue;
                        }
                        if self.shared {
                            let sh = &shared_super_memo()[sh_idx];
                            let g = sh.read().unwrap();
                            if let Some(ts) = g.get(&skey) {
                                let ts = Arc::clone(ts);
                                drop(g);
                                count(&prof::N_MEMO_HIT);
                                self.memo_hits += 1;
                                if self.super_memo.len() < 131_072 {
                                    self.super_memo.insert(skey, Arc::clone(&ts));
                                }
                                offer_super!(n.score, idx as u32, &ts);
                                continue;
                            }
                            drop(g);
                            count(&prof::N_MEMO_MISS);
                            let ts = self.build_super_trans(lp, dbin, dq, phi0, skind, len, sig, n.st);
                            sh.write().unwrap().insert(skey, Arc::clone(&ts));
                            if self.super_memo.len() < 131_072 {
                                self.super_memo.insert(skey, Arc::clone(&ts));
                            }
                            self.memo_miss += 1;
                            offer_super!(n.score, idx as u32, &ts);
                        } else {
                            count(&prof::N_MEMO_MISS);
                            let ts = self.build_super_trans(lp, dbin, dq, phi0, skind, len, sig, n.st);
                            self.super_memo.insert(skey, Arc::clone(&ts));
                            self.memo_miss += 1;
                            offer_super!(n.score, idx as u32, &ts);
                        }
                    }
                }
            }

            if !used_super {
                let (b0, b1, _cb0) = block_range(j);
                let last = b == nb - 1;
                let ereq = if last { end_req } else { None };
                let end_level = if j == DC_PER_FRAME - 1 { Some(-sig) } else { None };
                // fixed bits (BIS)
                let mut fixed = [2u8; 46];
                let mut bis_nonzero = false;
                let mut bis_here = false;
                for (e, &bp) in BIS_BYTE_POS.iter().enumerate() {
                    for k in 0..8 {
                        let s = stream_of_data(bp * 8 + k);
                        if s >= b0 && s < b1 {
                            fixed[s - b0] = (job.bis[e] >> (7 - k)) & 1;
                            bis_here = true;
                            bis_nonzero |= job.bis[e] != 0;
                        }
                    }
                }
                let fixed = &fixed[..b1 - b0];
                let sync = if j == 0 { Some(sync_bits(job.frame_no, false)) } else { None };
                let phase_b = bt.phase_b;
                let memoizable = b - bfirst >= direct_first
                    && !bt.split
                    && !bis_nonzero
                    && ereq.is_none()
                    && !(free_first_sign && b - bfirst == 1);
                let bis_memoizable = !memoizable
                    && !bt.split
                    && lp.bis_phi_bins > 0
                    && bis_nonzero
                    && (j == 7 || j == 14 || j == 21)
                    && ereq.is_none()
                    && b - bfirst >= direct_first
                    && !(free_first_sign && b - bfirst == 1);
                let split_memoizable = bt.split
                    && lp.split_phi_bins > 0
                    && !bis_nonzero
                    && ereq.is_none()
                    && b - bfirst >= direct_first
                    && !(free_first_sign && b - bfirst == 1);
                cand.clear();

                macro_rules! offer_memo {
                    ($sc0:expr, $from:expr, $t:expr) => {{
                        for x in $t.iter() {
                            let sc = $sc0 + x.score;
                            let node = Node {
                                st: x.end,
                                score: sc,
                                from: $from,
                                bits: x.bits,
                                fail: x.fail,
                                step_len: 1,
                                sup_idx: 0,
                            };
                            if small_merge {
                                if let Some(mi) = next.iter().position(|y| y.st == x.end) {
                                    if sc > next[mi].score {
                                        next[mi] = node;
                                    }
                                } else {
                                    next.push(node);
                                }
                            } else {
                                let (mi, new) = self.merge.slot(x.end.pack(), next.len());
                                if new {
                                    next.push(node);
                                } else if sc > next[mi].score {
                                    next[mi] = node;
                                }
                            }
                            if sc > best {
                                best = sc;
                            }
                        }
                    }};
                }

                if bis_memoizable {
                    let sk = (j / 7 - 1) as u8;
                    let bis_byte = job.bis[sk as usize];
                    let dbin = bt.dbin;
                    let dq = bt.dq;
                    let nphi_b = lp.bis_phi_bins as f64;
                    let phi_b = ((phase_b.rem_euclid(1.0) * nphi_b).round() as u32 % lp.bis_phi_bins) as u16;
                    let mut have_c = false;
                    let sh_idx = shard_of_block(dbin, phi_b, 30 + sk, bis_byte as i8);
                    for (idx, n) in cur.iter().enumerate() {
                        let bkey = BisMemoKey { dbin, phi: phi_b, sk, bis_byte, start: n.st.pack(), lp_sig };
                        if let Some(t) = self.bis_memo.get(&bkey) {
                            count(&prof::N_MEMO_HIT);
                            self.memo_hits += 1;
                            offer_memo!(n.score, idx as u32, t);
                            continue;
                        }
                        if self.shared {
                            let sh = &shared_bis_memo()[sh_idx];
                            let g = sh.read().unwrap();
                            if let Some(t) = g.get(&bkey) {
                                let t = Arc::clone(t);
                                drop(g);
                                count(&prof::N_MEMO_HIT);
                                self.memo_hits += 1;
                                if self.bis_memo.len() < 262_144 {
                                    self.bis_memo.insert(bkey, Arc::clone(&t));
                                }
                                offer_memo!(n.score, idx as u32, &t);
                                continue;
                            }
                            drop(g);
                            count(&prof::N_MEMO_MISS);
                            if !have_c {
                                fill_cbuf(&mut cbuf, phi_b as f64 / nphi_b, dq);
                                have_c = true;
                            }
                            let t: Arc<[Trans]> =
                                Arc::from(self.transfer_bis(lp, &cbuf, fixed, sig, n.st, sk as usize, dbin, dq, phi_b));
                            let mut w = sh.write().unwrap();
                            if w.len() < MAX_SHARED_BIS_PER_SHARD {
                                w.insert(bkey, Arc::clone(&t));
                            }
                            drop(w);
                            if self.bis_memo.len() < 262_144 {
                                self.bis_memo.insert(bkey, Arc::clone(&t));
                            }
                            self.memo_miss += 1;
                            offer_memo!(n.score, idx as u32, &t);
                        } else {
                            count(&prof::N_MEMO_MISS);
                            if !have_c {
                                fill_cbuf(&mut cbuf, phi_b as f64 / nphi_b, dq);
                                have_c = true;
                            }
                            let t: Arc<[Trans]> =
                                Arc::from(self.transfer_bis(lp, &cbuf, fixed, sig, n.st, sk as usize, dbin, dq, phi_b));
                            self.bis_memo.insert(bkey, Arc::clone(&t));
                            self.memo_miss += 1;
                            offer_memo!(n.score, idx as u32, &t);
                        }
                    }
                } else if memoizable {
                    let dbin = bt.dbin;
                    let dq = bt.dq;
                    let nphi = lp.phi_bins as f64;
                    let phi = ((phase_b.rem_euclid(1.0) * nphi).round() as u32 % lp.phi_bins) as u16;
                    let kind: u8 = if j == 0 {
                        1 + SYNC_ORDER[job.frame_no % FRAMES_PER_AU]
                    } else if bis_here {
                        8 + (j / 7) as u8
                    } else if j == DC_PER_FRAME - 1 {
                        12
                    } else {
                        0
                    };
                    let mut have_c = false;
                    let sh_idx = shard_of_block(dbin, phi, kind, sig as i8);
                    let mut idx = 0usize;
                    if self.shared {
                        // Check lock-free thread-local cache first, falling back to sharded RwLock only on miss
                        while idx < cur.len() {
                            let n = cur[idx];
                            let key = MemoKey { dbin, phi, kind, sig: sig as i8, start: n.st.pack() };
                            if let Some(t) = self.memo.get(&key) {
                                count(&prof::N_MEMO_HIT);
                                self.memo_hits += 1;
                                offer_memo!(n.score, idx as u32, t);
                                idx += 1;
                                continue;
                            }
                            let sh = &shared_memo()[sh_idx];
                            let g = sh.read().unwrap();
                            if let Some(t) = g.get(&key) {
                                let t = Arc::clone(t);
                                drop(g);
                                count(&prof::N_MEMO_HIT);
                                self.memo_hits += 1;
                                if self.memo.len() < 262_144 {
                                    self.memo.insert(key, Arc::clone(&t));
                                }
                                offer_memo!(n.score, idx as u32, &t);
                                idx += 1;
                                continue;
                            }
                            drop(g);
                            count(&prof::N_MEMO_MISS);
                            if !have_c {
                                fill_cbuf(&mut cbuf, phi as f64 / nphi, dq);
                                have_c = true;
                            }
                            let t: Arc<[Trans]> =
                                Arc::from(self.transfer(lp, &cbuf, sync, fixed, sig, n.st, None, end_level));
                            sh.write().unwrap().insert(key, Arc::clone(&t));
                            if self.memo.len() < 262_144 {
                                self.memo.insert(key, Arc::clone(&t));
                            }
                            self.memo_miss += 1;
                            offer_memo!(n.score, idx as u32, &t);
                            idx += 1;
                        }
                    } else {
                        while idx < cur.len() {
                            let n = cur[idx];
                            let key = MemoKey { dbin, phi, kind, sig: sig as i8, start: n.st.pack() };
                            if let Some(t) = self.memo.get(&key) {
                                count(&prof::N_MEMO_HIT);
                                self.memo_hits += 1;
                                offer_memo!(n.score, idx as u32, t);
                                idx += 1;
                                continue;
                            }
                            count(&prof::N_MEMO_MISS);
                            if !have_c {
                                fill_cbuf(&mut cbuf, phi as f64 / nphi, dq);
                                have_c = true;
                            }
                            let t: Arc<[Trans]> =
                                Arc::from(self.transfer(lp, &cbuf, sync, fixed, sig, n.st, None, end_level));
                            self.memo.insert(key, Arc::clone(&t));
                            self.memo_miss += 1;
                            offer_memo!(n.score, idx as u32, &t);
                            idx += 1;
                        }
                    }
                } else if split_memoizable {
                    let p_a0 = bt.phase_b;
                    let (dbin0, dq0, p0_eff, mut dbin1, mut dq1, p1_eff, shape, plain0, mut plain1) =
                        if bt.split_cb > 0 && bt.split_cb2 == 0 {
                            let p_b0 = bt.phase_b2 - bt.dphase2 * (bt.split_cb as f64);
                            let mut q1 = if bt.split_cb == HALF_BLOCK_CBS as u8 {
                                HALF_BLOCK_CBS as u16
                            } else {
                                (((bt.split_cb as usize + 1) / 3) * 3).min(BLOCK_CBS) as u16
                            };
                            if j == 0 && (q1 as usize) <= SYNC_CBS {
                                q1 = 0;
                            }
                            if q1 == 0 {
                                (bt.dbin2, bt.dq2, p_b0, 0i32, 0.0f64, 0.0f64, 0u16, bt.plain1, false)
                            } else if (q1 as usize) >= BLOCK_CBS {
                                (bt.dbin, bt.dq, p_a0, 0i32, 0.0f64, 0.0f64, 0u16, bt.plain0, false)
                            } else {
                                (bt.dbin, bt.dq, p_a0, bt.dbin2, bt.dq2, p_b0, 0x8000u16 | q1, bt.plain0, bt.plain1)
                            }
                        } else {
                            let (p_b0, mut raw_mask12) = if bt.split_cb > 0 {
                                let pb0 = bt.phase_b2 - bt.dphase2 * (bt.split_cb as f64);
                                let s1 = bt.split_cb as usize;
                                let s2 = bt.split_cb2 as usize;
                                let mut m12 = 0u16;
                                for (k, &(a, b)) in SPLIT_SLOTS_12.iter().enumerate() {
                                    if b.min(s2).saturating_sub(a.max(s1)) * 2 >= (b - a) {
                                        m12 |= 1u16 << k;
                                    }
                                }
                                (pb0, m12)
                            } else {
                                let mut m12 = 0u16;
                                for (k, &(a, b)) in SPLIT_SLOTS_12.iter().enumerate() {
                                    let slot_bits = ((1u128 << (b - a)) - 1) << a;
                                    if (bt.mask & slot_bits).count_ones() as usize * 2 >= (b - a) {
                                        m12 |= 1u16 << k;
                                    }
                                }
                                (bt.phase_b2, m12)
                            };
                            if j == 0 {
                                let b5 = (raw_mask12 >> 5) & 1;
                                raw_mask12 = (raw_mask12 & 0xFE0) | (if b5 != 0 { 0x01F } else { 0 });
                            }
                            if (raw_mask12 & 1) != 0 {
                                (bt.dbin2, bt.dq2, p_b0, bt.dbin, bt.dq, p_a0, (!raw_mask12) & 0xFFF, bt.plain1, bt.plain0)
                            } else {
                                (bt.dbin, bt.dq, p_a0, bt.dbin2, bt.dq2, p_b0, raw_mask12, bt.plain0, bt.plain1)
                            }
                        };
                    if shape == 0 {
                        dbin1 = 0;
                        dq1 = 0.0;
                        plain1 = false;
                    }
                    let nphi_s = lp.split_phi_bins.min(255);
                    let nphi_f = nphi_s as f64;
                    let phi0 = ((p0_eff.rem_euclid(1.0) * nphi_f).round() as u32 % nphi_s) as u8;
                    let phi1 = if shape == 0 {
                        0u8
                    } else {
                        ((p1_eff.rem_euclid(1.0) * nphi_f).round() as u32 % nphi_s) as u8
                    };
                    let kind: u8 = if j == 0 {
                        1 + SYNC_ORDER[job.frame_no % FRAMES_PER_AU]
                    } else if bis_here {
                        8 + (j / 7) as u8
                    } else if j == DC_PER_FRAME - 1 {
                        12
                    } else {
                        0
                    };
                    let mut have_c = false;
                    let sh_idx = shard_of_block(
                        dbin0 ^ dbin1 ^ ((shape as i32) << 16),
                        ((phi0 as u16) << 8) | (phi1 as u16),
                        kind,
                        sig as i8,
                    );
                    for (idx, n) in cur.iter().enumerate() {
                        let skey = SplitMemoKey {
                            dbin0,
                            dbin1,
                            phi0,
                            phi1,
                            shape,
                            kind,
                            sig: sig as i8,
                            lp_sig,
                            start: n.st.pack(),
                        };
                        if let Some(t) = self.split_memo.get(&skey) {
                            count(&prof::N_MEMO_HIT);
                            self.memo_hits += 1;
                            offer_memo!(n.score, idx as u32, t);
                            continue;
                        }
                        if self.shared {
                            let sh = &shared_split_memo()[sh_idx];
                            let g = sh.read().unwrap();
                            if let Some(t) = g.get(&skey) {
                                let t = Arc::clone(t);
                                drop(g);
                                count(&prof::N_MEMO_HIT);
                                self.memo_hits += 1;
                                if self.split_memo.len() < 262_144 {
                                    self.split_memo.insert(skey, Arc::clone(&t));
                                }
                                offer_memo!(n.score, idx as u32, &t);
                                continue;
                            }
                            drop(g);
                            count(&prof::N_MEMO_MISS);
                            if !have_c {
                                fill_cbuf_split_shape(
                                    &mut cbuf,
                                    phi0 as f64 / nphi_f,
                                    dq0,
                                    phi1 as f64 / nphi_f,
                                    dq1,
                                    shape,
                                    plain0,
                                    plain1,
                                );
                                have_c = true;
                            }
                            let t: Arc<[Trans]> =
                                Arc::from(self.transfer(lp, &cbuf, sync, fixed, sig, n.st, None, end_level));
                            {
                                let mut w = sh.write().unwrap();
                                if w.len() < MAX_SHARED_SPLIT_PER_SHARD {
                                    w.insert(skey, Arc::clone(&t));
                                }
                            }
                            if self.split_memo.len() < 262_144 {
                                self.split_memo.insert(skey, Arc::clone(&t));
                            }
                            self.memo_miss += 1;
                            offer_memo!(n.score, idx as u32, &t);
                        } else {
                            count(&prof::N_MEMO_MISS);
                            if !have_c {
                                fill_cbuf_split_shape(
                                    &mut cbuf,
                                    phi0 as f64 / nphi_f,
                                    dq0,
                                    phi1 as f64 / nphi_f,
                                    dq1,
                                    shape,
                                    plain0,
                                    plain1,
                                );
                                have_c = true;
                            }
                            let t: Arc<[Trans]> =
                                Arc::from(self.transfer(lp, &cbuf, sync, fixed, sig, n.st, None, end_level));
                            if self.split_memo.len() < 262_144 {
                                self.split_memo.insert(skey, Arc::clone(&t));
                            }
                            self.memo_miss += 1;
                            offer_memo!(n.score, idx as u32, &t);
                        }
                    }
                } else {
                    count(&prof::N_DIRECT);
                    self.direct += 1;
                    fill_cbuf_target(&mut cbuf, bt);
                    if free_first_sign && b - bfirst <= 1 {
                        // fallback after uncontrolled data: block 0 may end with either sign of
                        // the mirror point; block 1 is then solved per start state with the exact
                        // "planned branch wins" test (covers the same-sign approach step).
                        if b == bfirst {
                            for sg in [sig, -sig] {
                                let starts: Vec<(BState, f32)> = cur.iter().map(|n| (n.st, n.score)).collect();
                                let spec = BlockSpec {
                                    c: &cbuf,
                                    sync,
                                    fixed,
                                    sig: sg,
                                    gm: lp.g_m,
                                    gs: lp.g_s,
                                    rds_max: lp.rds_max,
                                    cap: None,
                                    m2_in: None,
                                    emargin: lp.emargin,
                                    end_req: ereq,
                                    end_level,
                                    beam: lp.beam_in,
                                };
                                self.solver.solve(&spec, &starts);
                                for k in 0..self.solver.ends.len() {
                                    let e = self.solver.ends[k];
                                    let p = self.solver.path(k);
                                    cand.push(Node {
                                        st: e.st,
                                        score: e.score,
                                        from: p.start as u32,
                                        bits: p.bits,
                                        fail: 0,
                                        step_len: 1,
                                        sup_idx: 0,
                                    });
                                }
                            }
                        } else {
                            for (idx, n) in cur.iter().enumerate() {
                                let t = self.transfer(lp, &cbuf, sync, fixed, sig, n.st, ereq, end_level);
                                for tr in &t {
                                    cand.push(Node {
                                        st: tr.end,
                                        score: n.score + tr.score,
                                        from: idx as u32,
                                        bits: tr.bits,
                                        fail: tr.fail,
                                        step_len: 1,
                                        sup_idx: 0,
                                    });
                                }
                            }
                        }
                    } else {
                        let starts: Vec<(BState, f32)> = cur.iter().map(|n| (n.st, n.score)).collect();
                        let spec = BlockSpec {
                            c: &cbuf,
                            sync,
                            fixed,
                            sig,
                            gm: lp.g_m,
                            gs: lp.g_s,
                            rds_max: lp.rds_max,
                            cap: None,
                            m2_in: None,
                            emargin: lp.emargin,
                            end_req: ereq,
                            end_level,
                            beam: lp.beam_in,
                        };
                        let mut b_clean = f32::NEG_INFINITY;
                        let mut repairs: Vec<(usize, BState)> = Vec::new();
                        let mut used_bis_suf = false;

                        if lp.bis_suffix
                            && !bt.split
                            && bis_nonzero
                            && (j == 7 || j == 14 || j == 21)
                            && !last
                            && ereq.is_none()
                            && lp.rds_max <= 12
                        {
                            let sk = j / 7 - 1;
                            let l_split = BIS_SPLIT_L[sk];
                            let nphi = lp.phi_bins as f64;
                            let phi = ((phase_b.rem_euclid(1.0) * nphi).round() as u32 % lp.phi_bins) as u16;
                            let suf_key =
                                SufKey { dbin: bt.dbin, phi, sk: sk as u8, sig: sig as i8, lp_sig: hash_lp_sig(lp) };
                            let suf_table = self.get_or_build_bis_suffix(lp, suf_key, bt.dq);
                            let mut mids = std::mem::take(&mut self.mids_buf);
                            let mid_thr_margin = (lp.beam + 6.0).max(12.0);
                            let p0_opt = {
                                let _tsc = prof::timer(&prof::T_SCALL_DIRECT);
                                count(&prof::N_SCALL_DIRECT);
                                self.solver.solve_prefix_compact(&spec, &starts, l_split, mid_thr_margin, &mut mids)
                            };
                            if p0_opt == Some((j & 1) as i32) && !mids.is_empty() {
                                self.merge.begin();
                                self.suf_cand_buf.clear();
                                for (mi, mp) in mids.iter().enumerate() {
                                    for (ki, suf) in suf_table.entries_for(mp.mid_st).iter().enumerate() {
                                        let tot_sc = mp.score + suf.score;
                                        let (si, is_new) = self.merge.slot(suf.end.pack(), self.suf_cand_buf.len());
                                        let item = (suf.end, tot_sc, mi as u16, ki as u16);
                                        if is_new {
                                            self.suf_cand_buf.push(item);
                                        } else if tot_sc > self.suf_cand_buf[si].1 {
                                            self.suf_cand_buf[si] = item;
                                        }
                                    }
                                }
                                if !self.suf_cand_buf.is_empty() {
                                    used_bis_suf = true;
                                    self.suf_cand_buf.sort_unstable_by(|x, y| y.1.total_cmp(&x.1));
                                    let best_e = self.suf_cand_buf[0].1;
                                    let suf_nbits = 46 - 2 * l_split;
                                    let _td = prof::timer(&prof::T_DEND);
                                    prof::add(&prof::N_DEND, self.suf_cand_buf.len() as u64);
                                    for &(est, tot_sc, mi, ki) in &self.suf_cand_buf {
                                        if tot_sc < best_e - lp.beam - lp.penalty || tot_sc < b_clean - lp.beam {
                                            break;
                                        }
                                        count(&prof::N_DEND_PASS);
                                        let mp = &mids[mi as usize];
                                        let suf = &suf_table.entries_for(mp.mid_st)[ki as usize];
                                        let bits = ((mp.bits_pre as u64) << suf_nbits) | suf.bits_suf;
                                        let sst = cur[mp.sidx as usize].st;
                                        let fail = if sst.m2 == NO_M2 {
                                            0
                                        } else {
                                            combined_fail_mask(sst.m2 as i32, mp, suf)
                                        };
                                        if fail == 0 {
                                            b_clean = b_clean.max(tot_sc);
                                        } else if lp.repair {
                                            repairs.push((cand.len(), est));
                                        }
                                        cand.push(Node {
                                            st: est,
                                            score: tot_sc,
                                            from: mp.sidx as u32,
                                            bits,
                                            fail,
                                            step_len: 1,
                                            sup_idx: 0,
                                        });
                                    }
                                }
                            }
                            self.mids_buf = mids;
                        }

                        if !used_bis_suf {
                            {
                                let _tsc = prof::timer(&prof::T_SCALL_DIRECT);
                                count(&prof::N_SCALL_DIRECT);
                                self.solver.solve(&spec, &starts);
                            }
                            self.solver.ends.sort_unstable_by(|x, y| y.score.total_cmp(&x.score));
                            let best_e = self.solver.ends.first().map_or(f32::NEG_INFINITY, |e| e.score);
                            let _td = prof::timer(&prof::T_DEND);
                            prof::add(&prof::N_DEND, self.solver.ends.len() as u64);
                            for k in 0..self.solver.ends.len() {
                                let e = self.solver.ends[k];
                                if e.score < best_e - lp.beam - lp.penalty || e.score < b_clean - lp.beam {
                                    break;
                                }
                                count(&prof::N_DEND_PASS);
                                self.solver.path_into(k, &mut self.pathbuf);
                                let p = &self.pathbuf;
                                let sst = cur[p.start].st;
                                let fail = if sst.m2 == NO_M2 { 0 } else { fail_mask(sst.m2 as i32, p) };
                                if fail == 0 {
                                    b_clean = b_clean.max(e.score);
                                } else if lp.repair {
                                    repairs.push((cand.len(), e.st));
                                }
                                cand.push(Node {
                                    st: e.st,
                                    score: e.score,
                                    from: p.start as u32,
                                    bits: p.bits,
                                    fail,
                                    step_len: 1,
                                    sup_idx: 0,
                                });
                            }
                        }

                        {
                            let _tr = prof::timer(&prof::T_DREP);
                            for (ci, est) in repairs {
                                if cand[ci].score < b_clean - lp.beam {
                                    cand[ci].score -= lp.penalty;
                                    continue;
                                }
                                count(&prof::N_REPAIR);
                                let n0 = cur[cand[ci].from as usize];
                                let m2 = n0.st.m2 as i32;
                                let side = if m2 > 0 { 1 } else { -1 };
                                for extra in [1, 0] {
                                    let spec = BlockSpec {
                                        c: &cbuf,
                                        sync,
                                        fixed,
                                        sig,
                                        gm: lp.g_m,
                                        gs: lp.g_s,
                                        rds_max: lp.rds_max,
                                        cap: Some((side, m2.abs() / 2 + extra)),
                                        m2_in: Some(m2),
                                        emargin: lp.emargin,
                                        end_req: Some(est),
                                        end_level,
                                        beam: 0.0,
                                    };
                                    self.solver.solve(&spec, &[(n0.st, n0.score)]);
                                    if self.solver.ends.is_empty() {
                                        continue;
                                    }
                                    self.solver.path_into(0, &mut self.pathbuf);
                                    let p = &self.pathbuf;
                                    if fail_mask(m2, p) == 0 {
                                        let sc = self.solver.ends[0].score;
                                        b_clean = b_clean.max(sc);
                                        cand[ci] = Node {
                                            st: est,
                                            score: sc,
                                            from: cand[ci].from,
                                            bits: p.bits,
                                            fail: 0,
                                            step_len: 1,
                                            sup_idx: 0,
                                        };
                                        break;
                                    }
                                }
                                if cand[ci].fail != 0 {
                                    cand[ci].score -= lp.penalty;
                                }
                            }
                        }
                    }
                    // Merge direct candidates into `next`
                    let _tm = prof::timer(&prof::T_MERGE);
                    self.merge.begin();
                    for n in &cand {
                        if let Some(req) = &ereq {
                            if n.st != *req {
                                continue;
                            }
                        }
                        let (i, new) = self.merge.slot(n.st.pack(), next.len());
                        if new {
                            next.push(*n);
                        } else if n.score > next[i].score {
                            next[i] = *n;
                        }
                        best = best.max(n.score);
                    }
                }
            }
            if next.is_empty() {
                self.arena = arena;
                self.super_arena = super_arena;
                self.steps = steps;
                self.cand = cand;
                self.next = next;
                return None;
            }
            next.retain(|n| n.score >= best - lp.beam);
            prof::max(&prof::N_MAXNEXT, next.len() as u64);
            if next.len() > lp.keep {
                next.sort_unstable_by(|x, y| y.score.partial_cmp(&x.score).unwrap());
                next.truncate(lp.keep);
            }
            cur_start = arena.len() as u32;
            steps.push((b, cur_start));
            arena.extend_from_slice(&next);
            b += step_len;
        }
        self.arena = arena;
        self.super_arena = super_arena;
        self.steps = steps;
        self.cand = cand;
        self.next = next;
        Some(cur_start)
    }

    /// Like `plan`, but only for DC blocks [bfirst, bend) (absolute block index = 28*frame + j).
    /// Bits of blocks outside the range are left zero.
    pub fn plan_range(
        &mut self,
        jobs: &[FrameJob],
        start: BState,
        end_req: Option<BState>,
        direct_first: usize,
        free_first_sign: bool,
        bfirst: usize,
        bend: usize,
    ) -> Option<PlanOut> {
        let _tp = prof::timer(&prof::T_PLAN);
        let cur_start = self.plan_range_dp(jobs, start, end_req, direct_first, free_first_sign, bfirst, bend)?;
        // ---- traceback ----
        let _tt = prof::timer(&prof::T_TRACE);
        let lastb = &self.arena[cur_start as usize..];
        let (mut idx, _) = lastb.iter().enumerate().max_by(|x, y| x.1.score.partial_cmp(&y.1.score).unwrap())?;
        let end = lastb[idx].st;
        let score = lastb[idx].score;
        let mut frames = vec![[0u8; FRAME_IN_BITS]; jobs.len()];
        let mut frame_ends = vec![end; jobs.len()];
        let mut nonrobust = 0;
        let mut fail_or = 0u8;
        for &(sb, l_off) in self.steps.iter().rev() {
            let n = self.arena[l_off as usize + idx];
            let end_b = sb + n.step_len as usize - 1;
            if end_b % DC_PER_FRAME == DC_PER_FRAME - 1 {
                frame_ends[end_b / DC_PER_FRAME] = n.st;
            }
            if n.step_len == 1 {
                let (f, j) = (sb / DC_PER_FRAME, sb % DC_PER_FRAME);
                let (b0, b1, _) = block_range(j);
                let nbits = b1 - b0;
                for k in 0..nbits {
                    frames[f][b0 + k] = ((n.bits >> (nbits - 1 - k)) & 1) as u8;
                }
                if n.fail != 0 {
                    nonrobust += 1;
                    fail_or |= n.fail;
                }
            } else {
                let sup = self.super_arena[n.sup_idx as usize];
                for s in 0..n.step_len as usize {
                    let b_s = sb + s;
                    let (f, j) = (b_s / DC_PER_FRAME, b_s % DC_PER_FRAME);
                    let (b0, b1, _) = block_range(j);
                    let nbits = b1 - b0;
                    let bits = sup.bits[s];
                    for k in 0..nbits {
                        frames[f][b0 + k] = ((bits >> (nbits - 1 - k)) & 1) as u8;
                    }
                    if sup.fail[s] != 0 {
                        nonrobust += 1;
                        fail_or |= sup.fail[s];
                    }
                }
            }
            idx = n.from as usize;
        }
        Some(PlanOut { frames, score, end, frame_ends, nonrobust, fail_or })
    }

    /// Like `plan_range`, but packs data bytes directly into `ldc_out` (`jobs.len() * LDC_COLS` bytes)
    /// without allocating or unpacking `frames: Vec<[u8; 1268]>`.
    pub fn plan_range_ldc(
        &mut self,
        jobs: &[FrameJob],
        start: BState,
        direct_first: usize,
        bfirst: usize,
        bend: usize,
        ldc_out: &mut [u8],
    ) -> Option<PlanLdcOut> {
        let _tp = prof::timer(&prof::T_PLAN);
        let cur_start = self.plan_range_dp(jobs, start, None, direct_first, false, bfirst, bend)?;
        let _tt = prof::timer(&prof::T_TRACE);
        let lastb = &self.arena[cur_start as usize..];
        let (mut idx, _) = lastb.iter().enumerate().max_by(|x, y| x.1.score.partial_cmp(&y.1.score).unwrap())?;
        let end = lastb[idx].st;
        let score = lastb[idx].score;
        let mut st429 = end;
        let last_f = jobs.len() - 1;
        let mut dc430_mask = 0u32;
        let mut nonrobust = 0u32;
        let mut fail_or = 0u8;

        #[inline(always)]
        fn write_block_words(words: &mut [u64; 20], j: usize, bits: u64) {
            let data_nb = if j == 0 { 25 } else { 45 };
            let data = (bits >> 1) & ((1u64 << data_nb) - 1);
            let d0 = if j == 0 { 0 } else { 25 + 45 * (j - 1) };
            let w = d0 >> 6;
            let off = d0 & 63;
            if off + data_nb <= 64 {
                words[w] |= data << (64 - off - data_nb);
            } else {
                let spill = off + data_nb - 64;
                words[w] |= data >> spill;
                words[w + 1] |= data << (64 - spill);
            }
        }

        #[inline(always)]
        fn flush_frame_ldc(words: &[u64; 20], ldc_row: &mut [u8]) {
            let mut row = [0u8; 160];
            for w in 0..20 {
                row[w * 8..w * 8 + 8].copy_from_slice(&words[w].to_be_bytes());
            }
            ldc_row[0..38].copy_from_slice(&row[0..38]);
            ldc_row[38..76].copy_from_slice(&row[39..77]);
            ldc_row[76..114].copy_from_slice(&row[78..116]);
            ldc_row[114..152].copy_from_slice(&row[117..155]);
        }

        let mut words = [0u64; 20];
        let mut cur_f = usize::MAX;
        for &(sb, l_off) in self.steps.iter().rev() {
            let n = self.arena[l_off as usize + idx];
            let end_b = sb + n.step_len as usize - 1;
            if last_f >= 1 && end_b == last_f * DC_PER_FRAME - 1 {
                st429 = n.st;
            }
            let f = sb / DC_PER_FRAME;
            if f != cur_f {
                if cur_f != usize::MAX {
                    flush_frame_ldc(&words, &mut ldc_out[cur_f * LDC_COLS..(cur_f + 1) * LDC_COLS]);
                }
                words = [0u64; 20];
                cur_f = f;
            }
            if n.step_len == 1 {
                let j = sb % DC_PER_FRAME;
                write_block_words(&mut words, j, n.bits);
                if f == last_f && j < DC_PER_FRAME - 1 {
                    dc430_mask |= ((n.bits & 1) as u32) << j;
                }
                if n.fail != 0 {
                    nonrobust += 1;
                    fail_or |= n.fail;
                }
            } else {
                let sup = self.super_arena[n.sup_idx as usize];
                let j0 = sb % DC_PER_FRAME;
                for s in 0..n.step_len as usize {
                    let j = j0 + s;
                    let bits = sup.bits[s];
                    write_block_words(&mut words, j, bits);
                    if f == last_f && j < DC_PER_FRAME - 1 {
                        dc430_mask |= ((bits & 1) as u32) << j;
                    }
                    if sup.fail[s] != 0 {
                        nonrobust += 1;
                        fail_or |= sup.fail[s];
                    }
                }
            }
            idx = n.from as usize;
        }
        if cur_f != usize::MAX {
            flush_frame_ldc(&words, &mut ldc_out[cur_f * LDC_COLS..(cur_f + 1) * LDC_COLS]);
        }
        Some(PlanLdcOut { score, end, st429, dc430_mask, nonrobust, fail_or })
    }
}

pub struct ExportTrans {
    pub end: u32,
    pub score: f32,
    pub bits: u64,
    pub fail: u8,
}

pub struct ExportMemoEntry {
    pub dbin: i32,
    pub phi: u16,
    pub kind: u8,
    pub sig: i8,
    pub start: u32,
    pub trans: Vec<ExportTrans>,
}

/// Snapshot all entries currently stored in the process-wide shared memo table.
pub fn export_shared_memo() -> Vec<ExportMemoEntry> {
    let mut out = Vec::with_capacity(shared_memo_len());
    for sh in shared_memo().iter() {
        let g = sh.read().unwrap();
        for (k, v) in g.iter() {
            out.push(ExportMemoEntry {
                dbin: k.dbin,
                phi: k.phi,
                kind: k.kind,
                sig: k.sig,
                start: k.start,
                trans: v
                    .iter()
                    .map(|t| ExportTrans { end: t.end.pack(), score: t.score, bits: t.bits, fail: t.fail })
                    .collect(),
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pp17;

    #[test]
    fn plan_range_ldc_matches_plan_range() {
        let lp = LockParams {
            keep: 4,
            tkeep: 4,
            beam: 3.0,
            beam_in: 0.0,
            bis_phi_bins: 128,
            super_block: true,
            ..Default::default()
        };
        let canon = BState { prev: 1, level: 1, a: 1, fl: 0, rds: -4, m2: -6 };
        let jobs: Vec<FrameJob> = (0..6)
            .map(|f| {
                let bis = if f % 2 == 0 { [0, 0, 0] } else { [0x5A, 0x3C, 0xA7] };
                FrameJob::uniform(f, bis, (f as f64) * 0.125, 1.0 / 11.96868, [0.0; DC_PER_FRAME])
            })
            .collect();

        let mut p1 = Planner::new(lp.clone());
        let out_ref = p1.plan_range(&jobs, canon, None, 0, false, 4, jobs.len() * DC_PER_FRAME).unwrap();
        let mut ldc_ref = vec![0u8; jobs.len() * LDC_COLS];
        for f in 0..jobs.len() {
            let row = pp17::frame_row(&out_ref.frames[f]);
            for v in 0..LDC_COLS {
                ldc_ref[f * LDC_COLS + v] = row[ldc_byte_pos(v)];
            }
        }
        let mut dc_last_ref = 0u32;
        let last_f = jobs.len() - 1;
        for j in 0..DC_PER_FRAME - 1 {
            dc_last_ref |= (out_ref.frames[last_f][dc_pos(j)] as u32) << j;
        }

        let mut p2 = Planner::new(lp);
        let mut ldc_fast = vec![0u8; jobs.len() * LDC_COLS];
        let out_fast = p2.plan_range_ldc(&jobs, canon, 0, 4, jobs.len() * DC_PER_FRAME, &mut ldc_fast).unwrap();
        assert_eq!(ldc_fast, ldc_ref);
        assert_eq!(out_fast.st429, out_ref.frame_ends[last_f - 1]);
        assert_eq!(out_fast.dc430_mask, dc_last_ref);
        assert_eq!(out_fast.nonrobust, out_ref.nonrobust);
        assert!((out_fast.score - out_ref.score).abs() < 1e-4);
    }

    #[test]
    fn split_at_and_masked_block_targets() {
        let dp0 = 1.0 / 12.416;
        let dp1 = 1.0 / 7.0;
        let (dbin0, dq0) = phase_bin(dp0);
        let (dbin1, dq1) = phase_bin(dp1);
        let p0 = 0.2;
        let p1 = 0.6;

        // 1) 2-segment split_at
        let mut c2 = [0f32; BLOCK_CBS];
        let bt2 = BlockTarget::split_at(p0, dp0, dbin0, dq0, 15, 0, p1 + dp1 * 15.0, dp1, dbin1, dq1);
        fill_cbuf_target(&mut c2, &bt2);
        let mut ref0 = [0f32; BLOCK_CBS];
        let mut ref1 = [0f32; BLOCK_CBS];
        fill_cbuf(&mut ref0, p0, dp0);
        fill_cbuf(&mut ref1, p1, dp1);
        assert_eq!(c2[..15], ref0[..15]);
        assert!((0..BLOCK_CBS - 15).all(|k| (c2[15 + k] - ref1[15 + k]).abs() < 1e-5));

        // 2) 3-segment A|B|A split_at
        let mut c3 = [0f32; BLOCK_CBS];
        let bt3 = BlockTarget::split_at(p0, dp0, dbin0, dq0, 12, 45, p1 + dp1 * 12.0, dp1, dbin1, dq1);
        fill_cbuf_target(&mut c3, &bt3);
        assert_eq!(c3[..12], ref0[..12]);
        assert!((12..45).all(|k| (c3[k] - ref1[k]).abs() < 1e-5));
        assert!((45..BLOCK_CBS).all(|k| (c3[k] - ref0[k]).abs() < 1e-5));

        // 3) masked bitmask target (A|B|A|B)
        let mask: u128 = (((1u128 << 15) - 1) << 12) | (((1u128 << 12) - 1) << 45);
        let mut cm = [0f32; BLOCK_CBS];
        let btm = BlockTarget::masked(p0, dp0, dbin0, dq0, mask, p1, dp1, dbin1, dq1);
        fill_cbuf_target(&mut cm, &btm);
        for k in 0..BLOCK_CBS {
            let exp = if ((mask >> k) & 1) != 0 { ref1[k] } else { ref0[k] };
            assert!((cm[k] - exp).abs() < 1e-6);
        }

        // 4) Planner::plan_range succeeds on all three target types (exact and split_phi_bins=16)
        let canon = BState { prev: 1, level: 1, a: 1, fl: 0, rds: -4, m2: -6 };
        let mut blocks = [BlockTarget::uniform(p0, dp0, dbin0, dq0); DC_PER_FRAME];
        blocks[1] = bt2;
        blocks[2] = bt3;
        blocks[3] = btm;
        let jobs = [FrameJob { frame_no: 1, bis: [0, 0, 0], blocks }];
        for sbins in [0u32, 16u32] {
            let lp = LockParams { keep: 4, tkeep: 4, beam: 3.0, split_phi_bins: sbins, ..Default::default() };
            let mut pl = Planner::new(lp);
            let out = pl.plan_range(&jobs, canon, None, 0, false, 0, DC_PER_FRAME).unwrap();
            assert_eq!(out.frames.len(), 1);
        }

        // 5) fill_cbuf_split_shape matches 2-seg exact 3-cb, 3-seg split_at, and 4-seg masked
        for s1 in [21usize, 34usize] {
            let mut cm2 = [0f32; BLOCK_CBS];
            let mut cs2 = [0f32; BLOCK_CBS];
            fill_cbuf_split_shape(&mut cm2, p0, dp0, p1, dp1, 0x8000u16 | (s1 as u16), false, false);
            fill_cbuf_split_at(&mut cs2, p0, dp0, s1, 0, p1 + dp1 * s1 as f64, dp1);
            assert!((0..BLOCK_CBS).all(|k| (cm2[k] - cs2[k]).abs() < 1e-5));
        }

        let mut cm3 = [0f32; BLOCK_CBS];
        let mut cs3 = [0f32; BLOCK_CBS];
        fill_cbuf_split_shape(&mut cm3, p0, dp0, p1, dp1, 0b0000_1111_1100, false, false);
        fill_cbuf_split_at(&mut cs3, p0, dp0, 11, 46, p1 + dp1 * 11.0, dp1);
        assert!((0..BLOCK_CBS).all(|k| (cm3[k] - cs3[k]).abs() < 1e-5));

        let mask4: u128 = (((1u128 << 12) - 1) << 11) | (((1u128 << 12) - 1) << 34) | (((1u128 << 12) - 1) << 57);
        let mut cm4 = [0f32; BLOCK_CBS];
        let mut ct4 = [0f32; BLOCK_CBS];
        fill_cbuf_split_shape(&mut cm4, p0, dp0, p1, dp1, 0b1100_1100_1100, false, false);
        fill_cbuf_target(&mut ct4, &BlockTarget::masked(p0, dp0, dbin0, dq0, mask4, p1, dp1, dbin1, dq1));
        assert!((0..BLOCK_CBS).all(|k| (cm4[k] - ct4[k]).abs() < 1e-6));

        // Pure seam suppression (#3B): affects only dark bits within SEAM_SUPPRESS_CBS of seam;
        // interior dark bits (> SEAM_SUPPRESS_CBS from seam) and all bright bits remain untouched.
        let mut c_plain0 = [0f32; BLOCK_CBS];
        let mut c_plain1 = [0f32; BLOCK_CBS];
        fill_cbuf_split_shape(&mut c_plain0, p0, dp0, p1, dp1, 0b1111_0000_0000, false, false);
        fill_cbuf_split_shape(&mut c_plain1, p0, dp0, p1, dp1, 0b1111_0000_0000, false, true);
        // Slots 8..11 -> cb 46..69 are dark (seg 1), slots 0..7 -> cb 0..45 are bright (seg 0).
        // Seam at cb 46: dark bits 46..=51 are within 6 cb of cb 45; dark bits 52..69 are interior.
        for k in 0..46 {
            assert!((c_plain0[k] - c_plain1[k]).abs() < 1e-7, "bright cb {k} changed");
        }
        for k in 52..BLOCK_CBS {
            assert!((c_plain0[k] - c_plain1[k]).abs() < 1e-7, "interior dark cb {k} changed");
        }
        assert!((46..52).any(|k| (c_plain0[k] - c_plain1[k]).abs() > 1e-3), "seam dark cb untouched");
    }
}
