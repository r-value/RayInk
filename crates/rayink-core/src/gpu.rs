//! Optional in-process CUDA acceleration for cluster generation (`generate_gpu`)
//! and verification (`verify_gpu`). Dynamically loads `rayink_gpugen.{dll,so}` or
//! `rayink_cuda.{dll,so}` without spawning separate binaries.

use crate::block::BState;
use crate::consts::*;
use crate::ecc;
use crate::gen::{self, BridgeCache, GenStats, Job, LAST_DESIGN};
use crate::geom::MixMap;
use crate::plan::{self, BlockTarget, FrameJob};
use crate::pp17::{self, ChanState, LinkSummary, ModOut, Seg};
use crate::verify::{AccGrid, PatStats, VerifyOutput, VerifyStats};
use rayon::prelude::*;
use std::ffi::c_void;
use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom, Write};
use std::sync::mpsc::sync_channel;
use std::sync::Arc;
use std::time::Instant;

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryA(name: *const u8) -> *mut c_void;
    fn GetProcAddress(h: *mut c_void, name: *const u8) -> *mut c_void;
}

#[cfg(unix)]
extern "C" {
    fn dlopen(filename: *const u8, flags: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const u8) -> *mut c_void;
}

unsafe fn open_lib(path: &str) -> Result<*mut c_void, String> {
    #[cfg(windows)]
    {
        let mut name = path.as_bytes().to_vec();
        name.push(0);
        let h = LoadLibraryA(name.as_ptr());
        if h.is_null() {
            return Err(format!("cannot load CUDA library: {path}"));
        }
        Ok(h)
    }
    #[cfg(unix)]
    {
        const RTLD_NOW: i32 = 2;
        let mut name = path.as_bytes().to_vec();
        name.push(0);
        let h = dlopen(name.as_ptr(), RTLD_NOW);
        if h.is_null() {
            return Err(format!("cannot load CUDA library: {path}"));
        }
        Ok(h)
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = path;
        Err("CUDA dynamic library loading is only supported on Windows and Unix".into())
    }
}

unsafe fn get_sym_opt(h: *mut c_void, sym: &[u8]) -> *mut c_void {
    #[cfg(windows)]
    {
        GetProcAddress(h, sym.as_ptr())
    }
    #[cfg(unix)]
    {
        dlsym(h, sym.as_ptr())
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = (h, sym);
        std::ptr::null_mut()
    }
}

unsafe fn get_sym(h: *mut c_void, path: &str, sym: &[u8]) -> Result<*mut c_void, String> {
    let p = get_sym_opt(h, sym);
    if p.is_null() {
        return Err(format!("symbol {} not found in {path}", String::from_utf8_lossy(sym)));
    }
    Ok(p)
}

// ------------------------------------------------------------------ GPU Generator ----

type GenInitFn = unsafe extern "C" fn(i32, i32, i32, i32, i32, f32, f32, i32, i32) -> i32;
type UploadMemoFn = unsafe extern "C" fn(
    i32,
    *const i32,
    *const u16,
    *const u8,
    *const i8,
    *const u32,
    *const u32,
    *const u8,
    i32,
    *const u32,
    *const f32,
    *const u64,
    *const u8,
) -> i32;
type BuildSuffixTableFn = unsafe extern "C" fn(i32, *const i32, *const f32) -> i32;
type DesignBatchFn = unsafe extern "C" fn(
    i32,
    *const u8,
    *const f32,
    *const f32,
    *const i32,
    *const u16,
    u32,
    i32,
    *mut u8,
    *mut u32,
    *mut u32,
    *mut u32,
    *mut f64,
    *mut f64,
) -> i32;

struct GpuGenApi {
    init: GenInitFn,
    upload_memo: UploadMemoFn,
    build_suffix_table: Option<BuildSuffixTableFn>,
    design_batch: DesignBatchFn,
}

fn load_gpugen(path: &str) -> Result<GpuGenApi, String> {
    unsafe {
        let h = open_lib(path)?;
        let bs = get_sym_opt(h, b"ri_gpugen_build_suffix_table\0");
        Ok(GpuGenApi {
            init: std::mem::transmute(get_sym(h, path, b"ri_gpugen_init\0")?),
            upload_memo: std::mem::transmute(get_sym(h, path, b"ri_gpugen_upload_memo\0")?),
            build_suffix_table: if bs.is_null() { None } else { Some(std::mem::transmute(bs)) },
            design_batch: std::mem::transmute(get_sym(h, path, b"ri_gpugen_design_batch\0")?),
        })
    }
}

#[inline]
fn unpack_bstate(p: u32) -> BState {
    BState {
        prev: (p & 1) as u8,
        level: if (p >> 1) & 1 == 1 { -1 } else { 1 },
        a: ((p >> 2) & 3) as u8,
        fl: ((p >> 4) & 3) as u8,
        rds: (((p >> 6) & 1023) as i32 - 512) as i16,
        m2: (((p >> 16) & 0xFFFF) as i32 - 32768) as i16,
    }
}

struct GpuBatchOut {
    first: u64,
    bn: usize,
    ldc_all: Vec<u8>,
    job0_all: Vec<FrameJob>,
    st429_all: Vec<u32>,
    dc430_all: Vec<u32>,
    nonrobust_all: Vec<u32>,
    score_all: Vec<f64>,
}

struct EccBatch {
    first: u64,
    bn: usize,
    ldc_all: Vec<u8>,
    job0_all: Vec<FrameJob>,
    user_base_all: Vec<u8>,
    rows_tail_all: Vec<u8>,
    st429_all: Vec<u32>,
    dc430_all: Vec<u32>,
    nonrobust_all: Vec<u32>,
    score_all: Vec<f64>,
}

/// Generate clusters in-process using the optional CUDA generator shared library.
pub fn generate_gpu(
    job: &Job,
    dll_path: &str,
    batch: usize,
    warmup: usize,
    bis_suffix: bool,
    progress: bool,
) -> Result<GenStats, String> {
    if job.lock.rds_max > 12 {
        return Err("GPU generator requires rds_max <= 12".into());
    }
    if job.lock.keep > 24 {
        return Err("GPU generator requires keep <= 24".into());
    }
    if job.sub_divisions() != 1 {
        return Err("GPU generator does not support sub_blocks > 1 (2.57 um mode); use CPU --fast instead".into());
    }
    if job.clusters == 0 {
        return Ok(GenStats::default());
    }

    let batch = (if batch == 0 { 1024 } else { batch as u64 }).min(job.clusters).max(1);
    let warmup = (if warmup == 0 { 256 } else { warmup as u64 }).min(job.clusters).max(1);

    let api = load_gpugen(dll_path)?;
    let lp = job.lock.params();
    unsafe {
        let rc = (api.init)(
            lp.g_m,
            lp.g_s,
            lp.rds_max,
            lp.emargin,
            lp.keep as i32,
            lp.beam,
            lp.penalty,
            lp.phi_bins as i32,
            lp.repair as i32,
        );
        if rc != 0 {
            return Err(format!("ri_gpugen_init failed: {rc}"));
        }
    }

    let map = Arc::new(job.load_map());
    let t_total = Instant::now();

    let t_warm = Instant::now();
    (0..warmup).into_par_iter().for_each(|k| {
        let idx = job.first_cluster + (k * job.clusters) / warmup;
        let _ = gen::design_cluster(job, map.as_ref().as_ref(), idx);
    });
    let warm_s = t_warm.elapsed().as_secs_f64();

    let t_up = Instant::now();
    let entries = plan::export_shared_memo();
    let n_entries = entries.len();
    let mut e_dbin = Vec::with_capacity(n_entries);
    let mut e_phi = Vec::with_capacity(n_entries);
    let mut e_kind = Vec::with_capacity(n_entries);
    let mut e_sig = Vec::with_capacity(n_entries);
    let mut e_start = Vec::with_capacity(n_entries);
    let mut e_off = Vec::with_capacity(n_entries);
    let mut e_cnt = Vec::with_capacity(n_entries);
    let mut t_end = Vec::new();
    let mut t_score = Vec::new();
    let mut t_bits = Vec::new();
    let mut t_fail = Vec::new();
    for e in &entries {
        e_dbin.push(e.dbin);
        e_phi.push(e.phi);
        e_kind.push(e.kind);
        e_sig.push(e.sig);
        e_start.push(e.start);
        e_off.push(t_end.len() as u32);
        e_cnt.push(e.trans.len() as u8);
        for tr in &e.trans {
            t_end.push(tr.end);
            t_score.push(tr.score);
            t_bits.push(tr.bits);
            t_fail.push(tr.fail);
        }
    }
    unsafe {
        let rc = (api.upload_memo)(
            n_entries as i32,
            e_dbin.as_ptr(),
            e_phi.as_ptr(),
            e_kind.as_ptr(),
            e_sig.as_ptr(),
            e_start.as_ptr(),
            e_off.as_ptr(),
            e_cnt.as_ptr(),
            t_end.len() as i32,
            t_end.as_ptr(),
            t_score.as_ptr(),
            t_bits.as_ptr(),
            t_fail.as_ptr(),
        );
        if rc != 0 {
            return Err("ri_gpugen_upload_memo failed".into());
        }
    }
    let up_s = t_up.elapsed().as_secs_f64();
    if progress {
        eprintln!(
            "warmup {warmup} clusters in {warm_s:.2} s -> {n_entries} memo entries ({} trans), uploaded in {up_s:.3} s",
            t_end.len()
        );
    }

    if bis_suffix {
        let t_suf = Instant::now();
        let build_fn = api.build_suffix_table.ok_or_else(|| {
            "ri_gpugen_build_suffix_table not found in CUDA library; rebuild rayink_gpugen".to_string()
        })?;
        let mut s_dbins = Vec::new();
        let mut s_dqs = Vec::new();
        for pat in &job.palette {
            let (dbin, dq) = plan::phase_bin(1.0 / pat.period_cb);
            if !s_dbins.contains(&dbin) && s_dbins.len() < 16 {
                s_dbins.push(dbin);
                s_dqs.push(dq as f32);
            }
        }
        for e in &entries {
            if s_dbins.len() >= 16 {
                break;
            }
            if !s_dbins.contains(&e.dbin) {
                let (_, dq) = plan::phase_bin((e.dbin as f64 * 5e-4).exp());
                s_dbins.push(e.dbin);
                s_dqs.push(dq as f32);
            }
        }
        unsafe {
            let rc = build_fn(s_dbins.len() as i32, s_dbins.as_ptr(), s_dqs.as_ptr());
            if rc != 0 {
                return Err("ri_gpugen_build_suffix_table failed".into());
            }
        }
        if progress {
            eprintln!(
                "precomputed BIS suffix table for {} period bin(s) in {:.3} s",
                s_dbins.len(),
                t_suf.elapsed().as_secs_f64()
            );
        }
    }

    let t_run = Instant::now();
    let job_arc = Arc::new(job.clone());
    let canon_packed = job.lock.canon().pack();
    let nphi = lp.phi_bins as f64;
    let phi_bins = lp.phi_bins;

    let (tx_gpu, rx_gpu) = sync_channel::<GpuBatchOut>(1);
    let (tx_ecc, rx_ecc) = sync_channel::<EccBatch>(1);

    let stats = std::thread::scope(|scope| {
        let j1 = job_arc.clone();
        let m1 = map.clone();
        let api_ref = &api;
        let h_gpu = scope.spawn(move || {
            let mut done = 0u64;
            while done < j1.clusters {
                let bn = batch.min(j1.clusters - done) as usize;
                let first = j1.first_cluster + done;
                let b_len = ecc::DESIGN_FRAMES * DC_PER_FRAME;
                let per_c: Vec<(Vec<u8>, Vec<f32>, Vec<f32>, Vec<i32>, Vec<u16>, FrameJob)> = (0..bn)
                    .into_par_iter()
                    .map(|ci| {
                        let idx = first + ci as u64;
                        let bis = ecc::bis_cluster(j1.psn(idx), j1.bis_flags);
                        let mut bis_flat = Vec::with_capacity(ecc::DESIGN_FRAMES * 3);
                        let mut phb_flat = Vec::with_capacity(b_len);
                        let mut dp_flat = Vec::with_capacity(b_len);
                        let mut dbin_flat = Vec::with_capacity(b_len);
                        let mut phi_flat = Vec::with_capacity(b_len);
                        let mut job0 = None;
                        let step = j1.color_step();
                        for f in 0..ecc::DESIGN_FRAMES {
                            bis_flat.extend_from_slice(&bis[f]);
                            if step >= DC_PER_FRAME {
                                let (_pat, p0, dp, boff) = j1.frame_target(m1.as_ref().as_ref(), idx, f);
                                let (dbin, dq) = plan::phase_bin(dp);
                                let mut blocks0 = [BlockTarget::uniform(0.0, 0.0, 0, 0.0); DC_PER_FRAME];
                                for j in 0..DC_PER_FRAME {
                                    let pb = p0 + dp * (j * BLOCK_CBS) as f64 + boff[j] as f64;
                                    let phi = ((pb.rem_euclid(1.0) * nphi).round() as u32 % phi_bins) as u16;
                                    phb_flat.push(pb as f32);
                                    dp_flat.push(dp as f32);
                                    dbin_flat.push(dbin);
                                    phi_flat.push(phi);
                                    if f == 0 {
                                        blocks0[j] = BlockTarget::uniform(pb, dp, dbin, dq);
                                    }
                                }
                                if f == 0 {
                                    job0 = Some(FrameJob { frame_no: 0, bis: bis[0], blocks: blocks0 });
                                }
                            } else {
                                let (_pats, phbs, dphs) = j1.frame_block_targets(m1.as_ref().as_ref(), idx, f);
                                let mut last_dp = f64::NAN;
                                let mut last_bin = (0i32, 0.0f64);
                                let mut blocks0 = [BlockTarget::uniform(0.0, 0.0, 0, 0.0); DC_PER_FRAME];
                                for j in 0..DC_PER_FRAME {
                                    let dp = dphs[j];
                                    if dp != last_dp {
                                        last_bin = plan::phase_bin(dp);
                                        last_dp = dp;
                                    }
                                    let pb = phbs[j];
                                    let phi = ((pb.rem_euclid(1.0) * nphi).round() as u32 % phi_bins) as u16;
                                    phb_flat.push(pb as f32);
                                    dp_flat.push(dp as f32);
                                    dbin_flat.push(last_bin.0);
                                    phi_flat.push(phi);
                                    if f == 0 {
                                        blocks0[j] = BlockTarget::uniform(pb, dp, last_bin.0, last_bin.1);
                                    }
                                }
                                if f == 0 {
                                    job0 = Some(FrameJob { frame_no: 0, bis: bis[0], blocks: blocks0 });
                                }
                            }
                        }
                        (bis_flat, phb_flat, dp_flat, dbin_flat, phi_flat, job0.unwrap())
                    })
                    .collect();

                let mut bis_all = Vec::with_capacity(bn * ecc::DESIGN_FRAMES * 3);
                let mut phb_all = Vec::with_capacity(bn * b_len);
                let mut dp_all = Vec::with_capacity(bn * b_len);
                let mut dbin_all = Vec::with_capacity(bn * b_len);
                let mut phi_all = Vec::with_capacity(bn * b_len);
                let mut job0_all = Vec::with_capacity(bn);
                for x in per_c {
                    bis_all.extend_from_slice(&x.0);
                    phb_all.extend_from_slice(&x.1);
                    dp_all.extend_from_slice(&x.2);
                    dbin_all.extend_from_slice(&x.3);
                    phi_all.extend_from_slice(&x.4);
                    job0_all.push(x.5);
                }

                let mut ldc_all = vec![0u8; bn * ecc::DESIGN_FRAMES * LDC_COLS];
                let mut st429_all = vec![0u32; bn];
                let mut dc430_all = vec![0u32; bn];
                let mut nonrobust_all = vec![0u32; bn];
                let mut score_all = vec![0f64; bn];
                let mut tm = [0f64; 8];
                let rc = unsafe {
                    (api_ref.design_batch)(
                        bn as i32,
                        bis_all.as_ptr(),
                        phb_all.as_ptr(),
                        dp_all.as_ptr(),
                        dbin_all.as_ptr(),
                        phi_all.as_ptr(),
                        canon_packed,
                        i32::from(bis_suffix),
                        ldc_all.as_mut_ptr(),
                        st429_all.as_mut_ptr(),
                        dc430_all.as_mut_ptr(),
                        nonrobust_all.as_mut_ptr(),
                        score_all.as_mut_ptr(),
                        tm.as_mut_ptr(),
                    )
                };
                if rc != 0 {
                    return Err(format!("ri_gpugen_design_batch failed: {rc}"));
                }
                if tx_gpu
                    .send(GpuBatchOut { first, bn, ldc_all, job0_all, st429_all, dc430_all, nonrobust_all, score_all })
                    .is_err()
                {
                    break;
                }
                done += bn as u64;
            }
            drop(tx_gpu);
            Ok(())
        });

        let j2 = job_arc.clone();
        let h_ecc = scope.spawn(move || {
            for gb in rx_gpu {
                let bn = gb.bn;
                let ldc_stride = ecc::DESIGN_FRAMES * LDC_COLS;
                let tail_frames = FRAMES - LAST_DESIGN;
                let per_c: Vec<(Vec<u8>, Vec<u8>)> = (0..bn)
                    .into_par_iter()
                    .map(|ci| {
                        let idx = gb.first + ci as u64;
                        let psn = j2.psn(idx);
                        let mut ldc_pad = vec![0u8; (ecc::DESIGN_FRAMES + 1) * LDC_COLS];
                        ldc_pad[..ldc_stride].copy_from_slice(&gb.ldc_all[ci * ldc_stride..(ci + 1) * ldc_stride]);
                        let user_base = ecc::solve_user(&ldc_pad, psn);
                        let rows = ecc::ecc_cluster(&user_base, psn, j2.bis_flags);
                        let tail = rows[LAST_DESIGN * FRAME_BYTES..FRAMES * FRAME_BYTES].to_vec();
                        (user_base, tail)
                    })
                    .collect();
                let mut user_base_all = Vec::with_capacity(bn * CLUSTER_USER);
                let mut rows_tail_all = Vec::with_capacity(bn * tail_frames * FRAME_BYTES);
                for (u, t) in per_c {
                    user_base_all.extend_from_slice(&u);
                    rows_tail_all.extend_from_slice(&t);
                }
                if tx_ecc
                    .send(EccBatch {
                        first: gb.first,
                        bn,
                        ldc_all: gb.ldc_all,
                        job0_all: gb.job0_all,
                        user_base_all,
                        rows_tail_all,
                        st429_all: gb.st429_all,
                        dc430_all: gb.dc430_all,
                        nonrobust_all: gb.nonrobust_all,
                        score_all: gb.score_all,
                    })
                    .is_err()
                {
                    break;
                }
            }
            drop(tx_ecc);
        });

        let mut img =
            OpenOptions::new().create(true).write(true).open(&job.out).map_err(|e| format!("open {}: {e}", job.out))?;
        let mut states_file = std::fs::File::create(job.states_path()).map_err(|e| format!("open states: {e}"))?;
        let strat = job.strategy.strategy();
        let link = LinkSummary::new(pp17::linking());
        let mut planner = plan::Planner::new(job.lock.params());
        let mut wide = job.lock.params();
        wide.rds_max = 40;
        wide.keep = 48;
        wide.beam = 30.0;
        wide.beam_in = 0.0;
        planner.wide = Some(wide);

        let canon = job.lock.canon();
        let mut bridge_cache = BridgeCache::new();
        let mut state = pp17::initial_state();
        let mut stats = GenStats::default();
        let ldc_stride = ecc::DESIGN_FRAMES * LDC_COLS;
        let tail_stride = (FRAMES - LAST_DESIGN) * FRAME_BYTES;
        let mut ldc_work = vec![0u8; (ecc::DESIGN_FRAMES + 1) * LDC_COLS];
        let mut done = 0u64;

        for eb in rx_ecc {
            let mut out_buf = Vec::with_capacity(eb.bn * CLUSTER_USER);
            let mut sbuf = Vec::with_capacity(eb.bn * 16);
            for ci in 0..eb.bn {
                let idx = eb.first + ci as u64;
                let psn = job.psn(idx);
                if !job.continuous() {
                    state = pp17::initial_state();
                }
                for v in [state.level as i32, state.rds, state.prev as i32, state.term as i32] {
                    sbuf.extend_from_slice(&v.to_le_bytes());
                }
                let start = BState {
                    prev: state.prev,
                    level: state.level,
                    a: 0,
                    fl: 0,
                    rds: state.rds as i16,
                    m2: crate::block::NO_M2,
                };
                let (bridged_entry, _) =
                    gen::solve_bridge_blocks(&mut planner, canon, &eb.job0_all[ci], start, Some(&mut bridge_cache));
                ldc_work[..ldc_stride].copy_from_slice(&eb.ldc_all[ci * ldc_stride..(ci + 1) * ldc_stride]);
                let mut user = eb.user_base_all[ci * CLUSTER_USER..(ci + 1) * CLUSTER_USER].to_vec();
                let mut rows_tail = eb.rows_tail_all[ci * tail_stride..(ci + 1) * tail_stride].to_vec();
                let mut bridged = false;
                if let Some((b20, bsc, bnr, fb)) = bridged_entry {
                    bridged = true;
                    if fb {
                        stats.bridge_fallbacks += 1;
                    }
                    stats.score += bsc as f64;
                    stats.nonrobust_decisions += bnr as u64;
                    ldc_work[..20].copy_from_slice(&b20);
                    ecc::apply_bridge_delta(&ldc_work, psn, &mut user, &mut rows_tail);
                } else {
                    stats.bridge_failures += 1;
                }
                let st429 = unpack_bstate(eb.st429_all[ci]);
                let mut st_tail =
                    ChanState { level: st429.level, rds: st429.rds as i32, prev: st429.prev, term: false };
                let dc0_mask = pp17::modulate_tail_fast(&rows_tail, LAST_DESIGN, &mut st_tail, &strat, &link);
                let tail_bad = dc0_mask != eb.dc430_all[ci];
                if tail_bad {
                    stats.tail_mismatch += 1;
                }
                if tail_bad || !bridged {
                    let full_rows = ecc::ecc_cluster(&user, psn, job.bis_flags);
                    let mut segs: Vec<Seg> = (0..FRAMES)
                        .map(|f| Seg::Frame {
                            bits: pp17::frame_bits(&full_rows[f * FRAME_BYTES..(f + 1) * FRAME_BYTES]),
                            no: f,
                        })
                        .collect();
                    segs.push(Seg::Raw(link.raw.clone()));
                    st_tail = state;
                    let mut out = ModOut::new();
                    let n = segs.len();
                    pp17::modulate(&mut segs, n, &mut st_tail, &strat, None, &mut out);
                }
                state = st_tail;
                stats.clusters += 1;
                stats.score += eb.score_all[ci];
                stats.frames_designed += ecc::DESIGN_FRAMES as u64;
                stats.nonrobust_decisions += eb.nonrobust_all[ci] as u64;
                out_buf.extend_from_slice(&user);
            }
            img.seek(SeekFrom::Start(eb.first * CLUSTER_USER as u64)).map_err(|e| format!("seek: {e}"))?;
            img.write_all(&out_buf).map_err(|e| format!("write: {e}"))?;
            states_file.write_all(&sbuf).map_err(|e| format!("write states: {e}"))?;
            done += eb.bn as u64;
            if progress {
                let el = t_run.elapsed().as_secs_f64();
                eprintln!("  gpugen {done}/{} clusters ({el:.2} s, {:.1} clusters/s)", job.clusters, done as f64 / el);
            }
        }
        let gres = h_gpu.join().unwrap();
        let _ = h_ecc.join();
        gres?;
        stats.seconds = t_total.elapsed().as_secs_f64();
        Ok::<GenStats, String>(stats)
    })?;
    Ok(stats)
}

// ------------------------------------------------------------------ GPU Verifier ----

type AccResetFn = unsafe extern "C" fn(i32, i32, i32) -> i32;
type AccFinishFn = unsafe extern "C" fn(i32, i32, i32, *mut f32, *mut f32) -> i32;
type VerifyBatchFn = unsafe extern "C" fn(
    i32,
    i32,
    i32,
    i32,
    *const u8,
    *const u8,
    *const f32,
    *const f32,
    *const u32,
    *const i32,
    i32,
    *mut f32,
    *mut u32,
    *mut i32,
    *mut u64,
    *mut i32,
    *mut u64,
) -> i32;

struct GpuVerifyApi {
    acc_reset: AccResetFn,
    acc_finish: AccFinishFn,
    batch: VerifyBatchFn,
}

fn load_vgpu(path: &str) -> Result<GpuVerifyApi, String> {
    unsafe {
        let h = open_lib(path)?;
        Ok(GpuVerifyApi {
            acc_reset: std::mem::transmute(get_sym(h, path, b"ri_gpu_acc_reset\0")?),
            acc_finish: std::mem::transmute(get_sym(h, path, b"ri_gpu_acc_finish\0")?),
            batch: std::mem::transmute(get_sym(h, path, b"ri_gpu_verify_batch\0")?),
        })
    }
}

fn read_state(hints: &[u8], i: u64) -> Option<ChanState> {
    let o = i as usize * 16;
    if hints.len() < o + 16 {
        return None;
    }
    let v: Vec<i32> = (0..4).map(|q| i32::from_le_bytes(hints[o + 4 * q..o + 4 * q + 4].try_into().unwrap())).collect();
    Some(ChanState { level: v[0] as i8, rds: v[1], prev: v[2] as u8, term: v[3] != 0 })
}

#[derive(Clone, Copy)]
struct VerifyAccSpec {
    nr: usize,
    nt: usize,
    r_in: f64,
    r_out: f64,
}

struct VerifyBatchData {
    done: u64,
    bn: u64,
    rows: Vec<u8>,
    states: Vec<u8>,
    phb: Vec<f32>,
    dp: Vec<f32>,
    pat_cell: Vec<u32>,
    var: Vec<u8>,
    vlist: Vec<i32>,
}

#[allow(clippy::too_many_arguments)]
fn prepare_verify_batch(
    job: &Job,
    map: Option<&MixMap>,
    hints: &[u8],
    img: &mut std::fs::File,
    done: u64,
    bn: u64,
    ve: u64,
    step: usize,
    groups: usize,
    acc_grid: Option<VerifyAccSpec>,
) -> VerifyBatchData {
    let mut data = vec![0u8; bn as usize * CLUSTER_USER];
    img.seek(SeekFrom::Start((job.first_cluster + done) * CLUSTER_USER as u64)).unwrap();
    img.read_exact(&mut data).unwrap();
    let preps: Vec<(Vec<u8>, [u8; 8], Vec<f32>, Vec<f32>, Vec<u32>, u8)> = (0..bn)
        .into_par_iter()
        .map(|i| {
            let idx = job.first_cluster + done + i;
            let user = &data[i as usize * CLUSTER_USER..(i as usize + 1) * CLUSTER_USER];
            let rows = ecc::ecc_cluster(user, job.psn(idx), job.bis_flags);
            let mut phb = vec![0f32; FRAMES * DC_PER_FRAME];
            let mut dp = vec![0f32; FRAMES * groups];
            let mut pat_cell = vec![0u32; FRAMES * groups];
            let g_geom = &job.geometry;
            let zc = job.zone_cluster(idx);
            let cb_mm = g_geom.cb_nm * 1e-6;
            for fr in 0..FRAMES {
                let (pats, phbs, dphs) = job.frame_block_targets(map, idx, fr);
                for j in 0..DC_PER_FRAME {
                    phb[fr * DC_PER_FRAME + j] = phbs[j].rem_euclid(1.0) as f32;
                }
                let (ri_base, t0_acc, dturns_acc) = if let Some(ag) = acc_grid {
                    let x0 = g_geom.frame_x(zc, fr);
                    let r_mm = g_geom.radius_mm(x0);
                    let ri = ((r_mm - ag.r_in) / (ag.r_out - ag.r_in) * ag.nr as f64).floor();
                    if ri >= 0.0 && (ri as usize) < ag.nr {
                        let t0 = g_geom.turns(x0) + g_geom.theta0_turns;
                        let dt = cb_mm / (std::f64::consts::TAU * r_mm);
                        (Some(ri as usize * ag.nt), t0, dt)
                    } else {
                        (None, 0.0, 0.0)
                    }
                } else {
                    (None, 0.0, 0.0)
                };
                for g in 0..groups {
                    let j0 = g * step;
                    let j1 = (j0 + step).min(DC_PER_FRAME);
                    let pat = pats[j0] as u32;
                    dp[fr * groups + g] = dphs[j0] as f32;
                    let cell_plus_1: u32 = if let (Some(ag), Some(rb)) = (acc_grid, ri_base) {
                        let dx = ((j0 + j1) * BLOCK_CBS) as f64 * 0.5;
                        let az = (t0_acc + dx * dturns_acc).rem_euclid(1.0);
                        let ti = (az * ag.nt as f64) as usize % ag.nt;
                        (rb + ti + 1) as u32
                    } else {
                        0
                    };
                    pat_cell[fr * groups + g] = (cell_plus_1 << 4) | (pat & 0xF);
                }
            }
            let st = read_state(hints, done + i).expect("state");
            let r = (st.rds as u32).to_le_bytes();
            let do_var = if ve > 0 && ((done + i) % ve == 0) { 1u8 } else { 0u8 };
            (rows, [st.level as u8, st.prev, st.term as u8, 0, r[0], r[1], r[2], r[3]], phb, dp, pat_cell, do_var)
        })
        .collect();
    let mut rows = Vec::with_capacity(bn as usize * FRAMES * FRAME_BYTES);
    let mut states = Vec::with_capacity(bn as usize * 8);
    let mut phb = Vec::with_capacity(bn as usize * FRAMES * DC_PER_FRAME);
    let mut dp = Vec::with_capacity(bn as usize * FRAMES * groups);
    let mut pat_cell = Vec::with_capacity(bn as usize * FRAMES * groups);
    let mut var = Vec::with_capacity(bn as usize);
    for p in &preps {
        rows.extend_from_slice(&p.0);
        states.extend_from_slice(&p.1);
        phb.extend_from_slice(&p.2);
        dp.extend_from_slice(&p.3);
        pat_cell.extend_from_slice(&p.4);
        var.push(p.5);
    }
    let vlist: Vec<i32> = (0..bn as usize).filter(|&i| var[i] != 0).map(|i| i as i32).collect();
    VerifyBatchData { done, bn, rows, states, phb, dp, pat_cell, var, vlist }
}

/// Verify a generated image in-process using the optional CUDA verifier shared library.
pub fn verify_gpu(
    job: &Job,
    dll_path: &str,
    variants_every: u64,
    batch: usize,
    acc: Option<(usize, usize, f64, f64)>,
    progress: bool,
) -> Result<VerifyOutput, String> {
    if job.sub_divisions() != 1 {
        return Err("GPU verifier does not support sub_blocks > 1 (2.57 um mode); use CPU verify instead".into());
    }
    let batch = if batch == 0 { 8192u64 } else { batch as u64 };
    let step = job.color_step();
    let groups = (DC_PER_FRAME + step - 1) / step;
    let api = load_vgpu(dll_path)?;
    let map = job.load_map();
    let mut hints = Vec::new();
    std::fs::File::open(job.states_path())
        .map_err(|e| format!("open states {}: {e}", job.states_path()))?
        .read_to_end(&mut hints)
        .map_err(|e| format!("read states: {e}"))?;
    let n = job.clusters;
    let t0 = Instant::now();
    let mut chain_breaks = 0u64;
    let mut carry: Option<ChanState> = read_state(&hints, 0);
    let k = job.palette.len();
    let acc_grid = acc.map(|(nr, nt, r_in, r_out)| VerifyAccSpec { nr, nt, r_in, r_out });
    let (nr, nt) = acc_grid.map(|a| (a.nr, a.nt)).unwrap_or((0, 0));
    unsafe {
        if (api.acc_reset)(nr as i32, nt as i32, k as i32) != 0 {
            return Err("gpu acc_reset failed".into());
        }
    }
    let mut sum_a = vec![(0f64, 0f64); k];
    let mut sum_a_all = vec![(0f64, 0f64); k];
    let mut sum_abs = vec![0f64; k];
    let mut sum_re = vec![0f64; k];
    let mut sum_bound = vec![0f64; k];
    let mut ncbs = vec![0u64; k];
    let mut ncbs_all = vec![0u64; k];
    let mut variant_diff = vec![0u64; 16];
    let mut variant_clusters = 0u64;
    let mut designed_bits = 0u64;
    let mut rmin = i32::MAX;
    let mut rmax = i32::MIN;
    let mut hist = [0u64; 12];
    let strat_code = {
        let s = &job.strategy;
        let c = match s.criterion.as_str() {
            "" | "end" => 0,
            "pre" => 1,
            "peak" => 2,
            "sumsq" => 3,
            other => return Err(format!("unknown DC criterion {other}")),
        };
        c + 4 * s.placeholder as i32 + 8 * s.tie as i32
    };
    let map_arc = Arc::new(map);
    let hints_arc = Arc::new(hints);
    std::thread::scope(|scope| {
        let (tx, rx) = sync_channel::<VerifyBatchData>(1);
        let jobp = job.clone();
        let ma = map_arc.clone();
        let ha = hints_arc.clone();
        scope.spawn(move || {
            let mut img = std::fs::File::open(&jobp.out).expect("open image");
            let mut done = 0u64;
            while done < n {
                let bn = batch.min(n - done);
                let b = prepare_verify_batch(
                    &jobp,
                    ma.as_ref().as_ref(),
                    &ha,
                    &mut img,
                    done,
                    bn,
                    variants_every,
                    step,
                    groups,
                    acc_grid,
                );
                if tx.send(b).is_err() {
                    break;
                }
                done += bn;
            }
        });
        for b in rx {
            let mut pf32 = vec![0f32; b.bn as usize * k * 7];
            let mut pu32 = vec![0u32; b.bn as usize * k * 2];
            let mut rds = vec![0i32; b.bn as usize * 2];
            let mut histv = vec![0u64; b.bn as usize * 12];
            let mut end = vec![0i32; b.bn as usize * 4];
            let mut vd = vec![0u64; b.bn as usize * 16];
            let rc = unsafe {
                (api.batch)(
                    b.bn as i32,
                    step as i32,
                    k as i32,
                    strat_code,
                    b.rows.as_ptr(),
                    b.states.as_ptr(),
                    b.phb.as_ptr(),
                    b.dp.as_ptr(),
                    b.pat_cell.as_ptr(),
                    b.vlist.as_ptr(),
                    b.vlist.len() as i32,
                    pf32.as_mut_ptr(),
                    pu32.as_mut_ptr(),
                    rds.as_mut_ptr(),
                    histv.as_mut_ptr(),
                    end.as_mut_ptr(),
                    vd.as_mut_ptr(),
                )
            };
            if rc != 0 {
                return Err("gpu verify batch failed".into());
            }
            for i in 0..b.bn as usize {
                if job.continuous() {
                    if let Some(prev) = carry {
                        let h = read_state(&hints_arc, b.done + i as u64).unwrap();
                        if h != prev {
                            chain_breaks += 1;
                        }
                    }
                    carry = Some(ChanState {
                        level: end[i * 4] as i8,
                        rds: end[i * 4 + 1],
                        prev: end[i * 4 + 2] as u8,
                        term: end[i * 4 + 3] != 0,
                    });
                }
                rmin = rmin.min(rds[i * 2]);
                rmax = rmax.max(rds[i * 2 + 1]);
                for q in 0..12 {
                    hist[q] += histv[i * 12 + q];
                }
                if b.var[i] != 0 {
                    variant_clusters += 1;
                    designed_bits += ((ecc::DESIGN_FRAMES - 1) * FRAME_CBS - 12) as u64;
                    for q in 0..16 {
                        variant_diff[q] += vd[i * 16 + q];
                    }
                }
                for p in 0..k {
                    let foff = (i * k + p) * 7;
                    let uoff = (i * k + p) * 2;
                    sum_a[p].0 += pf32[foff] as f64;
                    sum_a[p].1 += pf32[foff + 1] as f64;
                    sum_a_all[p].0 += pf32[foff + 2] as f64;
                    sum_a_all[p].1 += pf32[foff + 3] as f64;
                    sum_abs[p] += pf32[foff + 4] as f64;
                    sum_re[p] += pf32[foff + 5] as f64;
                    sum_bound[p] += pf32[foff + 6] as f64;
                    ncbs[p] += pu32[uoff] as u64;
                    ncbs_all[p] += pu32[uoff + 1] as u64;
                }
            }
            if progress && ((b.done + b.bn) % (batch * 2) == 0 || b.done + b.bn == n) {
                eprintln!("  gpu verified {}/{} clusters ({:.1} s)", b.done + b.bn, n, t0.elapsed().as_secs_f64());
            }
        }
        Ok::<(), String>(())
    })?;
    let acc_out = if nr > 0 {
        let mut accmap = vec![0f32; nr * nt * k * 2];
        let mut accn = vec![0f32; nr * nt * k];
        unsafe {
            if (api.acc_finish)(nr as i32, nt as i32, k as i32, accmap.as_mut_ptr(), accn.as_mut_ptr()) != 0 {
                return Err("gpu acc_finish failed".into());
            }
        }
        Some(AccGrid { nr, nt, k, acc: accmap, n: accn })
    } else {
        None
    };
    let mut patterns = Vec::with_capacity(k);
    for p in 0..k {
        let nb = ncbs[p] as f64;
        let nba = ncbs_all[p] as f64;
        patterns.push(PatStats {
            name: job.palette[p].name.clone(),
            period_cb: job.palette[p].period_cb,
            frames: ncbs[p] / FRAME_CBS as u64,
            amp_coherent: if nb > 0.0 { (sum_a[p].0.powi(2) + sum_a[p].1.powi(2)).sqrt() / nb } else { 0.0 },
            amp_frame: if nb > 0.0 { sum_abs[p] / nb } else { 0.0 },
            eff_vs_binary_bound: if sum_bound[p] > 0.0 { sum_re[p] / sum_bound[p] } else { 0.0 },
            amp_coherent_all: if nba > 0.0 {
                (sum_a_all[p].0.powi(2) + sum_a_all[p].1.powi(2)).sqrt() / nba
            } else {
                0.0
            },
        });
    }
    Ok(VerifyOutput {
        stats: VerifyStats {
            clusters: n,
            chain_breaks,
            rds_min: rmin,
            rds_max: rmax,
            run_hist: hist.to_vec(),
            patterns,
            variant_clusters,
            variant_diff_bits: variant_diff,
            designed_bits_checked: designed_bits,
            seconds: t0.elapsed().as_secs_f64(),
        },
        acc: acc_out,
        levels: None,
    })
}
