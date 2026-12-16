//! GPU-vs-CPU parity for `gemv_id_misc` across ALL 19 quantized canonical formats
//! (grouped-MoE decode, M = 1, `ids = [2, 0]`, `apply_rw = 1`) at `K = 512` and `K = 2048`.
//!
//! `inkling_ops.rs` only covers 7 formats (Q5_0/IQ4_NL/IQ4_XS/Q4_K/Q5_K/Q8_0/Q6_K) and
//! `qwen35_ops.rs` adds Q3_K/IQ3_S/Q5_K. The IQ1/IQ2/IQ3 grid branches were never checked
//! against `quant::gemv_ref` — this test closes that gap (they need the `tables_u32()`
//! codebook buffer, so `pipe_id_misc_m_tab` must be used, not the 9-arg `pipe_id_misc`).

use kernels::inkling::*;
use quant::{gemv_ref, quantize_acts, segments, Canonical, STREAM_CODES, STREAM_PARAMS};
use vk::{Buf, Gpu, Item};

fn buf_f32(gpu: &Gpu, data: &[f32]) -> Buf {
    let b = gpu.alloc((data.len().max(1) * 4) as u64).unwrap();
    if !data.is_empty() {
        gpu.write_buf(&b, bytemuck::cast_slice(data)).unwrap();
    }
    b
}

fn buf_u32(gpu: &Gpu, data: &[u32]) -> Buf {
    let b = gpu.alloc((data.len().max(1) * 4) as u64).unwrap();
    if !data.is_empty() {
        gpu.write_buf(&b, bytemuck::cast_slice(data)).unwrap();
    }
    b
}

fn read_f32(gpu: &Gpu, b: &Buf, n: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; n];
    gpu.read_buf(b, bytemuck::cast_slice_mut(&mut v)).unwrap();
    v
}

fn pack_q8(x: &[f32]) -> (Vec<i32>, Vec<f32>) {
    let (q, sa) = quantize_acts(x);
    let mut words = vec![0u32; x.len() / 4];
    for (i, &v) in q.iter().enumerate() {
        words[i / 4] |= (v as u8 as u32) << ((i % 4) * 8);
    }
    (words.into_iter().map(|w| w as i32).collect(), sa)
}

fn split_streams(c: Canonical, raw: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let bb = c.block_bytes() as usize;
    let (mut codes, mut params) = (Vec::new(), Vec::new());
    for blk in raw.chunks_exact(bb) {
        for (stream, start, len) in segments(c) {
            let s = &blk[*start as usize..*start as usize + *len as usize];
            if *stream == STREAM_CODES { codes.extend_from_slice(s); } else { params.extend_from_slice(s); }
        }
    }
    (codes, params)
}

fn det_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut x = seed;
    let mut out = vec![0u8; len];
    for b in &mut out {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *b = (x >> 32) as u8;
    }
    out
}

fn try_vk_gpu() -> Option<Gpu> {
    if std::env::var_os("LUNATIC_FORCE_NO_GPU").is_some() {
        return None;
    }
    match Gpu::new() {
        Ok(g) => Some(g),
        Err(e) => {
            if std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1") {
                panic!("LUNATIC_REQUIRE_GPU=1 but vk::Gpu::new() failed: {e}");
            }
            eprintln!("skipping GPU kernel test: {e}");
            None
        }
    }
}

/// Force every 16-bit half in the buffer to be finite and small so random bytes never
/// produce NaN/Inf scales (both the kernel and `quant::gemv_ref` read the same bytes).
fn sanitize_halves(raw: &mut [u8]) {
    for i in (0..raw.len().saturating_sub(1)).step_by(2) {
        raw[i + 1] = (raw[i + 1] & 0x83) | (6 << 2);
    }
}

#[test]
fn gemv_id_misc_all_formats_match_cpu_ref() {
    let Some(gpu) = try_vk_gpu() else { return };
    let btab = buf_u32(&gpu, &kernels::tables_u32());

    let all = [
        (MISC_Q5_0, Canonical::Q5_0),
        (MISC_IQ4_NL, Canonical::Iq4Nl),
        (MISC_IQ4_XS, Canonical::Iq4Xs),
        (MISC_Q4_K, Canonical::Q4K),
        (MISC_Q5_K, Canonical::Q5K),
        (MISC_Q8_0, Canonical::Q8),
        (MISC_Q6_K, Canonical::Q6K),
        (MISC_Q2_K, Canonical::Q2K),
        (MISC_IQ3_S, Canonical::Iq3S),
        (MISC_Q3_K, Canonical::Q3K),
        (MISC_Q4_0, Canonical::Q4_0),
        (MISC_Q4_1, Canonical::Q4_1),
        (MISC_Q5_1, Canonical::Q5_1),
        (MISC_IQ3_XXS, Canonical::Iq3Xxs),
        (MISC_IQ2_S, Canonical::Iq2S),
        (MISC_IQ2_XS, Canonical::Iq2Xs),
        (MISC_IQ2_XXS, Canonical::Iq2Xxs),
        (MISC_IQ1_S, Canonical::Iq1S),
        (MISC_IQ1_M, Canonical::Iq1M),
    ];

    let mut failures: Vec<String> = Vec::new();
    for (fmt_id, canon) in all {
        for k in [512usize, 2048usize] {
            let rows = 16usize;
            let n_exp = 3usize;
            let be = canon.block_elems() as usize;
            let bb = canon.block_bytes() as usize;
            let nb = k / be;
            let mut raw = det_bytes(n_exp * rows * nb * bb, 0xCAFE + fmt_id as u64 * 17 + k as u64);
            sanitize_halves(&mut raw);
            let (codes, params) = split_streams(canon, &raw);
            let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.09).sin()).collect();
            let (q8, sa) = pack_q8(&x);
            let ids = [2u32, 0u32];
            let rw = [2.5f32, 5.5];

            let bc = gpu.alloc(codes.len().next_multiple_of(4) as u64).unwrap();
            let mut cpad = codes.clone();
            cpad.resize(codes.len().next_multiple_of(4), 0);
            gpu.write_buf(&bc, &cpad).unwrap();
            let bp = gpu.alloc(params.len().next_multiple_of(4) as u64).unwrap();
            let mut ppad = params.clone();
            ppad.resize(params.len().next_multiple_of(4), 0);
            gpu.write_buf(&bp, &ppad).unwrap();
            let bq = gpu.alloc((q8.len() * 4) as u64).unwrap();
            gpu.write_buf(&bq, bytemuck::cast_slice(&q8)).unwrap();
            let bs = buf_f32(&gpu, &sa);
            let bid = buf_u32(&gpu, &ids);
            let brw = buf_f32(&gpu, &rw);
            let bo = buf_f32(&gpu, &vec![0.0; 2 * rows]);

            let pipe = pipe_id_misc_m_tab(&gpu, fmt_id, 1, &bc, &bp, &bq, &bs, &bid, &brw, &bo, &btab).unwrap();
            let pc = PcIdMisc { n_rows: rows as u32, n_blocks: nb as u32, act_stride_u32: 0, sa_stride: 0, apply_rw: 1 };
            gpu.run_items(&[Item::Dispatch2(&pipe, bytemuck::bytes_of(&pc), (rows as u32).div_ceil(8), 2, true)], 1)
                .unwrap();
            let got = read_f32(&gpu, &bo, 2 * rows);

            let cpb: usize = segments(canon).iter().filter(|(s, _, _)| *s == STREAM_CODES).map(|(_, _, l)| *l as usize).sum();
            let ppb: usize = segments(canon).iter().filter(|(s, _, _)| *s == STREAM_PARAMS).map(|(_, _, l)| *l as usize).sum();
            let exp_c = rows * nb * cpb;
            let exp_p = rows * nb * ppb;
            for (slot, &eid) in ids.iter().enumerate() {
                let e = eid as usize;
                let mut want = gemv_ref(
                    canon,
                    &codes[e * exp_c..(e + 1) * exp_c],
                    &params[e * exp_p..(e + 1) * exp_p],
                    rows as u64,
                    k as u64,
                    &x,
                );
                for v in &mut want { *v *= rw[slot]; }
                let label = format!("{canon:?} K={k} slot={slot}");
                let scale = want.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
                let worst = got[slot * rows..(slot + 1) * rows]
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b).abs() / scale)
                    .fold(0.0f32, f32::max);
                if worst > 1e-4 {
                    failures.push(format!("{label}: worst rel err {worst:.3e}"));
                }
            }
        }
    }
    if !failures.is_empty() {
        panic!("gemv_id_misc parity failures:\n{}", failures.join("\n"));
    }
}
