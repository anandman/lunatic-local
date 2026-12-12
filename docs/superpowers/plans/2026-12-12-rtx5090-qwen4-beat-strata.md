# NVIDIA RTX 5090 (`sm_120a`) Qwen4-35B-A3B Beat-Strata Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `lunatic-local` beat Strata 0.2.29 decisively on NVIDIA RTX 5090 (`sm_120a`, 32 GiB, 170 SMs) across prefill, decode, and `temperature=0` determinism on both `Qwen4-35B-A3B-UD-IQ4_XS` (31.5 GB GGUF) and `RadixArk/Qwen4-35B-A3B-NVFP4` (HF safetensors).

**Architecture:** Fix non-deterministic Split-K FP32 `atomicAdd` and radix top-k tie races; eliminate the 13,758-step serial MTP prefill loop and missing `IQ4_XS` `M=2..4` MoE `w2` specialization; add Tensor-Core sparse QSA prefill (`q4_qsa_sparse_prefill_tc`) and Tensor-Core indexer scoring (`q4_qsa_idx_score_tc`) so `d_part_o` shrinks to decode-only and 32 GiB GPUs unlock `chunk = 2048`; upgrade host PLE to zero-copy `memmap2::Mmap` with pinned `HostMappedBuffer` async DMA staging; saturate all 170 SMs on `sm_120a` decode & MoE prefill via PDL, Split-K `M=1` `hc_down`, merged sibling projections, `QSA_SPLIT_K = 32`, and `BK=128` MoE `IMMA32`; and flip `Q4_HC_DOWN_M1` to default-ON on HF NVFP4.

**Tech Stack:** Rust (`crates/cuda`, `crates/serve`, `crates/cli`, `memmap2`, `bytemuck`, `cudarc`), CUDA C++17 PTX (`nvcc 13.1`, dual-arch `sm_120a,sm_86`, zero `cuBLAS`/`NCCL`).

**Spec:** `docs/superpowers/specs/2026-12-12-rtx5090-qwen4-beat-strata-design.md`

## Global Constraints

- Zero `libcublas`, `libnccl`, `libcudart`, or static `libcuda` dependencies (`dlopen("libcuda.so.1")` only, `GLIBC <= 2.35`).
- Dual-arch embedded cubin compilation (`CUDA_ARCHS=sm_120a,sm_86`) must succeed with `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads` (`STACK:0, LOCAL:0`) on every new or modified kernel.
- No new crate dependencies (`memmap2` is already in `crates/cuda/Cargo.toml`).
- Preserve 100% ABI compatibility for `qwen35.rs`, `flint.rs`, `TP=2`, and 24 GiB RTX 3090 VRAM safety (`chunk = 512` stays unchanged on `< 30 GiB` cards).
- Every kernel and engine change keeps bit-exact or `< 2e-3` / `< 1e-2` parity against its CPU/scalar reference and `0` `compute-sanitizer --tool racecheck` hazards.
- Never share a Split-K scratch buffer across concurrent CUDA streams (`self.stream` vs `self.stream_aux`).

## Review Focus

1. **Chunk crossing the `2048`-token dense-to-sparse QSA boundary mid-chunk** (e.g., `pos0 = 1536, m = 2048`): tokens `0..511` must take the dense causal path while tokens `512..2047` take the sparse `idx_sel` + tail path inside the same `q4_qsa_sparse_prefill_tc` launch — pinned by `qwen4_qsa_sparse_prefill_tc_and_idx_score_tc_parity` in Task 3.
2. **All-zero or heavily tied indexer scores at `q4_qsa_idx_topk` pivot** (common when `ReLU` zeros out negative dot products): deterministic lowest-index tie-breaking and strictly ascending output without out-of-bounds writes when `count(== piv) > rem` — pinned by `qwen4_qsa_idx_topk_deterministic_ties_and_sorted` in Task 1.
3. **Small/toy model or small `max_rows` during batched `blk.40` MTP prefill** (e.g., `tp2_qwen4_parity` toy checkpoint with `n_embd = 64`, `max_rows = 16`): `sub_m` must dynamically clamp from available `d_delta_out` / `d_qkvz` byte sizes and fall back cleanly to `sub_m = 1` on dedicated `d_mtp_*` buffers — pinned by `qwen4_batched_mtp_prefill_matches_serial_m1` in Task 2.
4. **Split-K scratch exhaustion on wide matrices** (`split_k * m * n * 4 > scratch_bytes`, or `splitk_scratch == None` on `stream_aux`): `QscLinear::launch_prequant_ex` must cleanly clamp `split_k = 1` instead of writing past the end of `d_exp_partials` or racing across streams — pinned by `qsc_splitk_deterministic_and_scratch_clamp` in Task 1.
5. **Restricted `RLIMIT_MEMLOCK` or `LUNATIC_PLE_PREAD=1` fallback on `HostMmap` + pinned staging**: opening `Q4Scratch` and `CudaPleStore` must fall back cleanly to pre-allocated pageable `Vec` / `PlePreadTable` without failing startup, and `HostMmap` must produce bit-exact output vs `HostPread` across `M = 1` and `M = 64` — pinned by `qwen4_host_mmap_ple_matches_pread` in Task 5.

---

## File Structure

- `crates/cuda/src/params.rs` — add `QscSplitKReduceArgs` (32 bytes, `#[repr(C)]`); keep `QscLinearArgs`, `Q4HcArgs`, `Q4QsaArgs`, `Q4MoeArgs` byte-compatible.
- `crates/cuda/cu/qsc_common.cuh` — mirror `struct QscSplitKReduceArgs` with `static_assert(sizeof == 32)`.
- `crates/cuda/cu/qsc_gemm_imma.cu` — deterministic Split-K plane writes + `qsc_splitk_reduce_f32`; `BK = 128` + `cp.async.cg` upgrade for `qsc_moe_{w13,w2}_imma32_impl`.
- `crates/cuda/cu/qsc_gemv.cu` — `qsc_moe_w2_iq4xs_dp4a`, `qsc_moe_w13_q4k_dp4a`, `IQ4_NL` MoE `m1`/`dp4a`; `qsc_gemv_*_m1_sk` Split-K `M=1` GEMV (7 hot formats); fused 2-row `x_q8` + warp-shared `IQ4_XS` header in `qsc_moe_w13_m1_impl`; `lf_pdl_wait()` / `lf_pdl_launch()` across `M <= 4` decode kernels.
- `crates/cuda/cu/qwen4_ops.cu` — deterministic sorted `q4_qsa_idx_topk`; batched `q4_mtp_prep_q8`; `q4_qsa_idx_score_tc` + `q4_qsa_sparse_prefill_tc`; Split-K reduction in `q4_hc_lo_silu_q8`; contiguous `[gate|up]` in `q4_swiglu_q8`; opt-in interleaved `[k|v]` in `q4_qsa_prep`; multi-CTA `q4_moe_shexp_combine`; `lf_pdl_wait()` / `lf_pdl_launch()` on decode kernels.
- `crates/cuda/src/qsc_cuda.rs` — `QscLinear::launch_prequant_ex` with deterministic `splitk_scratch`, `QscLinear::launch_m1_splitk`, dynamic `kernels.sm_count` in `qsc_q6kp_rescore`, `IQ4_XS`/`Q4_K`/`IQ4_NL` MoE `dp4a`/`m1` routing, PDL launch flag on `m <= 4`.
- `crates/cuda/src/runtime.rs` — `DeviceBuffer::write_from_pinned_async(dst_off, src_ptr, len, stream)` helper.
- `crates/cuda/src/qwen4.rs` — wire deterministic Split-K (`d_exp_partials` on `self.stream`, `None` on `stream_aux`), batched `blk.40` MTP prefill (aliasing `d_delta_out` / `d_qkvz`), TC indexer & TC sparse QSA prefill, decode-only `d_part_o` + `qsa_split_k = 32` (`sm_count >= 128`), 32 GiB `chunk = 2048` policy, `CudaPleStore::HostMmap` + pinned staging, merged `[w_sh_gate; w_sh_up]` & `[w_k; w_v]`, Split-K `M=1` `hc_down`, PDL on `m <= 4`.
- `crates/cuda/src/qwen4_runner.rs` — default-ON `Q4_HC_DOWN_M1` (`!env_flag("Q4_NO_HC_DOWN_M1")`).
- `crates/serve/src/lib.rs` — pass `Qwen4` 32 GiB `chunk = 2048` default (for `ctx <= 65_536`).
- `crates/cli/src/budget.rs` & `crates/cli/tests/budget.rs` — keep `lunatic-local info` aligned with 32 GiB Qwen4 memory assumptions.
- `crates/cuda/tests/qsc_parity.rs` & `crates/cuda/tests/qwen4_kernels.rs` — unit & parity tests for all 6 workstreams and all 5 Review Focus items.

---

### Task 1: Deterministic Split-K GEMM Reduction & Deterministic Sorted `q4_qsa_idx_topk`

**Files:**
- Modify: `crates/cuda/src/params.rs` (add `QscSplitKReduceArgs`)
- Modify: `crates/cuda/cu/qsc_common.cuh` (mirror `QscSplitKReduceArgs`)
- Modify: `crates/cuda/cu/qsc_gemm_imma.cu:1810-1835, 2295-2320, 2505-2525` (plane writes + `qsc_splitk_reduce_f32`)
- Modify: `crates/cuda/src/qsc_cuda.rs:585-900` (`launch_prequant_ex`, deterministic Split-K dispatch)
- Modify: `crates/cuda/cu/qwen4_ops.cu:1931-2019` (warp-ballot deterministic sorted `q4_qsa_idx_topk`)
- Modify: `crates/cuda/src/qwen4.rs` (pass `d_exp_partials` as `splitk_scratch` on `self.stream`, `None` on `stream_aux`)
- Test: `crates/cuda/tests/qsc_parity.rs:608-670`, `crates/cuda/tests/qwen4_kernels.rs`

**Interfaces:**
- Produces:
  - `params::QscSplitKReduceArgs { pub partials: DPtr, pub out: DPtr, pub total_elems: i32, pub split_k: i32, pub mode: i32, pub unpadded_n: i32, pub n: i32, pub softcap: f32 }` (`size_of == 40`, 8-byte aligned).
  - CUDA kernel `qsc_splitk_reduce_f32(const __grid_constant__ QscSplitKReduceArgs a)` in `qsc_gemm_imma.cu`.
  - `QscLinear::launch_prequant_ex(&self, kernels: &Kernels, stream: &Stream, x_bf16_ptr: u64, x_q8_ptr: u64, x_ds_ptr: u64, out_ptr: u64, m: usize, mode: i32, softcap: f32, unpadded_n: usize, splitk_scratch: Option<(u64, usize)>) -> Result<()>`.
  - Existing `QscLinear::launch_prequant(...)` delegates to `launch_prequant_ex(..., None)` (so `split_k = 1`, 100% deterministic for all existing callers).

- [ ] **Step 1: Add failing tests for deterministic Split-K + scratch clamp and deterministic sorted `q4_qsa_idx_topk` with ties**
  - In `crates/cuda/tests/qsc_parity.rs`: add `qsc_splitk_deterministic_and_scratch_clamp` (calls `launch_prequant_ex` with a `[split_k * m * n * 4]` buffer 10× on `Iq4Xs`, `Q4K`, `Q5K`, `Q8`, `Bf16` and asserts **exact bit equality** across all 10 runs + parity `< tol` vs CPU oracle; also tests `splitk_scratch = Some((ptr, 16))` too-small clamp and `None` both succeed with exact parity) and verify `qsc_splitk_reduce_f32` symbol is embedded in both `sm_86` and `sm_120a`.
  - In `crates/cuda/tests/qwen4_kernels.rs`: add `qwen4_qsa_idx_topk_deterministic_ties_and_sorted` (passes `n_pool = 1024, top_blk = 128` with 60 strictly above pivot, 300 exact ties at pivot including zeros, runs 10× and asserts identical sorted ascending output matching lowest-index tie-break).
  - Verify compile/test fails (`launch_prequant_ex` not yet defined).

- [ ] **Step 2: Define `QscSplitKReduceArgs` in `crates/cuda/src/params.rs` and `crates/cuda/cu/qsc_common.cuh`**
  - Add `#[repr(C)] pub struct QscSplitKReduceArgs` with `const _: () = assert!(std::mem::size_of::<QscSplitKReduceArgs>() == 40);` and identical C++ `struct QscSplitKReduceArgs` with `static_assert(sizeof(QscSplitKReduceArgs) == 40, ...);`.

- [ ] **Step 3: Replace `atomicAdd` with plane writes and add `qsc_splitk_reduce_f32` in `crates/cuda/cu/qsc_gemm_imma.cu`**
  - In `qsc_gemm_hmma_bf16_128x128_impl`, `qsc_gemm_imma32_128x128_impl`, and `qsc_gemm_imma32_m8_impl`: when `base_mode == 1 && split_k > 1`, write `out_f[((int64_t)sk * a.m + m_row) * a.n + n_col] = acc_val;` (zero `atomicAdd`, zero `memset_zero_async` needed!).
  - Implement `LF_KERNEL(qsc_splitk_reduce_f32, QscSplitKReduceArgs)`: each thread handles `idx = blockIdx.x * 256 + threadIdx.x < a.total_elems`, sums `for (int sk = 0; sk < a.split_k; ++sk) acc += partials[(int64_t)sk * a.total_elems + idx];` in fixed ascending `sk` order, and writes `qsc_write_out_elem(a.out, idx, idx % a.n, acc, a.mode, a.softcap, a.unpadded_n)`.
  - Grep `crates/cuda/cu/qsc_gemm_imma.cu` for `atomicAdd` to verify **zero** remaining FP32 `atomicAdd`s.

- [ ] **Step 4: Implement `QscLinear::launch_prequant_ex` in `crates/cuda/src/qsc_cuda.rs` and wire `qwen4.rs`**
  - In `try_launch_hmma_prefill`: accept `splitk_scratch: Option<(u64, usize)>`; compute `raw_sk = compute_prefill_split_k(...)`, then clamp `split_k` to `1` unless `splitk_scratch` is `Some((sp_ptr, sp_bytes))` and `(raw_sk as usize) * m * self.rows * 4 <= sp_bytes` (or clamp `raw_sk` down to `(sp_bytes / (m * self.rows * 4).max(1)).min(raw_sk as usize)`). When `split_k > 1`, set `la.out = sp_ptr`, launch the GEMM with `la.mode = 1 | ((split_k as i32) << 8)`, and launch `qsc_splitk_reduce_f32` reducing `sp_ptr → out_ptr` (removing `memset_zero_async`!).
  - Update `crates/cuda/src/qwen4.rs` to pass `Some((self.scratch.d_exp_partials.ptr(), self.scratch.d_exp_partials.len()))` for all dense projections on `self.stream` (except `w_sh_*` on `stream_aux`, which passes `None`).

- [ ] **Step 5: Replace `atomicAdd` output emission with deterministic warp-ballot prefix sum in `q4_qsa_idx_topk` (`crates/cuda/cu/qwen4_ops.cu`)**
  - Replace the two `atomicAdd(&sm_wr, 1u)` loops with chunked ascending `for (uint32_t base = 0u; base < n_pool; base += 256u)` loops using `__ballot_sync(0xffffffffu, pred)`, per-warp `__popc` stored in `sm_hist[wid]`, 8-lane exclusive scan in warp 0, and deterministic write `dst[wr + woff + lane_off] = b` when `< top_k`.

- [ ] **Step 6: Verify build, `ptxas` `STACK:0/LOCAL:0`, and tests**
  - Run: `CUDA_ARCHS=sm_120a,sm_86 cargo test --no-run -p cuda --features cuda && cargo test -p cuda --features cuda --test qwen4_kernels qwen4_ops_cubin_is_embedded`
  - Run `nvcc -arch=sm_120a -arch=sm_86 -Xptxas=-v` audit on `qsc_gemm_imma.cu` and `qwen4_ops.cu` confirming `0` stack/spill on `qsc_splitk_reduce_f32`, `qsc_gemm_*`, and `q4_qsa_idx_topk`.
  - Commit: `git commit -m "fix(cuda): make Split-K GEMM and QSA radix top-k bit-exact deterministic"`

---

### Task 2: Fix `M=2..4` MTP `IQ4_XS` / `Q4_K` / `IQ4_NL` MoE Fallback & Batch `blk.40` MTP KV Prefill

**Files:**
- Modify: `crates/cuda/cu/qsc_gemv.cu:760-1255` (add `qsc_moe_w2_iq4xs_dp4a`, `qsc_moe_w13_q4k_dp4a`, and `IQ4_NL` specialization for `m1`/`dp4a`)
- Modify: `crates/cuda/src/qsc_cuda.rs:1320-1390` (wire `Iq4Xs`/`Q4K`/`Iq4Nl` into `m1` & `total_pairs <= 128` dispatch)
- Modify: `crates/cuda/cu/qwen4_ops.cu:380-425` (generalize `q4_mtp_prep_q8` to `grid = [hc, sub_m, 1]` with `flags & 2` batched mode reading `embed_w[tokens[mi]]` and `h_prev`/`res_hc`)
- Modify: `crates/cuda/src/qwen4.rs:3060-3130, 3330-3365` (add `launch_mtp_kv_batch` sub-chunked up to `sub_m <= 256` aliasing `d_delta_out` + `d_qkvz`, replacing the serial `for (mi, &tok) in slice` loop in `prefill`)
- Test: `crates/cuda/tests/qsc_parity.rs`, `crates/cuda/tests/qwen4_kernels.rs`

**Interfaces:**
- Consumes: Task 1's `QscLinear::launch_prequant_ex` (passing `d_exp_partials` on `self.stream` during batched `blk.40` — guaranteed disjoint from `d_delta_out` / `d_qkvz`).
- Produces:
  - CUDA kernels: `qsc_moe_w2_iq4xs_dp4a`, `qsc_moe_w13_q4k_dp4a`, `qsc_moe_w13_iq4nl_m1`, `qsc_moe_w2_iq4nl_m1`, `qsc_moe_w13_iq4nl_dp4a`, `qsc_moe_w2_iq4nl_dp4a`.
  - Batched `q4_mtp_prep_q8` mode (`flags & 2 != 0`): `tokens` = `const i32* [m]`, `embed_w` = `const bf16_t* [vocab, n_embd]`, `sub_in` = `const float* h_prev [hc, n_embd]` (used for `mi == 0`), `res_hc` = `const float* [m, hc, n_embd]` (uses slot `mi - 1` for `mi >= 1`), outputs `[m * hc, 2 * n_embd]` to `out_bf16`/`out_q8`/`out_ds`. Legacy `flags & 2 == 0` (`m == 1`) behavior unchanged.

- [ ] **Step 1: Add failing tests for new MoE `dp4a` symbols/parity and batched MTP `q4_mtp_prep_q8` / KV prefill**
  - In `crates/cuda/tests/qwen4_kernels.rs`: extend `qwen4_ops_cubin_is_embedded_for_both_sm86_and_sm120a` and add `qwen4_batched_mtp_prefill_matches_serial_m1` (verifies `q4_mtp_prep_q8` batched `m = 7` matches 7 sequential `m = 1` calls bit-for-bit, including `mi == 0` from `h_prev` and `mi >= 1` from `res_hc[mi - 1]`).
  - In `crates/cuda/tests/qsc_parity.rs`: add `qsc_moe_m2_iq4xs_and_iq4nl_parity` exercising `tokens = 2` (`total_pairs = 16`, hitting `total_pairs <= 128`) on `Iq4Xs`, `Q4K`, `Iq4Nl` and verifying cubin export of `qsc_moe_w2_iq4xs_dp4a`, `qsc_moe_w13_q4k_dp4a`, `qsc_moe_{w13,w2}_iq4nl_{m1,dp4a}`.

- [ ] **Step 2: Add `QSC_FMT_IQ4NL` to `qsc_accum_b32_spec` & `qsc_moe_w2_m1_impl`, and instantiate `qsc_moe_w2_iq4xs_dp4a`, `qsc_moe_w13_q4k_dp4a`, and `iq4nl` kernels in `crates/cuda/cu/qsc_gemv.cu`**
  - `IQ4_NL` is 32 elements per block (`16 B` codes, `2 B` f16 scale `d`), decoding with `qsc_iq4nl_4` (same 4-PRMT helper as `IQ4_XS`, simpler scale load).
  - Export `qsc_moe_w2_iq4xs_dp4a`, `qsc_moe_w13_q4k_dp4a`, `qsc_moe_w13_iq4nl_m1`, `qsc_moe_w2_iq4nl_m1`, `qsc_moe_w13_iq4nl_dp4a`, `qsc_moe_w2_iq4nl_dp4a`.

- [ ] **Step 3: Wire the new MoE kernels in `crates/cuda/src/qsc_cuda.rs`**
  - In `QscMoeExperts::launch_prequant`: add `Canonical::Iq4Nl` to `m1_k13`/`m1_k2`, add `Canonical::Q4K` & `Canonical::Iq4Nl` to `k13` (`total_pairs <= 128`), and add `Canonical::Iq4Xs` & `Canonical::Iq4Nl` to `k2` (`total_pairs <= 128`).

- [ ] **Step 4: Generalize `q4_mtp_prep_q8` (`crates/cuda/cu/qwen4_ops.cu`) and add `launch_mtp_kv_batch` (`crates/cuda/src/qwen4.rs`)**
  - Update `q4_mtp_prep_q8` to read `int mi = (int)blockIdx.y; if (s >= a.hc || mi >= max(1, a.m)) return;`:
    - When `(a.flags & 2) != 0`: read `tok = a.tokens[mi]`, `ev = lf_bf(a.embed_w[tok * n + i])`, and `h_row = (mi == 0) ? ((const float*)a.sub_in + sbase) : (a.res_hc + ((mi - 1) * a.hc + s) * n)`, writing to row `mi * a.hc + s` of `out_bf16`/`out_q8`/`out_ds`.
  - In `Qwen4Cuda`: add `run_mtp_kv_prefill(&mut self, slice: &[u32], pos0: usize) -> Result<()>` that computes `sub_m` dynamically from `d_delta_out.len() / (hc_dim * 4)` and `d_qkvz.len() / (hc * 2 * e * 4)` clamped to `[1, 256]`. If `sub_m < 2`, fall back to the existing `run_mtp_step(tok, pos, true)` loop; otherwise loop sub-chunks `off` by `sub_m`:
    - Stage `d_mtp_frame = [pos0 + off, 0, 1, 0]`, run `q4_mtp_prep_q8` (`grid = [hc, take_sub, 1]`, `flags = 2`, `sub_in = (off == 0) ? d_mtp_h_in : d_res_hc[(off - 1) * hc_dim]`, `res_hc = d_res_hc + off * hc_dim`, outputs aliased into `d_qkvz`),
    - Run `mtp.w_eh_proj.launch_prequant_ex(..., take_sub * hc, ..., Some(d_exp_partials))` writing `mtp_hc_out` into `d_delta_out`,
    - Run `launch_block(n_layer, &mtp.block, take_sub, d_delta_out.ptr(), d_mtp_frame.ptr(), &full_cfg, mtp_kv.ptr(), 0, true, false)`.
  - Replace the serial `for (mi, &tok) in slice` loop in `Qwen4Cuda::prefill` with `self.run_mtp_kv_prefill(slice, pos)?` followed by `self.copy_res_slot_to_mtp_h(take - 1)?`.

- [ ] **Step 5: Verify build, `ptxas` `STACK:0/LOCAL:0`, and tests**
  - Run: `CUDA_ARCHS=sm_120a,sm_86 cargo test --no-run -p cuda --features cuda && cargo test -p cuda --features cuda --test qwen4_kernels qwen4_ops_cubin_is_embedded`
  - Audit `ptxas -v` on `qsc_gemv.cu` and `qwen4_ops.cu`.
  - Commit: `git commit -m "perf(cuda): fix IQ4_XS MTP MoE w2 fallback and batch blk.40 MTP KV prefill"`

---

### Task 3: Tensor-Core Lightning Indexer (`q4_qsa_idx_score_tc`), Tensor-Core Sparse QSA Prefill (`q4_qsa_sparse_prefill_tc`), and Decode-Only `d_part_o`

**Files:**
- Modify: `crates/cuda/cu/qwen4_ops.cu:1890-2615` (add `q4_qsa_idx_score_tc` and `q4_qsa_sparse_prefill_tc`)
- Modify: `crates/cuda/src/qwen4.rs:1410-1500, 2565-2605` (shrink `d_part_o`/`d_part_ml` to decode-only; dispatch `q4_qsa_idx_score_tc` and `q4_qsa_sparse_prefill_tc` for `m > 4`)
- Test: `crates/cuda/tests/qwen4_kernels.rs`

**Interfaces:**
- Consumes: Task 1's deterministic sorted `q4_qsa_idx_topk`.
- Produces:
  - CUDA kernel `q4_qsa_idx_score_tc(const __grid_constant__ Q4QsaArgs a)` (`grid = [ceil(n_pool_max / 64), ceil(m / 32), 1]`, `block = [128, 1, 1]`, `~25 KiB` smem, `HMMA.16816.F32.BF16`).
  - CUDA kernel `q4_qsa_sparse_prefill_tc(const __grid_constant__ Q4QsaArgs a)` (`grid = [n_kv, m, 1]`, `block = [128, 1, 1]`, `~23 KiB` smem, `split_k = 1`, supports both `F16` and `Q8_0` KV, `1 <= gqa_rep <= 8`, both dense `n_pool <= top_blk` and sparse `n_pool > top_blk` tokens in the same chunk, writing fused `sigmoid(gate)` + `out_bf16` + `out_q8` + `out_ds` directly).

- [ ] **Step 1: Add failing parity & boundary-crossing tests in `crates/cuda/tests/qwen4_kernels.rs`**
  - Add `"q4_qsa_idx_score_tc"` and `"q4_qsa_sparse_prefill_tc"` to `qwen4_ops_cubin_is_embedded_for_both_sm86_and_sm120a`.
  - Add `qwen4_qsa_sparse_prefill_tc_and_idx_score_tc_parity`:
    - Tests `q4_qsa_idx_score_tc` (`m = 48, n_pool = 320, idx_n_head = 4, idx_hd = 128`) vs `q4_qsa_idx_score` (`max_err < 1e-2`).
    - Tests `q4_qsa_sparse_prefill_tc` for BOTH `kv_q8 = false` (`F16`) and `kv_q8 = true` (`Q8_0`), AND with a chunk crossing the dense→sparse boundary (`top_blk = 16` → threshold `64`, `pos0 = 48, m = 32` so tokens `0..15` are dense causal and tokens `16..31` are sparse `top_blk + tail`!) against `q4_qsa_attn_splitk_part` + `q4_qsa_attn_reduce_gate_q8` (`max_err < 5e-3` on `out_bf16`).

- [ ] **Step 2: Implement `q4_qsa_idx_score_tc` in `crates/cuda/cu/qwen4_ops.cu`**
  - `__launch_bounds__(128, 4)`, `s_k[64][136]` (`bf16_t`, `17,408 B`) + `s_q[32][136]` (`bf16_t`, `8,704 B`) = `26,112 B` smem (`+8` bf16 padding for conflict-free `ldmatrix.x4`).
  - Load `K_pool[p_base..p_base+63][0..127]` (`f16` → `bf16`) once; loop `h = 0..a.idx_n_head`, load `Q_idx[m_base..m_base+31][h][0..127]` (`f32` → `bf16`), compute `4` warps (`wm = wid >> 1`, `wn = wid & 1` → 16 M × 32 N per warp = 4 `mma.m16n8k16` per `ks = 0..7`), apply `fmaxf(dot, 0.f)` into `score_acc[4][4]`, and write `score_acc * rsqrtf(128.f)` for `m < a.m && p < n_pool(m)`.

- [ ] **Step 3: Implement `q4_qsa_sparse_prefill_tc` in `crates/cuda/cu/qwen4_ops.cu`**
  - `__launch_bounds__(128, 4)`, `union { bf16_t kv[32][264]; bf16_t out[8][256]; } sm` (`16,896 B`) + `bf16_t s_q[8][264]` (`4,224 B`) + `float s_sc[8][32]` + `bf16_t s_p[8][32]` + `float s_al[8], s_rmax[8], s_rsum[8]` (`~22.8 KiB` total).
  - CTA `(kvh = blockIdx.x, m = blockIdx.y)` computes `pos = a.frame[0] + m`, `n_pool = (pos + 1) >> 2`, `is_sparse = (n_pool > top_blk)`, `total_keys = is_sparse ? (top_blk * 4 + ((pos + 1) - (n_pool << 2))) : (pos + 1)`.
  - For each 32-key tile `idx0`: map key slot `r` → `kv_pos = is_sparse ? (idx < top_blk*4 ? (sel[idx>>2]<<2)+(idx&3) : (n_pool<<2)+(idx-top_blk*4)) : idx`, stage `K[32, 256]` into `sm.kv` via `q4_warp_load_kv256_h8` (`f16` → `bf16`), compute `S[32, 8] = K @ Q^T` across 4 warps via `q4_mma_bf16_m16n8k16`, online softmax across 8 Q heads → `s_p[8][32]` + rescale `o[4][4]`, stage `V[32, 256]` into `sm.kv` (union-aliased!), compute `O^T[256, 8] += V^T @ P^T` (each warp owns 64 output dims = 4 M-tiles × 2 K-steps = 8 MMAs).
  - Epilogue: normalize by `1 / s_rsum[q]`, multiply `lf_sigmoid(gate_out)`, stage into `sm.out[8][256]`, and emit `out_bf16`, `out_q8`, `out_ds` via `q4_warp_store_bf16_q8` for `q < gqa_rep`.

- [ ] **Step 4: Wire `q4_qsa_idx_score_tc` & `q4_qsa_sparse_prefill_tc` and shrink `d_part_o` in `crates/cuda/src/qwen4.rs`**
  - In `Q4Scratch::allocate`: size `d_part_o` and `d_part_ml` using `decode_rows = m_cap.max(8)` and `qsa_split_k` (passed in; stays `8` in Task 3, scaled to `32` in Task 4) instead of `max_rows`.
  - In `launch_block` (`DevMixer::Qsa`):
    - For `m > 4`: compute `n_pool_max = (self.tok_hist.len() + m) / 4`. Only launch `q4_qsa_idx_score_tc` (`grid = [n_pool_max.div_ceil(64), m.div_ceil(32), 1]`) and `q4_qsa_idx_topk` when `n_pool_max > top_blk as usize`!
    - For attention: if `dense_tc` → `q4_qsa_prefill_tc`; else if `m > 4 && gqa_rep <= 8` → `q4_qsa_sparse_prefill_tc` (`grid = [nkv as u32, m as u32, 1]`, `block = [128, 1, 1]`); else decode split-K path (`q4_qsa_decode_gqa_part` + `q4_qsa_attn_reduce_gate_q8`).

- [ ] **Step 5: Verify build, `ptxas` `STACK:0/LOCAL:0`, and tests**
  - Run: `CUDA_ARCHS=sm_120a,sm_86 cargo test --no-run -p cuda --features cuda && cargo test -p cuda --features cuda --test qwen4_kernels qwen4_ops_cubin_is_embedded`
  - Audit `ptxas -v` on `qwen4_ops.cu` confirming `0` stack/spill on `q4_qsa_idx_score_tc` and `q4_qsa_sparse_prefill_tc`.
  - Commit: `git commit -m "perf(cuda): add Tensor-Core sparse QSA prefill and TC Lightning Indexer scoring"`

---

### Task 4: 32 GiB `chunk = 2048` Policy, Dynamic `QSA_SPLIT_K = 32`, and Dynamic `qsc_q6kp_rescore` Grid

**Files:**
- Modify: `crates/cuda/src/qwen4.rs:30, 1410-1500, 1800-1850, 2560-2600` (`default_qwen4_prefill_chunk`, `max_ch` >= 30 GiB, dynamic `qsa_split_k = if sm_count >= 128 { 32 } else { 8 }`)
- Modify: `crates/cuda/src/qsc_cuda.rs:321` (replace hardcoded `82` in `qsc_q6kp_rescore` with `kernels.sm_count.max(64)`)
- Modify: `crates/serve/src/lib.rs:495-510` (use `cuda::qwen4::default_qwen4_prefill_chunk(tp_size, vram0, ctx_usize)`)
- Modify: `crates/cli/src/budget.rs` & `crates/cli/tests/budget.rs` (add unit test for 32 GiB RTX 5090 chunk & budget headroom)

**Interfaces:**
- Consumes: Task 3's decode-only `d_part_o` sizing (ensuring `chunk = 2048` + `qsa_split_k = 32` uses `4 MiB` instead of `1 GiB` for `d_part_o`).
- Produces:
  - `pub fn default_qwen4_prefill_chunk(tp_size: usize, total_vram_bytes: usize, ctx_len: usize) -> usize` in `crates/cuda/src/qwen4.rs` (`2048` for `>= 40 GiB`, `2048` for `>= 30 GiB && ctx_len <= 65_536`, `1024` for `>= 30 GiB && ctx_len > 65_536` or `tp_size > 1`, `512` for `< 30 GiB && tp_size <= 1`).
  - `pub fn default_qsa_split_k(sm_count: u32) -> usize` (`32` if `sm_count >= 128`, else `8`).

- [ ] **Step 1: Add failing unit tests for `default_qwen4_prefill_chunk` and `default_qsa_split_k` in `crates/cuda/src/qwen4.rs` (or `crates/cuda/tests/qwen4_kernels.rs`)**
  - Assert: 24 GiB `tp=1` → `512`; 24 GiB `tp=2` → `1024`; 32 GiB `tp=1` `ctx=32768` → `2048`; 32 GiB `tp=1` `ctx=131072` → `1024`; 48 GiB `tp=1` `ctx=131072` → `2048`; `default_qsa_split_k(82) == 8`; `default_qsa_split_k(170) == 32`.
  - Verify fail (`default_qwen4_prefill_chunk` not defined).

- [ ] **Step 2: Implement `default_qwen4_prefill_chunk` & `default_qsa_split_k` in `crates/cuda/src/qwen4.rs`, update `max_ch` (`>= 30 GiB → 2048`), wire `qsa_split_k` field on `Qwen4Cuda`, and wire `serve/src/lib.rs`**
  - Store `qsa_split_k: usize` on `Qwen4Cuda` (initialized from `default_qsa_split_k(kernels.sm_count)`), pass into `Q4Scratch::allocate` and `Q4QsaArgs::split_k_and_flags` / decode grid `[nkv, self.qsa_split_k, m]`.
  - In `crates/cuda/src/qsc_cuda.rs:321`: change `[82, m as u32, 1]` → `[kernels.sm_count.max(64), m as u32, 1]`.
  - In `crates/serve/src/lib.rs`: for `is_qwen4`, use `chunk.unwrap_or_else(|| cuda::qwen4::default_qwen4_prefill_chunk(tp_size, vram0, ctx_usize))`.

- [ ] **Step 3: Run tests and verify pass**
  - Run: `CUDA_ARCHS=sm_120a,sm_86 cargo test -p cuda --features cuda --lib && cargo test -p cli --test budget && cargo check --no-default-features --features cuda --workspace`
  - Commit: `git commit -m "perf(cuda): unlock chunk=2048 and QSA_SPLIT_K=32 on 32 GiB 170-SM GPUs"`

---

### Task 5: Zero-Copy `mmap` PLE (`HostMmap`) + Pinned `HostMappedBuffer` Input Staging

**Files:**
- Modify: `crates/cuda/src/runtime.rs:515-560` (add `DeviceBuffer::write_from_ptr_async(&self, dst_offset: usize, src: *const u8, len: usize, stream: &Stream) -> Result<()>`)
- Modify: `crates/cuda/src/qwen4.rs:265-320, 435-650, 1320-1540, 3130-3185` (`ple_row_indices_into`, `PleMmapTable`, `CudaPleStore::HostMmap`, pinned staging buffers `h_tokens`/`h_frame`/`h_ple_bf16` in `Q4Scratch`, zero-alloc `stage_trunk_inputs`)
- Test: `crates/cuda/tests/qwen4_kernels.rs` (host-side + GPU parity test `qwen4_host_mmap_ple_matches_pread`)

**Interfaces:**
- Produces:
  - `DeviceBuffer::write_from_ptr_async(&self, dst_offset: usize, src: *const u8, len: usize, stream: &Stream) -> Result<()>`.
  - `Qwen4CudaConfig::ple_row_indices_into(&self, cur_tok: u32, prev_tokens: &[u32], out: &mut [u32])` (zero heap allocation; existing `ple_row_indices` calls it).
  - `PleMmapTable::open(path: &Path) -> Result<Self>` and `PleMmapTable::gather_into_bf16(&self, rows: &[u32], out_bf16: &mut [u16]) -> Result<()>` (single-threaded zero-alloc for `rows.len() <= 32`, `std::thread::scope` parallel for `rows.len() > 32`).
  - `CudaPleStore::HostMmap { table: Arc<PleMmapTable> }` (default host PLE mode unless `LUNATIC_PLE_PREAD=1` or `mmap` fails).
  - `PinnedOrVec` staging helper in `Q4Scratch` (`HostMappedBuffer` when `cuMemHostAlloc` succeeds, pre-allocated `Vec<u8>` fallback when `RLIMIT_MEMLOCK` denies pinning).

- [ ] **Step 1: Write failing host test `qwen4_host_mmap_ple_matches_pread` in `crates/cuda/tests/qwen4_kernels.rs`**
  - Builds a synthetic GGUF file containing `per_layer_token_embd.weight` (`IQ4_XS` and `Q8_0`, 256 rows × 160 elems) + optional `per_layer_token_embd.scale`, opens BOTH `PlePreadTable::open` and `PleMmapTable::open`, compares `gather_into_bf16` for `M = 1` (8 rows) and `M = 64` (512 rows) for **0-bit difference** (`out_mmap == out_pread`), and asserts `ple_row_indices_into` matches `ple_row_indices`.
  - Verify fail (`PleMmapTable` not defined).

- [ ] **Step 2: Add `DeviceBuffer::write_from_ptr_async` in `crates/cuda/src/runtime.rs`**
  - Thin wrapper calling `cuMemcpyHtoDAsync_v2(self.ptr + dst_offset as u64, src as *const c_void, len, stream.raw())` with bounds check `dst_offset + len <= self.len`.

- [ ] **Step 3: Implement `ple_row_indices_into`, `PleMmapTable`, `CudaPleStore::HostMmap`, and pinned staging in `crates/cuda/src/qwen4.rs`**
  - `PleMmapTable` stores `_file: File`, `mmap: memmap2::Mmap`, `data_offset`, `row_bytes`, `row_elems`, `n_rows`, `canon`, `scale`.
  - For `rows.len() <= 32`: stack buffer `[f32; 512]` (when `row_elems <= 512`, else `Vec`), direct slice from `&self.mmap[off..off+rb]` → `dequant_row` → `bf16` into `out_bf16` (zero mutex, zero syscalls, zero heap alloc!).
  - For `rows.len() > 32`: split `rows` & `out_bf16` across up to 16 threads via `std::thread::scope` (exact pattern of `gguf_2d_bf16`).
  - Add `PinnedStage` (`Pinned(HostMappedBuffer)` | `Pageable(Vec<u8>)`) for `h_tokens`, `h_frame`, `h_ple_bf16` (and `h_ple_rows` for VRAM PLE) in `Q4Scratch`, plus a reusable `tmp_ple_rows: Vec<u32>` so `stage_trunk_inputs` performs **0 heap allocations** on `M = 1..4` and uses pinned `write_from_ptr_async`!
  - In `open_on_device` and `open_tp2`: default non-VRAM PLE to `HostMmap` (falling back to `HostPread` if `LUNATIC_PLE_PREAD=1` or `PleMmapTable::open` fails); return `"HostMmap"` from `mode_label()`.

- [ ] **Step 4: Run tests and verify pass**
  - Run: `CUDA_ARCHS=sm_120a,sm_86 cargo test -p cuda --features cuda --test qwen4_kernels qwen4_host_mmap_ple_matches_pread`
  - Commit: `git commit -m "perf(cuda): zero-copy mmap PLE and pinned async input staging for Qwen4"`

---

### Task 6: RTX 5090 (`sm_120a`, 170-SM) Decode & MoE Prefill Kernel Pass

**Files:**
- Modify: `crates/cuda/cu/qsc_gemv.cu` (PDL on `M <= 4` decode kernels; `qsc_gemv_*_m1_sk` Split-K `M=1` GEMV for 7 hot formats; fused 2-row `x_q8` + warp-shared `IQ4_XS` header in `qsc_moe_w13_m1_impl`)
- Modify: `crates/cuda/cu/qsc_gemm_imma.cu:2530-2850` (upgrade `qsc_moe_{w13,w2}_imma32_impl` to `BK = 128` using `qsc_unpack64_s8` + `cp.async.cg`)
- Modify: `crates/cuda/cu/qwen4_ops.cu` (PDL on decode kernels; Split-K reduction in `q4_hc_lo_silu_q8`; contiguous `[gate|up]` when `sh_up == 0` in `q4_swiglu_q8`; interleaved `[k|v]` when `v_in == 0` in `q4_qsa_prep`; multi-CTA `q4_moe_shexp_combine`)
- Modify: `crates/cuda/src/qsc_cuda.rs` (`QscLinear::launch_m1_splitk`, `cfg.pdl = use_pdl` on `m <= 4`)
- Modify: `crates/cuda/src/qwen4.rs` (PDL on `m <= 4` launches; Split-K `M=1` `hc_down` + 4× `d_lo_inj`; load-time merged `[w_sh_gate; w_sh_up]` & `[w_k; w_v]`; multi-CTA `q4_moe_shexp_combine`)
- Test: `crates/cuda/tests/qsc_parity.rs`, `crates/cuda/tests/qwen4_kernels.rs`

**Interfaces:**
- Consumes: Task 1–5 interfaces.
- Produces:
  - CUDA kernels: `qsc_gemv_{iq4xs,q4k,q5k,q6k,q8,bf16,f32}_m1_sk` (`grid = [ceil(n / 4), split_k, 1]`, `block = [128, 1, 1]`, writes `float out[sk * n + row]`).
  - `QscLinear::try_launch_m1_splitk(&self, kernels: &Kernels, stream: &Stream, x_bf16_ptr: u64, x_q8_ptr: u64, x_ds_ptr: u64, out_ptr: u64, split_k: usize) -> Result<bool>`.
  - `q4_hc_lo_silu_q8`: reads `int split_k = max(1, (a.flags >> 8) & 0xFF);` and sums `for (int sk = 0; sk < split_k; ++sk) v += lo_in[(int64_t)sk * a.stride + i];` when `m == 1 && split_k > 1`.
  - `q4_swiglu_q8`: when `a.sh_up == nullptr`, reads `gate = a.sh_gate[m * 2 * sh_inter + i]` and `up = a.sh_gate[m * 2 * sh_inter + sh_inter + i]`.
  - `q4_qsa_prep`: when `a.v_in == nullptr`, reads `k = a.k_in[(m * 2 * n_kv + h) * 256 + tid]` and `v = a.k_in[(m * 2 * n_kv + n_kv + h) * 256 + tid]` (leaving `v_in != nullptr` untouched for `qwen35.rs` and `TP=2`).
  - `q4_moe_shexp_combine`: supports `gridDim.x >= 1` by striding `for (int i4 = (int)blockIdx.x * (int)blockDim.x + tid; i4 < n4; i4 += (int)gridDim.x * (int)blockDim.x)`.

- [ ] **Step 1: Add failing tests for `qsc_gemv_*_m1_sk`, `BK=128` MoE `IMMA32`, merged `q4_swiglu_q8`/`q4_qsa_prep`, and multi-CTA `q4_moe_shexp_combine`**
  - In `crates/cuda/tests/qsc_parity.rs`: add `qsc_m1_splitk_and_moe_imma32_bk128_parity` testing `try_launch_m1_splitk` (`split_k = 2, 4` on `Iq4Xs`, `Q4K`, `Q5K`, `Q6K`, `Q8`, `Bf16`, `F32`, `N = 260, K = 8192`) and MoE `IMMA32` `BK=128` (`M = 64, hidden = 512, inter = 256` on `Iq4Xs`, `Q4K`, `Q5K`) + `M = 1` `qsc_moe_w13_iq4xs_m1` vs CPU oracle.
  - In `crates/cuda/tests/qwen4_kernels.rs`: extend `qwen4_ops_cubin_is_embedded_for_both_sm86_and_sm120a` and add tests covering `q4_hc_lo_silu_q8` with `split_k = 2`, `q4_swiglu_q8` with `sh_up = 0`, `q4_qsa_prep` with `v_in = 0`, and `q4_moe_shexp_combine` with `grid = [4, 1, 1]`.

- [ ] **Step 2: Implement `qsc_gemv_*_m1_sk`, warp-shared fused-2-row `qsc_moe_w13_m1_impl`, and PDL in `crates/cuda/cu/qsc_gemv.cu`**
  - Implement `qsc_gemv_m1_splitk_impl<FMT>` (`rows_per_cta = 4`, `sk = blockIdx.y`, `split_k = gridDim.y`, partitions `n_b32` cleanly across `sk` in multiples of 8 blocks for 256-elem superblocks when `n_b32 >= 8 * split_k`, writes `((float*)a.out)[sk * a.n + row]`).
  - Optimize `qsc_moe_w13_m1_impl` to load `x_q8` once per 2-row pair and warp-share `IQ4_XS` `p2` across 8 lanes (`lane & ~7`).
  - Add `lf_pdl_wait()` / `lf_pdl_launch()` to `M <= 4` decode kernels (`qsc_gemv_*_m1`, `qsc_gemv_*_m1_sk`, `qsc_gemv_*_m4`, `qsc_gemv_{bf16,f32}_m4`, `qsc_moe_{w13,w2}_*_m1`, `qsc_moe_{w13,w2}_*_dp4a`, `qsc_q6kp_*`).

- [ ] **Step 3: Upgrade `qsc_moe_w13_imma32_impl` & `qsc_moe_w2_imma32_impl` to `BK = 128` + `cp.async.cg` in `crates/cuda/cu/qsc_gemm_imma.cu`**
  - `s_w[64][144]`, `s_x[32][144]`, `s_dw[4][64]`, `s_dx[4][32]`, `s_mw[4][HAS_MIN ? 64 : 1]`, `s_sx[4][HAS_MIN ? 32 : 1]`.
  - Loop `b128 = 0..(K >> 7)`: issue 2 `cp.async.cg` per thread for `s_x[xr][xc16]` and `s_x[xr][xc16 + 64]`, call `qsc_unpack64_s8<FMT>` (`nr_w = tid >> 1`, `tk64 = tid & 1`), `lf_cp_async_wait<0>()`, `__syncthreads()`, run `for (int ks = 0; ks < 4; ++ks)` magic-seeded `IMMA.16832` MMAs.
  - Keep `__launch_bounds__(128, 3)` for `w13` (`~28 KiB` smem) and `(128, 4)` for `w2` (`~20 KiB` smem), zero stack/spill!

- [ ] **Step 4: Update `crates/cuda/cu/qwen4_ops.cu` (Split-K `q4_hc_lo_silu_q8`, merged `q4_swiglu_q8` & `q4_qsa_prep`, multi-CTA `q4_moe_shexp_combine`, and decode PDL)**
  - Add `lf_pdl_wait()` / `lf_pdl_launch()` to `q4_embed_broadcast_hc`, `q4_hc_*`, `q4_ple_gather_vram`, `q4_qsc_ple_*`, `q4_gdn_prep_m1`, `q4_gdn_state_norm_gate_m1`, `q4_qsa_prep`, `q4_qsa_idx_prep`, `q4_qsa_idx_score`, `q4_qsa_idx_topk`, `q4_qsa_decode_gqa_part`, `q4_qsa_attn_reduce_gate_q8`, `q4_router_top8_softmax`, `q4_swiglu_q8`, `q4_moe_shexp_combine`, `q4_argmax_stage1/2`.

- [ ] **Step 5: Wire PDL, Split-K `hc_down`, merged `[w_sh_gate; w_sh_up]` & `[w_k; w_v]`, and multi-CTA combine in `crates/cuda/src/qsc_cuda.rs` and `crates/cuda/src/qwen4.rs`**
  - Respect `!env_flag("INK_NO_PDL")` when setting `lcfg.pdl = true` on `m <= 4` launches (`Kernels::launch` gates on `self.sm.has_pdl()`, so `sm_86` is unaffected).
  - Expand `d_lo_inj` in `Q4Scratch` by `4×` when `max_rows` is small (`(max_rows * (lr + hc)).max(4 * (lr + hc)) * 4`). In `launch_hc_mix`, when `m == 1 && kernels.sm_count >= 128 && w_down.cols >= 4096`, try `w_down.try_launch_m1_splitk(..., 2)` and pass `flags = has_inject | (2 << 8)` to `q4_hc_lo_silu_q8`.
  - In `Qwen4Weights::load`: optionally merge `[w_sh_gate; w_sh_up]` into `w_sh_gate_up: Option<QscLinear>` via `QscLinear::upload_merged_rows` (allocating `d_sh_gate` at `2 * sh_elems * 4` bytes and passing `sh_up = 0` to `q4_swiglu_q8`) and `[w_k; w_v]` (`TP=1`) into `w_kv: Option<QscLinear>` (allocating `d_k_in` at `2 * kv_in_elems * 4` bytes and passing `v_in = 0` to `q4_qsa_prep`).
  - Launch `q4_moe_shexp_combine` with `grid = [4, m as u32, 1], block = [128, 1, 1]` when `m <= 4 && e >= 2048`.

- [ ] **Step 6: Verify dual-arch build, `ptxas` `STACK:0/LOCAL:0`, and tests**
  - Run: `CUDA_ARCHS=sm_120a,sm_86 cargo test --no-run -p cuda --features cuda && cargo test -p cuda --features cuda --test qwen4_kernels qwen4_ops_cubin_is_embedded`
  - Run full `nvcc -Xptxas=-v` audit on `qsc_gemv.cu`, `qsc_gemm_imma.cu`, `qwen4_ops.cu` for BOTH `sm_120a` and `sm_86` confirming **`0` stack frame, `0` spill stores, `0` spill loads** across all modified/new kernels.
  - Commit: `git commit -m "perf(cuda): add sm_120a PDL, Split-K hc_down, merged QSA/shExp, and BK=128 MoE IMMA32"`

---

### Task 7: HF NVFP4 Default `Q4_HC_DOWN_M1` + Final Full Build & Verification Gate

**Files:**
- Modify: `crates/cuda/src/qwen4_runner.rs:705` (change `env_flag("Q4_HC_DOWN_M1")` → `!env_flag("Q4_NO_HC_DOWN_M1")`)
- Verify: workspace release build (`sm_120a,sm_86`), `ldd` zero-cuBLAS/NCCL audit, all host/unit tests, `ptxas` audit.

- [ ] **Step 1: Flip `Q4_HC_DOWN_M1` to default-ON in `crates/cuda/src/qwen4_runner.rs:705`**
  - Replace `env_flag("Q4_HC_DOWN_M1")` with `!env_flag("Q4_NO_HC_DOWN_M1")`.

- [ ] **Step 2: Run full workspace compilation, `ldd` portability check, `ptxas` audit, and all host-runnable tests**
  - Run: `CUDA_ARCHS=sm_120a,sm_86 cargo build --release --no-default-features --features cuda --bin lunatic-local --bin perf_qwen4`
  - Run: `ldd target/release/lunatic-local | grep -iE 'cuda|cublas|nccl'` → Expected: empty (exit 1, zero linked CUDA/cuBLAS/NCCL libs).
  - Run: `CUDA_ARCHS=sm_120a,sm_86 cargo test --no-default-features --features cuda -p cuda --lib && cargo test --no-default-features --features cuda -p cuda --test qwen4_kernels -- qwen4_ops_cubin_is_embedded qwen4_host_mmap_ple_matches_pread && cargo test -p cli && cargo test -p serve`
  - Commit: `git commit -m "perf(cuda): enable q4_hc_down_m1_fp8 by default on HF NVFP4 m=1 decode"`
