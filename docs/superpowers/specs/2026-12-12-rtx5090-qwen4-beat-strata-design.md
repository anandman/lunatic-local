# NVIDIA RTX 5090 (`sm_120a`) Qwen4-35B-A3B Beat-Strata Optimization Design (`lunatic-local`)

**Date:** 2026-12-12  
**Target Hardware:** NVIDIA GeForce RTX 5090 (`sm_120a`, Blackwell GB202, 170 SMs, 32 GiB GDDR7 @ 1,792 GB/s, 96 MiB L2)  
**Target Competitor Benchmark:** Strata 0.2.29 (`Qwen4-35B-A3B-Balanced.strata`, 22.6 GB, 32K ctx, cold prefill, `temperature=0`):
- Decode: `248.5 tok/s` (short), `235.7 tok/s` (4K), `213.9 tok/s` (16K)
- Prefill: `8,908 tok/s` (4K, `0.378 s` TTFT), `9,242 tok/s` (16K, `1.489 s` TTFT), `0.036 s` (short TTFT)
- Determinism: bit-exact completion lengths across reps at `temperature=0`

**Scope:**
1. Primary: Native CUDA GGUF/QSC Qwen4 engine (`crates/cuda/src/qwen4.rs`, `qsc_cuda.rs`, `cu/qsc_gemm_imma.cu`, `cu/qsc_gemv.cu`, `cu/qwen4_ops.cu`, `crates/cuda/src/runtime.rs`, `crates/serve/src/lib.rs`, `crates/cli/src/budget.rs`) on `Qwen4-35B-A3B-UD-IQ4_XS` (31.5 GB 2-shard GGUF) — winning head-to-head on **prefill**, **decode** (both plain `M=1` and lossless `blk.40` MTP), and **determinism** at `temperature=0`.
2. Secondary: Native Blackwell HF NVFP4 engine (`crates/cuda/src/qwen4_runner.rs`) — flip `Q4_HC_DOWN_M1` to default-ON for `m == 1` (`241.4 → 256.8 tok/s` plain decode out of the box, alongside `15,889 / 14,460 tok/s` prefill and `325–1,130 tok/s` DFlash2).

---

## 1. Intent & Why

An independent RTX 5090 head-to-head benchmark ran `lunatic-local v0.4.0` on Unsloth's 2-shard `Qwen4-35B-A3B-UD-IQ4_XS` GGUF (31.5 GB) against Strata's `Balanced` quant (22.6 GB) at 32K context, cold prefill, `temperature=0`. Lunatic trailed Strata on prefill (`5,538 / 5,428` vs `8,908 / 9,242 tok/s`) and decode (`218.4 / 196.1 / 209.2` vs `248.5 / 235.7 / 213.9 tok/s`), and produced non-deterministic completion lengths across reps at `temperature=0`.

While `lunatic-local` already beats Strata decisively via its native HF NVFP4 engine (`qwen4_runner.rs`: `15,889 / 14,460 tok/s` prefill, `256.8 tok/s` plain / `325–1,130 tok/s` DFlash2 decode), users running `lunatic-local serve <model>.gguf` on RTX 5090 hit `qwen4.rs` (the `.qsc` CUDA engine). Root-cause inspection of `qwen4.rs`, `qsc_cuda.rs`, `qsc_gemm_imma.cu`, `qsc_gemv.cu`, and `qwen4_ops.cu` revealed seven concrete bugs and RTX 3090 (82-SM / 24 GiB) legacy assumptions throttling the GGUF path on RTX 5090 (170 SMs / 32 GiB / `sm_120a`):

| # | Root Cause (Verified in `HEAD` `v0.4.4`) | Impact on RTX 5090 |
|---|---|---|
| 1 | **Split-K FP32 `atomicAdd` in prefill GEMMs** (`qsc_gemm_imma.cu:1823, 2308, 2514`) + **`atomicAdd` tie race in `q4_qsa_idx_topk`** (`qwen4_ops.cu:2002`) | Non-deterministic prefill rounding & sparse block selection → diverging greedy generations across reps at `temperature=0` |
| 2 | **Serial `M=1` MTP KV catch-up loop during prefill** (`qwen4.rs:3340`) | `serve` defaults to `eff_nd = 1` (`with_mtp = true`); 16K prefill executes **13,758 sequential `M=1` graph launches** of `blk.40` (~0.6–0.7 s wasted) |
| 3 | **Missing `Canonical::Iq4Xs` in `M = 2..4` MoE `w2` dispatch** (`qsc_cuda.rs:1376`) | Every default MTP verify step falls back to generic 15-format runtime-switch `qsc_moe_w2_dp4a` across all 40 layers |
| 4 | **Sparse QSA prefill (`pos > 2048`) drops to scalar decode** (`qwen4.rs:2582`) + serial-`m` scalar `q4_qsa_idx_score` (`qwen4_ops.cu:1895`) | 40% of 4K and 85% of 16K prefill bypass Tensor Cores; indexer runs only 54 CTAs at 16K (68% of 170 SMs idle) |
| 5 | **`chunk = 512` cap on 32 GiB GPUs** (`runtime.rs:686`, `qwen4.rs:1805`) | Hardcoded `>= 40 GiB` gate streams 21 GB of MoE weights **27×** at 50% padded `BM=32` tiles on 16K prefill instead of **7×** at `chunk = 2048` |
| 6 | **Synchronous `HostPread` PLE + per-token heap allocs + pageable `write_async`** (`qwen4.rs:530–605`, `3138–3175`) | Mutex + 16-thread `pread` + single-threaded CPU `dequant_row` + pageable host-stall copies on every prefill chunk and every decode token (zero prefetch in `generate_stream`) |
| 7 | **Zero `sm_120a` PDL + 170-SM decode under-occupancy + `BK=64` MoE `IMMA32`** (`qsc_gemv.cu`, `qsc_gemm_imma.cu`, `qwen4_ops.cu`, `qwen4.rs`) | ~480 decode launches/tok lack PDL overlap; `hc_down` (81×/tok) launches 33 CTAs (81% idle); `QSA_SPLIT_K = 8` launches 16 CTAs (91% idle at 4K/16K); `qsc_q6kp_rescore` hardcodes `82` CTAs; sibling projections split across separate launches; MoE prefill `IMMA32` still uses `BK=64` |

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **100% bit-exact determinism at `temperature=0`** across repeated cold prefills and greedy decodes (both plain `M=1` and MTP) at short, 4K, and 16K contexts.
2. **Win cold prefill on `UD-IQ4_XS` GGUF vs Strata** (target `>= 10,000 tok/s` at 4K & 16K, beating Strata's `8,908 / 9,242 tok/s`) by eliminating serial MTP catch-up, unlocking `chunk = 2048` on 32 GiB, adding Tensor-Core sparse QSA prefill + TC indexer scoring, upgrading MoE `IMMA32` to `BK = 128`, and moving PLE to parallel `mmap` + pinned staging.
3. **Win decode on `UD-IQ4_XS` GGUF vs Strata** across short, 4K, and 16K (target `>= 255 tok/s` plain `--no-draft` and `>= 300+ tok/s` default lossless MTP, beating Strata's `248.5 / 235.7 / 213.9 tok/s`) via `qsc_moe_w2_iq4xs_dp4a`, `sm_120a` PDL, Split-K `hc_down`, merged sibling projections, `QSA_SPLIT_K = 32`, zero-alloc `mmap` + pinned host staging, dynamic `qsc_q6kp_rescore` grid, and `BK=128` / warp-shared `IQ4_XS` decode kernels.
4. **Win out-of-the-box on HF NVFP4** by enabling `q4_hc_down_m1_fp8` by default on `m == 1` (`Q4_NO_HC_DOWN_M1=1` opt-out).
5. **Preserve dual-arch `sm_120a + sm_86` cleanliness:** zero `cuBLAS`/`NCCL`, zero `ptxas` stack/spill (`STACK:0, LOCAL:0`), zero `racecheck` hazards, zero regression on 24 GiB RTX 3090 / 48 GiB A6000 / `TP=2`.

### Non-Goals
- Adding DFlash 2 block-8 drafting to the GGUF CUDA path (`qwen4.rs`) — kept separate so we win cleanly without needing an external drafter download.
- Implementing a `.strata` weight loader or new quantization formats.
- Multi-slot continuous batching (`--slots > 1`) on `qwen4.rs` (already supported on HF `qwen4_runner.rs`).
- Rewriting `qwen35` or `flint` beyond shared deterministic Split-K / `qsc_q6kp_rescore` improvements that come for free from `qsc_cuda.rs`.

### Anti-Goals
- Sacrificing numerical accuracy or skipping verification parity checks (`plain == MTP == CPU oracle`).
- OOMing 24 GiB RTX 3090 cards or 128K NIAH contexts on 32 GiB RTX 5090 — every chunk / Split-K / scratch bump must stay safely inside VRAM budgets.
- Introducing data races between `self.stream` and `self.stream_aux` (e.g., sharing a Split-K scratch buffer across concurrent streams).

---

## 3. Approaches Considered

1. **Approach A — Full GGUF `qwen4.rs` 5090 Beat-Strata Pass + Fix Determinism + Default `Q4_HC_DOWN_M1` on HF NVFP4 *(Selected)***  
   Fix all 7 root causes on the GGUF CUDA path plus flip `Q4_HC_DOWN_M1` on HF NVFP4. Wins cleanly on both the exact 31.5 GB `UD-IQ4_XS` GGUF and the apples-to-apples 21.1 GiB NVFP4 safetensors checkpoint, with deterministic `temperature=0` output.
2. **Approach B — Minimal Determinism + MTP Bugfix + Chunk Bump Only**  
   Fixes determinism, `qsc_moe_w2_iq4xs_dp4a`, batched MTP KV prefill, and `chunk=2048`, while leaning on HF NVFP4 to beat Strata. *Rejected:* Leaves GGUF sparse-QSA prefill at 16K and plain `M=1` decode trailing Strata.

---

## 4. Detailed Architecture & Changes

### Workstream 1: Bit-Exact Determinism at `temperature = 0`
1. **Deterministic Split-K Reduction (`qsc_gemm_imma.cu`, `qsc_cuda.rs`, `qwen4.rs`):**
   - Eliminate FP32 `atomicAdd` from `qsc_gemm_hmma_bf16_128x128_impl`, `qsc_gemm_imma32_128x128_impl`, and `qsc_gemm_imma32_m8_impl`.
   - When `split_k > 1`, write each split's partial output to its own contiguous plane `part_out[sk * M * N + m * N + n]` (reusing `a.out` as the partial buffer pointer when `split_k > 1`), then launch a tiny deterministic reduction kernel `qsc_splitk_reduce_f32` (`for (int sk = 0; sk < split_k; ++sk) sum += part[sk * total + idx]`) into the final `out` buffer.
   - Expose `QscLinear::launch_prequant_ex(..., splitk_scratch: Option<(u64, usize)>)` (existing `launch_prequant` delegates with `None`, which clamps `split_k = 1` — 100% deterministic everywhere with zero extra VRAM or caller breakage!).
   - In `qwen4.rs`, pass `Some((self.scratch.d_exp_partials.ptr(), self.scratch.d_exp_partials.len()))` for dense projections on `self.stream` (where `d_exp_partials` is 100% idle — 0 extra VRAM!) and `None` on `self.stream_aux` (preventing any cross-stream race with `w_router`!).
   - Cap `split_k` so `split_k * m * n * 4 <= scratch_bytes` (falls back cleanly to `split_k = 1` if exceeded).
2. **Deterministic Sorted Top-K in `q4_qsa_idx_topk` (`qwen4_ops.cu`):**
   - Replace the two `atomicAdd(&sm_wr, 1u)` loops (`h16 > piv` and `h16 == piv`) with a deterministic warp-ballot prefix sum across ascending `b = 0, 256, 512, ...`:
     - Within each 256-block chunk, each thread evaluates `pred = (b < n_pool) && (h16 > piv)` (pass 1) or `(h16 == piv)` (pass 2).
     - Each warp computes `mask = __ballot_sync(0xffffffffu, pred)`, stores `__popc(mask)` to `s_wcnt[wid]`, scans the 8 warp counts in warp 0, and writes `dst[base + warp_off + __popc(mask & ((1u << lane) - 1u))] = b` when `< top_k`.
   - Result: **100% deterministic tie-breaking** (lowest block index wins) AND **ascending-sorted block indices** in `idx_sel` (improving KV cache L2 spatial locality during attention!).

### Workstream 2: Fix MTP Verify Bug & Batch `blk.40` Prefill
1. **Specialized `qsc_moe_w2_iq4xs_dp4a` & `qsc_moe_w13_q4k_dp4a` (`qsc_gemv.cu`, `qsc_cuda.rs`):**
   - Instantiate `qsc_moe_w2_iq4xs_dp4a` (`qsc_moe_w2_dp4a_impl<QSC_FMT_IQ4XS, 4>`) and `qsc_moe_w13_q4k_dp4a` (`qsc_moe_w13_act_dp4a_impl<QSC_FMT_Q4K, 4>`) and wire them into `QscMoeExperts::launch_prequant` (`total_pairs <= 128`).
   - Also check `IQ4_NL` / `Q6_K` coverage: add `QSC_FMT_IQ4NL` to `qsc_moe_{w13,w2}_m1_impl` and `dp4a` if minimal (tiny reuse of `qsc_iq4nl_4`), avoiding any generic fallback if Unsloth `UD-IQ4_XS` places any MoE layers in `IQ4_NL`.
2. **Batched `blk.40` MTP KV Prefill (`qwen4_ops.cu`, `qwen4.rs`):**
   - Generalize `q4_mtp_prep_q8` to `grid = [hc, sub_m, 1]`, reading token embeddings directly from `embed_w[tokens[mi]]` and hidden states from `h_prev` (for `mi == 0` when `flags & 2` is set) or `res_hc[(mi - 1) * hc * n_embd]` (eliminating the `for (mi, &tok) in slice` loop and `q4_embed_broadcast_hc` launch!).
   - In `Qwen4Cuda::prefill(..., with_mtp = true)`, process `blk.40` (`kv_only = true`) in batched sub-chunks of `sub_m` (up to `256` tokens, dynamically capped by buffer sizes so small/toy configs fall back cleanly to `sub_m = 1` on dedicated `d_mtp_*` buffers). Because `blk.40` is always a QSA layer (`!is_recr`), alias `mtp_hc_out` (`sub_m * hc_dim * 4 <= 8 MiB`) into idle `d_delta_out` (`32 MiB` at `max_rows = 2048`) and `mtp_eh_{bf16,q8,ds}` (`sub_m * hc * 2 * n_embd * 3.5 <= 14 MiB`) into idle `d_qkvz` (`80 MiB`) — **0 extra VRAM** and **0 conflict with `d_exp_partials` used by deterministic Split-K**!
   - Keep `M = 1` `launch_mtp_body` CUDA-graphed for decode drafting & accepted-token catch-up, preserving bit-exact KV cache vs the old serial loop (verified via unit test!).

### Workstream 3: 32 GiB VRAM `chunk = 2048` Policy & Scratch Hygiene
- **Eliminate `max_rows`-scaled `d_part_o` (`qwen4.rs`):**
  - Because `m > 4` prefill uses Tensor-Core QSA (`q4_qsa_prefill_tc` for dense, `q4_qsa_sparse_prefill_tc` for sparse) which write directly to `(out_bf16, out_q8, out_ds)` without `part_o`/`part_ml`, size `d_part_o` and `d_part_ml` for decode only: `decode_rows = m_cap.max(8)` and `qsa_split_k = if kernels.sm_count >= 128 { 32 } else { 8 }`.
  - Cuts `d_part_o` at `chunk = 2048` from `256 MiB` (at `sk=8`) or `1 GiB` (at `sk=32`) down to **`4 MiB`**!
- **32 GiB Default Prefill Chunk (`qwen4.rs`, `runtime.rs`, `serve/src/lib.rs`):**
  - Allow `max_ch = 2048` on `total_vram >= 30 GiB` (was `>= 40 GiB`).
  - For `Qwen4` (`TP=1`) on `>= 30 GiB` cards (RTX 5090 32 GiB), default `chunk = 2048` when `ctx_len <= 65_536` and `1024` for `ctx_len > 65_536` (128K NIAH headroom), while keeping 24 GiB RTX 3090 at `512` and 48 GiB A6000 at `2048`.
  - Cap `d_idx_scores` allocation safely: at `chunk = 2048` and `ctx = 32K`, `2048 * 8192 * 4 = 64 MiB`; at `ctx > 64K`, `chunk = 1024` caps it at `128 MiB` (`total VRAM ~22.3 GiB / 32.0 GiB` at 32K!).

### Workstream 4: Tensor-Core Sparse QSA Prefill (`pos > 2048`) & TC Indexer Scoring
1. **Tensor-Core Lightning Indexer Scoring (`q4_qsa_idx_score_tc` in `qwen4_ops.cu`):**
   - For `m > 4` and `n_pool_max > top_blk`: launch `grid = [ceil(n_pool_max / 64), ceil(m / 32), 1]`, `block = [128, 1, 1]`, where `n_pool_max = (self.tok_hist.len() + m) / 4` (exact on host during ungraphed prefill, avoiding wasted CTAs beyond current context length).
   - Stages `K_pool[64][128]` (`f16 → bf16`, `16 KiB` smem) ONCE, loops `h = 0..idx_n_head` staging `Q_idx[32][128]` (`f32 → bf16`, `8 KiB` smem), computes `D_h[32, 64] = Q_idx @ K_pool^T` via `HMMA.16816.F32.BF16`, accumulates `score += fmaxf(D_h, 0.f)`, and writes `score * rsqrtf(128.f)` for causal `p < n_pool(m)`.
   - Total SMEM `~25 KiB` (4 CTAs/SM), `3,456` CTAs at 16K/`M=2048` (vs 54 scalar CTAs previously).
   - Keep `q4_qsa_idx_score` (`grid = [ceil((ctx_cap / 4) / 8), 1, 1]`, early-exiting on `a.frame[0]`) for `m <= 4` CUDA-graphed decode (memory-bandwidth optimal).
2. **Tensor-Core Sparse QSA Prefill (`q4_qsa_sparse_prefill_tc` in `qwen4_ops.cu`):**
   - For `m > 4` when `dense_tc == false` (`tok_hist.len() + m > top_blk * 4`) and `gqa_rep <= 8`: launch `grid = [n_kv, m, 1]`, `block = [128, 1, 1]` (4 warps; `1,024–4,096` CTAs for `m = 512..2048`, `split_k = 1`).
   - Handles both `n_pool <= top_blk` (tokens inside the chunk that are still dense!) and `n_pool > top_blk` (sparse `top_blk = 512` gathered 4-token blocks from `idx_sel[m]` + `0..3` tail tokens).
   - Stages `Q[8, 256]` (scaled BF16, `4.2 KiB`, zero-padded if `gqa_rep < 8`) and union-aliased `K/V[32, 264]` (`16.9 KiB`, supporting both `F16` and `Q8_0` KV via `q4_warp_load_kv256_h8`), runs `HMMA.16816.F32.BF16` for both `S = K @ Q^T` and `O^T += V^T @ P^T`, applies online softmax, and writes fused `sigmoid(gate_out)` + `out_bf16` + `Q8_1_16 (out_q8, out_ds)` directly!
   - Total SMEM `~23 KiB` (4 CTAs/SM), zero `d_part_o`, zero reduce launch, `8×` less KV traffic, Tensor-Core compute for all 4K/16K/128K prefills.

### Workstream 5: Zero-Copy `mmap` PLE + Pinned Staging (Zero Per-Token Allocs/Stalls)
- **Upgrade `HostPread` → `HostMmap` (`qwen4.rs`):**
  - Default host PLE store uses `memmap2::Mmap` on the PLE shard file (falling back to `PlePreadTable` only if `mmap` fails or `LUNATIC_PLE_PREAD=1` is set).
  - Pre-allocate pinned `HostMappedBuffer` staging buffers in `Q4Scratch` (falling back to pre-allocated `Vec` if `RLIMIT_MEMLOCK` denies pinning), while keeping `d_tokens`, `d_frame`, and `d_ple_emb_bf16` in GPU VRAM (preserving captured CUDA Graph device pointers and L2 residency for `d_frame` across all 40 layers):
    - `h_tokens`: `[max_rows]` `i32` (`8 KiB`)
    - `h_frame`: `[4]` `u32` (`16 B`)
    - `h_ple_bf16`: `[max_rows * ple_emb_dim]` `u16` (`5 MiB` at `max_rows = 2048`)
  - Eliminate ALL per-token heap allocations in `ple_row_indices` (write into fixed stack slice `&mut [u32]`) and `stage_trunk_inputs`.
  - For `m == 1..4` (decode): dequantize `m * ple_n_heads` rows directly from `mmap` into `h_ple_bf16` on the calling thread (`~1.5 µs` for 8 rows, 0 syscalls, 0 mutex, 0 threadpool wakeup), then DMA `h_tokens` / `h_frame` / `h_ple_bf16` → `d_*` via truly-asynchronous pinned `cuMemcpyHtoDAsync_v2` (zero host stall!).
  - For `m >= 16` (prefill): parallelize `mmap` row dequantization into `h_ple_bf16` via `std::thread::scope` (up to 16 threads, matching `gguf_2d_bf16`), cutting 2048-token PLE staging from ~20–40 ms to `< 1 ms`.

### Workstream 6: RTX 5090 (`sm_120a`, 170-SM) Decode & MoE Prefill Kernel Pass
1. **`sm_120a` PDL on Hot Decode Path (`qsc_gemv.cu`, `qwen4_ops.cu`, `qsc_cuda.rs`, `qwen4.rs`):**
   - Add `lf_pdl_wait()` / `lf_pdl_launch()` to all `M <= 4` decode kernels (`qsc_gemv_*_m1`, `qsc_gemv_*_m4`, `qsc_gemv_{bf16,f32}_m4`, `qsc_moe_{w13,w2}_*_m1`, `qsc_moe_{w13,w2}_*_dp4a`, `qsc_q6kp_*`, `q4_hc_*`, `q4_gdn_*_m1`, `q4_qsa_*`, `q4_router_top8_softmax`, `q4_swiglu_q8`, `q4_moe_shexp_combine`) and set `cfg.pdl = !env_flag("INK_NO_PDL")` on `m <= 4` launches (auto-gated to `sm_90+` by `Kernels::launch`, zero cost on `sm_86`).
2. **Split-K `M = 1` `hc_down` + Merged Sibling Projections (`qsc_gemv.cu`, `qwen4_ops.cu`, `qwen4.rs`):**
   - Add deterministic Split-K (`sk = 2` on `sm_count >= 128`, `rows_per_cta = 4`, `grid = [ceil(n / 4), sk, 1]` = `130` CTAs for `N = 260, K = 8192`) via one template `qsc_gemv_m1_splitk_impl<FMT>` (instantiated for `Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `IQ4_XS`, `BF16`, `F32`) writing `[sk, n]` to `d_lo_inj` (expanded 4× = 4 KiB) and reducing inline inside `q4_hc_lo_silu_q8` (`flags >> 8 = split_k`). Mirrors `q4_hc_down_m1_fp8` (`-0.36 ms/tok` across 81 calls/tok!).
   - Merge sibling projections at load time via existing `QscLinear::upload_merged_rows` when canonical formats & dimensions match (preserving full `qwen35.rs` ABI compatibility — `w_qkvz` & `w_ba` stay separate so shared `q4_gdn_*` kernels are unaffected):
     - Shared expert `[w_sh_gate ; w_sh_up]` (`1024 × 2048` → saves 40 launches/tok + 2× CTAs on `stream_aux`; `q4_swiglu_q8` reads contiguous `[gate | up]` per row when `sh_up == 0`).
     - QSA `[w_k ; w_v]` when formats match (`TP=1`, saves 10 launches/tok + 2× CTAs; `q4_qsa_prep` supports interleaved `[k | v]` when `v_in == 0`, leaving `v_in != 0` unchanged for `qwen35.rs` and `TP=2`).
3. **`QSA_SPLIT_K = 32` on `sm_count >= 128` (`qwen4.rs`):**
   - Scales `q4_qsa_decode_gqa_part` from `16 CTAs` → `64 CTAs` on 170-SM RTX 5090 (4× KV memory-level parallelism at 4K/16K decode).
4. **Dynamic `qsc_q6kp_rescore` Grid (`qsc_cuda.rs:321`):**
   - Replace hardcoded `82` with `kernels.sm_count.max(64)` (`170` on RTX 5090).
5. **MoE `BK = 128` `IMMA.16832` Prefill + Warp-Shared `IQ4_XS` `M=1` MoE (`qsc_gemm_imma.cu`, `qsc_gemv.cu`):**
   - Upgrade `qsc_moe_w13_imma32_impl` and `qsc_moe_w2_imma32_impl` to `BK = 128` using existing `qsc_unpack64_s8` + `cp.async.cg` for `s_x` (halving barriers, `IQ4_XS` header loads, and `Q4_K`/`Q5_K` code loads; keep `s_w[64][144] + s_x[32][144]` = `13.8 KiB` → `4–5 CTAs/SM`!).
   - In `qsc_moe_w13_m1_impl`: load `x_q8` ONCE per 2-row pair (eliminating duplicate activation loads) and warp-share `IQ4_XS` 8-byte `p2` header across 8 lanes via `__shfl_sync`.
   - In `q4_moe_shexp_combine`: support multi-CTA `grid = [4, m, 1]` (`block = [128, 1, 1]`) for `m <= 4 && n_embd >= 2048` (each CTA handles `n_embd / 4` elements with L2-cached 8 KiB gate dot).
6. **HF NVFP4 Default `Q4_HC_DOWN_M1` (`qwen4_runner.rs:705`):**
   - Flip opt-in `env_flag("Q4_HC_DOWN_M1")` to default-ON `!env_flag("Q4_NO_HC_DOWN_M1")` so plain `m=1` decode gets `256.8 tok/s` out of the box.

---

## 5. Verification Plan

1. **Local Compilation & Static Audit (this host, `nvcc 13.1`):**
   - Compile dual-arch `CUDA_ARCHS=sm_120a,sm_86 cargo build --release --no-default-features --features cuda` and `cargo test --no-run -p cuda --features cuda`.
   - Run `ptxas --verbose` audit on both `sm_120a` and `sm_86` for every new/modified kernel confirming **`0` bytes stack frame, `0` spill stores, `0` spill loads** (`LOCAL:0`).
   - Run all host-side unit tests (`cargo test -p cli`, `cargo test -p serve`, `qwen4_ops_cubin_is_embedded_for_both_sm86_and_sm120a`, budget/chunk/PLE unit tests).
2. **New GPU Unit & Determinism Tests (`crates/cuda/tests/qsc_parity.rs`, `crates/cuda/tests/qwen4_kernels.rs`, `crates/cuda/tests/tp2_qwen4_parity.rs`):**
   - `qsc_splitk_deterministic_parity`: run `split_k = 4` `imma32` and `hmma` 10× and assert **0-bit diff** across all 10 runs + parity `< 1e-2` vs CPU oracle.
   - `qsc_moe_w2_iq4xs_dp4a_parity` & `qsc_moe_imma32_bk128_parity`: parity vs CPU oracle for `M = 1`, `M = 2..4`, and `M = 64`.
   - `qwen4_qsa_sparse_prefill_tc_and_idx_score_tc_parity`: verify `q4_qsa_idx_score_tc`, deterministic sorted `q4_qsa_idx_topk` (including explicit score ties!), and `q4_qsa_sparse_prefill_tc` (both `F16` and `Q8_0` KV, both dense and sparse tokens in one chunk!) against scalar `q4_qsa_attn_splitk_part` (`max_err < 2e-3`).
   - `qwen4_batched_mtp_prefill_parity`: verify batched `blk.40` KV prefill produces identical MTP draft tokens & logits to the old serial `M=1` loop.
   - `qwen4_mmap_ple_matches_pread`: verify `HostMmap` PLE matches `HostPread` bit-exactly across `M = 1` and `M = 64`.
3. **Live RTX 5090 Verification (once run on RTX 5090 host):**
   - `compute-sanitizer --tool racecheck` across `qsc_parity`, `qwen4_kernels`, `tp2_qwen4_parity` → `0` hazards.
   - Exact reproduction of the Strata benchmark protocol (short / 4K / 16K, 3 reps, `temperature=0`, 32K ctx, cold prefill) on `Qwen4-35B-A3B-UD-IQ4_XS` (both `--no-draft` and default MTP `nd=1` / `nd=2` A/B) and on `RadixArk/Qwen4-35B-A3B-NVFP4`:
     - Verify identical completion token counts & text across all 3 reps (`temperature=0`).
     - Verify clean sweep over Strata on decode & prefill, plus 64K/128K NIAH PASS.

---

## 6. What's Left to the Builder

- Exact `split_k` selection threshold (`2` vs `4`) for `M=1` `hc_down` on `sm_120a` (staying deterministic via fixed-order reduction in `q4_hc_lo_silu_q8`).
- Updating the existing `split_k/k64` parity test in `crates/cuda/tests/qsc_parity.rs:612` to pass deterministic `splitk_scratch` via `launch_prequant_ex` and assert 0-bit repeatability across repeated runs.
- Final A/B choice of default `eff_nd` (`1` vs `2`) for GGUF CUDA Qwen4 in `serve/src/lib.rs`, gated on live RTX 5090 measurements.
- Confirming exact per-tensor quant mix of `UD-IQ4_XS` on the 5090 test box (if any additional MoE format like `Q3_K` or `Q6_K` appears in MoE layers, follow up with a 1-line template instantiation).
