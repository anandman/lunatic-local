# AMD RDNA 3.5 (Strix Point `gfx1150` / Strix Halo `gfx1151`) Vulkan Qwen4 & Swift-Qwen4 Architecture, Fixes & Benchmarks

**Date:** 2026-12-13  
**Commit:** `edef561` (`perf(vulkan,qwen4): full Swift-Qwen4 Strix/Strix Halo support, FP16 GDN + ReplaySSM batch_m=8, 128-bit GEMVs & fast prefill ops`)  
**Hardware:** AMD Strix Point (`Radeon 880M / 890M`, `gfx1150`, 16 CUs, RDNA 3.5, 64 GiB LPDDR5X unified memory, `36.29 GiB` RADV `DEVICE_LOCAL` UMA heap)  
**Model:** `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` + shard-2 `IQ4_NL` Engram PLE (`00002-of-00002.gguf`), plus synthetic full-coverage Swift-Qwen4 GSQ-RCO (`IQ3_S` + standalone `engram/*.gguf_file` + `Strata_mtp` + DFlash2 + Sparse-QSA) parity suite.

---

## 1. Summary of Architecture & Kernel Upgrades

### 1.1 FP16 GDN State (`gdn_f16`) + `ReplaySSM` + `batch_m = 8` on Vulkan
- **`crates/vk/shaders/qwen4_gdn.comp`**: Added packed FP16 state load/store (`(pc.snap_stride & 0x80000000u) != 0u`) using `uvec2` (`packHalf2x16`/`unpackHalf2x16`) with per-token FP16 rounding across `M = 1..8` verify & replay so `M > 1` matches `M = 1` bit-for-bit.
- **`crates/vk/shaders/qwen4_gdn_chunk_wmma.comp`** (AMD RDNA 3/3.5 Wave32 WMMA) & **`crates/vk/shaders/qwen4_gdn_chunk.comp`** (Intel Xe3 SIMD16 XMX): Added direct register-level FP16 GDN state load/store into `coopmat<float>` accumulators (`unpackHalf2x16`/`packHalf2x16` via `subgroupShuffleXor(v, 1u)`, zero extra LDS or barriers) and masked `pc.snap_stride & 0x7FFFFFFFu`.
- **`crates/model/src/qwen4_gpu.rs`**, **`crates/serve/src/lib.rs`**, **`crates/cli/src/bin/perf_qwen4.rs`**: Enabled `gdn_f16`, `replay_ssm`, and `batch_m = 8` by default on Vulkan (matching Metal).
  - Halves GDN state memory bandwidth per token (`60 MiB → 30 MiB`).
  - Reduces `batch_m = 8` GDN state allocation from `9 × 60 MiB = 540 MiB` to `1 × 30 MiB = 30 MiB`, enabling 8-token `ShadowBurstDrafter` / OpenAI `"prediction"` `BurstEdit`, Hybrid MTP+Burst, and Block-8 DFlash 2 while lowering total GPU memory (`19.74 GiB` at `batch_m=2` → `19.47 GiB` at `batch_m=8`).

### 1.2 Single-Pass Batched `Q6KP` LM Head & 49K MTP Shortlist
- **`crates/vk/shaders/q6kp_screen.comp`**: Rewrote `SPEC_OP == 6u` (`Q6KP_OP_FULL_LOGITS`) from an outer `for (t = 0..BATCH_M)` loop (which re-read the 417 MB `output.weight` 8 times from DRAM at `M=8`) into a single-pass batched GEMV that unpacks `hi4 + lo2 + params` once per row and accumulates `acc[BATCH_M]` in registers (**1.94× faster** at `M=8`: `11.25 ms → 5.81 ms`).
- **`crates/model/src/qwen4_gpu.rs`**:
  - Raised Vulkan `max_q6kp_m` from `4` to `8` and routed `m >= 4` through `Q6KP_OP_FULL_LOGITS` (keeping `Q6KP` screening active at `M=1,2` and exact single-pass full logits at `M=4,8`).
  - Set Vulkan default `QWEN4_MTP_VOCAB` to `49_152` (matching Metal & DFlash 2's 49K shortlist, halving MTP draft LM-head traffic `113 MB → 56.6 MB`, saving `56 MiB` VRAM, 100% lossless target verification).

### 1.3 128-Bit GEMVs, `M > 4` `ONE_ROW` Fix, and Swift-Qwen4 `IQ3_S`/`IQ3_XXS`
- **`crates/vk/shaders/gemv_q8.comp`**:
  - Upgraded from 64-bit `ivec2` (4 lanes/block) to **128-bit `ivec4` (2 lanes/block, 16 weights/lane)** — 2× wider `buffer_load_dwordx4` instructions, half the loop iterations, and half the param/scale loads (`gemv_q8`: `12.34 ms → 11.84 ms` at M=1, `13.59 ms → 12.63 ms` at M=8).
  - **Bug fix:** Added the missing 8-warp LDS reduction (`shared float sm_m[8][8]`) in the `M > 4` (`M = 8`) path when `ONE_ROW != 0` (previously all 8 warps raced to overwrite `o.outv[oidx]` with 1/8th of the K-blocks on `rows <= 512, k >= 2048` projections like `hc_down` `256 × 8192`).
- **`crates/vk/shaders/gemv_kq.comp`**: Upgraded `Q4_K` (`FORMAT == 5`) and `Q5_K` (`FORMAT == 6`) to coalesced 128-bit `uvec4`/`ivec4` weight and activation loads (`kq_dense` at M=8: `12.62 ms → 11.69 ms`).
- **`crates/vk/shaders/gemv_id_misc.comp`**: Upgraded `IQ3_S` (`FMT == 8`) and `IQ3_XXS` (`FMT == 13`) from 8 lanes/block (`lb = lane >> 3`, 50% idle on `K=512` `ffn_down_exps`) to **16 lanes/block** (`base += 2u`, 100% warp utilization on `K=512`) and cached the lookup tables (`sh_grid[512]`, `sh_ksigns[128]`) in LDS.
- **`crates/model/src/qwen4_dflash2_gpu.rs`**: Removed stale `#[cfg(target_os = "macos")]` gates on 14 quant formats (`IQ3_S`, `IQ3_XXS`, `IQ4_NL`, `IQ2_*`, `IQ1_*`, `Q2_K`, `Q3_K`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`), unlocking all 21 quant formats for DFlash 2 on Vulkan.

### 1.4 Prefill Ops & CLI/Budget Fixes
- **`crates/vk/shaders/qwen4_pf_ops.comp`**:
  - Replaced `PF_OP_MOE_SORT_TILES`'s `O(total)` per-expert global scan with a 256-thread parallel LDS atomic histogram + scatter (`O(total / 256)` for `ne <= 256`), cutting `moe_sort` **22.1×** (`21.87 ms → 0.99 ms`, `24.8 µs/layer`).
  - Hoisted `s0..s7` and register-cached `rv0..rv3[4]` in `PF_OP_MOE_SHEXP_COMBINE` (`pc.a4 != 0` fused next-layer `HC_NORM_F16`, `n <= 2048, k_exp == 8`), eliminating the second DRAM read of `res_hc` (`43.10 ms → 36.51 ms` on `pp512`).
- **`crates/cli/src/main.rs` & `crates/cli/src/budget.rs`**:
  - Fixed `lunatic-local info` metadata lookup (`qwen4exp.ple.layers` array instead of nonexistent `qwen4exp.ple.layer` u32) so discovered standalone Engram/n-gram PLE tables are reported.
  - Added `report_gguf_tp_backend(..., is_cuda)` so Vulkan/UMA machines (Strix Point / Strix Halo / Intel Arc) accurately report `0 GiB` GPU VRAM for zero-copy `mmap` PLE tables.

---

## 2. Measured Strix Point Benchmarks (`Qwen4-35B-A3B-UD-IQ4_XS` + `IQ4_NL` PLE)

| Metric | Before | After | Delta |
|---|---|---|---|
| **M=1 Plain Decode** | `24.06 tok/s` (`41.6 ms`) | **`26.91–26.93 tok/s`** (`37.13 ms`) | **+11.9%** |
| **M=2 MTP Spec Decode** | `40.60 tok/s` (`100%` parity) | **`42.26 tok/s`** (`100%` parity) | **+4.1%** |
| **M=8 Burst / DFlash2 Verify** | `116.60 tok/s` (`68.61 ms`) | **`124.9–131.3 tok/s`** (`60.9–64.1 ms`) | **+7.1–12.6%** |
| **`q6kp_lm_head` (M=8)** | `11.25 ms` | **`5.81–6.11 ms`** | **1.84–1.94× faster** |
| **Prefill `pp512`** | `586.8 tok/s` (`872.5 ms`) | **`599.5 tok/s`** (`854.1 ms`) | **+2.2%** |
| **`moe_sort` (`pp512`, 40L)** | `21.87 ms` (`546.7 µs/ea`) | **`0.99 ms`** (`24.8 µs/ea`) | **22.1× faster** |
| **`moe_combine` (`pp512`, 40L)** | `43.10 ms` (`1077.6 µs/ea`) | **`36.51 ms`** (`912.9 µs/ea`) | **-15.3%** |
| **GPU Footprint (`ctx=4096`)** | `19.74 GiB` (`batch_m=2`) | **`19.47 GiB`** (`batch_m=8`) | **-270 MiB** |

### Per-Category GPU Profile (After, Strix Point `gfx1150`)
- **M=1 Decode (`37.13 ms` = `26.93 tok/s`, ~81 GB/s effective DRAM BW):** `gemv_q8` `11.84 ms` (29.1%), `kq_dense` `8.98 ms` (22.1%), `exps_gate_up` `5.17 ms` (12.7%), `q6kp_lm_head` `4.36 ms` (10.7%), `exps_down` `2.86 ms` (7.0%), `misc_ops` `2.52 ms` (6.2%), `gdn_deltarule` `1.54 ms` (3.8%), `moe_ops` `1.49 ms` (3.7%), `hc_ops` `1.07 ms` (2.6%), all other ops `< 0.8 ms`.
- **M=8 Verify (`60.92–64.07 ms` = `124.9–131.3 tok/s`):** `exps_gate_up` `12.90 ms`, `gemv_q8` `12.63 ms`, `kq_dense` `11.69 ms`, `exps_down` `9.54 ms`, `q6kp_lm_head` `5.81–6.11 ms`, `misc_ops` `2.57–3.30 ms`.
- **Prefill `pp512` (`854.05 ms` = `599.5 tok/s`):** `moe_gate_up` `248.74 ms` (28.6%), `mm_qkv_gate_q5k` `117.88 ms` (13.6%), `moe_down` `115.04 ms` (13.2%), `gdn_chunk_cm` `66.52 ms` (7.6%), `mm_out_q8` `61.83 ms` (7.1%), `mm_hc_down` `45.82 ms` (5.3%), `mm_hc_up_fused` `42.40 ms` (4.9%), `mm_attn_q_ple` `40.27 ms` (4.6%), `moe_combine` `36.51 ms` (4.2%), `moe_sort` `0.99 ms` (0.1%).

### Verification
- `cargo test -p model --test qwen4_q4km -- --skip bench_`: **6/6 passed** (`all_21_qwen4_formats_kernel_parity_against_cpu_dequant`, `qwen4_3shard_split_and_exotic_quants_end_to_end_parity`, `qwen4_dflash2_replay_ssm_burst_edit_and_rejection_sampling_parity`, `qwen4_issue15_reset_state_after_truncated_generation_and_batch8_mtp_prefix_parity`, `qwen4_q4km_q6k_experts_and_quantized_ple_3way_parity`, `swift_qwen4_gsq_rco_standalone_engram_strata_mtp_burst_and_sparse_qsa_parity`).
- `cargo test -p serve -p lunatic-local --lib`: **6/6 passed**.
