# Running Qwen4-35B-A3B on 1× or 2× NVIDIA RTX 3090 (`lunatic-local`)

Step-by-step recipe to run **Qwen4-35B-A3B** (`qwen4exp`, `35B` MoE + `20.5B` Engram PLE n-gram table + `2B` native `blk.40` MTP = `56.4B` total parameters, `UD-IQ4_XS` 2-shard GGUF) on **1× NVIDIA GeForce RTX 3090 (`TP=1`, 24 GB)** or **2× NVIDIA GeForce RTX 3090 over standard PCIe (`TP=2`, 48 GB, zero NVLink, zero NCCL, zero cuBLAS)**:

- **1× RTX 3090 (`--tp 1`, `HostPread` 20.5B PLE — `0 GiB` extra VRAM)**:
  - **Qwen4-35B-A3B (`UD-IQ4_XS`):** **241.3 tok/s** `tg128` MTP `nd=2` (**165.5 tok/s** plain `m=1`, `24/24` exact vs `llama.cpp`, **4,368.4 tok/s** `pp512`, **4,078.7 tok/s** `pp2048`, `20.39–21.46 GiB` VRAM); **125K NIAH PASS** (`"582139"`, **3,589.2 tok/s** cold `125K` prefill [`34.8s`], **207–208 tok/s** depth decode, **53.1 ms** Turn-2 `100%`-hit GPU Prefix Cache TTFT).
  - **Swift-Qwen4-35B-A3B (`GSQ-RCO IQ3_S` + `engram-IQ4_NL` via `--ple`):** **252.4–277.3 tok/s** `tg128` MTP `nd=2` (**188.2 tok/s** plain `m=1`, **3,824.9 tok/s** `pp512`, **4,373.8 tok/s** `pp2048` w/ auto `chunk=1024`, `16.62–17.59 GiB` VRAM); **125K NIAH PASS** (**3,879.5 tok/s** cold `125K` prefill [`32.2s`], **222.4 tok/s** depth decode, **55.0 ms** Turn-2 TTFT).
- **2× RTX 3090 PCIe-Only (`--tp 2`, Auto `VramSharded` 20.5B PLE — ZERO NVMe I/O!)**:
  - **Qwen4-35B-A3B (`UD-IQ4_XS`):** **299.7 tok/s** `tg128` MTP `nd=2` (`24/24` exact vs `llama.cpp`, **211.9 tok/s** plain `m=1`, **5,139.4 tok/s** `pp512`, **5,947.9 tok/s** `pp2048`, **`16.31–16.88 GiB / card` VRAM**); **125K NIAH PASS** (**5,387.6 tok/s** cold `125K` prefill [`23.2s`], **250.7 tok/s** Turn-2 depth decode, **40.4 ms** Turn-2 TTFT).
  - **Swift-Qwen4-35B-A3B (`GSQ-RCO IQ3_S` + `engram-IQ4_NL` via `--ple`):** **318.5 tok/s** `tg128` MTP `nd=2` (**243.6 tok/s** plain `m=1`, **4,894.7 tok/s** `pp512`, **5,623.3 tok/s** `pp2048`, **`14.33–14.84 GiB / card` VRAM**); **125K NIAH PASS** (**5,140.7 tok/s** cold `125K` prefill [`24.3s`], **277.8–305.3 tok/s** Turn-2 depth decode, **41.8 ms** Turn-2 TTFT).

---

## 1. Download `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ4_XS`, 2 Shards, ~31 GB)

Keep both shards (`-00001-of-00002.gguf` trunk + MTP and `-00002-of-00002.gguf` 20.5B PLE table) in the same directory:

```bash
HF_HUB_ENABLE_HF_TRANSFER=1 hf download unsloth/Qwen4-35B-A3B-GGUF \
  --include "*UD-IQ4_XS*" \
  --local-dir ./models/Qwen4-35B-A3B-UD-IQ4_XS
```
*(On first launch, `lunatic-local` automatically builds the faithful `.qsc` sidecar next to shard 1; shard 2 is read directly via parallel `POSIX_FADV_RANDOM` `pread` at `TP=1` or stream-sharded directly into GPU VRAM at `TP=2`.)*

---

## 2. Start the Local HTTP Server (`TP=1` or `TP=2` PCIe)

### Single RTX 3090 (`--tp 1` — `HostPread` PLE, 137.2 tok/s MTP, `19.75 GiB` @ 4K / `21.17 GiB` @ 128K)

```bash
# Standard 32K serving (auto Q8_0 KV past 8K -> 19.6 GiB VRAM)
./lunatic-local serve ./models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --tp 1 --devices 0 --port 8080 --ctx 32768 --n-draft 2

# Full 128K Sparse-QSA serving on 1x RTX 3090 (21.17 GiB VRAM!)
./lunatic-local serve ./models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --tp 1 --devices 0 --port 8080 --ctx 131072
```

### Dual RTX 3090 PCIe Tensor Parallelism (`--tp 2` — Auto `VramSharded` 20.5B PLE, 154.4 tok/s MTP, `15.96–16.75 GiB / card`)

```bash
# Automatic co-quadrant PCIe pair + automatic VramSharded 20.5B PLE (zero NVMe I/O!)
./lunatic-local serve ./models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --tp 2 --port 8080 --ctx 32768 --n-draft 2

# 128K Sparse-QSA serving across 2x RTX 3090 with 100% VRAM-resident PLE (16.75 GiB / card!)
./lunatic-local serve ./models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --tp 2 --port 8080 --ctx 131072

# Optional: force HostPread PLE even at TP=2 (drops VRAM to ~10.9 GiB / card)
./lunatic-local serve ./models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --tp 2 --ple-cpu --port 8080 --ctx 131072
```

---

## 3. Inspect Per-Card VRAM Budget & Run Offline Benchmarks

```bash
# Per-card VRAM budget at 32K and 128K (TP=1 HostPread vs TP=2 VramSharded PLE)
./lunatic-local info ./models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ctx 131072 --tp 1
./lunatic-local info ./models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ctx 131072 --tp 2

# 24/24 llama.cpp fixture + 128/128 bit-exact plain-vs-MTP parity & tg128 benchmark
./perf_qwen4 --model ./models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --tp 1 --n-draft 2 --gen 128 --parity
./perf_qwen4 --model ./models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --tp 2 --n-draft 2 --gen 128 --parity

# 125K Sparse-QSA Needle-in-a-Haystack + Turn-2 100%-hit GPU Prefix Cache benchmark
./perf_qwen4 --model ./models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --tp 1 --ctx 131072 --long-test 125000
./perf_qwen4 --model ./models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --tp 2 --ctx 131072 --long-test 125000
```
