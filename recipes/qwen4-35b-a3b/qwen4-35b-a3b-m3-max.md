# Qwen4-35B-A3B on Apple M3 Max (Metal 4, 96 GB unified memory): interleaved agent conversations

This recipe covers serving **Qwen4-35B-A3B** (`qwen4exp`) on a **30-core M3 Max with 96 GB unified memory**
through the Metal 4 backend, for agent clients that alternate between several conversations and resend the
full history each turn. `--slots N` keeps up to N prompt histories on the GPU so a returning conversation
prefills only its new tokens. Requests still prefill and decode **one at a time**; this is not continuous
batching.

---

## Key points on M3 Max

- **Serial prompt histories (`--slots N`):** at `--slots 1` (the default) a conversation's attention cache is
  overwritten by the next conversation, so eight alternating agents re-read their whole history on every
  return. With `--slots 8`, each history's used KV and pooled index rows are copied out after its prompt and
  copied back on return. The match is the longest saved strict token prefix. Least recently used eviction
  applies once every slot is taken.
- **Prompt, not reply, is saved:** the generated suffix is not part of the key, so clients that re-serialize
  tool-call JSON still hit.
- **Working-set admission:** startup refuses `--slots` values that exceed 95% of Metal's recommended working
  set after weights and live buffers are resident. It reports the cost per history and never shortens
  `--ctx` silently.
- **Requires `--no-draft`:** more than one history needs single-token decode; MTP drafting is refused with
  `--slots > 1`.

---

## Memory budget (`lunatic-local info`)

Model: `Qwen4-35B-A3B-abliterated-Mix-31G.gguf` (`orcarouter/Qwen4-35B-A3B-abliterated-GGUF`, 30,881,001,728
bytes; IQ3_S/IQ4_XS/Q4_K experts, Q8_0 dense, IQ4_NL embeddings and PLE). Q8_0 KV is selected automatically
above 8K context. Metal recommended working set: 77.76 GiB.

| `--ctx` | `--slots` | Weights | KV | State | Fixed | `info` total |
|---:|---:|---:|---:|---:|---:|---:|
| 32,768 | 1 | 29.43 GiB | 0.37 GiB | 0.18 GiB | 0.29 GiB | **30.26 GiB** |
| 32,768 | 8 | 29.43 GiB | 3.17 GiB | 1.41 GiB | 0.29 GiB | **34.30 GiB** |
| 131,072 | 1 | 29.43 GiB | 1.46 GiB | 0.18 GiB | 0.29 GiB | **31.36 GiB** |
| 131,072 | 4 | 29.43 GiB | 7.04 GiB | 0.70 GiB | 0.29 GiB | **37.46 GiB** |
| 131,072 | 8 | 29.43 GiB | 12.67 GiB | 1.41 GiB | 0.29 GiB | **43.79 GiB** |

*At startup, `--ctx 131072 --slots 8` reported `8 serial prompt histories, 1.44 GiB each`. Each history
reserves capacity for the full context, even when its prompt is short. The PLE table is a zero-copy `mmap`.
Measured machine-wide peak wired memory during the 8×6 run below was 46.9 GB with `--slots 8` and 34.4 GB with
one history. These are system peaks, not process RSS.*

---

## Verified results (macOS 27.0, Rust 1.100.1, `--ctx 131072 --no-draft`)

### 1. Single requests: needle retrieval at 2K / 32K / 128K (`3507e1c`, `--slots 1`)

HTTP SSE, greedy, thinking off, one cold request each. Prompt: harness filler with a needle at one third of
the depth and the question at the end.

| Prompt | TTFT | Prefill | Decode | Needle |
|---:|---:|---:|---:|---|
| 2,049 tok | 2.61 s | 785 t/s | 45.1 t/s | found |
| 32,780 tok | 44.03 s | 745 t/s | 46.9 t/s | found |
| 130,572 tok | 182.46 s | 716 t/s | 41.4 t/s | found |

### 2. Eight alternating tool-calling agents, six rounds (`cbdf244`, `--slots 8` vs `--slots 1` control)

Each agent starts with its own ~33K-token prompt and adds ~4K tokens of tool output per return. Requests go
round robin, one at a time, with streamed `read_file` tool calls. Time is to the first streamed event.

| Configuration | First turn (median) | Return (median) | Worst return | Returns reusing full history | Tool calls |
|---|---:|---:|---:|---:|---:|
| `--slots 1` (control, `3507e1c`) | 42.72 s | 61.95 s | 339.92 s | 0/40 | 44/48 |
| **`--slots 8` (`cbdf244`)** | **43.91 s** | **5.97 s** | **6.39 s** | **40/40** | **47/48** |

| Round | Context | `--slots 1` median return | `--slots 8` median return |
|---:|---:|---:|---:|
| 2 | ~37K | 48.52 s | 5.82 s |
| 3 | ~41K | 54.08 s | 6.02 s |
| 4 | ~45K | 61.62 s | 5.86 s |
| 5 | ~49K | 69.23 s | 5.88 s |
| 6 | ~53K | 74.72 s | 5.93 s |

*The control ran on `3507e1c` with the same history policy as `--slots 1`, not on `cbdf244` itself. One
control return took 339.92 s with no memory pressure; its cause is unknown, and without it the control median
is 61.73 s. The single missed tool call in each run was a prose answer to the same request, not a failed
request. Swap did not grow in either run.*

---

## Quick start

```bash
cargo build --release --bin lunatic-local           # macOS builds the Metal 4 backend
bin=target/release/lunatic-local
model=/path/to/Qwen4-35B-A3B-abliterated-Mix-31G.gguf

"$bin" sidecar build "$model"                       # once
"$bin" info "$model" --ctx 131072 --slots 8         # check the budget first
"$bin" serve "$model" --ctx 131072 --slots 8 --no-draft --host 127.0.0.1 --port 8099
```

Use `--slots 1` (the default) for a single conversation, or with MTP drafting. For a control, restart the
same binary with `--slots 1`; don't run two servers on one GPU.

### Verify reuse

Send distinct conversations A and B, then resend A with an appended assistant reply and user turn. The
response's `usage.prompt_tokens_details.cached_tokens` should equal A's previous prompt length.

Synthetic regression (no real weights):

```bash
LUNATIC_SLOTS=8 cargo test -p model --test qwen4_q4km interleaved_metal_slots_restore_logits -- --ignored --nocapture
```

---

## Limits

- **Identical retry is cold:** a resend of exactly the saved prompt can't hit a checkpoint of the same
  length.
- **Forks are cold:** a request that branches from an older turn of a saved conversation found nothing in
  this run (54.21 s at ~41K tokens). Only each history's latest prompt is kept.
- **Extension replaces a shared prefix:** extending a history overwrites its checkpoint.
- **Copy cost:** save and restore copy the occupied KV and index rows, so the overhead grows with history
  length. Here, median returns stayed between 5.82 and 6.02 s from 37K to 53K tokens.
- **Scope:** only 8 histories at `--ctx 131072` were timed on real weights. The largest request was 53,262
  tokens. No speedup is claimed for other machines or for drafting.
