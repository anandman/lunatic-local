# Flint v1.1 on a 16 GB M4

This experimental Metal configuration uses routed experts, routers and norms from
[mradermacher's i1-IQ2_XXS](https://huggingface.co/mradermacher/flint-v1.1-i1-GGUF)
with the attention matrices, dense FFNs, shared experts, embeddings and output
head from [Unsloth UD-IQ2_XXS](https://huggingface.co/unsloth/flint-v1.1-GGUF).
It is **not** the full Unsloth quant. Only mix quantizations of the same source
checkpoint; matching tensor shapes and vocabulary alone cannot guarantee that.

From the repository root, with the base GGUF in `models/flint/`:

```sh
cargo build --release --bin lunatic-local --bin perf_flint
# Once, if the dense overlay is not already present. Requires Python 3 and curl.
python3 scripts/flint_dense_overlay.py
```

The script downloads selected byte ranges of a pinned revision and verifies the
result by SHA-256. The partial GGUF cannot run standalone. Allow ~2.5 GB extra
disk space including its sidecar, in addition to ~21.1 GB for the base pair.
Keep both `.qsc` caches between runs.

```sh
base=models/flint/flint-v1.1.i1-IQ2_XXS.gguf
export FLINT_DENSE_OVERRIDE=models/flint/dense/flint-v1.1-UD-dense.gguf
unset LUNATIC_GPU_WS_MB
export LUNATIC_SUFFIX=0  # measure single-token decode without speculative bursts

target/release/lunatic-local info "$base" --ctx 4096 --slots 1
target/release/perf_flint --model "$base" --ctx 512 --prompt-len 128 --iters 64
target/release/lunatic-local serve "$base" --ctx 4096 --host 127.0.0.1 --port 8080
```

`info` estimates the **base model only**. The Metal runtime checks import residency
on startup. `perf_flint --dense-override PATH` takes precedence over the environment
variable; omit both to run the original model. `--profile-decode` reports isolated
GPU dispatch timings rather than application throughput.

On the test M4, pp128/tg64 reached 50.2 tok/s decode with the overlay, versus
53.7 tok/s without. At pp1792/tg64 (`--ctx 2048`), the mixed model reached
412 tok/s prefill and 46.1 tok/s decode. The base alone generated repetitive
text. On the first 128 tokens of the repository README the mixed model scored
53 perplexity vs ~2e10 for the base; this is a smoke test, not a quality benchmark.
`--prefill-parity --prompt-len 64` matched 12/16 greedy tokens with the overlay.
For step-only comparisons use `FLINT_NO_PREFILL=1` with normal generation.
