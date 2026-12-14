# Qwen4-35B-A3B on M3 Max: interleaved text conversations

Use `--slots N` to retain up to N independent prompt histories on Metal.
Requests still prefill and decode **serially**. This is for clients that
resend the full conversation, such as agents alternating tool calls.

## 1. Check capacity

On a 30-core M3 Max with 96 GB unified memory, the development build used
`Qwen4-35B-A3B-abliterated-Mix-31G.gguf` from
`orcarouter/Qwen4-35B-A3B-abliterated-GGUF`. Build the sidecar once.

```bash
bin=target/release/lunatic-local
model=/path/to/Qwen4-35B-A3B-abliterated-Mix-31G.gguf
"$bin" sidecar build "$model"
"$bin" info "$model" --ctx 131072 --slots 8
```

The live attention cache is separate from the saved histories. Each
history reserves capacity for the full context, even when the prompt is
short. Startup reports the cost per history and rejects requests that
would exceed 95% of Metal's recommended working set. Reduce `--slots` or
`--ctx` if needed. Leave room for other applications on unified memory.

## 2. Serve

```bash
"$bin" serve "$model" --ctx 131072 --no-draft --slots 8 --host 127.0.0.1 --port 8099
```

`--slots 1` (default) retains the original single-history behavior. More
than one history requires `--no-draft`. For a control, restart the same
binary with `--slots 1` rather than running two servers.

## 3. Verify reuse

Send distinct conversations A and B, then resend A with an appended
assistant reply and user turn. Check cached prompt tokens on A's return.
A hit requires the entire saved prompt as a strict token prefix. The
generated reply is not part of that key, so re-encoding a tool call does
not invalidate the prompt. Extending a history replaces its checkpoint.
An identical retry cannot use a checkpoint of the same length. A fork
from an older turn can also be cold. Unrelated conversations evict the
least recently used history once all slots are occupied. Saving and
restoring copies the occupied KV and pooled index rows, so the cost
increases with history length.

Run the small synthetic regression separately from serving:

```bash
LUNATIC_SLOTS=8 cargo test -p model --test qwen4_q4km interleaved_metal_slots_restore_logits -- --ignored --nocapture
```
