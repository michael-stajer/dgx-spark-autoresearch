# Trained V4 serving experiments on GB10

This continues the native V4-0731 resident pipeline from PR17. Native packed FP4,
block128 FP8, BF16 and FP32 formats remain unchanged. The two stages own43 layers
in total. The transport is a correctness-oriented SSH pipeline, not NCCL.

## Changes

The HC kernel computes24 independent dot products concurrently. Each dot product
and normalization retains the scalar reference accumulation order. Parallel
feature work preserves each four-stream combination order. Attention and FFN
reuse the precomputed HC mixing parameters when applying their branch output.
The output head can process a complete batch with8192 vocabulary columns per
chunk, replacing repeated row-by-row1024-column calls.

Resident preload validates every FP8 weight and E8M0 scale before publishing the
immutable native snapshot. Inference skips repeated scans only for those
completely loaded resident tensors. The disk fallback keeps its original checks.
This does not remove activation, shape, metadata or output checks. All packed
FP4 byte encodings remain legal.

The localhost HTTP experiment supports greedy completions and text chat,
nonstreaming JSON and token-by-token SSE. It renders native V4 chat delimiters,
tokenizes outside the CUDA worker, batches equal-shaped requests, owns caches
per batch, stops after EOS, records actual usage, and bounds admission.
Disconnect or a failed event delivery cancels work after a model step.

## Explicit limits

The HTTP listener is127.0.0.1:18082. It accepts at most384 prompt tokens,
128 generated tokens and512 total tokens. It never silently truncates input.
These are experimental caps, not native-context qualification. Generation is
greedy only; tools, thinking controls, Responses, public gateway cutover,
long-context quality and production readiness remain unqualified. Unknown
request options are rejected. The existing production gateway is separate.
The HTTP worker has a finite1800-second peer lease and needs supervised restart.
The reference token/batch workers retain their240-second leases.

## Reproduction

Use the same checkpoint and binary on both GB10 hosts. Build withCUDA13:

```sh
cargo build --release --locked --features cuda --manifest-path experiments/deepseek-runtime/Cargo.toml
spark-v4-runtime serve-http CHECKPOINT PEER_HOST ABSOLUTE_PEER_BINARY
```

Keep the full resident experiment inside an authorized maintenance window.
Park admission, drain accepted work and arm an independent finite restoration
watchdog before stopping the incumbent. Run each test/benchmark cycle through
`scripts/run_test_cycle.sh --spark-command`, with its300-second maximum.
Loading both engines at once exceeds the pair's available memory.

The portable receipts distinguish completed short-fixture correctness proofs
from sustained throughput and API/quality qualification. No vLLM speed parity
or full-model production replacement is claimed.
