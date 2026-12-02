# Exact GPU selection on GB10

Greedy decoding previously copied every vocabulary logit to the host and scanned each row twice.
Host timing measured roughly 958 microseconds at four requests and 1,860 at eight for selection alone.
The new two-stage CUDA reduction preserves FP32 logits and returns one token ID per row.
Ties select the lowest index. Any nonfinite input rejects the entire row.
Weights, activations, caches, checkpoint, prompts and serving limits stay unchanged.

## Independent comparison

One GB10, Qwen3-0.6B, FP16, identical 128-token HTTP bursts. Aggregate output tokens per wall second include prefill.
The comparison order is baseline, candidate, candidate, baseline.

| Parallel requests | Baseline tokens/sec | Candidate tokens/sec | Mean gain |
| --- | ---: | ---: | ---: |
| 4 | 394.0–394.7 | 455.7–456.0 | 15.6% |
| 8 | 715.0–717.1 | 903.4–904.3 | 26.2% |

Both candidate repeats beat the faster baseline by over 3% at both concurrency levels.
The initial comparison was rejected because its opening baseline experienced different shared-hardware load.
That rejection remains in the receipt. The accepted repeat uses a new pair of candidate trials and stable bracketing baselines.
Each matrix completed all 39 benchmark requests and 4,992 output tokens, plus a 30-second mixed-length holdout.
The independent controller passed numerical text references, overload/cache isolation and production API/fingerprint checks.
Five unit/GPU tests pass, including selection ties, part boundaries, signed zeros and nonfinite poisoning.
Frozen serial and batch8 token sequences and protocol checks pass.

See [sanitized evidence](../results/spark/qwen-gpu-selection-20261202.json) for exact rates, request latency, source/binary hashes and the rejected comparison.
Raw private controller receipts remain outside this public repository.
HTTP time to first token is unmeasured because the qualification adapter is non-streaming.
GPU performance counters were not collected; the bottleneck measurement used host wall timers.
Toolchain: Rust 1.100.1 and CUDA 13.0.88, native SM121 kernels.

## Reproduce

Use the pinned model symlink and setup from the native Qwen provider.
Run the capped Spark cycle wrapper around `cargo build --release -p spark-qwen --locked -j2` and
`cargo test --release -p spark-qwen --locked -j2 -- --test-threads=1`.
Run `scripts/qualify_spark_qwen.py` against an independently protected copy of its references.
For timing, compare this candidate against the recorded baseline revision using the same protected workload and production guard.
Retain complete outputs and failed measurements. Require repeated gains and stable bracketing baselines.

This is a single-Spark Qwen optimization. It does not establish DeepSeek support, multi-host execution or production replacement readiness.
The saved vLLM goals remain higher. This change does not deploy a service or distribute a binary.
