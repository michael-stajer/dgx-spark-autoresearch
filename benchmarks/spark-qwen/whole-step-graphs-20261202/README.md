# Whole-step CUDA graphs — December 2, 2026

Whole-step graphs improve aggregate HTTP throughput by 3.63% at four requests and 3.54% at eight.
These are repeated single-GB10 Qwen3-0.6B comparisons against the previously qualified layer-graph engine.

| Requests | Baseline A1 / A2, tokens/sec | Candidate B1 / B2, tokens/sec | Mean gain |
| --- | --- | --- | --- |
| 4 | 467.62 / 466.50 | 484.15 / 483.87 | 3.63% |
| 8 | 928.68 / 927.40 | 960.22 / 961.53 | 3.54% |

Both candidate repeats exceed the faster baseline by 3% at both concurrencies.
Baseline spread is 0.24% at four and 0.14% at eight.
The independent protected scorer accepts A/B/B/A.
All 117 complete response text, usage and finish-reason comparisons match.
Each matrix completes 39 requests and 4,992 output tokens, followed by a 30-second mixed-length holdout.
Production API checks and file/process fingerprints pass before, during and after every matrix.
No production service, protected stable binary or evaluator changed.

## Implementation

The engine caches a graph for each batch size and output mode after an ordinary warmup.
Each graph replays the same operations over fixed engine-owned buffers.
A fixed device position buffer supplies the current cache offset to rotary/cache and attention kernels.
This allows the full step to replay across positions without changing arithmetic or operation order.
The output mode includes final normalization, the FP32 vocabulary projection and exact GPU token selection.
Host uploads and synchronized token downloads remain outside capture.
The original scalar-position kernel entry points remain available to independent numerical tests.

Baseline revision: `321b9b376d058fd8c798834e3ce0eec4690c849c`.
Candidate binary SHA256: `7cdcd7cfdb7a349c07455204c51743ee1ca6d69e27aee54420520ec6d530c2da`.
The checkpoint, FP16 weights/activations/KV, FP32 accumulation/logits, greedy generation and 128-token workload stay fixed.
Protected kernel tests, protocol checks and six independent checkpoint reference cases pass.

## Other experiments and limits

Cached cuBLASLt dense projections preserve all 39 benchmark outputs but give -0.37% / +0.04%; early rejected.
A separate cuBLASLt final-projection candidate is recorded in the session summary.
Positive claims require full A/B/B/A and complete output parity; early rejections are not complete scored series.

A corrected short trace uses `--cuda-graph-trace=node` and attributes about 85% of GPU kernel time to dense projections.
Graph-level tracing omits graph-internal kernel details; those percentages cannot describe the complete workload.
The trace includes cold startup and only 32 output tokens per request at four then eight callers.
It is diagnostic evidence, not the HTTP speed comparison.
Hardware stall counters and HTTP time to first token remain unmeasured.
The backend first-token field excludes HTTP/admission time.

Historical vLLM targets remain 638.1 / 1,209.7 tokens/sec and were not rerun.
This candidate still trails those targets.
DeepSeek, distributed GPU execution, sustained release qualification and full API parity remain unfinished.
Only source and sanitized synthetic evidence are published.
