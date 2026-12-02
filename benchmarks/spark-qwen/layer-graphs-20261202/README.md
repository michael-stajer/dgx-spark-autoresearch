# GB10 layer graph experiment — December 2, 2026

Cached CUDA graphs improve Qwen3-0.6B aggregate HTTP throughput by 3.61% at four requests and 3.59% at eight.
These are repeated single-Spark comparisons against the previously qualified exact-GPU-selection implementation.
They do not measure a DeepSeek speedup or distributed execution.

| Requests | Baseline A1 / A2 (tokens/sec) | Candidate B1 / B2 (tokens/sec) | Mean gain |
| --- | --- | --- | --- |
| 4 | 451.44 / 448.64 | 466.67 / 465.94 | 3.61% |
| 8 | 895.28 / 890.05 | 925.51 / 923.92 | 3.59% |

Both repeats exceed the faster baseline by 3% at both concurrencies.
Baseline spread is below 0.63%. The independent protected scorer accepts the ABBA sequence.
All 117 full-response text, usage and finish-reason comparisons match.
Each matrix completes 39 benchmark requests, 4,992 output tokens and a 30-second mixed-length holdout.
Production API and interference checks pass before, during and after every matrix.
No production service, protected stable binary or evaluator changed.

## Implementation

Each layer caches two graphs per batch size, created lazily after an ordinary warmup step.
The first graph contains input normalization and the QKV projection.
The second contains the output projection, residual, post-attention normalization and feed-forward operations.
Position-dependent rotary/cache updates and attention stay outside graph capture.
The final projection, greedy selection and synchronized host transfers also stay outside capture.
Graphs replay the original calls with the original arguments, buffers, arithmetic order and precision.
Rust owns graph lifetimes. There is no new serving flag or protocol.

Base revision: `7a3e1311d1522b5f137febfe65d881b07d4211cb`.
Candidate binary SHA256: `eb2772bd1cb363022aef0b28f38e478d7ecda0bfe1b81bfd3953e477f53462dd`.
The benchmark summary records source hashes, model revision, precision, latency and individual decisions.
Five unit/GPU tests, protected protocol checks and six independent serial/batch-eight model-reference cases pass.
The model remains the pinned Qwen3-0.6B checkpoint, FP16, greedy generation and 128 output tokens.

## Other candidates and remaining work

A small-batch dense kernel passed short references but changed 12 of 39 full responses and regressed throughput; rejected.
Parallel attention-score staging preserved all 39 outputs but regressed throughput by about 0.75%; rejected.
Those candidates ended after complete first matrices. They are early rejections, not scored ABBA wins.

A guarded CUDA/cuBLAS trace attributes about 85% of short-profile GPU time to dense projections, including the final projection.
Launch reduction therefore offers a modest gain here. Hardware stall counters remain unmeasured.
The next loop should investigate projection efficiency and longer-workload prefill/decode attribution.

Historical vLLM targets remain 638.1 / 1,209.7 tokens/sec and were not rerun.
The graph candidate still trails both targets. HTTP first-token latency remains unmeasured because the adapter is non-streaming.
Full DeepSeek, multi-Spark execution, sustained release qualification and full API parity remain unfinished.
No inherited binaries are distributed; upstream license terms remain unresolved.
