# Learned V4 attention projections on GB10

These receipts qualify component arithmetic, not full DeepSeek inference or throughput.
The native candidate is based on the circular-attention revision4bad0b91.

- 21 synthetic cases compare3,432,832 outputs/intermediates/cache values/indices exactly.
- Two actual layer0 output groups compare18,432 values exactly, using synthetic attended inputs.
- 13 CPU loader/cache tests pass, including strided column reads and region bounds.
- 64 attention/cache/local-generation regressions compare2,344,130 values exactly.
- Six deliberate weight/group-layout mutations alter independent oracle outputs.
- Four small scalar checks qualify the independent C++ projection oracle/helpers.

Mode18 composes learned query/KV projections, native precision order, circular-window attention and grouped output.
It supports only uncompressed single-token decode with supplied frequencies.
Mode19 isolates inverse RoPE and grouped BF16/FP8 output.
The real reader selects groups0 or7 from layer0 and reads the corresponding output columns.
Each real group has eight512-feature heads, rank1024 and4096 output features.
These are local partials; distributed reduction was not run or qualified.
Synthetic output-only64-head/eight-group cases use reduced rank128/hidden128.
Do not interpret those cases as full production geometry.

Fifteen successful bounded guarded phases record459 head and74 peer health/memory samples.
The minimum observed available memory is18,676,740KiB on the head and25,079,032KiB on the peer.
The maximum observed engine-health response time is0.002535seconds.
One wide4 phase yielded to real production inference; it completed after a separate idle check.
The unchanged controller, production fingerprints and complete public API closeout pass.
Experimental ports are closed and the framework diagnostic container is removed.
No production outage, serving deployment or configuration change occurred.

## Framework discrepancy remains visible

The installed checkpoint's unmodified TileLang FP8 GEMM differs on its first call in a fresh process.
Original/synchronized/reverse-order probes retain3817/3081/2976 unequal values respectively.
Reversing group order moves the discrepancy to the other weight group.
Repeated and isolated calls on identical inputs match exactly.
De-rotation, grouped BF16 output and synchronized activation-quantization codes/scales also match exactly.
The root cause is unresolved; no tolerance was relaxed.
The probes do not identify the active production vLLM attention/projection backend or establish a production defect.

These receipts do not establish full-model quality, complete context, linked inference or a new speedup.
The prior sparse-attention rounding and tied-indexer-ID gaps remain open.
Full compressed-layer integration, native frequencies, checkpoint/DSpark loading and distributed serving remain unfinished.
Single-stream TTFT/ITL/decode TPS and c4/c8 HTTP throughput were not measured for these arithmetic fixtures.
Existing Qwen performance figures remain historical and unchanged.
