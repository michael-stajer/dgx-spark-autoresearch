# Reduced native V4 generation and real-expert qualification

The final binary passes286 cases across ten suites, with623,356 comparisons.
Generated token sequences, every vocabulary logit and all KV cache values match exactly.
Auxiliary routing/HC FP32 comparisons use their recorded tolerances; this is not an all-values-bitwise claim.
The source extends PR7 and preserves the original expert, routing and two-host regressions.

| Suite | Cases | Comparisons |
| --- | ---: | ---: |
| Original expert regression |154|199930|
| Routed/shared MoE |27|28800|
| Gate through MoE |12|33904|
| HC and full FFN branch |21|65136|
| Sparse-attention core |28|153344|
| Reduced attention layer/cache |24|103168|
| Real full-size checkpoint expert |1|4096|
| Two-host MoE and reduction edges |7|16128|
| Local tiny generation |6|9425|
| Native two-host tiny generation |6|9425|

Tiny generation uses one reduced uncompressed V4 block with synthetic weights, width128 and vocab16.
It includes embedding, HC, norms, attention projections, RoPE, KV quantization/cache, hash-routed MoE and the output head.
Both local and linked runs cover batch rows1/4/8 and one/four generated tokens.
The native Rust coordinator dispatches one expert partition to the second physical GB10 GPU for each FFN evaluation.
Bad worker configuration and a missing worker executable return errors without partial generation output.
Classic rank tests also verify stalled-worker termination and FP32 reduction before BF16 casting.

The real-weight case reads only layer3/expert0 from the installed V4 checkpoint.
Its4096→2048→4096 expert output matches4096 independent reference values exactly for one synthetic activation vector.
Only tensor hashes and summary evidence are public; weights and raw real-expert outputs stay private.
One expert does not qualify full-checkpoint quality or all experts.

Eight completed guarded phases preserve production fingerprints and health.
They record320 head samples and50 peer samples, at least20.35/23.74GiB available memory and at most2.34ms engine-health latency.
Two longer attempts yielded when production probes arrived; their partial numerical receipts remain separately identifiable.
Splitting cycles and freezing CPU-prepared generation expectations resolved scheduling without weakening the busy guard.
Final public health/models/chat/stream/tools/tool continuation/Responses/background polling/queue checks pass.
Protected controller/stable artifacts and production services remain unchanged; experimental endpoints stay closed.

The generic protected wrapper still labels arbitrary commands with its original distributed-support field.
The program-specific receipts here establish only the synthetic expert-parallel and tiny-generation paths described above.

This is a correctness baseline, using scalar CUDA projections and transient SSH workers.
There is no HTTP server, trained tiny language model, NCCL collective, production checkpoint loader or full V4 serving path.
Compressed/indexed attention, production-sized multi-head layer composition, DSpark and quality/API qualification remain open.
No new throughput gain, vLLM win or production deployment is claimed.
