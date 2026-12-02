# GB10 DeepSeek V4 expert arithmetic

This standalone Rust/CUDA fixture advances the V4 Spark port after the routing fixture.
It implements a complete **synthetic single routed expert**, using the installed V4 reference arithmetic.
It does not load checkpoint weights or execute a transformer, MoE layer, or distributed model.

## Implemented

- BF16 gate/up inputs, FP32 clamped SwiGLU, route weighting before BF16 rounding.
- Gate has an upper clamp; up has both lower and upper clamps. The V4 limit is 10.
- BF16-to-E4M3 activation quantization, nearest-even rounding, power-of-two scales per 128 values.
- Packed E2M1 FP4 weights, low nibble first, power-of-two E8M0 scales per 32 weights.
- FP32 accumulation of each 32-element projection partial, then activation and weight scaling, then BF16 output.
- Complete input quantization, gate/up projections, activation, intermediate quantization and down projection on the GPU.

The scalar CUDA projection decodes FP4 weights directly. It does not use Tensor Core FP4 instructions.
This is a correctness baseline, with no inference throughput claim.
The fixture preserves native formats; it does not introduce additional weight quantization.

## Build and verify

Requires an ARM64 GB10 Spark, CUDA 13 at `/usr/local/cuda`, and Rust stable.
Build scripts target `sm_121`; runtime checks require exactly one visible matching GPU.

```sh
cargo build --release --locked
python3 reference.py target/release/spark-deepseek-experts qualification.json
```

Run builds and GPU checks through the repository's 300-second `scripts/run_test_cycle.sh` wrapper.
On shared hardware, use an independent queue/health/memory/fingerprint guard and resource limits.
The executable checks for at least 16 GiB available RAM. That check alone does not protect production.
Keep the evaluator outside candidate-edit scope and freeze its hash before optimization.

Input is one JSON object per line. The reference generates all four modes:
`0` activation, `1` prequantized projection, `2` activation quantization, `3` complete synthetic expert.
Rows are bounded to 1–8. Full-expert input/hidden widths are multiples of 128, up to 512.
Quantized projection tests accept bounded finite scale ranges; this is not a general checkpoint loader.
Invalid shapes, NaN FP8 codes and unsupported scale ranges fail closed.

See the sanitized qualification and production closeout in `../../benchmarks/spark-deepseek-experts/`.
Projection, quantization and complete-expert fixtures require exact outputs.
Activation permits one BF16 relative ULP; the recorded run had zero differences.

Next: independent real-weight parity, routed/shared expert composition, attention and Hyper-Connections,
then tiny end-to-end V4 and two-rank execution. Full-model output quality and API parity remain release gates.
Preserve upstream attribution and its unresolved distribution terms.
