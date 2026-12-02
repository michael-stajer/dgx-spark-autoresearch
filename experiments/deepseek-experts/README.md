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

## Routed and shared MoE composition

Modes `4` and `5` add a synthetic sparse V4 MoE and a rank reducer.
Mode4 accepts global expert IDs, selected IDs/weights, and a sparse bank of at most eight experts.
Each token selects at most six unique experts from the production namespace0..255.
The sparse bank represents selected synthetic experts, not a reduced checkpoint loader.
CUDA executes gathered routed experts and the shared expert; Rust gathers and scatters token rows.
The implementation copies intermediate data through the host and prioritizes correctness over speed.

Routed experts use packed FP4 weights with per32 scales.
The shared expert uses E4M3 weights with per128x128 scales and receives no route weight.
Routed outputs accumulate in ascending global expert ID into FP32.
Each worker owns a half-open global-ID range and receives only its local expert weights.
Rank outputs remain FP32; the coordinator sums them, adds the shared output once, then casts to BF16.
Mode5 exposes this reduction boundary for transport and rounding tests.

```sh
python3 moe_reference.py target/release/spark-deepseek-experts moe.json
python3 distributed_reference.py target/release/spark-deepseek-experts \
  worker-host /absolute/path/to/identical/worker-binary two-host.json
```

The distributed reference requires identical binaries on two GB10 nodes and SSH key access.
It uses short-lived, bounded SSH workers and has no persistent listener.
Each remote worker has a10-second lifetime,100% CPU quota,4GiB memory limit and no swap allowance.
Requests stay below2MiB each and24MiB total; their bytes include model fixtures.
Run it inside the external production guard and300-second cycle wrapper.
Monitor memory on both nodes, abort if production becomes busy, and verify fingerprints and public APIs afterward.
The transport is a correctness harness, not a high-throughput replacement for NCCL.

Qualification covers27 local cases with28,800 exact values and15 rejected inputs.
Two-host qualification covers four synthetic MoE workloads at rows1/4/8 and widths128/256,
plus three reduction edge cases:16,128 exact values, one rejected remote request and six rejected reductions.
The narrower first attempt passed before the wider request exceeded the transport cap.
Sending only owned expert weights resolved that cap without raising it.

Mode6 now executes the BF16 gate projection and either score-based or supplied hash routing before the complete synthetic MoE.
The installed checkpoint header confirms BF16 router weights and FP8 shared weights.
Twelve independent cases pass with33,904 compared values, seven invalid inputs and maximum route-weight error2.98e-8.
All final synthetic MoE outputs match exactly; gate selection ties use ascending IDs, still requiring real-checkpoint parity.
The first negative-logit oracle case underflowed; it was moved to rejection tests, retaining nonzero tiny-score coverage.

Attention, Hyper-Connections, checkpoint loading and generation remain absent.
This fixture establishes expert-parallel arithmetic on two actual GPUs, not distributed transformer inference.
No performance claim or production deployment follows from these correctness tests.
