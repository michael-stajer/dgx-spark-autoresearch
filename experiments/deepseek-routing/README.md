# GB10 DeepSeek V4 routing fixture

This Rust/CUDA experiment implements one operator, not an inference provider.
It loads no checkpoint weights and exposes no HTTP endpoint.
Qwen remains the end-to-end regression workload.

The production V4 reference uses 256 routed experts, six selected experts, sqrt-softplus scores and a 1.5 routing scale.
The first three layers select expert IDs from a token hash table.
Later layers select by score plus bias, then normalize the original unbiased scores.
This fixture tests both paths using synthetic logits, biases and predetermined hash IDs.
It does not implement the hash-table loader or router matrix multiplication.

Two scored CUDA implementations share the same stable softplus and normalization:

- A generic warp kernel adapted from `crates/ds-cuda/csrc/ds_moe.cu`.
- A 256-expert specialization with eight register values per lane and six unrolled selections.

The specialization adapts Tobi's 384-expert implementation. Preserve upstream attribution and distribution terms.
A separate kernel handles predetermined hash IDs.
All paths require one visible SM12.1 GPU and at least 16 GiB available shared RAM.
The Rust adapter accepts batches of one through eight rows and rejects malformed or nonfinite results.

## Numerical regressions

Selection uses negative infinity as its removed-value sentinel.
A fixed `-1e30` sentinel repeats expert zero when all biased scores are smaller.
Stable `log1p(exp(-abs(x)))` preserves small positive scores for negative logits.
Normalization divides by the actual selected-score sum, matching the checkpoint reference.
An additive epsilon changes weights for small scores.
All-zero underflow produces a rejected result rather than a successful invalid routing response.
Synthetic ties select ascending expert IDs; real checkpoint tie behavior still needs qualification.

The independent scalar oracle imports no engine code or CUDA implementation.
It checks ordinary, bias-sensitive, tie, extreme, negative-bias, underflow and hash inputs.
It verifies selected IDs, all weights, normalization, malformed input rejection and a wrong-bias-weighting mutation.
The receipt covers 156 cases across batch rows 1/4/8 and seven rejected invalid inputs.

## Run safely

Freeze the reference script outside the candidate-edit tree before experiments.
On a production host, first acquire the session research lock and use the existing independent production guard.
Use its queue, memory, latency, fingerprint and cleanup checks, plus systemd CPU/memory/runtime limits.
The following command shows the bounded build/reference payload; it does not supply those production protections:

```sh
bash scripts/run_test_cycle.sh --spark-command bash -c '
  cargo build --release --locked --manifest-path experiments/deepseek-routing/Cargo.toml &&
  python3 benchmarks/deepseek-routing/reference.py \
    experiments/deepseek-routing/target/release/spark-deepseek-routing \
    routing-result.json
'
```

CUDA 13 is expected at `/usr/local/cuda`.
The standalone Cargo workspace and lockfile keep this fixture outside the production provider build.
Use a unique result path and retain failed receipts.
Do not run this unguarded beside production.

## Interpreting results

Kernel timings use CUDA events over 1,000 launches after 20 warmups.
Batch rows do not represent concurrent HTTP clients.
Measurements include kernel/launch scheduling effects and are diagnostic, not a protected end-to-end ABBA score.
No inference tokens/sec, quality, context or model-capacity claim follows from this operator result.

Still missing: BF16 clamped expert activation, native FP4/FP8 matrix operations, shared experts, compressed attention,
Hyper-Connections, draft verification, checkpoint loading and actual distributed model execution.
Two-rank expert sharding must reduce routed outputs before adding the shared expert once.
Keep the independent precision and failure-cleanup gates before testing the shared production fabric.
