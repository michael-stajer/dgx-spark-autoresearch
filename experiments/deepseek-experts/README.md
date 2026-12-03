# GB10 DeepSeek V4 correctness fixtures

This standalone Rust/CUDA fixture advances the V4 Spark port after the routing fixture.
It covers native arithmetic, reduced layers and one-block synthetic generation using the installed V4 reference.
The private real-expert test reads one checkpoint expert. It never loads the production model.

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
Rows are bounded to 1–8. Synthetic expert widths are multiples of128 through512.
One additional shape qualifies a real checkpoint expert: one row, width4096 and hidden width2048.
Quantized projection tests accept bounded finite scale ranges; this is not a general checkpoint loader.
Invalid shapes, NaN FP8 codes and unsupported scale ranges fail closed.

See the sanitized qualification and production closeout in `../../benchmarks/spark-deepseek-experts/`.
Projection, quantization and complete-expert fixtures require exact outputs.
Activation permits one BF16 relative ULP; the recorded run had zero differences.

Full production-model quality, API parity and distributed performance remain release gates.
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

The later sections add HC, attention and tiny generation. Full checkpoint loading remains absent.
This fixture establishes expert-parallel arithmetic on two actual GPUs, not distributed transformer inference.
No performance claim or production deployment follows from these correctness tests.

## HC, attention and tiny generation

The reduced path now composes the following native Rust/CUDA operations:

- Four-stream Hyper-Connections,20 Sinkhorn iterations, RMSNorm, gate routing and the complete FFN branch.
- Sparse attention with a learned denominator-only sink and BF16 probabilities before the value product.
- Reduced uncompressed attention: FP8 projections, BF16 query normalization, RoPE and64-value KV quantization.
- KV cache updates, inverse RoPE and BF16/FP8 output projections.
- One reduced block, embeddings, HC output head, final normalization, FP32 vocabulary logits and greedy generation.

The generator uses synthetic weights, a16-token vocabulary, width128 and one attention head of width128.
Its first layer uses hash routing and no compression, following the installed V4 first-layer path.
Each allowed token selects six experts from a sparse bank in the full0..255 expert namespace.
These random weights have no language ability. There is no tokenizer, trained small checkpoint or HTTP server.
Production V4's multi-head projections, full compression/indexer integration, full checkpoint loading and DSpark remain unqualified.

Modes7–11 select HC, complete FFN, sparse attention, reduced attention layer and tiny generation, respectively.
The attention core separately tests64 heads and head width512; the assembled reduced layer uses one128-wide head.
Generation accepts one initial token per batch row and returns up to four new tokens, logits and cache state.
Batch rows are not concurrent HTTP requests and do not establish serving throughput.

```sh
python3 hc_reference.py target/release/spark-deepseek-experts hc.json
python3 attention_reference.py target/release/spark-deepseek-experts attention.json
python3 layer_reference.py target/release/spark-deepseek-experts layer.json
python3 real_expert_reference.py target/release/spark-deepseek-experts /read-only/checkpoint real.json
python3 tiny_reference.py --prepare /protected/tiny-prepared.json
chmod 444 /protected/tiny-prepared.json
python3 tiny_reference.py --evaluate target/release/spark-deepseek-experts tiny.json /protected/tiny-prepared.json
python3 tiny_reference.py --evaluate target/release/spark-deepseek-experts linked.json /protected/tiny-prepared.json \
  worker-host /absolute/path/to/identical/worker-binary
```

Freeze reference source, prepared data and candidate source hashes outside candidate-edit scope before GPU trials.
Preparation runs on a CPU. Evaluation checks every generated token, all FP32 logits and the complete BF16 cache.
Keep these checks inside the external idle-queue, health, memory, deadline and fingerprint guard.
Production work arriving during a trial aborts that trial; completed component receipts retain their own binary hashes.
Split qualification into short cycles instead of weakening the production guard.

The native Rust coordinator supports an explicit trusted worker configuration in the fixture input.
It partitions global expert IDs0..127 and128..255 across two GPUs during each FFN evaluation.
The worker receives only its weights. FP32 partials return through bounded SSH and reduce before adding the shared expert.
Both ranks run independently; each remote process has a10-second service limit and the existing resource limits.
Requests stay below2MiB; four generated tokens permit at most four remote requests per generation.
Invalid workers return an error with no partial generation response.
This transient SSH transport establishes correctness; it is not a production collective or an efficient serving backend.

The HC baseline uses double-precision exponentials followed by FP32 rounding to resolve an observed BF16 boundary mismatch.
This is an inspectable correctness choice, not a performance optimization.
The scalar projections, frequent allocations and host transfers also prioritize semantics over speed.
No new token-throughput improvement is claimed.

## Learned compression and indexer arithmetic

Modes12/13 implement projected/full learned KV compression. They cover ratio4 overlapping windows and ratio128 non-overlapping windows.
Decode accepts one token and explicit FP32 state; prefill accepts a bounded chunk from position0.
The reference compares prefill with incremental decoding, including incomplete windows and consecutive compression boundaries.
The attention compressor performs FP32 learned pooling, BF16 RMSNorm, RoPE and native64-value FP8 KV simulation.
The indexer compressor instead applies a128-wide Hadamard rotation and native32-value FP4 simulation.
These are checkpoint-native operations, not additional lossy compression for speed.

Mode14 tests Hadamard rotation and FP4 simulation. Mode15 adds index scores and causal top-k selection.
Queries enter after their learned projection and RoPE; keys enter after indexer compression and quantization.
Head weights enter already scaled and rounded to BF16. Score products preserve the reference's BF16 boundaries.
The score fixture tests up to64 heads, but does not implement learned query/weight projections or distributed score reduction.
Ties select ascending IDs. Installed-framework tie parity and real indexer parity remain unqualified.

Mode10 optionally composes a learned ratio128 compressor with the reduced complete attention layer.
It tests rows1/4/8, window rollover, and compression boundaries at positions127 and255.
Its returned sliding cache uses chronological order, rather than the production reference's circular physical layout.
The sparse index order preserves chronological attention. Cache conversion is required before mixing these representations.
The assembled layer has one128-wide attention head and stepwise input. The extension below also supports reduced ratio4 assembly.
The one-block generator remains uncompressed; these new attention fixtures do not establish full-model generation or serving.

The bounded Rust safetensors reader loads four tensors for a real compressor, preserving BF16/F32 values.
It checks architecture, shape, dtype, byte ranges, file boundaries, size caps, finite values and resolved shard paths.
It does not map entire shards or load the full checkpoint. Seven CPU tests cover valid decoding and malformed files.
One real4096→1024 compressor projection and first pooled token match the independent private checkpoint oracle.
Inputs and previous state are synthetic. Weights and raw real-weight outputs stay private.

```sh
cargo test --release --offline
python3 compressor_reference.py --prepare /protected/compressor.json
python3 compressor_reference.py --evaluate target/release/spark-deepseek-experts receipt.json /protected/compressor.json
python3 compressed_layer_reference.py --prepare /protected/layer.json
python3 compressed_layer_reference.py --evaluate target/release/spark-deepseek-experts layer-receipt.json /protected/layer.json
python3 indexer_reference.py --prepare /protected/indexer.json
python3 indexer_reference.py --evaluate target/release/spark-deepseek-experts indexer-receipt.json /protected/indexer.json
python3 real_compressor_reference.py --prepare /read-only/checkpoint /private/real.json
python3 real_compressor_reference.py --evaluate target/release/spark-deepseek-experts /read-only/checkpoint /private/real.json real-receipt.json
```

Run evaluation through the same external production guards and300-second wrapper described above.
Freeze all imported reference files as well as prepared arrays. Publish only summary receipts.
Current scalar kernels, allocations and host state transfers establish correctness, not an efficient production engine.
Production-sized multi-head/grouped attention, circular cache conversion, YaRN/full-context parity, full checkpoint loading and DSpark remain open.

## Learned indexer and ratio4 composition

Mode16 runs the learned indexer. It takes normalized queries (`qr`), input states,
FP8 query weights with E8M0 block scales, BF16 head weights and supplied RoPE frequencies.
It returns projected queries, rotated/FP4 queries, projected/scaled weights, scores and IDs.
The fixture supports1..64 heads, query ranks128..1024 and input widths128..4096, in multiples of128.
An empty compressed cache returns an empty selection.

Mode10 now supports ratio4 attention with a separate rotated indexer compressor.
It updates both compression states and chronological caches before selecting compressed entries.
The independent reference tests window rollover, compression boundaries and nine consecutive token steps.
Attention remains reduced: width128, one128-wide attention head, supplied frequencies and synthetic weights.
The indexer can have several heads. This fixture does not enable compressed generation in the tiny generator.

Use `--indexer-checkpoint ROOT LAYER` with mode16 to load only the three learned indexer tensors.
The bounded reader validates architecture, shape, dtype, paths, byte counts and finite code bounds.
It reads FP8 weight/scale bytes directly without converting them into integer weights.
The real layer2 test uses all64 indexer heads, rank1024 and input width4096.
Inputs and prior keys remain synthetic; this does not establish language quality or full checkpoint compatibility.

Run independent CPU preparation before acquiring guarded GPU trial time:

```sh
python3 learned_indexer_reference.py --prepare learned-prepared.json
python3 ratio4_reference.py --prepare ratio4-prepared.json
python3 real_indexer_reference.py --prepare CHECKPOINT real-prepared.json
python3 learned_indexer_reference.py --evaluate BINARY learned-result.json learned-prepared.json
python3 ratio4_reference.py --evaluate BINARY ratio4-result.json ratio4-prepared.json
python3 real_indexer_reference.py --evaluate BINARY CHECKPOINT real-prepared.json real-result.json
```

### Framework tie behavior remains a qualification gap

The installed PyTorch2.11.0+cu130 CUDA build matches all368 tested BF16 scoring values.
It matches all36 tested rows without score ties.
Eight zero-query/zero-weight rows select different equal-score IDs from the fixture's ascending-ID tie policy.
Selected score multisets match, but different cache IDs can change attention outputs.
The diagnostic uses prepared quantized queries. It does not qualify installed FP8 projection or Hadamard kernels.
Reconcile tied-ID behavior or quantify its full-model effect before production qualification.
Do not describe the fixture as an exact replacement for the installed indexer.

Distributed indexer work must preserve the global head-count scale and reduce scores before top-k.
The local fixture does not qualify distributed indexer execution or reduction rounding.


## Circular decode and production-sized sparse selection

Mode17 updates a fixed128-token circular window and attends to that window plus completed compressed entries.
Inputs are post-projection queries, current quantized KV, prior physical window storage, completed compressed KV and selected IDs.
The fixture keeps window indices in chronological order, with unwritten slots masked by-1.
Compressed entries begin at physical offset128, including during early decode.
Ratio4 accepts up to512 selected compressed IDs per row. Ratio128 attends to every supplied compressed entry.
Query projection, compression, grouped output projection and HTTP serving remain outside this mode.
The reduced mode10 layer and tiny generator still use their prior chronological cache representation.
Mode17 does not automatically convert those callers or enable full-model generation.

The sparse core now accepts up to4096 cache/selection entries.
Mode17 limits completed compressed entries to3968 and bounds cache work separately.
These explicit fixture limits do not establish a production context limit.
A position-only uncompressed test at1,048,575 verifies modulo indexing, not full-model long-context quality.

41 new cases compare4,832,497 outputs, cache values and IDs exactly against frozen independent CPU expectations.
Six cases use64 heads of512 features with128 window entries plus512 compressed entries, at rows1/4/8.
Other cases cover window rollover, compression boundaries, masked/duplicate selections and sink/zero-query behavior.
Eleven CPU tests and64 prior attention, ratio4 and local-generation regression cases pass.
Use the independent C++ oracle only to prepare reference data before shared GPU trial time:

```sh
c++ -O2 -ffp-contract=off -std=c++17 attention_oracle.cpp -o /protected/attention-oracle
python3 circular_reference.py --prepare /protected/circular /protected/attention-oracle
python3 circular_reference.py --evaluate BINARY receipt.json /protected/circular 30:32
```

Freeze the C++ source, compiler-built oracle, Python imports and prepared manifest/data outside candidate edits.
Evaluate separate bounded slices through the protected production guards and300-second wrapper.
Rows are arithmetic batch rows; this is not an HTTP concurrency or inference-throughput benchmark.

### Checkpoint framework comparison remains incomplete

The unmodified checkpoint TileLang kernel cannot launch64 heads of512 features on the tested GB10.
Its requested141,312-byte dynamic shared-memory allocation fails.
The diagnostic can run independent16-head groups using the same unmodified checkpoint source.
This split matches the two reduced cases exactly, but59 of852,480 BF16 values differ across the complete eight-case comparison.
Maximum absolute error is0.000244140625. These differences remain qualification gaps; no tolerance was relaxed.
The diagnostic does not identify or qualify the production vLLM attention backend.
Neither scalar-oracle agreement nor reference-kernel head splitting establishes full-model quality, full context or speed.

`framework_attention_probe.py` reproduces the unsplit diagnostic.
`framework_attention_probe_split.py` runs the independent16-head groups.
Provide a read-only checkpoint kernel path and the protected prepared directory.
The installed image requires an executable temporary directory for TileLang's compiled shared libraries.
Keep the original checkpoint and production containers unchanged.


## Learned multi-head circular decode and grouped output

Mode18 composes FP8 low-rank query projections, learned RMSNorm, per-head normalization,
RoPE, learned KV projection/normalization, non-RoPE FP8 QAT, circular window attention,
inverse RoPE and grouped output projections. It supports single-step uncompressed decode.
RoPE frequencies are supplied. Hidden/query/output ranks are bounded multiples of128.
Head dimensions are128 or512, with1..64 heads divided into1..8 output groups.
The fixture remains allocation-heavy and transfers intermediate arrays through host memory.
It is not an efficient serving engine, a trained language model or a throughput result.
Mode18 requires ratio0; mode20 below adds learned compressed integration.

Mode19 tests inverse RoPE and the grouped BF16/FP8 output path separately.
The installed checkpoint stores `wo_a` as FP8; the checkpoint reference dequantizes it to BF16.
`--output-group-checkpoint ROOT LAYER GROUP` reads one real group and its matching output columns.
The bounded reader validates whole-tensor metadata, then reads only selected rows/columns.
Every selected region retains the16MiB cap. Paths, offsets, dtypes and architecture checks remain enforced.
The result is a local group partial with BF16 rounding. It is not a tensor-parallel all-reduce.
Summing independently rounded groups does not establish equivalence to a complete rank projection.

Validation includes21 synthetic cases/3,432,832 exact values and two real layer0 groups/18,432 exact values.
The learned path covers rows1/4/8 and circular rollover; six cases use eight heads of512 features.
Output-only tests use64 heads of512 features/eight groups with reduced output ranks and hidden size.
They do not exercise complete production geometry. The real cases use groups0 and7, each with
8x512 attention inputs, rank1024 and4096 output features. Their attended inputs and frequencies are synthetic.
All13 CPU loader/cache tests and64 attention/cache/local-generation regressions pass.
Six deliberate weight/group-layout mutations change independently prepared outputs.
The C++ projection oracle agrees with existing scalar Python FP8/BF16 references in small cross-checks.
Keep CPU preparation outside GPU trial locks and freeze all imports, oracle binaries and data.

```sh
c++ -O2 -ffp-contract=off -std=c++17 projection_oracle.cpp -o /protected/projection-oracle
python3 projections_reference.py --prepare /protected/projections /protected/projection-oracle /protected/attention-oracle
python3 projections_reference.py --evaluate BINARY receipt.json /protected/projections 12:14
python3 real_output_reference.py --prepare CHECKPOINT /protected/real.json /protected/projection-oracle
python3 real_output_reference.py --evaluate BINARY CHECKPOINT /protected/real.json receipt.json
```

### First-call framework discrepancy remains unresolved

The installed checkpoint's unmodified TileLang FP8 GEMM returns different outputs on its first call
in a fresh diagnostic process. Repeated and isolated calls on identical inputs match the independent reference exactly.
Explicit synchronization does not remove the first-call failure. Reversing group order moves it to the other group.
BF16 de-rotation/grouped projection and activation quantization codes/scales match exactly.
The root cause is unknown. Preserve initial, synchronized and reverse-order receipts; exact cold-call parity is unqualified.
No tolerance was relaxed and this diagnostic does not establish a production vLLM defect.
The earlier sparse-attention rounding and tied-indexer-ID gaps remain open.
Full checkpoint inference, native positional frequencies, distributed reduction,
API/research quality and matched performance still need qualification before a production switch.

## Learned compressed circular decode (modes20/21)

Mode20 joins the learned multihead projections from mode18 with both learned compressors,
the global-head-count indexer, the physical128-token circular cache and grouped output.
It accepts ratio0/4/128. Mode18 retains its ratio0 contract.
Compressed mode20 accepts positions0..511, attention dimensions128/512 and rows1/4/8.
Those limits bound correctness work; they are not supported production context limits.
Ratio4 updates the attention and indexer compressors, appends each completed compressed entry,
then selects visible entries before attention. Compressor RoPE frequencies are supplied separately
from query frequencies. All indexer heads are local to the coordinator; no distributed score reduction occurs.
The current ascending-ID tie policy and framework arithmetic gaps remain unresolved.

Mode21 runs four or fewer greedy steps through a synthetic one-block V4 model.
It includes token embeddings, Hyper-Connections, compressed circular attention, routed/shared experts,
final normalization and vocabulary logits. Tests carry states through positions126..129.
It accepts a supplied state and per-step frequency tables. This is a continuation fixture;
its prehistory is synthetic. It does not qualify prompt prefill or native positional encoding.
The existing bounded SSH worker can compute expert partitions on a second GB10.
Attention stays on the coordinator. This is genuine two-GPU expert computation, not attention tensor parallelism.
All host allocations/transfers remain correctness scaffolding and are not performance recommendations.

`--compressed-attention-checkpoint ROOT LAYER GROUP` loads all learned weights for one local output group,
plus the real KV compressor and (for ratio4) all64 indexer heads and their compressor.
It preserves global indexer scaling while omitting the other attention groups.
The loader validates architecture, shape, dtype, offsets and bounded regions before reading tensor data.
Loaded weights override request values; runtime compressor state and frequency arrays remain supplied.
Each region retains the16MiB read cap. The output is a BF16-rounded local group partial.
It cannot establish complete layer or distributed projection equivalence.

Portable references prepare frozen CPU expectations before GPU tests:

```sh
python3 compressed_decode_reference.py --prepare DATA PROJECTION_ORACLE ATTENTION_ORACLE
python3 compressed_decode_reference.py --evaluate BINARY receipt.json DATA 0:7
python3 compressed_tiny_reference.py --prepare DATA PROJECTION_ORACLE ATTENTION_ORACLE
python3 compressed_tiny_reference.py --evaluate BINARY receipt.json DATA 0:2
python3 real_compressed_decode_reference.py --prepare CHECKPOINT DATA PROJECTION_ORACLE ATTENTION_ORACLE
python3 real_compressed_decode_reference.py --evaluate BINARY CHECKPOINT DATA receipt.json 0:1
```

Pass the existing host/binary arguments to the tiny evaluator for linked expert trials.
Run evaluation/build phases through the protected300-second controller on shared production hardware.
Keep weights, prepared arrays and private topology out of the public repository.
No full DeepSeek model, quality, HTTP serving or new throughput result follows from these fixtures.


### Native V4 position encoding

Mode21 accepts `"native_frequencies": true` in place of the top-level `frequencies` array.
The Rust CPU module constructs query and completed-compression-group rotations internally.
It preserves the V4 configuration:64 rotary features, theta10000 for window-only layers,
and theta160000 with YaRN factor16/original65536/beta32/1 for compressed layers.
A compressed key uses the first position of its completed group, including ratio4 overlap.
Requests with both native mode and supplied top-level step frequencies are rejected.
The previous supplied-frequency path remains available for independent regression checks.
This removes supplied positions from synthetic tiny generation; its initial cache history remains synthetic.

Mode22 returns CPU-only `query` and `compressed` frequency arrays for a `position` and `ratio`.
It accepts positions0..1048575 and ratios0/4/128. It never initializes CUDA or loads weights.
Those arithmetic bounds do not extend the existing tiny model's four-step/position508 continuation cap.
Full-context serving, prompt prefill and native positions in standalone mode18/20 remain unqualified.

`position_reference.py --framework CHECKPOINT_MODEL_PY PREPARED_JSON` freezes checkpoint CPU outputs.
It substitutes only a sparse position vector to avoid allocating a million-token table on production.
`position_reference.py --evaluate BINARY PREPARED_JSON RECEIPT_JSON` compares exact FP32 values and rejects invalid inputs.
`position_mutations.py POSITION_RS PREPARED_JSON RECEIPT_JSON` catches four deliberate arithmetic/scheduling errors.
`native_generation_reference.py` prepares independent logits/cache expectations from that checkpoint frequency oracle.
Use the protected controller for local and linked GPU evaluation, as for the supplied-frequency generator.
These checks qualify sampled CPU framework arithmetic and synthetic generation, not the full trained model or GPU framework parity.

## Serial prompt prefill (mode23)

Mode23 consumes `prompt_tokens`, an equal-length batch of token-ID arrays.
It initializes an empty sliding-window cache, compressor state and indexer state.
Each prompt token updates attention and runs the routed/shared expert block.
The final prompt token starts greedy generation through mode21.
`steps` counts generated tokens, including the prediction from that final prompt token.
Discarded predictions from earlier prompt positions never replace prompt tokens.

This correctness path uses synthetic one-block weights, width128 and vocab16.
It accepts1..8 sequences,1..8 prompt tokens per sequence and1..4 generated tokens.
It generates native position frequencies internally and supports compression ratios4/128.
It rejects caller-supplied cache, position, initial-token and frequency fields.
`prefill_logits` and `prefill_trace` contain the prompt positions before the final token.
The normal generation trace starts at the final prompt position.

The optional expert worker executes actual expert arithmetic on another GB10 host.
Attention stays on the coordinator. This is not distributed attention or trained full-model serving.
Serial prompt ingestion is a correctness starting point, not efficient chunked prefill.
Independent oracle: `prefill_reference.py`; mutation controls: `prefill_mutations.py`.
