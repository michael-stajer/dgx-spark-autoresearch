# Trained DeepSeek V4 Flash runtime proof

This crate reads the exact 43-layer V4 Flash checkpoint and executes native
Rust/CUDA operators with trained weights. It is a development runtime, not an
HTTP backend or a production replacement.

## Implemented

- Complete backbone schema: 67,612 tensors, 156,015,698,140 native payload bytes.
  The 4,705 auxiliary MTP/DSpark tensors are catalogued separately and are not executed.
- Bounded native-byte reads/streams, file identity/change checks, matrix rows and
  SHA256 diagnostics. Routed `I8` weights mean packed FP4; hash tables are `I64`.
- Exact shape/precision/config validation for all 43 layers, including ratio0
  attention at layers0/1, ratio4/128 compression and the first three hash routers.
- Full-width HC, trained routing, six selected packed-FP4 experts, the FP8 shared
  expert, ordered FP32 expert accumulation and the complete HC/FFN branch.
- Full64-head query/KV attention, eight grouped output projections, whole output
  projection, native positional encoding, serial compressor/indexer cache updates.
- A disk-streamed greedy generation proof carrying four HC streams through all43
  trained blocks, trained final HC/norm and the complete vocabulary head.
- A contiguous pipeline *placement planner*, including explicit BF16 reference
  caches, FP32 compressor state and caller-specified scratch/runtime reserve.
  A placement plan is not measured memory residency.
- Experimental whole-layer two-host execution: layers0..21 locally and22..42
  in a persistent SSH-stdio worker, preserving operation order. Both stages
  still stream weights from disk. This is not tensor parallelism or NCCL.

## Build and use

From the fork root, with Rust stable:

```sh
cargo test --locked --manifest-path experiments/deepseek-runtime/Cargo.toml
cargo build --release --locked --manifest-path experiments/deepseek-runtime/Cargo.toml
```

CPU metadata/read diagnostics accept an explicit local checkpoint directory:

```sh
spark-v4-runtime audit ROOT 2 135168 4 8589934592
spark-v4-runtime digest ROOT layers.0.ffn.gate.tid2eid
```

The CUDA feature requires CUDA13 and one GB10 (`sm_121`). It reuses this fork's
qualified correctness kernels; it does not invoke Python or vLLM for inference.

```sh
cargo build --release --locked --features cuda --manifest-path experiments/deepseek-runtime/Cargo.toml
printf '%s' '{"prompt_tokens":[0],"steps":1}' | spark-v4-runtime generate ROOT
```

Run tests/trials through `scripts/run_test_cycle.sh --spark-command ...`, at most
300 seconds per cycle. Check current physical unified-memory headroom first.
`hc-step ROOT LAYER attn|ffn`, `moe-step ROOT LAYER`, `ffn-step ROOT LAYER` and
`attention-step ROOT LAYER` are local diagnostic stdin/stdout protocols. They
consume synthetic activations and emit model intermediates. Do not expose them
as an external API. `hc ROOT LAYER BRANCH` exports checkpoint parameters locally;
keep those bytes private.

## Limits and next work

The generation proof accepts one sequence,1..8 prompt tokens and1..4 generated
tokens, greedy only. Its initial attention path has an explicit512-position
qualification cap and reuses bounded compressor/indexer diagnostics. This does
not establish512-token end-to-end qualification or native-context support.
It reads selected weights from disk on each layer/step and uses scalar kernels
with temporary CUDA allocations/copies. Very slow first-token latency is expected.

No persistent weight residency, tokenizer/chat
rendering, HTTP serving, streaming, tools, Responses or production cutover is
implemented here. Full model quality, long contexts, mixed traffic and concurrency
remain unqualified. Single-Spark disk streaming is a correctness path; the next
production implementation must retain weights across multiple Sparks without
retaining duplicate host/device weight copies in unified memory.

CPU budget examples reserve8GiB per rank in addition to weights and reference
caches. Actual scratch/residency/OS capacity must be measured. The planner excludes
DSpark weights because this proof uses target-only greedy inference. Restoring
speculation needs a separately accounted, qualified execution path.

The independent Python/C++ references require the sibling `deepseek-experts`
reference directory and a private checkpoint. Prepare expectations before GPU
trials. Publish sanitized counts, hashes and limitations; never weights, prepared
activations, full logits, production configuration or client traffic.

## Experimental linked proof

Install the same compiled binary at an absolute path on the second GB10 and
make the same checkpoint available at `ROOT` on both hosts. The worker uses
noninteractive SSH and user systemd, with a235s command timeout/240s unit cap,
2 CPU quota and6GiB memory ceiling. Keep both nodes inside an outer guarded
cycle; the worker timeout does not replace capacity, health or output checks.

```sh
printf '%s' '{"prompt_tokens":[0],"steps":1}' | \
  spark-v4-runtime generate-linked ROOT PEER_HOST ABSOLUTE_PEER_BINARY
```

The `stage ROOT START END` protocol accepts newline-delimited state only. It
rejects invalid shapes, tokens, positions, head ownership and oversized/truncated
requests. It carries cache state for one sequence; it has no request scheduler
or shared serving cache. Formal protocol specification and wider distributed
failure/context/quality tests remain required. Treat this as development code,
not a drop-in backend or a speed optimization.
