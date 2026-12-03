# Native resident V4 execution on two Sparks

The trained runtime keeps the exact checkpoint's packed FP4, FP8 and BF16 bytes in CUDA-managed allocations.
On GB10 these allocations are accessible from both CPU and GPU. Native projection wrappers borrow these bytes.
They do not retain a second CPU weight copy or allocate a second GPU weight copy.
Small converted parameters and per-operation scratch remain temporary; persistent scratch and fused execution remain future work.

The two-rank whole-layer partition assigns blocks0..21 and embeddings to rank0; blocks22..42 and output head belong to rank1.
Both ranks preload concurrently. Metadata audits and shape validation precede payload allocation.
The loader checks explicit memory budgets and reserves before loading and between tensors.
A failed transfer drops every allocation loaded by that attempt. Ready native tensors form an immutable snapshot.

Two exact CUDA projection paths eliminate per-token CPU conversion: native BF16 to FP32 linear and FP8 to BF16 linear.
Each preserves the scalar reference's product, accumulation and rounding order.
Compressor and indexer projections read typed weights directly. They avoid constructing large JSON weight arrays.
The reduced reference fixtures remain independent and unchanged.

`generate-resident ROOT HOST PEER_BINARY` qualifies a bounded complete generation.
`serve-linked-tokens ROOT HOST PEER_BINARY` keeps the weights loaded for multiple newline-delimited token requests.
Each request advances a sequence identifier and resets every attention/compressor/indexer cache on both ranks.
Duplicate, skipped, stale or malformed reset frames fail closed.
The worker lifetime, frame sizes and systemd memory/process budgets remain bounded.

These commands are qualification primitives, not an OpenAI HTTP server or a production replacement.
The current request guard permits1..8 prompt tokens and1..4 generated tokens.
The attention implementation separately guards512 positions; this is not a qualified512-token serving claim.
Context, tokenizer/chat templates, streaming/tools, cancellation, mixed load and public API integration remain release gates.
SSH stdio is a correctness transport; NCCL/tensor parallelism and more than two nodes remain unqualified.
