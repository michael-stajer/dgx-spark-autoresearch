# Research handoff: stopped by owner

Research and scheduled agent runs were explicitly stopped on 2026-12-03. Do not resume automatically.

This branch preserves the last full-model tested candidate: parallel HC with preserved per-dot accumulation order, HC parameter reuse, batched output head, native CUDA format conversions, preload-time immutable weight validation and bounded experimental HTTP serving. Full 43-layer resident pipeline at rows 1/4/8 passed 6,722,560 bit comparisons for 52 tokens. Short warm intervals are in the receipts; these are not sustained throughput or vLLM parity. Chat rendering passed 11 reference cases. HTTP proof did not complete qualification before shutdown; tools, Responses, quality and gateway cutover are unqualified. vLLM rollback remains production.

A separate research/gb10-v4-arena-handoff-20261203 branch preserves the shared-allocation candidate. Its CPU/CUDA unit checks ran, but full-model GPU parity is pending. Do not treat it as a winner. Private machine-specific runners and raw receipts remain on the experiment hosts; no credentials, model weights or private transcripts are published.
