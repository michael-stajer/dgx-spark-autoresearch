# Spark port and release gates

## Goal and present status

Develop a complete Rust/CUDA inference backend for GB10 DGX Sparks, optimized for four and eight concurrent requests.
The intended public release should run on a single Spark or distribute a compatible model across multiple Sparks.
A drop-in claim requires model, API, quality, capacity and operational evidence on the released configuration.

This fork contains the upstream GB300 implementation and a separate native GB10 Qwen3-0.6B generative provider.
See [provider qualification](spark-qwen.md) and [synthetic receipts](../benchmarks/spark-qwen/README.md).
The GB10 DeepSeek loader/kernel port and distributed model execution remain unimplemented.
The upstream provider is DeepSeek-V4.1-Flash-1017. Other DeepSeek versions require architecture-specific validation.

## Preserved comparison

Earlier work used Qwen3-0.6B, FP16, identical 128-output-token workloads, and the same Spark.
These historical aggregate rates come from a separate Rust/Candle implementation, not this fork:

| Concurrent requests | vLLM with CUDA graphs | Historical Rust/Candle |
| --- | ---: | ---: |
| 4 | 638.1 tokens/sec | 195.6 tokens/sec |
| 8 | 1,209.7 tokens/sec | 320.2 tokens/sec |

All requests completed in the qualified matched matrices. These were short shared-hardware trials.
The original private repository retains source, lockfile, evaluator and raw synthetic receipts.
The incumbent production engine and existing Rust canary remain separate from this repository migration.
Do not reuse those Rust numbers as this fork's baseline or reinstall temporary vLLM merely to recreate saved evidence.
A materially different environment or workload requires a newly matched baseline.

## Implementation sequence

1. **GB10 build and device qualification (Qwen path implemented).** Audit `.cargo/config.toml`, CUDA build scripts, device guards and kernel instructions.
   The original build targets Neoverse-V2 and SM103a, including hardware-specific CUDA code.
   Implement GB10 paths and validate individual operators against independent numerical references.
   Budget weights, caches, scratch, runtime and safety headroom from unified physical RAM.
2. **Small generative provider (native Qwen implemented).** Add Qwen3-0.6B using reusable upstream serving and execution infrastructure where suitable.
   The inherited Qwen embedding sidecar is not a Qwen generative provider.
   Match the saved checkpoint, FP16 semantics, tokenizer and workload before making comparative claims.
   Preserve evaluator isolation and numerical reference checks from earlier work.
3. **Protected benchmark and supervised pilot.** Establish this fork's measured c4/c8 baseline.
   Profile prefill, decode, allocations, launches and batch occupancy before choosing optimizations.
   Hold evaluator, reference fixtures and production guard outside candidate-edit scope.
   Record source revision, build, completed output counts, latency, memory and production interference.
   Cap cycles at five minutes; retain stable artifacts and repeat apparent winners.
4. **Tiny DeepSeek architecture fixture.** Verify the exact intended production architecture and native precision independently.
   Exercise routing, attention, cache semantics, tokenization, tool handling and draft/verification where applicable.
   Qwen speed does not validate DeepSeek operators. A fixture must have reference tensors and outputs.
5. **Distributed execution.** Define rank discovery, checkpoint sharding and a measured communication backend across two Sparks.
   Verify shards and collectives, then compare distributed outputs against the reference.
   Test cancellation, rank loss, timeout cleanup, simultaneous prefill/decode and restart behavior.
   Extend protocol specifications for new distributed state machines.
   Qualify more than two nodes on actual hardware before advertising that topology.
6. **Bounded autoresearch and release.** Start unattended loops only after supervised correctness, interference and rollback gates pass.
   Qualify the exact full checkpoint on separate capacity or an authorized controlled swap.
   Preserve public API chat, streaming, tools, Responses, background polling and tool continuation through the gateway.
   Publish sustained-load, latency, quality, supported context/concurrency and hardware receipts before claiming a replacement.

## Multi-Spark acceptance

Distributed model execution must share computation and weights across ranks; an HTTP router over replicas is a separate mode.
Measure communication cost and end-to-end throughput, not just collective bandwidth or single-node kernel time.
Two-node success establishes only the measured two-node configuration.
Larger clusters require separate memory, quality, throughput and failure-recovery qualification.

## Reproducibility and release contents

Ship pinned dependencies, model/setup instructions, hardware checks, an installation path, benchmark commands and rollback instructions.
Keep optimized defaults in tested code; separate necessary topology settings from optional tuning.
Run CPU/protocol checks and GPU numerical checks before end-to-end performance gates.
Record unavailable stages as unmeasured with reasons. Mock servers and CPU tests do not establish GPU readiness.
Retain upstream provenance and distinguish upstream GB300 results from Spark receipts.
Resolve the missing upstream license before distributing inherited binaries or assigning reuse terms.
