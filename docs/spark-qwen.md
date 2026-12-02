# Native GB10 Qwen qualification provider

`spark-qwen` runs Qwen3-0.6B generation through Rust orchestration, native SM121 CUDA and cuBLAS.
It adapts the upstream Qwen embedding provider's kernels for FP16 generation and per-request key/value caches.
It has no Candle, PyTorch, Python, remote-inference or CPU-inference fallback.
Python scripts perform evaluation only.

This is a single-Spark qualification provider, not the DeepSeek production backend.
The inherited GB300 DeepSeek engine remains separate and retains its hardware guards.
DeepSeek model support and distributed execution remain unimplemented on GB10.

## Checkpoint and memory

Use `Qwen/Qwen3-0.6B` revision `c1899de289a04d12100db370d81485cdf75e47ca`.
Link its directory at `models/qwen3-0.6b`; keep model files outside the checkout.
The loader requires a symlink, exact architecture metadata and the frozen weight SHA-256.
It converts the checkpoint's BF16 weights to FP16, matching the historical FP16 comparison.
Keep this deliberate small-model comparison separate from native-precision DeepSeek qualification.

Weights occupy 1,192,099,840 GPU bytes. The FP16 KV allocation occupies 587,202,560 bytes.
The host also retains a 311,164,928-byte embedding table for input gathers.
Scratch, CUDA/cuBLAS overhead, file cache and safety headroom use additional shared RAM.
GB10 CPU and GPU share physical RAM; those are not additive capacity tiers.

The loader requires at least 15 GiB `MemAvailable` before allocation.
Each generation checks a 12 GiB available-RAM floor.
These checks cannot reserve resources against other processes.
Use an independent production guard during trials; stop only the experiment on interference.
Keep the evaluator, guard and stable artifacts outside the candidate's editable directory.

The checkpoint has 40,960 native positions.
The current serving limit is 512 prompt tokens plus 128 generated tokens, with explicit rejection beyond those limits.
The cache reserves 640 positions per row for eight rows.
This is a bounded test limit, not validation of the model's full context.

## Build and checks

Use ARM64 Linux, Rust 1.100.x, CUDA 13 and one visible SM12.1 GB10.
The provider rejects other compute capabilities, multiple visible GPUs and inherited `CUDA_DEVICE_MODALITY`.
It preserves `CUDA_VISIBLE_DEVICES`; it does not choose an arbitrary GPU or change device state.

Set `LD_LIBRARY_PATH=/usr/local/cuda/lib64` for the linked CUDA runtime.
Run commands from the repository root:

```sh
mkdir -p models
ln -s /absolute/path/to/checkpoint models/qwen3-0.6b
./scripts/run_test_cycle.sh --spark-command cargo build --release -p spark-qwen --locked -j 2
./scripts/run_test_cycle.sh --spark-command cargo test --release -p spark-qwen --locked -j 2 -- --test-threads=1
./scripts/run_test_cycle.sh --spark-command bash scripts/verify_specs.sh
```

Install `everystate` 0.4.6 separately for the protocol checks, and add it to `PATH`.
The checked lockfile pins the workspace dependency resolution.
Use a resource-limited service on shared hardware: two CPU cores, 4 GiB host memory, no swap, low priority.
Every test/benchmark invocation goes through the cycle runner, with at most 300 seconds.

Kernel checks cover GEMM, RMSNorm, SwiGLU, residual addition, Q/K normalization, RoPE, cached causal GQA and row isolation.
Scalar CPU references exercise batches 1, 4 and 8, including several cache positions.
The admission model checks finite-state capacity and eventual release; intentional mutations must fail.
A live Rust semaphore trace conforms to that model.
These scoped checks do not prove numerical correctness for every input or qualify the full production architecture.

## Interfaces and benchmark

The default command reads one JSON object per line and returns one JSON object per line:

```sh
./scripts/run_test_cycle.sh --spark-command ./target/release/spark-qwen
```

Example input:

```json
{"prompts":["What is 2 + 2?"],"max_tokens":32}
```

For the frozen reference cases and a diagnostic CLI benchmark:

```sh
./scripts/run_test_cycle.sh --spark-command python3 scripts/qualify_spark_qwen.py --output results/qwen-reference.json --benchmark
```

CLI timing excludes HTTP and must not replace the HTTP comparison.
For HTTP qualification, start `target/release/spark-qwen serve` in a separately guarded experimental service.
It binds only `127.0.0.1:18082`. Then run:

```sh
./scripts/run_test_cycle.sh --spark-command python3 scripts/test_spark_http.py
./scripts/run_test_cycle.sh --spark-command python3 scripts/benchmark_spark_qwen.py results/qwen-http.json
```

The HTTP adapter supports health, model listing and non-streaming chat completion.
It accepts one user message, greedy decoding, eight admitted requests and up to 128 output tokens.
It rejects unsupported options rather than silently ignoring them.
Equal-length prompts share static GPU batches; different lengths or output limits execute in separate groups.
A ninth admitted request receives HTTP 429. Permits release after replies or bounded completion.
Tokenization runs on the inference worker, after collection, so CPU validation cannot block HTTP arrivals.
Each row receives independent prompt validation before it joins a model batch.

Streaming, tool use, Responses, paged/continuous batching, active cancellation preemption and distributed execution remain absent.
The endpoint is for local benchmarking and must not replace the production API.
The `spark.ttft_seconds` field measures backend first-token computation, excluding HTTP/admission time.
Per-request HTTP latency includes queueing and complete generation.

The frozen HTTP evaluator reuses the historical prompts, three rounds, FP16, greedy decoding and 128-token limits at concurrency 1/4/8.
It rejects failed, empty or shortened generations.
Published baseline comparisons must identify the earlier vLLM run as historical and report shared-hardware limitations.
Retain exact outputs, usage, elapsed times, source hashes and independent production evidence with each result.

## Measured initial HTTP result

Two accepted repeated matrices completed all 39 requests each, with 128 output tokens per request.

| Concurrency | Native provider, run 1 | Native provider, run 2 | Historical vLLM with graphs |
| --- | ---: | ---: | ---: |
| 4 | 397.2 tokens/sec | 394.2 tokens/sec | 638.1 tokens/sec |
| 8 | 723.1 tokens/sec | 719.1 tokens/sec | 1,209.7 tokens/sec |

Rates are aggregate output tokens divided by HTTP burst wall time, including prefill.
They are not per-request decode-only rates.
The saved vLLM measurements used the same checkpoint and request workload, earlier on the shared Spark.
This does not establish an isolated speedup over vLLM; the native provider still trails that reference.

An initial HTTP baseline split C4 into 3+1 and C8 into 7+1 because tokenization ran on HTTP serving threads.
A longer collection window did not improve the result and was rejected.
Moving per-row validation to the inference worker restored complete batches without weakening invalid-request rejection.
The final provider retains the original 5 ms collection window.
Reference/API checks and production coexistence passed in both accepted repeats.
See [sanitized receipts](../benchmarks/spark-qwen/qualification.json).

## Whole-step graph research result

A later bounded experiment captures the complete step over fixed buffers, with cache position read from device memory.
It preserves operation order, precision and exact output comparisons.
Repeated HTTP matrices improve aggregate throughput by 3.63% at four requests and 3.54% at eight versus the layer-graph build.
Rates are about 484 / 961 tokens/sec; the historical vLLM targets remain higher.
All 117 complete-response comparisons match, and production coexistence checks pass.
See [the experiment and limitations](../benchmarks/spark-qwen/whole-step-graphs-20261202/README.md).
This remains a small-model research result, with no production deployment or distributed/DeepSeek qualification.
