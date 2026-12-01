# Spark Qwen qualification receipts

These are single-Spark Qwen3-0.6B FP16 measurements from the new native provider.
They are distinct from inherited GB300 DeepSeek numbers and the archived Candle prototype.
See `docs/spark-qwen.md` for commands, precision, API limits and memory requirements.
The evaluator uses synthetic prompts only.

`http-5ms.json` records the first stricter HTTP baseline.
The selected candidate receipt records its collection window and source hashes.
Historical vLLM targets are 638.1 aggregate tokens/sec at four requests and 1,209.7 at eight.
Those were measured earlier on shared hardware; no new vLLM run occurred here.
Do not describe these measurements as full DeepSeek, multi-node, sustained-load or drop-in qualification.

Two accepted runs measured **394–397 aggregate output tokens/sec at C4** and **719–723 at C8**.
Each run completed all 39 workload requests with 128 tokens per request.
The four-request and eight-request matrices each contain three different synthetic prompts.
Kernel/reference checks, independent invalid-request handling and admission limits passed.
Public production API probes passed before, during and after; production fingerprints stayed unchanged.
The experimental endpoint stopped after each trial; the existing production and prototype services remained available.

The 20 ms collection-window experiment was rejected.
Moving token validation off the HTTP reactor restored complete batches at the original 5 ms collection window.
See `qualification.json` for source hashes, binary hash, repeated results, safeguards and remaining gaps.
These are supervised implementation trials. No unattended autoresearch controller or schedule was started.
