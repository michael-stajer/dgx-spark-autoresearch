# Learned compressed V4 decode on GB10

This change composes learned multihead query/KV projections, both KV compressors,
the learned indexer, circular window storage, sparse attention and grouped output.
Mode21 adds synthetic token-to-logit generation through Hyper-Connections and routed/shared experts.
The existing bounded SSH worker executes expert partitions on two physical GPUs.
Attention remains on the coordinator; this does not establish distributed attention or fast collectives.

The final matrix and production protection outcomes are in `closeout-sanitized.json`.
`*-result.json` files bind exact comparisons to the qualified binary and frozen CPU preparations.
No weights, prepared real arrays, client traffic or private topology are included.
The standalone crate and portable references live in `experiments/deepseek-experts`.

The real-checkpoint tests load all learned weights for one local attention group at layer3/group0
(ratio128) and layer2/group7 (ratio4). Each uses eight512-feature attention heads,
query/output ranks1024 and hidden width4096. Ratio4 preserves all64 global indexer heads.
Inputs, prior states and frequencies are synthetic. The other attention groups are omitted.
Each output has BF16 local-partial rounding; a full rank projection cannot be reconstructed by
assuming that summing these rounded partials equals the complete checkpoint projection.

The first real ratio4 trial returned `layer op0 CUDA error2` while production health remained good.
The fixture cloned the whole request, including checkpoint weights, into circular attention and output.
Removing those two copies allowed the same case to pass under the unchanged6GiB process cap.
No arithmetic, precision, reference, memory cap or expected output changed.
The original failure is retained in sanitized form. The exact allocation mechanism was not profiled.
Two CPU preparation harness errors were corrected before GPU qualification; they are not optimization candidates.

These are correctness fixtures, not an efficient trained inference engine or a new throughput result.
Compressed positions stop at511. Native frequencies, prompt prefill, full checkpoint loading/serving,
full context, distributed attention/output reduction and framework parity remain unqualified.
The earlier first-call FP8, sparse-attention rounding and tied-indexer-ID evidence remains open.
No production change, outage or model replacement occurred.
