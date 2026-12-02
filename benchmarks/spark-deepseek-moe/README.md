# Native V4 MoE qualification on GB10

These are synthetic correctness receipts, not model throughput results.
The final source and independent references were frozen before a guarded54.173-second combined cycle.
The same final binary executed on both physical GB10 GPUs; SHA256 is recorded in every receipt.

- Original expert regression:154 cases and199,930 compared values;23 invalid inputs rejected.
- Local routed/shared MoE:27 cases and28,800 exact values;15 invalid inputs rejected.
- Gate projection through complete MoE:12 cases and33,904 comparisons; seven invalid inputs rejected.
  Logits, selections and final expert outputs match exactly; routing weights differ by at most2.98e-8.
- Actual two-host expert partitions: four workloads plus three reduction edge cases;16,128 exact values.
  One invalid remote request and six malformed reductions fail closed.
  A stalled-worker injection terminates in1.59 seconds through a1-second service lifetime limit.

Workers receive only their own global expert IDs and weights.
The coordinator adds the shared FP8 expert once after FP32 rank reduction, then casts to BF16.
SSH transports synthetic inputs and partials with explicit byte/deadline bounds.
This does not qualify NCCL, tensor-parallel attention, real checkpoint loading or distributed model serving.
The scalar CUDA kernels and host gathering establish semantics; they are not optimized production kernels.

Final production API and fingerprint closeout passes. Experimental listeners remain closed.
No serving configuration or stable binary changed. The source remains reviewable and undeployed.
The next missing model pieces are Hyper-Connections, attention/caches, checkpoint loading and token generation.
