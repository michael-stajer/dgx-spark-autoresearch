# Native V4 learned indexer and reduced ratio4 attention

The common final binary is `55c3e2ec599395658445fac45e51a490abf901cc771cc0d24e0a2bbbb5a631d3`.

- 50 new cases compare2,306,931 values exactly:19 learned indexer,30 ratio4 attention and one real indexer.
- 214 regression cases compare3,463,819 values exactly, including the real compressor and local tiny generation.
- Nine CPU loader tests and six mutation checks pass. New input tests reject25 invalid requests/environments.
- The real layer2 indexer reads its8192×1024 FP8 query weights/scales and64×4096 BF16 head weights.
- Real weights, prepared arrays and raw outputs stay private. Inputs and prior keys are synthetic.

Seven short guarded phases preserve production fingerprints. Full public API checks pass.
One longer regression cycle stopped when production inference became active.
The supervised run resumed with shorter cycles after confirming the engine was idle.
The controller, stable serving configuration and production processes remain unchanged.
Experimental endpoints are closed, the framework probe container is removed and the peer worker is inactive.

The installed PyTorch2.11.0+cu130 CUDA score probe matches368 values and36 rows without ties.
Eight tied rows select different IDs, although their selected score multisets match.
That can change attention outputs. Framework tie identity remains unqualified.
The probe starts after query quantization; it does not verify installed projection/Hadamard kernels.

This is a correctness milestone. Attention is reduced, the generator remains uncompressed,
and distributed indexer execution was not implemented. Two-host generation was not rerun on this revision.
Full production attention, long-context/YaRN, full checkpoint/draft loading, API/quality and throughput gates remain open.
No production deployment, full-model inference or speedup is claimed.
