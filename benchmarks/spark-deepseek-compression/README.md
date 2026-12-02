# GB10 V4 learned compression and indexer qualification

The final native binary passes90 new cases and4,239,552 exact compared values.
The same binary passes154 prior expert cases and six tiny-generation cases:209,355 values.
Seven CPU loader tests pass. All listed receipts identify their exact evaluator and binary.

The new cases comprise36 compressor cases,15 composed ratio128 attention cases,38 indexer cases and one real-checkpoint compressor case.
They cover overlapping ratio4 windows, ratio128 windows, partial prefill/decode state, learned projections and cache boundaries.
Indexer tests cover128-wide Hadamard rotation, block32 FP4 simulation, BF16 scores, causal masking and top-k selection, through64 heads.
The real case loads layer2's four compressor tensors natively and compares17,408 values against an independent private oracle.
Only synthetic inputs and previous state are used. No weights or real output arrays are published.

Five short guarded phases preserve production fingerprints, health, memory, idle-queue checks and the external300-second deadline.
Full public chat, streaming, tools, continuation, Responses, background polling and queue checks pass at closeout.
Experimental ports are closed and the peer worker is inactive. No serving configuration or stable binary changed.

This is component qualification. Ratio128 composition uses one128-wide head and chronological window storage.
The generator remains uncompressed. Full learned ratio4 indexer integration, grouped/multi-head production attention, full-context YaRN and DSpark remain unfinished.
Indexer queries and head weights enter after their learned projections. Its deterministic tie policy is not qualified against framework ties.
The final binary's two-host generation was not rerun in this change; its local generation regression passes.
No new model throughput, end-to-end DeepSeek output or production replacement is claimed.

The memory receipt counts checkpoint tensor bytes, including auxiliary tensors; it does not measure resident production weights.
It shows a second fully resident copy cannot fit in current combined available RAM. NVMe-backed execution was not tested.
