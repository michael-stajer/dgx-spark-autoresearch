# Synthetic V4 expert qualification — GB10

December 2, 2026. Native Rust/CUDA, one GB10 Spark, alongside incumbent production inference.

154 cases pass: 54 activation, 68 packed projection, 12 activation quantization, and 20 complete synthetic expert cases.
All 199,930 compared values match exactly. The activation gate allows one BF16 relative ULP; observed differences are zero.
Twenty-three invalid inputs fail closed. Four oracle mutations expose clamp, rounding, packing and route-placement errors.

Fixtures cover rows 1/4/8, projection K 128/256/512, and synthetic expert widths through 512.
These rows are operator batches, not HTTP concurrency. No end-to-end inference speedup is measured.
The scalar FP4 projection establishes a baseline; Tensor Core optimization remains future work.

The final guarded build/test completed in 16.68 seconds under a 300-second cap.
Seventy health samples passed. Minimum available head RAM was 20.64 GiB; maximum engine-health latency was 1.41 ms.
Public chat, streaming, tools, continuation, Responses and background polling passed after the final trial.
Production fingerprints and protected controller manifest pass; experimental endpoints are closed.

Source checksums were frozen before the final build and verified afterward.
An earlier rebuild found duplicate CUDA definitions in overlapping scratch edits.
That failed build was discarded. The final run used a separate directory with verified source checksums.

This establishes only the synthetic single-expert arithmetic contract against an independent scalar oracle.
It does not establish installed TileLang kernel parity on real checkpoint tensors, full MoE/transformer execution,
model quality, DeepSeek TPS, distributed execution or drop-in compatibility.
