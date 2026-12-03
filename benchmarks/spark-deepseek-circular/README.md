# Circular V4 decode and production-size attention fixture

41 synthetic cases match4,832,497 independent CPU/reference values exactly, including six64-head/512-feature cases at rows1/4/8.
The fixed128-token circular window and compressed offset128 pass rollover/masking checks.
Eleven CPU tests and64 prior attention/ratio4/local-generation cases pass.

Framework qualification is incomplete. The checkpoint TileLang64-head launch requests141,312 shared-memory bytes and fails on GB10.
A separate16-head diagnostic compares852,480 outputs;59 BF16 values differ. Maximum absolute error is0.000244140625.
No tolerance was relaxed. This diagnostic does not qualify the live vLLM backend.

Ten successful bounded guarded phases preserve production fingerprints and the protected controller.
Full public API closeout passes. Both experimental ports are closed and the diagnostic container is removed.
Production stayed online throughout. The user permitted downtime until December3 at06:00 Pacific;
these tests fit alongside production, and no service was stopped.

Source: pending publication in the public Spark fork. Private artifacts remain in the current handoff.
No checkpoint weights, real output arrays, private topology or authentication material are included.
This is post-projection attention arithmetic, not full-model inference, trained small-model serving or a speed measurement.
Full V4 loading, grouped projections, positional encoding, distributed serving and quality/context/performance qualification remain.
