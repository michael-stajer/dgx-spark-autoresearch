# Cold prompt ingestion through the synthetic V4 block

24 GPU cases pass at1/4/8 sequences, compression ratios4/128 and prompt lengths1/5.
Each request generates3 tokens after ingesting the complete supplied prompt.
Twelve cases run locally; twelve run expert arithmetic across two real GB10 hosts.
All24,258,558 compared logits, tokens and intermediate cache/state values match independent expectations exactly.
Six native-position generation regressions also match5,600,594 values.
Twenty-one Rust CPU tests pass. Fifteen malformed request forms are rejected.
Three independent oracle mutations catch changed first/last prompt tokens and swapped sequence rows.

`prefill_reference.py --prepare DIRECTORY FRAMEWORK_JSON PROJECTION_ORACLE ATTENTION_ORACLE`
freezes expected results from the CPU references. Generate FRAMEWORK_JSON through
`position_reference.py --framework CHECKPOINT_REFERENCE_PY OUTPUT_JSON`.
Build the two C++ oracles from this experiment with `-O2 -std=c++17 -ffp-contract=off`.
Then use `prefill_reference.py --evaluate BINARY DIRECTORY RESULT_JSON START:END [HOST REMOTE_BINARY]`.
`prefill_mutations.py DIRECTORY FRAMEWORK_JSON PROJECTION_ORACLE ATTENTION_ORACLE RESULT_JSON`
checks that the oracle detects prompt and row errors.
Run GPU commands only through the resource-limited cycle wrapper and applicable cluster controls.

The summary and source manifest bind these results to the tested binary.
Both nodes used the same binary. No weights or production configuration changed.
A build and a linked phase yielded to production traffic, then passed after fresh idle checks.
An initial source-manifest path mistake stopped before GPU execution.

This is serial teacher-forced prompt ingestion with synthetic one-block weights and vocab16.
The initial cache and compressor state are cleared internally, rather than supplied by the caller.
It does not establish trained43-layer inference, distributed attention, HTTP serving,
production context capacity, efficient chunked prefill or a throughput improvement.
