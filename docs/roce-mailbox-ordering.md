# DeepSeek transport candidate for Qwen coexistence

Status: passed bounded local GB10 qualification; retain rollback and verify each deployment.

Source: `michael-stajer/dgx-spark-autoresearch` at
`4f1e67b0bab29b7602c67c6acfd9943bb88a412d`, the recorded source of the live DeepSeek binary.
The patch changes only `crates/ds-v4-tp2/csrc/roce_tp2.c`.

Two hazards appear in the original transport:

- A CQ poll can return the current receive and the next receive together. The old code discards
  the next completion after setting a Boolean. The next exchange can then wait for an event it already consumed.
- Both ranks reuse the same mapped receive payload. A fast rank can send its next payload while
  the slower GPU still reads the current payload. Each caller already synchronizes its own GPU
  before the next exchange; the candidate adds a ready barrier to wait for the peer too.

The candidate tracks ordered immediate receive sequence numbers, alternates two small-message
mailboxes, and adds that payload barrier. It preserves weights, tensor arithmetic, kernels,
attention, context capacity and scheduler settings. The small mailboxes reserve an extra64KiB
inside the existing64MiB buffer; maximum payload becomes64MiB minus128KiB.

`test-mailbox.c` includes the actual transport source with mocked verbs calls. It exercises an
adversarial completion batch, alternating small payloads, and the ready barrier. It needs the
Spark's CUDA headers/libraries to link, but does not initialize CUDA or connect a network device.
The unchanged transport fails the early-completion case; the candidate passes all three checks.

Run it with `ROCE_SOURCE` defined as the quoted absolute path to the candidate C source.
Include that source's `csrc` directory and `/usr/local/cuda/include`, then link `cudart` and `ibverbs`.
Run each test or GPU cycle through the pinned fork's `scripts/run_test_cycle.sh --command`, capped
at300seconds. Its inherited GB300 device defaults must be removed inside an explicit GB10 command.
The wrapper's fallback hardware/model fields are legacy boilerplate; use the separate trial receipt
for real GB10 model, topology, binary and measurement evidence.

Full-model trials hold the shared model-switch lock, drain accepted work, close admission and
pause owned monitoring probes. Both original binaries remain available. An independent timer
restores both original binaries and normal service if the bounded controller stops.

A passing CPU transport test does not establish numerical, API, full-context or production readiness.
The ready-barrier model passes bounded safety and liveness checks with everystate0.4.8.
Its broken-barrier mutation produces an overwrite counterexample. The threaded C simulator uses
the actual transport source, injects an asymmetric consumer delay, and emits a trace checked by
a Rust `everystate conform` test. These checks do not prove unbounded hardware correctness.

The full model passed an identical clean C1 oracle, three warm overlapping Qwen/DeepSeek pairs,
and four/eight DeepSeek requests with Qwen active. A second bounded trial passed four long-context
DeepSeek requests plus Qwen and both12-check gateway API suites. The original binaries were restored
after both trials. Full native context and extended production soak remain separate from these trials.
