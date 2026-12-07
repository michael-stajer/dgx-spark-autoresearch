# Tests for the Lightning Indexer

Run these on a Spark (sm_121a). They do not need the model weights.

1. `idx_test.cu` checks the indexer kernels against a CPU version: query rotation and FP4 rounding, scores and top-512.
   Build and run it from the crate directory:
   `nvcc -O3 --use_fast_math -std=c++17 -gencode arch=compute_121a,code=sm_121a -I csrc -o /tmp/idx_test tests/idx_test.cu && /tmp/idx_test`
   It prints `RESULT: PASS` or `RESULT: FAIL`.
2. `idx_bench.cu` times each indexer kernel. Build it the same way.
3. `recall_test.py URL [tokens ...]` hides 5 access codes in filler text and asks the model for them.
   Run it against a serve-mode instance with no API key, for example `--http-port 8010`.
   Every size must return 5/5. Before the indexer fix, 11K and 28K returned 0/5.

Compare a new engine with the reference model on prompts longer than 2K tokens, not only with the previous build.
Both builds can share the same defect, as they did before 2026-12-07.
