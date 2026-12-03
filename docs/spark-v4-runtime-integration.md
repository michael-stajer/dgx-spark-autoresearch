# Full V4 runtime integration

Use the checkpoint's 43 trained blocks and vocabulary129280. Preserve BF16 activations, FP8 block128 dense weights and packed FP4 experts.

The correctness fixture is not a trained-model backend. The remaining runtime must:

1. Carry Hyper-Connection hidden state through all43 blocks rather than expanding token embeddings before each block.
2. Use ratio0 attention in blocks0/1, ratio4 in block2 and alternating ratio128/4 thereafter.
3. Route by token hash in blocks0..2 and learned sqrtsoftplus routing in subsequent blocks.
4. Load all attention groups, shared experts, norms and trained output weights with exact checkpoint layouts.
5. Partition real weights across hosts and define the rounding point for each output/reduction.
6. Allocate persistent per-request caches and scratch with explicit unified-memory budgets.
7. Preserve tokenizer/chat/DSML semantics and public gateway behavior.

Serial prefill is a correctness starting point. It does not establish efficient chunked prefill, production context capacity or full-checkpoint compatibility.
Keep the independent references and stable runtime outside candidate edits. Capture trained-model generation and complete API evidence before cutover.
