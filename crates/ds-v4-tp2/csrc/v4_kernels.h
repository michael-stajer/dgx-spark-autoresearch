#pragma once
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// CUDA helper wrappers
int v4_cuda_set_device(int dev);
void* v4_cuda_malloc(size_t bytes);
void v4_cuda_free(void* ptr);
int v4_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes);
int v4_cuda_memcpy_h2d_async_staged(void* dst, const void* src, size_t bytes, cudaStream_t stream);
int v4_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes);
int v4_cuda_memcpy_d2d_async(void* dst, const void* src, size_t bytes, cudaStream_t stream);
int v4_cuda_memset_async(void* ptr, int val, size_t bytes, cudaStream_t stream);
cudaStream_t v4_cuda_stream_create(void);
int v4_cuda_stream_sync(cudaStream_t stream);
int v4_l2_prefetch(const void* p, size_t bytes, cudaStream_t stream);
int v4_cuda_device_sync(void);
int v4_cuda_check_last_error(const char* tag);

// One-time load helpers: convert F32 hc_fn -> BF16 in-place, and quantize BF16 head -> FP8 E4M3 + rowwise F32 scale
void v4_f32_to_bf16_inplace(void* ptr, size_t n, cudaStream_t stream);
void v4_quantize_bf16_to_fp8_rowwise(
    const void* d_in_bf16, uint8_t* d_out_fp8, float* d_out_scale,
    int rows, int cols, cudaStream_t stream);

// Single-launch batched D2D copy for all compressor snapshot/restore buffers
void v4_copy_bufs_batched(
    void* const* d_dsts, const void* const* d_srcs, const size_t* d_bytes,
    int n_bufs, cudaStream_t stream);


// CUDA Graph wrappers
typedef void* V4CudaGraphExec;
int v4_cuda_stream_begin_capture(cudaStream_t stream);
V4CudaGraphExec v4_cuda_stream_end_capture_instantiate(cudaStream_t stream);
int v4_cuda_graph_launch(V4CudaGraphExec exec, cudaStream_t stream);
void v4_cuda_graph_exec_destroy(V4CudaGraphExec exec);

// Precompute interleaved RoPE cos/sin table [max_seq, half_rope_dim] (half_rope_dim = 32)
void v4_precompute_rope(
    float* d_cos, float* d_sin,
    int max_seq, int rope_dim,
    float base_theta, int orig_max_pos, float factor, float beta_fast, float beta_slow,
    cudaStream_t stream);

// Embed tokens [B] -> h [B, 4, 4096] BF16 (replicated across hc_mult=4)
void v4_embed_hc_expand(
    const void* embed_w, const int32_t* d_tok_ids, void* d_h,
    int B, int dim, int hc_mult, cudaStream_t stream);

// Hyper-connections pre: computes pre[B,4], post[B,4], comb[B,4,4] (FP32) via 20-iter Sinkhorn
void v4_hc_pre_sinkhorn(
    const void* d_h, const float* hc_fn, const float* hc_scale, const float* hc_base,
    float* d_pre, float* d_post, float* d_comb,
    int B, int dim, int hc_mult, int sinkhorn_iters, float norm_eps, float hc_eps,
    cudaStream_t stream);

// Fused HC pre-reduction + RMSNorm: h[B,4,D] + pre[B,4] + norm_w[D] -> out[B,D] BF16
void v4_hc_reduce_rmsnorm(
    const void* d_h, const float* d_pre, const void* norm_w, void* d_out,
    int B, int dim, int hc_mult, float eps, cudaStream_t stream);

// Fused HC post + optional RoCE peer RX add:
// x_tot = x_local + (rx_peer ? rx_peer : 0)
// h_out[b,c,d] = post[b,c]*x_tot[b,d] + sum_r comb[b,r,c]*h_in[b,r,d]  (in-place safe: h_out==h_in)
void v4_hc_post_add(
    const void* d_x_local, const void* d_rx_peer,
    const void* d_h_in, void* d_h_out,
    const float* d_post, const float* d_comb,
    int B, int dim, int hc_mult, cudaStream_t stream);

// Fused final hc_head + RMSNorm: h[B,4,D] -> out[B,D] BF16
void v4_hc_head_rmsnorm(
    const void* d_h, const float* hc_fn, const float* hc_scale, const float* hc_base,
    const void* norm_w, void* d_out,
    int B, int dim, int hc_mult, float norm_eps, float hc_eps, cudaStream_t stream);

void v4_hc_head_rmsnorm_pre(
    const void* d_h, const float* hc_fn, const float* hc_scale, const float* hc_base,
    const void* norm_w, void* d_out, void* d_xpre,
    int B, int dim, int hc_mult, float norm_eps, float hc_eps, cudaStream_t stream);
void v4_dspark_confidence(
    const void* d_xpre, const void* d_w, const void* d_markov_w1, const int32_t* d_tok_prev,
    float* d_conf, int rows, int dim, int rank, cudaStream_t stream);

// Store mean_{c=0..3}(h[b,c,d]) into main_hidden[b, slot*dim .. (slot+1)*dim] (for DSpark target layers)
void v4_hc_mean_store(
    const void* d_h, void* d_main_hidden,
    int B, int dim, int hc_mult, int slot, int n_slots, cudaStream_t stream);

// General RMSNorm BF16 -> BF16 (in-place safe)
void v4_rmsnorm_bf16(
    const void* d_in, const void* norm_w, void* d_out,
    int B, int dim, float eps, cudaStream_t stream);

// FP8 [128,128] ue8m0 block-scaled GEMM: Y[B, N] = X[B, K] @ W[N, K]^T  (optional accumulate)
void v4_fp8_b128_gemm(
    const void* d_x, const uint8_t* d_w, const uint8_t* d_s, void* d_y,
    int B, int N, int K, int accumulate, cudaStream_t stream);

// Grouped FP8 [128,128] wo_a: O[B, G, D_in] @ W[G, R, D_in]^T -> Y[B, G, R]
// (G=4 local groups, R=1024, D_in=4096)
void v4_grouped_wo_a_fp8(
    const void* d_o, const uint8_t* d_w, const uint8_t* d_s, void* d_y,
    int B, int G, int R, int D_in, cudaStream_t stream);

// Q per-head RMSNorm (no weight) + interleaved RoPE on last rope_dim=64 dims
void v4_q_norm_rope(
    void* d_q, const float* d_cos, const float* d_sin, const int32_t* d_pos,
    int B, int n_heads, int head_dim, int rope_dim, float eps, cudaStream_t stream);

// KV RMSNorm + interleaved RoPE on last rope_dim=64 dims + store into ring buffer kv_cache[seq, pos % win]
// If d_kv_cache == NULL, only normalizes + applies RoPE in-place on d_kv (for DSpark draft tokens).
void v4_kv_norm_rope_store(
    void* d_kv, const void* kv_norm_w,
    const float* d_cos, const float* d_sin, const int32_t* d_pos,
    void* d_kv_cache, const int32_t* d_seq_ids,
    int B, int head_dim, int rope_dim, int win_size, int kv_stride_slots, float eps,
    cudaStream_t stream);

// Incremental KV Compressor update for one token per sequence (or sequential tokens in prefill)
// If d_save_kv/d_save_sc are non-NULL, projected [B, cdim] floats are stored there for speculative rollback.
void v4_compressor_step(
    const void* d_x,            // [B, dim] BF16
    const void* comp_wkv,       // [coff*head_dim, dim] BF16
    const void* comp_wgate,     // [coff*head_dim, dim] BF16
    const float* comp_ape,      // [ratio, coff*head_dim] F32
    const void* comp_norm_w,    // [head_dim] BF16
    const float* d_cos, const float* d_sin,
    float* d_kv_state,          // [max_seqs, coff*ratio, coff*head_dim] F32
    float* d_score_state,       // [max_seqs, coff*ratio, coff*head_dim] F32
    void* d_kv_cache,           // [max_seqs, kv_stride_slots, head_dim] BF16
    const int32_t* d_pos,       // [B]
    const int32_t* d_seq_ids,   // [B]
    float* d_save_kv,           // [B, cdim] F32 or NULL
    float* d_save_sc,           // [B, cdim] F32 or NULL
    int B, int dim, int head_dim, int rope_dim, int ratio, int overlap,
    int win_ring, int kv_stride_slots, float eps, int rotate, cudaStream_t stream);

// Replay compressor commit for only accepted subset indices after speculative verify rollback
void v4_compressor_replay_subset(
    const float* d_saved_kv,    // [orig_B, cdim] F32
    const float* d_saved_sc,    // [orig_B, cdim] F32
    const int32_t* d_keep_idx,  // [n_keep]
    const float* comp_ape,      // [ratio, cdim] F32
    const void* comp_norm_w,    // [head_dim] BF16
    const float* d_cos, const float* d_sin,
    float* d_kv_state,
    float* d_score_state,
    void* d_kv_cache,
    const int32_t* d_pos,       // [n_keep]
    const int32_t* d_seq_ids,   // [n_keep]
    int n_keep, int head_dim, int rope_dim, int ratio, int overlap,
    int win_ring, int kv_stride_slots, float eps, int rotate, cudaStream_t stream);

// MQA Sparse Attention + attn_sink + fused inverse RoPE on output [B, n_heads, head_dim]
// Attends to causal sliding window [max(0, max_p-win_size+1)..max_p] indexed via p % win_ring,
// plus compressed slots [win_ring .. win_ring + n_comp)
void v4_mqa_attn_irope(
    const void* d_q,            // [B, n_heads, head_dim] BF16
    const void* d_kv_cache,     // [max_seqs, kv_stride_slots, head_dim] BF16
    const float* d_attn_sink,   // [n_heads] F32
    const float* d_cos, const float* d_sin,
    const int32_t* d_pos,       // [B]
    const int32_t* d_seq_ids,   // [B]
    const int32_t* d_seq_lens,  // [B] max valid causal position for this token (= pos[b] for decode/causal)
    void* d_o,                  // [B, n_heads, head_dim] BF16
    int B, int n_heads, int head_dim, int rope_dim, int win_size, int win_ring, int ratio, int kv_stride_slots,
    const int32_t* d_comp_topk,  // [B, topk_k] Lightning Indexer selection for ratio-4 layers, or NULL
    int topk_k,
    cudaStream_t stream);

// Lightning Indexer: per-row top-k compressed slots for a ratio-4 layer (reference inference/model.py Indexer)
void v4_indexer_select(
    const void* d_x_norm, const void* d_qr,
    const uint8_t* wq_b_w, const uint8_t* wq_b_s, const void* weights_proj,
    const float* d_cos, const float* d_sin,
    const int32_t* d_pos, const int32_t* d_seq_ids,
    const void* d_idx_cache, void* d_q_buf, float* d_w_buf, float* d_scores, int32_t* d_topk,
    int B, int dim, int q_lora, int n_heads, int head_dim, int rope_dim, int ratio, int topk_k,
    int idx_stride, int score_stride, int score_rows, cudaStream_t stream);

// DSpark Attention: attends to cached main KV window [0..win) + block_size draft KV tokens [B, head_dim]
void v4_dspark_attn_irope(
    const void* d_q,            // [B_seq * blk, n_heads, head_dim] BF16
    const void* d_kv_cache,     // [max_seqs, kv_stride_slots, head_dim] BF16
    const void* d_draft_kv,     // [B_seq * blk, head_dim] BF16
    const float* d_attn_sink,   // [n_heads] F32
    const float* d_cos, const float* d_sin,
    const int32_t* d_draft_pos, // [B_seq * blk]
    const int32_t* d_main_pos,  // [B_seq] (last written main pos)
    const int32_t* d_seq_ids,   // [B_seq]
    void* d_o,                  // [B_seq * blk, n_heads, head_dim] BF16
    int B_seq, int blk, int n_heads, int head_dim, int rope_dim, int win_size, int kv_stride_slots,
    cudaStream_t stream);

// MoE Gate: computes top-6 expert IDs and normalized weights (sqrtsoftplus + bias or hash tid2eid)
void v4_moe_gate(
    const void* d_x,            // [B, dim] BF16
    const void* gate_w,         // [n_experts, dim] BF16
    const float* gate_bias,     // [n_experts] F32 (NULL if hash layer)
    const int64_t* tid2eid,     // [vocab, topk] I64 (non-NULL if hash layer)
    const int32_t* d_tok_ids,   // [B]
    int32_t* d_top_ids,         // [B, topk]
    float* d_top_weights,       // [B, topk]
    int B, int dim, int n_experts, int topk, float route_scale, int is_hash,
    cudaStream_t stream);

// Convert BF16 -> FP16 for fast SM_121a FP4 __hfma2 MoE GEMV
void v4_bf16_to_fp16(const void* d_in, void* d_out, int n, cudaStream_t stream);

// Fused Shared Expert FP8 W1 + W3 + clamped SwiGLU -> FP16/BF16 inter [B, inter_local]
void v4_shared_fp8_w13_swiglu(
    const void* d_x,
    const uint8_t* w1, const uint8_t* s1,
    const uint8_t* w3, const uint8_t* s3,
    void* d_inter,
    int B, int inter_local, int dim, float swiglu_limit, cudaStream_t stream);

// Routed FP4 Experts: W1+W3+SwiGLU (deduplicated for B>1 or fast single-grid for B=1)
// w1_base, w3_base: contiguous [256, inter_local, dim/2] packed FP4
// s1_base, s3_base: contiguous [256, inter_local, dim/32] E8M0
// Output d_inter: [B * topk, inter_local] FP16 (already multiplied by route_weight!)
void v4_moe_fp4_w13_swiglu(
    const void* d_x_fp16,       // [B, dim] FP16
    const uint8_t* w1_base, const uint8_t* s1_base,
    const uint8_t* w3_base, const uint8_t* s3_base,
    const int32_t* d_top_ids,   // [B, topk]
    const float* d_top_weights, // [B, topk]
    void* d_inter_fp16,         // [B, topk, inter_local] FP16
    int B, int topk, int inter_local, int dim, float swiglu_limit,
    cudaStream_t stream);

// Routed FP4 Experts W2 + reduce across topk + ADD into d_out (which already holds shared expert W2!)
// w2_base: [256, dim, inter_local/2] packed FP4, s2_base: [256, dim, inter_local/32] E8M0
void v4_moe_fp4_w2_add(
    const void* d_inter_fp16,   // [B, topk, inter_local] FP16
    const uint8_t* w2_base, const uint8_t* s2_base,
    const int32_t* d_top_ids,   // [B, topk]
    void* d_out_bf16,           // [B, dim] BF16 (accumulated into!)
    int B, int topk, int dim, int inter_local,
    cudaStream_t stream);

// BF16 LM Head [B, local_vocab] = X[B, dim] @ head_w[local_vocab, dim]^T
// Computes full local FP32 logits AND per-token local (max_val, local_idx)
void v4_bf16_lm_head(
    const void* d_x,            // [B, dim] BF16
    const void* d_head_w,       // [local_vocab, dim] BF16
    float* d_logits,            // [B, local_vocab] F32 (may be NULL if only argmax needed!)
    float* d_max_val,           // [B] F32
    int32_t* d_max_idx,         // [B] I32 (local index 0..local_vocab-1)
    int B, int local_vocab, int dim, cudaStream_t stream);

// FP8 rowwise-scaled LM Head (for fast MTP drafting: 2x less memory traffic!)
void v4_fp8_lm_head(
    const void* d_x,            // [B, dim] BF16
    const uint8_t* d_head_w,    // [local_vocab, dim] E4M3
    const float* d_head_s,      // [local_vocab] F32 per-row scale
    float* d_logits,            // [B, local_vocab] F32 (may be NULL)
    float* d_max_val,           // [B] F32
    int32_t* d_max_idx,         // [B] I32
    int B, int local_vocab, int dim, cudaStream_t stream);

// DSpark Markov head step: adds markov_w1[tok_id] @ markov_w2_local^T to d_logits[local_vocab]
// and finds local (max_val, local_idx) in one fused pass.
void v4_dspark_markov_add_argmax(
    const void* d_markov_w1,    // [vocab, rank] BF16
    const void* d_markov_w2,    // [local_vocab, rank] BF16
    int32_t tok_id,
    float* d_logits,            // [local_vocab] F32 (updated in-place)
    float* d_max_val,           // [1] F32
    int32_t* d_max_idx,         // [1] I32
    int local_vocab, int rank, cudaStream_t stream);

// Batched DSpark Markov head step across B_seq sequences in ONE single read of markov_w2!
void v4_dspark_markov_add_argmax_batch(
    const void* d_markov_w1,    // [vocab, rank] BF16
    const void* d_markov_w2,    // [local_vocab, rank] BF16
    const int32_t* h_tok_ids,   // [B_seq] host token ids
    float* d_logits_base,       // [B_seq * blk, local_vocab] F32
    int blk, int step_in_blk, int B_seq,
    float* d_max_val,           // [B_seq] F32
    int32_t* d_max_idx,         // [B_seq] I32
    int local_vocab, int rank, cudaStream_t stream);

// Exact temperature-scaled full-vocab logsumexp + top-K (K <= 64) extraction from FP32 logits.
void v4_topk_lse_f32(
    const float* d_logits, const float* d_inv_temps,
    float* d_top_vals, int32_t* d_top_idxs, float* d_lse,
    int B, int local_vocab, int K, cudaStream_t stream);

void v4_prealloc_scratch(int max_batch);

#ifdef __cplusplus
}
#endif
