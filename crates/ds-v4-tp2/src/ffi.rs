use std::ffi::{c_char, c_int, c_void};

pub type CudaStream = *mut c_void;
pub type RoceCtx = *mut c_void;
pub type V4CudaGraphExec = *mut c_void;

extern "C" {
    pub fn roce_init(rank: c_int, peer_ip: *const c_char, tcp_port: c_int, dev_name: *const c_char) -> RoceCtx;
    pub fn roce_tx_dev_ptr(ctx: RoceCtx) -> *mut c_void;
    pub fn roce_rx_dev_ptr(ctx: RoceCtx) -> *mut c_void;
    pub fn roce_exchange_bytes(ctx: RoceCtx, bytes: usize) -> c_int;
    pub fn roce_exchange_small(ctx: RoceCtx, tx_src: *const c_void, rx_dst: *mut c_void, bytes: usize) -> c_int;
    pub fn roce_barrier(ctx: RoceCtx) -> c_int;
    pub fn roce_ctrl_send(ctx: RoceCtx, buf: *const c_void, bytes: usize) -> c_int;
    pub fn roce_ctrl_recv(ctx: RoceCtx, buf: *mut c_void, bytes: usize) -> c_int;
    pub fn roce_destroy(ctx: RoceCtx);

    pub fn v4_cuda_set_device(dev: c_int) -> c_int;
    pub fn v4_cuda_malloc(bytes: usize) -> *mut c_void;
    pub fn v4_cuda_free(ptr: *mut c_void);
    pub fn v4_cuda_memcpy_h2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> c_int;
    pub fn v4_cuda_memcpy_h2d_async_staged(dst: *mut c_void, src: *const c_void, bytes: usize, stream: CudaStream) -> c_int;
    pub fn v4_cuda_memcpy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> c_int;
    pub fn v4_cuda_memcpy_d2d_async(dst: *mut c_void, src: *const c_void, bytes: usize, stream: CudaStream) -> c_int;
    pub fn v4_cuda_memset_async(ptr: *mut c_void, val: c_int, bytes: usize, stream: CudaStream) -> c_int;
    pub fn v4_cuda_stream_create() -> CudaStream;
    pub fn v4_cuda_stream_sync(stream: CudaStream) -> c_int;
    pub fn v4_l2_prefetch(p: *const c_void, bytes: usize, stream: CudaStream) -> c_int;
    pub fn v4_cuda_stream_begin_capture(stream: CudaStream) -> c_int;
    pub fn v4_cuda_stream_end_capture_instantiate(stream: CudaStream) -> V4CudaGraphExec;
    pub fn v4_cuda_graph_launch(exec: V4CudaGraphExec, stream: CudaStream) -> c_int;
    pub fn v4_cuda_graph_exec_destroy(exec: V4CudaGraphExec);
    pub fn v4_prealloc_scratch(max_batch: c_int);
    pub fn v4_f32_to_bf16_inplace(ptr: *mut c_void, n: usize, stream: CudaStream);
    pub fn v4_quantize_bf16_to_fp8_rowwise(
        d_in_bf16: *const c_void, d_out_fp8: *mut u8, d_out_scale: *mut f32,
        rows: c_int, cols: c_int, stream: CudaStream,
    );
    pub fn v4_copy_bufs_batched(
        d_dsts: *const *mut c_void, d_srcs: *const *const c_void, d_bytes: *const usize,
        n_bufs: c_int, stream: CudaStream,
    );

    pub fn v4_precompute_rope(
        d_cos: *mut f32, d_sin: *mut f32,
        max_seq: c_int, rope_dim: c_int,
        base_theta: f32, orig_max_pos: c_int, factor: f32, beta_fast: f32, beta_slow: f32,
        stream: CudaStream,
    );
    pub fn v4_embed_hc_expand(
        embed_w: *const c_void, d_tok_ids: *const i32, d_h: *mut c_void,
        b: c_int, dim: c_int, hc_mult: c_int, stream: CudaStream,
    );
    pub fn v4_hc_pre_sinkhorn(
        d_h: *const c_void, hc_fn: *const f32, hc_scale: *const f32, hc_base: *const f32,
        d_pre: *mut f32, d_post: *mut f32, d_comb: *mut f32,
        b: c_int, dim: c_int, hc_mult: c_int, sinkhorn_iters: c_int, norm_eps: f32, hc_eps: f32,
        stream: CudaStream,
    );
    pub fn v4_hc_reduce_rmsnorm(
        d_h: *const c_void, d_pre: *const f32, norm_w: *const c_void, d_out: *mut c_void,
        b: c_int, dim: c_int, hc_mult: c_int, eps: f32, stream: CudaStream,
    );
    pub fn v4_hc_post_add(
        d_x_local: *const c_void, d_rx_peer: *const c_void,
        d_h_in: *const c_void, d_h_out: *mut c_void,
        d_post: *const f32, d_comb: *const f32,
        b: c_int, dim: c_int, hc_mult: c_int, stream: CudaStream,
    );
    pub fn v4_hc_head_rmsnorm(
        d_h: *const c_void, hc_fn: *const f32, hc_scale: *const f32, hc_base: *const f32,
        norm_w: *const c_void, d_out: *mut c_void,
        b: c_int, dim: c_int, hc_mult: c_int, norm_eps: f32, hc_eps: f32, stream: CudaStream,
    );
    pub fn v4_hc_head_rmsnorm_pre(
        d_h: *const c_void, hc_fn: *const f32, hc_scale: *const f32, hc_base: *const f32,
        norm_w: *const c_void, d_out: *mut c_void, d_xpre: *mut c_void,
        b: c_int, dim: c_int, hc_mult: c_int, norm_eps: f32, hc_eps: f32, stream: CudaStream,
    );
    pub fn v4_dspark_confidence(
        d_xpre: *const c_void, d_w: *const c_void, d_markov_w1: *const c_void, d_tok_prev: *const i32,
        d_conf: *mut f32, rows: c_int, dim: c_int, rank: c_int, stream: CudaStream,
    );
    pub fn v4_hc_mean_store(
        d_h: *const c_void, d_main_hidden: *mut c_void,
        b: c_int, dim: c_int, hc_mult: c_int, slot: c_int, n_slots: c_int, stream: CudaStream,
    );
    pub fn v4_rmsnorm_bf16(
        d_in: *const c_void, norm_w: *const c_void, d_out: *mut c_void,
        b: c_int, dim: c_int, eps: f32, stream: CudaStream,
    );
    pub fn v4_fp8_b128_gemm(
        d_x: *const c_void, d_w: *const u8, d_s: *const u8, d_y: *mut c_void,
        b: c_int, n: c_int, k: c_int, accumulate: c_int, stream: CudaStream,
    );
    pub fn v4_grouped_wo_a_fp8(
        d_o: *const c_void, d_w: *const u8, d_s: *const u8, d_y: *mut c_void,
        b: c_int, g: c_int, r: c_int, d_in: c_int, stream: CudaStream,
    );
    pub fn v4_q_norm_rope(
        d_q: *mut c_void, d_cos: *const f32, d_sin: *const f32, d_pos: *const i32,
        b: c_int, n_heads: c_int, head_dim: c_int, rope_dim: c_int, eps: f32, stream: CudaStream,
    );
    pub fn v4_kv_norm_rope_store(
        d_kv: *mut c_void, kv_norm_w: *const c_void,
        d_cos: *const f32, d_sin: *const f32, d_pos: *const i32,
        d_kv_cache: *mut c_void, d_seq_ids: *const i32,
        b: c_int, head_dim: c_int, rope_dim: c_int, win_size: c_int, kv_stride_slots: c_int, eps: f32,
        stream: CudaStream,
    );
    pub fn v4_compressor_step(
        d_x: *const c_void,
        comp_wkv: *const c_void, comp_wgate: *const c_void, comp_ape: *const f32, comp_norm_w: *const c_void,
        d_cos: *const f32, d_sin: *const f32,
        d_kv_state: *mut f32, d_score_state: *mut f32, d_kv_cache: *mut c_void,
        d_pos: *const i32, d_seq_ids: *const i32,
        d_save_kv: *mut f32, d_save_sc: *mut f32,
        b: c_int, dim: c_int, head_dim: c_int, rope_dim: c_int, ratio: c_int, overlap: c_int,
        win_ring: c_int, kv_stride_slots: c_int, eps: f32, rotate: c_int, stream: CudaStream,
    );
    pub fn v4_compressor_replay_subset(
        d_saved_kv: *const f32, d_saved_sc: *const f32, d_keep_idx: *const i32,
        comp_ape: *const f32, comp_norm_w: *const c_void,
        d_cos: *const f32, d_sin: *const f32,
        d_kv_state: *mut f32, d_score_state: *mut f32, d_kv_cache: *mut c_void,
        d_pos: *const i32, d_seq_ids: *const i32,
        n_keep: c_int, head_dim: c_int, rope_dim: c_int, ratio: c_int, overlap: c_int,
        win_ring: c_int, kv_stride_slots: c_int, eps: f32, rotate: c_int, stream: CudaStream,
    );
    pub fn v4_mqa_attn_irope(
        d_q: *const c_void, d_kv_cache: *const c_void, d_attn_sink: *const f32,
        d_cos: *const f32, d_sin: *const f32,
        d_pos: *const i32, d_seq_ids: *const i32, d_seq_lens: *const i32,
        d_o: *mut c_void,
        b: c_int, n_heads: c_int, head_dim: c_int, rope_dim: c_int, win_size: c_int, win_ring: c_int, ratio: c_int, kv_stride_slots: c_int,
        d_comp_topk: *const i32, topk_k: c_int,
        stream: CudaStream,
    );
    pub fn v4_indexer_select(
        d_x_norm: *const c_void, d_qr: *const c_void,
        wq_b_w: *const u8, wq_b_s: *const u8, weights_proj: *const c_void,
        d_cos: *const f32, d_sin: *const f32,
        d_pos: *const i32, d_seq_ids: *const i32,
        d_idx_cache: *const c_void, d_q_buf: *mut c_void, d_w_buf: *mut f32, d_scores: *mut f32, d_topk: *mut i32,
        b: c_int, dim: c_int, q_lora: c_int, n_heads: c_int, head_dim: c_int, rope_dim: c_int, ratio: c_int, topk_k: c_int,
        idx_stride: c_int, score_stride: c_int, score_rows: c_int, stream: CudaStream,
    );
    pub fn v4_dspark_attn_irope(
        d_q: *const c_void, d_kv_cache: *const c_void, d_draft_kv: *const c_void, d_attn_sink: *const f32,
        d_cos: *const f32, d_sin: *const f32,
        d_draft_pos: *const i32, d_main_pos: *const i32, d_seq_ids: *const i32,
        d_o: *mut c_void,
        b_seq: c_int, blk: c_int, n_heads: c_int, head_dim: c_int, rope_dim: c_int, win_size: c_int, kv_stride_slots: c_int,
        stream: CudaStream,
    );
    pub fn v4_moe_gate(
        d_x: *const c_void, gate_w: *const c_void, gate_bias: *const f32, tid2eid: *const i64,
        d_tok_ids: *const i32, d_top_ids: *mut i32, d_top_weights: *mut f32,
        b: c_int, dim: c_int, n_experts: c_int, topk: c_int, route_scale: f32, is_hash: c_int,
        stream: CudaStream,
    );
    pub fn v4_bf16_to_fp16(d_in: *const c_void, d_out: *mut c_void, n: c_int, stream: CudaStream);
    pub fn v4_shared_fp8_w13_swiglu(
        d_x: *const c_void,
        w1: *const u8, s1: *const u8, w3: *const u8, s3: *const u8,
        d_inter: *mut c_void,
        b: c_int, inter_local: c_int, dim: c_int, swiglu_limit: f32, stream: CudaStream,
    );
    pub fn v4_moe_fp4_w13_swiglu(
        d_x_fp16: *const c_void,
        w1_base: *const u8, s1_base: *const u8, w3_base: *const u8, s3_base: *const u8,
        d_top_ids: *const i32, d_top_weights: *const f32,
        d_inter_fp16: *mut c_void,
        b: c_int, topk: c_int, inter_local: c_int, dim: c_int, swiglu_limit: f32,
        stream: CudaStream,
    );
    pub fn v4_moe_fp4_w2_add(
        d_inter_fp16: *const c_void,
        w2_base: *const u8, s2_base: *const u8,
        d_top_ids: *const i32, d_out_bf16: *mut c_void,
        b: c_int, topk: c_int, dim: c_int, inter_local: c_int,
        stream: CudaStream,
    );
    pub fn v4_bf16_lm_head(
        d_x: *const c_void, d_head_w: *const c_void,
        d_logits: *mut f32, d_max_val: *mut f32, d_max_idx: *mut i32,
        b: c_int, local_vocab: c_int, dim: c_int, stream: CudaStream,
    );
    pub fn v4_fp8_lm_head(
        d_x: *const c_void, d_head_w: *const u8, d_head_s: *const f32,
        d_logits: *mut f32, d_max_val: *mut f32, d_max_idx: *mut i32,
        b: c_int, local_vocab: c_int, dim: c_int, stream: CudaStream,
    );
    pub fn v4_dspark_markov_add_argmax(
        d_markov_w1: *const c_void, d_markov_w2: *const c_void, tok_id: i32,
        d_logits: *mut f32, d_max_val: *mut f32, d_max_idx: *mut i32,
        local_vocab: c_int, rank: c_int, stream: CudaStream,
    );
    pub fn v4_dspark_markov_add_argmax_batch(
        d_markov_w1: *const c_void, d_markov_w2: *const c_void,
        h_tok_ids: *const i32, d_logits_base: *mut f32,
        blk: c_int, step_in_blk: c_int, b_seq: c_int,
        d_max_val: *mut f32, d_max_idx: *mut i32,
        local_vocab: c_int, rank: c_int, stream: CudaStream,
    );
    pub fn v4_topk_lse_f32(
        d_logits: *const f32, d_inv_temps: *const f32,
        d_top_vals: *mut f32, d_top_idxs: *mut i32, d_lse: *mut f32,
        b: c_int, local_vocab: c_int, k: c_int, stream: CudaStream,
    );
}
