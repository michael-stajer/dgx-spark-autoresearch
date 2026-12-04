use std::fs;
use std::path::Path;
use crate::json::parse_json;

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub dim: usize,
    pub n_layers: usize,
    pub n_hash_layers: usize,
    pub n_mtp_layers: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub rope_head_dim: usize,
    pub q_lora_rank: usize,
    pub o_lora_rank: usize,
    pub o_groups: usize,
    pub n_routed_experts: usize,
    pub n_activated_experts: usize,
    pub moe_inter_dim: usize,
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub norm_eps: f32,
    pub routed_scaling_factor: f32,
    pub swiglu_limit: f32,
    pub sliding_window: usize,
    pub rope_theta: f32,
    pub compress_rope_theta: f32,
    pub rope_factor: f32,
    pub rope_beta_fast: f32,
    pub rope_beta_slow: f32,
    pub rope_orig_max_pos: usize,
    pub compress_ratios: Vec<usize>,
    pub dspark_block_size: usize,
    pub dspark_noise_token_id: i32,
    pub dspark_target_layer_ids: Vec<usize>,
    pub dspark_markov_rank: usize,
}

impl ModelConfig {
    pub fn load(model_dir: &Path) -> Result<Self, String> {
        let txt = fs::read_to_string(model_dir.join("config.json")).map_err(|e| e.to_string())?;
        let j = parse_json(&txt)?;
        let get_u = |k: &str, d: usize| j.get(k).and_then(|v| v.as_usize()).unwrap_or(d);
        let get_f = |k: &str, d: f32| j.get(k).and_then(|v| v.as_f64()).map(|x| x as f32).unwrap_or(d);

        let rs = j.get("rope_scaling");
        let compress_ratios: Vec<usize> = j.get("compress_ratios")
            .and_then(|v| v.as_arr())
            .map(|a| a.iter().filter_map(|x| x.as_usize()).collect())
            .unwrap_or_default();
        let dspark_target_layer_ids: Vec<usize> = j.get("dspark_target_layer_ids")
            .and_then(|v| v.as_arr())
            .map(|a| a.iter().filter_map(|x| x.as_usize()).collect())
            .unwrap_or_else(|| vec![40, 41, 42]);

        Ok(Self {
            vocab_size: get_u("vocab_size", 129280),
            dim: get_u("hidden_size", 4096),
            n_layers: get_u("num_hidden_layers", 43),
            n_hash_layers: get_u("num_hash_layers", 3),
            n_mtp_layers: 3,
            n_heads: get_u("num_attention_heads", 64),
            head_dim: get_u("head_dim", 512),
            rope_head_dim: get_u("qk_rope_head_dim", 64),
            q_lora_rank: get_u("q_lora_rank", 1024),
            o_lora_rank: get_u("o_lora_rank", 1024),
            o_groups: get_u("o_groups", 8),
            n_routed_experts: get_u("n_routed_experts", 256),
            n_activated_experts: get_u("num_experts_per_tok", 6),
            moe_inter_dim: get_u("moe_intermediate_size", 2048),
            hc_mult: get_u("hc_mult", 4),
            hc_sinkhorn_iters: get_u("hc_sinkhorn_iters", 20),
            hc_eps: get_f("hc_eps", 1e-6),
            norm_eps: get_f("rms_norm_eps", 1e-6),
            routed_scaling_factor: get_f("routed_scaling_factor", 1.5),
            swiglu_limit: get_f("swiglu_limit", 10.0),
            sliding_window: get_u("sliding_window", 128),
            rope_theta: get_f("rope_theta", 10000.0),
            compress_rope_theta: get_f("compress_rope_theta", 160000.0),
            rope_factor: rs.and_then(|r| r.get("factor")).and_then(|v| v.as_f64()).unwrap_or(16.0) as f32,
            rope_beta_fast: rs.and_then(|r| r.get("beta_fast")).and_then(|v| v.as_f64()).unwrap_or(32.0) as f32,
            rope_beta_slow: rs.and_then(|r| r.get("beta_slow")).and_then(|v| v.as_f64()).unwrap_or(1.0) as f32,
            rope_orig_max_pos: rs.and_then(|r| r.get("original_max_position_embeddings")).and_then(|v| v.as_usize()).unwrap_or(65536),
            compress_ratios,
            dspark_block_size: get_u("dspark_block_size", 5),
            dspark_noise_token_id: get_u("dspark_noise_token_id", 128799) as i32,
            dspark_target_layer_ids,
            dspark_markov_rank: get_u("dspark_markov_rank", 256),
        })
    }
}
