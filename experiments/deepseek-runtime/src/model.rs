//! Exact V4 Flash backbone contract. DSpark/MTP tensors are catalogued but not loaded.
use crate::checkpoint::{Catalog, Dtype, fp4_logical_shape};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::BTreeSet;
#[derive(Debug, Serialize)]
pub struct Backbone {
    pub layer_bytes: Vec<u64>,
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub required_tensors: usize,
    pub required_bytes: u64,
    pub auxiliary_tensors: usize,
    pub auxiliary_bytes: u64,
    pub compression_ratios: Vec<u64>,
    pub hash_layers: usize,
}
pub fn ratio(layer: usize) -> u64 {
    if layer < 2 {
        0
    } else if layer % 2 == 0 {
        4
    } else {
        128
    }
}
pub fn validate_config(c: &Value) -> Result<()> {
    for (key, want) in [
        ("model_type", json!("deepseek_v4")),
        ("architectures", json!(["DeepseekV4ForCausalLM"])),
        ("hidden_size", json!(4096)),
        ("num_hidden_layers", json!(43)),
        ("vocab_size", json!(129280)),
        ("num_attention_heads", json!(64)),
        ("num_key_value_heads", json!(1)),
        ("head_dim", json!(512)),
        ("qk_rope_head_dim", json!(64)),
        ("q_lora_rank", json!(1024)),
        ("o_groups", json!(8)),
        ("o_lora_rank", json!(1024)),
        ("n_routed_experts", json!(256)),
        ("num_experts_per_tok", json!(6)),
        ("n_shared_experts", json!(1)),
        ("moe_intermediate_size", json!(2048)),
        ("num_hash_layers", json!(3)),
        ("expert_dtype", json!("fp4")),
        ("rms_norm_eps", json!(1e-6)),
        ("hc_mult", json!(4)),
        ("hc_sinkhorn_iters", json!(20)),
        ("hc_eps", json!(1e-6)),
        ("scoring_func", json!("sqrtsoftplus")),
        ("routed_scaling_factor", json!(1.5)),
        ("swiglu_limit", json!(10.0)),
        ("sliding_window", json!(128)),
        ("torch_dtype", json!("bfloat16")),
        ("tie_word_embeddings", json!(false)),
        ("attention_bias", json!(false)),
        ("norm_topk_prob", json!(true)),
        ("topk_method", json!("noaux_tc")),
        ("hidden_act", json!("silu")),
        ("max_position_embeddings", json!(1048576)),
        ("rope_theta", json!(10000)),
        ("compress_rope_theta", json!(160000)),
        ("bos_token_id", json!(0)),
        ("eos_token_id", json!(1)),
    ] {
        ensure!(c[key] == want, "unsupported V4 configuration: {key}");
    }
    let ratios = c["compress_ratios"]
        .as_array()
        .context("compression ratios missing")?;
    ensure!(ratios.len() >= 43, "missing backbone compression ratios");
    for (i, v) in ratios.iter().take(43).enumerate() {
        ensure!(*v == json!(ratio(i)), "compression mismatch at layer{i}");
    }
    for (key, want) in [
        ("activation_scheme", json!("dynamic")),
        ("fmt", json!("e4m3")),
        ("quant_method", json!("fp8")),
        ("scale_fmt", json!("ue8m0")),
        ("weight_block_size", json!([128, 128])),
    ] {
        ensure!(
            c["quantization_config"][key] == want,
            "unsupported quantization: {key}"
        );
    }
    for (key, want) in [
        ("type", json!("yarn")),
        ("factor", json!(16)),
        ("original_max_position_embeddings", json!(65536)),
        ("beta_fast", json!(32)),
        ("beta_slow", json!(1)),
    ] {
        ensure!(c["rope_scaling"][key] == want, "unsupported rope: {key}");
    }
    for (key, want) in [
        ("index_n_heads", 64),
        ("index_head_dim", 128),
        ("index_topk", 512),
    ] {
        ensure!(c[key] == want, "unsupported indexer: {key}");
    }
    Ok(())
}
struct Requirements<'a> {
    c: &'a Catalog,
    keys: BTreeSet<String>,
}
impl Requirements<'_> {
    fn add(&mut self, key: String, d: Dtype, shape: &[u64]) -> Result<()> {
        self.c.require(&key, d, shape)?;
        ensure!(self.keys.insert(key), "duplicate schema key");
        Ok(())
    }
    fn fp8(&mut self, p: &str, out: u64, input: u64) -> Result<()> {
        self.add(format!("{p}.weight"), Dtype::Fp8, &[out, input])?;
        self.add(
            format!("{p}.scale"),
            Dtype::E8m0,
            &[out.div_ceil(128), input.div_ceil(128)],
        )
    }
    fn fp4(&mut self, p: &str, out: u64, input: u64) -> Result<()> {
        self.add(format!("{p}.weight"), Dtype::I8, &[out, input / 2])?;
        self.add(format!("{p}.scale"), Dtype::E8m0, &[out, input / 32])?;
        ensure!(
            fp4_logical_shape(&self.c.tensors[&format!("{p}.weight")])? == [out, input],
            "FP4 logical shape mismatch"
        );
        Ok(())
    }
    fn compressor(&mut self, p: &str, ratio: u64, dim: u64) -> Result<()> {
        let width = dim * if ratio == 4 { 2 } else { 1 };
        self.add(format!("{p}.ape"), Dtype::F32, &[ratio, width])?;
        self.add(format!("{p}.norm.weight"), Dtype::BF16, &[dim])?;
        for name in ["wkv", "wgate"] {
            self.add(format!("{p}.{name}.weight"), Dtype::BF16, &[width, 4096])?;
        }
        Ok(())
    }
}
impl Backbone {
    pub fn inspect(c: &Catalog) -> Result<Self> {
        validate_config(&c.config)?;
        let mut req = Requirements {
            c,
            keys: BTreeSet::new(),
        };
        req.add("embed.weight".into(), Dtype::BF16, &[129280, 4096])?;
        let input_bytes = c.tensors["embed.weight"].bytes;
        for (k, d, s) in [
            ("head.weight", Dtype::BF16, vec![129280, 4096]),
            ("norm.weight", Dtype::BF16, vec![4096]),
            ("hc_head_fn", Dtype::F32, vec![4, 16384]),
            ("hc_head_base", Dtype::F32, vec![4]),
            ("hc_head_scale", Dtype::F32, vec![1]),
        ] {
            req.add(k.into(), d, &s)?;
        }
        let output_bytes = req
            .keys
            .iter()
            .filter(|k| k.as_str() != "embed.weight")
            .map(|k| c.tensors[k].bytes)
            .sum();
        let mut layer_bytes = Vec::new();
        for l in 0..43 {
            let prefix = format!("layers.{l}");
            let before = req.keys.len();
            for branch in ["attn", "ffn"] {
                req.add(
                    format!("{prefix}.{branch}_norm.weight"),
                    Dtype::BF16,
                    &[4096],
                )?;
                req.add(format!("{prefix}.hc_{branch}_fn"), Dtype::F32, &[24, 16384])?;
                req.add(format!("{prefix}.hc_{branch}_base"), Dtype::F32, &[24])?;
                req.add(format!("{prefix}.hc_{branch}_scale"), Dtype::F32, &[3])?;
            }
            let a = format!("{prefix}.attn");
            req.add(format!("{a}.attn_sink"), Dtype::F32, &[64])?;
            req.add(format!("{a}.q_norm.weight"), Dtype::BF16, &[1024])?;
            req.add(format!("{a}.kv_norm.weight"), Dtype::BF16, &[512])?;
            for (name, out, input) in [
                ("wq_a", 1024, 4096),
                ("wq_b", 32768, 1024),
                ("wkv", 512, 4096),
                ("wo_a", 8192, 4096),
                ("wo_b", 4096, 8192),
            ] {
                req.fp8(&format!("{a}.{name}"), out, input)?;
            }
            let r = ratio(l);
            if r != 0 {
                req.compressor(&format!("{a}.compressor"), r, 512)?;
            }
            if r == 4 {
                let p = format!("{a}.indexer");
                req.fp8(&format!("{p}.wq_b"), 8192, 1024)?;
                req.add(format!("{p}.weights_proj.weight"), Dtype::BF16, &[64, 4096])?;
                req.compressor(&format!("{p}.compressor"), 4, 128)?;
            }
            let f = format!("{prefix}.ffn");
            req.add(format!("{f}.gate.weight"), Dtype::BF16, &[256, 4096])?;
            if l < 3 {
                req.add(format!("{f}.gate.tid2eid"), Dtype::I64, &[129280, 6])?;
            } else {
                req.add(format!("{f}.gate.bias"), Dtype::F32, &[256])?;
            }
            for (w, out, input) in [("w1", 2048, 4096), ("w2", 4096, 2048), ("w3", 2048, 4096)] {
                req.fp8(&format!("{f}.shared_experts.{w}"), out, input)?;
                for e in 0..256 {
                    req.fp4(&format!("{f}.experts.{e}.{w}"), out, input)?;
                }
            }
            ensure!(req.keys.len() > before, "empty block schema");
            layer_bytes.push(
                req.keys
                    .iter()
                    .filter(|k| k.starts_with(&format!("{prefix}.")))
                    .map(|k| c.tensors[k].bytes)
                    .sum(),
            );
        }
        let mut auxiliary_tensors = 0;
        let mut auxiliary_bytes = 0;
        for (key, t) in &c.tensors {
            if !req.keys.contains(key) {
                ensure!(key.starts_with("mtp."), "unexpected backbone tensor: {key}");
                auxiliary_tensors += 1;
                auxiliary_bytes += t.bytes;
            }
        }
        let required_bytes = req.keys.iter().map(|k| c.tensors[k].bytes).sum();
        Ok(Self {
            layer_bytes,
            input_bytes,
            output_bytes,
            required_tensors: req.keys.len(),
            required_bytes,
            auxiliary_tensors,
            auxiliary_bytes,
            compression_ratios: (0..43).map(ratio).collect(),
            hash_layers: 3,
        })
    }
}
#[derive(Debug, Serialize, PartialEq, Eq)]
pub struct RankPlan {
    pub rank: usize,
    pub layer_start: usize,
    pub layer_end: usize,
    pub weights_bytes: u64,
    pub cache_bytes: u64,
    pub fixed_reserve_bytes: u64,
    pub total_budget_bytes: u64,
}
impl Backbone {
    /// Exact contiguous minimax partition, including embedding/head and per-layer cache state.
    pub fn plan(
        &self,
        ranks: usize,
        context: u64,
        batch: u64,
        reserve: u64,
    ) -> Result<Vec<RankPlan>> {
        let n = self.layer_bytes.len();
        ensure!(
            (1..=n.min(8)).contains(&ranks),
            "rank count1..8 and at least one block each"
        );
        ensure!(
            (1..=1048576).contains(&context) && (1..=8).contains(&batch),
            "invalid context/batch"
        );
        let caches = self
            .compression_ratios
            .iter()
            .map(|r| {
                // BF16 window/learned-compressed KV, BF16 rotated index keys, FP32 compression state.
                let window = 128 * 512 * 2;
                let compressed = if *r == 0 { 0 } else { context / r * 512 * 2 };
                let index = if *r == 4 { context / r * 128 * 2 } else { 0 };
                let compressor = match r {
                    4 => 8 * 1024 * 4 * 2 + 8 * 256 * 4 * 2,
                    128 => 128 * 512 * 4 * 2,
                    _ => 0,
                };
                (window + compressed + index + compressor) * batch
            })
            .collect::<Vec<_>>();
        let cost = |start: usize, end: usize| -> u64 {
            self.layer_bytes[start..end].iter().sum::<u64>()
                + caches[start..end].iter().sum::<u64>()
                + if start == 0 { self.input_bytes } else { 0 }
                + if end == n { self.output_bytes } else { 0 }
        };
        let mut dp = vec![vec![None::<(u64, usize)>; n + 1]; ranks + 1];
        dp[0][0] = Some((0, 0));
        for count in 1..=ranks {
            for end in count..=n {
                for start in count - 1..end {
                    if let Some((old, _)) = dp[count - 1][start] {
                        let score = old.max(cost(start, end));
                        if dp[count][end].is_none_or(|(best, _)| score < best) {
                            dp[count][end] = Some((score, start));
                        }
                    }
                }
            }
        }
        let mut spans = Vec::new();
        let mut end = n;
        for count in (1..=ranks).rev() {
            let start = dp[count][end].context("partition impossible")?.1;
            spans.push((start, end));
            end = start;
        }
        spans.reverse();
        spans
            .into_iter()
            .enumerate()
            .map(|(rank, (start, end))| {
                let weights = self.layer_bytes[start..end].iter().sum::<u64>()
                    + if start == 0 { self.input_bytes } else { 0 }
                    + if end == n { self.output_bytes } else { 0 };
                let cache = caches[start..end].iter().sum::<u64>();
                let total = weights
                    .checked_add(cache)
                    .and_then(|x| x.checked_add(reserve))
                    .context("budget overflow")?;
                Ok(RankPlan {
                    rank,
                    layer_start: start,
                    layer_end: end,
                    weights_bytes: weights,
                    cache_bytes: cache,
                    fixed_reserve_bytes: reserve,
                    total_budget_bytes: total,
                })
            })
            .collect()
    }
}
