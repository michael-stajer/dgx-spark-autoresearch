//! Synthetic V4 generation through learned compressed circular attention and MoE.
use crate::{floats, hc, layer, projections, size};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
const DIM: usize = 128;
fn hc_phase(parameters: &Value, input: &Value, rows: usize) -> Value {
    let mut v = parameters.clone();
    v["hc_input"] = input.clone();
    v["branch"] = json!(vec![0f32; rows * DIM]);
    v
}
pub fn run(v: &Value, rows: usize, n: usize) -> Result<Value> {
    ensure!(n == DIM, "tiny generator width128 only");
    let steps = size(v, "steps", 1, 4)?;
    let start = size(v, "position", 0, 508)?;
    let m = &v["model"];
    let mut state = v["attention_state"].clone();
    let ratio = size(&m["attn"], "ratio", 4, 128)?;
    ensure!([4, 128].contains(&ratio), "compressed tiny ratio4/128 only");
    let native = crate::position_config::native(v)?;
    let generated;
    let freq = if native {
        ensure!(
            v.get("frequencies").is_none(),
            "native frequency mode rejects supplied step frequencies"
        );
        generated = (start..start + steps)
            .map(|position| crate::position_config::step(position, ratio))
            .collect::<Result<Vec<_>>>()?;
        &generated
    } else {
        let f = v["frequencies"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("step frequencies required"))?;
        ensure!(f.len() == steps, "step frequency count");
        f
    };
    let initial = v["tokens"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("initial tokens required"))?;
    ensure!(initial.len() == rows, "token batch shape");
    let mut tokens: Vec<usize> = initial
        .iter()
        .map(|t| {
            let t = t
                .as_u64()
                .ok_or_else(|| anyhow::anyhow!("integer token required"))?;
            ensure!(t < 16, "token outside vocab16");
            Ok(t as usize)
        })
        .collect::<Result<_>>()?;
    let embed = floats(&m["embedding"], 16 * DIM)?;
    ensure!(
        embed.iter().all(|a| a.abs() <= 1.),
        "embedding magnitude too large"
    );
    let head = floats(&m["lm_head"], 16 * DIM)?;
    ensure!(
        head.iter().all(|a| a.abs() <= 1.),
        "head magnitude too large"
    );
    let hash = m["hash_table"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("hash table required"))?;
    ensure!(hash.len() == 16 * 6, "hash table shape");
    for value in hash {
        ensure!(
            value.as_u64().is_some_and(|v| v < 256),
            "hash ID out of range"
        );
    }
    let head_fn = floats(&m["head_fn"], 4 * 4 * DIM)?;
    let head_base = floats(&m["head_base"], 4)?;
    let head_scale = m["head_scale"]
        .as_f64()
        .ok_or_else(|| anyhow::anyhow!("head scale required"))? as f32;
    ensure!(
        head_scale.is_finite() && head_scale.abs() <= 10.,
        "head scale bounds"
    );
    let mut fn_padded = head_fn;
    fn_padded.resize(24 * 4 * DIM, 0.);
    let mut base_padded = head_base;
    base_padded.resize(24, 0.);
    let head_params = json!({"hc_weight":fn_padded,"hc_base":base_padded,"hc_scale":[head_scale,0.,0.],"norm_weight":m["final_norm"]});
    let mut attention_trace = Vec::new();
    let mut generated = vec![Vec::<usize>::new(); rows];
    let mut trace = Vec::<f32>::new();
    for step in 0..steps {
        let position = start + step;
        let mut hidden = Vec::with_capacity(rows * 4 * DIM);
        for token in &tokens {
            for _ in 0..4 {
                hidden.extend_from_slice(&embed[token * DIM..(token + 1) * DIM]);
            }
        }
        let mut phase = hc_phase(&m["hc_attn"], &json!(hidden), rows);
        let before = hc::run(&phase, rows, DIM)?;
        let mut attn = m["attn"].clone();
        attn["mode"] = json!(20);
        attn["position"] = json!(position);
        attn["input"] = before["normalized"].clone();
        attn["frequencies"] = freq[step]["query"].clone();
        attn["window_cache"] = state["window_cache"].clone();
        attn["compressed_cache"] = state["compressed_cache"].clone();
        attn["compressor"]["state_kv"] = state["compression_state"]["state_kv"].clone();
        attn["compressor"]["state_score"] = state["compression_state"]["state_score"].clone();
        attn["compressor"]["frequencies"] = freq[step]["compressed"].clone();
        if ratio == 4 {
            attn["indexer_cache"] = state["indexer_cache"].clone();
            attn["indexer"]["compressor"]["state_kv"] = state["indexer_state"]["state_kv"].clone();
            attn["indexer"]["compressor"]["state_score"] =
                state["indexer_state"]["state_score"].clone();
            attn["indexer"]["compressor"]["frequencies"] = freq[step]["compressed"].clone();
        }
        let attended = projections::run(&attn, rows, DIM)?;
        state = attended.clone();
        attention_trace.push(attended.clone());
        phase["branch"] = attended["output"].clone();
        let after = hc::run(&phase, rows, DIM)?;
        let mut ffn = m["ffn"].clone();
        ffn["hc_input"] = after["output"].clone();
        let hash_ids: Vec<Value> = tokens
            .iter()
            .flat_map(|t| hash[t * 6..(t + 1) * 6].iter().cloned())
            .collect();
        ffn["hash_ids"] = json!(hash_ids);
        if let Some(worker) = v.get("worker") {
            ffn["worker"] = worker.clone();
        }
        let feed = hc::ffn(&ffn, rows, DIM)?;
        let state = hc::run(&hc_phase(&head_params, &feed["output"], rows), rows, DIM)?;
        let normalized = floats(&state["normalized"], rows * DIM)?;
        let logits = layer::op(6, &normalized, &head, &[], &[], &[], rows, 16, DIM)?;
        for r in 0..rows {
            let mut best = 0;
            for t in 1..16 {
                if logits[r * 16 + t] > logits[r * 16 + best] {
                    best = t;
                }
            }
            tokens[r] = best;
            generated[r].push(best);
        }
        trace.extend_from_slice(&logits);
    }
    Ok(
        json!({"tokens":generated,"logits":trace,"attention_trace":attention_trace,
        "attention_state":state,"synthetic_tiny_generation":true,"layers":1,"hidden_size":128,
        "vocab_size":16,"compressed_layers":1,"supplied_frequencies":!native,"native_frequencies":native,
        "two_host_experts":v.get("worker").is_some(),"distributed_attention":false,
        "full_production_model":false,"http_serving":false}),
    )
}
