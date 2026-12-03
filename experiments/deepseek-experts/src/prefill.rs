//! Bounded teacher-forced prompt ingestion before synthetic V4 generation.
//! Serial prefill is a correctness path, not an optimized full-model runtime.
use crate::{compressed_tiny, size};
use anyhow::{Result, ensure};
use serde_json::{Value, json};

fn prompts(v: &Value, rows: usize) -> Result<Vec<Vec<u64>>> {
    let batch = v["prompt_tokens"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("prompt token batch required"))?;
    ensure!(batch.len() == rows, "prompt batch shape");
    let mut result = Vec::new();
    for sequence in batch {
        let sequence = sequence
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("prompt sequence required"))?;
        ensure!(
            (1..=8).contains(&sequence.len()),
            "prompt length1..8 required"
        );
        let mut tokens = Vec::new();
        for token in sequence {
            let token = token
                .as_u64()
                .ok_or_else(|| anyhow::anyhow!("integer prompt token required"))?;
            ensure!(token < 16, "prompt token outside vocab16");
            tokens.push(token);
        }
        ensure!(
            result
                .first()
                .is_none_or(|s: &Vec<u64>| s.len() == tokens.len()),
            "equal prompt lengths required"
        );
        result.push(tokens);
    }
    Ok(result)
}

pub fn run(v: &Value, rows: usize, n: usize) -> Result<Value> {
    ensure!(n == 128, "tiny prefill width128 only");
    let sequences = prompts(v, rows)?;
    let steps = size(v, "steps", 1, 4)?;
    for field in [
        "tokens",
        "position",
        "attention_state",
        "frequencies",
        "native_frequencies",
    ] {
        ensure!(v.get(field).is_none(), "prefill owns field {field}");
    }
    let ratio = size(&v["model"]["attn"], "ratio", 4, 128)?;
    ensure!([4, 128].contains(&ratio), "prefill ratio4/128 only");
    let dim = size(&v["model"]["attn"], "head_dim", 128, 512)?;
    ensure!([128, 512].contains(&dim), "prefill head dims128/512 only");
    let slots = if ratio == 4 { 8 } else { 128 };
    let width = if ratio == 4 { 2 * dim } else { dim };
    let mut state = json!({"window_cache":vec![0f32; rows*128*dim],
        "compressed_cache":[], "compression_state":{
            "state_kv":vec![0f32;rows*slots*width],
            "state_score":vec![0f32;rows*slots*width]},
        "indexer_cache":[], "indexer_state":null});
    if ratio == 4 {
        state["indexer_state"] = json!({"state_kv":vec![0f32;rows*8*256],
            "state_score":vec![0f32;rows*8*256]});
    }
    let length = sequences[0].len();
    let mut prefill_logits = Vec::new();
    let mut prefill_trace = Vec::new();
    let mut req = json!({"model":v["model"],"native_frequencies":true});
    if let Some(worker) = v.get("worker") {
        req["worker"] = worker.clone();
    }
    for position in 0..length {
        req["tokens"] = json!(sequences.iter().map(|s| s[position]).collect::<Vec<_>>());
        req["position"] = json!(position);
        req["steps"] = json!(if position + 1 == length { steps } else { 1 });
        req["attention_state"] = state;
        let mut result = compressed_tiny::run(&req, rows, n)?;
        if position + 1 == length {
            result["prefill_logits"] = json!(prefill_logits);
            result["prefill_trace"] = json!(prefill_trace);
            result["prompt_tokens_per_sequence"] = json!(length);
            result["prompt_tokens_total"] = json!(rows * length);
            result["serial_prefill"] = json!(true);
            result["empty_initial_cache"] = json!(true);
            return Ok(result);
        }
        prefill_logits.push(result["logits"].take());
        prefill_trace.push(result["attention_trace"].take());
        state = result["attention_state"].take();
    }
    unreachable!()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn validates_prompt_batch_before_execution() {
        for prompt in [
            json!([]),
            json!([[]]),
            json!([[16]]),
            json!([[-1]]),
            json!([[1.5]]),
            json!([[true]]),
            json!([[1, 2, 3, 4, 5, 6, 7, 8, 9]]),
        ] {
            assert!(prompts(&json!({"prompt_tokens":prompt}), 1).is_err());
        }
        assert!(prompts(&json!({"prompt_tokens":[[1],[2,3]]}), 2).is_err());
        assert_eq!(
            prompts(&json!({"prompt_tokens":[[1,2],[3,4]]}), 2).unwrap(),
            vec![vec![1, 2], vec![3, 4]]
        );
    }
}
