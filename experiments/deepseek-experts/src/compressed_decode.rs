//! Learned compressed circular decode composition. Bounded correctness scaffolding.
use crate::{circular, compressor, floats, indexer, size};
use anyhow::{Result, ensure};
use serde_json::{Value, json};

fn append_cache(
    old: &Value,
    state: &Value,
    rows: usize,
    dim: usize,
    before: usize,
    after: usize,
) -> Result<Vec<f32>> {
    let previous = floats(old, rows * before * dim)?;
    ensure!(
        previous.iter().all(|x| x.abs() <= 100.),
        "compressed cache magnitude outside bounds"
    );
    let new = floats(&state["cache"], rows * (after - before) * dim)?;
    let mut cache = Vec::with_capacity(rows * after * dim);
    for r in 0..rows {
        cache.extend_from_slice(&previous[r * before * dim..(r + 1) * before * dim]);
        cache.extend_from_slice(&new[r * (after - before) * dim..(r + 1) * (after - before) * dim]);
    }
    Ok(cache)
}

fn compress(
    param: &Value,
    rows: usize,
    dim: usize,
    hidden: usize,
    position: usize,
    ratio: usize,
    rotate: bool,
    x: &[f32],
) -> Result<Value> {
    ensure!(
        param["ratio"] == ratio && param["rotate"] == rotate,
        "compressor ratio/rotation mismatch"
    );
    let mut req = param.clone();
    req["input_dim"] = json!(hidden);
    req["position"] = json!(position);
    req["seq"] = json!(1);
    req["input"] = json!(x);
    compressor::run(&req, rows, dim, true)
}

pub fn run(
    v: &Value,
    rows: usize,
    hidden: usize,
    dim: usize,
    x: &[f32],
    qr: &[f32],
    q: &[f32],
    kv: &[f32],
) -> Result<Value> {
    let position = size(v, "position", 0, 511)?;
    let ratio = size(v, "ratio", 4, 128)?;
    ensure!([4, 128].contains(&ratio), "unsupported compression ratio");
    let before = position / ratio;
    let after = (position + 1) / ratio;
    let state = compress(
        &v["compressor"],
        rows,
        dim,
        hidden,
        position,
        ratio,
        false,
        x,
    )?;
    let cache = append_cache(&v["compressed_cache"], &state, rows, dim, before, after)?;
    // Circular attention needs state and activations, never the projection weights.
    let mut req = json!({"heads":v["heads"],"position":position,"ratio":ratio,
        "window_cache":v["window_cache"],"new_kv":kv,"q":q,"sink":v["sink"],
        "softmax_scale":(dim as f32).sqrt().recip(),"compressed_cache":cache});
    let mut index_state = json!(null);
    let mut index_cache = json!([]);
    let mut selection = json!(null);
    if ratio == 4 {
        index_state = compress(
            &v["indexer"]["compressor"],
            rows,
            128,
            hidden,
            position,
            4,
            true,
            x,
        )?;
        index_cache = json!(append_cache(
            &v["indexer_cache"],
            &index_state,
            rows,
            128,
            before,
            after
        )?);
        let selected = size(&v["indexer"], "index_topk", 1, 512)?.min(after);
        let mut index = v["indexer"].clone();
        index["input"] = json!(x);
        index["qr"] = json!(qr);
        index["rank"] = v["query_rank"].clone();
        index["frequencies"] = v["frequencies"].clone();
        index["slots"] = json!(after);
        index["top"] = json!(selected);
        index["offset"] = json!(0);
        index["visible"] = json!(vec![after; rows]);
        index["kv"] = index_cache.clone();
        selection = indexer::learned(&index, rows, hidden)?;
        req["selected"] = json!(selected);
        req["compressed_indices"] = selection["indices"].clone();
    }
    let mut result = circular::run(&req, rows, dim)?;
    result["compression_state"] = state;
    result["compressed_cache"] = json!(cache);
    result["indexer_state"] = index_state;
    result["indexer_cache"] = index_cache;
    result["selection"] = selection;
    Ok(result)
}
