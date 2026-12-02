//! Bounded learned indexer fixture. Distributed score reduction remains separate.
use crate::{bytes, floats, layer, size};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
unsafe extern "C" {
    fn index_scores_fixture(
        q: *const f32,
        kv: *const f32,
        weights: *const f32,
        output: *mut f32,
        rows: i32,
        heads: i32,
        slots: i32,
    ) -> i32;
}
fn bounded(v: &Value, count: usize) -> Result<Vec<f32>> {
    let x = floats(v, count)?;
    ensure!(
        x.iter().all(|a| a.abs() <= 100.),
        "indexer magnitude outside bounds"
    );
    Ok(x)
}
pub fn run(v: &Value, rows: usize, dim: usize, select: bool) -> Result<Value> {
    ensure!(dim == 128, "indexer width128 only");
    let heads = size(v, "heads", 1, 64)?;
    let input = bounded(&v["input"], rows * heads * dim)?;
    let rotated = layer::op(7, &input, &[], &[], &[], &[], rows * heads, dim, 0)?;
    if !select {
        return Ok(json!({"output":rotated,"full_model":false}));
    }
    let slots = size(v, "slots", 1, 512)?;
    let top = size(v, "top", 1, slots)?;
    let offset = size(v, "offset", 0, 512)?;
    let kv = bounded(&v["kv"], rows * slots * dim)?;
    let weights = bounded(&v["scaled_weights"], rows * heads)?;
    let visible = v["visible"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("visible counts required"))?;
    ensure!(visible.len() == rows, "visible counts shape");
    let visible = visible
        .iter()
        .map(|x| {
            let n = x
                .as_u64()
                .ok_or_else(|| anyhow::anyhow!("integer count required"))?;
            ensure!(n <= slots as u64, "visible count outside cache");
            Ok(n as usize)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut scores = vec![0.; rows * slots];
    let status = unsafe {
        index_scores_fixture(
            rotated.as_ptr(),
            kv.as_ptr(),
            weights.as_ptr(),
            scores.as_mut_ptr(),
            rows as i32,
            heads as i32,
            slots as i32,
        )
    };
    ensure!(status == 0, "indexer CUDA error{status}");
    ensure!(
        scores.iter().all(|a| a.is_finite()),
        "nonfinite indexer scores"
    );
    let mut indices = Vec::new();
    for r in 0..rows {
        let mut ids: Vec<usize> = (0..visible[r]).collect();
        ids.sort_by(|a, b| {
            scores[r * slots + *b]
                .total_cmp(&scores[r * slots + *a])
                .then(a.cmp(b))
        });
        for k in 0..top {
            indices.push(if k < ids.len() {
                (ids[k] + offset) as i32
            } else {
                -1
            });
        }
    }
    Ok(
        json!({"query":rotated,"scores":scores,"indices":indices,"full_model":false,
        "learned_projections":false,"distributed_indexer":false,"tie_policy":"ascending ID"}),
    )
}

/// Reduced learned indexer with the checkpoint precision order. Cache is chronological.
pub fn learned(v: &Value, rows: usize, input_dim: usize) -> Result<Value> {
    ensure!(
        input_dim >= 128 && input_dim <= 4096 && input_dim % 128 == 0,
        "indexer input width must be a multiple of128 through4096"
    );
    let heads = size(v, "heads", 1, 64)?;
    let rank = size(v, "rank", 128, 1024)?;
    ensure!(rank % 128 == 0, "query rank must be divisible by128");
    let x = bounded(&v["input"], rows * input_dim)?;
    let qr = bounded(&v["qr"], rows * rank)?;
    let width = heads * 128;
    let codes = bytes(&v["wqb"]["weight"], width * rank)?;
    let scales = bytes(&v["wqb"]["scale"], heads * rank / 128)?;
    ensure!(
        codes.iter().all(|b| b & 127 != 127) && scales.iter().all(|b| (95..=159).contains(b)),
        "invalid indexer FP8 weights/scales"
    );
    let projection = layer::op(0, &qr, &[], &codes, &scales, &[], rows, width, rank)?;
    let frequencies = floats(&v["frequencies"], 64)?;
    ensure!(
        frequencies.iter().all(|x| x.abs() <= 1.),
        "invalid indexer frequencies"
    );
    let rope = layer::op(
        4,
        &projection,
        &[],
        &[],
        &[],
        &frequencies,
        rows * heads,
        128,
        0,
    )?;
    let weights = bounded(&v["weights_proj"], heads * input_dim)?;
    let projected = layer::op(1, &x, &weights, &[], &[], &[], rows, heads, input_dim)?;
    let scale = (128f64).sqrt().recip() * (heads as f64).sqrt().recip();
    let scaled = layer::op(
        8,
        &projected,
        &[],
        &[],
        &[],
        &[scale as f32],
        rows,
        heads,
        0,
    )?;
    let slots = size(v, "slots", 0, 128)?;
    let mut out = if slots == 0 {
        ensure!(
            v["kv"].as_array().is_some_and(|a| a.is_empty()),
            "empty cache required"
        );
        ensure!(size(v, "top", 0, 0)? == 0, "empty selection required");
        ensure!(
            v["visible"]
                .as_array()
                .is_some_and(|a| a.len() == rows && a.iter().all(|x| x.as_u64() == Some(0))),
            "empty visibility required"
        );
        json!({"query":layer::op(7, &rope, &[], &[], &[], &[], rows * heads, 128, 0)?, "scores":[],"indices":[],"full_model":false})
    } else {
        let mut request = v.clone();
        request["input"] = json!(rope);
        request["scaled_weights"] = json!(scaled);
        run(&request, rows, 128, true)?
    };
    out["query_projection"] = json!(projection);
    out["query_rope"] = json!(rope);
    out["projected_weights"] = json!(projected);
    out["scaled_weights"] = json!(scaled);
    out["learned_projections"] = json!(true);
    out["indexer_rope"] = json!(true);
    Ok(out)
}
