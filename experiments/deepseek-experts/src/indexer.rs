//! Indexer arithmetic fixture. Learned projections and distributed reduction remain separate.
use crate::{floats, layer, size};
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
