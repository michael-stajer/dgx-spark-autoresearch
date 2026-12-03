//! V4 sparse-attention arithmetic after projections, RoPE and index construction.
use crate::{floats, size};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
unsafe extern "C" {
    fn sparse_attention_fixture(
        q: *const f32,
        kv: *const f32,
        sink: *const f32,
        ids: *const i32,
        out: *mut f32,
        rows: i32,
        heads: i32,
        dim: i32,
        slots: i32,
        top: i32,
        scale: f32,
    ) -> i32;
}
pub fn run(v: &Value, rows: usize, dim: usize) -> Result<Value> {
    ensure!(
        [64, 128, 512].contains(&dim),
        "attention dims64/128/512 only"
    );
    let heads = size(v, "heads", 1, 64)?;
    let slots = size(v, "slots", 1, 4096)?;
    let top = size(v, "top", 1, 4096)?;
    let q = floats(&v["q"], rows * heads * dim)?;
    let kv = floats(&v["kv"], rows * slots * dim)?;
    let sink = floats(&v["sink"], heads)?;
    ensure!(
        q.iter().chain(&kv).all(|x| x.abs() <= 100.),
        "attention input magnitude too large"
    );
    ensure!(
        sink.iter().all(|x| x.abs() <= 100.),
        "attention sink magnitude too large"
    );
    let scale = v["softmax_scale"]
        .as_f64()
        .ok_or_else(|| anyhow::anyhow!("softmax scale required"))? as f32;
    ensure!(
        scale.is_finite() && scale > 0. && scale <= 1.,
        "invalid softmax scale"
    );
    let ids = v["indices"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("attention indices required"))?;
    ensure!(ids.len() == rows * top, "invalid index shape");
    let ids: Vec<i32> = ids
        .iter()
        .map(|id| {
            let a = id
                .as_i64()
                .ok_or_else(|| anyhow::anyhow!("integer index required"))?;
            ensure!(a >= -1 && a < slots as i64, "index out of range");
            Ok(a as i32)
        })
        .collect::<Result<_>>()?;
    // The installed online-softmax reference requires a finite first-block maximum.
    ensure!(
        ids.chunks(top)
            .all(|r| r[..top.min(64)].iter().any(|i| *i >= 0)),
        "first attention block must contain a valid index"
    );
    let mut output = vec![0f32; rows * heads * dim];
    let status = unsafe {
        sparse_attention_fixture(
            q.as_ptr(),
            kv.as_ptr(),
            sink.as_ptr(),
            ids.as_ptr(),
            output.as_mut_ptr(),
            rows as i32,
            heads as i32,
            dim as i32,
            slots as i32,
            top as i32,
            scale,
        )
    };
    ensure!(status == 0, "attention CUDA error {status}");
    ensure!(
        output.iter().all(|x| x.is_finite()),
        "nonfinite attention output"
    );
    Ok(
        json!({"output":output,"sparse_attention_core":true,"full_attention_layer":false,"full_model":false}),
    )
}
