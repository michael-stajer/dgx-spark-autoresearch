//! Trained V4 serial compressor, derived from the qualified bounded fixture.
//! Normalized trained activations are finite; they have no architecture-level magnitude10 cap.
use crate::{floats, layer, size};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
unsafe extern "C" {
    fn compressor_pool_fixture(
        kv: *const f32,
        scores: *const f32,
        out: *mut f32,
        rows: i32,
        dim: i32,
        ratio: i32,
        previous: i32,
    ) -> i32;
}
fn bounded(v: &Value, len: usize, limit: f32) -> Result<Vec<f32>> {
    let x = floats(v, len)?;
    ensure!(
        x.iter().all(|a| a.abs() <= limit),
        "compressor magnitude outside bounds"
    );
    Ok(x)
}
pub fn run(v: &Value, rows: usize, dim: usize, project: bool) -> Result<Value> {
    ensure!(
        [128, 512].contains(&dim),
        "compressor head dims128/512 only"
    );
    let ratio = size(v, "ratio", 4, 128)?;
    ensure!([4, 128].contains(&ratio), "compressor ratios4/128 only");
    let rotate = v["rotate"]
        .as_bool()
        .ok_or_else(|| anyhow::anyhow!("rotate flag required"))?;
    ensure!(
        !rotate || (dim == 128 && ratio == 4),
        "indexer rotation requires ratio4/width128"
    );
    let start = size(v, "position", 0, 512)?;
    let seq = size(v, "seq", 1, 257)?;
    ensure!(start == 0 || seq == 1, "decode accepts one token");
    ensure!(start + seq <= 513, "compressor sequence outside bounds");
    let overlap = ratio == 4;
    let width = if overlap { 2 * dim } else { dim };
    let slots = if overlap { 2 * ratio } else { ratio };
    let state_len = rows * slots * width;
    let mut state_kv = bounded(&v["state_kv"], state_len, 1e4)?;
    let mut state_score = bounded(&v["state_score"], state_len, 1e4)?;
    ensure!(
        start != 0 || state_kv.iter().chain(&state_score).all(|a| *a == 0.),
        "prefill requires cleared state"
    );
    let ape = bounded(&v["ape"], ratio * width, 100.)?;
    let norm = bounded(&v["norm"], dim, 10.)?;
    let groups = (start + seq) / ratio - start / ratio;
    let frequencies = bounded(&v["frequencies"], groups * 64, 1.)?;
    let (kv, score) = if project {
        let input_dim = size(v, "input_dim", 128, 4096)?;
        ensure!(input_dim % 128 == 0, "invalid compressor input width");
        ensure!(
            seq <= 8 && rows * seq * input_dim * width <= 8 * 4096 * 1024,
            "projection fixture work cap"
        );
        let input = floats(&v["input"], rows * seq * input_dim)?;
        let wkv = bounded(&v["wkv"], width * input_dim, 10.)?;
        let wgate = bounded(&v["wgate"], width * input_dim, 10.)?;
        (
            layer::op(6, &input, &wkv, &[], &[], &[], rows * seq, width, input_dim)?,
            layer::op(
                6,
                &input,
                &wgate,
                &[],
                &[],
                &[],
                rows * seq,
                width,
                input_dim,
            )?,
        )
    } else {
        (
            bounded(&v["projected_kv"], rows * seq * width, 1e4)?,
            bounded(&v["projected_score"], rows * seq * width, 1e4)?,
        )
    };
    let mut cache = vec![0.; rows * groups * dim];
    let mut pooled_all = vec![0.; rows * groups * dim];
    let mut group = 0;
    for t in 0..seq {
        let pos = start + t;
        let slot = (if overlap { ratio } else { 0 }) + pos % ratio;
        for r in 0..rows {
            for j in 0..width {
                state_kv[(r * slots + slot) * width + j] = kv[(r * seq + t) * width + j];
                state_score[(r * slots + slot) * width + j] =
                    score[(r * seq + t) * width + j] + ape[(pos % ratio) * width + j];
            }
        }
        if (pos + 1) % ratio != 0 {
            continue;
        }
        let mut pooled = vec![0.; rows * dim];
        let status = unsafe {
            compressor_pool_fixture(
                state_kv.as_ptr(),
                state_score.as_ptr(),
                pooled.as_mut_ptr(),
                rows as i32,
                dim as i32,
                ratio as i32,
                i32::from(overlap && pos + 1 > ratio),
            )
        };
        ensure!(status == 0, "compressor CUDA error{status}");
        ensure!(
            pooled.iter().all(|x| x.is_finite()),
            "nonfinite compressor pooling"
        );
        let normalized = layer::op(2, &pooled, &norm, &[], &[], &[], rows, dim, 0)?;
        let rotated = layer::op(
            4,
            &normalized,
            &[],
            &[],
            &[],
            &frequencies[group * 64..(group + 1) * 64],
            rows,
            dim,
            0,
        )?;
        let quantized = layer::op(
            if rotate { 7 } else { 5 },
            &rotated,
            &[],
            &[],
            &[],
            &[],
            rows,
            dim,
            0,
        )?;
        for r in 0..rows {
            cache[(r * groups + group) * dim..(r * groups + group + 1) * dim]
                .copy_from_slice(&quantized[r * dim..(r + 1) * dim]);
            pooled_all[(r * groups + group) * dim..(r * groups + group + 1) * dim]
                .copy_from_slice(&pooled[r * dim..(r + 1) * dim]);
            if overlap {
                let base = r * slots * width;
                state_kv.copy_within(base + ratio * width..base + 2 * ratio * width, base);
                state_score.copy_within(base + ratio * width..base + 2 * ratio * width, base);
            }
        }
        group += 1;
    }
    Ok(
        json!({"cache":cache,"pooled":pooled_all,"state_kv":state_kv,"state_score":state_score,
        "position":start+seq,"new_groups":groups,"learned_projections":project,
        "indexer_rotation":rotate,"full_model":false}),
    )
}
