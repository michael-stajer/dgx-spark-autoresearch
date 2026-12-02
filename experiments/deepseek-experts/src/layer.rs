//! Fixed-size reduced uncompressed V4 attention layer for independent qualification.
use crate::{attention, bytes, compressor, floats, indexer, size};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
unsafe extern "C" {
    fn layer_op_fixture(
        mode: i32,
        input: *const f32,
        weights: *const f32,
        bytes: *const u8,
        scales: *const u8,
        aux: *const f32,
        output: *mut f32,
        rows: i32,
        n: i32,
        k: i32,
    ) -> i32;
}
pub fn op(
    mode: i32,
    x: &[f32],
    weight: &[f32],
    codes: &[u8],
    scales: &[u8],
    aux: &[f32],
    rows: usize,
    n: usize,
    k: usize,
) -> Result<Vec<f32>> {
    let mut output = vec![0f32; rows * n];
    let status = unsafe {
        layer_op_fixture(
            mode,
            x.as_ptr(),
            weight.as_ptr(),
            codes.as_ptr(),
            scales.as_ptr(),
            aux.as_ptr(),
            output.as_mut_ptr(),
            rows as i32,
            n as i32,
            k as i32,
        )
    };
    ensure!(status == 0, "layer op{mode} CUDA error{status}");
    ensure!(
        output.iter().all(|a| a.is_finite()),
        "nonfinite layer output"
    );
    Ok(output)
}
fn fp8(x: &[f32], v: &Value, rows: usize) -> Result<Vec<f32>> {
    let w = bytes(&v["weight"], 128 * 128)?;
    let s = bytes(&v["scale"], 1)?;
    ensure!(
        w.iter().all(|b| b & 127 != 127) && s.iter().all(|b| (119..=127).contains(b)),
        "invalid layer FP8 weights/scales"
    );
    op(0, x, &[], &w, &s, &[], rows, 128, 128)
}
fn norm(x: &[f32], v: &Value, rows: usize) -> Result<Vec<f32>> {
    let w = floats(v, 128)?;
    ensure!(w.iter().all(|x| x.abs() <= 10.), "invalid norm weights");
    op(2, x, &w, &[], &[], &[], rows, 128, 0)
}
pub fn run(v: &Value, rows: usize, n: usize) -> Result<Value> {
    ensure!(n == 128, "reduced attention layer width128 only");
    let compressed = v.get("compressor").is_some();
    let position = size(v, "position", 0, if compressed { 255 } else { 15 })?;
    let past_tokens = if compressed {
        position.min(128)
    } else {
        position
    };
    let x = floats(&v["input"], rows * n)?;
    ensure!(
        x.iter().all(|x| x.abs() <= 10.),
        "layer input magnitude too large"
    );
    let past = floats(&v["cache"], rows * past_tokens * n)?;
    ensure!(
        past.iter().all(|x| x.abs() <= 100.),
        "cache magnitude too large"
    );
    let a = &v["attn"];
    let frequencies = floats(&a["frequencies"], 64)?;
    ensure!(
        frequencies.iter().all(|x| x.abs() <= 1.),
        "invalid frequencies"
    );
    let q = fp8(&x, &a["wqa"], rows)?;
    let qr = norm(&q, &a["qnorm"], rows)?;
    let q = fp8(&qr, &a["wqb"], rows)?;
    let q = op(3, &q, &vec![1.; 128], &[], &[], &[], rows, 128, 0)?;
    let q = op(4, &q, &[], &[], &[], &frequencies, rows, 128, 0)?;
    let kv = fp8(&x, &a["wkv"], rows)?;
    let kv = norm(&kv, &a["kvnorm"], rows)?;
    let kv = op(4, &kv, &[], &[], &[], &frequencies, rows, 128, 0)?;
    let kv = op(5, &kv, &[], &[], &[], &[], rows, 128, 0)?;
    let window_tokens = if compressed {
        (position + 1).min(128)
    } else {
        position + 1
    };
    let mut cache = Vec::with_capacity(rows * window_tokens * 128);
    for r in 0..rows {
        let skip = usize::from(compressed && past_tokens == 128);
        cache.extend_from_slice(&past[(r * past_tokens + skip) * 128..(r + 1) * past_tokens * 128]);
        cache.extend_from_slice(&kv[r * 128..(r + 1) * 128]);
    }
    let mut compression_state = json!(null);
    let mut compressed_cache = Vec::new();
    let mut groups = 0;
    let mut ratio = 128;
    let mut indexer_state = json!(null);
    let mut indexer_cache = Vec::new();
    let mut selection = json!(null);
    if compressed {
        let mut request = v["compressor"].clone();
        ensure!(
            request["rotate"] == false,
            "attention KV cannot use indexer rotation"
        );
        ratio = size(&request, "ratio", 4, 128)?;
        ensure!([4, 128].contains(&ratio), "unsupported attention ratio");
        request["input_dim"] = json!(128);
        request["position"] = json!(position);
        request["seq"] = json!(1);
        request["input"] = json!(x);
        compression_state = compressor::run(&request, rows, 128, true)?;
        let old_groups = position / ratio;
        groups = (position + 1) / ratio;
        let previous = floats(&v["compressed_cache"], rows * old_groups * 128)?;
        ensure!(
            previous.iter().all(|x| x.abs() <= 100.),
            "compressed cache magnitude too large"
        );
        let new = floats(
            &compression_state["cache"],
            rows * (groups - old_groups) * 128,
        )?;
        for r in 0..rows {
            compressed_cache
                .extend_from_slice(&previous[r * old_groups * 128..(r + 1) * old_groups * 128]);
            compressed_cache.extend_from_slice(
                &new[r * (groups - old_groups) * 128..(r + 1) * (groups - old_groups) * 128],
            );
        }
    }
    let slots = window_tokens + groups;
    let mut combined = Vec::with_capacity(rows * slots * 128);
    for r in 0..rows {
        combined.extend_from_slice(&cache[r * window_tokens * 128..(r + 1) * window_tokens * 128]);
        combined.extend_from_slice(&compressed_cache[r * groups * 128..(r + 1) * groups * 128]);
    }
    let sink = floats(&a["sink"], 1)?;
    let mut indices: Vec<i32> = (0..rows)
        .flat_map(|_| (0..slots).map(|i| i as i32))
        .collect();
    let mut top = slots;
    if compressed && ratio == 4 {
        let mut req = v["indexer"]["compressor"].clone();
        ensure!(
            req["rotate"] == true && req["ratio"] == 4,
            "indexer needs rotated ratio4 compressor"
        );
        req["input_dim"] = json!(128);
        req["position"] = json!(position);
        req["seq"] = json!(1);
        req["input"] = json!(x);
        indexer_state = compressor::run(&req, rows, 128, true)?;
        let before = position / 4;
        let previous = floats(&v["indexer_cache"], rows * before * 128)?;
        ensure!(
            previous.iter().all(|a| a.abs() <= 100.),
            "indexer cache magnitude too large"
        );
        let new = floats(&indexer_state["cache"], rows * (groups - before) * 128)?;
        for r in 0..rows {
            indexer_cache.extend_from_slice(&previous[r * before * 128..(r + 1) * before * 128]);
            indexer_cache.extend_from_slice(
                &new[r * (groups - before) * 128..(r + 1) * (groups - before) * 128],
            );
        }
        let selected = size(&v["indexer"], "index_topk", 1, 64)?.min(groups);
        let mut req = v["indexer"].clone();
        req["input"] = json!(x);
        req["qr"] = json!(qr);
        req["rank"] = json!(128);
        req["frequencies"] = json!(frequencies);
        req["slots"] = json!(groups);
        req["top"] = json!(selected);
        req["offset"] = json!(window_tokens);
        req["visible"] = json!(vec![groups; rows]);
        req["kv"] = json!(indexer_cache);
        selection = indexer::learned(&req, rows, 128)?;
        let chosen = selection["indices"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("selected IDs required"))?;
        indices.clear();
        for r in 0..rows {
            indices.extend((0..window_tokens).map(|i| i as i32));
            for id in &chosen[r * selected..(r + 1) * selected] {
                indices.push(
                    id.as_i64()
                        .ok_or_else(|| anyhow::anyhow!("integer selected ID required"))?
                        as i32,
                );
            }
        }
        top = window_tokens + selected;
    }
    let attended = attention::run(
        &json!({"heads":1,"slots":slots,"top":top,"q":q,"kv":combined,"sink":sink,"indices":indices,"softmax_scale":(128f32).sqrt().recip()}),
        rows,
        128,
    )?;
    let y = floats(&attended["output"], rows * 128)?;
    let y = op(4, &y, &[], &[], &[], &frequencies, rows, 128, 1)?;
    let woa = floats(&a["woa"], 128 * 128)?;
    ensure!(
        woa.iter().all(|a| a.abs() <= 1.),
        "invalid BF16 output projection"
    );
    let y = op(1, &y, &woa, &[], &[], &[], rows, 128, 128)?;
    let output = fp8(&y, &a["wob"], rows)?;
    Ok(
        json!({"output":output,"cache":cache,"reduced_attention_layer":true,"compression":compressed,"compressed_cache":compressed_cache,"compression_state":compression_state,"indexer_state":indexer_state,"indexer_cache":indexer_cache,"selection":selection,"full_model":false}),
    )
}
