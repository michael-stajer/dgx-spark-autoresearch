//! Learned multi-head window attention. Supplied frequencies, single-step decode.
use crate::{bytes, circular, compressed_decode, floats, layer, size};
use anyhow::{Result, ensure};
use serde_json::{Value, json};

fn bounded(v: &Value, count: usize, limit: f32) -> Result<Vec<f32>> {
    let x = floats(v, count)?;
    ensure!(
        x.iter().all(|a| a.abs() <= limit),
        "projection magnitude outside fixture bounds"
    );
    Ok(x)
}
fn aligned(v: &Value, key: &str, low: usize, high: usize) -> Result<usize> {
    let n = size(v, key, low, high)?;
    ensure!(n % 128 == 0, "{key} must be divisible by128");
    Ok(n)
}
fn fp8(x: &[f32], v: &Value, rows: usize, n: usize, k: usize) -> Result<Vec<f32>> {
    let w = bytes(&v["weight"], n * k)?;
    let s = bytes(&v["scale"], n * k / (128 * 128))?;
    ensure!(w.iter().all(|b| b & 127 != 127), "nonfinite FP8 weights");
    ensure!(
        s.iter().all(|b| (95..=159).contains(b)),
        "FP8 scale outside fixture bounds"
    );
    layer::op(0, x, &[], &w, &s, &[], rows, n, k)
}
fn frequencies(v: &Value) -> Result<Vec<f32>> {
    bounded(&v["frequencies"], 64, 1.)
}
fn norm(x: &[f32], v: &Value, rows: usize, dim: usize) -> Result<Vec<f32>> {
    let w = bounded(v, dim, 100.)?;
    layer::op(2, x, &w, &[], &[], &[], rows, dim, 0)
}

/// The supplied heads and groups are local. FP8 output includes one BF16 rounding.
/// This is a local projection, not a distributed all-reduce.
pub fn output(v: &Value, rows: usize, hidden: usize) -> Result<Value> {
    output_impl(v, rows, hidden, &v["attended"])
}
fn output_impl(v: &Value, rows: usize, hidden: usize, attended: &Value) -> Result<Value> {
    ensure!(hidden >= 128 && hidden % 128 == 0, "invalid hidden width");
    let heads = size(v, "heads", 1, 64)?;
    let dim = size(v, "head_dim", 128, 512)?;
    ensure!([128, 512].contains(&dim), "head dimensions128/512 only");
    let groups = size(v, "groups", 1, 8)?;
    ensure!(heads % groups == 0, "heads must divide into groups");
    let rank = aligned(v, "output_rank", 128, 1024)?;
    let input = bounded(attended, rows * heads * dim, 100.)?;
    let freq = frequencies(v)?;
    let derotated = layer::op(4, &input, &[], &[], &[], &freq, rows * heads, dim, 1)?;
    let group_width = heads / groups * dim;
    let weights = bounded(&v["woa"], groups * rank * group_width, 100.)?;
    let mut reduced = vec![0f32; rows * groups * rank];
    for group in 0..groups {
        let mut local = Vec::with_capacity(rows * group_width);
        for row in 0..rows {
            let start = (row * groups + group) * group_width;
            local.extend_from_slice(&derotated[start..start + group_width]);
        }
        let start = group * rank * group_width;
        let y = layer::op(
            1,
            &local,
            &weights[start..start + rank * group_width],
            &[],
            &[],
            &[],
            rows,
            rank,
            group_width,
        )?;
        for row in 0..rows {
            let offset = (row * groups + group) * rank;
            reduced[offset..offset + rank].copy_from_slice(&y[row * rank..(row + 1) * rank]);
        }
    }
    let y = fp8(&reduced, &v["wob"], rows, hidden, groups * rank)?;
    Ok(
        json!({"output":y,"derotated":derotated,"grouped_output":reduced,
        "groups":groups,"distributed_reduction":false,"full_model":false}),
    )
}

pub fn run(v: &Value, rows: usize, hidden: usize) -> Result<Value> {
    ensure!(hidden >= 128 && hidden % 128 == 0, "invalid hidden width");
    let rank = aligned(v, "query_rank", 128, 1024)?;
    let heads = size(v, "heads", 1, 64)?;
    let dim = size(v, "head_dim", 128, 512)?;
    ensure!([128, 512].contains(&dim), "head dimensions128/512 only");
    let groups = size(v, "groups", 1, 8)?;
    ensure!(heads % groups == 0, "heads must divide into groups");
    let _ = aligned(v, "output_rank", 128, 1024)?;
    let position = size(v, "position", 0, 1_048_575)?;
    let ratio = size(v, "ratio", 0, 128)?;
    ensure!(
        [0, 4, 128].contains(&ratio),
        "unsupported compression ratio"
    );
    ensure!(v["mode"] == 20 || ratio == 0, "mode18 requires ratio0");
    if ratio != 0 {
        ensure!(position <= 511, "compressed decode fixture position cap511");
    }
    let x = bounded(&v["input"], rows * hidden, 100.)?;
    let freq = frequencies(v)?;
    // Validate projection arrays before the first GPU call.
    for (key, n, k) in [
        ("wqa", rank, hidden),
        ("wqb", heads * dim, rank),
        ("wkv", dim, hidden),
    ] {
        let _ = bytes(&v[key]["weight"], n * k)?;
        let _ = bytes(&v[key]["scale"], n * k / (128 * 128))?;
    }
    let q = fp8(&x, &v["wqa"], rows, rank, hidden)?;
    let qr = norm(&q, &v["qnorm"], rows, rank)?;
    let projected = fp8(&qr, &v["wqb"], rows, heads * dim, rank)?;
    let q = layer::op(
        3,
        &projected,
        &vec![1.; dim],
        &[],
        &[],
        &[],
        rows * heads,
        dim,
        0,
    )?;
    let q = layer::op(4, &q, &[], &[], &[], &freq, rows * heads, dim, 0)?;
    let kv = fp8(&x, &v["wkv"], rows, dim, hidden)?;
    let kv = norm(&kv, &v["kvnorm"], rows, dim)?;
    let kv = layer::op(4, &kv, &[], &[], &[], &freq, rows, dim, 0)?;
    let kv = layer::op(5, &kv, &[], &[], &[], &[], rows, dim, 0)?;
    let attended = if ratio == 0 {
        circular::run(
            &json!({"heads":heads,"position":position,"ratio":0,
            "window_cache":v["window_cache"],"new_kv":kv,"compressed_cache":[],
            "q":q,"sink":v["sink"],"softmax_scale":(dim as f32).sqrt().recip()}),
            rows,
            dim,
        )?
    } else {
        compressed_decode::run(v, rows, hidden, dim, &x, &qr, &q, &kv)?
    };
    let y = output_impl(v, rows, hidden, &attended["output"])?;
    let mut result = json!({"output":y["output"],"query_latent":qr,"q":q,"new_kv":kv,
        "window_cache":attended["window_cache"],"indices":attended["indices"],
        "attended":attended["output"],"derotated":y["derotated"],"grouped_output":y["grouped_output"],
        "learned_uncompressed_decode":ratio == 0,"supplied_frequencies":true,
        "compression":ratio != 0,"full_model":false});
    if ratio != 0 {
        for key in [
            "compression_state",
            "compressed_cache",
            "indexer_state",
            "indexer_cache",
            "selection",
        ] {
            result[key] = attended[key].clone();
        }
    }
    Ok(result)
}
