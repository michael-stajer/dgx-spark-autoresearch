//! Synthetic sparse V4 MoE. Host gathers rows; CUDA computes every projection and reduction.
use crate::{bytes, floats, full_expert_fixture, size};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
unsafe extern "C" {
    fn shared_expert_fixture(
        input: *const f32,
        w1: *const u8,
        s1: *const u8,
        w3: *const u8,
        s3: *const u8,
        w2: *const u8,
        s2: *const u8,
        output: *mut f32,
        rows: i32,
        dim: i32,
        hidden: i32,
    ) -> i32;
    fn moe_sum_fixture(
        parts: *const f32,
        shared: *const f32,
        routed: *mut f32,
        output: *mut f32,
        experts: i32,
        count: i32,
    ) -> i32;
}
struct Expert {
    id: usize,
    w1: Vec<u8>,
    s1: Vec<u8>,
    w3: Vec<u8>,
    s3: Vec<u8>,
    w2: Vec<u8>,
    s2: Vec<u8>,
}
fn expert(v: &Value, n: usize, h: usize, shared: bool) -> Result<Expert> {
    let divisor = if shared { 1 } else { 2 };
    let scales = |o: usize, k: usize| {
        if shared {
            o.div_ceil(128) * (k / 128)
        } else {
            o * k / 32
        }
    };
    let e = Expert {
        id: if shared { 256 } else { size(v, "id", 0, 255)? },
        w1: bytes(&v["w1"], h * n / divisor)?,
        w3: bytes(&v["w3"], h * n / divisor)?,
        w2: bytes(&v["w2"], n * h / divisor)?,
        s1: bytes(&v["s1"], scales(h, n))?,
        s3: bytes(&v["s3"], scales(h, n))?,
        s2: bytes(&v["s2"], scales(n, h))?,
    };
    ensure!(
        e.s1.iter()
            .chain(&e.s3)
            .chain(&e.s2)
            .all(|b| (119..=127).contains(b)),
        "invalid expert scales"
    );
    if shared {
        ensure!(
            e.w1.iter()
                .chain(&e.w3)
                .chain(&e.w2)
                .all(|b| b & 127 != 127),
            "shared FP8 NaN"
        );
    }
    Ok(e)
}
pub fn run(v: &Value, rows: usize, n: usize) -> Result<Value> {
    if v.get("worker").is_some() {
        return crate::worker::run(v, rows, n);
    }
    ensure!(n % 128 == 0 && n <= 512, "invalid MoE width");
    let h = size(v, "hidden", 128, 512)?;
    ensure!(h % 128 == 0, "invalid hidden width");
    let x = floats(&v["input"], rows * n)?;
    ensure!(
        x.iter().all(|f| f.abs() <= 1e10),
        "input magnitude too large"
    );
    let top = size(v, "top", 1, 6)?;
    let ids = bytes(&v["indices"], rows * top)?;
    let weights = floats(&v["weights"], rows * top)?;
    ensure!(
        weights.iter().all(|f| *f >= 0. && *f <= 1.5),
        "invalid route weights"
    );
    for row in ids.chunks(top) {
        let mut a = row.to_vec();
        a.sort();
        a.dedup();
        ensure!(a.len() == top, "duplicate expert for token");
    }
    let bank = v["experts"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("expert bank required"))?;
    ensure!(
        !bank.is_empty() && bank.len() <= 8,
        "expert bank bounds1..8"
    );
    let mut bank: Vec<Expert> = bank
        .iter()
        .map(|e| expert(e, n, h, false))
        .collect::<Result<_>>()?;
    bank.sort_by_key(|e| e.id);
    ensure!(
        bank.windows(2).all(|p| p[0].id != p[1].id),
        "duplicate expert ID"
    );
    let lo = if v.get("rank_start").is_some() {
        size(v, "rank_start", 0, 255)?
    } else {
        0
    };
    let hi = if v.get("rank_end").is_some() {
        size(v, "rank_end", 1, 256)?
    } else {
        256
    };
    ensure!(lo < hi, "invalid ownership range");
    ensure!(
        ids.iter()
            .filter(|id| (lo..hi).contains(&usize::from(**id)))
            .all(|id| bank.iter().any(|e| e.id == usize::from(*id))),
        "missing selected local expert"
    );
    ensure!(
        bank.iter().all(|e| (lo..hi).contains(&e.id)),
        "expert bank crosses ownership range"
    );
    let include = v
        .get("include_shared")
        .map(|b| {
            b.as_bool()
                .ok_or_else(|| anyhow::anyhow!("boolean include_shared required"))
        })
        .transpose()?
        .unwrap_or(true);
    // Parse local weights before invoking CUDA. Workers omit weights owned by other ranks.
    let shared = if include {
        Some(expert(&v["shared"], n, h, true)?)
    } else {
        None
    };
    let mut parts = vec![0f32; bank.len() * rows * n];
    for (slot, e) in bank.iter().enumerate() {
        if e.id < lo || e.id >= hi {
            continue;
        }
        let selected: Vec<(usize, usize)> = ids
            .chunks(top)
            .enumerate()
            .filter_map(|(r, a)| {
                a.iter()
                    .position(|id| usize::from(*id) == e.id)
                    .map(|k| (r, k))
            })
            .collect();
        if selected.is_empty() {
            continue;
        }
        let mut input = Vec::new();
        let mut rw = Vec::new();
        for &(r, k) in &selected {
            input.extend_from_slice(&x[r * n..(r + 1) * n]);
            rw.push(weights[r * top + k]);
        }
        let mut output = vec![0f32; selected.len() * n];
        let status = unsafe {
            full_expert_fixture(
                input.as_ptr(),
                rw.as_ptr(),
                e.w1.as_ptr(),
                e.s1.as_ptr(),
                e.w3.as_ptr(),
                e.s3.as_ptr(),
                e.w2.as_ptr(),
                e.s2.as_ptr(),
                output.as_mut_ptr(),
                selected.len() as i32,
                n as i32,
                h as i32,
            )
        };
        ensure!(status == 0, "routed expert CUDA error {status}");
        for (i, &(r, _)) in selected.iter().enumerate() {
            parts[(slot * rows + r) * n..(slot * rows + r + 1) * n]
                .copy_from_slice(&output[i * n..(i + 1) * n]);
        }
    }
    let mut sy = vec![0f32; rows * n];
    if let Some(shared) = shared {
        let status = unsafe {
            shared_expert_fixture(
                x.as_ptr(),
                shared.w1.as_ptr(),
                shared.s1.as_ptr(),
                shared.w3.as_ptr(),
                shared.s3.as_ptr(),
                shared.w2.as_ptr(),
                shared.s2.as_ptr(),
                sy.as_mut_ptr(),
                rows as i32,
                n as i32,
                h as i32,
            )
        };
        ensure!(status == 0, "shared expert CUDA error {status}");
    }
    let mut routed = vec![0f32; rows * n];
    let mut output = vec![0f32; rows * n];
    let status = unsafe {
        moe_sum_fixture(
            parts.as_ptr(),
            sy.as_ptr(),
            routed.as_mut_ptr(),
            output.as_mut_ptr(),
            bank.len() as i32,
            (rows * n) as i32,
        )
    };
    ensure!(status == 0, "MoE reduction CUDA error {status}");
    ensure!(
        routed
            .iter()
            .chain(&sy)
            .chain(&output)
            .all(|f| f.is_finite()),
        "nonfinite MoE output"
    );
    Ok(
        json!({"routed":routed,"shared":sy,"output":output,"synthetic_moe":true,"router_projection":false,"full_model":false,"distributed":false}),
    )
}

/// Transport boundary accepts FP32 partials; cast only after the shared addition.
pub fn reduce(v: &Value, rows: usize, n: usize) -> Result<Value> {
    ensure!(n % 128 == 0 && n <= 512, "invalid reduction width");
    let count = rows * n;
    let ranks = size(v, "ranks", 2, 4)?;
    let partials = floats(&v["partials"], ranks * count)?;
    let shared = floats(&v["shared"], count)?;
    ensure!(
        partials.iter().chain(&shared).all(|x| x.abs() <= 1e20),
        "reduction magnitude too large"
    );
    let mut routed = vec![0f32; count];
    let mut output = vec![0f32; count];
    let status = unsafe {
        moe_sum_fixture(
            partials.as_ptr(),
            shared.as_ptr(),
            routed.as_mut_ptr(),
            output.as_mut_ptr(),
            ranks as i32,
            count as i32,
        )
    };
    ensure!(status == 0, "rank reduction CUDA error {status}");
    ensure!(
        routed.iter().chain(&output).all(|f| f.is_finite()),
        "nonfinite reduction"
    );
    Ok(json!({"routed":routed,"output":output,"full_model":false}))
}

unsafe extern "C" {
    fn gate_fixture(
        input: *const f32,
        weight: *const f32,
        bias: *const f32,
        hash_ids: *const i32,
        logits: *mut f32,
        ids: *mut i32,
        weights: *mut f32,
        rows: i32,
        dim: i32,
        hash: i32,
    ) -> i32;
}
/// Full synthetic MoE entry: BF16 gate projection, score/hash routing, then expert execution.
pub fn gated(v: &Value, rows: usize, n: usize) -> Result<Value> {
    ensure!(n % 128 == 0 && n <= 512, "invalid gated MoE width");
    let input = floats(&v["input"], rows * n)?;
    let gate = floats(&v["gate_weight"], 256 * n)?;
    let bias = floats(&v["bias"], 256)?;
    ensure!(
        input.iter().chain(&gate).all(|f| f.abs() <= 1e3),
        "router input magnitude too large"
    );
    ensure!(
        bias.iter().all(|f| f.abs() <= 1e10),
        "router bias magnitude too large"
    );
    let hash = v.get("hash_ids").is_some();
    let hashes: Vec<i32> = if hash {
        bytes(&v["hash_ids"], rows * 6)?
            .iter()
            .map(|b| i32::from(*b))
            .collect()
    } else {
        vec![0; rows * 6]
    };
    if hash {
        for row in hashes.chunks(6) {
            let mut a = row.to_vec();
            a.sort();
            a.dedup();
            ensure!(a.len() == 6, "duplicate hash expert");
        }
    }
    let mut logits = vec![0f32; rows * 256];
    let mut ids = vec![0i32; rows * 6];
    let mut weights = vec![0f32; rows * 6];
    let status = unsafe {
        gate_fixture(
            input.as_ptr(),
            gate.as_ptr(),
            bias.as_ptr(),
            hashes.as_ptr(),
            logits.as_mut_ptr(),
            ids.as_mut_ptr(),
            weights.as_mut_ptr(),
            rows as i32,
            n as i32,
            i32::from(hash),
        )
    };
    ensure!(status == 0, "gate CUDA error {status}");
    ensure!(
        logits.iter().all(|f| f.is_finite())
            && weights
                .iter()
                .all(|f| f.is_finite() && *f >= 0. && *f <= 1.5),
        "invalid gate result"
    );
    ensure!(
        weights
            .chunks(6)
            .all(|r| (r.iter().sum::<f32>() - 1.5).abs() < 1e-5),
        "invalid route normalization"
    );
    let mut selected = v.clone();
    selected["mode"] = json!(4);
    selected["top"] = json!(6);
    selected["indices"] = json!(ids);
    selected["weights"] = json!(weights);
    let mut output = run(&selected, rows, n)?;
    output["logits"] = json!(logits);
    output["indices"] = json!(ids);
    output["weights"] = json!(weights);
    output["router_projection"] = json!(true);
    Ok(output)
}
