//! On-demand trained experts. Native packed weights remain packed until CUDA execution.
use crate::{
    checkpoint::{CHUNK_CAP, Catalog, Dtype},
    hc::floating,
};
use anyhow::{Result, ensure};
use serde::Serialize;
use std::borrow::Cow;
#[cfg(feature = "cuda")]
use std::collections::BTreeSet;
#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn gate_fixture(
        x: *const f32,
        w: *const f32,
        bias: *const f32,
        hash_ids: *const i32,
        logits: *mut f32,
        ids: *mut i32,
        weights: *mut f32,
        rows: i32,
        dim: i32,
        hash: i32,
    ) -> i32;
    fn full_expert_fixture(
        x: *const f32,
        rw: *const f32,
        w1: *const u8,
        s1: *const u8,
        w3: *const u8,
        s3: *const u8,
        w2: *const u8,
        s2: *const u8,
        out: *mut f32,
        rows: i32,
        dim: i32,
        hidden: i32,
    ) -> i32;
    fn shared_expert_fixture(
        x: *const f32,
        w1: *const u8,
        s1: *const u8,
        w3: *const u8,
        s3: *const u8,
        w2: *const u8,
        s2: *const u8,
        out: *mut f32,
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
#[derive(Serialize)]
pub struct Routing {
    pub logits: Vec<f32>,
    pub indices: Vec<i32>,
    pub weights: Vec<f32>,
}
fn raw<'a>(c: &'a Catalog, key: &str, d: Dtype, shape: &[u64]) -> Result<Cow<'a, [u8]>> {
    let t = c.require(key, d, shape)?;
    ensure!(t.bytes <= CHUNK_CAP as u64, "native tensor read cap");
    let out = c.native(key, CHUNK_CAP as u64)?;
    if !c.format_validated(key) {
        match d {
            Dtype::Fp8 => ensure!(out.iter().all(|b| b & 127 != 127), "FP8 NaN weight"),
            Dtype::E8m0 => ensure!(out.iter().all(|b| *b != 255), "E8M0 NaN scale"),
            _ => {}
        }
    }
    Ok(out)
}
pub struct ExpertWeights<'a> {
    w1: Cow<'a, [u8]>,
    s1: Cow<'a, [u8]>,
    w3: Cow<'a, [u8]>,
    s3: Cow<'a, [u8]>,
    w2: Cow<'a, [u8]>,
    s2: Cow<'a, [u8]>,
}
impl<'a> ExpertWeights<'a> {
    pub fn load(c: &'a Catalog, layer: usize, id: Option<usize>) -> Result<Self> {
        ensure!(
            layer < 43 && id.is_none_or(|id| id < 256),
            "invalid expert address"
        );
        let shared = id.is_none();
        let p = if let Some(id) = id {
            format!("layers.{layer}.ffn.experts.{id}")
        } else {
            format!("layers.{layer}.ffn.shared_experts")
        };
        let matrix = |name: &str, out: u64, input: u64| -> Result<(Cow<'a, [u8]>, Cow<'a, [u8]>)> {
            let (dtype, shape, scale) = if shared {
                (Dtype::Fp8, [out, input], [out / 128, input / 128])
            } else {
                (Dtype::I8, [out, input / 2], [out, input / 32])
            };
            Ok((
                raw(c, &format!("{p}.{name}.weight"), dtype, &shape)?,
                raw(c, &format!("{p}.{name}.scale"), Dtype::E8m0, &scale)?,
            ))
        };
        let (w1, s1) = matrix("w1", 2048, 4096)?;
        let (w3, s3) = matrix("w3", 2048, 4096)?;
        let (w2, s2) = matrix("w2", 4096, 2048)?;
        Ok(Self {
            w1,
            s1,
            w3,
            s3,
            w2,
            s2,
        })
    }
}
#[cfg(feature = "cuda")]
pub fn route(c: &Catalog, layer: usize, tokens: &[u64], x: &[f32]) -> Result<Routing> {
    let rows = tokens.len();
    ensure!(
        layer < 43 && (1..=8).contains(&rows) && x.len() == rows * 4096,
        "invalid router shape"
    );
    ensure!(
        tokens.iter().all(|t| *t < 129280) && x.iter().all(|x| x.is_finite()),
        "invalid token or activation"
    );
    ensure!(
        std::env::var_os("CUDA_DEVICE_MODALITY").is_none(),
        "unset GB300 modality"
    );
    let p = format!("layers.{layer}.ffn.gate");
    let w = floating(c, &format!("{p}.weight"), Dtype::BF16, &[256, 4096])?;
    let mut ids = vec![0i32; rows * 6];
    let bias = if layer < 3 {
        let key = format!("{p}.tid2eid");
        c.require(&key, Dtype::I64, &[129280, 6])?;
        for (r, t) in tokens.iter().enumerate() {
            let raw = c.row(&key, *t)?;
            for (j, b) in raw.chunks_exact(8).enumerate() {
                let id = i64::from_le_bytes(b.try_into().unwrap());
                ensure!((0..256).contains(&id), "invalid checkpoint hash ID");
                ids[r * 6 + j] = id as i32;
            }
        }
        vec![0.; 256]
    } else {
        floating(c, &format!("{p}.bias"), Dtype::F32, &[256])?
    };
    let mut out = Routing {
        logits: vec![0.; rows * 256],
        indices: vec![0; rows * 6],
        weights: vec![0.; rows * 6],
    };
    let status = unsafe {
        gate_fixture(
            x.as_ptr(),
            w.as_ptr(),
            bias.as_ptr(),
            ids.as_ptr(),
            out.logits.as_mut_ptr(),
            out.indices.as_mut_ptr(),
            out.weights.as_mut_ptr(),
            rows as i32,
            4096,
            i32::from(layer < 3),
        )
    };
    ensure!(status == 0, "router CUDA error{status}");
    ensure!(
        out.logits.iter().chain(&out.weights).all(|x| x.is_finite())
            && out.indices.iter().all(|x| (0..256).contains(x)),
        "invalid router result"
    );
    Ok(out)
}
#[derive(Serialize)]
pub struct MoeOutput {
    pub routing: Routing,
    pub routed: Vec<f32>,
    pub shared: Vec<f32>,
    pub output: Vec<f32>,
}
#[cfg(feature = "cuda")]
pub fn execute(c: &Catalog, layer: usize, tokens: &[u64], x: &[f32]) -> Result<MoeOutput> {
    let routing = route(c, layer, tokens, x)?;
    let rows = tokens.len();
    let count = rows * 4096;
    let selected = routing.indices.iter().copied().collect::<BTreeSet<_>>();
    let mut parts = vec![0.; selected.len() * count];
    // Ascending expert order preserves the reference's FP32 accumulation order.
    for (slot, id) in selected.iter().enumerate() {
        let e = ExpertWeights::load(c, layer, Some(*id as usize))?;
        let requests = (0..rows)
            .filter_map(|r| {
                routing.indices[r * 6..(r + 1) * 6]
                    .iter()
                    .position(|v| v == id)
                    .map(|k| (r, k))
            })
            .collect::<Vec<_>>();
        let mut input = Vec::new();
        let mut rw = Vec::new();
        for (r, k) in &requests {
            input.extend_from_slice(&x[r * 4096..(r + 1) * 4096]);
            rw.push(routing.weights[r * 6 + k]);
        }
        let mut y = vec![0.; requests.len() * 4096];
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
                y.as_mut_ptr(),
                requests.len() as i32,
                4096,
                2048,
            )
        };
        ensure!(status == 0, "expert CUDA error{status}");
        for (i, (r, _)) in requests.iter().enumerate() {
            parts[(slot * rows + r) * 4096..(slot * rows + r + 1) * 4096]
                .copy_from_slice(&y[i * 4096..(i + 1) * 4096]);
        }
    }
    let e = ExpertWeights::load(c, layer, None)?;
    let mut shared = vec![0.; count];
    let status = unsafe {
        shared_expert_fixture(
            x.as_ptr(),
            e.w1.as_ptr(),
            e.s1.as_ptr(),
            e.w3.as_ptr(),
            e.s3.as_ptr(),
            e.w2.as_ptr(),
            e.s2.as_ptr(),
            shared.as_mut_ptr(),
            rows as i32,
            4096,
            2048,
        )
    };
    ensure!(status == 0, "shared CUDA error{status}");
    let mut routed = vec![0.; count];
    let mut output = vec![0.; count];
    let status = unsafe {
        moe_sum_fixture(
            parts.as_ptr(),
            shared.as_ptr(),
            routed.as_mut_ptr(),
            output.as_mut_ptr(),
            selected.len() as i32,
            count as i32,
        )
    };
    ensure!(status == 0, "MoE reduction CUDA error{status}");
    ensure!(
        routed
            .iter()
            .chain(&shared)
            .chain(&output)
            .all(|x| x.is_finite()),
        "nonfinite expert output"
    );
    Ok(MoeOutput {
        routing,
        routed,
        shared,
        output,
    })
}
