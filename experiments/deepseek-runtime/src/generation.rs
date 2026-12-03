//! Disk-streamed trained backbone proof. Deliberately bounded; no serving claim.
use crate::{
    attention,
    checkpoint::{Catalog, Dtype},
    ffn,
    hc::{self, HcWeights, floating},
    layer,
};
use anyhow::{Result, ensure};
use serde::Serialize;
pub(crate) fn embedding(c: &Catalog, token: u64) -> Result<Vec<f32>> {
    ensure!(token < 129280, "token outside vocabulary");
    c.require("embed.weight", Dtype::BF16, &[129280, 4096])?;
    let raw = c.row("embed.weight", token)?;
    let row = raw
        .chunks_exact(2)
        .map(|b| f32::from_bits((u16::from_le_bytes(b.try_into().unwrap()) as u32) << 16))
        .collect::<Vec<_>>();
    ensure!(row.iter().all(|x| x.is_finite()), "nonfinite embedding");
    let mut out = Vec::with_capacity(16384);
    for _ in 0..4 {
        out.extend_from_slice(&row);
    }
    Ok(out)
}
pub(crate) fn head(c: &Catalog, x: &[f32]) -> Result<Vec<f32>> {
    head_batch(c, x, 1)
}
pub(crate) fn head_batch(c: &Catalog, x: &[f32], rows: usize) -> Result<Vec<f32>> {
    ensure!(
        (1..=8).contains(&rows) && x.len() == rows * 16384,
        "head batch shape"
    );
    let mut weight = floating(c, "hc_head_fn", Dtype::F32, &[4, 16384])?;
    weight.resize(24 * 16384, 0.);
    let mut base = floating(c, "hc_head_base", Dtype::F32, &[4])?;
    base.resize(24, 0.);
    let scale = floating(c, "hc_head_scale", Dtype::F32, &[1])?[0];
    let norm = floating(c, "norm.weight", Dtype::BF16, &[4096])?;
    let w = HcWeights {
        hc_weight: weight,
        hc_base: base,
        hc_scale: vec![scale, 0., 0.],
        norm_weight: norm,
    };
    let hidden = hc::execute(&w, rows, x, &vec![0.; rows * 4096])?.normalized;
    c.require("head.weight", Dtype::BF16, &[129280, 4096])?;
    let native_head = c.native("head.weight", 2 * 1024 * 1024 * 1024)?;
    let mut logits = vec![0.; rows * 129280];
    for start in (0..129280).step_by(8192) {
        let count = 8192.min(129280 - start);
        let raw = &native_head[start * 4096 * 2..(start + count) * 4096 * 2];
        let chunk = layer::op(9, &hidden, &[], raw, &[], &[], rows, count, 4096)?;
        for r in 0..rows {
            logits[r * 129280 + start..r * 129280 + start + count]
                .copy_from_slice(&chunk[r * count..(r + 1) * count]);
        }
    }
    Ok(logits)
}
#[derive(Serialize)]
pub struct Generation {
    pub tokens: Vec<u64>,
    pub logits: Vec<Vec<f32>>,
    pub trained_backbone_layers: usize,
    pub disk_streamed_weights: bool,
    pub full_model_serving: bool,
    pub context_limit: usize,
}
pub fn run(c: &Catalog, prompt: &[u64], steps: usize) -> Result<Generation> {
    ensure!(
        (1..=8).contains(&prompt.len())
            && (1..=4).contains(&steps)
            && prompt.iter().all(|t| *t < 129280),
        "proof accepts1..8 prompt tokens and1..4 generated tokens"
    );
    let mut states = (0..43)
        .map(|l| attention::State::new(1, crate::model::ratio(l) as usize))
        .collect::<Result<Vec<_>>>()?;
    let mut tokens = Vec::new();
    let mut logit_trace = Vec::new();
    let mut current = prompt[0];
    for pos in 0..prompt.len() + steps - 1 {
        if pos < prompt.len() {
            current = prompt[pos];
        }
        let mut x = embedding(c, current)?;
        for (l, state) in states.iter_mut().enumerate() {
            x = block(c, l, current, &x, state)?;
            eprintln!("trained backbone position{pos} layer{l} complete");
        }
        if pos + 1 >= prompt.len() {
            let logits = head(c, &x)?;
            let best = (0..logits.len())
                .max_by(|a, b| logits[*a].total_cmp(&logits[*b]).then_with(|| b.cmp(a)))
                .unwrap();
            current = best as u64;
            tokens.push(current);
            logit_trace.push(logits);
            if current == 1 {
                break;
            }
        }
    }
    Ok(Generation {
        tokens,
        logits: logit_trace,
        trained_backbone_layers: 43,
        disk_streamed_weights: true,
        full_model_serving: false,
        context_limit: 512,
    })
}

pub(crate) fn block(
    c: &Catalog,
    l: usize,
    token: u64,
    x: &[f32],
    state: &mut attention::State,
) -> Result<Vec<f32>> {
    block_batch(c, l, &[token], x, state)
}
pub(crate) fn block_batch(
    c: &Catalog,
    l: usize,
    tokens: &[u64],
    x: &[f32],
    state: &mut attention::State,
) -> Result<Vec<f32>> {
    let rows = tokens.len();
    ensure!(
        (1..=8).contains(&rows) && state.rows == rows && x.len() == rows * 16384,
        "block batch shape"
    );
    let w = HcWeights::load(c, l, "attn")?;
    let pre = hc::execute(&w, rows, x, &vec![0.; rows * 4096])?;
    let normalized = &pre.normalized;
    let attended = attention::execute(c, l, &normalized, state)?;
    let updated = hc::apply(&pre, rows, x, &attended.output)?;
    Ok(ffn::execute(c, l, tokens, &updated)?.output)
}
