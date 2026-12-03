//! One complete trained V4 FFN branch, carrying all four HC streams.
use crate::{checkpoint::Catalog, hc, moe};
use anyhow::{Result, ensure};
use serde::Serialize;
#[derive(Serialize)]
pub struct FfnOutput {
    pub normalized: Vec<f32>,
    pub moe: moe::MoeOutput,
    pub output: Vec<f32>,
}
pub fn execute(c: &Catalog, layer: usize, tokens: &[u64], hidden: &[f32]) -> Result<FfnOutput> {
    let rows = tokens.len();
    ensure!(
        (1..=8).contains(&rows) && hidden.len() == rows * 16384,
        "invalid FFN hidden state"
    );
    let w = hc::HcWeights::load(c, layer, "ffn")?;
    let pre = hc::execute(&w, rows, hidden, &vec![0.; rows * 4096])?;
    let moe = moe::execute(c, layer, tokens, &pre.normalized)?;
    let post = hc::execute(&w, rows, hidden, &moe.output)?;
    Ok(FfnOutput {
        normalized: pre.normalized,
        moe,
        output: post.output,
    })
}
