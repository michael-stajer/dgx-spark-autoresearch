//! Four-stream V4 Hyper-Connections; correctness implementation, not a tuned kernel.
use crate::{floats, moe};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
unsafe extern "C" {
    fn hc_fixture(
        input: *const f32,
        branch: *const f32,
        weight: *const f32,
        scale: *const f32,
        base: *const f32,
        norm_weight: *const f32,
        pre: *mut f32,
        normalized: *mut f32,
        output: *mut f32,
        pre_weight: *mut f32,
        post_weight: *mut f32,
        comb: *mut f32,
        rows: i32,
        n: i32,
    ) -> i32;
}
pub fn run(v: &Value, rows: usize, n: usize) -> Result<Value> {
    ensure!(n % 128 == 0 && n <= 512, "invalid HC width");
    let input = floats(&v["hc_input"], rows * 4 * n)?;
    let branch = floats(&v["branch"], rows * n)?;
    let weight = floats(&v["hc_weight"], 24 * 4 * n)?;
    let scale = floats(&v["hc_scale"], 3)?;
    let base = floats(&v["hc_base"], 24)?;
    let norm = floats(&v["norm_weight"], n)?;
    ensure!(
        input
            .iter()
            .chain(&branch)
            .chain(&norm)
            .all(|x| x.abs() <= 1e3),
        "HC input magnitude too large"
    );
    ensure!(
        weight
            .iter()
            .chain(&scale)
            .chain(&base)
            .all(|x| x.abs() <= 10.),
        "HC parameter magnitude too large"
    );
    let mut pre = vec![0f32; rows * n];
    let mut normalized = vec![0f32; rows * n];
    let mut output = vec![0f32; rows * 4 * n];
    let mut pw = vec![0f32; rows * 4];
    let mut post = vec![0f32; rows * 4];
    let mut comb = vec![0f32; rows * 16];
    let status = unsafe {
        hc_fixture(
            input.as_ptr(),
            branch.as_ptr(),
            weight.as_ptr(),
            scale.as_ptr(),
            base.as_ptr(),
            norm.as_ptr(),
            pre.as_mut_ptr(),
            normalized.as_mut_ptr(),
            output.as_mut_ptr(),
            pw.as_mut_ptr(),
            post.as_mut_ptr(),
            comb.as_mut_ptr(),
            rows as i32,
            n as i32,
        )
    };
    ensure!(status == 0, "HC CUDA error {status}");
    ensure!(
        pre.iter()
            .chain(&normalized)
            .chain(&output)
            .chain(&pw)
            .chain(&post)
            .chain(&comb)
            .all(|x| x.is_finite()),
        "nonfinite HC output"
    );
    Ok(
        json!({"pre":pre,"normalized":normalized,"output":output,"pre_weight":pw,"post_weight":post,"comb":comb,"full_model":false}),
    )
}
/// Compose HC pre, RMSNorm, complete gated MoE, and HC post for the FFN branch.
pub fn ffn(v: &Value, rows: usize, n: usize) -> Result<Value> {
    let mut first = v.clone();
    first["branch"] = json!(vec![0f32; rows * n]);
    let before = run(&first, rows, n)?;
    let mut layer = v.clone();
    layer["input"] = before["normalized"].clone();
    let experts = moe::gated(&layer, rows, n)?;
    layer["branch"] = experts["output"].clone();
    let after = run(&layer, rows, n)?;
    Ok(
        json!({"output":after["output"],"normalized":before["normalized"],"moe_output":experts["output"],"indices":experts["indices"],"weights":experts["weights"],"synthetic_ffn_branch":true,"full_model":false}),
    )
}
