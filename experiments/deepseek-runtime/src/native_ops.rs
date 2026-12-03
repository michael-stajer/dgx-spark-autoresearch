//! Scalar native operations reused by the initial trained correctness runtime.
use anyhow::{Result, ensure};
unsafe extern "C" {
    fn layer_op_fixture(
        mode: i32,
        x: *const f32,
        w: *const f32,
        c: *const u8,
        s: *const u8,
        a: *const f32,
        out: *mut f32,
        rows: i32,
        n: i32,
        k: i32,
    ) -> i32;
}
pub fn op(
    mode: i32,
    x: &[f32],
    w: &[f32],
    codes: &[u8],
    scales: &[u8],
    aux: &[f32],
    rows: usize,
    n: usize,
    k: usize,
) -> Result<Vec<f32>> {
    ensure!(
        rows >= 1 && rows <= 512 && n >= 1 && n <= 32768 && k <= 8192,
        "invalid native operation dimensions"
    );
    let inputs = rows
        .checked_mul(if [0, 1, 6, 9, 10].contains(&mode) {
            k
        } else {
            n
        })
        .ok_or_else(|| anyhow::anyhow!("native size overflow"))?;
    ensure!(
        x.len() == inputs && x.iter().all(|v| v.is_finite()),
        "native input shape or value"
    );
    match mode {
        0 => ensure!(
            n % 128 == 0
                && k > 0
                && k % 128 == 0
                && codes.len() == n * k
                && scales.len() == n * k / 16384,
            "FP8 matrix/scale shape"
        ),
        9 => ensure!(
            k > 0 && codes.len() == n * k * 2,
            "native BF16 weight shape"
        ),
        10 => ensure!(
            n % 128 == 0
                && k > 0
                && k % 128 == 0
                && codes.len() == n * k
                && scales.len() == n * k / 16384,
            "native FP8 BF16 weight shape"
        ),
        1 | 6 => ensure!(
            k > 0 && w.len() == n * k && w.iter().all(|v| v.is_finite()),
            "floating matrix shape/value"
        ),
        2 | 3 => ensure!(
            w.len() == n && w.iter().all(|v| v.is_finite()),
            "norm weight shape/value"
        ),
        4 => ensure!(
            n >= 64 && aux.len() == 64 && [0, 1].contains(&k),
            "RoPE shape or direction"
        ),
        5 => ensure!(n >= 64 && n % 64 == 0, "KV QAT shape"),
        7 => ensure!(n == 128, "indexer rotation shape"),
        8 => ensure!(
            aux.len() == 1 && aux[0].is_finite(),
            "index scale shape/value"
        ),
        _ => anyhow::bail!("unknown native operation"),
    }
    let mut out = vec![0.; rows * n];
    let status = unsafe {
        layer_op_fixture(
            mode,
            x.as_ptr(),
            w.as_ptr(),
            codes.as_ptr(),
            scales.as_ptr(),
            aux.as_ptr(),
            out.as_mut_ptr(),
            rows as i32,
            n as i32,
            k as i32,
        )
    };
    ensure!(status == 0, "native layer op{mode} CUDA error{status}");
    ensure!(
        out.iter().all(|x| x.is_finite()),
        "nonfinite native layer output"
    );
    Ok(out)
}
