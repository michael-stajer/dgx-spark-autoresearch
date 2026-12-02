use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::io::{self, BufRead};
unsafe extern "C" {
    fn route_fixture(
        mode: i32,
        x: *const f32,
        bias: *const f32,
        ids: *const i32,
        w: *mut f32,
        out: *mut i32,
        rows: i32,
        us: *mut f32,
    ) -> i32;
}
fn floats(v: &Value, n: usize) -> Result<Vec<f32>> {
    let a = v
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("array required"))?;
    ensure!(a.len() == n, "invalid shape");
    a.iter()
        .map(|x| {
            let d = x
                .as_f64()
                .ok_or_else(|| anyhow::anyhow!("float required"))? as f32;
            ensure!(d.is_finite(), "finite float required");
            Ok(d)
        })
        .collect()
}
fn run(v: Value) -> Result<Value> {
    let mode = v["mode"]
        .as_u64()
        .ok_or_else(|| anyhow::anyhow!("mode required"))?;
    ensure!(mode <= 2, "invalid mode");
    let rows = v["rows"]
        .as_u64()
        .ok_or_else(|| anyhow::anyhow!("rows required"))? as usize;
    ensure!((1..=8).contains(&rows), "rows outside1..8");
    let x = floats(&v["logits"], rows * 256)?;
    let bias = floats(&v["bias"], 256)?;
    let ids: Vec<i32> = if mode == 2 {
        let a = v["ids"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("hash ids required"))?;
        ensure!(a.len() == rows * 6, "hash shape");
        a.iter()
            .map(|x| {
                let i = x
                    .as_i64()
                    .ok_or_else(|| anyhow::anyhow!("integer id required"))?;
                ensure!((0..256).contains(&i), "expert id out of range");
                Ok(i as i32)
            })
            .collect::<Result<_>>()?
    } else {
        vec![0; rows * 6]
    };
    let mem = std::fs::read_to_string("/proc/meminfo")?;
    let kib: usize = mem
        .lines()
        .find_map(|l| l.strip_prefix("MemAvailable:"))
        .unwrap_or("")
        .split_whitespace()
        .next()
        .unwrap_or("0")
        .parse()?;
    ensure!(kib >= 16 * 1024 * 1024, "need16GiB available RAM");
    ensure!(
        std::env::var_os("CUDA_DEVICE_MODALITY").is_none(),
        "unset CUDA_DEVICE_MODALITY"
    );
    let (mut w, mut out, mut us) = (vec![0f32; rows * 6], vec![0i32; rows * 6], 0f32);
    let err = unsafe {
        route_fixture(
            mode as i32,
            x.as_ptr(),
            bias.as_ptr(),
            ids.as_ptr(),
            w.as_mut_ptr(),
            out.as_mut_ptr(),
            rows as i32,
            &mut us,
        )
    };
    ensure!(err == 0, "GB10 routing CUDA error {err}");
    ensure!(
        w.iter().all(|v| v.is_finite()) && out.iter().all(|i| (0..256).contains(i)),
        "nonfinite routing result"
    );
    for row in w.chunks_exact(6) {
        ensure!(
            (row.iter().sum::<f32>() - 1.5).abs() < 1e-5,
            "invalid routing weight sum"
        );
    }
    Ok(json!({"weights":w,"indices":out,"kernel_us":us,"rows":rows,"mode":mode,"full_model":false}))
}
fn main() -> Result<()> {
    for line in io::stdin().lock().lines() {
        let v = serde_json::from_str(&line?)?;
        println!("{}", run(v)?);
    }
    Ok(())
}
