mod attention;
mod checkpoint;
mod circular;
mod compressed_decode;
mod compressed_tiny;
mod compressor;
mod hc;
mod indexer;
mod layer;
mod moe;
mod position;
mod position_config;
mod prefill;
mod projections;
mod tiny;
mod worker;
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::io::{self, BufRead};
unsafe extern "C" {
    fn full_expert_fixture(
        input: *const f32,
        weights: *const f32,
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
    fn quant_fixture(input: *const f32, out: *mut u8, scales: *mut u8, count: i32) -> i32;
    fn expert_fixture(
        mode: i32,
        gate: *const f32,
        up: *const f32,
        weight: *const f32,
        a: *const u8,
        w: *const u8,
        sa: *const u8,
        sw: *const u8,
        out: *mut f32,
        rows: i32,
        n: i32,
        k: i32,
        limit: f32,
    ) -> i32;
}
fn size(v: &Value, key: &str, lo: usize, hi: usize) -> Result<usize> {
    let n = v[key]
        .as_u64()
        .ok_or_else(|| anyhow::anyhow!("integer {key} required"))?;
    ensure!(n >= lo as u64 && n <= hi as u64, "{key} out of bounds");
    Ok(n as usize)
}
fn floats(v: &Value, n: usize) -> Result<Vec<f32>> {
    let a = v
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("float array required"))?;
    ensure!(a.len() == n, "invalid shape");
    a.iter()
        .map(|x| {
            let f = x
                .as_f64()
                .ok_or_else(|| anyhow::anyhow!("number required"))? as f32;
            ensure!(f.is_finite(), "finite number required");
            Ok(f)
        })
        .collect()
}
fn bytes(v: &Value, n: usize) -> Result<Vec<u8>> {
    let a = v
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("byte array required"))?;
    ensure!(a.len() == n, "invalid shape");
    a.iter()
        .map(|x| {
            let b = x.as_u64().ok_or_else(|| anyhow::anyhow!("byte required"))?;
            ensure!(b <= 255, "byte out of range");
            Ok(b as u8)
        })
        .collect()
}
fn run(v: Value) -> Result<Value> {
    let mode = size(&v, "mode", 0, 23)?;
    if mode == 22 {
        return position_config::diagnostic(&v);
    }
    let rows = size(&v, "rows", 1, 8)?;
    let n = size(&v, "n", 1, 4096)?;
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
    if mode == 23 {
        return prefill::run(&v, rows, n);
    }
    if mode == 21 {
        return compressed_tiny::run(&v, rows, n);
    }
    if mode == 18 || mode == 20 {
        return projections::run(&v, rows, n);
    }
    if mode == 19 {
        return projections::output(&v, rows, n);
    }
    if mode == 17 {
        return circular::run(&v, rows, n);
    }
    if mode == 16 {
        return indexer::learned(&v, rows, n);
    }
    if mode == 14 || mode == 15 {
        return indexer::run(&v, rows, n, mode == 15);
    }
    if mode == 12 || mode == 13 {
        return compressor::run(&v, rows, n, mode == 13);
    }
    let mut g = Vec::new();
    let mut u = Vec::new();
    let mut weights = Vec::new();
    let mut a = Vec::new();
    let mut w = Vec::new();
    let mut sa = Vec::new();
    let mut sw = Vec::new();
    let mut k = 0;
    let mut limit = 0f32;
    if mode == 0 {
        g = floats(&v["gate"], rows * n)?;
        u = floats(&v["up"], rows * n)?;
        weights = floats(&v["weights"], rows)?;
        ensure!(
            g.iter().chain(u.iter()).all(|x| x.abs() <= 1e30),
            "activation magnitude too large"
        );
        ensure!(
            weights.iter().all(|x| *x >= 0. && *x <= 1.5),
            "route weights outside0..1.5"
        );
        limit = v["limit"]
            .as_f64()
            .ok_or_else(|| anyhow::anyhow!("limit required"))? as f32;
        ensure!(limit == 0. || limit == 10., "supported limits0 or10");
    } else if mode == 1 {
        k = size(&v, "k", 128, 4096)?;
        ensure!(k % 128 == 0 && n <= 128, "invalid projection dimensions");
        a = bytes(&v["activation"], rows * k)?;
        w = bytes(&v["packed_weight"], n * k / 2)?;
        sa = bytes(&v["activation_scale"], rows * k / 128)?;
        sw = bytes(&v["weight_scale"], n * k / 32)?;
        ensure!(a.iter().all(|b| b & 127 != 127), "FP8 NaN code");
        ensure!(
            sa.iter().chain(sw.iter()).all(|b| *b >= 95 && *b <= 159),
            "fixture scales outside2^-32..2^32"
        );
    }
    if mode == 4 {
        return moe::run(&v, rows, n);
    }
    if mode == 5 {
        return moe::reduce(&v, rows, n);
    }
    if mode == 6 {
        return moe::gated(&v, rows, n);
    }
    if mode == 7 {
        return hc::run(&v, rows, n);
    }
    if mode == 8 {
        return hc::ffn(&v, rows, n);
    }
    if mode == 9 {
        return attention::run(&v, rows, n);
    }
    if mode == 10 {
        return layer::run(&v, rows, n);
    }
    if mode == 11 {
        return tiny::run(&v, rows, n);
    }
    if mode == 2 || mode == 3 {
        ensure!(
            n % 128 == 0 && (n <= 512 || (mode == 3 && rows == 1 && n == 4096)),
            "input width must be128..512 in multiples of128"
        );
        let x = floats(&v["input"], rows * n)?;
        ensure!(
            x.iter().all(|f| f.abs() <= 1e10),
            "input magnitude too large"
        );
        if mode == 2 {
            let mut out = vec![0u8; rows * n];
            let mut scales = vec![0u8; rows * n / 128];
            let e = unsafe {
                quant_fixture(
                    x.as_ptr(),
                    out.as_mut_ptr(),
                    scales.as_mut_ptr(),
                    (rows * n) as i32,
                )
            };
            ensure!(e == 0, "quant CUDA error {e}");
            return Ok(json!({"activation":out,"activation_scale":scales,"full_model":false}));
        }
        let hidden = size(&v, "hidden", 128, 2048)?;
        ensure!(
            (n <= 512 && hidden <= 512) || (rows == 1 && n == 4096 && hidden == 2048),
            "unsupported real expert shape"
        );
        ensure!(hidden % 128 == 0, "invalid hidden width");
        let weights = floats(&v["weights"], rows)?;
        ensure!(
            weights.iter().all(|x| *x >= 0. && *x <= 1.5),
            "invalid route weights"
        );
        let w1 = bytes(&v["w1"], hidden * n / 2)?;
        let w3 = bytes(&v["w3"], hidden * n / 2)?;
        let w2 = bytes(&v["w2"], n * hidden / 2)?;
        let s1 = bytes(&v["s1"], hidden * n / 32)?;
        let s3 = bytes(&v["s3"], hidden * n / 32)?;
        let s2 = bytes(&v["s2"], n * hidden / 32)?;
        ensure!(
            s1.iter()
                .chain(s3.iter())
                .chain(s2.iter())
                .all(|b| *b >= 119 && *b <= 127),
            "expert fixture scales outside2^-8..1"
        );
        let mut out = vec![0f32; rows * n];
        let e = unsafe {
            full_expert_fixture(
                x.as_ptr(),
                weights.as_ptr(),
                w1.as_ptr(),
                s1.as_ptr(),
                w3.as_ptr(),
                s3.as_ptr(),
                w2.as_ptr(),
                s2.as_ptr(),
                out.as_mut_ptr(),
                rows as i32,
                n as i32,
                hidden as i32,
            )
        };
        ensure!(e == 0, "full expert CUDA error {e}");
        ensure!(out.iter().all(|x| x.is_finite()), "nonfinite expert output");
        return Ok(json!({"output":out,"synthetic_expert":true,"full_model":false}));
    }
    let mut out = vec![0f32; rows * n];
    let e = unsafe {
        expert_fixture(
            mode as i32,
            g.as_ptr(),
            u.as_ptr(),
            weights.as_ptr(),
            a.as_ptr(),
            w.as_ptr(),
            sa.as_ptr(),
            sw.as_ptr(),
            out.as_mut_ptr(),
            rows as i32,
            n as i32,
            k as i32,
            limit,
        )
    };
    ensure!(e == 0, "expert CUDA error {e}");
    ensure!(out.iter().all(|x| x.is_finite()), "nonfinite output");
    Ok(json!({"output":out,"mode":mode,"rows":rows,"full_model":false}))
}
fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let (checkpoint, checkpoint_mode) = if args.len() == 4 && args[1] == "--compressor-checkpoint" {
        (
            Some(checkpoint::compressor(
                std::path::Path::new(&args[2]),
                args[3].parse()?,
            )?),
            13,
        )
    } else if args.len() == 4 && args[1] == "--indexer-checkpoint" {
        (
            Some(checkpoint::indexer(
                std::path::Path::new(&args[2]),
                args[3].parse()?,
            )?),
            16,
        )
    } else if args.len() == 5 && args[1] == "--compressed-attention-checkpoint" {
        (
            Some(checkpoint::compressed_attention_group(
                std::path::Path::new(&args[2]),
                args[3].parse()?,
                args[4].parse()?,
            )?),
            20,
        )
    } else if args.len() == 5 && args[1] == "--output-group-checkpoint" {
        (
            Some(checkpoint::output_group(
                std::path::Path::new(&args[2]),
                args[3].parse()?,
                args[4].parse()?,
            )?),
            19,
        )
    } else {
        ensure!(
            args.len() == 1,
            "use --compressor-checkpoint/--indexer-checkpoint ROOT LAYER or --output-group-checkpoint/--compressed-attention-checkpoint ROOT LAYER GROUP"
        );
        (None, 0)
    };
    for line in io::stdin().lock().lines() {
        let mut v: Value = serde_json::from_str(&line?)?;
        if let Some(weights) = &checkpoint {
            ensure!(
                v["mode"] == checkpoint_mode,
                "request mode does not match checkpoint fixture"
            );
            let object = v
                .as_object_mut()
                .ok_or_else(|| anyhow::anyhow!("request object required"))?;
            for (key, value) in weights.as_object().unwrap() {
                if checkpoint_mode == 20 && (key == "compressor" || key == "indexer") {
                    fn merge(target: &mut Value, weights: &Value) {
                        if let (Some(a), Some(b)) = (target.as_object_mut(), weights.as_object()) {
                            for (k, v) in b {
                                if let Some(old) = a.get_mut(k) {
                                    merge(old, v);
                                } else {
                                    a.insert(k.clone(), v.clone());
                                }
                            }
                        } else {
                            *target = weights.clone();
                        }
                    }
                    merge(object.entry(key.clone()).or_insert(json!({})), value);
                } else {
                    object.insert(key.clone(), value.clone());
                }
            }
        }
        println!("{}", run(v)?);
    }
    Ok(())
}
