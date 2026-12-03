//! Validation adapters for the already-qualified compressor and indexer operators.
use anyhow::{Context, Result, ensure};
use serde_json::Value;
pub fn size(v: &Value, key: &str, lo: usize, hi: usize) -> Result<usize> {
    let n = v[key].as_u64().context("integer size required")?;
    ensure!((lo as u64..=hi as u64).contains(&n), "{key} outside bounds");
    Ok(n as usize)
}
pub fn floats(v: &Value, n: usize) -> Result<Vec<f32>> {
    let a = v.as_array().context("float array required")?;
    ensure!(a.len() == n, "float array shape mismatch");
    a.iter()
        .map(|x| {
            let f = x.as_f64().context("number required")? as f32;
            ensure!(f.is_finite(), "finite float required");
            Ok(f)
        })
        .collect()
}
pub fn bytes(v: &Value, n: usize) -> Result<Vec<u8>> {
    let a = v.as_array().context("byte array required")?;
    ensure!(a.len() == n, "byte array shape mismatch");
    a.iter()
        .map(|x| {
            let b = x.as_u64().context("byte required")?;
            ensure!(b < 256, "byte outside bounds");
            Ok(b as u8)
        })
        .collect()
}
