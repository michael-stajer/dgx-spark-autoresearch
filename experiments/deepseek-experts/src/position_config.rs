//! CPU-only request validation and native V4 step scheduling.
use crate::{position, size};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
pub fn native(v: &Value) -> Result<bool> {
    match v.get("native_frequencies") {
        None => Ok(false),
        Some(Value::Bool(b)) => Ok(*b),
        _ => anyhow::bail!("native_frequencies must be a boolean"),
    }
}
pub fn step(position: usize, ratio: usize) -> Result<Value> {
    let query = position::frequencies(position, ratio).map_err(anyhow::Error::msg)?;
    let compressed = if ratio == 0 {
        Vec::new()
    } else {
        position::compressed_frequencies(position, ratio).map_err(anyhow::Error::msg)?
    };
    Ok(json!({"query":query,"compressed":compressed}))
}
pub fn diagnostic(v: &Value) -> Result<Value> {
    let position = size(v, "position", 0, position::CONTEXT - 1)?;
    let ratio = size(v, "ratio", 0, 128)?;
    ensure!(
        v.get("frequencies").is_none(),
        "diagnostic generates native frequencies"
    );
    step(position, ratio)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_ambiguous_modes() {
        assert!(!native(&json!({})).unwrap());
        assert!(native(&json!({"native_frequencies":true})).unwrap());
        for a in [json!(1), json!("true"), Value::Null] {
            assert!(native(&json!({"native_frequencies":a})).is_err());
        }
    }
    #[test]
    fn group_start_not_decode_position() {
        for ratio in [4, 128] {
            let end = 2 * ratio - 1;
            let v = step(end, ratio).unwrap();
            assert_eq!(
                v["compressed"],
                json!(position::frequencies(ratio, ratio).unwrap())
            );
            assert_ne!(v["compressed"], v["query"]);
            assert_eq!(step(end - 1, ratio).unwrap()["compressed"], json!([]));
        }
    }
}
