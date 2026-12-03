//! Decode attention with the V4 reference's physical sliding-window cache.
//! Compression and query projection finish before entering this arithmetic fixture.
use crate::{attention, floats, size};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
pub const WINDOW: usize = 128;

pub fn window_indices(position: usize) -> Vec<i32> {
    if position < WINDOW - 1 {
        (0..WINDOW)
            .map(|i| if i <= position { i as i32 } else { -1 })
            .collect()
    } else {
        let oldest = (position + 1) % WINDOW;
        (0..WINDOW)
            .map(|i| ((oldest + i) % WINDOW) as i32)
            .collect()
    }
}

pub fn run(v: &Value, rows: usize, dim: usize) -> Result<Value> {
    ensure!(
        [64, 128, 512].contains(&dim),
        "attention dimensions64/128/512 only"
    );
    let heads = size(v, "heads", 1, 64)?;
    let position = size(v, "position", 0, 1_048_575)?;
    let ratio = size(v, "ratio", 0, 128)?;
    ensure!(
        [0, 4, 128].contains(&ratio),
        "unsupported compression ratio"
    );
    let groups = if ratio == 0 {
        0
    } else {
        (position + 1) / ratio
    };
    // This is an explicit fixture budget, not a supported production context limit.
    ensure!(groups <= 3968, "compressed cache exceeds fixture capacity");
    let slots = WINDOW + groups;
    ensure!(
        rows * slots * dim <= 16 * 1024 * 1024,
        "cache exceeds fixture work budget"
    );
    let mut cache = floats(&v["window_cache"], rows * WINDOW * dim)?;
    let current = floats(&v["new_kv"], rows * dim)?;
    let compressed = floats(&v["compressed_cache"], rows * groups * dim)?;
    ensure!(
        cache
            .iter()
            .chain(&current)
            .chain(&compressed)
            .all(|a| a.abs() <= 100.),
        "cache magnitude outside bounds"
    );
    for r in 0..rows {
        let offset = (r * WINDOW + position % WINDOW) * dim;
        cache[offset..offset + dim].copy_from_slice(&current[r * dim..(r + 1) * dim]);
    }
    let window = window_indices(position);
    let mut indices = Vec::new();
    let top = if ratio == 4 {
        let selected = size(v, "selected", 0, 512.min(groups))?;
        let a = v["compressed_indices"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("compressed indices required"))?;
        ensure!(a.len() == rows * selected, "selected index shape");
        for r in 0..rows {
            indices.extend_from_slice(&window);
            for id in &a[r * selected..(r + 1) * selected] {
                let id = id
                    .as_i64()
                    .ok_or_else(|| anyhow::anyhow!("integer compressed ID required"))?;
                ensure!(
                    id >= -1 && id < groups as i64,
                    "compressed ID outside visible cache"
                );
                indices.push(if id == -1 {
                    -1
                } else {
                    id as i32 + WINDOW as i32
                });
            }
        }
        WINDOW + selected
    } else {
        for _ in 0..rows {
            indices.extend_from_slice(&window);
            indices.extend((0..groups).map(|i| (WINDOW + i) as i32));
        }
        WINDOW + groups
    };
    let mut combined = Vec::with_capacity(rows * slots * dim);
    for r in 0..rows {
        combined.extend_from_slice(&cache[r * WINDOW * dim..(r + 1) * WINDOW * dim]);
        combined.extend_from_slice(&compressed[r * groups * dim..(r + 1) * groups * dim]);
    }
    let result = attention::run(
        &json!({"heads":heads,"slots":slots,"top":top,
        "q":v["q"],"kv":combined,"sink":v["sink"],"indices":indices,"softmax_scale":v["softmax_scale"]}),
        rows,
        dim,
    )?;
    Ok(
        json!({"output":result["output"],"window_cache":cache,"indices":indices,
        "cache_layout":"circular window, compressed entries at offset128",
        "query_projection":false,"compression_computed":false,"full_model":false}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ring_indices_preserve_time_order_and_mask_unwritten_slots() {
        for p in [
            0usize, 1, 63, 64, 126, 127, 128, 129, 255, 256, 65_535, 1_048_575,
        ] {
            let ids = window_indices(p);
            assert_eq!(ids.len(), WINDOW);
            let actual: Vec<i32> = ids.into_iter().filter(|i| *i >= 0).collect();
            let expected: Vec<i32> = ((p + 1).saturating_sub(WINDOW)..=p)
                .map(|i| (i % WINDOW) as i32)
                .collect();
            assert_eq!(actual, expected);
        }
    }
    #[test]
    fn compressed_selection_rejects_future_entries_before_cuda() {
        let mut v = json!({"heads":1,"position":3,"ratio":4,"selected":1,
            "window_cache":vec![0.;128*64],"new_kv":vec![0.;64],
            "compressed_cache":vec![0.;64],"compressed_indices":[1]});
        assert!(run(&v, 1, 64).is_err());
        v["compressed_indices"] = json!([-2]);
        assert!(run(&v, 1, 64).is_err());
    }
}
