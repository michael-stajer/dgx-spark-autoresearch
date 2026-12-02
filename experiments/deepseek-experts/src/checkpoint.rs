//! Read only bounded compressor tensors, without mapping or loading a complete checkpoint.
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};
const HEADER_CAP: u64 = 32 * 1024 * 1024;
fn small_json(path: &Path) -> Result<Value> {
    let mut f = File::open(path)?;
    ensure!(
        f.metadata()?.len() <= HEADER_CAP,
        "JSON metadata exceeds cap"
    );
    let mut bytes = Vec::new();
    f.by_ref().take(HEADER_CAP + 1).read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 <= HEADER_CAP,
        "JSON metadata exceeds cap"
    );
    Ok(serde_json::from_slice(&bytes)?)
}
fn raw_tensor(
    root: &Path,
    map: &Value,
    key: &str,
    dtype: &str,
    shape: &[usize],
) -> Result<Vec<u8>> {
    let relative = map[key]
        .as_str()
        .context("tensor absent from checkpoint index")?;
    let relative = PathBuf::from(relative);
    ensure!(!relative.is_absolute(), "absolute shard path rejected");
    let path = root.join(relative).canonicalize()?;
    ensure!(path.starts_with(root), "shard escapes checkpoint root");
    let mut file = File::open(path)?;
    let length = file.metadata()?.len();
    let mut prefix = [0u8; 8];
    file.read_exact(&mut prefix)?;
    let header_len = u64::from_le_bytes(prefix);
    ensure!(
        header_len > 0 && header_len <= HEADER_CAP,
        "invalid safetensors header length"
    );
    let data_start = 8u64.checked_add(header_len).context("header overflow")?;
    ensure!(data_start <= length, "truncated safetensors header");
    let mut bytes = vec![0u8; header_len as usize];
    file.read_exact(&mut bytes)?;
    let header: Value = serde_json::from_slice(&bytes)?;
    let meta = &header[key];
    ensure!(
        meta["dtype"].as_str() == Some(dtype),
        "unexpected checkpoint tensor dtype"
    );
    ensure!(
        meta["shape"] == json!(shape),
        "unexpected checkpoint tensor shape"
    );
    let offsets = meta["data_offsets"]
        .as_array()
        .context("tensor offsets missing")?;
    ensure!(offsets.len() == 2, "invalid tensor offsets");
    let start = offsets[0].as_u64().context("invalid start offset")?;
    let end = offsets[1].as_u64().context("invalid end offset")?;
    let count = shape
        .iter()
        .try_fold(1usize, |n, x| n.checked_mul(*x))
        .context("tensor shape overflow")?;
    let bytes_per = match dtype {
        "BF16" => 2,
        "F32" => 4,
        "F8_E4M3" | "F8_E8M0" => 1,
        _ => bail!("unsupported tensor dtype"),
    };
    let expected = count
        .checked_mul(bytes_per)
        .context("tensor byte count overflow")?;
    ensure!(
        expected <= 16 * 1024 * 1024,
        "tensor exceeds bounded reader cap"
    );
    ensure!(
        end >= start && end - start == expected as u64,
        "tensor byte count mismatch"
    );
    ensure!(
        data_start.checked_add(end).is_some_and(|n| n <= length),
        "tensor data outside shard"
    );
    file.seek(SeekFrom::Start(
        data_start.checked_add(start).context("offset overflow")?,
    ))?;
    let mut bytes = vec![0u8; expected];
    file.read_exact(&mut bytes)?;
    Ok(bytes)
}
fn tensor(root: &Path, map: &Value, key: &str, dtype: &str, shape: &[usize]) -> Result<Vec<f32>> {
    ensure!(
        ["BF16", "F32"].contains(&dtype),
        "floating decoder requires BF16 or F32"
    );
    let bytes = raw_tensor(root, map, key, dtype, shape)?;
    let bytes_per = if dtype == "BF16" { 2 } else { 4 };
    let values: Vec<f32> = bytes
        .chunks_exact(bytes_per)
        .map(|chunk| {
            if bytes_per == 2 {
                f32::from_bits((u16::from_le_bytes([chunk[0], chunk[1]]) as u32) << 16)
            } else {
                f32::from_le_bytes(chunk.try_into().unwrap())
            }
        })
        .collect();
    ensure!(
        values.iter().all(|x| x.is_finite()),
        "nonfinite checkpoint tensor"
    );
    Ok(values)
}
pub fn compressor(root: &Path, layer: usize) -> Result<Value> {
    ensure!(layer < 43, "backbone layer required");
    let root = root.canonicalize()?;
    let config = small_json(&root.join("config.json"))?;
    for (key, value) in [
        ("model_type", json!("deepseek_v4")),
        ("hidden_size", json!(4096)),
        ("head_dim", json!(512)),
        ("qk_rope_head_dim", json!(64)),
        ("rms_norm_eps", json!(1e-6)),
    ] {
        ensure!(
            config[key] == value,
            "checkpoint architecture mismatch: {key}"
        );
    }
    let ratio = config["compress_ratios"][layer]
        .as_u64()
        .context("compression ratio missing")? as usize;
    ensure!(
        [4, 128].contains(&ratio),
        "layer has no supported compressor"
    );
    let width = if ratio == 4 { 1024 } else { 512 };
    let index = small_json(&root.join("model.safetensors.index.json"))?;
    let map = &index["weight_map"];
    let prefix = format!("layers.{layer}.attn.compressor");
    Ok(json!({"n":512,"input_dim":4096,"ratio":ratio,
        "ape":tensor(&root,map,&format!("{prefix}.ape"),"F32",&[ratio,width])?,
        "norm":tensor(&root,map,&format!("{prefix}.norm.weight"),"BF16",&[512])?,
        "wkv":tensor(&root,map,&format!("{prefix}.wkv.weight"),"BF16",&[width,4096])?,
        "wgate":tensor(&root,map,&format!("{prefix}.wgate.weight"),"BF16",&[width,4096])?}))
}

pub fn indexer(root: &Path, layer: usize) -> Result<Value> {
    ensure!(layer < 43, "backbone layer required");
    let root = root.canonicalize()?;
    let config = small_json(&root.join("config.json"))?;
    for (key, value) in [
        ("model_type", json!("deepseek_v4")),
        ("hidden_size", json!(4096)),
        ("q_lora_rank", json!(1024)),
        ("index_n_heads", json!(64)),
        ("index_head_dim", json!(128)),
        ("qk_rope_head_dim", json!(64)),
    ] {
        ensure!(
            config[key] == value,
            "checkpoint indexer architecture mismatch: {key}"
        );
    }
    ensure!(
        config["compress_ratios"][layer] == 4,
        "indexer requires ratio4 layer"
    );
    let index = small_json(&root.join("model.safetensors.index.json"))?;
    let map = &index["weight_map"];
    let prefix = format!("layers.{layer}.attn.indexer");
    let codes = raw_tensor(
        &root,
        map,
        &format!("{prefix}.wq_b.weight"),
        "F8_E4M3",
        &[8192, 1024],
    )?;
    let scales = raw_tensor(
        &root,
        map,
        &format!("{prefix}.wq_b.scale"),
        "F8_E8M0",
        &[64, 8],
    )?;
    ensure!(
        codes.iter().all(|b| b & 127 != 127),
        "nonfinite indexer FP8 checkpoint code"
    );
    ensure!(
        scales.iter().all(|b| (95..=159).contains(b)),
        "indexer checkpoint scale outside fixture bounds"
    );
    Ok(json!({"n":4096,"heads":64,"rank":1024,
        "wqb":{"weight":codes,"scale":scales},
        "weights_proj":tensor(&root,map,&format!("{prefix}.weights_proj.weight"),"BF16",&[64,4096])?}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    struct Temp(PathBuf);
    impl Temp {
        fn new() -> Self {
            let p = std::env::temp_dir().join(format!(
                "spark-checkpoint-test-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir(&p).unwrap();
            Self(p)
        }
        fn write(&self, meta: Value, data: &[u8]) {
            let header = serde_json::to_vec(&json!({"test":meta})).unwrap();
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend(header);
            bytes.extend(data);
            std::fs::write(self.0.join("test.safetensors"), bytes).unwrap();
        }
        fn read(&self) -> Result<Vec<f32>> {
            tensor(
                &self.0,
                &json!({"test":"test.safetensors"}),
                "test",
                "BF16",
                &[2],
            )
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    fn meta() -> Value {
        json!({"dtype":"BF16","shape":[2],"data_offsets":[0,4]})
    }
    #[test]
    fn bf16_and_fp32_read_exactly() {
        let t = Temp::new();
        t.write(meta(), &[128, 63, 0, 192]);
        assert_eq!(t.read().unwrap(), vec![1., -2.]);
        t.write(
            json!({"dtype":"F32","shape":[1],"data_offsets":[0,4]}),
            &1.5f32.to_le_bytes(),
        );
        assert_eq!(
            tensor(
                &t.0,
                &json!({"test":"test.safetensors"}),
                "test",
                "F32",
                &[1]
            )
            .unwrap(),
            vec![1.5]
        );
    }
    #[test]
    fn rejects_dtype_and_shape() {
        let t = Temp::new();
        let mut m = meta();
        m["dtype"] = json!("I16");
        t.write(m, &[0; 4]);
        assert!(t.read().is_err());
        let mut m = meta();
        m["shape"] = json!([1, 2]);
        t.write(m, &[0; 4]);
        assert!(t.read().is_err());
    }
    #[test]
    fn rejects_malformed_offsets() {
        let t = Temp::new();
        for offsets in [
            json!([4, 0]),
            json!([0, 3]),
            json!([0, u64::MAX]),
            json!([-1, 3]),
            json!([0]),
            json!([4, 8]),
        ] {
            let mut m = meta();
            m["data_offsets"] = offsets;
            t.write(m, &[0; 4]);
            assert!(t.read().is_err());
        }
    }
    #[test]
    fn rejects_truncated_and_oversized_headers() {
        let t = Temp::new();
        for data in [
            vec![0u8; 7],
            (HEADER_CAP + 1).to_le_bytes().to_vec(),
            16u64.to_le_bytes().to_vec(),
        ] {
            std::fs::write(t.0.join("test.safetensors"), data).unwrap();
            assert!(t.read().is_err());
        }
    }
    #[test]
    fn rejects_nonfinite_and_truncated_tensor() {
        let t = Temp::new();
        t.write(meta(), &[128, 127, 0, 0]);
        assert!(t.read().is_err());
        t.write(meta(), &[0; 3]);
        assert!(t.read().is_err());
    }
    #[test]
    fn rejects_absolute_and_escaping_symlink() {
        let t = Temp::new();
        let other = Temp::new();
        other.write(meta(), &[0; 4]);
        assert!(
            tensor(
                &t.0,
                &json!({"test":other.0.join("test.safetensors")}),
                "test",
                "BF16",
                &[2]
            )
            .is_err()
        );
        std::os::unix::fs::symlink(other.0.join("test.safetensors"), t.0.join("escape")).unwrap();
        assert!(tensor(&t.0, &json!({"test":"escape"}), "test", "BF16", &[2]).is_err());
    }
    #[test]
    fn reads_raw_fp8_codes_without_numeric_reinterpretation() {
        let t = Temp::new();
        for dtype in ["F8_E4M3", "F8_E8M0"] {
            t.write(
                json!({"dtype":dtype,"shape":[4],"data_offsets":[0,4]}),
                &[0, 117, 119, 254],
            );
            assert_eq!(
                raw_tensor(
                    &t.0,
                    &json!({"test":"test.safetensors"}),
                    "test",
                    dtype,
                    &[4]
                )
                .unwrap(),
                vec![0, 117, 119, 254]
            );
            assert!(
                tensor(
                    &t.0,
                    &json!({"test":"test.safetensors"}),
                    "test",
                    dtype,
                    &[4]
                )
                .is_err()
            );
            assert!(
                raw_tensor(
                    &t.0,
                    &json!({"test":"test.safetensors"}),
                    "test",
                    dtype,
                    &[3]
                )
                .is_err()
            );
        }
    }
    #[test]
    fn rejects_wrong_indexer_architecture_before_weights() {
        let t = Temp::new();
        std::fs::write(t.0.join("config.json"), b"{}").unwrap();
        assert!(indexer(&t.0, 2).is_err());
        assert!(indexer(&t.0, 43).is_err());
    }
    #[test]
    fn rejects_wrong_architecture_before_weights() {
        let t = Temp::new();
        std::fs::write(t.0.join("config.json"), b"{}").unwrap();
        assert!(compressor(&t.0, 2).is_err());
        assert!(compressor(&t.0, 43).is_err());
    }
}
