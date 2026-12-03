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
fn raw_region(
    root: &Path,
    map: &Value,
    key: &str,
    dtype: &str,
    shape: &[usize],
    region: Option<(usize, usize, usize, usize)>,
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
        end >= start && end - start == expected as u64,
        "tensor byte count mismatch"
    );
    ensure!(
        data_start.checked_add(end).is_some_and(|n| n <= length),
        "tensor data outside shard"
    );
    let (first_row, row_count, first_col, col_count, columns) = if let Some((r, nr, c, nc)) = region
    {
        ensure!(
            shape.len() == 2 && nr > 0 && nc > 0,
            "matrix region required"
        );
        ensure!(
            r.checked_add(nr).is_some_and(|a| a <= shape[0])
                && c.checked_add(nc).is_some_and(|a| a <= shape[1]),
            "matrix region out of bounds"
        );
        (r, nr, c, nc, shape[1])
    } else {
        (0, 1, 0, count, count)
    };
    let selected = row_count
        .checked_mul(col_count)
        .and_then(|n| n.checked_mul(bytes_per))
        .context("region overflow")?;
    ensure!(
        selected <= 16 * 1024 * 1024,
        "tensor region exceeds bounded reader cap"
    );
    let mut bytes = vec![0u8; selected];
    for row in 0..row_count {
        let offset = ((first_row + row) * columns + first_col) * bytes_per;
        file.seek(SeekFrom::Start(
            data_start
                .checked_add(start)
                .and_then(|a| a.checked_add(offset as u64))
                .context("offset overflow")?,
        ))?;
        let width = col_count * bytes_per;
        file.read_exact(&mut bytes[row * width..(row + 1) * width])?;
    }
    Ok(bytes)
}
fn raw_tensor(
    root: &Path,
    map: &Value,
    key: &str,
    dtype: &str,
    shape: &[usize],
) -> Result<Vec<u8>> {
    raw_region(root, map, key, dtype, shape, None)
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

/// Read one real output group. The result is a local partial, not a full attention layer.
pub fn output_group(root: &Path, layer: usize, group: usize) -> Result<Value> {
    ensure!(layer < 43 && group < 8, "invalid output layer/group");
    let root = root.canonicalize()?;
    let config = small_json(&root.join("config.json"))?;
    for (key, value) in [
        ("model_type", json!("deepseek_v4")),
        ("hidden_size", json!(4096)),
        ("num_attention_heads", json!(64)),
        ("head_dim", json!(512)),
        ("o_groups", json!(8)),
        ("o_lora_rank", json!(1024)),
        ("qk_rope_head_dim", json!(64)),
    ] {
        ensure!(config[key] == value, "output architecture mismatch: {key}");
    }
    let index = small_json(&root.join("model.safetensors.index.json"))?;
    let map = &index["weight_map"];
    let prefix = format!("layers.{layer}.attn");
    let a = raw_region(
        &root,
        map,
        &format!("{prefix}.wo_a.weight"),
        "F8_E4M3",
        &[8192, 4096],
        Some((group * 1024, 1024, 0, 4096)),
    )?;
    let sa = raw_region(
        &root,
        map,
        &format!("{prefix}.wo_a.scale"),
        "F8_E8M0",
        &[64, 32],
        Some((group * 8, 8, 0, 32)),
    )?;
    let b = raw_region(
        &root,
        map,
        &format!("{prefix}.wo_b.weight"),
        "F8_E4M3",
        &[4096, 8192],
        Some((0, 4096, group * 1024, 1024)),
    )?;
    let sb = raw_region(
        &root,
        map,
        &format!("{prefix}.wo_b.scale"),
        "F8_E8M0",
        &[32, 64],
        Some((0, 32, group * 8, 8)),
    )?;
    ensure!(
        a.iter().chain(&b).all(|x| x & 127 != 127),
        "nonfinite checkpoint output FP8"
    );
    ensure!(
        sa.iter().chain(&sb).all(|x| (95..=159).contains(x)),
        "output scale outside fixture bounds"
    );
    let mut decoded = Vec::with_capacity(a.len());
    for (i, code) in a.into_iter().enumerate() {
        let exp = (code >> 3) & 15;
        let fraction = (code & 7) as f32;
        let value = if exp == 0 {
            fraction * 2f32.powi(-9)
        } else {
            (1. + fraction / 8.) * 2f32.powi(exp as i32 - 7)
        };
        let scale = 2f32.powi(sa[(i / 4096 / 128) * 32 + (i % 4096 / 128)] as i32 - 127);
        let value = if code & 128 != 0 {
            -value * scale
        } else {
            value * scale
        };
        let bits = value.to_bits();
        decoded.push(f32::from_bits(
            bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff0000,
        ));
    }
    Ok(
        json!({"n":4096,"heads":8,"head_dim":512,"groups":1,"output_rank":1024,
        "woa":decoded,"wob":{"weight":b,"scale":sb}}),
    )
}

/// Full learned attention for one local output group. Other attention heads are omitted.
/// Indexer heads stay global: reducing their count would change weight scaling.
pub fn compressed_attention_group(root: &Path, layer: usize, group: usize) -> Result<Value> {
    ensure!(layer < 43 && group < 8, "invalid attention layer/group");
    let root = root.canonicalize()?;
    let config = small_json(&root.join("config.json"))?;
    ensure!(
        config["q_lora_rank"] == 1024,
        "attention query rank mismatch"
    );
    ensure!(
        config["rms_norm_eps"] == json!(1e-6),
        "attention epsilon mismatch"
    );
    let mut output = output_group(&root, layer, group)?;
    let mut compressor = compressor(&root, layer)?;
    compressor["rotate"] = json!(false);
    let index = small_json(&root.join("model.safetensors.index.json"))?;
    let map = &index["weight_map"];
    let prefix = format!("layers.{layer}.attn");
    let fp8 = |name: &str,
               shape: [usize; 2],
               selected: Option<(usize, usize, usize, usize)>|
     -> Result<Value> {
        let w = raw_region(
            &root,
            map,
            &format!("{prefix}.{name}.weight"),
            "F8_E4M3",
            &shape,
            selected,
        )?;
        let scales = selected.map(|(r, nr, c, nc)| (r / 128, nr / 128, c / 128, nc / 128));
        let s = raw_region(
            &root,
            map,
            &format!("{prefix}.{name}.scale"),
            "F8_E8M0",
            &[shape[0] / 128, shape[1] / 128],
            scales,
        )?;
        ensure!(
            w.iter().all(|b| b & 127 != 127) && s.iter().all(|b| (95..=159).contains(b)),
            "invalid attention FP8 weights/scales"
        );
        Ok(json!({"weight":w,"scale":s}))
    };
    output["query_rank"] = json!(1024);
    output["wqa"] = fp8("wq_a", [1024, 4096], None)?;
    output["wqb"] = fp8("wq_b", [32768, 1024], Some((group * 4096, 4096, 0, 1024)))?;
    output["wkv"] = fp8("wkv", [512, 4096], None)?;
    output["qnorm"] = json!(tensor(
        &root,
        map,
        &format!("{prefix}.q_norm.weight"),
        "BF16",
        &[1024]
    )?);
    output["kvnorm"] = json!(tensor(
        &root,
        map,
        &format!("{prefix}.kv_norm.weight"),
        "BF16",
        &[512]
    )?);
    let sink = tensor(&root, map, &format!("{prefix}.attn_sink"), "F32", &[64])?;
    output["sink"] = json!(&sink[group * 8..(group + 1) * 8]);
    output["ratio"] = compressor["ratio"].clone();
    output["compressor"] = compressor;
    if output["ratio"] == 4 {
        let mut indexer = indexer(&root, layer)?;
        let prefix = format!("{prefix}.indexer.compressor");
        indexer["compressor"] = json!({"ratio":4,"rotate":true,
            "ape":tensor(&root,map,&format!("{prefix}.ape"),"F32",&[4,256])?,
            "norm":tensor(&root,map,&format!("{prefix}.norm.weight"),"BF16",&[128])?,
            "wkv":tensor(&root,map,&format!("{prefix}.wkv.weight"),"BF16",&[256,4096])?,
            "wgate":tensor(&root,map,&format!("{prefix}.wgate.weight"),"BF16",&[256,4096])?});
        indexer["index_topk"] = json!(512);
        output["indexer"] = indexer;
    }
    Ok(output)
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
    fn matrix_region_selects_rows_and_strided_columns() {
        let t = Temp::new();
        t.write(
            json!({"dtype":"F8_E4M3","shape":[3,4],"data_offsets":[0,12]}),
            &(0u8..12).collect::<Vec<_>>(),
        );
        let map = json!({"test":"test.safetensors"});
        assert_eq!(
            raw_region(&t.0, &map, "test", "F8_E4M3", &[3, 4], Some((1, 2, 1, 2))).unwrap(),
            vec![5, 6, 9, 10]
        );
        for region in [
            (3, 1, 0, 1),
            (0, 1, 4, 1),
            (0, 0, 0, 1),
            (0, 1, 0, 0),
            (usize::MAX, 1, 0, 1),
        ] {
            assert!(raw_region(&t.0, &map, "test", "F8_E4M3", &[3, 4], Some(region)).is_err());
        }
    }
    #[test]
    fn rejects_wrong_output_architecture_and_group() {
        let t = Temp::new();
        std::fs::write(t.0.join("config.json"), b"{}").unwrap();
        assert!(output_group(&t.0, 0, 0).is_err());
        assert!(output_group(&t.0, 43, 0).is_err());
        assert!(output_group(&t.0, 0, 8).is_err());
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
    fn rejects_wrong_compressed_attention_architecture_before_weights() {
        let t = Temp::new();
        std::fs::write(t.0.join("config.json"), b"{}").unwrap();
        assert!(compressed_attention_group(&t.0, 2, 0).is_err());
        assert!(compressed_attention_group(&t.0, 43, 0).is_err());
        assert!(compressed_attention_group(&t.0, 2, 8).is_err());
    }
    #[test]
    fn rejects_wrong_architecture_before_weights() {
        let t = Temp::new();
        std::fs::write(t.0.join("config.json"), b"{}").unwrap();
        assert!(compressor(&t.0, 2).is_err());
        assert!(compressor(&t.0, 43).is_err());
    }
}
