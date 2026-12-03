use serde_json::{Value, json};
use spark_v4_runtime::checkpoint::{CHUNK_CAP, Catalog, Dtype, fp4_logical_shape};
use std::{
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};
static NEXT: AtomicUsize = AtomicUsize::new(0);
struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "v4-native-loader-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&p).unwrap();
        std::fs::write(p.join("config.json"), b"{}").unwrap();
        Self(p)
    }
    fn write(&self, header: Value, bytes: &[u8], index: Value) {
        let h = serde_json::to_vec(&header).unwrap();
        let mut data = (h.len() as u64).to_le_bytes().to_vec();
        data.extend(h);
        data.extend(bytes);
        std::fs::write(self.0.join("weights.safetensors"), data).unwrap();
        std::fs::write(
            self.0.join("model.safetensors.index.json"),
            serde_json::to_vec(&json!({"weight_map":index})).unwrap(),
        )
        .unwrap();
    }
    fn simple() -> Self {
        let f = Self::new();
        f.write(json!({"a":{"dtype":"I8","shape":[2,3],"data_offsets":[0,6]},"b":{"dtype":"BF16","shape":[2],"data_offsets":[6,10]}}),&[0,128,255,17,51,119,128,63,0,192],json!({"a":"weights.safetensors","b":"weights.safetensors"}));
        f
    }
    fn open(&self) -> anyhow::Result<Catalog> {
        Catalog::open(&self.0)
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
#[test]
fn native_bytes_rows_and_stream_are_exact() {
    let f = Fixture::simple();
    let c = f.open().unwrap();
    let a = c.require("a", Dtype::I8, &[2, 3]).unwrap();
    assert_eq!(fp4_logical_shape(a).unwrap(), [2, 6]);
    assert_eq!(c.row("a", 1).unwrap(), [17, 51, 119]);
    let mut chunks: Vec<u8> = Vec::new();
    let mut offsets = Vec::new();
    c.stream("a", &mut [0; 4], |o, b| {
        offsets.push(o);
        chunks.extend(b);
        Ok(())
    })
    .unwrap();
    assert_eq!(offsets, [0, 4]);
    assert_eq!(chunks, [0, 128, 255, 17, 51, 119]);
    assert_eq!(
        c.digest("b").unwrap(),
        "7b429b1e3fd37fd03505ae4982471ea2c830392213b48a4e69976b5ebebce8e4"
    );
}
#[test]
fn prevents_cross_tensor_reads_and_overflow() {
    let f = Fixture::simple();
    let c = f.open().unwrap();
    for (key, off, n) in [
        ("a", 5, 2),
        ("a", u64::MAX, 1),
        ("a", 0, 0),
        ("a", 0, CHUNK_CAP + 1),
        ("absent", 0, 1),
    ] {
        assert!(c.read_into(key, off, &mut vec![0; n]).is_err());
    }
    assert!(c.row("a", 2).is_err());
    assert!(c.row("b", 0).is_err());
    assert!(c.stream("a", &mut [], |_, _| Ok(())).is_err());
}
#[test]
fn propagates_transfer_failure_without_success_receipt() {
    let f = Fixture::simple();
    let c = f.open().unwrap();
    let mut calls = 0;
    assert!(
        c.stream("a", &mut [0; 2], |_, _| {
            calls += 1;
            anyhow::bail!("simulated DMA failure")
        })
        .is_err()
    );
    assert_eq!(calls, 1);
}
#[test]
fn rejects_changed_and_replaced_shard() {
    let f = Fixture::simple();
    let c = f.open().unwrap();
    let path = f.0.join("weights.safetensors");
    let data = std::fs::read(&path).unwrap();
    std::fs::rename(&path, f.0.join("old")).unwrap();
    std::fs::write(path, data).unwrap();
    assert!(c.digest("a").is_err());
}
#[test]
fn rejects_change_during_stream() {
    let f = Fixture::simple();
    let c = f.open().unwrap();
    let path = f.0.join("weights.safetensors");
    let out = c.stream("a", &mut [0; 3], |_, _| {
        use std::io::Write;
        std::fs::OpenOptions::new()
            .append(true)
            .open(&path)?
            .write_all(&[1])?;
        Ok(())
    });
    assert!(out.is_err());
}
#[test]
fn rejects_truncation_overlap_gap_and_shape_errors() {
    let f = Fixture::new();
    for (shape, offs) in [
        (json!([2]), json!([0, 3])),
        (json!([u64::MAX, 2]), json!([0, 2])),
        (json!([0]), json!([0, 0])),
        (json!([]), json!([0, 2])),
        (json!([2]), json!([3, 5])),
        (json!([2]), json!([1, 3])),
        (json!([2]), json!([2, 0])),
    ] {
        f.write(
            json!({"a":{"dtype":"I8","shape":shape,"data_offsets":offs}}),
            &[0, 1],
            json!({"a":"weights.safetensors"}),
        );
        assert!(f.open().is_err());
    }
    f.write(json!({"a":{"dtype":"I8","shape":[2],"data_offsets":[0,2]},"b":{"dtype":"I8","shape":[2],"data_offsets":[1,3]}}),&[0,1,2],json!({"a":"weights.safetensors","b":"weights.safetensors"}));
    assert!(f.open().is_err());
}
#[test]
fn rejects_index_mismatch_unknown_dtype_and_trailing_data() {
    let f = Fixture::new();
    for (d, index, data) in [
        ("I16", json!({"a":"weights.safetensors"}), vec![0, 1]),
        ("I8", json!({"other":"weights.safetensors"}), vec![0, 1]),
        (
            "I8",
            json!({"a":"weights.safetensors","missing":"weights.safetensors"}),
            vec![0, 1],
        ),
        ("I8", json!({"a":"weights.safetensors"}), vec![0, 1, 2]),
    ] {
        f.write(
            json!({"a":{"dtype":d,"shape":[2],"data_offsets":[0,2]}}),
            &data,
            index,
        );
        assert!(f.open().is_err());
    }
}
#[test]
fn rejects_bad_headers() {
    let f = Fixture::simple();
    for b in [
        vec![0; 7],
        0u64.to_le_bytes().to_vec(),
        (33u64 * 1024 * 1024).to_le_bytes().to_vec(),
        20u64.to_le_bytes().to_vec(),
    ] {
        std::fs::write(f.0.join("weights.safetensors"), b).unwrap();
        assert!(f.open().is_err());
    }
}
#[test]
fn rejects_shard_escape_and_alias() {
    let f = Fixture::simple();
    let other = Fixture::simple();
    for p in [
        "/tmp/a",
        "../weights.safetensors",
        "./weights.safetensors",
        "",
    ] {
        std::fs::write(
            f.0.join("model.safetensors.index.json"),
            serde_json::to_vec(&json!({"weight_map":{"a":p}})).unwrap(),
        )
        .unwrap();
        assert!(f.open().is_err(), "{p}");
    }
    std::os::unix::fs::symlink(other.0.join("weights.safetensors"), f.0.join("escape")).unwrap();
    std::fs::write(
        f.0.join("model.safetensors.index.json"),
        b"{\"weight_map\":{\"a\":\"escape\"}}",
    )
    .unwrap();
    assert!(f.open().is_err());
}

#[test]
fn resident_partition_owns_only_assigned_backbone() {
    use spark_v4_runtime::checkpoint::stage_owns;
    for start in 0..43 {
        for end in start + 1..=43 {
            for l in 0..43 {
                assert_eq!(
                    stage_owns(&format!("layers.{l}.ffn.experts.255.w2.weight"), start, end)
                        .unwrap(),
                    (start..end).contains(&l)
                );
            }
            assert_eq!(stage_owns("embed.weight", start, end).unwrap(), start == 0);
            for name in [
                "head.weight",
                "norm.weight",
                "hc_head_base",
                "hc_head_scale",
                "hc_head_fn",
            ] {
                assert_eq!(stage_owns(name, start, end).unwrap(), end == 43);
            }
            assert!(!stage_owns("mtp.layers.0.weight", start, end).unwrap());
        }
    }
    for (s, e) in [(0, 0), (3, 2), (0, 44)] {
        assert!(stage_owns("embed.weight", s, e).is_err());
    }
    assert!(stage_owns("layers.43.x", 0, 43).is_err());
}
#[test]
fn native_borrow_fallback_preserves_stream_and_caps() {
    let f = Fixture::simple();
    let c = f.open().unwrap();
    assert_eq!(&*c.native("a", 6).unwrap(), &[0, 128, 255, 17, 51, 119]);
    assert!(c.native("a", 5).is_err());
    assert!(c.native("missing", 6).is_err());
}
#[cfg(feature = "cuda")]
#[test]
fn managed_snapshot_borrows_survive_source_removal_and_failure() {
    let f = Fixture::new();
    let key = "layers.1.ffn.experts.0.w1.weight";
    f.write(
        json!({key:{"dtype":"I8","shape":[2,3],"data_offsets":[0,6]}}),
        &[0, 128, 255, 17, 51, 119],
        json!({key:"weights.safetensors"}),
    );
    let mut c = f.open().unwrap();
    assert!(c.pin_stage(1, 2, 5, 1024 * 1024 * 1024).is_err());
    assert_eq!(c.pin_stage(1, 2, 6, 1024 * 1024 * 1024).unwrap(), (1, 6));
    assert!(matches!(
        c.native(key, 6).unwrap(),
        std::borrow::Cow::Borrowed(_)
    ));
    std::fs::remove_file(f.0.join("weights.safetensors")).unwrap();
    assert_eq!(&*c.native(key, 6).unwrap(), &[0, 128, 255, 17, 51, 119]);
    let mut row = [0; 3];
    c.read_into(key, 3, &mut row).unwrap();
    assert_eq!(row, [17, 51, 119]);
    let mut got = Vec::new();
    c.stream(key, &mut [0; 2], |_, b| {
        got.extend_from_slice(b);
        Ok(())
    })
    .unwrap();
    assert_eq!(got, [0, 128, 255, 17, 51, 119]);
    assert!(c.pin_stage(1, 2, 6, 1024 * 1024 * 1024).is_err());
    assert!(spark_v4_runtime::resident::NativeBytes::load(6, |sink| sink(1, &[0; 6])).is_err());
    assert!(spark_v4_runtime::resident::NativeBytes::load(6, |sink| sink(0, &[0; 5])).is_err());
    assert!(spark_v4_runtime::resident::NativeBytes::load(6, |sink| sink(0, &[0; 7])).is_err());
}

#[test]
fn native_format_checks_keep_fp4_and_reject_every_nan_encoding(){
 use spark_v4_runtime::checkpoint::{Dtype,validate_native_format};
 for code in 0..=255u8 {
  assert_eq!(validate_native_format(Dtype::Fp8,&[code]).is_ok(),code&127!=127);
  assert_eq!(validate_native_format(Dtype::E8m0,&[code]).is_ok(),code!=255);
  assert!(validate_native_format(Dtype::I8,&[code]).is_ok());
 }
 let f=Fixture::simple();assert!(!f.open().unwrap().format_validated("a"));
}

#[cfg(feature="cuda")]
#[test]
fn shared_native_arena_retains_disjoint_regions_and_drops_partial_failure(){
 use spark_v4_runtime::resident::NativeBytes;
 assert_eq!(NativeBytes::allocation_bytes(&[1,1,128]).unwrap(),640);
 assert!(NativeBytes::allocation_bytes(&[]).is_err());
 assert!(NativeBytes::allocation_bytes(&[usize::MAX,1]).is_err());
 let mut snapshots=NativeBytes::load_many(&[3,2],|i,sink|sink(0,if i==0{&[1,2,3]}else{&[4,5]})).unwrap();
 assert_eq!(snapshots[1].as_slice().as_ptr()as usize-snapshots[0].as_slice().as_ptr()as usize,256);
 assert_eq!(snapshots.remove(0).as_slice(),[1,2,3]);assert_eq!(snapshots[0].as_slice(),[4,5]);drop(snapshots);
 assert!(NativeBytes::load_many(&[3,2],|i,sink|if i==0{sink(0,&[1,2,3])}else{sink(1,&[4,5])}).is_err());
 assert_eq!(NativeBytes::load(2,|sink|sink(0,&[8,9])).unwrap().as_slice(),[8,9]);
}
