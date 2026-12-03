//! Native-byte checkpoint access. No dequantization, CUDA allocation, or model copy.
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::os::unix::fs::MetadataExt;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::{Component, Path, PathBuf},
};
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileStamp {
    dev: u64,
    ino: u64,
    len: u64,
    mtime: i64,
    mtime_nsec: i64,
    ctime: i64,
    ctime_nsec: i64,
}
impl FileStamp {
    fn read(f: &File) -> Result<Self> {
        let m = f.metadata()?;
        ensure!(m.is_file(), "regular shard file required");
        Ok(Self {
            dev: m.dev(),
            ino: m.ino(),
            len: m.len(),
            mtime: m.mtime(),
            mtime_nsec: m.mtime_nsec(),
            ctime: m.ctime(),
            ctime_nsec: m.ctime_nsec(),
        })
    }
}
const HEADER_CAP: u64 = 32 * 1024 * 1024;
pub const CHUNK_CAP: usize = 8 * 1024 * 1024;
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Dtype {
    BF16,
    F32,
    I8,
    I64,
    #[serde(rename = "F8_E4M3")]
    Fp8,
    #[serde(rename = "F8_E8M0")]
    E8m0,
}
impl Dtype {
    pub fn bytes(self) -> u64 {
        match self {
            Self::BF16 => 2,
            Self::F32 => 4,
            Self::I64 => 8,
            _ => 1,
        }
    }
}
#[derive(Clone, Debug, Serialize)]
pub struct Tensor {
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    pub bytes: u64,
    #[serde(skip)]
    pub path: PathBuf,
    #[serde(skip)]
    pub offset: u64,
    #[serde(skip)]
    pub stamp: FileStamp,
}
#[derive(Deserialize)]
struct Meta {
    dtype: Dtype,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}
#[derive(Debug)]
pub struct Catalog {
    pub config: Value,
    pub tensors: BTreeMap<String, Tensor>,
    pub shard_count: usize,
    #[cfg(feature = "cuda")]
    resident: BTreeMap<String, crate::resident::NativeBytes>,
}
fn small_json(path: &Path) -> Result<Value> {
    let mut file = File::open(path)?;
    ensure!(file.metadata()?.len() <= HEADER_CAP, "metadata too large");
    let mut bytes = Vec::new();
    file.by_ref().take(HEADER_CAP + 1).read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 <= HEADER_CAP,
        "metadata grew beyond limit"
    );
    Ok(serde_json::from_slice(&bytes)?)
}
fn shard_path(root: &Path, name: &str) -> Result<PathBuf> {
    let p = Path::new(name);
    ensure!(
        !p.as_os_str().is_empty() && p.components().all(|x| matches!(x, Component::Normal(_))),
        "invalid shard path"
    );
    let p = root.join(p).canonicalize()?;
    ensure!(p.starts_with(root), "shard escapes root");
    Ok(p)
}
impl Catalog {
    pub fn open(root: &Path) -> Result<Self> {
        let root = root.canonicalize()?;
        let config = small_json(&root.join("config.json"))?;
        let index = small_json(&root.join("model.safetensors.index.json"))?;
        let map = index["weight_map"]
            .as_object()
            .context("weight map required")?;
        ensure!(!map.is_empty(), "empty weight map");
        let mut names = BTreeSet::new();
        for shard in map.values() {
            names.insert(
                shard
                    .as_str()
                    .context("shard name must be string")?
                    .to_owned(),
            );
        }
        let mut tensors = BTreeMap::new();
        let mut paths = BTreeSet::new();
        for name in &names {
            let path = shard_path(&root, name)?;
            ensure!(paths.insert(path.clone()), "aliased shard paths");
            let mut f = File::open(&path)?;
            let stamp = FileStamp::read(&f)?;
            let file_len = stamp.len;
            let mut prefix = [0; 8];
            f.read_exact(&mut prefix)?;
            let n = u64::from_le_bytes(prefix);
            ensure!(n > 0 && n <= HEADER_CAP, "invalid shard header size");
            let base = 8 + n;
            ensure!(base <= file_len, "truncated shard header");
            let mut bytes = vec![0; n as usize];
            f.read_exact(&mut bytes)?;
            let h: BTreeMap<String, Value> = serde_json::from_slice(&bytes)?;
            let mut ranges = Vec::new();
            for (key, v) in h {
                if key == "__metadata__" {
                    continue;
                }
                ensure!(
                    map.get(&key).and_then(Value::as_str) == Some(name.as_str()),
                    "header/index mismatch: {key}"
                );
                let m: Meta =
                    serde_json::from_value(v).with_context(|| format!("tensor metadata: {key}"))?;
                ensure!(
                    !m.shape.is_empty() && m.shape.len() <= 8 && m.shape.iter().all(|n| *n > 0),
                    "invalid tensor shape: {key}"
                );
                let bytes = m
                    .shape
                    .iter()
                    .try_fold(m.dtype.bytes(), |a, b| a.checked_mul(*b))
                    .context("tensor shape overflow")?;
                let [start, end] = m.data_offsets;
                ensure!(
                    end.checked_sub(start) == Some(bytes),
                    "wrong byte length: {key}"
                );
                ensure!(
                    base.checked_add(end).is_some_and(|n| n <= file_len),
                    "tensor outside shard: {key}"
                );
                ranges.push((start, end));
                ensure!(
                    tensors
                        .insert(
                            key.clone(),
                            Tensor {
                                dtype: m.dtype,
                                shape: m.shape,
                                bytes,
                                path: path.clone(),
                                offset: base + start,
                                stamp: stamp.clone()
                            }
                        )
                        .is_none(),
                    "duplicate tensor: {key}"
                );
            }
            ranges.sort_unstable();
            let mut cursor = 0;
            for (start, end) in ranges {
                ensure!(start == cursor, "overlap or gap in shard data");
                cursor = end;
            }
            ensure!(
                base.checked_add(cursor) == Some(file_len),
                "unaccounted shard bytes"
            );
        }
        ensure!(
            tensors.len() == map.len(),
            "indexed tensor missing from shard"
        );
        Ok(Self {
            config,
            tensors,
            shard_count: names.len(),
            #[cfg(feature = "cuda")]
            resident: BTreeMap::new(),
        })
    }
    /// Only completely loaded, immutable native snapshots skip repeated format scans.
    pub fn format_validated(&self, key: &str) -> bool {
        #[cfg(feature = "cuda")]
        {
            return self.resident.contains_key(key);
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = key;
            false
        }
    }
    /// Borrow resident native bytes without duplicating CPU/GPU weight storage.
    pub fn native(&self, key: &str, cap: u64) -> Result<std::borrow::Cow<'_, [u8]>> {
        let t = self.tensors.get(key).context("tensor absent")?;
        ensure!(t.bytes <= cap, "native tensor exceeds caller cap");
        #[cfg(feature = "cuda")]
        if let Some(bytes) = self.resident.get(key) {
            return Ok(std::borrow::Cow::Borrowed(bytes.as_slice()));
        }
        let mut out = vec![0; usize::try_from(t.bytes)?];
        self.stream(key, &mut vec![0; CHUNK_CAP.min(out.len())], |offset, b| {
            out[offset as usize..offset as usize + b.len()].copy_from_slice(b);
            Ok(())
        })?;
        Ok(std::borrow::Cow::Owned(out))
    }
    #[cfg(feature = "cuda")]
    pub fn pin_stage(
        &mut self,
        start: usize,
        end: usize,
        budget: u64,
        reserve: u64,
    ) -> Result<(usize, u64)> {
        ensure!(self.resident.is_empty(), "resident stage already loaded");
        let keys = self
            .tensors
            .keys()
            .filter_map(|key| match stage_owns(key, start, end) {
                Ok(true) => Some(Ok(key.clone())),
                Ok(false) => None,
                Err(e) => Some(Err(e)),
            })
            .collect::<Result<Vec<_>>>()?;
        let bytes = keys.iter().try_fold(0u64, |a, k| {
            a.checked_add(self.tensors[k].bytes)
                .context("resident size overflow")
        })?;
        ensure!(
            bytes > 0 && bytes <= budget && reserve >= 1024 * 1024 * 1024,
            "resident budget/reserve invalid"
        );
        let available = || -> Result<u64> {
            let data = std::fs::read_to_string("/proc/meminfo")?;
            Ok(data
                .lines()
                .find_map(|l| l.strip_prefix("MemAvailable:"))
                .context("memory status absent")?
                .split_whitespace()
                .next()
                .context("memory count absent")?
                .parse::<u64>()?
                .checked_mul(1024)
                .context("memory size overflow")?)
        };
        ensure!(
            available()?
                >= bytes
                    .checked_add(reserve)
                    .context("resident budget overflow")?,
            "resident weights plus reserve exceed current memory"
        );
        let lengths = keys
            .iter()
            .map(|key| usize::try_from(self.tensors[key].bytes).context("resident length overflow"))
            .collect::<Result<Vec<_>>>()?;
        let arena_bytes = crate::resident::NativeBytes::allocation_bytes(&lengths)?;
        ensure!(
            arena_bytes as u64 <= budget && available()? >= arena_bytes as u64 + reserve,
            "aligned resident arena exceeds budget/reserve"
        );
        let mut buffer = vec![0; CHUNK_CAP];
        let native = crate::resident::NativeBytes::load_many(&lengths, |i, sink| {
            let key = &keys[i];
            ensure!(available()? >= reserve, "resident arena exhausted reserve");
            self.stream(key, &mut buffer, |offset, chunk| {
                validate_native_format(self.tensors[key].dtype, chunk)?;
                sink(offset, chunk)
            })?;
            if i % 512 == 0 {
                eprintln!("resident arena preload {}/{} tensors", i + 1, keys.len());
            }
            Ok(())
        })?;
        let loaded = keys.iter().cloned().zip(native).collect();
        self.resident = loaded;
        Ok((keys.len(), bytes))
    }
    pub fn require(&self, key: &str, dtype: Dtype, shape: &[u64]) -> Result<&Tensor> {
        let t = self
            .tensors
            .get(key)
            .with_context(|| format!("missing tensor: {key}"))?;
        ensure!(
            t.dtype == dtype && t.shape == shape,
            "wrong dtype/shape: {key}"
        );
        Ok(t)
    }
    /// Read one caller-owned contiguous native-byte region. Requests may never span tensors.
    pub fn read_into(&self, key: &str, offset: u64, dst: &mut [u8]) -> Result<()> {
        let t = self.tensors.get(key).context("tensor absent")?;
        ensure!(
            !dst.is_empty() && dst.len() <= CHUNK_CAP,
            "read size must be1..8MiB"
        );
        ensure!(
            offset
                .checked_add(dst.len() as u64)
                .is_some_and(|n| n <= t.bytes),
            "read outside tensor"
        );
        #[cfg(feature = "cuda")]
        if let Some(bytes) = self.resident.get(key) {
            dst.copy_from_slice(&bytes.as_slice()[offset as usize..offset as usize + dst.len()]);
            return Ok(());
        }
        let mut f = File::open(&t.path)?;
        ensure!(FileStamp::read(&f)? == t.stamp, "shard changed since audit");
        f.seek(SeekFrom::Start(
            t.offset
                .checked_add(offset)
                .context("read offset overflow")?,
        ))?;
        f.read_exact(dst)?;
        ensure!(FileStamp::read(&f)? == t.stamp, "shard changed during read");
        Ok(())
    }
    /// Stream a tensor through a bounded reusable buffer, preserving packed FP4/FP8 bytes.
    /// The callback must copy a chunk before returning if it needs to retain it.
    pub fn stream(
        &self,
        key: &str,
        buffer: &mut [u8],
        mut sink: impl FnMut(u64, &[u8]) -> Result<()>,
    ) -> Result<()> {
        ensure!(
            !buffer.is_empty() && buffer.len() <= CHUNK_CAP,
            "stream buffer must be1..8MiB"
        );
        let t = self.tensors.get(key).context("tensor absent")?;
        #[cfg(feature = "cuda")]
        if let Some(bytes) = self.resident.get(key) {
            for (i, chunk) in bytes.as_slice().chunks(buffer.len()).enumerate() {
                sink((i * buffer.len()) as u64, chunk)?;
            }
            return Ok(());
        }
        let mut offset = 0;
        let mut f = File::open(&t.path)?;
        ensure!(FileStamp::read(&f)? == t.stamp, "shard changed since audit");
        f.seek(SeekFrom::Start(t.offset))?;
        while offset < t.bytes {
            let n = (t.bytes - offset).min(buffer.len() as u64) as usize;
            f.read_exact(&mut buffer[..n])?;
            sink(offset, &buffer[..n])?;
            offset += n as u64;
        }
        ensure!(
            FileStamp::read(&f)? == t.stamp,
            "shard changed during stream"
        );
        Ok(())
    }
    pub fn digest(&self, key: &str) -> Result<String> {
        let mut hash = Sha256::new();
        let mut buf = vec![0; CHUNK_CAP];
        self.stream(key, &mut buf, |_, b| {
            hash.update(b);
            Ok(())
        })?;
        Ok(format!("{:x}", hash.finalize()))
    }
    pub fn row(&self, key: &str, row: u64) -> Result<Vec<u8>> {
        let t = self.tensors.get(key).context("tensor absent")?;
        ensure!(
            t.shape.len() == 2 && row < t.shape[0],
            "matrix row out of range"
        );
        let width = t.shape[1]
            .checked_mul(t.dtype.bytes())
            .context("row size overflow")?;
        ensure!(width <= CHUNK_CAP as u64, "row exceeds read cap");
        let mut out = vec![0; width as usize];
        self.read_into(key, row * width, &mut out)?;
        Ok(out)
    }
}
// Interpreting a packed I8 expert as signed INT8 is forbidden. The descriptor's
// logical shape is derived by schema validation, never by a raw dtype guess.
pub fn fp4_logical_shape(t: &Tensor) -> Result<[u64; 2]> {
    ensure!(
        t.dtype == Dtype::I8 && t.shape.len() == 2,
        "packed FP4 matrix required"
    );
    Ok([
        t.shape[0],
        t.shape[1]
            .checked_mul(2)
            .context("logical shape overflow")?,
    ])
}

/// Whole-layer ownership excludes MTP and assigns embeddings/head only to edge ranks.
pub fn stage_owns(key: &str, start: usize, end: usize) -> Result<bool> {
    ensure!(start < end && end <= 43, "invalid resident partition");
    if let Some(rest) = key.strip_prefix("layers.") {
        let (layer, _) = rest.split_once('.').context("malformed layer tensor")?;
        let layer: usize = layer.parse()?;
        ensure!(layer < 43, "non-backbone layer");
        return Ok((start..end).contains(&layer));
    }
    Ok((start == 0 && key == "embed.weight")
        || (end == 43
            && [
                "head.weight",
                "norm.weight",
                "hc_head_fn",
                "hc_head_base",
                "hc_head_scale",
            ]
            .contains(&key)))
}

/// Byte-local checks are safe at arbitrary streaming chunk boundaries.
pub fn validate_native_format(dtype: Dtype, bytes: &[u8]) -> Result<()> {
    match dtype {
        Dtype::Fp8 => ensure!(bytes.iter().all(|b| b & 127 != 127), "NaN FP8 weight"),
        Dtype::E8m0 => ensure!(bytes.iter().all(|b| *b != 255), "NaN E8M0 scale"),
        _ => {}
    }
    Ok(())
}
