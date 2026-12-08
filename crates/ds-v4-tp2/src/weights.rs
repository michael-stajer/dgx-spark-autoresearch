use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use crate::config::ModelConfig;
use crate::ffi::*;
use crate::json::parse_json;

pub struct DevBuf {
    pub ptr: *mut c_void,
    pub bytes: usize,
}
unsafe impl Send for DevBuf {}
unsafe impl Sync for DevBuf {}

impl DevBuf {
    pub fn alloc(bytes: usize) -> Result<Self, String> {
        let ptr = unsafe { v4_cuda_malloc(bytes.max(16)) };
        if ptr.is_null() {
            return Err(format!("cudaMalloc({bytes}) failed"));
        }
        Ok(Self { ptr, bytes })
    }
    pub fn copy_h2d(&self, offset: usize, data: &[u8]) -> Result<(), String> {
        if offset + data.len() > self.bytes {
            return Err(format!("H2D overflow: {} + {} > {}", offset, data.len(), self.bytes));
        }
        let rc = unsafe {
            v4_cuda_memcpy_h2d((self.ptr as *mut u8).add(offset) as *mut c_void, data.as_ptr() as *const c_void, data.len())
        };
        if rc != 0 {
            return Err(format!("cudaMemcpy H2D failed rc={rc}"));
        }
        Ok(())
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { v4_cuda_free(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

pub struct Fp8Mat {
    pub w: DevBuf,
    pub s: DevBuf,
}

pub struct CompressorWeights {
    pub ratio: usize,
    pub overlap: bool,
    pub wkv: DevBuf,
    pub wgate: DevBuf,
    pub ape: DevBuf,
    pub norm: DevBuf,
}

/// Lightning Indexer of a ratio-4 layer. Loaded in full on both ranks (all 64 heads), so the
/// top-k selection needs no cross-rank reduce.
pub struct IndexerWeights {
    pub wq_b: Fp8Mat,
    pub weights_proj: DevBuf,
    pub comp: CompressorWeights,
}

pub struct LayerWeights {
    pub layer_id: usize,
    pub is_hash: bool,
    pub compress_ratio: usize,
    pub hc_attn_fn: DevBuf,
    pub hc_attn_base: DevBuf,
    pub hc_attn_scale: DevBuf,
    pub hc_ffn_fn: DevBuf,
    pub hc_ffn_base: DevBuf,
    pub hc_ffn_scale: DevBuf,
    pub attn_norm: DevBuf,
    pub ffn_norm: DevBuf,
    pub q_norm: DevBuf,
    pub kv_norm: DevBuf,
    pub attn_sink: DevBuf,
    pub wq_a: Fp8Mat,
    pub wq_b: Fp8Mat,
    pub wkv: Fp8Mat,
    pub wo_a: Fp8Mat,
    pub wo_b: Fp8Mat,
    pub compressor: Option<CompressorWeights>,
    pub indexer: Option<IndexerWeights>,
    pub gate_w: DevBuf,
    pub gate_bias: Option<DevBuf>,
    pub gate_tid2eid: Option<DevBuf>,
    pub sh_w1: Fp8Mat,
    pub sh_w3: Fp8Mat,
    pub sh_w2: Fp8Mat,
    pub exp_w1: DevBuf,
    pub exp_s1: DevBuf,
    pub exp_w3: DevBuf,
    pub exp_s3: DevBuf,
    pub exp_w2: DevBuf,
    pub exp_s2: DevBuf,
}

pub struct MtpExtraWeights {
    pub main_proj: Fp8Mat,
    pub main_norm: DevBuf,
    pub final_norm: DevBuf,
    pub hc_head_fn: DevBuf,
    pub hc_head_base: DevBuf,
    pub hc_head_scale: DevBuf,
    pub markov_w1: DevBuf,
    pub markov_w2: DevBuf,
    pub conf_w: DevBuf,
}

pub struct ModelWeights {
    pub embed: DevBuf,
    pub head: DevBuf,
    pub head_fp8_w: DevBuf,
    pub head_fp8_s: DevBuf,
    pub norm: DevBuf,
    pub hc_head_fn: DevBuf,
    pub hc_head_base: DevBuf,
    pub hc_head_scale: DevBuf,
    pub layers: Vec<LayerWeights>,
    pub mtp_layers: Vec<LayerWeights>,
    pub mtp_extra: Option<MtpExtraWeights>,
}

#[derive(Clone, Copy)]
enum ShardMode {
    Full,
    RowHalf,
    ColHalf { rows: usize, row_bytes: usize },
}

struct Dest {
    ptr: *mut u8,
    offset: usize,
    expected_bytes: usize,
    mode: ShardMode,
}
unsafe impl Send for Dest {}
unsafe impl Sync for Dest {}

fn alloc_layer(cfg: &ModelConfig, layer_id: usize, is_hash: bool, compress_ratio: usize) -> Result<LayerWeights, String> {
    let dim = cfg.dim;
    let hc_dim = cfg.hc_mult * dim;
    let mix_hc = (2 + cfg.hc_mult) * cfg.hc_mult;
    let inter_loc = cfg.moe_inter_dim / 2;
    let n_exp = cfg.n_routed_experts;

    let compressor = if compress_ratio > 0 {
        let overlap = compress_ratio == 4;
        let coff = if overlap { 2 } else { 1 };
        let cdim = coff * cfg.head_dim;
        Some(CompressorWeights {
            ratio: compress_ratio,
            overlap,
            wkv: DevBuf::alloc(cdim * dim * 2)?,
            wgate: DevBuf::alloc(cdim * dim * 2)?,
            ape: DevBuf::alloc(compress_ratio * cdim * 4)?,
            norm: DevBuf::alloc(cfg.head_dim * 2)?,
        })
    } else {
        None
    };

    let indexer = if compress_ratio == 4 && cfg.index_topk > 0 {
        let ih = cfg.index_n_heads;
        let id = cfg.index_head_dim;
        Some(IndexerWeights {
            wq_b: Fp8Mat {
                w: DevBuf::alloc(ih * id * cfg.q_lora_rank)?,
                s: DevBuf::alloc((ih * id / 128) * (cfg.q_lora_rank / 128))?,
            },
            weights_proj: DevBuf::alloc(ih * dim * 2)?,
            comp: CompressorWeights {
                ratio: 4,
                overlap: true,
                wkv: DevBuf::alloc(2 * id * dim * 2)?,
                wgate: DevBuf::alloc(2 * id * dim * 2)?,
                ape: DevBuf::alloc(4 * 2 * id * 4)?,
                norm: DevBuf::alloc(id * 2)?,
            },
        })
    } else {
        None
    };

    Ok(LayerWeights {
        layer_id,
        is_hash,
        compress_ratio,
        hc_attn_fn: DevBuf::alloc(mix_hc * hc_dim * 4)?,
        hc_attn_base: DevBuf::alloc(mix_hc * 4)?,
        hc_attn_scale: DevBuf::alloc(3 * 4)?,
        hc_ffn_fn: DevBuf::alloc(mix_hc * hc_dim * 4)?,
        hc_ffn_base: DevBuf::alloc(mix_hc * 4)?,
        hc_ffn_scale: DevBuf::alloc(3 * 4)?,
        attn_norm: DevBuf::alloc(dim * 2)?,
        ffn_norm: DevBuf::alloc(dim * 2)?,
        q_norm: DevBuf::alloc(cfg.q_lora_rank * 2)?,
        kv_norm: DevBuf::alloc(cfg.head_dim * 2)?,
        attn_sink: DevBuf::alloc((cfg.n_heads / 2) * 4)?,
        wq_a: Fp8Mat { w: DevBuf::alloc(cfg.q_lora_rank * dim)?, s: DevBuf::alloc((cfg.q_lora_rank / 128) * (dim / 128))? },
        wq_b: Fp8Mat {
            w: DevBuf::alloc((cfg.n_heads / 2) * cfg.head_dim * cfg.q_lora_rank)?,
            s: DevBuf::alloc(((cfg.n_heads / 2) * cfg.head_dim / 128) * (cfg.q_lora_rank / 128))?,
        },
        wkv: Fp8Mat { w: DevBuf::alloc(cfg.head_dim * dim)?, s: DevBuf::alloc((cfg.head_dim / 128) * (dim / 128))? },
        wo_a: Fp8Mat {
            w: DevBuf::alloc((cfg.o_groups / 2) * cfg.o_lora_rank * dim)?,
            s: DevBuf::alloc(((cfg.o_groups / 2) * cfg.o_lora_rank / 128) * (dim / 128))?,
        },
        wo_b: Fp8Mat {
            w: DevBuf::alloc(dim * ((cfg.o_groups / 2) * cfg.o_lora_rank))?,
            s: DevBuf::alloc((dim / 128) * ((cfg.o_groups / 2) * cfg.o_lora_rank / 128))?,
        },
        compressor,
        indexer,
        gate_w: DevBuf::alloc(n_exp * dim * 2)?,
        gate_bias: if is_hash { None } else { Some(DevBuf::alloc(n_exp * 4)?) },
        gate_tid2eid: if is_hash { Some(DevBuf::alloc(cfg.vocab_size * cfg.n_activated_experts * 8)?) } else { None },
        sh_w1: Fp8Mat { w: DevBuf::alloc(inter_loc * dim)?, s: DevBuf::alloc((inter_loc / 128) * (dim / 128))? },
        sh_w3: Fp8Mat { w: DevBuf::alloc(inter_loc * dim)?, s: DevBuf::alloc((inter_loc / 128) * (dim / 128))? },
        sh_w2: Fp8Mat { w: DevBuf::alloc(dim * inter_loc)?, s: DevBuf::alloc((dim / 128) * (inter_loc / 128))? },
        exp_w1: DevBuf::alloc(n_exp * inter_loc * (dim / 2))?,
        exp_s1: DevBuf::alloc(n_exp * inter_loc * (dim / 32))?,
        exp_w3: DevBuf::alloc(n_exp * inter_loc * (dim / 2))?,
        exp_s3: DevBuf::alloc(n_exp * inter_loc * (dim / 32))?,
        exp_w2: DevBuf::alloc(n_exp * dim * (inter_loc / 2))?,
        exp_s2: DevBuf::alloc(n_exp * dim * (inter_loc / 32))?,
    })
}

fn register_layer(map: &mut HashMap<String, Dest>, prefix: &str, l: &LayerWeights, cfg: &ModelConfig) {
    let mut add = |suffix: &str, buf: &DevBuf, mode: ShardMode| {
        map.insert(format!("{prefix}.{suffix}"), Dest {
            ptr: buf.ptr as *mut u8, offset: 0, expected_bytes: buf.bytes, mode,
        });
    };
    add("hc_attn_fn", &l.hc_attn_fn, ShardMode::Full);
    add("hc_attn_base", &l.hc_attn_base, ShardMode::Full);
    add("hc_attn_scale", &l.hc_attn_scale, ShardMode::Full);
    add("hc_ffn_fn", &l.hc_ffn_fn, ShardMode::Full);
    add("hc_ffn_base", &l.hc_ffn_base, ShardMode::Full);
    add("hc_ffn_scale", &l.hc_ffn_scale, ShardMode::Full);
    add("attn_norm.weight", &l.attn_norm, ShardMode::Full);
    add("ffn_norm.weight", &l.ffn_norm, ShardMode::Full);
    add("attn.q_norm.weight", &l.q_norm, ShardMode::Full);
    add("attn.kv_norm.weight", &l.kv_norm, ShardMode::Full);
    add("attn.attn_sink", &l.attn_sink, ShardMode::RowHalf);
    add("attn.wq_a.weight", &l.wq_a.w, ShardMode::Full);
    add("attn.wq_a.scale", &l.wq_a.s, ShardMode::Full);
    add("attn.wq_b.weight", &l.wq_b.w, ShardMode::RowHalf);
    add("attn.wq_b.scale", &l.wq_b.s, ShardMode::RowHalf);
    add("attn.wkv.weight", &l.wkv.w, ShardMode::Full);
    add("attn.wkv.scale", &l.wkv.s, ShardMode::Full);
    add("attn.wo_a.weight", &l.wo_a.w, ShardMode::RowHalf);
    add("attn.wo_a.scale", &l.wo_a.s, ShardMode::RowHalf);
    add("attn.wo_b.weight", &l.wo_b.w, ShardMode::ColHalf { rows: cfg.dim, row_bytes: cfg.o_groups * cfg.o_lora_rank });
    add("attn.wo_b.scale", &l.wo_b.s, ShardMode::ColHalf { rows: cfg.dim / 128, row_bytes: (cfg.o_groups * cfg.o_lora_rank) / 128 });
    if let Some(c) = &l.compressor {
        add("attn.compressor.wkv.weight", &c.wkv, ShardMode::Full);
        add("attn.compressor.wgate.weight", &c.wgate, ShardMode::Full);
        add("attn.compressor.ape", &c.ape, ShardMode::Full);
        add("attn.compressor.norm.weight", &c.norm, ShardMode::Full);
    }
    if let Some(ix) = &l.indexer {
        add("attn.indexer.wq_b.weight", &ix.wq_b.w, ShardMode::Full);
        add("attn.indexer.wq_b.scale", &ix.wq_b.s, ShardMode::Full);
        add("attn.indexer.weights_proj.weight", &ix.weights_proj, ShardMode::Full);
        add("attn.indexer.compressor.wkv.weight", &ix.comp.wkv, ShardMode::Full);
        add("attn.indexer.compressor.wgate.weight", &ix.comp.wgate, ShardMode::Full);
        add("attn.indexer.compressor.ape", &ix.comp.ape, ShardMode::Full);
        add("attn.indexer.compressor.norm.weight", &ix.comp.norm, ShardMode::Full);
    }
    add("ffn.gate.weight", &l.gate_w, ShardMode::Full);
    if let Some(b) = &l.gate_bias { add("ffn.gate.bias", b, ShardMode::Full); }
    if let Some(t) = &l.gate_tid2eid { add("ffn.gate.tid2eid", t, ShardMode::Full); }
    add("ffn.shared_experts.w1.weight", &l.sh_w1.w, ShardMode::RowHalf);
    add("ffn.shared_experts.w1.scale", &l.sh_w1.s, ShardMode::RowHalf);
    add("ffn.shared_experts.w3.weight", &l.sh_w3.w, ShardMode::RowHalf);
    add("ffn.shared_experts.w3.scale", &l.sh_w3.s, ShardMode::RowHalf);
    add("ffn.shared_experts.w2.weight", &l.sh_w2.w, ShardMode::ColHalf { rows: cfg.dim, row_bytes: cfg.moe_inter_dim });
    add("ffn.shared_experts.w2.scale", &l.sh_w2.s, ShardMode::ColHalf { rows: cfg.dim / 128, row_bytes: cfg.moe_inter_dim / 128 });

    let inter_loc = cfg.moe_inter_dim / 2;
    let w13_stride = inter_loc * (cfg.dim / 2);
    let s13_stride = inter_loc * (cfg.dim / 32);
    let w2_stride = cfg.dim * (inter_loc / 2);
    let s2_stride = cfg.dim * (inter_loc / 32);

    for e in 0..cfg.n_routed_experts {
        map.insert(format!("{prefix}.ffn.experts.{e}.w1.weight"), Dest {
            ptr: l.exp_w1.ptr as *mut u8, offset: e * w13_stride, expected_bytes: w13_stride, mode: ShardMode::RowHalf,
        });
        map.insert(format!("{prefix}.ffn.experts.{e}.w1.scale"), Dest {
            ptr: l.exp_s1.ptr as *mut u8, offset: e * s13_stride, expected_bytes: s13_stride, mode: ShardMode::RowHalf,
        });
        map.insert(format!("{prefix}.ffn.experts.{e}.w3.weight"), Dest {
            ptr: l.exp_w3.ptr as *mut u8, offset: e * w13_stride, expected_bytes: w13_stride, mode: ShardMode::RowHalf,
        });
        map.insert(format!("{prefix}.ffn.experts.{e}.w3.scale"), Dest {
            ptr: l.exp_s3.ptr as *mut u8, offset: e * s13_stride, expected_bytes: s13_stride, mode: ShardMode::RowHalf,
        });
        map.insert(format!("{prefix}.ffn.experts.{e}.w2.weight"), Dest {
            ptr: l.exp_w2.ptr as *mut u8, offset: e * w2_stride, expected_bytes: w2_stride,
            mode: ShardMode::ColHalf { rows: cfg.dim, row_bytes: cfg.moe_inter_dim / 2 },
        });
        map.insert(format!("{prefix}.ffn.experts.{e}.w2.scale"), Dest {
            ptr: l.exp_s2.ptr as *mut u8, offset: e * s2_stride, expected_bytes: s2_stride,
            mode: ShardMode::ColHalf { rows: cfg.dim, row_bytes: cfg.moe_inter_dim / 32 },
        });
    }
}

impl ModelWeights {
    pub fn load(model_dir: &Path, cfg: &ModelConfig, rank: usize, load_mtp: bool) -> Result<Self, String> {
        let t0 = Instant::now();
        eprintln!("[weights] rank {rank}: allocating resident GPU buffers (load_mtp={load_mtp})...");

        let embed = DevBuf::alloc(cfg.vocab_size * cfg.dim * 2)?;
        let head = DevBuf::alloc((cfg.vocab_size / 2) * cfg.dim * 2)?;
        let norm = DevBuf::alloc(cfg.dim * 2)?;
        let hc_head_fn = DevBuf::alloc(cfg.hc_mult * cfg.hc_mult * cfg.dim * 4)?;
        let hc_head_base = DevBuf::alloc(cfg.hc_mult * 4)?;
        let hc_head_scale = DevBuf::alloc(4)?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let ratio = cfg.compress_ratios.get(l).copied().unwrap_or(0);
            layers.push(alloc_layer(cfg, l, l < cfg.n_hash_layers, ratio)?);
        }

        let mut mtp_layers = Vec::new();
        let mtp_extra = if load_mtp {
            for m in 0..cfg.n_mtp_layers {
                mtp_layers.push(alloc_layer(cfg, cfg.n_layers + m, false, 0)?);
            }
            let n_targets = cfg.dspark_target_layer_ids.len();
            Some(MtpExtraWeights {
                main_proj: Fp8Mat {
                    w: DevBuf::alloc(cfg.dim * (cfg.dim * n_targets))?,
                    s: DevBuf::alloc((cfg.dim / 128) * ((cfg.dim * n_targets) / 128))?,
                },
                main_norm: DevBuf::alloc(cfg.dim * 2)?,
                final_norm: DevBuf::alloc(cfg.dim * 2)?,
                hc_head_fn: DevBuf::alloc(cfg.hc_mult * cfg.hc_mult * cfg.dim * 4)?,
                hc_head_base: DevBuf::alloc(cfg.hc_mult * 4)?,
                hc_head_scale: DevBuf::alloc(4)?,
                markov_w1: DevBuf::alloc(cfg.vocab_size * cfg.dspark_markov_rank * 2)?,
                markov_w2: DevBuf::alloc((cfg.vocab_size / 2) * cfg.dspark_markov_rank * 2)?,
                conf_w: DevBuf::alloc((cfg.dim + cfg.dspark_markov_rank) * 2)?,
            })
        } else {
            None
        };

        let mut dests: HashMap<String, Dest> = HashMap::with_capacity(75000);
        dests.insert("embed.weight".into(), Dest { ptr: embed.ptr as *mut u8, offset: 0, expected_bytes: embed.bytes, mode: ShardMode::Full });
        dests.insert("head.weight".into(), Dest { ptr: head.ptr as *mut u8, offset: 0, expected_bytes: head.bytes, mode: ShardMode::RowHalf });
        dests.insert("norm.weight".into(), Dest { ptr: norm.ptr as *mut u8, offset: 0, expected_bytes: norm.bytes, mode: ShardMode::Full });
        dests.insert("hc_head_fn".into(), Dest { ptr: hc_head_fn.ptr as *mut u8, offset: 0, expected_bytes: hc_head_fn.bytes, mode: ShardMode::Full });
        dests.insert("hc_head_base".into(), Dest { ptr: hc_head_base.ptr as *mut u8, offset: 0, expected_bytes: hc_head_base.bytes, mode: ShardMode::Full });
        dests.insert("hc_head_scale".into(), Dest { ptr: hc_head_scale.ptr as *mut u8, offset: 0, expected_bytes: hc_head_scale.bytes, mode: ShardMode::Full });

        for l in &layers {
            register_layer(&mut dests, &format!("layers.{}", l.layer_id), l, cfg);
        }
        if let Some(extra) = &mtp_extra {
            for (m, l) in mtp_layers.iter().enumerate() {
                register_layer(&mut dests, &format!("mtp.{m}"), l, cfg);
            }
            dests.insert("mtp.0.main_proj.weight".into(), Dest { ptr: extra.main_proj.w.ptr as *mut u8, offset: 0, expected_bytes: extra.main_proj.w.bytes, mode: ShardMode::Full });
            dests.insert("mtp.0.main_proj.scale".into(), Dest { ptr: extra.main_proj.s.ptr as *mut u8, offset: 0, expected_bytes: extra.main_proj.s.bytes, mode: ShardMode::Full });
            dests.insert("mtp.0.main_norm.weight".into(), Dest { ptr: extra.main_norm.ptr as *mut u8, offset: 0, expected_bytes: extra.main_norm.bytes, mode: ShardMode::Full });
            dests.insert("mtp.2.norm.weight".into(), Dest { ptr: extra.final_norm.ptr as *mut u8, offset: 0, expected_bytes: extra.final_norm.bytes, mode: ShardMode::Full });
            dests.insert("mtp.2.hc_head_fn".into(), Dest { ptr: extra.hc_head_fn.ptr as *mut u8, offset: 0, expected_bytes: extra.hc_head_fn.bytes, mode: ShardMode::Full });
            dests.insert("mtp.2.hc_head_base".into(), Dest { ptr: extra.hc_head_base.ptr as *mut u8, offset: 0, expected_bytes: extra.hc_head_base.bytes, mode: ShardMode::Full });
            dests.insert("mtp.2.hc_head_scale".into(), Dest { ptr: extra.hc_head_scale.ptr as *mut u8, offset: 0, expected_bytes: extra.hc_head_scale.bytes, mode: ShardMode::Full });
            dests.insert("mtp.2.markov_head.markov_w1.weight".into(), Dest { ptr: extra.markov_w1.ptr as *mut u8, offset: 0, expected_bytes: extra.markov_w1.bytes, mode: ShardMode::Full });
            dests.insert("mtp.2.markov_head.markov_w2.weight".into(), Dest { ptr: extra.markov_w2.ptr as *mut u8, offset: 0, expected_bytes: extra.markov_w2.bytes, mode: ShardMode::RowHalf });
            dests.insert("mtp.2.confidence_head.proj.weight".into(), Dest { ptr: extra.conf_w.ptr as *mut u8, offset: 0, expected_bytes: extra.conf_w.bytes, mode: ShardMode::Full });
        }

        let idx_txt = fs::read_to_string(model_dir.join("model.safetensors.index.json")).map_err(|e| e.to_string())?;
        let idx_json = parse_json(&idx_txt)?;
        let wm = idx_json.get("weight_map").and_then(|v| v.as_obj()).ok_or("missing weight_map")?;

        let mut by_shard: HashMap<String, Vec<String>> = HashMap::new();
        for (k, v) in wm {
            if dests.contains_key(k) {
                if let Some(shard) = v.as_str() {
                    by_shard.entry(shard.to_string()).or_default().push(k.clone());
                }
            }
        }

        let mut shards: Vec<(PathBuf, Vec<String>)> = by_shard
            .into_iter()
            .map(|(s, keys)| (model_dir.join(s), keys))
            .collect();
        shards.sort_by(|a, b| a.0.cmp(&b.0));

        let next_shard = AtomicUsize::new(0);
        let total_loaded_bytes = AtomicUsize::new(0);
        let total_loaded_tensors = AtomicUsize::new(0);
        let first_err: Mutex<Option<String>> = Mutex::new(None);
        let n_threads = 6;

        std::thread::scope(|scope| {
            for _ in 0..n_threads {
                scope.spawn(|| {
                    let mut scratch: Vec<u8> = Vec::with_capacity(64 * 1024 * 1024);
                    let mut col_tmp: Vec<u8> = Vec::with_capacity(32 * 1024 * 1024);
                    loop {
                        let si = next_shard.fetch_add(1, Ordering::Relaxed);
                        if si >= shards.len() { break; }
                        if first_err.lock().unwrap().is_some() { break; }
                        let (path, keys) = &shards[si];
                        let res = (|| -> Result<(), String> {
                            let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
                            let mut len_buf = [0u8; 8];
                            f.read_exact(&mut len_buf).map_err(|e| e.to_string())?;
                            let hlen = u64::from_le_bytes(len_buf) as usize;
                            let mut hbuf = vec![0u8; hlen];
                            f.read_exact(&mut hbuf).map_err(|e| e.to_string())?;
                            let hdr_str = std::str::from_utf8(&hbuf).map_err(|e| e.to_string())?;
                            let hdr = parse_json(hdr_str)?;
                            let data_base = 8u64 + hlen as u64;

                            let mut entries: Vec<(&String, u64, u64)> = Vec::with_capacity(keys.len());
                            for k in keys {
                                let info = hdr.get(k).ok_or_else(|| format!("missing header key {k}"))?;
                                let offs = info.get("data_offsets").and_then(|v| v.as_arr()).ok_or("missing data_offsets")?;
                                let s0 = offs[0].as_usize().ok_or("bad offset0")? as u64;
                                let s1 = offs[1].as_usize().ok_or("bad offset1")? as u64;
                                entries.push((k, s0, s1));
                            }
                            entries.sort_by_key(|e| e.1);

                            for (k, s0, s1) in entries {
                                let dest = &dests[k];
                                let total_len = (s1 - s0) as usize;
                                match dest.mode {
                                    ShardMode::Full => {
                                        if total_len != dest.expected_bytes {
                                            return Err(format!("{k}: size mismatch {total_len} vs {}", dest.expected_bytes));
                                        }
                                        scratch.resize(total_len, 0);
                                        f.seek(SeekFrom::Start(data_base + s0)).map_err(|e| e.to_string())?;
                                        f.read_exact(&mut scratch).map_err(|e| e.to_string())?;
                                        let rc = unsafe { v4_cuda_memcpy_h2d(dest.ptr.add(dest.offset) as *mut c_void, scratch.as_ptr() as *const c_void, total_len) };
                                        if rc != 0 { return Err(format!("{k}: H2D err {rc}")); }
                                        total_loaded_bytes.fetch_add(total_len, Ordering::Relaxed);
                                    }
                                    ShardMode::RowHalf => {
                                        let half = total_len / 2;
                                        if half != dest.expected_bytes {
                                            return Err(format!("{k}: RowHalf size mismatch {half} vs {}", dest.expected_bytes));
                                        }
                                        scratch.resize(half, 0);
                                        let off = if rank == 0 { s0 } else { s0 + half as u64 };
                                        f.seek(SeekFrom::Start(data_base + off)).map_err(|e| e.to_string())?;
                                        f.read_exact(&mut scratch).map_err(|e| e.to_string())?;
                                        let rc = unsafe { v4_cuda_memcpy_h2d(dest.ptr.add(dest.offset) as *mut c_void, scratch.as_ptr() as *const c_void, half) };
                                        if rc != 0 { return Err(format!("{k}: H2D err {rc}")); }
                                        total_loaded_bytes.fetch_add(half, Ordering::Relaxed);
                                    }
                                    ShardMode::ColHalf { rows, row_bytes } => {
                                        if rows * row_bytes != total_len {
                                            return Err(format!("{k}: ColHalf dims {}*{} != {total_len}", rows, row_bytes));
                                        }
                                        let half_row = row_bytes / 2;
                                        let out_bytes = rows * half_row;
                                        if out_bytes != dest.expected_bytes {
                                            return Err(format!("{k}: ColHalf out {out_bytes} != {}", dest.expected_bytes));
                                        }
                                        scratch.resize(total_len, 0);
                                        f.seek(SeekFrom::Start(data_base + s0)).map_err(|e| e.to_string())?;
                                        f.read_exact(&mut scratch).map_err(|e| e.to_string())?;
                                        col_tmp.resize(out_bytes, 0);
                                        let col_off = if rank == 0 { 0 } else { half_row };
                                        for r in 0..rows {
                                            let src_s = r * row_bytes + col_off;
                                            let dst_s = r * half_row;
                                            col_tmp[dst_s..dst_s + half_row].copy_from_slice(&scratch[src_s..src_s + half_row]);
                                        }
                                        let rc = unsafe { v4_cuda_memcpy_h2d(dest.ptr.add(dest.offset) as *mut c_void, col_tmp.as_ptr() as *const c_void, out_bytes) };
                                        if rc != 0 { return Err(format!("{k}: H2D err {rc}")); }
                                        total_loaded_bytes.fetch_add(out_bytes, Ordering::Relaxed);
                                    }
                                }
                                total_loaded_tensors.fetch_add(1, Ordering::Relaxed);
                            }
                            Ok(())
                        })();
                        if let Err(e) = res {
                            let mut g = first_err.lock().unwrap();
                            if g.is_none() { *g = Some(e); }
                            break;
                        }
                    }
                });
            }
        });

        if let Some(e) = first_err.into_inner().unwrap() {
            return Err(e);
        }
        let loaded_gb = total_loaded_bytes.load(Ordering::Relaxed) as f64 / 1e9;
        let loaded_n = total_loaded_tensors.load(Ordering::Relaxed);
        eprintln!(
            "[weights] rank {rank}: loaded {loaded_n}/{} tensors ({loaded_gb:.2} GB resident) in {:.2}s ({:.2} GB/s)",
            dests.len(), t0.elapsed().as_secs_f64(), loaded_gb / t0.elapsed().as_secs_f64()
        );
        if loaded_n != dests.len() {
            return Err(format!("missing tensors: loaded {loaded_n} != expected {}", dests.len()));
        }

        // One-time GPU post-load optimizations:
        // 1) Convert hc_attn_fn & hc_ffn_fn FP32 -> BF16 in-place (halves HC traffic: 135 MB -> 67.5 MB!)
        // 2) Quantize head.weight -> FP8 E4M3 + rowwise F32 scale for fast MTP drafting (2x less head traffic!)
        let local_vocab = cfg.vocab_size / 2;
        let head_fp8_w = DevBuf::alloc(local_vocab * cfg.dim)?;
        let head_fp8_s = DevBuf::alloc(local_vocab * 4)?;
        let hc_n = (2 + cfg.hc_mult) * cfg.hc_mult * cfg.hc_mult * cfg.dim;
        unsafe {
            let s = v4_cuda_stream_create();
            for l in &layers {
                v4_f32_to_bf16_inplace(l.hc_attn_fn.ptr, hc_n, s);
                v4_f32_to_bf16_inplace(l.hc_ffn_fn.ptr, hc_n, s);
            }
            for l in &mtp_layers {
                v4_f32_to_bf16_inplace(l.hc_attn_fn.ptr, hc_n, s);
                v4_f32_to_bf16_inplace(l.hc_ffn_fn.ptr, hc_n, s);
            }
            v4_quantize_bf16_to_fp8_rowwise(
                head.ptr, head_fp8_w.ptr as *mut u8, head_fp8_s.ptr as *mut f32,
                local_vocab as std::ffi::c_int, cfg.dim as std::ffi::c_int, s,
            );
            v4_cuda_stream_sync(s);
        }

        Ok(Self {
            embed, head, head_fp8_w, head_fp8_s, norm, hc_head_fn, hc_head_base, hc_head_scale,
            layers, mtp_layers, mtp_extra,
        })
    }
}
