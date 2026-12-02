//! Fixed Qwen3-0.6B FP16 qualification provider. Orchestration stays in Rust.
use crate::cuda::{self, CublasHandle, CudaGraph, CudaStream, DeviceBuf, check};
use anyhow::{Context, Result, ensure};
use half::{bf16, f16};
use memmap2::Mmap;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::{collections::HashMap, fs::File, path::Path, time::Instant};
use tokenizers::Tokenizer;
pub const D: usize = 1024;
pub const I: usize = 3072;
pub const NQ: usize = 16;
pub const NK: usize = 8;
pub const HD: usize = 128;
pub const LAYERS: usize = 28;
pub const VOCAB: usize = 151936;
pub const CAP: usize = 640;
pub const MODEL: &str = "Qwen/Qwen3-0.6B";
pub const SYMLINK: &str = "models/qwen3-0.6b";
pub const REVISION: &str = "c1899de289a04d12100db370d81485cdf75e47ca";
const QKV: usize = (NQ + 2 * NK) * HD;
struct Store {
    mmap: Mmap,
    header: Value,
    start: usize,
}
impl Store {
    fn open(dir: &Path) -> Result<Self> {
        let file = File::open(dir.join("model.safetensors"))?;
        let mmap = unsafe { Mmap::map(&file)? };
        ensure!(mmap.len() >= 8, "truncated safetensors");
        let n = usize::try_from(u64::from_le_bytes(mmap[..8].try_into()?))?;
        let start = n.checked_add(8).context("header overflow")?;
        ensure!(start <= mmap.len(), "invalid header size");
        let header = serde_json::from_slice(&mmap[8..start])?;
        Ok(Self {
            mmap,
            header,
            start,
        })
    }
    fn tensor(&self, name: &str, shape: &[usize]) -> Result<Vec<u16>> {
        let h = &self.header[name];
        ensure!(h["shape"] == json!(shape), "wrong shape for {name}");
        let start = usize::try_from(h["data_offsets"][0].as_u64().context("start offset")?)?;
        let end = usize::try_from(h["data_offsets"][1].as_u64().context("end offset")?)?;
        ensure!(
            start <= end && end <= self.mmap.len() - self.start,
            "invalid tensor offsets"
        );
        let n = shape
            .iter()
            .try_fold(1usize, |a, &b| a.checked_mul(b))
            .context("shape overflow")?;
        ensure!(
            end - start == n.checked_mul(2).context("tensor overflow")?,
            "invalid tensor size"
        );
        let dtype = h["dtype"].as_str().context("dtype")?;
        ensure!(
            dtype == "BF16" || dtype == "F16",
            "unsupported tensor dtype {dtype}"
        );
        Ok(self.mmap[self.start + start..self.start + end]
            .chunks_exact(2)
            .map(|b| {
                let x = u16::from_le_bytes([b[0], b[1]]);
                if dtype == "BF16" {
                    f16::from_f32(bf16::from_bits(x).to_f32()).to_bits()
                } else {
                    x
                }
            })
            .collect())
    }
}
struct Layer {
    pre_graphs: [Option<CudaGraph>; 8],
    post_graphs: [Option<CudaGraph>; 8],
    warmed: [bool; 8],
    norm: DeviceBuf<u16>,
    qkv: DeviceBuf<u16>,
    qn: DeviceBuf<u16>,
    kn: DeviceBuf<u16>,
    o: DeviceBuf<u16>,
    post: DeviceBuf<u16>,
    gu: DeviceBuf<u16>,
    down: DeviceBuf<u16>,
    kc: DeviceBuf<u16>,
    vc: DeviceBuf<u16>,
}
pub struct Engine {
    stream: CudaStream,
    blas: CublasHandle,
    layers: Vec<Layer>,
    norm: DeviceBuf<u16>,
    embed: DeviceBuf<u16>,
    host_embed: Vec<u16>,
    tokenizer: Tokenizer,
    h: DeviceBuf<u16>,
    n: DeviceBuf<u16>,
    q: DeviceBuf<u16>,
    a: DeviceBuf<u16>,
    o: DeviceBuf<u16>,
    gu: DeviceBuf<u16>,
    sw: DeviceBuf<u16>,
    logits: DeviceBuf<f32>,
    selection: DeviceBuf<u32>,
    selection_scores: DeviceBuf<f32>,
    selection_ids: DeviceBuf<u32>,
    pub hardware: Value,
    pub weight_bytes: usize,
}
fn upload(v: &[u16], s: &CudaStream) -> Result<DeviceBuf<u16>> {
    let mut b = DeviceBuf::alloc(v.len())?;
    b.copy_from_host(v, s)?;
    Ok(b)
}
impl Engine {
    pub fn load() -> Result<Self> {
        let path = Path::new(SYMLINK);
        ensure!(
            std::fs::symlink_metadata(path)?.file_type().is_symlink(),
            "{SYMLINK} must be a symlink"
        );
        let mut f = File::open(path.join("model.safetensors"))?;
        let mut hash = Sha256::new();
        let mut block = vec![0u8; 1024 * 1024];
        loop {
            let n = f.read(&mut block)?;
            if n == 0 {
                break;
            }
            hash.update(&block[..n]);
        }
        ensure!(
            format!("{:x}", hash.finalize())
                == "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
            "wrong Qwen weight hash"
        );
        let c: Value = serde_json::from_slice(&std::fs::read(path.join("config.json"))?)?;
        for (k, v) in [
            ("hidden_size", D),
            ("intermediate_size", I),
            ("num_hidden_layers", LAYERS),
            ("num_attention_heads", NQ),
            ("num_key_value_heads", NK),
            ("head_dim", HD),
            ("vocab_size", VOCAB),
            ("max_position_embeddings", 40960),
        ] {
            ensure!(
                c[k].as_u64() == Some(v as u64),
                "incompatible Qwen metadata {k}"
            );
        }
        ensure!(
            c["model_type"] == "qwen3"
                && c["tie_word_embeddings"] == true
                && c["rope_theta"] == 1000000
                && c["rms_norm_eps"].as_f64() == Some(1e-6),
            "unsupported Qwen configuration"
        );
        ensure!(
            c["attention_bias"] == false
                && c["use_sliding_window"] == false
                && c["rope_scaling"].is_null(),
            "unsupported attention configuration"
        );
        let hardware = cuda::enforce_gb10_guard()?;
        let stream = CudaStream::new()?;
        let blas = CublasHandle::new(&stream)?;
        let store = Store::open(path)?;
        let mut weight_bytes = 0;
        let mut load = |name: &str, shape: &[usize]| -> Result<DeviceBuf<u16>> {
            let host = store.tensor(name, shape)?;
            weight_bytes += host.len() * 2;
            upload(&host, &stream)
        };
        let mut layers = Vec::new();
        for l in 0..LAYERS {
            let p = format!("model.layers.{l}");
            let mut qkv = Vec::new();
            for (name, rows) in [
                ("q_proj", NQ * HD),
                ("k_proj", NK * HD),
                ("v_proj", NK * HD),
            ] {
                qkv.extend(store.tensor(&format!("{p}.self_attn.{name}.weight"), &[rows, D])?);
            }
            let mut gu = store.tensor(&format!("{p}.mlp.gate_proj.weight"), &[I, D])?;
            gu.extend(store.tensor(&format!("{p}.mlp.up_proj.weight"), &[I, D])?);
            layers.push(Layer {
                pre_graphs: std::array::from_fn(|_| None),
                post_graphs: std::array::from_fn(|_| None),
                warmed: [false; 8],
                norm: load(&format!("{p}.input_layernorm.weight"), &[D])?,
                qkv: upload(&qkv, &stream)?,
                qn: load(&format!("{p}.self_attn.q_norm.weight"), &[HD])?,
                kn: load(&format!("{p}.self_attn.k_norm.weight"), &[HD])?,
                o: load(&format!("{p}.self_attn.o_proj.weight"), &[D, NQ * HD])?,
                post: load(&format!("{p}.post_attention_layernorm.weight"), &[D])?,
                gu: upload(&gu, &stream)?,
                down: load(&format!("{p}.mlp.down_proj.weight"), &[D, I])?,
                kc: DeviceBuf::alloc(8 * CAP * NK * HD)?,
                vc: DeviceBuf::alloc(8 * CAP * NK * HD)?,
            });
        }
        let norm = load("model.norm.weight", &[D])?;
        // Tied embedding/head is loaded once on the GPU.
        let host_embed = store.tensor("model.embed_tokens.weight", &[VOCAB, D])?;
        let embed = upload(&host_embed, &stream)?;
        weight_bytes += host_embed.len() * 2 + LAYERS * (QKV * D + 2 * I * D) * 2;
        let tokenizer = Tokenizer::from_file(path.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(Self {
            stream,
            blas,
            layers,
            norm,
            embed,
            host_embed,
            tokenizer,
            hardware,
            weight_bytes,
            h: DeviceBuf::alloc(8 * D)?,
            n: DeviceBuf::alloc(8 * D)?,
            q: DeviceBuf::alloc(8 * QKV)?,
            a: DeviceBuf::alloc(8 * NQ * HD)?,
            o: DeviceBuf::alloc(8 * D)?,
            gu: DeviceBuf::alloc(8 * 2 * I)?,
            sw: DeviceBuf::alloc(8 * I)?,
            logits: DeviceBuf::alloc(8 * VOCAB)?,
            selection: DeviceBuf::alloc(8)?,
            selection_scores: DeviceBuf::alloc(8 * VOCAB.div_ceil(1024))?,
            selection_ids: DeviceBuf::alloc(8 * VOCAB.div_ceil(1024))?,
        })
    }
    pub fn tokenize(&self, text: &str) -> Result<Vec<u32>> {
        let prompt = format!(
            "<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        Ok(self
            .tokenizer
            .encode(prompt, false)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .get_ids()
            .to_vec())
    }
    fn step(&mut self, ids: &[u32], pos: usize, output: bool) -> Result<Vec<u32>> {
        ensure!(
            ids.len() <= 8 && pos < CAP && ids.iter().all(|&x| (x as usize) < VOCAB),
            "step bounds"
        );
        let b = ids.len() as i32;
        let st = self.stream.raw();
        let blas = self.blas.raw();
        let host: Vec<u16> = ids
            .iter()
            .flat_map(|&id| {
                self.host_embed[id as usize * D..(id as usize + 1) * D]
                    .iter()
                    .copied()
            })
            .collect();
        self.h.copy_from_host(&host, &self.stream)?;
        unsafe {
            for l in &mut self.layers {
                if let Some(graph) = &l.pre_graphs[ids.len() - 1] {
                    graph.launch(st)?;
                } else {
                    if l.warmed[ids.len() - 1] {
                        CudaGraph::begin(st)?;
                    }
                    check(
                        cuda::sq_rmsnorm_f16(
                            self.h.as_ptr(),
                            l.norm.as_ptr(),
                            self.n.as_mut_ptr(),
                            b,
                            D as i32,
                            1e-6,
                            st,
                        ),
                        "norm",
                    )?;
                    check(
                        cuda::sq_gemm_f16(
                            blas,
                            self.n.as_ptr(),
                            l.qkv.as_ptr(),
                            self.q.as_mut_ptr(),
                            b,
                            QKV as i32,
                            D as i32,
                        ),
                        "qkv",
                    )?;
                    if l.warmed[ids.len() - 1] {
                        let graph = CudaGraph::finish(st)?;
                        graph.launch(st)?;
                        l.pre_graphs[ids.len() - 1] = Some(graph);
                    }
                }
                check(
                    cuda::sq_qk_cache(
                        self.q.as_mut_ptr(),
                        l.qn.as_ptr(),
                        l.kn.as_ptr(),
                        l.kc.as_mut_ptr(),
                        l.vc.as_mut_ptr(),
                        b,
                        pos as i32,
                        CAP as i32,
                        NQ as i32,
                        NK as i32,
                        1e6,
                        st,
                    ),
                    "qk cache",
                )?;
                check(
                    cuda::sq_attention(
                        self.q.as_ptr(),
                        l.kc.as_ptr(),
                        l.vc.as_ptr(),
                        self.a.as_mut_ptr(),
                        b,
                        pos as i32,
                        CAP as i32,
                        NQ as i32,
                        NK as i32,
                        st,
                    ),
                    "attention",
                )?;
                if let Some(graph) = &l.post_graphs[ids.len() - 1] {
                    graph.launch(st)?;
                } else {
                    if l.warmed[ids.len() - 1] {
                        CudaGraph::begin(st)?;
                    }
                    check(
                        cuda::sq_gemm_f16(
                            blas,
                            self.a.as_ptr(),
                            l.o.as_ptr(),
                            self.o.as_mut_ptr(),
                            b,
                            D as i32,
                            (NQ * HD) as i32,
                        ),
                        "o",
                    )?;
                    check(
                        cuda::sq_residual_add_f16(
                            self.h.as_mut_ptr(),
                            self.o.as_ptr(),
                            ids.len() * D,
                            st,
                        ),
                        "attn residual",
                    )?;
                    check(
                        cuda::sq_rmsnorm_f16(
                            self.h.as_ptr(),
                            l.post.as_ptr(),
                            self.n.as_mut_ptr(),
                            b,
                            D as i32,
                            1e-6,
                            st,
                        ),
                        "post norm",
                    )?;
                    check(
                        cuda::sq_gemm_f16(
                            blas,
                            self.n.as_ptr(),
                            l.gu.as_ptr(),
                            self.gu.as_mut_ptr(),
                            b,
                            (2 * I) as i32,
                            D as i32,
                        ),
                        "gate up",
                    )?;
                    check(
                        cuda::sq_swiglu_packed_f16(
                            self.gu.as_ptr(),
                            self.sw.as_mut_ptr(),
                            b,
                            I as i32,
                            st,
                        ),
                        "swiglu",
                    )?;
                    check(
                        cuda::sq_gemm_f16(
                            blas,
                            self.sw.as_ptr(),
                            l.down.as_ptr(),
                            self.o.as_mut_ptr(),
                            b,
                            D as i32,
                            I as i32,
                        ),
                        "down",
                    )?;
                    check(
                        cuda::sq_residual_add_f16(
                            self.h.as_mut_ptr(),
                            self.o.as_ptr(),
                            ids.len() * D,
                            st,
                        ),
                        "ffn residual",
                    )?;
                    if l.warmed[ids.len() - 1] {
                        let graph = CudaGraph::finish(st)?;
                        graph.launch(st)?;
                        l.post_graphs[ids.len() - 1] = Some(graph);
                    }
                }
                l.warmed[ids.len() - 1] = true;
            }
            if !output {
                self.stream.sync()?;
                return Ok(Vec::new());
            }
            check(
                cuda::sq_rmsnorm_f16(
                    self.h.as_ptr(),
                    self.norm.as_ptr(),
                    self.n.as_mut_ptr(),
                    b,
                    D as i32,
                    1e-6,
                    st,
                ),
                "final norm",
            )?;
            check(
                cuda::sq_logits(
                    blas,
                    self.n.as_ptr(),
                    self.embed.as_ptr(),
                    self.logits.as_mut_ptr(),
                    b,
                    VOCAB as i32,
                    D as i32,
                ),
                "logits",
            )?;
        }
        check(
            unsafe {
                cuda::sq_argmax_f32(
                    self.logits.as_ptr(),
                    self.selection_scores.as_mut_ptr(),
                    self.selection_ids.as_mut_ptr(),
                    self.selection.as_mut_ptr(),
                    b,
                    VOCAB as i32,
                    st,
                )
            },
            "finite argmax",
        )?;
        let mut next = vec![0u32; ids.len()];
        self.selection.copy_to_host(&mut next, &self.stream)?;
        ensure!(
            next.iter().all(|&id| (id as usize) < VOCAB),
            "nonfinite logits"
        );
        Ok(next)
    }
    pub fn generate(&mut self, prompts: &[String], max: usize, ignore_eos: bool) -> Result<Value> {
        ensure!(
            !prompts.is_empty() && prompts.len() <= 8 && max > 0 && max <= 128,
            "require 1..8 prompts and 1..128 output tokens"
        );
        ensure!(
            cuda::available_bytes()? >= 12 * 1024 * 1024 * 1024,
            "shared RAM below 12 GiB; stop experiment"
        );
        let inputs = prompts
            .iter()
            .map(|p| self.tokenize(p))
            .collect::<Result<Vec<_>>>()?;
        ensure!(
            inputs
                .iter()
                .all(|p| p.len() <= 512 && p.len() + max <= CAP),
            "prompt exceeds serving bounds"
        );
        let start = Instant::now();
        let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
        for (i, p) in inputs.iter().enumerate() {
            groups.entry(p.len()).or_default().push(i);
        }
        let mut result = vec![json!(null); prompts.len()];
        for (len, rows) in groups {
            let mut logits = Vec::new();
            for pos in 0..len {
                let ids = rows.iter().map(|&r| inputs[r][pos]).collect::<Vec<_>>();
                logits = self.step(&ids, pos, pos + 1 == len)?;
            }
            let ttft = start.elapsed().as_secs_f64();
            let mut tokens = vec![Vec::new(); rows.len()];
            let mut done = vec![false; rows.len()];
            for t in 0..max {
                let mut next = Vec::new();
                for r in 0..rows.len() {
                    let id = logits[r] as usize;
                    next.push(id as u32);
                    if !done[r] {
                        tokens[r].push(id as u32);
                        if !ignore_eos && (id == 151645 || id == 151643) {
                            done[r] = true;
                        }
                    }
                }
                if done.iter().all(|&d| d) || t + 1 == max {
                    break;
                }
                logits = self.step(&next, len + t, true)?;
            }
            for (r, &i) in rows.iter().enumerate() {
                let text = self
                    .tokenizer
                    .decode(&tokens[r], true)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                result[i] = json!({"text":text,"token_ids":tokens[r],"prompt_tokens":inputs[i].len(),"completion_tokens":tokens[r].len(),"ttft_seconds":ttft,"finish_reason":if done[r]{"stop"}else{"length"}});
            }
        }
        let elapsed = start.elapsed().as_secs_f64();
        let count: usize = result
            .iter()
            .map(|r| r["completion_tokens"].as_u64().unwrap() as usize)
            .sum();
        Ok(
            json!({"model":MODEL,"checkpoint_revision":REVISION,"precision":"FP16 weights/activations/KV; FP32 accumulation/logits","batch":prompts.len(),"seconds":elapsed,"aggregate_output_tokens_per_second":count as f64/elapsed,"output":result}),
        )
    }
}
