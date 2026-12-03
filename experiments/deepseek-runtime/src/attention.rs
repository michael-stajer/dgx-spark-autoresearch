//! Full trained attention projections; serial, bounded-context correctness path.
use crate::{
    checkpoint::{Catalog, Dtype},
    compressor,
    hc::floating,
    indexer, layer, model, position,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
unsafe extern "C" {
    fn sparse_attention_fixture(
        q: *const f32,
        kv: *const f32,
        sink: *const f32,
        ids: *const i32,
        out: *mut f32,
        rows: i32,
        heads: i32,
        dim: i32,
        slots: i32,
        top: i32,
        scale: f32,
    ) -> i32;
}
fn native(c: &Catalog, key: &str, d: Dtype, shape: &[u64]) -> Result<Vec<u8>> {
    let t = c.require(key, d, shape)?;
    ensure!(t.bytes <= 64 * 1024 * 1024, "native matrix cap64MiB");
    let mut out = vec![0; t.bytes as usize];
    let mut buf = vec![0; crate::checkpoint::CHUNK_CAP.min(t.bytes as usize)];
    c.stream(key, &mut buf, |offset, b| {
        out[offset as usize..offset as usize + b.len()].copy_from_slice(b);
        Ok(())
    })?;
    if d == Dtype::Fp8 {
        ensure!(out.iter().all(|b| b & 127 != 127), "NaN FP8 weight");
    }
    if d == Dtype::E8m0 {
        ensure!(out.iter().all(|b| *b != 255), "NaN E8M0 scale");
    }
    Ok(out)
}
fn fp8(c: &Catalog, p: &str, x: &[f32], rows: usize, n: usize, k: usize) -> Result<Vec<f32>> {
    ensure!(x.len() == rows * k, "FP8 input shape");
    let w = native(c, &format!("{p}.weight"), Dtype::Fp8, &[n as u64, k as u64])?;
    let s = native(
        c,
        &format!("{p}.scale"),
        Dtype::E8m0,
        &[(n / 128) as u64, (k / 128) as u64],
    )?;
    layer::op(0, x, &[], &w, &s, &[], rows, n, k)
}
fn norm(c: &Catalog, p: &str, x: &[f32], rows: usize, n: usize) -> Result<Vec<f32>> {
    let w = floating(c, p, Dtype::BF16, &[n as u64])?;
    layer::op(2, x, &w, &[], &[], &[], rows, n, 0)
}
fn parameters(c: &Catalog, p: &str, ratio: usize, dim: usize, rotate: bool) -> Result<Value> {
    let width = dim * if ratio == 4 { 2 } else { 1 };
    Ok(
        json!({"ratio":ratio,"rotate":rotate,"ape":floating(c,&format!("{p}.ape"),Dtype::F32,&[ratio as u64,width as u64])?,"norm":floating(c,&format!("{p}.norm.weight"),Dtype::BF16,&[dim as u64])?,"wkv":floating(c,&format!("{p}.wkv.weight"),Dtype::BF16,&[width as u64,4096])?,"wgate":floating(c,&format!("{p}.wgate.weight"),Dtype::BF16,&[width as u64,4096])?}),
    )
}
#[derive(Clone, Serialize, Deserialize)]
pub struct State {
    pub position: usize,
    pub rows: usize,
    pub window: Vec<f32>,
    pub compressed: Vec<f32>,
    pub compressor: Value,
    pub indexer: Value,
    pub index_cache: Vec<f32>,
}
impl State {
    pub fn new(rows: usize, ratio: usize) -> Result<Self> {
        ensure!(
            (1..=8).contains(&rows) && [0, 4, 128].contains(&ratio),
            "invalid attention state shape"
        );
        let mut s = Self {
            position: 0,
            rows,
            window: vec![0.; rows * 128 * 512],
            compressed: vec![],
            compressor: Value::Null,
            indexer: Value::Null,
            index_cache: vec![],
        };
        if ratio != 0 {
            let width = if ratio == 4 { 1024 } else { 512 };
            let slots = if ratio == 4 { 8 } else { 128 };
            s.compressor = json!({"state_kv":vec![0.;rows*slots*width],"state_score":vec![0.;rows*slots*width]});
            if ratio == 4 {
                s.indexer =
                    json!({"state_kv":vec![0.;rows*8*256],"state_score":vec![0.;rows*8*256]});
            }
        }
        Ok(s)
    }
}
#[derive(Serialize)]
pub struct AttentionOutput {
    pub query_latent: Vec<f32>,
    pub q: Vec<f32>,
    pub new_kv: Vec<f32>,
    pub attended: Vec<f32>,
    pub grouped_output: Vec<f32>,
    pub output: Vec<f32>,
}
fn compress(
    c: &Catalog,
    p: &str,
    state: &mut Value,
    x: &[f32],
    rows: usize,
    pos: usize,
    ratio: usize,
    dim: usize,
    rotate: bool,
    freq: &[f32],
) -> Result<Vec<f32>> {
    let mut v = parameters(c, p, ratio, dim, rotate)?;
    v["state_kv"] = state["state_kv"].clone();
    v["state_score"] = state["state_score"].clone();
    v["position"] = json!(pos);
    v["seq"] = json!(1);
    v["input_dim"] = json!(4096);
    v["input"] = json!(x);
    v["frequencies"] = json!(freq);
    let mut out = compressor::run(&v, rows, dim, true).with_context(||format!("trained compressor{p},position{pos},maximum input magnitude{}",x.iter().map(|a|a.abs()).fold(0f32,f32::max)))?;
    let cache = crate::floats(
        &out["cache"],
        rows * ((pos + 1) / ratio - pos / ratio) * dim,
    )?;
    *state = json!({"state_kv":out["state_kv"].take(),"state_score":out["state_score"].take()});
    Ok(cache)
}
fn append(
    old: &mut Vec<f32>,
    current: &[f32],
    rows: usize,
    dim: usize,
    prior: usize,
) -> Result<()> {
    ensure!(
        old.len() == rows * prior * dim && current.len() == rows * dim,
        "compressed append shape"
    );
    let mut out = Vec::with_capacity(old.len() + current.len());
    for r in 0..rows {
        out.extend_from_slice(&old[r * prior * dim..(r + 1) * prior * dim]);
        out.extend_from_slice(&current[r * dim..(r + 1) * dim]);
    }
    *old = out;
    Ok(())
}
pub fn execute(c: &Catalog, layer: usize, x: &[f32], s: &mut State) -> Result<AttentionOutput> {
    ensure!(
        layer < 43
            && (1..=8).contains(&s.rows)
            && x.len() == s.rows * 4096
            && x.iter().all(|x| x.is_finite()),
        "invalid trained attention input"
    );
    ensure!(
        std::env::var_os("CUDA_DEVICE_MODALITY").is_none(),
        "unset GB300 modality"
    );
    let pos = s.position;
    ensure!(
        pos < 512,
        "initial trained attention qualification limit512 tokens; no truncation"
    );
    let rows = s.rows;
    let ratio = model::ratio(layer) as usize;
    let before = if ratio == 0 { 0 } else { pos / ratio };
    let after = if ratio == 0 { 0 } else { (pos + 1) / ratio };
    ensure!(
        s.window.len() == rows * 128 * 512 && s.compressed.len() == rows * before * 512,
        "invalid attention cache shape"
    );
    let freq = position::frequencies(pos, ratio).map_err(anyhow::Error::msg)?;
    let cfreq = if ratio != 0 {
        position::compressed_frequencies(pos, ratio).map_err(anyhow::Error::msg)?
    } else {
        vec![]
    };
    let p = format!("layers.{layer}.attn");
    let qa = fp8(c, &format!("{p}.wq_a"), x, rows, 1024, 4096)?;
    let qr = norm(c, &format!("{p}.q_norm.weight"), &qa, rows, 1024)?;
    let qb = fp8(c, &format!("{p}.wq_b"), &qr, rows, 32768, 1024)?;
    let q = layer::op(3, &qb, &vec![1.; 512], &[], &[], &[], rows * 64, 512, 0)?;
    let q = layer::op(4, &q, &[], &[], &[], &freq, rows * 64, 512, 0)?;
    let kv = fp8(c, &format!("{p}.wkv"), x, rows, 512, 4096)?;
    let kv = norm(c, &format!("{p}.kv_norm.weight"), &kv, rows, 512)?;
    let kv = layer::op(4, &kv, &[], &[], &[], &freq, rows, 512, 0)?;
    let kv = layer::op(5, &kv, &[], &[], &[], &[], rows, 512, 0)?;
    let mut next = s.clone();
    for r in 0..rows {
        let offset = (r * 128 + pos % 128) * 512;
        next.window[offset..offset + 512].copy_from_slice(&kv[r * 512..(r + 1) * 512]);
    }
    if ratio != 0 {
        let cache = compress(
            c,
            &format!("{p}.compressor"),
            &mut next.compressor,
            x,
            rows,
            pos,
            ratio,
            512,
            false,
            &cfreq,
        )?;
        if after > before {
            append(&mut next.compressed, &cache, rows, 512, before)?;
        }
    }
    let mut selected = vec![Vec::<i32>::new(); rows];
    if ratio == 4 {
        let cache = compress(
            c,
            &format!("{p}.indexer.compressor"),
            &mut next.indexer,
            x,
            rows,
            pos,
            4,
            128,
            true,
            &cfreq,
        )?;
        if after > before {
            append(&mut next.index_cache, &cache, rows, 128, before)?;
        }
        if after > 0 {
            let ip = format!("{p}.indexer");
            let req = json!({"heads":64,"rank":1024,"index_topk":512,"input":x,"qr":qr,"frequencies":freq,"slots":after,"top":after.min(512),"offset":0,"visible":vec![after;rows],"kv":next.index_cache,"wqb":{"weight":native(c,&format!("{ip}.wq_b.weight"),Dtype::Fp8,&[8192,1024])?,"scale":native(c,&format!("{ip}.wq_b.scale"),Dtype::E8m0,&[64,8])?},"weights_proj":floating(c,&format!("{ip}.weights_proj.weight"),Dtype::BF16,&[64,4096])?});
            let out = indexer::learned(&req, rows, 4096)?;
            let ids = out["indices"].as_array().context("indexer IDs missing")?;
            for r in 0..rows {
                for id in &ids[r * after..(r + 1) * after] {
                    selected[r].push(id.as_i64().context("indexer ID required")? as i32);
                }
            }
        }
    } else {
        for ids in &mut selected {
            ids.extend((0..after).map(|n| n as i32));
        }
    }
    let slots = 128 + after;
    let top = 128 + selected[0].len();
    let mut indices = Vec::new();
    let mut cache = Vec::new();
    for (r, selection) in selected.iter().enumerate() {
        let window = if pos < 127 {
            (0..128)
                .map(|i| if i <= pos { i as i32 } else { -1 })
                .collect::<Vec<_>>()
        } else {
            (0..128).map(|i| ((pos + 1 + i) % 128) as i32).collect()
        };
        indices.extend(window);
        indices.extend(selection.iter().map(|i| i + 128));
        cache.extend_from_slice(&next.window[r * 128 * 512..(r + 1) * 128 * 512]);
        cache.extend_from_slice(&next.compressed[r * after * 512..(r + 1) * after * 512]);
    }
    let sink = floating(c, &format!("{p}.attn_sink"), Dtype::F32, &[64])?;
    let mut attended = vec![0.; rows * 64 * 512];
    let status = unsafe {
        sparse_attention_fixture(
            q.as_ptr(),
            cache.as_ptr(),
            sink.as_ptr(),
            indices.as_ptr(),
            attended.as_mut_ptr(),
            rows as i32,
            64,
            512,
            slots as i32,
            top as i32,
            512f32.sqrt().recip(),
        )
    };
    ensure!(
        status == 0 && attended.iter().all(|x| x.is_finite()),
        "attention CUDA error{status}"
    );
    let derotated = layer::op(4, &attended, &[], &[], &[], &freq, rows * 64, 512, 1)?;
    let woa = native(c, &format!("{p}.wo_a.weight"), Dtype::Fp8, &[8192, 4096])?;
    let scales = native(c, &format!("{p}.wo_a.scale"), Dtype::E8m0, &[64, 32])?;
    let mut grouped = vec![0.; rows * 8192];
    for group in 0..8 {
        let mut w = Vec::with_capacity(1024 * 4096);
        for i in 0..1024 * 4096 {
            let index = group * 1024 * 4096 + i;
            let code = woa[index];
            let e = (code >> 3) & 15;
            let frac = (code & 7) as f32;
            let value = if e == 0 {
                frac * 2f32.powi(-9)
            } else {
                (1. + frac / 8.) * 2f32.powi(e as i32 - 7)
            };
            let scale =
                2f32.powi(scales[(index / 4096 / 128) * 32 + (index % 4096 / 128)] as i32 - 127);
            let value = value * scale * if code & 128 == 0 { 1. } else { -1. };
            let bits = value.to_bits();
            w.push(f32::from_bits(
                bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff0000,
            ));
        }
        let mut local = Vec::new();
        for r in 0..rows {
            local.extend_from_slice(&derotated[(r * 8 + group) * 4096..(r * 8 + group + 1) * 4096]);
        }
        let y = layer::op(1, &local, &w, &[], &[], &[], rows, 1024, 4096)?;
        for r in 0..rows {
            grouped[r * 8192 + group * 1024..r * 8192 + (group + 1) * 1024]
                .copy_from_slice(&y[r * 1024..(r + 1) * 1024]);
        }
    }
    let output = fp8(c, &format!("{p}.wo_b"), &grouped, rows, 4096, 8192)?;
    next.position += 1;
    *s = next;
    Ok(AttentionOutput {
        query_latent: qr,
        q,
        new_kv: kv,
        attended,
        grouped_output: grouped,
        output,
    })
}
