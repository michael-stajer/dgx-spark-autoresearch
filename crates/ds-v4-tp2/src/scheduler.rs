use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::engine::{Engine, TopKRow};
use crate::ffi;

const OP_RESET_SEQ: u32 = 1;
const OP_PREFILL_CHUNK: u32 = 2;
const OP_DSPARK_STEP: u32 = 3;
const OP_ROLLBACK_MTP: u32 = 4;
const OP_SHUTDOWN: u32 = 99;

const PREFILL_CHUNK_SIZE: usize = 3840;

const PREFIX_BLOCK_TOKENS: usize = 256;
const PREFIX_RING_CAP: usize = 4096;

/// Non-reversible prefix telemetry: FNV-1a 64 over each full 256-token block.
/// Returns the cumulative hash after each full block (exact prefix identity).
fn prefix_block_hashes(ids: &[i32]) -> Vec<u64> {
    let mut out = Vec::with_capacity(ids.len() / PREFIX_BLOCK_TOKENS);
    let mut h: u64 = 0xcbf29ce484222325;
    for blk in ids.chunks_exact(PREFIX_BLOCK_TOKENS) {
        for &t in blk {
            for b in t.to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
        }
        out.push(h);
    }
    out
}

struct PrefixRing {
    order: VecDeque<u64>,
    set: std::collections::HashSet<u64>,
}

impl PrefixRing {
    fn new() -> Self {
        Self { order: VecDeque::new(), set: std::collections::HashSet::new() }
    }
    /// Count leading blocks already seen, then remember all of them.
    fn observe(&mut self, hashes: &[u64]) -> usize {
        let hit = hashes.iter().take_while(|h| self.set.contains(h)).count();
        for &h in hashes {
            if self.set.insert(h) {
                self.order.push_back(h);
                if self.order.len() > PREFIX_RING_CAP {
                    if let Some(old) = self.order.pop_front() {
                        self.set.remove(&old);
                    }
                }
            }
        }
        hit
    }
}

#[derive(Clone, Debug)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub max_tokens: usize,
    pub seed: Option<u64>,
}

#[derive(Debug, Clone)]
pub enum TokenMsg {
    Token(i32),
    Done { finish_reason: &'static str, prompt_tokens: usize, completion_tokens: usize },
    Error(String),
}

pub struct InferRequest {
    pub prompt_ids: Vec<i32>,
    pub params: SamplingParams,
    pub tx: Sender<TokenMsg>,
    pub cancel: Arc<AtomicBool>,
}

pub struct ServerMetrics {
    pub gen_tokens_total: AtomicU64,
    pub prompt_tokens_total: AtomicU64,
    pub num_running: AtomicUsize,
    pub num_waiting: AtomicUsize,
}

impl ServerMetrics {
    pub fn new() -> Self {
        Self {
            gen_tokens_total: AtomicU64::new(0),
            prompt_tokens_total: AtomicU64::new(0),
            num_running: AtomicUsize::new(0),
            num_waiting: AtomicUsize::new(0),
        }
    }
}

pub struct SchedulerHandle {
    queue: Mutex<VecDeque<InferRequest>>,
    cv: Condvar,
    shutdown: AtomicBool,
    pub metrics: Arc<ServerMetrics>,
    pub max_seq_len: usize,
}

impl SchedulerHandle {
    pub fn new(max_seq_len: usize) -> Arc<Self> {
        Arc::new(Self {
            queue: Mutex::new(VecDeque::new()),
            cv: Condvar::new(),
            shutdown: AtomicBool::new(false),
            metrics: Arc::new(ServerMetrics::new()),
            max_seq_len,
        })
    }

    pub fn submit(
        &self,
        prompt_ids: Vec<i32>,
        params: SamplingParams,
        cancel: Arc<AtomicBool>,
    ) -> Receiver<TokenMsg> {
        let (tx, rx) = mpsc::channel();
        let mut q = self.queue.lock().unwrap();
        q.push_back(InferRequest { prompt_ids, params, tx, cancel });
        self.metrics.num_waiting.store(q.len(), Ordering::Relaxed);
        self.cv.notify_one();
        rx
    }

    pub fn request_shutdown(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
        self.cv.notify_all();
    }
}

struct Rng64(u64);

impl Rng64 {
    fn new(seed: Option<u64>, salt: u64) -> Self {
        let s = match seed {
            Some(v) => v ^ 0x9E3779B97F4A7C15u64,
            None => {
                let nanos = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_nanos() as u64)
                    .unwrap_or(0x123456789ABCDEF0);
                nanos ^ salt.wrapping_mul(0xBF58476D1CE4E5B9)
            }
        };
        Self(if s == 0 { 0xCAFEBABE12345678 } else { s })
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    #[inline]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0f32 / ((1u32 << 24) as f32))
    }
}

fn build_nucleus(row: &TopKRow, top_p: f32) -> Vec<(i32, f32)> {
    let mut probs: Vec<(i32, f32)> = Vec::with_capacity(row.items.len());
    let mut cum = 0.0f32;
    let p_cap = top_p.clamp(0.01, 1.0);
    for &(tok, scaled_logit) in &row.items {
        let p = (scaled_logit - row.lse).exp();
        if !p.is_finite() || p <= 0.0 { continue; }
        probs.push((tok, p));
        cum += p;
        if cum >= p_cap && !probs.is_empty() {
            break;
        }
    }
    if probs.is_empty() {
        if let Some(&(tok, _)) = row.items.first() {
            return vec![(tok, 1.0)];
        }
        return vec![(1, 1.0)];
    }
    let inv = 1.0f32 / cum.max(1e-12);
    for (_, p) in &mut probs { *p *= inv; }
    probs
}

fn sample_from_probs(probs: &[(i32, f32)], rng: &mut Rng64) -> i32 {
    let u = rng.next_f32();
    let mut acc = 0.0f32;
    for &(tok, p) in probs {
        acc += p;
        if u < acc { return tok; }
    }
    probs[0].0
}

fn sample_topk_direct(row: &TopKRow, temp: f32, top_p: f32, rng: &mut Rng64) -> i32 {
    if temp <= 0.01 {
        return row.items.first().map(|x| x.0).unwrap_or(1);
    }
    let probs = build_nucleus(row, top_p);
    sample_from_probs(&probs, rng)
}

fn verify_draft_lossless(
    row: &TopKRow,
    draft_tok: i32,
    temp: f32,
    top_p: f32,
    rng: &mut Rng64,
) -> (bool, i32) {
    if temp <= 0.01 {
        let best = row.items.first().map(|x| x.0).unwrap_or(1);
        return (best == draft_tok, best);
    }
    let probs = build_nucleus(row, top_p);
    let p_d = probs.iter().find(|&&(t, _)| t == draft_tok).map(|&(_, p)| p).unwrap_or(0.0);
    if p_d >= 1.0 - 1e-6 {
        return (true, draft_tok);
    }
    let u = rng.next_f32();
    if u < p_d {
        return (true, draft_tok);
    }
    let rem = 1.0 - p_d;
    let target = rng.next_f32() * rem;
    let mut acc = 0.0f32;
    let mut fallback = probs[0].0;
    for &(tok, p) in &probs {
        if tok == draft_tok { continue; }
        fallback = tok;
        acc += p;
        if target < acc { return (false, tok); }
    }
    (false, fallback)
}

fn send_hdr(eng: &Engine, op: u32, a: u32, b: u32, c: u32) -> Result<(), String> {
    let hdr = [op, a, b, c];
    let bytes = unsafe { std::slice::from_raw_parts(hdr.as_ptr() as *const u8, 16) };
    eng.ctrl_send(bytes)
}

fn recv_hdr(eng: &Engine) -> Result<[u32; 4], String> {
    let mut hdr = [0u32; 4];
    let bytes = unsafe { std::slice::from_raw_parts_mut(hdr.as_mut_ptr() as *mut u8, 16) };
    eng.ctrl_recv(bytes)?;
    Ok(hdr)
}

fn send_i32s(eng: &Engine, slice: &[i32]) -> Result<(), String> {
    if slice.is_empty() { return Ok(()); }
    let bytes = unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, slice.len() * 4) };
    eng.ctrl_send(bytes)
}

fn recv_i32s(eng: &Engine, n: usize) -> Result<Vec<i32>, String> {
    let mut v = vec![0i32; n];
    if n == 0 { return Ok(v); }
    let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 4) };
    eng.ctrl_recv(bytes)?;
    Ok(v)
}

fn send_f32s(eng: &Engine, slice: &[f32]) -> Result<(), String> {
    if slice.is_empty() { return Ok(()); }
    let bytes = unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, slice.len() * 4) };
    eng.ctrl_send(bytes)
}

fn recv_f32s(eng: &Engine, n: usize) -> Result<Vec<f32>, String> {
    let mut v = vec![0.0f32; n];
    if n == 0 { return Ok(v); }
    let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 4) };
    eng.ctrl_recv(bytes)?;
    Ok(v)
}

fn compact_hidden_and_rollback(
    eng: &Engine,
    keep_slots: &[i32],
    upd_pos: &[i32],
    upd_sids: &[i32],
    total_flat: usize,
) {
    let hidden_row_bytes = 3 * eng.cfg.dim * 2;
    for (dst_slot, &src_slot_i) in keep_slots.iter().enumerate() {
        let src_slot = src_slot_i as usize;
        if dst_slot != src_slot {
            unsafe {
                let dst = (eng.d_main_hidden.ptr as *mut u8).add(dst_slot * hidden_row_bytes) as *mut c_void;
                let src = (eng.d_main_hidden.ptr as *const u8).add(src_slot * hidden_row_bytes) as *const c_void;
                ffi::v4_cuda_memcpy_d2d_async(dst, src, hidden_row_bytes, eng.stream);
            }
        }
    }
    if !keep_slots.is_empty() && keep_slots.len() < total_flat {
        eng.rollback_compressors(keep_slots, upd_pos, upd_sids);
    }
    if !upd_pos.is_empty() {
        eng.mtp_update_kv(upd_pos, upd_sids);
    }
}

pub fn run_rank1_worker(eng: &Engine) -> Result<(), String> {
    eprintln!("[worker] rank 1 ready and waiting for commands");
    loop {
        let hdr = match recv_hdr(eng) {
            Ok(h) => h,
            Err(e) => {
                eprintln!("[worker] rank 1 ctrl channel closed ({e}); exiting");
                return Ok(());
            }
        };
        let [op, a, b, c] = hdr;
        match op {
            OP_RESET_SEQ => {
                eng.reset_seq_cache(a as usize)?;
            }
            OP_PREFILL_CHUNK => {
                let n = a as usize;
                let need_mtp = (b & 1) != 0;
                let is_last = (b & 2) != 0;
                let want_topk = (b & 4) != 0;
                let snap_save = (b & 8) != 0;
                let snap_restore = (b & 16) != 0;
                let seq_id = c as i32;
                let toks = recv_i32s(eng, n)?;
                let pos = recv_i32s(eng, n)?;
                if snap_restore { eng.prefix_snap_restore(seq_id as usize, pos[0] as usize)?; }
                if snap_save { eng.prefix_snap_save(seq_id as usize, pos[0] as usize)?; }
                let inv_t = if want_topk { recv_f32s(eng, 1)? } else { Vec::new() };
                let sids = vec![seq_id; n];
                let logits_mode = if is_last { 1u8 } else { 0u8 };
                let _ = eng.forward_main_ex(&toks, &pos, &sids, &pos, need_mtp, false, logits_mode);
                if need_mtp {
                    eng.mtp_update_kv(&pos, &sids);
                }
                if is_last && want_topk {
                    let _ = eng.extract_topk_lse(1, &inv_t);
                }
            }
            OP_DSPARK_STEP => {
                let n_active = a as usize;
                let draft_k = b as usize;
                let want_topk = c != 0;
                let last_toks = recv_i32s(eng, n_active)?;
                let last_pos = recv_i32s(eng, n_active)?;
                let seq_ids = recv_i32s(eng, n_active)?;
                let draft_all = eng.mtp_draft(&last_toks, &last_pos, &seq_ids, draft_k);
                let blk = draft_k.min(draft_all[0].len() - 1);
                let total_flat = n_active * (blk + 1);
                let inv_temps = if want_topk { recv_f32s(eng, total_flat)? } else { Vec::new() };

                let mut flat_toks = Vec::with_capacity(total_flat);
                let mut flat_pos = Vec::with_capacity(total_flat);
                let mut flat_sids = Vec::with_capacity(total_flat);
                for s in 0..n_active {
                    let p0 = last_pos[s] + 1;
                    for j in 0..=blk {
                        flat_toks.push(draft_all[s][j]);
                        flat_pos.push(p0 + j as i32);
                        flat_sids.push(seq_ids[s]);
                    }
                }
                eng.snapshot_compressors();
                let _ = eng.forward_main(&flat_toks, &flat_pos, &flat_sids, &flat_pos, true, false);
                if want_topk {
                    let _ = eng.extract_topk_lse(total_flat, &inv_temps);
                }
            }
            OP_ROLLBACK_MTP => {
                let n_keep = a as usize;
                let total_flat = b as usize;
                let keep_slots = recv_i32s(eng, n_keep)?;
                let upd_pos = recv_i32s(eng, n_keep)?;
                let upd_sids = recv_i32s(eng, n_keep)?;
                compact_hidden_and_rollback(eng, &keep_slots, &upd_pos, &upd_sids, total_flat);
            }
            OP_SHUTDOWN => {
                eprintln!("[worker] rank 1 received shutdown");
                return Ok(());
            }
            other => {
                return Err(format!("unknown worker opcode {other}"));
            }
        }
    }
}

struct ActiveSlot {
    seq_id: usize,
    prompt_ids: Vec<i32>,
    prefill_pos: usize,
    resumed_from: usize,
    restore_pending: bool,
    prefill_done: bool,
    cur_tok: i32,
    main_last_pos: i32,
    generated: usize,
    steps: usize,
    t_start: Instant,
    t_prefill_done: Option<Instant>,
    params: SamplingParams,
    rng: Rng64,
    tx: Sender<TokenMsg>,
    cancel: Arc<AtomicBool>,
}

struct SnapMeta {
    pos: usize,
    ids: Vec<i32>,
}

/// Pick the free slot for a request. A slot whose snapshot matches the prompt wins (longest first).
/// Otherwise take the slot with the smallest snapshot, so long snapshots survive.
fn choose_slot(free: &[usize], metas: &[Option<SnapMeta>], ids: &[i32], reuse: bool) -> (usize, usize) {
    let mut best_hit: Option<(usize, usize)> = None;
    if reuse {
        for &sid in free {
            if let Some(m) = &metas[sid] {
                if m.pos > 0 && ids.len() >= m.pos + 128 && ids[..m.pos] == m.ids[..] {
                    if best_hit.map_or(true, |(_, p)| m.pos > p) {
                        best_hit = Some((sid, m.pos));
                    }
                }
            }
        }
    }
    if let Some(h) = best_hit { return h; }
    let mut pick = free[0];
    let mut pick_len = metas[pick].as_ref().map_or(0, |m| m.pos);
    for &sid in &free[1..] {
        let l = metas[sid].as_ref().map_or(0, |m| m.pos);
        if l < pick_len { pick = sid; pick_len = l; }
    }
    (pick, 0)
}

pub fn run_rank0_scheduler(eng: &Engine, handle: Arc<SchedulerHandle>, eos_id: i32) {
    let max_slots = eng.max_seqs;
    let max_seq_len = eng.max_seq_len;
    let mut slots: Vec<Option<ActiveSlot>> = (0..max_slots).map(|_| None).collect();
    let mut req_counter = 1u64;

    eprintln!("[scheduler] rank 0 ready (max_seqs={max_slots}, max_seq_len={max_seq_len})");
    let mut prefix_ring = PrefixRing::new();
    let reuse_enabled = std::env::var("DSV4_PREFIX_REUSE").map(|v| v != "0").unwrap_or(true);
    let mut snap_meta: Vec<Option<SnapMeta>> = (0..max_slots).map(|_| None).collect();
    eprintln!("[scheduler] prefix reuse: {}", if reuse_enabled { "on" } else { "off" });

    loop {
        let any_active = slots.iter().any(|s| s.is_some());
        if !any_active {
            handle.metrics.num_running.store(0, Ordering::Relaxed);
            let mut q = handle.queue.lock().unwrap();
            while q.is_empty() && !handle.shutdown.load(Ordering::Relaxed) {
                q = handle.cv.wait(q).unwrap();
            }
            if handle.shutdown.load(Ordering::Relaxed) && q.is_empty() {
                let _ = send_hdr(eng, OP_SHUTDOWN, 0, 0, 0);
                return;
            }
        }

        {
            let mut q = handle.queue.lock().unwrap();
            loop {
                let free: Vec<usize> = (0..max_slots).filter(|&s2| slots[s2].is_none()).collect();
                if free.is_empty() { break; }
                let req = match q.pop_front() { Some(r) => r, None => break };
                if req.cancel.load(Ordering::Relaxed) {
                    continue;
                }
                if req.prompt_ids.is_empty() || req.prompt_ids.len() >= max_seq_len.saturating_sub(16) {
                    let _ = req.tx.send(TokenMsg::Error(format!(
                        "prompt length {} exceeds max_model_len {}",
                        req.prompt_ids.len(), max_seq_len
                    )));
                    continue;
                }
                let (sid, reuse_r) = choose_slot(&free, &snap_meta, &req.prompt_ids, reuse_enabled);
                if req.prompt_ids.len() >= PREFIX_BLOCK_TOKENS {
                    let hs = prefix_block_hashes(&req.prompt_ids);
                    let hit = prefix_ring.observe(&hs);
                    let first: Vec<String> = hs.iter().take(4).map(|h| format!("{h:016x}")).collect();
                    eprintln!(
                        "[prefix] slot={sid} pt={} blocks={} prefix_hit_blocks={hit} reused={reuse_r} h={}",
                        req.prompt_ids.len(), hs.len(), first.join(",")
                    );
                }
                if reuse_r == 0 {
                    send_hdr(eng, OP_RESET_SEQ, sid as u32, 0, 0).expect("ctrl send reset");
                    eng.reset_seq_cache(sid).expect("reset_seq_cache");
                }
                let salt = req_counter;
                req_counter += 1;
                let rng = Rng64::new(req.params.seed, salt);
                handle.metrics.prompt_tokens_total.fetch_add(req.prompt_ids.len() as u64, Ordering::Relaxed);
                slots[sid] = Some(ActiveSlot {
                    seq_id: sid,
                    prompt_ids: req.prompt_ids,
                    prefill_pos: reuse_r,
                    resumed_from: reuse_r,
                    restore_pending: reuse_r > 0,
                    prefill_done: false,
                    cur_tok: 0,
                    main_last_pos: 0,
                    generated: 0,
                    steps: 0,
                    t_start: Instant::now(),
                    t_prefill_done: None,
                    params: req.params,
                    rng,
                    tx: req.tx,
                    cancel: req.cancel,
                });
            }
            handle.metrics.num_waiting.store(q.len(), Ordering::Relaxed);
        }

        let running = slots.iter().filter(|s| s.is_some()).count();
        handle.metrics.num_running.store(running, Ordering::Relaxed);

        for sid in 0..max_slots {
            if let Some(ref st) = slots[sid] {
                if st.cancel.load(Ordering::Relaxed) {
                    slots[sid] = None;
                }
            }
        }

        let mut did_prefill = false;
        for sid in 0..max_slots {
            if let Some(ref mut st) = slots[sid] {
                if !st.prefill_done {
                    let total = st.prompt_ids.len();
                    let start = st.prefill_pos;
                    let end = (start + PREFILL_CHUNK_SIZE).min(total);
                    let chunk = &st.prompt_ids[start..end];
                    let pos: Vec<i32> = (start..end).map(|p| p as i32).collect();
                    let sids = vec![st.seq_id as i32; chunk.len()];
                    let is_last = end == total;
                    let need_mtp = end + eng.cfg.sliding_window > total;
                    let want_topk = is_last && st.params.temperature > 0.01;
                    let snap_restore = st.restore_pending;
                    let snap_save = reuse_enabled && start > 0 && start % PREFILL_CHUNK_SIZE == 0
                        && !(st.resumed_from > 0 && start == st.resumed_from);
                    let flags = (need_mtp as u32) | ((is_last as u32) << 1) | ((want_topk as u32) << 2)
                        | ((snap_save as u32) << 3) | ((snap_restore as u32) << 4);
                    let inv_t = if st.params.temperature > 0.01 { 1.0f32 / st.params.temperature } else { 1.0f32 };

                    send_hdr(eng, OP_PREFILL_CHUNK, chunk.len() as u32, flags, st.seq_id as u32).expect("ctrl prefill");
                    send_i32s(eng, chunk).expect("ctrl prefill toks");
                    send_i32s(eng, &pos).expect("ctrl prefill pos");
                    if want_topk { send_f32s(eng, &[inv_t]).expect("ctrl prefill inv_t"); }

                    if snap_restore {
                        eng.prefix_snap_restore(st.seq_id, start).expect("prefix restore");
                        st.restore_pending = false;
                    }
                    if snap_save {
                        eng.prefix_snap_save(st.seq_id, start).expect("prefix save");
                        snap_meta[sid] = Some(SnapMeta { pos: start, ids: st.prompt_ids[..start].to_vec() });
                    }
                    let logits_mode = if is_last { 1u8 } else { 0u8 };
                    let preds = eng.forward_main_ex(chunk, &pos, &sids, &pos, need_mtp, false, logits_mode);
                    if need_mtp {
                        eng.mtp_update_kv(&pos, &sids);
                    }
                    st.prefill_pos = end;

                    if is_last {
                        let first_tok = if want_topk {
                            let rows = eng.extract_topk_lse(1, &[inv_t]);
                            sample_topk_direct(&rows[0], st.params.temperature, st.params.top_p, &mut st.rng)
                        } else {
                            *preds.last().unwrap()
                        };
                        st.prefill_done = true;
                        st.t_prefill_done = Some(Instant::now());
                        st.cur_tok = first_tok;
                        st.main_last_pos = (total as i32) - 1;
                        st.generated = 1;
                        handle.metrics.gen_tokens_total.fetch_add(1, Ordering::Relaxed);

                        let is_eos = first_tok == eos_id;
                        if !is_eos {
                            if st.tx.send(TokenMsg::Token(first_tok)).is_err() {
                                slots[sid] = None;
                                did_prefill = true;
                                break;
                            }
                        }
                        if is_eos || st.generated >= st.params.max_tokens || (total + 2 >= max_seq_len) {
                            let reason = if is_eos { "stop" } else { "length" };
                            let _ = st.tx.send(TokenMsg::Done {
                                finish_reason: reason,
                                prompt_tokens: total,
                                completion_tokens: st.generated,
                            });
                            slots[sid] = None;
                        }
                    }
                    did_prefill = true;
                    break;
                }
            }
        }

        let active_sids: Vec<usize> = (0..max_slots)
            .filter(|&sid| slots[sid].as_ref().map_or(false, |s| s.prefill_done))
            .collect();

        if active_sids.is_empty() {
            if !did_prefill && handle.shutdown.load(Ordering::Relaxed) {
                let _ = send_hdr(eng, OP_SHUTDOWN, 0, 0, 0);
                return;
            }
            continue;
        }

        let n_active = active_sids.len();
        let draft_k = crate::config::draft_k_for_batch(n_active, eng.cfg.dspark_block_size);
        let want_topk = active_sids.iter().any(|&sid| slots[sid].as_ref().unwrap().params.temperature > 0.01);

        let last_toks: Vec<i32> = active_sids.iter().map(|&sid| slots[sid].as_ref().unwrap().cur_tok).collect();
        let last_pos: Vec<i32> = active_sids.iter().map(|&sid| slots[sid].as_ref().unwrap().main_last_pos).collect();
        let seq_ids_i32: Vec<i32> = active_sids.iter().map(|&sid| sid as i32).collect();

        send_hdr(eng, OP_DSPARK_STEP, n_active as u32, draft_k as u32, want_topk as u32).expect("ctrl dspark");
        send_i32s(eng, &last_toks).expect("ctrl last_toks");
        send_i32s(eng, &last_pos).expect("ctrl last_pos");
        send_i32s(eng, &seq_ids_i32).expect("ctrl seq_ids");

        let draft_all = eng.mtp_draft(&last_toks, &last_pos, &seq_ids_i32, draft_k);
        let blk = draft_k.min(draft_all[0].len() - 1);
        let total_flat = n_active * (blk + 1);

        let mut inv_temps = Vec::new();
        if want_topk {
            inv_temps.reserve(total_flat);
            for &sid in &active_sids {
                let t = slots[sid].as_ref().unwrap().params.temperature;
                let inv = if t > 0.01 { 1.0f32 / t } else { 1.0f32 };
                for _ in 0..=blk { inv_temps.push(inv); }
            }
            send_f32s(eng, &inv_temps).expect("ctrl inv_temps");
        }

        let mut flat_toks = Vec::with_capacity(total_flat);
        let mut flat_pos = Vec::with_capacity(total_flat);
        let mut flat_sids = Vec::with_capacity(total_flat);
        for s in 0..n_active {
            let p0 = last_pos[s] + 1;
            for j in 0..=blk {
                flat_toks.push(draft_all[s][j]);
                flat_pos.push(p0 + j as i32);
                flat_sids.push(seq_ids_i32[s]);
            }
        }

        eng.snapshot_compressors();
        let verified = eng.forward_main(&flat_toks, &flat_pos, &flat_sids, &flat_pos, true, false);
        let topk_rows = if want_topk {
            Some(eng.extract_topk_lse(total_flat, &inv_temps))
        } else {
            None
        };

        let mut keep_slots: Vec<i32> = Vec::with_capacity(total_flat);
        let mut upd_pos: Vec<i32> = Vec::with_capacity(total_flat);
        let mut upd_sids: Vec<i32> = Vec::with_capacity(total_flat);
        let mut finished_sids: Vec<usize> = Vec::new();

        for (s, &sid) in active_sids.iter().enumerate() {
            let st = slots[sid].as_mut().unwrap();
            st.steps += 1;
            let base = s * (blk + 1);
            let p0 = last_pos[s] + 1;
            let mut accepted_toks: Vec<i32> = Vec::with_capacity(blk + 1);
            let mut acc_d = 0usize;

            for j in 0..blk {
                let draft_next = draft_all[s][j + 1];
                let (ok, chosen) = if let Some(ref rows) = topk_rows {
                    verify_draft_lossless(
                        &rows[base + j],
                        draft_next,
                        st.params.temperature,
                        st.params.top_p,
                        &mut st.rng,
                    )
                } else {
                    let v = verified[base + j];
                    (v == draft_next, v)
                };
                accepted_toks.push(chosen);
                if ok {
                    acc_d += 1;
                } else {
                    break;
                }
            }
            let n_valid = acc_d + 1;
            if acc_d == blk {
                let bonus = if let Some(ref rows) = topk_rows {
                    sample_topk_direct(&rows[base + blk], st.params.temperature, st.params.top_p, &mut st.rng)
                } else {
                    verified[base + blk]
                };
                accepted_toks.push(bonus);
            }

            let mut done_reason: Option<&'static str> = None;
            let mut dropped = false;
            let mut last_kept_tok = st.cur_tok;
            let mut emitted_now = 0usize;

            for &tok in &accepted_toks {
                if st.cancel.load(Ordering::Relaxed) {
                    dropped = true;
                    break;
                }
                emitted_now += 1;
                st.generated += 1;
                last_kept_tok = tok;
                if tok == eos_id {
                    done_reason = Some("stop");
                    break;
                }
                if st.tx.send(TokenMsg::Token(tok)).is_err() {
                    dropped = true;
                    break;
                }
                if st.generated >= st.params.max_tokens {
                    done_reason = Some("length");
                    break;
                }
                if (p0 as usize) + emitted_now + 8 >= max_seq_len {
                    done_reason = Some("length");
                    break;
                }
            }
            handle.metrics.gen_tokens_total.fetch_add(emitted_now as u64, Ordering::Relaxed);

            if dropped {
                finished_sids.push(sid);
            } else if let Some(reason) = done_reason {
                let dec_s = st.t_prefill_done.map(|t| t.elapsed().as_secs_f64()).unwrap_or(1e-6).max(1e-6);
                let ttft_s = st.t_prefill_done.map(|t| t.duration_since(st.t_start).as_secs_f64()).unwrap_or(0.0);
                let mean_acc = (st.generated.saturating_sub(1)) as f64 / (st.steps.max(1) as f64);
                let step_ms = (dec_s * 1000.0) / (st.steps.max(1) as f64);
                let dec_tps = (st.generated.saturating_sub(1)) as f64 / dec_s;
                eprintln!(
                    "[sched] slot={sid} pt={} gen={} steps={} mean_acc={mean_acc:.2} step={step_ms:.1}ms ttft={ttft_s:.3}s dec={dec_tps:.1}tok/s reason={reason} temp={:.2}",
                    st.prompt_ids.len(), st.generated, st.steps, st.params.temperature
                );
                let _ = st.tx.send(TokenMsg::Done {
                    finish_reason: reason,
                    prompt_tokens: st.prompt_ids.len(),
                    completion_tokens: st.generated,
                });
                finished_sids.push(sid);
            } else {
                for j in 0..n_valid {
                    keep_slots.push((base + j) as i32);
                    upd_pos.push(p0 + j as i32);
                    upd_sids.push(sid as i32);
                }
                st.main_last_pos = p0 + (n_valid as i32) - 1;
                st.cur_tok = last_kept_tok;
            }
        }

        send_hdr(eng, OP_ROLLBACK_MTP, keep_slots.len() as u32, total_flat as u32, 0).expect("ctrl rb");
        send_i32s(eng, &keep_slots).expect("ctrl keep_slots");
        send_i32s(eng, &upd_pos).expect("ctrl upd_pos");
        send_i32s(eng, &upd_sids).expect("ctrl upd_sids");
        compact_hidden_and_rollback(eng, &keep_slots, &upd_pos, &upd_sids, total_flat);

        for sid in finished_sids {
            slots[sid] = None;
        }
        let running_after = slots.iter().filter(|s| s.is_some()).count();
        handle.metrics.num_running.store(running_after, Ordering::Relaxed);
    }
}
