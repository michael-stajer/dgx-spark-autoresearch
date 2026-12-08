mod config;
mod engine;
mod ffi;
mod json;
mod parser;
mod scheduler;
mod server;
mod template;
mod tokenizer;
mod weights;

use std::env;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use config::ModelConfig;
use engine::Engine;
use ffi::{roce_barrier, v4_cuda_set_device};
use json::parse_json;
use weights::ModelWeights;

fn parse_arg(args: &[String], flag: &str, default: &str) -> String {
    for i in 0..args.len() {
        if args[i] == flag && i + 1 < args.len() {
            return args[i + 1].clone();
        }
    }
    default.to_string()
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn prefill_seq(eng: &Engine, seq_id: i32, prompt_ids: &[i32], use_mtp: bool) -> i32 {
    let mut last_tok = 0i32;
    let mut pos = 0usize;
    let total = prompt_ids.len();
    let chunk_size = 3840usize; // safely <= main_win_ring (4096) - sliding_window (128) = 3968 -> ONLY 2 chunks for 7.4K!
    while pos < total {
        let end = (pos + chunk_size).min(total);
        let chunk = &prompt_ids[pos..end];
        let positions: Vec<i32> = (pos..end).map(|p| p as i32).collect();
        let seq_ids = vec![seq_id; chunk.len()];
        let is_last = end == total;
        let need_mtp = use_mtp && (end + eng.cfg.sliding_window > total);
        let logits_mode = if is_last { 1u8 } else { 0u8 };
        let prof_pf = total > 1000 && pos == 0;
        let preds = eng.forward_main_ex(chunk, &positions, &seq_ids, &positions, need_mtp, prof_pf, logits_mode);
        if need_mtp {
            eng.mtp_update_kv(&positions, &seq_ids);
        }
        if is_last {
            last_tok = *preds.last().unwrap();
        }
        pos = end;
    }
    last_tok
}

fn run_ar1_generate(eng: &mut Engine, prompt_ids: &[i32], max_new: usize, profile: bool) -> (Vec<i32>, f64, f64) {
    eng.reset_caches().unwrap();
    let t_pf = Instant::now();
    let mut cur = prefill_seq(eng, 0, prompt_ids, false);
    let ttft_s = t_pf.elapsed().as_secs_f64();

    let mut gen = Vec::with_capacity(max_new);
    gen.push(cur);
    let mut pos = prompt_ids.len() as i32;

    // Warmup 1st step (captures CUDA graph once if not yet cached)
    let preds0 = eng.forward_main(&[cur], &[pos], &[0], &[pos], false, false);
    cur = preds0[0]; gen.push(cur); pos += 1;
    let t_dec = Instant::now();
    for step in 2..max_new {
        let preds = eng.forward_main(&[cur], &[pos], &[0], &[pos], false, profile && step == 5);
        cur = preds[0];
        gen.push(cur);
        pos += 1;
    }
    let dec_s = t_dec.elapsed().as_secs_f64();
    (gen, ttft_s, dec_s)
}

/// R6: lossless prompt-lookup. If the last `n` tokens of `hist` also occur earlier, and a full
/// continuation of `cand.len()-1` tokens follows that occurrence, use it as the draft.
/// Verification is unchanged, so only acceptance changes. Env DSV4_LOOKUP_N (0 = off).
fn lookup_n() -> usize {
    use std::sync::OnceLock;
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        let n = std::env::var("DSV4_LOOKUP_N").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        eprintln!("[config] lookup_n={n}");
        n
    })
}
fn lookup_override(hist: &[i32], cand: &mut [i32]) -> bool {
    let n = lookup_n();
    let need = cand.len() - 1;
    if n == 0 || hist.len() < n + need + 1 { return false; }
    let tail = &hist[hist.len() - n..];
    let last_start = hist.len() - n - need; // occurrence must leave `need` tokens before the tail
    let mut i = last_start as isize;
    while i >= 0 {
        let iu = i as usize;
        if &hist[iu..iu + n] == tail {
            cand[1..].copy_from_slice(&hist[iu + n..iu + n + need]);
            return true;
        }
        i -= 1;
    }
    false
}

fn run_dspark_generate(eng: &mut Engine, prompt_ids: &[i32], max_new: usize, profile: bool, trace: bool) -> (Vec<i32>, f64, f64, usize, usize) {
    eng.reset_caches().unwrap();
    let t_pf = Instant::now();
    let first_tok = prefill_seq(eng, 0, prompt_ids, true);
    let ttft_s = t_pf.elapsed().as_secs_f64();

    let mut gen = Vec::with_capacity(max_new + 8);
    gen.push(first_tok);
    let mut cur_tok = first_tok;
    let mut main_last_pos = (prompt_ids.len() as i32) - 1;
    let mut steps = 0usize;

    let mut t_dec: Option<Instant> = None;
    let mut gen_after_warmup = 1usize;
    let (mut acc_mtp, mut acc_snap, mut acc_main, mut acc_rb, mut acc_mk, mut timed_steps) = (0.0, 0.0, 0.0, 0.0, 0.0, 0usize);
    while gen.len() < max_new {
        let t0 = Instant::now();
        let draft_all = eng.mtp_draft(&[cur_tok], &[main_last_pos], &[0], 5);
        let d_mtp = t0.elapsed().as_secs_f64() * 1000.0;
        if profile && steps == 3 && eng.rank == 0 { eprintln!("[profile MTP B=5] mtp_draft={d_mtp:.2}ms"); }
        let mut cand_v = draft_all[0].clone();
        if lookup_n() > 0 {
            let mut h = prompt_ids.to_vec(); h.extend_from_slice(&gen);
            lookup_override(&h, &mut cand_v);
        }
        let cand = &cand_v;
        let p0 = main_last_pos + 1;
        let positions: Vec<i32> = (0..cand.len()).map(|j| p0 + j as i32).collect();
        let seq_ids = vec![0i32; cand.len()];

        let t1 = Instant::now();
        eng.snapshot_compressors();
        let d_snap = t1.elapsed().as_secs_f64() * 1000.0;
        let t2 = Instant::now();
        let verified = eng.forward_main(cand, &positions, &seq_ids, &positions, true, profile && steps == 3);
        let d_main = t2.elapsed().as_secs_f64() * 1000.0;
        if trace && steps < 5 && eng.rank == 0 {
            eprintln!("[DSPARK-TRACE step={steps} p0={p0}] cand={cand:?} ver={verified:?}");
        }
        steps += 1;

        let mut accepted_drafts = 0usize;
        for j in 0..(cand.len() - 1) {
            if verified[j] == cand[j + 1] {
                accepted_drafts += 1;
                gen.push(cand[j + 1]);
            } else {
                gen.push(verified[j]);
                break;
            }
        }
        let n_valid_main = accepted_drafts + 1;
        if accepted_drafts == cand.len() - 1 {
            gen.push(verified[cand.len() - 1]);
        }

        let t3 = Instant::now();
        if n_valid_main < cand.len() {
            let keep_slots: Vec<i32> = (0..n_valid_main as i32).collect();
            eng.rollback_compressors(&keep_slots, &positions[..n_valid_main], &seq_ids[..n_valid_main]);
        }
        let d_rb = t3.elapsed().as_secs_f64() * 1000.0;
        let t4 = Instant::now();
        eng.mtp_update_kv(&positions[..n_valid_main], &seq_ids[..n_valid_main]);
        let d_mk = t4.elapsed().as_secs_f64() * 1000.0;
        main_last_pos = p0 + (n_valid_main as i32) - 1;
        cur_tok = *gen.last().unwrap();

        if steps > 1 && !(profile && steps == 4) {
            acc_mtp += d_mtp; acc_snap += d_snap; acc_main += d_main; acc_rb += d_rb; acc_mk += d_mk;
            timed_steps += 1;
        }
        if steps == 1 {
            t_dec = Some(Instant::now());
            gen_after_warmup = gen.len();
        }
    }
    if timed_steps > 0 && eng.rank == 0 {
        let s = timed_steps as f64;
        eprintln!(
            "[GRAPH-STEP-AVG n={timed_steps}] mtp={:.2}ms snap={:.2}ms main={:.2}ms rb={:.2}ms mtp_kv={:.2}ms => sum={:.2}ms",
            acc_mtp / s, acc_snap / s, acc_main / s, acc_rb / s, acc_mk / s,
            (acc_mtp + acc_snap + acc_main + acc_rb + acc_mk) / s
        );
    }
    let dec_s = t_dec.map(|t| t.elapsed().as_secs_f64()).unwrap_or(1e-6);
    let timed_toks = gen.len().saturating_sub(gen_after_warmup);
    gen.truncate(max_new);
    (gen, ttft_s, dec_s, steps, timed_toks)
}

fn run_batch_ar1(eng: &mut Engine, prompts: &[Vec<i32>], max_new: usize, profile: bool) -> (usize, f64, f64) {
    let conc = prompts.len();
    eng.reset_caches().unwrap();
    let t_pf = Instant::now();
    let mut cur_toks = Vec::with_capacity(conc);
    let mut cur_pos = Vec::with_capacity(conc);
    let seq_ids: Vec<i32> = (0..conc as i32).collect();
    for (s, p) in prompts.iter().enumerate() {
        cur_toks.push(prefill_seq(eng, s as i32, p, false));
        cur_pos.push(p.len() as i32);
    }
    let ttft_s = t_pf.elapsed().as_secs_f64();

    let preds0 = eng.forward_main(&cur_toks, &cur_pos, &seq_ids, &cur_pos, false, false);
    cur_toks = preds0; for p in &mut cur_pos { *p += 1; }
    let t_dec = Instant::now();
    for step in 2..max_new {
        let preds = eng.forward_main(&cur_toks, &cur_pos, &seq_ids, &cur_pos, false, profile && step == 5);
        cur_toks = preds;
        for p in &mut cur_pos { *p += 1; }
    }
    let dec_s = t_dec.elapsed().as_secs_f64();
    (conc * max_new, ttft_s, dec_s)
}

fn run_batch_dspark(eng: &mut Engine, prompts: &[Vec<i32>], max_new: usize, draft_k: usize, profile: bool) -> (usize, f64, f64, usize, usize, Vec<Vec<i32>>) {
    let conc = prompts.len();
    eng.reset_caches().unwrap();
    let t_pf = Instant::now();
    let mut cur_toks = Vec::with_capacity(conc);
    let mut main_last_pos = Vec::with_capacity(conc);
    let seq_ids: Vec<i32> = (0..conc as i32).collect();
    let mut gens: Vec<Vec<i32>> = (0..conc).map(|_| Vec::with_capacity(max_new + 8)).collect();
    for (s, p) in prompts.iter().enumerate() {
        let first = prefill_seq(eng, s as i32, p, true);
        cur_toks.push(first);
        main_last_pos.push((p.len() as i32) - 1);
        gens[s].push(first);
    }
    let ttft_s = t_pf.elapsed().as_secs_f64();

    let mut steps = 0usize;
    let mut t_dec: Option<Instant> = None;
    let mut total_emitted = conc;
    let mut emitted_at_warmup = conc;
    while gens.iter().all(|g| g.len() < max_new) {
        let mut draft_all = eng.mtp_draft(&cur_toks, &main_last_pos, &seq_ids, draft_k);
        let blk = draft_k.min(draft_all[0].len() - 1);
        if lookup_n() > 0 {
            for s in 0..conc {
                let mut h = prompts[s].clone(); h.extend_from_slice(&gens[s]);
                lookup_override(&h, &mut draft_all[s][..blk + 1]);
            }
        }
        let mut flat_toks = Vec::with_capacity(conc * (blk + 1));
        let mut flat_pos = Vec::with_capacity(conc * (blk + 1));
        let mut flat_sids = Vec::with_capacity(conc * (blk + 1));
        for s in 0..conc {
            let p0 = main_last_pos[s] + 1;
            for j in 0..=blk {
                flat_toks.push(draft_all[s][j]);
                flat_pos.push(p0 + j as i32);
                flat_sids.push(s as i32);
            }
        }
        eng.snapshot_compressors();
        let verified = eng.forward_main(&flat_toks, &flat_pos, &flat_sids, &flat_pos, true, profile && (3..=5).contains(&steps));
        steps += 1;

        let mut keep_slots = Vec::new();
        let mut upd_pos = Vec::new();
        let mut upd_sids = Vec::new();
        let hidden_row_bytes = 3 * eng.cfg.dim * 2;
        let mut dst_slot = 0usize;
        for s in 0..conc {
            let base = s * (blk + 1);
            let p0 = main_last_pos[s] + 1;
            let mut acc_d = 0usize;
            for j in 0..blk {
                if verified[base + j] == draft_all[s][j + 1] {
                    acc_d += 1;
                    gens[s].push(draft_all[s][j + 1]); total_emitted += 1;
                } else {
                    gens[s].push(verified[base + j]); total_emitted += 1;
                    break;
                }
            }
            let n_valid = acc_d + 1;
            if acc_d == blk { gens[s].push(verified[base + blk]); total_emitted += 1; }
            for j in 0..n_valid {
                let src_slot = base + j;
                keep_slots.push(src_slot as i32);
                if dst_slot != src_slot {
                    unsafe {
                        let dst = (eng.d_main_hidden.ptr as *mut u8).add(dst_slot * hidden_row_bytes) as *mut std::ffi::c_void;
                        let src = (eng.d_main_hidden.ptr as *const u8).add(src_slot * hidden_row_bytes) as *const std::ffi::c_void;
                        ffi::v4_cuda_memcpy_d2d_async(dst, src, hidden_row_bytes, eng.stream);
                    }
                }
                upd_pos.push(p0 + j as i32);
                upd_sids.push(s as i32);
                dst_slot += 1;
            }
            main_last_pos[s] = p0 + (n_valid as i32) - 1;
            cur_toks[s] = *gens[s].last().unwrap();
        }
        if keep_slots.len() < flat_toks.len() {
            eng.rollback_compressors(&keep_slots, &upd_pos, &upd_sids);
        }
        eng.mtp_update_kv(&upd_pos, &upd_sids);
        if steps == 1 {
            t_dec = Some(Instant::now());
            emitted_at_warmup = total_emitted;
        }
    }
    let dec_s = t_dec.map(|t| t.elapsed().as_secs_f64()).unwrap_or(1e-6);
    let timed_toks = total_emitted.saturating_sub(emitted_at_warmup);
    (total_emitted, ttft_s, dec_s, steps, timed_toks, gens)
}

/// Greedy parity of a batch run against the vLLM oracle (first 64 tokens) and against a reference run.
fn batch_parity(gens: &[Vec<i32>], oracle: &[Vec<i32>], reference: Option<&Vec<Vec<i32>>>) -> String {
    let mut out = String::new();
    for (s, g) in gens.iter().enumerate() {
        let o = &oracle[s];
        let n = g.len().min(o.len());
        let om = (0..n).filter(|&j| g[j] == o[j]).count();
        let rm = match reference {
            Some(r) => {
                let rn = g.len().min(r[s].len());
                let first_diff = (0..rn).find(|&j| g[j] != r[s][j]);
                match first_diff { None => format!("ref=same{rn}"), Some(d) => format!("ref=DIFF@{d}") }
            }
            None => String::new(),
        };
        out.push_str(&format!(" s{s}:oracle={om}/{n} {rm}"));
    }
    out
}

fn main() {
    unsafe { v4_cuda_set_device(0); }
    let args: Vec<String> = env::args().collect();
    let model_dir = PathBuf::from(parse_arg(&args, "--model-dir", "/home/michaelstajer/models/ds-v4-flash-0731"));
    let rank: usize = parse_arg(&args, "--rank", "0").parse().unwrap();
    let peer_ip = parse_arg(&args, "--peer-ip", "172.30.30.10");
    let tcp_port: i32 = parse_arg(&args, "--port", "29622").parse().unwrap();
    let ib_dev = parse_arg(&args, "--ib-dev", "rocep1s0f0");
    let mode = parse_arg(&args, "--mode", "all");
    let oracle_path = parse_arg(&args, "--oracle", "/home/michaelstajer/spark-models/tp2-autoresearch/vllm-oracle.json");
    let max_new: usize = parse_arg(&args, "--max-new", "128").parse().unwrap();
    let default_max_seq = if mode == "serve" { "135168" } else { "8192" };
    let max_seq_len: usize = parse_arg(&args, "--max-seq-len", default_max_seq).parse().unwrap();
    let load_mtp = !has_flag(&args, "--no-mtp");
    let profile = has_flag(&args, "--profile");
    let with_long = has_flag(&args, "--with-long");

    let cfg = ModelConfig::load(&model_dir).expect("failed to load config.json");
    let weights = ModelWeights::load(&model_dir, &cfg, rank, load_mtp).expect("failed to load weights");
    let mut eng = Engine::new(cfg, weights, rank, &peer_ip, tcp_port, &ib_dev, 4, max_seq_len).expect("failed to init engine");

    if mode == "serve" {
        if rank == 1 {
            if let Err(e) = scheduler::run_rank1_worker(&eng) {
                eprintln!("[worker] fatal error: {e}");
                std::process::exit(1);
            }
            return;
        }
        let tok = Arc::new(tokenizer::Tokenizer::load(&model_dir).expect("failed to load tokenizer.json"));
        let eos_id = tok.eos_id;
        let http_host = parse_arg(&args, "--http-host", "0.0.0.0");
        let http_port: u16 = parse_arg(&args, "--http-port", "8000").parse().unwrap();
        let served_model = parse_arg(&args, "--served-model-name", "deepseek-v4-flash");
        let api_key = {
            let cli_key = parse_arg(&args, "--api-key", "");
            if !cli_key.is_empty() { cli_key } else { env::var("DSV4_API_KEY").unwrap_or_default() }
        };
        let default_thinking = !has_flag(&args, "--no-default-thinking");

        let sched_handle = scheduler::SchedulerHandle::new(max_seq_len);
        let server_cfg = server::ServerConfig {
            host: http_host,
            port: http_port,
            served_model,
            api_key,
            default_thinking,
        };
        let app_state = server::AppState::new(server_cfg, tok, sched_handle.clone());

        // Spawn HTTP server in background thread while Rank 0 main thread owns CUDA Engine!
        thread::spawn(move || {
            if let Err(e) = server::run_http_server(app_state) {
                eprintln!("[server] fatal error: {e}");
                std::process::exit(1);
            }
        });

        scheduler::run_rank0_scheduler(&eng, sched_handle, eos_id);
        return;
    }

    let oracle_txt = fs::read_to_string(&oracle_path).expect("failed to read oracle json");
    let oracle_json = parse_json(&oracle_txt).expect("bad oracle json");
    let items = oracle_json.as_arr().expect("oracle must be array");
    let mut prompts: Vec<Vec<i32>> = Vec::new();
    let mut expected: Vec<Vec<i32>> = Vec::new();
    for it in items {
        let p: Vec<i32> = it.get("prompt_ids").unwrap().as_arr().unwrap().iter().map(|v| v.as_i64().unwrap() as i32).collect();
        let c: Vec<i32> = it.get("completion_ids").unwrap().as_arr().unwrap().iter().map(|v| v.as_i64().unwrap() as i32).collect();
        prompts.push(p);
        expected.push(c);
    }

    if mode == "oracle" || mode == "all" {
        for i in 0..prompts.len() {
            let (gen, ttft, dec_s) = run_ar1_generate(&mut eng, &prompts[i], 64, profile && i == 0);
            let mut exact = 0usize;
            let mut prefix_match = 0usize;
            let mut broken = false;
            let cmp_n = gen.len().min(expected[i].len());
            for j in 0..cmp_n {
                if gen[j] == expected[i][j] {
                    exact += 1;
                    if !broken { prefix_match += 1; }
                } else {
                    broken = true;
                }
            }
            if rank == 0 {
                let tok_s = (gen.len().saturating_sub(2)) as f64 / dec_s;
                println!(
                    "[ORACLE-AR1 p={i}] exact={exact}/{cmp_n} prefix_match={prefix_match} ttft={ttft:.3}s decode={tok_s:.2} tok/s | gen[..8]={:?} exp[..8]={:?}",
                    &gen[..8.min(gen.len())], &expected[i][..8.min(expected[i].len())]
                );
            }
        }
    }

    if mode == "bench-ar1" || mode == "all" {
        let (gen, ttft, dec_s) = run_ar1_generate(&mut eng, &prompts[2], max_new, profile);
        if rank == 0 {
            let tok_s = (gen.len().saturating_sub(2)) as f64 / dec_s;
            println!("[BENCH-AR1 C=1] gen={} ttft={ttft:.3}s decode_s={dec_s:.3}s decode_tok_s={tok_s:.2}", gen.len());
        }
    }

    if load_mtp && (mode == "bench-dspark" || mode == "all") {
        for pi in [0usize, 1, 2] {
            let (gen, ttft, dec_s, steps, timed_toks) = run_dspark_generate(&mut eng, &prompts[pi], max_new, profile && pi == 2, pi == 0);
            let mut exact = 0usize;
            let cmp_n = gen.len().min(expected[pi].len());
            for j in 0..cmp_n {
                if gen[j] == expected[pi][j] { exact += 1; }
            }
            if rank == 0 {
                let tok_s = timed_toks as f64 / dec_s;
                let mean_acc = (gen.len() - 1) as f64 / (steps.max(1) as f64);
                let mut hsh: u64 = 0xcbf29ce484222325;
                for &x in &gen { hsh = (hsh ^ (x as u32 as u64)).wrapping_mul(0x100000001b3); }
                println!(
                    "[BENCH-DSPARK5 C=1 p={pi}] hash={hsh:016x} gen={} steps={steps} mean_acc={mean_acc:.3} oracle_match={exact}/{cmp_n} ttft={ttft:.3}s decode_s={dec_s:.3}s decode_tok_s={tok_s:.2}",
                    gen.len()
                );
            }
        }
        let max_k = eng.cfg.dspark_block_size;
        let b2 = vec![prompts[0].clone(), prompts[1].clone()];
        let o2 = vec![expected[0].clone(), expected[1].clone()];
        let b4 = vec![prompts[0].clone(), prompts[1].clone(), prompts[2].clone(), prompts[1].clone()];
        let o4 = vec![expected[0].clone(), expected[1].clone(), expected[2].clone(), expected[1].clone()];
        for (conc, batch, orc) in [(2usize, &b2, &o2), (4usize, &b4, &o4)] {
            let auto_k = config::draft_k_for_batch(conc, max_k);
            let mut ks: Vec<usize> = vec![max_k];
            if std::env::var("DSV4_BENCH_K5_ONLY").is_err() { for k in (1..max_k).rev() { ks.push(k); } }
            let mut reference: Option<Vec<Vec<i32>>> = None;
            for k in ks {
                // Repeat each config twice; report both so noise is visible.
                for rep in 0..2 {
                    let (t, tt, d, s, tt_toks, gens) = run_batch_dspark(&mut eng, batch, max_new, k, false);
                    let par = batch_parity(&gens, orc, reference.as_ref());
                    if rank == 0 {
                        let tag = if k == auto_k { " auto" } else { "" };
                        let mut hsh: u64 = 0xcbf29ce484222325;
                        for g in &gens { for &x in g { hsh = (hsh ^ (x as u32 as u64)).wrapping_mul(0x100000001b3); } }
                        println!("[BENCH-DSPARK5 C={conc} k={k}{tag} r={rep}] hash={hsh:016x} total={t} steps={s} mean_acc={:.3} agg_decode={:.2} agg_e2e={:.2} |{par}",
                            (t - conc) as f64 / (conc * s) as f64, tt_toks as f64 / d, t as f64 / (tt + d));
                    }
                    if reference.is_none() { reference = Some(gens); }
                }
            }
        }
    }

    if load_mtp && mode == "profile" {
        // H2: per-stage step breakdown at C=1, C=2, C=4 for several draft lengths (3 profiled steps each).
        let sets: Vec<(usize, Vec<Vec<i32>>)> = vec![
            (1, vec![prompts[2].clone()]),
            (2, vec![prompts[0].clone(), prompts[1].clone()]),
            (4, vec![prompts[0].clone(), prompts[1].clone(), prompts[2].clone(), prompts[1].clone()]),
        ];
        for (conc, batch) in &sets {
            for k in [5usize, 4, 3, 2] {
                if rank == 0 { eprintln!("[profile-set] C={conc} k={k} rows={}", conc * (k + 1)); }
                let _ = run_batch_dspark(&mut eng, batch, 48, k, true);
            }
        }
    }

    if mode == "bench-c4" || mode == "all" {
        let mut batch4 = vec![prompts[0].clone(), prompts[1].clone(), prompts[2].clone(), prompts[2].clone()];
        let (tot, ttft, dec_s) = run_batch_ar1(&mut eng, &batch4, max_new, profile);
        if rank == 0 {
            let agg_dec = (tot - 8) as f64 / dec_s;
            let agg_e2e = tot as f64 / (ttft + dec_s);
            println!("[BENCH-AR1 C=4] total_toks={tot} ttft={ttft:.3}s decode_s={dec_s:.3}s agg_decode_tok_s={agg_dec:.2} agg_e2e_tok_s={agg_e2e:.2}");
        }
        batch4.truncate(2);
        let (tot2, ttft2, dec_s2) = run_batch_ar1(&mut eng, &batch4, max_new, false);
        if rank == 0 {
            let agg_dec = (tot2 - 4) as f64 / dec_s2;
            let agg_e2e = tot2 as f64 / (ttft2 + dec_s2);
            println!("[BENCH-AR1 C=2] total_toks={tot2} ttft={ttft2:.3}s decode_s={dec_s2:.3}s agg_decode_tok_s={agg_dec:.2} agg_e2e_tok_s={agg_e2e:.2}");
        }
    }

    if load_mtp && (mode == "long" || with_long) {
        let mut long_p = Vec::with_capacity(7400);
        while long_p.len() < 7400 {
            long_p.extend_from_slice(&prompts[2]);
        }
        long_p.truncate(7400);
        let (gen, ttft, dec_s, steps, timed_toks) = run_dspark_generate(&mut eng, &long_p, max_new, false, false);
        if rank == 0 {
            let tok_s = timed_toks as f64 / dec_s;
            let mean_acc = (gen.len() - 1) as f64 / (steps.max(1) as f64);
            println!("[BENCH-LONG 7.4K DSPARK5 C=1] gen={} steps={steps} mean_acc={mean_acc:.3} ttft={ttft:.3}s decode_s={dec_s:.3}s decode_tok_s={tok_s:.2}", gen.len());
        }
    }

    unsafe { roce_barrier(eng.roce) };
}
