//! Persistent whole-layer stages over a bounded SSH stdio transport.
//! This is a trained correctness transport, not NCCL or a serving scheduler.
use crate::{attention, checkpoint::Catalog, generation};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    io::{BufRead, BufReader, Read, Write},
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
};
#[derive(Serialize, Deserialize)]
pub struct Request {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<Vec<u64>>,
    #[serde(default)]
    pub sequence: u64,
    pub position: usize,
    pub token: u64,
    pub hidden: Vec<f32>,
    pub head: bool,
}
#[derive(Serialize, Deserialize)]
pub struct Response {
    #[serde(default, skip_serializing_if = "is_zero")]
    pub sequence: u64,
    pub hidden: Vec<f32>,
    pub logits: Option<Vec<f32>>,
    pub layer_start: usize,
    pub layer_end: usize,
    pub position: usize,
}
fn is_zero(n: &u64) -> bool {
    *n == 0
}
pub struct Stage {
    rows: usize,
    sequence: u64,
    start: usize,
    end: usize,
    states: Vec<attention::State>,
}
impl Stage {
    pub fn new(start: usize, end: usize) -> Result<Self> {
        Self::new_batch(start, end, 1)
    }
    pub fn new_batch(start: usize, end: usize, rows: usize) -> Result<Self> {
        ensure!((1..=8).contains(&rows), "batch rows1..8");
        ensure!(start < end && end <= 43, "invalid layer partition");
        let states = (start..end)
            .map(|l| attention::State::new(rows, crate::model::ratio(l) as usize))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            rows,
            sequence: 0,
            start,
            end,
            states,
        })
    }
    pub fn reset(&mut self, sequence: u64) -> Result<()> {
        self.reset_batch(sequence, 1)
    }
    pub fn reset_batch(&mut self, sequence: u64, rows: usize) -> Result<()> {
        ensure!(
            self.sequence.checked_add(1) == Some(sequence),
            "reset sequence must advance exactly once"
        );
        let fresh = Self::new_batch(self.start, self.end, rows)?;
        self.states = fresh.states;
        self.rows = rows;
        self.sequence = sequence;
        Ok(())
    }
    pub fn run(&mut self, c: &Catalog, req: Request) -> Result<Response> {
        ensure!(req.sequence == self.sequence, "pipeline sequence mismatch");
        let tokens = req.tokens.unwrap_or_else(|| vec![req.token]);
        ensure!(
            tokens.len() == self.rows
                && tokens.iter().all(|t| *t < 129280)
                && tokens[0] == req.token,
            "pipeline token batch shape"
        );
        ensure!(
            req.token < 129280
                && req.hidden.len() == self.rows * 16384
                && req.hidden.iter().all(|v| v.is_finite()),
            "invalid pipeline state"
        );
        ensure!(
            self.states.iter().all(|s| s.position == req.position),
            "out-of-order pipeline step"
        );
        ensure!(
            !req.head || self.end == 43,
            "only final rank owns output head"
        );
        let mut x = req.hidden;
        for (l, state) in (self.start..self.end).zip(self.states.iter_mut()) {
            x = generation::block_batch(c, l, &tokens, &x, state)?;
            eprintln!(
                "trained pipeline position{} layer{l} complete",
                req.position
            );
        }
        let logits = if req.head {
            Some(generation::head_batch(c, &x, self.rows)?)
        } else {
            None
        };
        Ok(Response {
            sequence: self.sequence,
            hidden: x,
            logits,
            layer_start: self.start,
            layer_end: self.end,
            position: req.position,
        })
    }
}
fn safe_path(s: &str) -> bool {
    !s.is_empty()
        && s.starts_with('/')
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"/._-".contains(&c))
}
/// Frame budgets scale with validated batch rows; resets keep their separate1KiB cap.
pub fn frame_budgets(rows: usize) -> Result<(u64, u64)> {
    ensure!((1..=8).contains(&rows), "frame batch rows1..8");
    Ok(((rows * 1024 * 1024) as u64, (rows * 8 * 1024 * 1024) as u64))
}
pub struct Peer {
    child: Child,
    input: Option<ChildStdin>,
    output: BufReader<ChildStdout>,
    start: usize,
    end: usize,
}
impl Peer {
    pub fn start(
        host: &str,
        binary: &str,
        root: &str,
        start: usize,
        end: usize,
        resident: bool,
    ) -> Result<Self> {
        Self::start_bounded(host, binary, root, start, end, resident, 240)
    }
    fn start_bounded(
        host: &str,
        binary: &str,
        root: &str,
        start: usize,
        end: usize,
        resident: bool,
        seconds: u32,
    ) -> Result<Self> {
        ensure!(
            (30..=1800).contains(&seconds),
            "worker lifetime cap30..1800"
        );
        ensure!(
            !host.starts_with('-')
                && !host.is_empty()
                && host
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || b".-:".contains(&c)),
            "invalid worker hostname"
        );
        ensure!(
            safe_path(binary) && safe_path(root),
            "worker paths must be absolute, with simple components"
        );
        ensure!(start < end && end <= 43, "invalid worker partition");
        // Remote timeout survives coordinator/SSH loss. No service outside this experiment is touched.
        let command = if resident { "resident-stage" } else { "stage" };
        let memory = if resident { "96G" } else { "6G" };
        let remote = format!(
            "exec systemd-run --user --quiet --wait --pipe --collect --unit=spark-v4-linked-{}-{start}-{end} -p RuntimeMaxSec={seconds} -p TimeoutStopSec=3 -p KillMode=control-group -p CPUQuota=200% -p MemoryMax={memory} -p TasksMax=128 env LD_LIBRARY_PATH=/usr/local/cuda/lib64 timeout --kill-after=3s {timeout}s {binary} {command} {root} {start} {end}",
            std::process::id(),
            timeout = seconds - 5
        );
        let mut child = Command::new("ssh")
            .args([
                "-T",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=5",
                "-o",
                "ServerAliveInterval=5",
                "-o",
                "ServerAliveCountMax=2",
                host,
                &remote,
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()?;
        let input = child.stdin.take().context("worker stdin missing")?;
        let output = BufReader::new(child.stdout.take().context("worker stdout missing")?);
        Ok(Self {
            child,
            input: Some(input),
            output,
            start,
            end,
        })
    }
    pub fn run(&mut self, req: &Request) -> Result<Response> {
        let line = serde_json::to_vec(req)?;
        let rows = req.tokens.as_ref().map_or(1, Vec::len);
        let (input_cap, output_cap) = frame_budgets(rows)?;
        ensure!(
            line.len() as u64 <= input_cap,
            "pipeline request exceeds batch budget"
        );
        let input = self.input.as_mut().context("worker closed")?;
        input.write_all(&line)?;
        input.write_all(b"\n")?;
        input.flush()?;
        let mut line = String::new();
        Read::by_ref(&mut self.output)
            .take(output_cap + 1)
            .read_line(&mut line)?;
        ensure!(
            !line.is_empty() && (line.len() as u64) <= output_cap && line.ends_with('\n'),
            "worker response missing/oversized/truncated"
        );
        let out: Response = serde_json::from_str(&line)?;
        ensure!(
            out.sequence == req.sequence
                && out.layer_start == self.start
                && out.layer_end == self.end
                && out.position == req.position
                && out.hidden.len() == req.tokens.as_ref().map_or(1, Vec::len) * 16384
                && out.hidden.iter().all(|x| x.is_finite()),
            "worker response identity/shape mismatch"
        );
        ensure!(
            out.logits.is_some() == req.head,
            "worker head response mismatch"
        );
        if let Some(logits) = &out.logits {
            ensure!(
                logits.len() == req.tokens.as_ref().map_or(1, Vec::len) * 129280
                    && logits.iter().all(|x| x.is_finite()),
                "invalid worker logits"
            );
        }
        Ok(out)
    }
    pub fn reset(&mut self, sequence: u64) -> Result<()> {
        self.reset_rows(sequence, 1)
    }
    pub fn reset_rows(&mut self, sequence: u64, rows: usize) -> Result<()> {
        ensure!((1..=8).contains(&rows), "peer batch rows1..8");
        let input = self.input.as_mut().context("worker closed")?;
        let frame = if rows == 1 {
            serde_json::json!({"reset_sequence":sequence})
        } else {
            serde_json::json!({"reset_sequence":sequence,"rows":rows})
        };
        writeln!(input, "{frame}")?;
        input.flush()?;
        let mut line = String::new();
        Read::by_ref(&mut self.output)
            .take(1025)
            .read_line(&mut line)?;
        ensure!(
            line.len() <= 1024 && line.ends_with('\n'),
            "reset acknowledgement framing"
        );
        let value: serde_json::Value = serde_json::from_str(&line)?;
        ensure!(
            value == serde_json::json!({"reset_sequence":sequence}),
            "reset acknowledgement mismatch"
        );
        Ok(())
    }
    pub fn finish(&mut self) -> Result<()> {
        self.input.take();
        ensure!(self.child.wait()?.success(), "worker exit failure");
        Ok(())
    }
}
impl Drop for Peer {
    fn drop(&mut self) {
        self.input.take();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
pub fn generate(
    c: &mut Catalog,
    prompt: &[u64],
    steps: usize,
    host: &str,
    binary: &str,
    root: &str,
    resident: bool,
) -> Result<generation::Generation> {
    ensure!(
        (1..=8).contains(&prompt.len())
            && (1..=4).contains(&steps)
            && prompt.iter().all(|t| *t < 129280),
        "pipeline proof accepts1..8 prompt tokens/1..4 outputs"
    );
    let mut local = Stage::new(0, 22)?;
    let mut peer = Peer::start(host, binary, root, 22, 43, resident)?;
    if resident {
        let started = std::time::Instant::now();
        let (tensors, bytes) =
            c.pin_stage(0, 22, 90 * 1024 * 1024 * 1024, 8 * 1024 * 1024 * 1024)?;
        eprintln!(
            "resident preload complete tensors={tensors} bytes={bytes} seconds={}",
            started.elapsed().as_secs_f64()
        );
    }
    let mut tokens = Vec::new();
    let mut trace = Vec::new();
    let mut token = prompt[0];
    for position in 0..prompt.len() + steps - 1 {
        if position < prompt.len() {
            token = prompt[position];
        }
        let local = local.run(
            c,
            Request {
                tokens: None,
                sequence: 0,
                position,
                token,
                hidden: generation::embedding(c, token)?,
                head: false,
            },
        )?;
        let out = peer.run(&Request {
            tokens: None,
            sequence: 0,
            position,
            token,
            hidden: local.hidden,
            head: position + 1 >= prompt.len(),
        })?;
        if let Some(logits) = out.logits {
            let best = (0..logits.len())
                .max_by(|a, b| logits[*a].total_cmp(&logits[*b]).then_with(|| b.cmp(a)))
                .unwrap();
            token = best as u64;
            tokens.push(token);
            trace.push(logits);
            if token == 1 {
                break;
            }
        }
    }
    peer.finish()?;
    Ok(generation::Generation {
        tokens,
        logits: trace,
        trained_backbone_layers: 43,
        disk_streamed_weights: !resident,
        full_model_serving: false,
        context_limit: 512,
    })
}

/// One resident model and two persistent stages, with independent sequence caches.
pub struct Session<'a> {
    catalog: &'a Catalog,
    local: Stage,
    peer: Peer,
    sequence: u64,
    weight_bytes: u64,
}
impl<'a> Session<'a> {
    pub fn start(c: &'a mut Catalog, host: &str, binary: &str, root: &str) -> Result<Self> {
        Self::start_bounded(c, host, binary, root, 240)
    }
    pub fn start_serving(c: &'a mut Catalog, host: &str, binary: &str, root: &str) -> Result<Self> {
        Self::start_bounded(c, host, binary, root, 1800)
    }
    fn start_bounded(
        c: &'a mut Catalog,
        host: &str,
        binary: &str,
        root: &str,
        seconds: u32,
    ) -> Result<Self> {
        let peer = Peer::start_bounded(host, binary, root, 22, 43, true, seconds)?;
        let started = std::time::Instant::now();
        let (count, bytes) = c.pin_stage(0, 22, 90 * 1024 * 1024 * 1024, 8 * 1024 * 1024 * 1024)?;
        eprintln!(
            "resident session local weights={bytes} tensors={count} seconds={}",
            started.elapsed().as_secs_f64()
        );
        Ok(Self {
            catalog: c,
            local: Stage::new(0, 22)?,
            peer,
            sequence: 0,
            weight_bytes: bytes,
        })
    }
    pub fn generate(&mut self, prompt: &[u64], steps: usize) -> Result<serde_json::Value> {
        ensure!(
            (1..=8).contains(&prompt.len())
                && (1..=4).contains(&steps)
                && prompt.iter().all(|t| *t < 129280),
            "resident session accepts1..8 prompt tokens/1..4 outputs"
        );
        let sequence = self.sequence.checked_add(1).context("sequence overflow")?;
        self.peer.reset(sequence)?;
        self.local.reset(sequence)?;
        self.sequence = sequence;
        let started = std::time::Instant::now();
        let mut first = None;
        let mut last = None;
        let mut intervals = Vec::new();
        let mut tokens = Vec::new();
        let mut trace = Vec::new();
        let mut token = prompt[0];
        for position in 0..prompt.len() + steps - 1 {
            if position < prompt.len() {
                token = prompt[position];
            }
            let local = self.local.run(
                self.catalog,
                Request {
                    tokens: None,
                    sequence,
                    position,
                    token,
                    hidden: generation::embedding(self.catalog, token)?,
                    head: false,
                },
            )?;
            let out = self.peer.run(&Request {
                tokens: None,
                sequence,
                position,
                token,
                hidden: local.hidden,
                head: position + 1 >= prompt.len(),
            })?;
            if let Some(logits) = out.logits {
                let now = started.elapsed().as_secs_f64();
                if first.is_none() {
                    first = Some(now);
                }
                if let Some(before) = last {
                    intervals.push(now - before);
                }
                last = Some(now);
                token = (0..logits.len())
                    .max_by(|a, b| logits[*a].total_cmp(&logits[*b]).then_with(|| b.cmp(a)))
                    .unwrap() as u64;
                tokens.push(token);
                trace.push(logits);
                if token == 1 {
                    break;
                }
            }
        }
        let out = generation::Generation {
            tokens,
            logits: trace,
            trained_backbone_layers: 43,
            disk_streamed_weights: false,
            full_model_serving: false,
            context_limit: 512,
        };
        Ok(
            serde_json::json!({"sequence":sequence,"generation":out,"prefill_to_first_token_seconds":first,"decode_intervals_seconds":intervals,"elapsed_seconds":started.elapsed().as_secs_f64(),"local_resident_weight_bytes":self.weight_bytes,"http_serving":false}),
        )
    }
    pub fn ready(&mut self) -> Result<()> {
        let sequence = self.sequence.checked_add(1).context("sequence overflow")?;
        self.peer.reset(sequence)?;
        self.local.reset(sequence)?;
        self.sequence = sequence;
        Ok(())
    }
    pub fn generate_batch(
        &mut self,
        prompts: &[Vec<u64>],
        steps: usize,
    ) -> Result<serde_json::Value> {
        self.generate_batch_observed(prompts, steps, true, |_| true)
    }
    /// Emit each cumulative token row. False cancels after the current model step.
    pub fn generate_batch_observed(
        &mut self,
        prompts: &[Vec<u64>],
        steps: usize,
        keep_logits: bool,
        mut emit: impl FnMut(&[Vec<u64>]) -> bool,
    ) -> Result<serde_json::Value> {
        let rows = prompts.len();
        ensure!(
            (1..=8).contains(&rows) && (1..=128).contains(&steps),
            "batch request shape"
        );
        let length = prompts[0].len();
        ensure!(
            (1..=384).contains(&length)
                && length + steps <= 512
                && prompts
                    .iter()
                    .all(|p| p.len() == length && p.iter().all(|t| *t < 129280)),
            "equal-length prompts1..384; prompt plus output limit512 required"
        );
        let sequence = self.sequence.checked_add(1).context("sequence overflow")?;
        self.peer.reset_rows(sequence, rows)?;
        self.local.reset_batch(sequence, rows)?;
        self.sequence = sequence;
        let started = std::time::Instant::now();
        let mut first = None;
        let mut last = None;
        let mut intervals = Vec::new();
        let mut tokens = vec![Vec::<u64>::new(); rows];
        let mut finished = vec![false; rows];
        let mut trace = Vec::new();
        let mut current = vec![0; rows];
        for position in 0..length + steps - 1 {
            if position < length {
                for r in 0..rows {
                    current[r] = prompts[r][position];
                }
            }
            let hidden = current
                .iter()
                .map(|t| generation::embedding(self.catalog, *t))
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .flatten()
                .collect();
            let local = self.local.run(
                self.catalog,
                Request {
                    tokens: Some(current.clone()),
                    sequence,
                    position,
                    token: current[0],
                    hidden,
                    head: false,
                },
            )?;
            let out = self.peer.run(&Request {
                tokens: Some(current.clone()),
                sequence,
                position,
                token: current[0],
                hidden: local.hidden,
                head: position + 1 >= length,
            })?;
            if let Some(logits) = out.logits {
                let now = started.elapsed().as_secs_f64();
                if first.is_none() {
                    first = Some(now);
                }
                if let Some(before) = last {
                    intervals.push(now - before);
                }
                last = Some(now);
                let logits = logits
                    .chunks_exact(129280)
                    .map(|v| v.to_vec())
                    .collect::<Vec<_>>();
                for r in 0..rows {
                    current[r] = (0..129280)
                        .max_by(|a, b| {
                            logits[r][*a]
                                .total_cmp(&logits[r][*b])
                                .then_with(|| b.cmp(a))
                        })
                        .unwrap() as u64;
                    if !finished[r] {
                        tokens[r].push(current[r]);
                        finished[r] = current[r] == 1;
                    }
                }
                if keep_logits {
                    trace.push(logits);
                }
                if !emit(&tokens) {
                    break;
                }
                if finished.iter().all(|v| *v) {
                    break;
                }
            }
        }
        Ok(
            serde_json::json!({"sequence":sequence,"tokens":tokens,"logits":trace,"rows":rows,"trained_layers":43,"prefill_to_first_token_seconds":first,"decode_intervals_seconds":intervals,"elapsed_seconds":started.elapsed().as_secs_f64(),"resident_weights":true,"http_serving":false}),
        )
    }
    pub fn finish(&mut self) -> Result<()> {
        self.peer.finish()
    }
}
