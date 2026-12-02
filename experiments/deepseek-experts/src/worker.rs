//! Bounded SSH correctness transport. Replace with a persistent collective for performance.
use crate::{floats, moe};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::{
    io::Write,
    process::{Command, Stdio},
};
pub fn run(v: &Value, rows: usize, n: usize) -> Result<Value> {
    ensure!(n <= 512 && n % 128 == 0, "worker width bounds");
    let host = v["worker"]["host"]
        .as_str()
        .ok_or_else(|| anyhow::anyhow!("worker host required"))?;
    let binary = v["worker"]["binary"]
        .as_str()
        .ok_or_else(|| anyhow::anyhow!("worker binary required"))?;
    ensure!(
        !host.is_empty()
            && host.len() <= 255
            && !host.starts_with('-')
            && host
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || "._-@".contains(c)),
        "invalid worker host"
    );
    ensure!(
        binary.starts_with('/')
            && binary.len() <= 512
            && !binary.contains("..")
            && binary
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || "/_.-".contains(c)),
        "invalid worker binary path"
    );
    ensure!(
        v.get("rank_start").is_none() && v.get("rank_end").is_none(),
        "nested rank ownership unsupported"
    );
    let bank = v["experts"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("expert bank required"))?;
    ensure!(
        !bank.is_empty() && bank.len() <= 8,
        "worker expert bank bounds"
    );
    let mut local = v.clone();
    local.as_object_mut().unwrap().remove("worker");
    local["rank_start"] = json!(0);
    local["rank_end"] = json!(128);
    local["include_shared"] = json!(true);
    let mut remote = local.clone();
    remote["mode"] = json!(4);
    remote["rows"] = json!(rows);
    remote["n"] = json!(n);
    remote["rank_start"] = json!(128);
    remote["rank_end"] = json!(256);
    remote["include_shared"] = json!(false);
    remote.as_object_mut().unwrap().remove("shared");
    local["experts"] = json!(
        bank.iter()
            .filter(|e| e["id"].as_u64().is_some_and(|id| id < 128))
            .collect::<Vec<_>>()
    );
    remote["experts"] = json!(
        bank.iter()
            .filter(|e| e["id"].as_u64().is_some_and(|id| id >= 128 && id < 256))
            .collect::<Vec<_>>()
    );
    let wire = serde_json::to_vec(&remote)?;
    ensure!(wire.len() < 2 * 1024 * 1024, "worker request exceeds2MiB");
    // Both GPU ranks run independently; the outer controller owns the session lock and health guard.
    let mut child = Command::new("ssh")
        .args([
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=3",
            "-o",
            "ServerAliveInterval=2",
            "-o",
            "ServerAliveCountMax=2",
            "--",
            host,
            "systemd-run",
            "--user",
            "--quiet",
            "--wait",
            "--pipe",
            "--collect",
            "--unit=spark-moe-rank-fixture",
            "-p",
            "CPUQuota=100%",
            "-p",
            "MemoryMax=4G",
            "-p",
            "MemorySwapMax=0",
            "-p",
            "TasksMax=128",
            "-p",
            "RuntimeMaxSec=10",
            "-p",
            "TimeoutStopSec=2",
            "-p",
            "KillMode=control-group",
            "env",
            "LD_LIBRARY_PATH=/usr/local/cuda/lib64",
            binary,
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let sent = (|| -> Result<()> {
        let mut input = child.stdin.take().unwrap();
        input.write_all(&wire)?;
        input.write_all(b"\n")?;
        Ok(())
    })();
    if let Err(e) = sent {
        let _ = child.kill();
        let _ = child.wait();
        return Err(e);
    }
    let left = moe::run(&local, rows, n);
    let answer = child.wait_with_output()?;
    ensure!(
        answer.status.success(),
        "remote rank failed: {}",
        String::from_utf8_lossy(&answer.stderr)
    );
    ensure!(
        answer.stdout.len() < 512 * 1024,
        "worker response too large"
    );
    let right: Value = serde_json::from_slice(&answer.stdout)?;
    let left = left?;
    let mut parts = floats(&left["routed"], rows * n)?;
    parts.extend(floats(&right["routed"], rows * n)?);
    let shared = floats(&left["shared"], rows * n)?;
    let combined = moe::reduce(
        &json!({"ranks":2,"partials":parts,"shared":shared}),
        rows,
        n,
    )?;
    Ok(
        json!({"routed":combined["routed"],"output":combined["output"],"shared":shared,"two_host_expert_parallel":true,"transport":"bounded SSH stdio","full_model":false}),
    )
}
