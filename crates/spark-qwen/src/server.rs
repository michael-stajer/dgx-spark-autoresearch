//! Local benchmark adapter, separate from the production gateway.
//! Static batches only. Streaming, tools and Responses remain unsupported.
use crate::engine::{Engine, MODEL};
use anyhow::Result;
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Message {
    role: String,
    content: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    model: String,
    messages: Vec<Message>,
    max_tokens: usize,
    #[serde(default)]
    temperature: f32,
    #[serde(default)]
    stream: bool,
}
struct Job {
    text: String,
    max: usize,
    reply: tokio::sync::oneshot::Sender<std::result::Result<Value, String>>,
    _permit: tokio::sync::OwnedSemaphorePermit,
}
#[derive(Clone)]
struct App {
    queue: mpsc::SyncSender<Job>,
    slots: Arc<tokio::sync::Semaphore>,
}
fn fail(code: StatusCode, msg: impl ToString) -> Response {
    (code, Json(json!({"error":{"message":msg.to_string()}}))).into_response()
}
async fn chat(State(app): State<App>, Json(req): Json<Request>) -> Response {
    if req.model != MODEL
        || req.messages.len() != 1
        || req.messages[0].role != "user"
        || req.messages[0].content.contains("<|")
        || req.temperature != 0.
        || req.stream
        || !(1..=128).contains(&req.max_tokens)
    {
        return fail(
            StatusCode::BAD_REQUEST,
            "Benchmark endpoint: one user message, Qwen/Qwen3-0.6B, temperature 0, no stream, 1..128 output tokens",
        );
    }
    let permit = match app.slots.clone().try_acquire_owned() {
        Ok(p) => p,
        Err(_) => {
            return fail(
                StatusCode::TOO_MANY_REQUESTS,
                "Eight-request capacity reached",
            );
        }
    };
    let (reply, rx) = tokio::sync::oneshot::channel();
    let job = Job {
        text: req.messages[0].content.clone(),
        max: req.max_tokens,
        reply,
        _permit: permit,
    };
    if app.queue.try_send(job).is_err() {
        return fail(StatusCode::SERVICE_UNAVAILABLE, "Worker unavailable");
    }
    match rx.await {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => fail(StatusCode::BAD_REQUEST, e),
        Err(e) => fail(StatusCode::SERVICE_UNAVAILABLE, e),
    }
}
fn worker(mut engine: Engine, rx: mpsc::Receiver<Job>, active: Arc<AtomicUsize>) {
    while let Ok(first) = rx.recv() {
        let mut jobs = vec![first];
        let end = Instant::now() + Duration::from_millis(5);
        while jobs.len() < 8 {
            match rx.recv_timeout(end.saturating_duration_since(Instant::now())) {
                Ok(j) => jobs.push(j),
                Err(_) => break,
            }
        }
        // Tokenization is CPU work. Keep it off the async HTTP reactor so all
        // simultaneous arrivals reach the collector before inference starts.
        // Validate each row independently so one bad prompt cannot fail its peers.
        jobs = jobs
            .into_iter()
            .filter_map(|j| {
                if j.reply.is_closed() {
                    return None;
                }
                match engine.tokenize(&j.text) {
                    Ok(ids) if ids.len() <= 512 && ids.len() + j.max <= crate::engine::CAP => {
                        Some(j)
                    }
                    _ => {
                        let _ = j
                            .reply
                            .send(Err("Prompt exceeds 512-token serving limit".into()));
                        None
                    }
                }
            })
            .collect();
        active.store(jobs.len(), Ordering::Relaxed);
        // Independent token limits are grouped explicitly. Each subgroup gets fresh KV state.
        while !jobs.is_empty() {
            let max = jobs[0].max;
            let (group, rest): (Vec<_>, Vec<_>) = jobs.into_iter().partition(|j| j.max == max);
            jobs = rest;
            let texts = group.iter().map(|j| j.text.clone()).collect::<Vec<_>>();
            match engine.generate(&texts, max, false) {
                Ok(v) => {
                    for (j, row) in group.into_iter().zip(v["output"].as_array().unwrap()) {
                        let reply = json!({"id":format!("spark-{}",std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()),"object":"chat.completion","model":MODEL,
                        "choices":[{"index":0,"message":{"role":"assistant","content":row["text"]},"finish_reason":row["finish_reason"]}],
                        "usage":{"prompt_tokens":row["prompt_tokens"],"completion_tokens":row["completion_tokens"],"total_tokens":row["prompt_tokens"].as_u64().unwrap()+row["completion_tokens"].as_u64().unwrap()},
                        "spark":{"backend":"native-cuda-f16","batch_size":texts.len(),"ttft_seconds":row["ttft_seconds"],"elapsed_seconds":v["seconds"]}});
                        let _ = j.reply.send(Ok(reply));
                    }
                }
                Err(e) => {
                    for j in group {
                        let _ = j.reply.send(Err(e.to_string()));
                    }
                }
            }
        }
        active.store(0, Ordering::Relaxed);
    }
}
pub async fn serve(engine: Engine) -> Result<()> {
    // Bind first so an occupied endpoint cannot leave an orphan inference worker.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:18082").await?;
    let (queue, rx) = mpsc::sync_channel(8);
    let active = Arc::new(AtomicUsize::new(0));
    let slots = Arc::new(tokio::sync::Semaphore::new(8));
    let ac = active.clone();
    std::thread::Builder::new()
        .name("spark-cuda".into())
        .spawn(move || worker(engine, rx, ac))?;
    let health = active.clone();
    let capacity = slots.clone();
    let app=Router::new().route("/health",get(move||{let h=health.clone();let c=capacity.clone();async move{Json(json!({"status":"ok","backend":"native-cuda-f16","experimental":true,"active_requests":h.load(Ordering::Relaxed),"admitted_requests":8-c.available_permits(),"capacity":8,"scheduler":"static-equal-length","distributed":false}))}}))
        .route("/v1/models",get(||async{Json(json!({"object":"list","data":[{"id":MODEL,"object":"model"}]}))}))
        .route("/v1/chat/completions",post(chat)).layer(DefaultBodyLimit::max(16384)).with_state(App{queue,slots});
    eprintln!("Spark benchmark API ready on 127.0.0.1:18082");
    axum::serve(listener, app).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn permits_bound_admission_and_release_after_reply() {
        let sem = Arc::new(tokio::sync::Semaphore::new(8));
        let (tx, rx) = mpsc::sync_channel(8);
        for i in 0..8 {
            let (reply, _response) = tokio::sync::oneshot::channel();
            tx.try_send(Job {
                text: i.to_string(),
                max: 128,
                reply,
                _permit: sem.clone().try_acquire_owned().unwrap(),
            })
            .ok()
            .unwrap();
        }
        assert!(sem.clone().try_acquire_owned().is_err());
        let batch = rx.try_iter().collect::<Vec<_>>();
        assert_eq!(batch.len(), 8);
        assert_eq!(sem.available_permits(), 0);
        drop(batch);
        assert_eq!(sem.available_permits(), 8);
    }
    #[test]
    fn everystate_conform_live_semaphore_trace() {
        // Exercise the same owned permits used by the HTTP worker, at a finite model bound.
        let sem = Arc::new(tokio::sync::Semaphore::new(2));
        let mut permits = Vec::new();
        let mut trace = Vec::new();
        let state = |a: Vec<&str>, q: Vec<&str>, r: Vec<&str>, answered: Vec<&str>| json!({"admitted":a,"queued":q,"running":r,"answered":answered,"connected":["r1","r2","r3"]});
        trace.push(json!({"state":state(vec![],vec![],vec![],vec![])}));
        permits.push(sem.clone().try_acquire_owned().unwrap());
        trace.push(json!({"action":"Admit","state":state(vec!["r1"],vec!["r1"],vec![],vec![])}));
        permits.push(sem.clone().try_acquire_owned().unwrap());
        assert!(sem.clone().try_acquire_owned().is_err());
        trace.push(
            json!({"action":"Admit","state":state(vec!["r1","r2"],vec!["r1","r2"],vec![],vec![])}),
        );
        trace.push(
            json!({"action":"Start","state":state(vec!["r1","r2"],vec![],vec!["r1","r2"],vec![])}),
        );
        drop(permits);
        assert_eq!(sem.available_permits(), 2);
        trace.push(json!({"action":"Finish","state":state(vec![],vec![],vec![],vec!["r1","r2"])}));
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let path = std::env::temp_dir().join(format!("spark-batch-{}.jsonl", std::process::id()));
        std::fs::write(
            &path,
            trace.iter().map(|x| format!("{x}\n")).collect::<String>(),
        )
        .unwrap();
        let out = std::process::Command::new("everystate")
            .args(["conform", "-config"])
            .arg(root.join("specs/SparkBatch.cfg"))
            .arg("-trace")
            .arg(&path)
            .arg(root.join("specs/SparkBatch.tla"))
            .output()
            .expect("install everystate for protocol checks");
        let _ = std::fs::remove_file(path);
        assert!(
            out.status.success(),
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}
