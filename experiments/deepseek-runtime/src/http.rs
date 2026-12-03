//! Experimental localhost OpenAI completions and text chat. Strict bounded admission.
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc::{self, SyncSender},
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tokenizers::Tokenizer;
#[derive(Clone)]
enum Event {
    Tokens(Vec<u32>),
    Done(Vec<u32>),
    Error(String),
}
struct Job {
    prompt: Vec<u64>,
    steps: usize,
    reply: SyncSender<Event>,
    cancel: Arc<AtomicBool>,
}
fn worker(
    root: String,
    host: String,
    binary: String,
    rx: mpsc::Receiver<Job>,
    ready: Arc<AtomicBool>,
) -> Result<()> {
    let mut catalog = crate::checkpoint::Catalog::open(std::path::Path::new(&root))?;
    crate::model::Backbone::inspect(&catalog)?;
    let mut engine = crate::pipeline::Session::start_serving(&mut catalog, &host, &binary, &root)?;
    engine.ready()?;
    ready.store(true, Ordering::Release);
    let mut pending = VecDeque::<Job>::new();
    loop {
        let first = if let Some(v) = pending.pop_front() {
            v
        } else {
            match rx.recv() {
                Ok(v) => v,
                Err(_) => break,
            }
        };
        if first.cancel.load(Ordering::Acquire) {
            continue;
        }
        let mut jobs = vec![first];
        let until = Instant::now() + Duration::from_millis(20);
        while jobs.len() < 8 && Instant::now() < until {
            match rx.recv_timeout(until.saturating_duration_since(Instant::now())) {
                Ok(job) => {
                    if job.cancel.load(Ordering::Acquire) {
                        continue;
                    } else if job.prompt.len() == jobs[0].prompt.len() && job.steps == jobs[0].steps
                    {
                        jobs.push(job)
                    } else {
                        pending.push_back(job)
                    }
                }
                Err(_) => break,
            }
        }
        let prompts = jobs.iter().map(|j| j.prompt.clone()).collect::<Vec<_>>();
        let result = engine.generate_batch_observed(&prompts, jobs[0].steps, false, |tokens| {
            for (i, job) in jobs.iter().enumerate() {
                if !job.cancel.load(Ordering::Acquire) {
                    let event = Event::Tokens(tokens[i].iter().map(|t| *t as u32).collect());
                    if job.reply.try_send(event).is_err() {
                        job.cancel.store(true, Ordering::Release);
                    }
                }
            }
            jobs.iter().any(|j| !j.cancel.load(Ordering::Acquire))
        });
        match result {
            Ok(out) => {
                for (i, job) in jobs.iter().enumerate() {
                    if !job.cancel.load(Ordering::Acquire) {
                        let ids = out["tokens"][i]
                            .as_array()
                            .context("native output tokens absent")?
                            .iter()
                            .map(|v| {
                                v.as_u64()
                                    .and_then(|n| u32::try_from(n).ok())
                                    .context("invalid native output token")
                            })
                            .collect::<Result<Vec<_>>>()?;
                        let _ = job.reply.send(Event::Done(ids));
                    }
                }
            }
            Err(error) => {
                ready.store(false, Ordering::Release);
                for job in jobs {
                    let _ = job
                        .reply
                        .send(Event::Error(format!("native engine failed:{error}")));
                }
                return Err(error);
            }
        }
    }
    ready.store(false, Ordering::Release);
    engine.finish()
}
fn request(stream: &mut impl Read) -> Result<(String, String, Vec<u8>)> {
    let mut headers = Vec::new();
    while !headers.ends_with(b"\r\n\r\n") {
        ensure!(headers.len() < 16384, "headers exceed16KiB");
        let mut b = [0];
        stream.read_exact(&mut b)?;
        headers.push(b[0]);
    }
    let text = std::str::from_utf8(&headers)?;
    let mut lines = text.split("\r\n");
    let fields = lines
        .next()
        .context("request line absent")?
        .split_whitespace()
        .collect::<Vec<_>>();
    ensure!(
        fields.len() == 3 && fields[2] == "HTTP/1.1",
        "HTTP1.1 required"
    );
    let mut size = None;
    for line in lines.filter(|l| !l.is_empty()) {
        let (k, v) = line.split_once(':').context("invalid header")?;
        ensure!(
            !k.eq_ignore_ascii_case("transfer-encoding"),
            "chunked requests unsupported"
        );
        if k.eq_ignore_ascii_case("content-length") {
            ensure!(size.is_none(), "duplicate content length");
            size = Some(v.trim().parse::<usize>()?);
        }
    }
    let size = size.unwrap_or(0);
    ensure!(size <= 65536, "body exceeds64KiB");
    let mut body = vec![0; size];
    stream.read_exact(&mut body)?;
    Ok((fields[0].into(), fields[1].into(), body))
}
fn send(stream: &mut TcpStream, status: u16, body: Value) -> Result<()> {
    let raw = serde_json::to_vec(&body)?;
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        429 => "Too Many Requests",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    };
    write!(
        stream,
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        raw.len()
    )?;
    stream.write_all(&raw)?;
    Ok(())
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Message {
    role: String,
    content: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Completion {
    model: String,
    #[serde(default)]
    prompt: Option<Value>,
    #[serde(default)]
    messages: Option<Vec<Message>>,
    #[serde(default = "one")]
    max_tokens: usize,
    #[serde(default)]
    temperature: f32,
    #[serde(default)]
    stream: bool,
}
fn one() -> usize {
    1
}
fn render(messages: &[Message]) -> Result<String> {
    ensure!(
        !messages.is_empty() && messages.len() <= 64,
        "messages1..64 required"
    );
    let mut text = String::from("<｜begin▁of▁sentence｜>");
    for (i, m) in messages.iter().enumerate() {
        ensure!(m.content.len() <= 32768, "message exceeds byte cap");
        match m.role.as_str() {
            "system" => {
                ensure!(i == 0, "system message must come first");
                text.push_str(&m.content);
            }
            "user" | "developer" => {
                text.push_str("<｜User｜>");
                text.push_str(&m.content);
                if messages.get(i + 1).is_none_or(|n| n.role == "assistant") {
                    text.push_str("<｜Assistant｜></think>");
                }
            }
            "assistant" => {
                ensure!(
                    i > 0 && ["user", "developer"].contains(&messages[i - 1].role.as_str()),
                    "assistant must follow user"
                );
                text.push_str(&m.content);
                text.push_str("<｜end▁of▁sentence｜>");
            }
            _ => anyhow::bail!(
                "text chat supports system/user/developer/assistant; tools are unqualified"
            ),
        }
    }
    ensure!(
        messages
            .last()
            .is_some_and(|m| m.role == "user" || m.role == "developer"),
        "chat generation must end with user"
    );
    Ok(text)
}
fn ids(tokenizer: &Tokenizer, prompt: &Value) -> Result<Vec<u64>> {
    let out = if let Some(text) = prompt.as_str() {
        ensure!(text.len() <= 32768, "prompt exceeds byte cap");
        tokenizer
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("tokenization:{e}"))?
            .get_ids()
            .iter()
            .map(|n| *n as u64)
            .collect::<Vec<_>>()
    } else {
        prompt
            .as_array()
            .context("prompt must be text or a token ID array")?
            .iter()
            .map(|n| n.as_u64().context("token ID must be unsigned"))
            .collect::<Result<Vec<_>>>()?
    };
    ensure!(
        (1..=384).contains(&out.len()) && out.iter().all(|n| *n < 129280),
        "accepts1..384 prompt tokens; no truncation"
    );
    Ok(out)
}
struct Cancel(Arc<AtomicBool>);
impl Drop for Cancel {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}
fn text(tokenizer: &Tokenizer, ids: &[u32]) -> Result<String> {
    tokenizer
        .decode(ids, true)
        .map_err(|e| anyhow::anyhow!("decode:{e}"))
}
fn sse(stream: &mut TcpStream, value: Value) -> Result<()> {
    write!(stream, "data: {}\n\n", serde_json::to_string(&value)?)?;
    stream.flush()?;
    Ok(())
}
fn handle(
    mut stream: TcpStream,
    tokenizer: Arc<Tokenizer>,
    jobs: SyncSender<Job>,
    ready: Arc<AtomicBool>,
) -> Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
    stream.set_write_timeout(Some(Duration::from_secs(5)))?;
    let (method, path, body) = match request(&mut stream) {
        Ok(v) => v,
        Err(e) => return send(&mut stream, 400, json!({"error":{"message":e.to_string()}})),
    };
    if method == "GET" && path == "/health" {
        let active = ready.load(Ordering::Acquire);
        return send(
            &mut stream,
            if active { 200 } else { 503 },
            json!({"status":if active{"ok"}else{"loading"},"experimental":true,"chat":true,"streaming":true,"tools":false,"max_prompt_tokens":384,"max_output_tokens":128,"max_total_tokens":512,"qualification":"short prompts only; long context and public gateway not qualified"}),
        );
    }
    if method == "GET" && path == "/v1/models" {
        return send(
            &mut stream,
            200,
            json!({"object":"list","data":[{"id":"deepseek-v4-flash","object":"model","owned_by":"native-rust"}]}),
        );
    }
    let chat = path == "/v1/chat/completions";
    if method != "POST" || (!chat && path != "/v1/completions") {
        return send(
            &mut stream,
            404,
            json!({"error":{"message":"experimental endpoint supports health/models/completions/text chat only"}}),
        );
    }
    if !ready.load(Ordering::Acquire) {
        return send(
            &mut stream,
            503,
            json!({"error":{"message":"native engine is loading or stopped"}}),
        );
    }
    let parsed = (|| -> Result<(Completion, Vec<u64>)> {
        let req: Completion = serde_json::from_slice(&body)?;
        ensure!(
            req.model == "deepseek-v4-flash"
                && req.temperature == 0.
                && (1..=128).contains(&req.max_tokens),
            "requires DeepSeek V4 Flash, greedy output1..128 tokens"
        );
        let prompt = if chat {
            ensure!(req.prompt.is_none(), "chat takes messages");
            ids(
                &tokenizer,
                &Value::String(render(req.messages.as_ref().context("messages required")?)?),
            )?
        } else {
            ensure!(req.messages.is_none(), "completions take prompt");
            ids(&tokenizer, req.prompt.as_ref().context("prompt required")?)?
        };
        ensure!(
            prompt.len() + req.max_tokens <= 512,
            "total token cap512; no truncation"
        );
        Ok((req, prompt))
    })();
    let (req, prompt) = match parsed {
        Ok(v) => v,
        Err(e) => return send(&mut stream, 400, json!({"error":{"message":e.to_string()}})),
    };
    let prompt_tokens = prompt.len();
    let (tx, rx) = mpsc::sync_channel(16);
    let cancel = Arc::new(AtomicBool::new(false));
    let _guard = Cancel(cancel.clone());
    if jobs
        .try_send(Job {
            prompt,
            steps: req.max_tokens,
            reply: tx,
            cancel,
        })
        .is_err()
    {
        return send(
            &mut stream,
            429,
            json!({"error":{"message":"native prototype queue is full"}}),
        );
    }
    let now = SystemTime::now().duration_since(UNIX_EPOCH)?;
    let id = format!(
        "{}-{}",
        if chat { "chatcmpl" } else { "cmpl" },
        now.as_nanos()
    );
    let mut previous = String::new();
    let mut output = None;
    let started = Instant::now();
    if req.stream {
        stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")?;
        if chat {
            sse(
                &mut stream,
                json!({"id":id,"object":"chat.completion.chunk","created":now.as_secs(),"model":"deepseek-v4-flash","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}),
            )?;
        }
    }
    loop {
        ensure!(
            started.elapsed() < Duration::from_secs(270),
            "request deadline"
        );
        match rx.recv_timeout(Duration::from_secs(10)) {
            Ok(Event::Tokens(ids)) => {
                if req.stream {
                    let decoded = text(&tokenizer, &ids)?;
                    let stable = decoded.trim_end_matches('\u{fffd}');
                    let delta = stable
                        .strip_prefix(&previous)
                        .context("nonmonotone token decoder")?;
                    if !delta.is_empty() {
                        let choice = if chat {
                            json!({"index":0,"delta":{"content":delta},"finish_reason":null})
                        } else {
                            json!({"index":0,"text":delta,"logprobs":null,"finish_reason":null})
                        };
                        sse(
                            &mut stream,
                            json!({"id":id,"object":if chat{"chat.completion.chunk"}else{"text_completion"},"created":now.as_secs(),"model":"deepseek-v4-flash","choices":[choice]}),
                        )?;
                        previous = stable.to_string();
                    }
                }
            }
            Ok(Event::Done(ids)) => {
                output = Some(ids);
                break;
            }
            Ok(Event::Error(e)) => {
                if req.stream {
                    sse(&mut stream, json!({"error":{"message":e}}))?;
                    return Ok(());
                }
                return send(&mut stream, 503, json!({"error":{"message":e}}));
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if req.stream {
                    stream.write_all(b": keepalive\n\n")?;
                    stream.flush()?;
                }
            }
            Err(_) => break,
        }
    }
    let Some(output) = output else {
        anyhow::bail!("worker disconnected");
    };
    let decoded = text(&tokenizer, &output)?;
    let finish = if output.last() == Some(&1) {
        "stop"
    } else {
        "length"
    };
    let usage = json!({"prompt_tokens":prompt_tokens,"completion_tokens":output.len(),"total_tokens":prompt_tokens+output.len()});
    if req.stream {
        let delta = decoded
            .strip_prefix(&previous)
            .context("final decode prefix mismatch")?;
        let choice = if chat {
            json!({"index":0,"delta":{"content":delta},"finish_reason":finish})
        } else {
            json!({"index":0,"text":delta,"logprobs":null,"finish_reason":finish})
        };
        sse(
            &mut stream,
            json!({"id":id,"object":if chat{"chat.completion.chunk"}else{"text_completion"},"created":now.as_secs(),"model":"deepseek-v4-flash","choices":[choice],"usage":usage}),
        )?;
        stream.write_all(b"data: [DONE]\n\n")?;
        stream.flush()?;
        Ok(())
    } else {
        let choice = if chat {
            json!({"index":0,"message":{"role":"assistant","content":decoded},"finish_reason":finish})
        } else {
            json!({"index":0,"text":decoded,"logprobs":null,"finish_reason":finish})
        };
        send(
            &mut stream,
            200,
            json!({"id":id,"object":if chat{"chat.completion"}else{"text_completion"},"created":now.as_secs(),"model":"deepseek-v4-flash","choices":[choice],"usage":usage}),
        )
    }
}
pub fn serve(root: &str, host: &str, binary: &str) -> Result<()> {
    let tokenizer = Arc::new(
        Tokenizer::from_file(std::path::Path::new(root).join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("tokenizer load:{e}"))?,
    );
    let (tx, rx) = mpsc::sync_channel(8);
    let ready = Arc::new(AtomicBool::new(false));
    let flag = ready.clone();
    let (root, host, binary) = (root.to_owned(), host.to_owned(), binary.to_owned());
    let listener = TcpListener::bind("127.0.0.1:18082")?;
    thread::spawn(move || {
        if let Err(e) = worker(root, host, binary, rx, flag.clone()) {
            flag.store(false, Ordering::Release);
            eprintln!("native HTTP worker stopped:{e}");
        }
    });
    let clients = Arc::new(AtomicUsize::new(0));
    for stream in listener.incoming() {
        let stream = stream?;
        if clients.load(Ordering::Acquire) >= 16 {
            let _ = send(
                &mut { stream },
                429,
                json!({"error":{"message":"connection cap"}}),
            );
            continue;
        }
        clients.fetch_add(1, Ordering::AcqRel);
        let count = clients.clone();
        let tok = tokenizer.clone();
        let jobs = tx.clone();
        let flag = ready.clone();
        thread::spawn(move || {
            let _ = handle(stream, tok, jobs, flag);
            count.fetch_sub(1, Ordering::AcqRel);
        });
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn framing_rejects_ambiguous_and_oversized_requests() {
        for data in [
            "POST /v1/completions HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 1\r\n\r\nx",
            "POST /v1/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n",
            "POST /v1/completions HTTP/1.1\r\nContent-Length: 65537\r\n\r\n",
        ] {
            assert!(request(&mut data.as_bytes()).is_err());
        }
        let (method, path, body) =
            request(&mut b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n".as_slice()).unwrap();
        assert_eq!(
            (method.as_str(), path.as_str(), body.len()),
            ("GET", "/health", 0)
        );
    }
    #[test]
    fn native_text_chat_template() {
        let m = vec![
            Message {
                role: "system".into(),
                content: "S".into(),
            },
            Message {
                role: "user".into(),
                content: "Hi".into(),
            },
            Message {
                role: "assistant".into(),
                content: "Hello".into(),
            },
            Message {
                role: "user".into(),
                content: "OK?".into(),
            },
        ];
        assert_eq!(
            render(&m).unwrap(),
            "<｜begin▁of▁sentence｜>S<｜User｜>Hi<｜Assistant｜></think>Hello<｜end▁of▁sentence｜><｜User｜>OK?<｜Assistant｜></think>"
        );
        assert!(
            render(&[Message {
                role: "tool".into(),
                content: "x".into()
            }])
            .is_err()
        );
    }
}

/// Diagnostic used by the independent checkpoint-format oracle. No model allocation.
pub fn render_text_chat(messages: Value) -> Result<String> {
    let messages: Vec<Message> = serde_json::from_value(messages)?;
    render(&messages)
}
