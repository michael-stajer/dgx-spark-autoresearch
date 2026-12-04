use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::json::{parse_json, Json};
use crate::parser::{DeepSeekV4Parser, ParseEvent};
use crate::scheduler::{SamplingParams, SchedulerHandle, TokenMsg};
use crate::template::{extract_text_content, render_chat_prompt};
use crate::tokenizer::{StreamDecoder, Tokenizer};

const CR: u8 = 13;
const LF: u8 = 10;

fn crlf() -> &'static str {
    unsafe { std::str::from_utf8_unchecked(&[CR, LF]) }
}

fn lf() -> &'static str {
    unsafe { std::str::from_utf8_unchecked(&[LF]) }
}

fn now_unix() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

#[derive(Clone)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub served_model: String,
    pub api_key: String,
    pub default_thinking: bool,
}

#[derive(Clone)]
struct StoredResponse {
    id: String,
    status: String,
    model: String,
    created_at: i64,
    background: bool,
    messages: Vec<Json>,
    body: Json,
    cancel: Arc<AtomicBool>,
}

pub struct AppState {
    pub cfg: ServerConfig,
    pub tok: Arc<Tokenizer>,
    pub sched: Arc<SchedulerHandle>,
    responses: Mutex<HashMap<String, StoredResponse>>,
    id_seq: AtomicU64,
}

impl AppState {
    pub fn new(cfg: ServerConfig, tok: Arc<Tokenizer>, sched: Arc<SchedulerHandle>) -> Arc<Self> {
        Arc::new(Self {
            cfg,
            tok,
            sched,
            responses: Mutex::new(HashMap::new()),
            id_seq: AtomicU64::new(1),
        })
    }

    fn next_id(&self, pfx: &str) -> String {
        let n = self.id_seq.fetch_add(1, Ordering::Relaxed);
        let t = now_unix() as u64;
        format!("{pfx}_{t:x}{n:08x}")
    }
}

struct HttpRequest {
    method: String,
    path: String,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

fn read_http_request(stream: &mut TcpStream) -> Result<HttpRequest, String> {
    let mut reader = BufReader::new(stream.try_clone().map_err(|e| e.to_string())?);
    let mut req_line = String::new();
    let n = reader.read_line(&mut req_line).map_err(|e| e.to_string())?;
    if n == 0 { return Err("eof".into()); }
    let mut parts = req_line.trim().split_whitespace();
    let method = parts.next().ok_or("bad method")?.to_string();
    let raw_path = parts.next().ok_or("bad path")?;
    let path = raw_path.split('?').next().unwrap_or(raw_path).to_string();

    let mut headers = HashMap::new();
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).map_err(|e| e.to_string())?;
        if n == 0 { break; }
        let trimmed = line.trim_end_matches(|c| c == (CR as char) || c == (LF as char));
        if trimmed.is_empty() { break; }
        if let Some((k, v)) = trimmed.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    let mut body = Vec::new();
    let is_chunked = headers
        .get("transfer-encoding")
        .map(|v| v.to_ascii_lowercase().contains("chunked"))
        .unwrap_or(false);
    if is_chunked {
        loop {
            let mut sz_line = String::new();
            if reader.read_line(&mut sz_line).map_err(|e| e.to_string())? == 0 { break; }
            let hex = sz_line.trim().split(';').next().unwrap_or("0");
            let chunk_len = usize::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
            if chunk_len == 0 {
                let mut trailer = String::new();
                let _ = reader.read_line(&mut trailer);
                break;
            }
            if body.len() + chunk_len > 64 * 1024 * 1024 {
                return Err("body too large".into());
            }
            let start = body.len();
            body.resize(start + chunk_len, 0);
            reader.read_exact(&mut body[start..]).map_err(|e| e.to_string())?;
            let mut crlf_buf = [0u8; 2];
            let _ = reader.read_exact(&mut crlf_buf);
        }
    } else if let Some(cl) = headers.get("content-length").and_then(|s| s.parse::<usize>().ok()) {
        if cl > 64 * 1024 * 1024 { return Err("body too large".into()); }
        body.resize(cl, 0);
        reader.read_exact(&mut body).map_err(|e| e.to_string())?;
    }

    Ok(HttpRequest { method, path, headers, body })
}

fn write_response(stream: &mut TcpStream, status: u16, reason: &str, ctype: &str, body: &[u8]) {
    let nl = crlf();
    let hdr = format!(
        "HTTP/1.1 {status} {reason}{nl}Content-Type: {ctype}{nl}Content-Length: {}{nl}Connection: close{nl}Access-Control-Allow-Origin: *{nl}{nl}",
        body.len()
    );
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

fn write_json_resp(stream: &mut TcpStream, status: u16, reason: &str, obj: &Json) {
    let s = obj.to_json_string();
    write_response(stream, status, reason, "application/json", s.as_bytes());
}

fn write_error(stream: &mut TcpStream, status: u16, reason: &str, msg: &str, err_type: &str) {
    let obj = Json::obj(vec![(
        "error",
        Json::obj(vec![
            ("message", Json::Str(msg.to_string())),
            ("type", Json::Str(err_type.to_string())),
        ]),
    )]);
    write_json_resp(stream, status, reason, &obj);
}

fn begin_sse(stream: &mut TcpStream) -> Result<(), String> {
    let nl = crlf();
    let hdr = format!(
        "HTTP/1.1 200 OK{nl}Content-Type: text/event-stream; charset=utf-8{nl}Cache-Control: no-cache{nl}Transfer-Encoding: chunked{nl}Connection: close{nl}Access-Control-Allow-Origin: *{nl}{nl}"
    );
    stream.write_all(hdr.as_bytes()).map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())
}

fn send_chunk(stream: &mut TcpStream, payload: &[u8]) -> Result<(), String> {
    if payload.is_empty() { return Ok(()); }
    let nl = crlf();
    let head = format!("{:x}{nl}", payload.len());
    stream.write_all(head.as_bytes()).map_err(|e| e.to_string())?;
    stream.write_all(payload).map_err(|e| e.to_string())?;
    stream.write_all(nl.as_bytes()).map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())
}

fn send_sse_data(stream: &mut TcpStream, data: &str) -> Result<(), String> {
    let l = lf();
    let frame = format!("data: {data}{l}{l}");
    send_chunk(stream, frame.as_bytes())
}

fn send_sse_event(stream: &mut TcpStream, event: &str, data: &str) -> Result<(), String> {
    let l = lf();
    let frame = format!("event: {event}{l}data: {data}{l}{l}");
    send_chunk(stream, frame.as_bytes())
}

fn end_chunked(stream: &mut TcpStream) {
    let nl = crlf();
    let tail = format!("0{nl}{nl}");
    let _ = stream.write_all(tail.as_bytes());
    let _ = stream.flush();
}

fn check_auth(state: &AppState, req: &HttpRequest) -> bool {
    if state.cfg.api_key.is_empty() { return true; }
    let Some(auth) = req.headers.get("authorization") else { return false };
    let tok = auth.strip_prefix("Bearer ").or_else(|| auth.strip_prefix("bearer ")).unwrap_or("").trim();
    tok == state.cfg.api_key
}

struct ChatExecSpec {
    model: String,
    messages: Vec<Json>,
    tools: Option<Vec<Json>>,
    tool_choice: Option<Json>,
    response_format: Option<Json>,
    thinking: bool,
    reasoning_effort: Option<String>,
    params: SamplingParams,
    stops: Vec<String>,
}

struct ChatExecResult {
    content: String,
    reasoning: String,
    tool_calls: Vec<Json>,
    finish_reason: String,
    prompt_tokens: usize,
    completion_tokens: usize,
}

fn parse_stops(val: Option<&Json>) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(v) = val {
        if let Some(s) = v.as_str() {
            if !s.is_empty() { out.push(s.to_string()); }
        } else if let Some(arr) = v.as_arr() {
            for it in arr {
                if let Some(s) = it.as_str() {
                    if !s.is_empty() { out.push(s.to_string()); }
                }
            }
        }
    }
    out
}

fn resolve_thinking_and_effort(body: &Json, default_thinking: bool) -> (bool, Option<String>) {
    let mut thinking = default_thinking;
    let mut effort: Option<String> = None;

    if let Some(ctk) = body.get("chat_template_kwargs") {
        let t1 = ctk.get("thinking").and_then(|v| v.as_bool());
        let t2 = ctk.get("enable_thinking").and_then(|v| v.as_bool());
        match (t1, t2) {
            (Some(a), Some(b)) => { thinking = a || b; }
            (Some(a), None) => { thinking = a; }
            (None, Some(b)) => { thinking = b; }
            (None, None) => {}
        }
        if let Some(e) = ctk.get("reasoning_effort").and_then(|v| v.as_str()) {
            effort = Some(e.to_string());
        }
    }
    if let Some(e) = body.get("reasoning_effort").and_then(|v| v.as_str()) {
        effort = Some(e.to_string());
    }
    if let Some(e) = body.get("reasoning").and_then(|r| r.get("effort")).and_then(|v| v.as_str()) {
        effort = Some(e.to_string());
    }
    if effort.as_deref() == Some("none") {
        thinking = false;
    }
    (thinking, effort)
}

fn strip_json_fence(s: &str) -> String {
    let trimmed = s.trim();
    if trimmed.starts_with("```") {
        let after_tick = trimmed.trim_start_matches('`');
        if let Some(nl_pos) = after_tick.find(LF as char) {
            let inner = after_tick[nl_pos + 1..].trim();
            if let Some(stripped) = inner.strip_suffix("```") {
                let cand = stripped.trim();
                if parse_json(cand).is_ok() {
                    return cand.to_string();
                }
            }
        }
    }
    s.to_string()
}

fn find_stop_index(text: &str, stops: &[String]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for st in stops {
        if let Some(pos) = text.find(st.as_str()) {
            if best.map_or(true, |b| pos < b) { best = Some(pos); }
        }
    }
    best
}

fn run_chat_blocking(
    state: &AppState,
    spec: &ChatExecSpec,
    cancel: Arc<AtomicBool>,
) -> Result<ChatExecResult, String> {
    let rendered = render_chat_prompt(
        &spec.messages,
        spec.tools.as_deref(),
        spec.tool_choice.as_ref(),
        spec.response_format.as_ref(),
        spec.thinking,
        spec.reasoning_effort.as_deref(),
    );
    let mut prompt_ids = state.tok.encode(&rendered.prompt);
    if prompt_ids.is_empty() { prompt_ids.push(state.tok.bos_id); }
    let prompt_tokens = prompt_ids.len();
    if prompt_tokens >= state.sched.max_seq_len.saturating_sub(16) {
        return Err(format!("prompt length {prompt_tokens} exceeds max_model_len {}", state.sched.max_seq_len));
    }

    let rx = state.sched.submit(prompt_ids, spec.params.clone(), cancel.clone());
    let mut dec = StreamDecoder::new();
    let mut parser = DeepSeekV4Parser::new(rendered.thinking_enabled, spec.tools.as_deref());
    let mut evs = Vec::new();
    if let Some(ref pfx) = rendered.forced_prefix {
        parser.push(pfx, &mut evs);
    }

    let mut content = String::new();
    let mut reasoning = String::new();
    let mut tool_calls: Vec<Json> = Vec::new();
    let mut finish_reason = "stop".to_string();
    let mut completion_tokens = 0usize;

    let mut apply_events = |evs: &mut Vec<ParseEvent>| -> bool {
        for ev in evs.drain(..) {
            match ev {
                ParseEvent::ReasoningDelta(s) => reasoning.push_str(&s),
                ParseEvent::TextDelta(s) => {
                    content.push_str(&s);
                    if !spec.stops.is_empty() {
                        if let Some(cut) = find_stop_index(&content, &spec.stops) {
                            content.truncate(cut);
                            return true;
                        }
                    }
                }
                ParseEvent::ToolCall { id, name, arguments, .. } => {
                    tool_calls.push(Json::obj(vec![
                        ("id", Json::Str(id)),
                        ("type", Json::Str("function".into())),
                        ("function", Json::obj(vec![
                            ("name", Json::Str(name)),
                            ("arguments", Json::Str(arguments)),
                        ])),
                    ]));
                }
            }
        }
        false
    };

    let _ = apply_events(&mut evs);

    for msg in rx {
        match msg {
            TokenMsg::Token(id) => {
                completion_tokens += 1;
                let s = dec.push(&state.tok, id);
                if !s.is_empty() {
                    parser.push(&s, &mut evs);
                    if apply_events(&mut evs) {
                        cancel.store(true, Ordering::Relaxed);
                        finish_reason = "stop".into();
                        break;
                    }
                }
            }
            TokenMsg::Done { finish_reason: fr, completion_tokens: ct, .. } => {
                finish_reason = fr.to_string();
                completion_tokens = ct;
                break;
            }
            TokenMsg::Error(e) => return Err(e),
        }
    }

    let rem = dec.finish();
    if !rem.is_empty() { parser.push(&rem, &mut evs); }
    parser.finish(&mut evs);
    let _ = apply_events(&mut evs);

    if !tool_calls.is_empty() {
        finish_reason = "tool_calls".into();
    } else if spec.response_format.is_some() {
        content = strip_json_fence(&content);
    }

    Ok(ChatExecResult {
        content,
        reasoning,
        tool_calls,
        finish_reason,
        prompt_tokens,
        completion_tokens,
    })
}

fn handle_chat_completions(state: &Arc<AppState>, req: &HttpRequest, stream: &mut TcpStream) {
    let body_str = match std::str::from_utf8(&req.body) {
        Ok(s) => s,
        Err(_) => { write_error(stream, 400, "Bad Request", "invalid UTF-8 body", "invalid_request_error"); return; }
    };
    let body = match parse_json(body_str) {
        Ok(j) => j,
        Err(e) => { write_error(stream, 400, "Bad Request", &format!("invalid JSON: {e}"), "invalid_request_error"); return; }
    };
    let Some(messages) = body.get("messages").and_then(|v| v.as_arr()).map(|a| a.to_vec()) else {
        write_error(stream, 400, "Bad Request", "missing messages array", "invalid_request_error");
        return;
    };

    let model = body.get("model").and_then(|v| v.as_str()).unwrap_or(&state.cfg.served_model).to_string();
    let max_tokens = body.get("max_completion_tokens")
        .or_else(|| body.get("max_tokens"))
        .and_then(|v| v.as_usize())
        .unwrap_or(4096)
        .max(1);
    let temperature = body.get("temperature").and_then(|v| v.as_f64()).unwrap_or(0.6) as f32;
    let top_p = body.get("top_p").and_then(|v| v.as_f64()).unwrap_or(0.95) as f32;
    let seed = body.get("seed").and_then(|v| v.as_i64()).map(|x| x as u64);
    let is_stream = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let include_usage = body.get("stream_options")
        .and_then(|v| v.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let tools = body.get("tools").and_then(|v| v.as_arr()).map(|a| a.to_vec());
    let tool_choice = body.get("tool_choice").cloned();
    let response_format = body.get("response_format").cloned();
    let stops = parse_stops(body.get("stop"));
    let (thinking, reasoning_effort) = resolve_thinking_and_effort(&body, state.cfg.default_thinking);

    let spec = ChatExecSpec {
        model: model.clone(),
        messages,
        tools,
        tool_choice,
        response_format,
        thinking,
        reasoning_effort,
        params: SamplingParams { temperature, top_p, max_tokens, seed },
        stops,
    };

    let id = state.next_id("chatcmpl");
    let created = now_unix();
    let cancel = Arc::new(AtomicBool::new(false));

    if !is_stream {
        match run_chat_blocking(state, &spec, cancel) {
            Ok(res) => {
                let mut msg_fields: Vec<(&str, Json)> = vec![
                    ("role", Json::Str("assistant".into())),
                    ("content", if res.content.is_empty() && !res.tool_calls.is_empty() { Json::Null } else { Json::Str(res.content) }),
                ];
                if !res.reasoning.is_empty() {
                    msg_fields.push(("reasoning_content", Json::Str(res.reasoning)));
                }
                if !res.tool_calls.is_empty() {
                    msg_fields.push(("tool_calls", Json::Arr(res.tool_calls)));
                }
                let resp = Json::obj(vec![
                    ("id", Json::Str(id)),
                    ("object", Json::Str("chat.completion".into())),
                    ("created", Json::Num(created as f64)),
                    ("model", Json::Str(model)),
                    ("choices", Json::Arr(vec![Json::obj(vec![
                        ("index", Json::Num(0.0)),
                        ("message", Json::obj(msg_fields)),
                        ("finish_reason", Json::Str(res.finish_reason)),
                    ])])),
                    ("usage", Json::obj(vec![
                        ("prompt_tokens", Json::Num(res.prompt_tokens as f64)),
                        ("completion_tokens", Json::Num(res.completion_tokens as f64)),
                        ("total_tokens", Json::Num((res.prompt_tokens + res.completion_tokens) as f64)),
                    ])),
                ]);
                write_json_resp(stream, 200, "OK", &resp);
            }
            Err(e) => write_error(stream, 400, "Bad Request", &e, "invalid_request_error"),
        }
        return;
    }

    // Streaming SSE path
    let rendered = render_chat_prompt(
        &spec.messages,
        spec.tools.as_deref(),
        spec.tool_choice.as_ref(),
        spec.response_format.as_ref(),
        spec.thinking,
        spec.reasoning_effort.as_deref(),
    );
    let mut prompt_ids = state.tok.encode(&rendered.prompt);
    if prompt_ids.is_empty() { prompt_ids.push(state.tok.bos_id); }
    let prompt_tokens = prompt_ids.len();
    if prompt_tokens >= state.sched.max_seq_len.saturating_sub(16) {
        write_error(stream, 400, "Bad Request", "prompt exceeds max_model_len", "invalid_request_error");
        return;
    }

    if begin_sse(stream).is_err() { return; }

    let send_delta = |stream: &mut TcpStream, delta: Json, finish_reason: Json| -> bool {
        let chunk = Json::obj(vec![
            ("id", Json::Str(id.clone())),
            ("object", Json::Str("chat.completion.chunk".into())),
            ("created", Json::Num(created as f64)),
            ("model", Json::Str(model.clone())),
            ("choices", Json::Arr(vec![Json::obj(vec![
                ("index", Json::Num(0.0)),
                ("delta", delta),
                ("finish_reason", finish_reason),
            ])])),
        ]);
        send_sse_data(stream, &chunk.to_json_string()).is_ok()
    };

    if !send_delta(stream, Json::obj(vec![("role", Json::Str("assistant".into()))]), Json::Null) {
        return;
    }

    let rx = state.sched.submit(prompt_ids, spec.params.clone(), cancel.clone());
    let mut dec = StreamDecoder::new();
    let mut parser = DeepSeekV4Parser::new(rendered.thinking_enabled, spec.tools.as_deref());
    let mut evs = Vec::new();
    if let Some(ref pfx) = rendered.forced_prefix {
        parser.push(pfx, &mut evs);
    }

    let mut finish_reason = "stop".to_string();
    let mut completion_tokens = 0usize;
    let mut saw_tool_calls = false;
    let mut text_buf = String::new();
    let max_stop = spec.stops.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut client_ok = true;

    let emit_events = |stream: &mut TcpStream, evs: &mut Vec<ParseEvent>, saw_tc: &mut bool, tbuf: &mut String, stops: &[String], eof: bool| -> (bool, bool) {
        for ev in evs.drain(..) {
            match ev {
                ParseEvent::ReasoningDelta(s) => {
                    if !send_delta(stream, Json::obj(vec![("reasoning_content", Json::Str(s))]), Json::Null) {
                        return (false, false);
                    }
                }
                ParseEvent::TextDelta(s) => {
                    if stops.is_empty() {
                        if !send_delta(stream, Json::obj(vec![("content", Json::Str(s))]), Json::Null) {
                            return (false, false);
                        }
                    } else {
                        tbuf.push_str(&s);
                        if let Some(cut) = find_stop_index(tbuf, stops) {
                            let head = tbuf[..cut].to_string();
                            tbuf.clear();
                            if !head.is_empty() && !send_delta(stream, Json::obj(vec![("content", Json::Str(head))]), Json::Null) {
                                return (false, true);
                            }
                            return (true, true);
                        }
                        let hold = if eof { 0 } else { max_stop.saturating_sub(1) };
                        if tbuf.len() > hold {
                            let mut split = tbuf.len() - hold;
                            while split > 0 && !tbuf.is_char_boundary(split) { split -= 1; }
                            if split > 0 {
                                let head = tbuf[..split].to_string();
                                tbuf.drain(..split);
                                if !send_delta(stream, Json::obj(vec![("content", Json::Str(head))]), Json::Null) {
                                    return (false, false);
                                }
                            }
                        }
                    }
                }
                ParseEvent::ToolCall { index, id: cid, name, arguments } => {
                    *saw_tc = true;
                    let tc_arr = Json::Arr(vec![Json::obj(vec![
                        ("index", Json::Num(index as f64)),
                        ("id", Json::Str(cid)),
                        ("type", Json::Str("function".into())),
                        ("function", Json::obj(vec![
                            ("name", Json::Str(name)),
                            ("arguments", Json::Str(arguments)),
                        ])),
                    ])]);
                    if !send_delta(stream, Json::obj(vec![("tool_calls", tc_arr)]), Json::Null) {
                        return (false, false);
                    }
                }
            }
        }
        if eof && !tbuf.is_empty() {
            let tail = std::mem::take(tbuf);
            if !send_delta(stream, Json::obj(vec![("content", Json::Str(tail))]), Json::Null) {
                return (false, false);
            }
        }
        (true, false)
    };

    let (ok, stopped) = emit_events(stream, &mut evs, &mut saw_tool_calls, &mut text_buf, &spec.stops, false);
    if !ok { cancel.store(true, Ordering::Relaxed); return; }

    if !stopped {
        for msg in rx {
            match msg {
                TokenMsg::Token(tok_id) => {
                    completion_tokens += 1;
                    let s = dec.push(&state.tok, tok_id);
                    if !s.is_empty() {
                        parser.push(&s, &mut evs);
                        let (ok, hit_stop) = emit_events(stream, &mut evs, &mut saw_tool_calls, &mut text_buf, &spec.stops, false);
                        if !ok {
                            client_ok = false;
                            cancel.store(true, Ordering::Relaxed);
                            break;
                        }
                        if hit_stop {
                            cancel.store(true, Ordering::Relaxed);
                            finish_reason = "stop".into();
                            break;
                        }
                    }
                }
                TokenMsg::Done { finish_reason: fr, completion_tokens: ct, .. } => {
                    finish_reason = fr.to_string();
                    completion_tokens = ct;
                    break;
                }
                TokenMsg::Error(_) => {
                    finish_reason = "stop".into();
                    break;
                }
            }
        }
    }

    if !client_ok { return; }

    let rem = dec.finish();
    if !rem.is_empty() { parser.push(&rem, &mut evs); }
    parser.finish(&mut evs);
    let (ok, _) = emit_events(stream, &mut evs, &mut saw_tool_calls, &mut text_buf, &spec.stops, true);
    if !ok { return; }

    if saw_tool_calls { finish_reason = "tool_calls".into(); }
    if !send_delta(stream, Json::obj(vec![]), Json::Str(finish_reason)) { return; }

    if include_usage {
        let uchunk = Json::obj(vec![
            ("id", Json::Str(id.clone())),
            ("object", Json::Str("chat.completion.chunk".into())),
            ("created", Json::Num(created as f64)),
            ("model", Json::Str(model.clone())),
            ("choices", Json::Arr(vec![])),
            ("usage", Json::obj(vec![
                ("prompt_tokens", Json::Num(prompt_tokens as f64)),
                ("completion_tokens", Json::Num(completion_tokens as f64)),
                ("total_tokens", Json::Num((prompt_tokens + completion_tokens) as f64)),
            ])),
        ]);
        let _ = send_sse_data(stream, &uchunk.to_json_string());
    }
    let _ = send_sse_data(stream, "[DONE]");
    end_chunked(stream);
}

// ---------- Native OpenAI Responses API (/v1/responses) ----------

fn responses_input_to_messages(inp: Option<&Json>) -> Vec<Json> {
    let mut msgs = Vec::new();
    let Some(v) = inp else { return msgs };
    if let Some(s) = v.as_str() {
        if !s.is_empty() {
            msgs.push(Json::obj(vec![("role", Json::Str("user".into())), ("content", Json::Str(s.into()))]));
        }
        return msgs;
    }
    if let Some(arr) = v.as_arr() {
        for it in arr {
            if let Some(s) = it.as_str() {
                msgs.push(Json::obj(vec![("role", Json::Str("user".into())), ("content", Json::Str(s.into()))]));
                continue;
            }
            let ty = it.get("type").and_then(|x| x.as_str()).unwrap_or("message");
            match ty {
                "function_call" => {
                    let cid = it.get("call_id").or_else(|| it.get("id")).and_then(|x| x.as_str()).unwrap_or("call_0");
                    let name = it.get("name").and_then(|x| x.as_str()).unwrap_or("");
                    let args = match it.get("arguments") {
                        Some(Json::Str(s)) => s.clone(),
                        Some(other) => other.to_json_string(),
                        None => "{}".into(),
                    };
                    msgs.push(Json::obj(vec![
                        ("role", Json::Str("assistant".into())),
                        ("content", Json::Null),
                        ("tool_calls", Json::Arr(vec![Json::obj(vec![
                            ("id", Json::Str(cid.into())),
                            ("type", Json::Str("function".into())),
                            ("function", Json::obj(vec![
                                ("name", Json::Str(name.into())),
                                ("arguments", Json::Str(args)),
                            ])),
                        ])])),
                    ]));
                }
                "function_call_output" => {
                    let cid = it.get("call_id").and_then(|x| x.as_str()).unwrap_or("");
                    let out = match it.get("output") {
                        Some(Json::Str(s)) => s.clone(),
                        Some(other) => other.to_json_string(),
                        None => String::new(),
                    };
                    msgs.push(Json::obj(vec![
                        ("role", Json::Str("tool".into())),
                        ("tool_call_id", Json::Str(cid.into())),
                        ("content", Json::Str(out)),
                    ]));
                }
                _ => {
                    let role = match it.get("role").and_then(|x| x.as_str()).unwrap_or("user") {
                        "developer" => "system",
                        other => other,
                    };
                    let txt = extract_text_content(it.get("content"));
                    msgs.push(Json::obj(vec![
                        ("role", Json::Str(role.into())),
                        ("content", Json::Str(txt)),
                    ]));
                }
            }
        }
    }
    msgs
}

fn responses_tools_to_chat(tools: Option<&[Json]>) -> Option<Vec<Json>> {
    let arr = tools?;
    let mut out = Vec::new();
    for t in arr {
        let ty = t.get("type").and_then(|x| x.as_str()).unwrap_or("function");
        if ty != "function" { continue; }
        if t.get("function").is_some() {
            out.push(t.clone());
        } else {
            let mut f = vec![("name", Json::Str(t.get("name").and_then(|x| x.as_str()).unwrap_or("").into()))];
            if let Some(d) = t.get("description") { f.push(("description", d.clone())); }
            if let Some(p) = t.get("parameters") { f.push(("parameters", p.clone())); }
            out.push(Json::obj(vec![("type", Json::Str("function".into())), ("function", Json::obj(f))]));
        }
    }
    if out.is_empty() { None } else { Some(out) }
}

fn responses_text_format_to_rf(body: &Json) -> Option<Json> {
    let fmt = body.get("text").and_then(|t| t.get("format"))?;
    let ty = fmt.get("type").and_then(|x| x.as_str())?;
    if ty == "json_schema" {
        Some(Json::obj(vec![
            ("type", Json::Str("json_schema".into())),
            ("json_schema", Json::obj(vec![
                ("name", Json::Str(fmt.get("name").and_then(|x| x.as_str()).unwrap_or("response").into())),
                ("strict", Json::Bool(fmt.get("strict").and_then(|x| x.as_bool()).unwrap_or(true))),
                ("schema", fmt.get("schema").cloned().unwrap_or_else(|| Json::obj(vec![]))),
            ])),
        ]))
    } else if ty == "json_object" {
        Some(Json::obj(vec![("type", Json::Str("json_object".into()))]))
    } else {
        None
    }
}

fn build_response_object(
    state: &AppState,
    resp_id: &str,
    model: &str,
    created_at: i64,
    background: bool,
    res: &ChatExecResult,
) -> Json {
    let mut output: Vec<Json> = Vec::new();
    if !res.reasoning.is_empty() {
        output.push(Json::obj(vec![
            ("id", Json::Str(state.next_id("rs"))),
            ("type", Json::Str("reasoning".into())),
            ("summary", Json::Arr(vec![Json::obj(vec![
                ("type", Json::Str("summary_text".into())),
                ("text", Json::Str(res.reasoning.clone())),
            ])])),
        ]));
    }
    if !res.content.is_empty() || res.tool_calls.is_empty() {
        output.push(Json::obj(vec![
            ("id", Json::Str(state.next_id("msg"))),
            ("type", Json::Str("message".into())),
            ("status", Json::Str("completed".into())),
            ("role", Json::Str("assistant".into())),
            ("content", Json::Arr(vec![Json::obj(vec![
                ("type", Json::Str("output_text".into())),
                ("text", Json::Str(res.content.clone())),
                ("annotations", Json::Arr(vec![])),
            ])])),
        ]));
    }
    for tc in &res.tool_calls {
        let cid = tc.get("id").and_then(|x| x.as_str()).unwrap_or("call_0");
        let f = tc.get("function").unwrap_or(tc);
        let name = f.get("name").and_then(|x| x.as_str()).unwrap_or("");
        let args = f.get("arguments").and_then(|x| x.as_str()).unwrap_or("{}");
        output.push(Json::obj(vec![
            ("id", Json::Str(state.next_id("fc"))),
            ("type", Json::Str("function_call".into())),
            ("status", Json::Str("completed".into())),
            ("call_id", Json::Str(cid.into())),
            ("name", Json::Str(name.into())),
            ("arguments", Json::Str(args.into())),
        ]));
    }
    let status = if res.finish_reason == "length" { "incomplete" } else { "completed" };
    let mut fields = vec![
        ("id", Json::Str(resp_id.to_string())),
        ("object", Json::Str("response".into())),
        ("created_at", Json::Num(created_at as f64)),
        ("status", Json::Str(status.into())),
        ("model", Json::Str(model.to_string())),
        ("background", Json::Bool(background)),
        ("output", Json::Arr(output)),
        ("output_text", Json::Str(res.content.clone())),
        ("usage", Json::obj(vec![
            ("input_tokens", Json::Num(res.prompt_tokens as f64)),
            ("output_tokens", Json::Num(res.completion_tokens as f64)),
            ("total_tokens", Json::Num((res.prompt_tokens + res.completion_tokens) as f64)),
        ])),
    ];
    if status == "incomplete" {
        fields.push(("incomplete_details", Json::obj(vec![("reason", Json::Str("max_output_tokens".into()))])));
    }
    Json::obj(fields)
}

fn handle_responses_create(state: &Arc<AppState>, req: &HttpRequest, stream: &mut TcpStream) {
    let body_str = match std::str::from_utf8(&req.body) {
        Ok(s) => s,
        Err(_) => { write_error(stream, 400, "Bad Request", "invalid UTF-8", "invalid_request_error"); return; }
    };
    let body = match parse_json(body_str) {
        Ok(j) => j,
        Err(e) => { write_error(stream, 400, "Bad Request", &format!("invalid JSON: {e}"), "invalid_request_error"); return; }
    };

    let model = body.get("model").and_then(|v| v.as_str()).unwrap_or(&state.cfg.served_model).to_string();
    let store = body.get("store").and_then(|v| v.as_bool()).unwrap_or(true);
    let background = body.get("background").and_then(|v| v.as_bool()).unwrap_or(false);
    let is_stream = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let max_tokens = body.get("max_output_tokens").and_then(|v| v.as_usize()).unwrap_or(4096).max(1);
    let temperature = body.get("temperature").and_then(|v| v.as_f64()).unwrap_or(0.6) as f32;
    let top_p = body.get("top_p").and_then(|v| v.as_f64()).unwrap_or(0.95) as f32;
    let seed = body.get("seed").and_then(|v| v.as_i64()).map(|x| x as u64);
    let (thinking, reasoning_effort) = resolve_thinking_and_effort(&body, state.cfg.default_thinking);

    let mut messages: Vec<Json> = Vec::new();
    if let Some(prev_id) = body.get("previous_response_id").and_then(|v| v.as_str()) {
        let map = state.responses.lock().unwrap();
        let Some(prev) = map.get(prev_id) else {
            write_error(stream, 404, "Not Found", "previous_response_id not found", "invalid_request_error");
            return;
        };
        messages.extend(prev.messages.clone());
    }
    if let Some(inst) = body.get("instructions").and_then(|v| v.as_str()) {
        if !inst.is_empty() {
            if messages.first().and_then(|m| m.get("role")).and_then(|r| r.as_str()) == Some("system") {
                messages[0] = Json::obj(vec![("role", Json::Str("system".into())), ("content", Json::Str(inst.into()))]);
            } else {
                messages.insert(0, Json::obj(vec![("role", Json::Str("system".into())), ("content", Json::Str(inst.into()))]));
            }
        }
    }
    messages.extend(responses_input_to_messages(body.get("input")));

    let tools = responses_tools_to_chat(body.get("tools").and_then(|v| v.as_arr()));
    let tool_choice = body.get("tool_choice").cloned();
    let response_format = responses_text_format_to_rf(&body);

    let spec = ChatExecSpec {
        model: model.clone(),
        messages: messages.clone(),
        tools,
        tool_choice,
        response_format,
        thinking,
        reasoning_effort,
        params: SamplingParams { temperature, top_p, max_tokens, seed },
        stops: Vec::new(),
    };

    let resp_id = state.next_id("resp");
    let created_at = now_unix();
    let cancel = Arc::new(AtomicBool::new(false));

    if background {
        let initial = Json::obj(vec![
            ("id", Json::Str(resp_id.clone())),
            ("object", Json::Str("response".into())),
            ("created_at", Json::Num(created_at as f64)),
            ("status", Json::Str("queued".into())),
            ("model", Json::Str(model.clone())),
            ("background", Json::Bool(true)),
            ("output", Json::Arr(vec![])),
            ("output_text", Json::Str(String::new())),
        ]);
        {
            let mut map = state.responses.lock().unwrap();
            map.insert(resp_id.clone(), StoredResponse {
                id: resp_id.clone(),
                status: "queued".into(),
                model: model.clone(),
                created_at,
                background: true,
                messages: messages.clone(),
                body: initial.clone(),
                cancel: cancel.clone(),
            });
        }
        let st_clone = state.clone();
        let rid = resp_id.clone();
        thread::spawn(move || {
            {
                let mut map = st_clone.responses.lock().unwrap();
                if let Some(entry) = map.get_mut(&rid) {
                    entry.status = "in_progress".into();
                }
            }
            match run_chat_blocking(&st_clone, &spec, cancel) {
                Ok(res) => {
                    let mut hist = messages;
                    let mut asst = vec![
                        ("role", Json::Str("assistant".into())),
                        ("content", if res.content.is_empty() && !res.tool_calls.is_empty() { Json::Null } else { Json::Str(res.content.clone()) }),
                    ];
                    if !res.tool_calls.is_empty() { asst.push(("tool_calls", Json::Arr(res.tool_calls.clone()))); }
                    hist.push(Json::obj(asst));
                    let obj = build_response_object(&st_clone, &rid, &model, created_at, true, &res);
                    let mut map = st_clone.responses.lock().unwrap();
                    if let Some(entry) = map.get_mut(&rid) {
                        entry.status = "completed".into();
                        entry.messages = hist;
                        entry.body = obj;
                    }
                }
                Err(e) => {
                    let err_obj = Json::obj(vec![
                        ("id", Json::Str(rid.clone())),
                        ("object", Json::Str("response".into())),
                        ("created_at", Json::Num(created_at as f64)),
                        ("status", Json::Str("failed".into())),
                        ("model", Json::Str(model)),
                        ("background", Json::Bool(true)),
                        ("error", Json::obj(vec![("message", Json::Str(e))])),
                    ]);
                    let mut map = st_clone.responses.lock().unwrap();
                    if let Some(entry) = map.get_mut(&rid) {
                        entry.status = "failed".into();
                        entry.body = err_obj;
                    }
                }
            }
        });
        write_json_resp(stream, 200, "OK", &initial);
        return;
    }

    if !is_stream {
        match run_chat_blocking(state, &spec, cancel) {
            Ok(res) => {
                let mut hist = messages;
                let mut asst = vec![
                    ("role", Json::Str("assistant".into())),
                    ("content", if res.content.is_empty() && !res.tool_calls.is_empty() { Json::Null } else { Json::Str(res.content.clone()) }),
                ];
                if !res.tool_calls.is_empty() { asst.push(("tool_calls", Json::Arr(res.tool_calls.clone()))); }
                hist.push(Json::obj(asst));
                let obj = build_response_object(state, &resp_id, &model, created_at, false, &res);
                if store {
                    let mut map = state.responses.lock().unwrap();
                    map.insert(resp_id.clone(), StoredResponse {
                        id: resp_id,
                        status: "completed".into(),
                        model,
                        created_at,
                        background: false,
                        messages: hist,
                        body: obj.clone(),
                        cancel: Arc::new(AtomicBool::new(false)),
                    });
                }
                write_json_resp(stream, 200, "OK", &obj);
            }
            Err(e) => write_error(stream, 400, "Bad Request", &e, "invalid_request_error"),
        }
        return;
    }

    // Streaming Responses SSE
    let rendered = render_chat_prompt(
        &spec.messages,
        spec.tools.as_deref(),
        spec.tool_choice.as_ref(),
        spec.response_format.as_ref(),
        spec.thinking,
        spec.reasoning_effort.as_deref(),
    );
    let mut prompt_ids = state.tok.encode(&rendered.prompt);
    if prompt_ids.is_empty() { prompt_ids.push(state.tok.bos_id); }
    let prompt_tokens = prompt_ids.len();
    if prompt_tokens >= state.sched.max_seq_len.saturating_sub(16) {
        write_error(stream, 400, "Bad Request", "prompt exceeds max_model_len", "invalid_request_error");
        return;
    }

    if begin_sse(stream).is_err() { return; }

    let base_resp = |st: &str| Json::obj(vec![
        ("id", Json::Str(resp_id.clone())),
        ("object", Json::Str("response".into())),
        ("created_at", Json::Num(created_at as f64)),
        ("status", Json::Str(st.into())),
        ("model", Json::Str(model.clone())),
        ("output", Json::Arr(vec![])),
    ]);
    let _ = send_sse_event(stream, "response.created", &Json::obj(vec![("type", Json::Str("response.created".into())), ("response", base_resp("in_progress"))]).to_json_string());
    let _ = send_sse_event(stream, "response.in_progress", &Json::obj(vec![("type", Json::Str("response.in_progress".into())), ("response", base_resp("in_progress"))]).to_json_string());

    let msg_item_id = state.next_id("msg");
    let mut msg_opened = false;
    let rx = state.sched.submit(prompt_ids, spec.params.clone(), cancel.clone());
    let mut dec = StreamDecoder::new();
    let mut parser = DeepSeekV4Parser::new(rendered.thinking_enabled, spec.tools.as_deref());
    let mut evs = Vec::new();
    if let Some(ref pfx) = rendered.forced_prefix { parser.push(pfx, &mut evs); }

    let mut content = String::new();
    let mut reasoning = String::new();
    let mut tool_calls: Vec<Json> = Vec::new();
    let mut finish_reason = "stop".to_string();
    let mut completion_tokens = 0usize;

    let mut handle_evs = |stream: &mut TcpStream, evs: &mut Vec<ParseEvent>| -> bool {
        for ev in evs.drain(..) {
            match ev {
                ParseEvent::ReasoningDelta(s) => reasoning.push_str(&s),
                ParseEvent::TextDelta(s) => {
                    if !msg_opened {
                        msg_opened = true;
                        let item = Json::obj(vec![
                            ("id", Json::Str(msg_item_id.clone())),
                            ("type", Json::Str("message".into())),
                            ("status", Json::Str("in_progress".into())),
                            ("role", Json::Str("assistant".into())),
                            ("content", Json::Arr(vec![])),
                        ]);
                        let _ = send_sse_event(stream, "response.output_item.added", &Json::obj(vec![
                            ("type", Json::Str("response.output_item.added".into())),
                            ("output_index", Json::Num(0.0)),
                            ("item", item),
                        ]).to_json_string());
                    }
                    content.push_str(&s);
                    let ev_json = Json::obj(vec![
                        ("type", Json::Str("response.output_text.delta".into())),
                        ("item_id", Json::Str(msg_item_id.clone())),
                        ("output_index", Json::Num(0.0)),
                        ("content_index", Json::Num(0.0)),
                        ("delta", Json::Str(s)),
                    ]);
                    if send_sse_event(stream, "response.output_text.delta", &ev_json.to_json_string()).is_err() {
                        return false;
                    }
                }
                ParseEvent::ToolCall { id: cid, name, arguments, .. } => {
                    tool_calls.push(Json::obj(vec![
                        ("id", Json::Str(cid)),
                        ("type", Json::Str("function".into())),
                        ("function", Json::obj(vec![
                            ("name", Json::Str(name)),
                            ("arguments", Json::Str(arguments)),
                        ])),
                    ]));
                }
            }
        }
        true
    };

    if !handle_evs(stream, &mut evs) { cancel.store(true, Ordering::Relaxed); return; }
    for msg in rx {
        match msg {
            TokenMsg::Token(tid) => {
                completion_tokens += 1;
                let s = dec.push(&state.tok, tid);
                if !s.is_empty() {
                    parser.push(&s, &mut evs);
                    if !handle_evs(stream, &mut evs) {
                        cancel.store(true, Ordering::Relaxed);
                        return;
                    }
                }
            }
            TokenMsg::Done { finish_reason: fr, completion_tokens: ct, .. } => {
                finish_reason = fr.to_string();
                completion_tokens = ct;
                break;
            }
            TokenMsg::Error(_) => break,
        }
    }
    let rem = dec.finish();
    if !rem.is_empty() { parser.push(&rem, &mut evs); }
    parser.finish(&mut evs);
    let _ = handle_evs(stream, &mut evs);

    if msg_opened {
        let _ = send_sse_event(stream, "response.output_text.done", &Json::obj(vec![
            ("type", Json::Str("response.output_text.done".into())),
            ("item_id", Json::Str(msg_item_id)),
            ("output_index", Json::Num(0.0)),
            ("content_index", Json::Num(0.0)),
            ("text", Json::Str(content.clone())),
        ]).to_json_string());
    }
    if !tool_calls.is_empty() { finish_reason = "tool_calls".into(); }
    let res = ChatExecResult { content, reasoning, tool_calls, finish_reason, prompt_tokens, completion_tokens };
    let final_obj = build_response_object(state, &resp_id, &model, created_at, false, &res);
    if store {
        let mut hist = messages;
        let mut asst = vec![
            ("role", Json::Str("assistant".into())),
            ("content", if res.content.is_empty() && !res.tool_calls.is_empty() { Json::Null } else { Json::Str(res.content) }),
        ];
        if !res.tool_calls.is_empty() { asst.push(("tool_calls", Json::Arr(res.tool_calls))); }
        hist.push(Json::obj(asst));
        let mut map = state.responses.lock().unwrap();
        map.insert(resp_id.clone(), StoredResponse {
            id: resp_id,
            status: "completed".into(),
            model,
            created_at,
            background: false,
            messages: hist,
            body: final_obj.clone(),
            cancel: Arc::new(AtomicBool::new(false)),
        });
    }
    let _ = send_sse_event(stream, "response.completed", &Json::obj(vec![
        ("type", Json::Str("response.completed".into())),
        ("response", final_obj),
    ]).to_json_string());
    end_chunked(stream);
}

fn handle_connection(state: Arc<AppState>, mut stream: TcpStream) {
    let req = match read_http_request(&mut stream) {
        Ok(r) => r,
        Err(_) => return,
    };

    if req.method == "OPTIONS" {
        write_response(&mut stream, 204, "No Content", "text/plain", b"");
        return;
    }

    if req.method == "GET" && (req.path == "/health" || req.path == "/healthz") {
        write_json_resp(&mut stream, 200, "OK", &Json::obj(vec![("status", Json::Str("ok".into()))]));
        return;
    }

    if req.method == "GET" && req.path == "/metrics" {
        let m = &state.sched.metrics;
        let mdl = &state.cfg.served_model;
        let l = lf();
        let mut body = String::with_capacity(256);
        body.push_str("# TYPE vllm:generation_tokens_total counter");
        body.push_str(l);
        body.push_str("vllm:generation_tokens_total{model_name=");
        crate::json::write_json_str(&mut body, mdl);
        body.push_str(&format!("}} {}{l}", m.gen_tokens_total.load(Ordering::Relaxed)));
        body.push_str("# TYPE vllm:prompt_tokens_total counter");
        body.push_str(l);
        body.push_str("vllm:prompt_tokens_total{model_name=");
        crate::json::write_json_str(&mut body, mdl);
        body.push_str(&format!("}} {}{l}", m.prompt_tokens_total.load(Ordering::Relaxed)));
        body.push_str("# TYPE vllm:num_requests_running gauge");
        body.push_str(l);
        body.push_str("vllm:num_requests_running{model_name=");
        crate::json::write_json_str(&mut body, mdl);
        body.push_str(&format!("}} {}{l}", m.num_running.load(Ordering::Relaxed)));
        body.push_str("# TYPE vllm:num_requests_waiting gauge");
        body.push_str(l);
        body.push_str("vllm:num_requests_waiting{model_name=");
        crate::json::write_json_str(&mut body, mdl);
        body.push_str(&format!("}} {}{l}", m.num_waiting.load(Ordering::Relaxed)));
        write_response(&mut stream, 200, "OK", "text/plain; version=0.0.4; charset=utf-8", body.as_bytes());
        return;
    }

    if !check_auth(&state, &req) {
        write_error(&mut stream, 401, "Unauthorized", "Unauthorized", "invalid_request_error");
        return;
    }

    if req.method == "GET" && req.path == "/v1/models" {
        let obj = Json::obj(vec![
            ("object", Json::Str("list".into())),
            ("data", Json::Arr(vec![Json::obj(vec![
                ("id", Json::Str(state.cfg.served_model.clone())),
                ("object", Json::Str("model".into())),
                ("created", Json::Num(now_unix() as f64)),
                ("owned_by", Json::Str("deepseek".into())),
                ("max_model_len", Json::Num(state.sched.max_seq_len as f64)),
            ])])),
        ]);
        write_json_resp(&mut stream, 200, "OK", &obj);
        return;
    }

    if req.method == "POST" && req.path == "/v1/chat/completions" {
        handle_chat_completions(&state, &req, &mut stream);
        return;
    }

    if req.method == "POST" && req.path == "/v1/responses" {
        handle_responses_create(&state, &req, &mut stream);
        return;
    }

    if let Some(rest) = req.path.strip_prefix("/v1/responses/") {
        if let Some(rid) = rest.strip_suffix("/cancel") {
            if req.method == "POST" {
                let mut map = state.responses.lock().unwrap();
                if let Some(entry) = map.get_mut(rid) {
                    entry.cancel.store(true, Ordering::Relaxed);
                    entry.status = "cancelled".into();
                    let resp = Json::obj(vec![
                        ("id", Json::Str(entry.id.clone())),
                        ("object", Json::Str("response".into())),
                        ("status", Json::Str("cancelled".into())),
                    ]);
                    write_json_resp(&mut stream, 200, "OK", &resp);
                } else {
                    write_error(&mut stream, 404, "Not Found", "response not found", "invalid_request_error");
                }
                return;
            }
        } else {
            let rid = rest;
            if req.method == "GET" {
                let map = state.responses.lock().unwrap();
                if let Some(entry) = map.get(rid) {
                    write_json_resp(&mut stream, 200, "OK", &entry.body);
                } else {
                    write_error(&mut stream, 404, "Not Found", "response not found", "invalid_request_error");
                }
                return;
            } else if req.method == "DELETE" {
                let mut map = state.responses.lock().unwrap();
                if map.remove(rid).is_some() {
                    let resp = Json::obj(vec![
                        ("id", Json::Str(rid.into())),
                        ("object", Json::Str("response.deleted".into())),
                        ("deleted", Json::Bool(true)),
                    ]);
                    write_json_resp(&mut stream, 200, "OK", &resp);
                } else {
                    write_error(&mut stream, 404, "Not Found", "response not found", "invalid_request_error");
                }
                return;
            }
        }
    }

    write_error(&mut stream, 404, "Not Found", &format!("unknown route {} {}", req.method, req.path), "invalid_request_error");
}

pub fn run_http_server(state: Arc<AppState>) -> Result<(), String> {
    let addr = format!("{}:{}", state.cfg.host, state.cfg.port);
    let listener = TcpListener::bind(&addr).map_err(|e| format!("bind {addr}: {e}"))?;
    eprintln!("[server] listening on http://{addr} (model={})", state.cfg.served_model);
    for conn in listener.incoming() {
        match conn {
            Ok(stream) => {
                let _ = stream.set_nodelay(true);
                let st = state.clone();
                thread::spawn(move || handle_connection(st, stream));
            }
            Err(e) => {
                eprintln!("[server] accept error: {e}");
            }
        }
    }
    Ok(())
}
