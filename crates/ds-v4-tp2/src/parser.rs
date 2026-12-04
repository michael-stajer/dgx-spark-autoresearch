use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::json::{parse_json, Json};

const THINK_START: &str = "<think>";
const THINK_END: &str = "</think>";
const TOOL_START: &str = "<｜DSML｜tool_calls>";
const TOOL_END: &str = "</｜DSML｜tool_calls>";
const INVOKE_PREFIX: &str = "<｜DSML｜invoke name=\"";
const INVOKE_END: &str = "</｜DSML｜invoke>";
const PARAM_PREFIX: &str = "<｜DSML｜parameter ";
const PARAM_END: &str = "</｜DSML｜parameter>";

static CALL_ID_SEQ: AtomicU64 = AtomicU64::new(1);

fn next_call_id() -> String {
    let n = CALL_ID_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("call_{n:012x}")
}

#[derive(Debug, Clone)]
pub enum ParseEvent {
    ReasoningDelta(String),
    TextDelta(String),
    ToolCall {
        index: usize,
        id: String,
        name: String,
        arguments: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Reasoning,
    Content,
    ToolPreamble,
    ToolName,
    ToolArgs,
    ToolBetween,
}

/// Incremental streaming parser for DeepSeek-V4-0731 `<think>...</think>` + `<｜DSML｜tool_calls>` output.
pub struct DeepSeekV4Parser {
    state: State,
    buf: String,
    cur_name: String,
    cur_raw_args: String,
    tool_index: usize,
    tool_props: HashMap<String, Vec<String>>,
}

fn trailing_partial_len(buf: &str, delims: &[&str]) -> usize {
    let mut best = 0usize;
    let b = buf.as_bytes();
    for &d in delims {
        let db = d.as_bytes();
        let max_k = b.len().min(db.len().saturating_sub(1));
        for k in (best + 1..=max_k).rev() {
            if &b[b.len() - k..] == &db[..k] {
                best = k;
                break;
            }
        }
    }
    best
}

fn find_earliest<'a>(buf: &str, delims: &[&'a str]) -> Option<(usize, &'a str)> {
    let mut best: Option<(usize, &'a str)> = None;
    for &d in delims {
        if let Some(pos) = buf.find(d) {
            if best.map_or(true, |(bp, _)| pos < bp) {
                best = Some((pos, d));
            }
        }
    }
    best
}

fn extract_attr(header: &str, attr: &str) -> Option<String> {
    let pat = format!("{attr}=\"");
    let start = header.find(&pat)? + pat.len();
    let end = header[start..].find('"')?;
    Some(header[start..start + end].to_string())
}

fn convert_dsml_args(raw: &str, allowed_props: Option<&[String]>) -> String {
    let mut params: HashMap<String, Json> = HashMap::new();
    let mut pos = 0usize;
    while let Some(rel) = raw[pos..].find(PARAM_PREFIX) {
        let start = pos + rel + PARAM_PREFIX.len();
        let Some(gt_rel) = raw[start..].find('>') else { break };
        let header = &raw[start..start + gt_rel];
        let val_start = start + gt_rel + 1;
        let Some(end_rel) = raw[val_start..].find(PARAM_END) else { break };
        let value = &raw[val_start..val_start + end_rel];
        pos = val_start + end_rel + PARAM_END.len();

        let name = extract_attr(header, "name").unwrap_or_default();
        let is_str = extract_attr(header, "string").map(|s| s == "true").unwrap_or(true);
        if name.is_empty() { continue; }
        if is_str {
            params.insert(name, Json::Str(value.to_string()));
        } else {
            let trimmed = value.trim();
            match parse_json(trimmed) {
                Ok(v) => { params.insert(name, v); }
                Err(_) => { params.insert(name, Json::Str(value.to_string())); }
            }
        }
    }

    if let Some(allowed) = allowed_props {
        if params.len() == 1 {
            for wrapper in ["arguments", "input"] {
                if params.contains_key(wrapper) && !allowed.iter().any(|k| k == wrapper) {
                    if let Some(inner_val) = params.get(wrapper) {
                        let parsed = if let Some(s) = inner_val.as_str() {
                            parse_json(s).ok()
                        } else {
                            Some(inner_val.clone())
                        };
                        if let Some(Json::Obj(inner_map)) = parsed {
                            if inner_map.keys().all(|k| allowed.iter().any(|a| a == k)) {
                                return Json::Obj(inner_map).to_json_string();
                            }
                        }
                    }
                }
            }
        }
    }

    Json::Obj(params).to_json_string()
}

impl DeepSeekV4Parser {
    pub fn new(thinking_enabled: bool, tools: Option<&[Json]>) -> Self {
        let mut tool_props = HashMap::new();
        if let Some(ts) = tools {
            for t in ts {
                let f = t.get("function").unwrap_or(t);
                if let Some(name) = f.get("name").and_then(|v| v.as_str()) {
                    if let Some(props) = f.get("parameters").and_then(|p| p.get("properties")).and_then(|p| p.as_obj()) {
                        tool_props.insert(name.to_string(), props.keys().cloned().collect());
                    }
                }
            }
        }
        Self {
            state: if thinking_enabled { State::Reasoning } else { State::Content },
            buf: String::with_capacity(512),
            cur_name: String::new(),
            cur_raw_args: String::new(),
            tool_index: 0,
            tool_props,
        }
    }

    pub fn push(&mut self, chunk: &str, out: &mut Vec<ParseEvent>) {
        if chunk.is_empty() { return; }
        self.buf.push_str(chunk);
        self.drain(false, out);
    }

    pub fn finish(&mut self, out: &mut Vec<ParseEvent>) {
        self.drain(true, out);
    }

    fn emit_current_tool(&mut self, out: &mut Vec<ParseEvent>) {
        let name = std::mem::take(&mut self.cur_name).trim().to_string();
        let raw = std::mem::take(&mut self.cur_raw_args);
        if !name.is_empty() {
            let allowed = self.tool_props.get(&name).map(|v| v.as_slice());
            let arguments = convert_dsml_args(&raw, allowed);
            out.push(ParseEvent::ToolCall {
                index: self.tool_index,
                id: next_call_id(),
                name,
                arguments,
            });
            self.tool_index += 1;
        }
    }

    fn drain(&mut self, eof: bool, out: &mut Vec<ParseEvent>) {
        loop {
            match self.state {
                State::Reasoning => {
                    let delims = [THINK_END, THINK_START, TOOL_START];
                    if let Some((pos, d)) = find_earliest(&self.buf, &delims) {
                        if pos > 0 {
                            out.push(ParseEvent::ReasoningDelta(self.buf[..pos].to_string()));
                        }
                        self.buf.drain(..pos + d.len());
                        match d {
                            THINK_END => { self.state = State::Content; }
                            TOOL_START => { self.state = State::ToolPreamble; }
                            _ => {}
                        }
                    } else if eof {
                        if !self.buf.is_empty() {
                            out.push(ParseEvent::ReasoningDelta(std::mem::take(&mut self.buf)));
                        }
                        break;
                    } else {
                        let hold = trailing_partial_len(&self.buf, &delims);
                        let emit_len = self.buf.len() - hold;
                        if emit_len > 0 {
                            out.push(ParseEvent::ReasoningDelta(self.buf[..emit_len].to_string()));
                            self.buf.drain(..emit_len);
                        }
                        break;
                    }
                }
                State::Content => {
                    let delims = [TOOL_START, THINK_START, THINK_END];
                    if let Some((pos, d)) = find_earliest(&self.buf, &delims) {
                        if pos > 0 {
                            out.push(ParseEvent::TextDelta(self.buf[..pos].to_string()));
                        }
                        self.buf.drain(..pos + d.len());
                        match d {
                            TOOL_START => { self.state = State::ToolPreamble; }
                            THINK_START => { self.state = State::Reasoning; }
                            _ => {}
                        }
                    } else if eof {
                        if !self.buf.is_empty() {
                            out.push(ParseEvent::TextDelta(std::mem::take(&mut self.buf)));
                        }
                        break;
                    } else {
                        let hold = trailing_partial_len(&self.buf, &delims);
                        let emit_len = self.buf.len() - hold;
                        if emit_len > 0 {
                            out.push(ParseEvent::TextDelta(self.buf[..emit_len].to_string()));
                            self.buf.drain(..emit_len);
                        }
                        break;
                    }
                }
                State::ToolPreamble | State::ToolBetween => {
                    let delims = [INVOKE_PREFIX, TOOL_END];
                    if let Some((pos, d)) = find_earliest(&self.buf, &delims) {
                        self.buf.drain(..pos + d.len());
                        if d == INVOKE_PREFIX {
                            self.cur_name.clear();
                            self.cur_raw_args.clear();
                            self.state = State::ToolName;
                        } else {
                            self.state = State::Content;
                        }
                    } else if eof {
                        self.buf.clear();
                        break;
                    } else {
                        break;
                    }
                }
                State::ToolName => {
                    if let Some(pos) = self.buf.find("\">") {
                        self.cur_name.push_str(&self.buf[..pos]);
                        self.buf.drain(..pos + 2);
                        self.state = State::ToolArgs;
                    } else if eof {
                        self.buf.clear();
                        break;
                    } else {
                        break;
                    }
                }
                State::ToolArgs => {
                    let delims = [INVOKE_END, TOOL_END];
                    if let Some((pos, d)) = find_earliest(&self.buf, &delims) {
                        self.cur_raw_args.push_str(&self.buf[..pos]);
                        self.buf.drain(..pos + d.len());
                        self.emit_current_tool(out);
                        self.state = if d == INVOKE_END { State::ToolBetween } else { State::Content };
                    } else if eof {
                        self.cur_raw_args.push_str(&std::mem::take(&mut self.buf));
                        self.emit_current_tool(out);
                        self.state = State::Content;
                        break;
                    } else {
                        break;
                    }
                }
            }
        }
    }

    pub fn has_tool_calls(&self) -> bool {
        self.tool_index > 0
    }
}
