use std::collections::HashMap;
use std::fmt::Write as _;

use crate::json::{parse_json, Json};

pub const BOS_TOKEN: &str = "<｜begin▁of▁sentence｜>";
pub const EOS_TOKEN: &str = "<｜end▁of▁sentence｜>";
pub const THINK_START: &str = "<think>";
pub const THINK_END: &str = "</think>";
pub const DSML_TOKEN: &str = "｜DSML｜";
pub const USER_SP: &str = "<｜User｜>";
pub const ASSISTANT_SP: &str = "<｜Assistant｜>";

const REASONING_EFFORT_MAX: &str =
    "Reasoning Effort: Absolute maximum with no shortcuts permitted.\n\
You MUST be very thorough in your thinking and comprehensively decompose the problem to resolve the root cause, rigorously stress-testing your logic against all potential paths, edge cases, and adversarial scenarios.\n\
Explicitly write out your entire deliberation process, documenting every intermediate step, considered alternative, and rejected hypothesis to ensure absolutely no assumption is left unchecked.\n\n";

fn render_tools_section(tools: &[Json]) -> String {
    let mut schemas = String::new();
    for (i, tool) in tools.iter().enumerate() {
        let f = tool.get("function").unwrap_or(tool);
        if i > 0 { schemas.push('\n'); }
        schemas.push_str(&f.to_json_string());
    }
    format!(
        "## Tools\n\n\
You have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<{dsml}tool_calls>\" block like the following:\n\n\
<{dsml}tool_calls>\n\
<{dsml}invoke name=\"$TOOL_NAME\">\n\
<{dsml}parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</{dsml}parameter>\n\
...\n\
</{dsml}invoke>\n\
<{dsml}invoke name=\"$TOOL_NAME2\">\n\
...\n\
</{dsml}invoke>\n\
</{dsml}tool_calls>\n\n\
String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n\
If thinking_mode is enabled (triggered by {ts}), you MUST output your complete reasoning inside {ts}...{te} BEFORE any tool calls or final response.\n\n\
Otherwise, output directly after {te} with tool calls or final response.\n\n\
### Available Tool Schemas\n\n\
{schemas}\n\n\
You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n",
        dsml = DSML_TOKEN,
        ts = THINK_START,
        te = THINK_END,
        schemas = schemas,
    )
}

fn encode_args_to_dsml(args_val: &Json) -> String {
    let parsed_owned;
    let obj = if let Some(s) = args_val.as_str() {
        parsed_owned = parse_json(s).ok();
        parsed_owned.as_ref().and_then(|j| j.as_obj())
    } else {
        args_val.as_obj()
    };
    let Some(map) = obj else { return String::new() };
    let mut keys: Vec<&String> = map.keys().collect();
    keys.sort();
    let mut out = String::new();
    for (i, k) in keys.iter().enumerate() {
        if i > 0 { out.push('\n'); }
        let v = &map[*k];
        if let Some(s) = v.as_str() {
            let _ = write!(out, "<{DSML_TOKEN}parameter name=\"{k}\" string=\"true\">{s}</{DSML_TOKEN}parameter>");
        } else {
            let j = v.to_json_string();
            let _ = write!(out, "<{DSML_TOKEN}parameter name=\"{k}\" string=\"false\">{j}</{DSML_TOKEN}parameter>");
        }
    }
    out
}

pub fn extract_text_content(val: Option<&Json>) -> String {
    let Some(v) = val else { return String::new() };
    if let Some(s) = v.as_str() {
        return s.to_string();
    }
    if let Some(arr) = v.as_arr() {
        let mut out = String::new();
        for item in arr {
            if let Some(s) = item.as_str() {
                out.push_str(s);
            } else if let Some(t) = item.get("text").and_then(|x| x.as_str()) {
                out.push_str(t);
            }
        }
        return out;
    }
    String::new()
}

#[derive(Clone)]
struct NormMsg {
    role: String,
    content: String,
    reasoning: Option<String>,
    tool_calls: Vec<Json>,
    content_blocks: Vec<Block>,
    tools: Vec<Json>,
    response_format: Option<Json>,
}

#[derive(Clone)]
enum Block {
    Text(String),
    ToolResult { tool_use_id: String, content: String },
}

pub struct RenderedPrompt {
    pub prompt: String,
    pub thinking_enabled: bool,
    pub forced_prefix: Option<String>,
}

/// Faithful port of vLLM `deepseek_v4_encoding.py` + `vllm/tokenizers/deepseek_v4.py`.
pub fn render_chat_prompt(
    messages: &[Json],
    tools: Option<&[Json]>,
    tool_choice: Option<&Json>,
    response_format: Option<&Json>,
    thinking: bool,
    reasoning_effort: Option<&str>,
) -> RenderedPrompt {
    let mut active_tools: Vec<Json> = tools.map(|t| t.to_vec()).unwrap_or_default();
    let mut forced_tool_name: Option<String> = None;
    let mut require_tool = false;
    if let Some(tc) = tool_choice {
        if let Some(s) = tc.as_str() {
            match s {
                "none" => { active_tools.clear(); }
                "required" => { require_tool = true; }
                _ => {}
            }
        } else if let Some(name) = tc.get("function").and_then(|f| f.get("name")).and_then(|n| n.as_str()) {
            forced_tool_name = Some(name.to_string());
        } else if let Some(name) = tc.get("name").and_then(|n| n.as_str()) {
            forced_tool_name = Some(name.to_string());
        }
    }

    let mut raw_msgs: Vec<NormMsg> = Vec::with_capacity(messages.len() + 1);
    let mut has_sys = false;
    for m in messages {
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user").to_string();
        if role == "system" { has_sys = true; }
        let content = extract_text_content(m.get("content"));
        let reasoning = m.get("reasoning_content")
            .or_else(|| m.get("reasoning"))
            .and_then(|r| r.as_str())
            .map(|s| s.to_string());
        let tool_calls = m.get("tool_calls")
            .and_then(|v| v.as_arr())
            .map(|a| a.to_vec())
            .unwrap_or_default();
        let tool_call_id = m.get("tool_call_id").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let mut content_blocks = Vec::new();
        if role == "tool" {
            content_blocks.push(Block::ToolResult { tool_use_id: tool_call_id, content: content.clone() });
        }
        raw_msgs.push(NormMsg {
            role,
            content,
            reasoning,
            tool_calls,
            content_blocks,
            tools: Vec::new(),
            response_format: None,
        });
    }

    let rf_schema: Option<Json> = response_format.and_then(|rf| {
        let ty = rf.get("type").and_then(|v| v.as_str()).unwrap_or("");
        if ty == "json_schema" {
            rf.get("json_schema").and_then(|js| js.get("schema")).cloned().or_else(|| Some(rf.clone()))
        } else if ty == "json_object" {
            Some(Json::obj(vec![("type", Json::Str("object".into()))]))
        } else {
            None
        }
    });

    if !active_tools.is_empty() || rf_schema.is_some() || forced_tool_name.is_some() || require_tool {
        if !has_sys {
            raw_msgs.insert(0, NormMsg {
                role: "system".into(),
                content: String::new(),
                reasoning: None,
                tool_calls: Vec::new(),
                content_blocks: Vec::new(),
                tools: Vec::new(),
                response_format: None,
            });
        }
        if let Some(sys) = raw_msgs.iter_mut().find(|m| m.role == "system") {
            sys.tools = active_tools.clone();
            sys.response_format = rf_schema.clone();
            if let Some(ref fname) = forced_tool_name {
                if !sys.content.is_empty() { sys.content.push('\n'); }
                let _ = write!(
                    sys.content,
                    "You MUST invoke the tool `{fname}` using a <{DSML_TOKEN}tool_calls> block and not answer in plain text."
                );
            } else if require_tool {
                if !sys.content.is_empty() { sys.content.push('\n'); }
                let _ = write!(
                    sys.content,
                    "You MUST invoke one of the available tools using a <{DSML_TOKEN}tool_calls> block."
                );
            }
        }
    }

    let mut merged: Vec<NormMsg> = Vec::with_capacity(raw_msgs.len());
    for m in raw_msgs {
        if m.role == "tool" {
            let blk = m.content_blocks.into_iter().next().unwrap();
            if let Some(last) = merged.last_mut() {
                if last.role == "user" && !last.content_blocks.is_empty() {
                    last.content_blocks.push(blk);
                    continue;
                }
            }
            merged.push(NormMsg {
                role: "user".into(),
                content: String::new(),
                reasoning: None,
                tool_calls: Vec::new(),
                content_blocks: vec![blk],
                tools: Vec::new(),
                response_format: None,
            });
        } else if m.role == "user" {
            let blk = Block::Text(m.content.clone());
            if let Some(last) = merged.last_mut() {
                if last.role == "user" && !last.content_blocks.is_empty() {
                    last.content_blocks.push(blk);
                    continue;
                }
            }
            merged.push(NormMsg {
                role: "user".into(),
                content: m.content,
                reasoning: None,
                tool_calls: Vec::new(),
                content_blocks: vec![blk],
                tools: Vec::new(),
                response_format: None,
            });
        } else {
            merged.push(m);
        }
    }

    let mut last_order: HashMap<String, usize> = HashMap::new();
    for m in &mut merged {
        if m.role == "assistant" && !m.tool_calls.is_empty() {
            last_order.clear();
            for (idx, tc) in m.tool_calls.iter().enumerate() {
                if let Some(id) = tc.get("id").and_then(|v| v.as_str()) {
                    last_order.insert(id.to_string(), idx);
                }
            }
        } else if m.role == "user" && !m.content_blocks.is_empty() && !last_order.is_empty() {
            let mut trs: Vec<Block> = m.content_blocks.iter().filter(|b| matches!(b, Block::ToolResult { .. })).cloned().collect();
            if trs.len() > 1 {
                trs.sort_by_key(|b| match b {
                    Block::ToolResult { tool_use_id, .. } => *last_order.get(tool_use_id).unwrap_or(&0),
                    _ => 0,
                });
                let mut ti = 0;
                for b in &mut m.content_blocks {
                    if matches!(b, Block::ToolResult { .. }) {
                        *b = trs[ti].clone();
                        ti += 1;
                    }
                }
            }
        }
    }

    let thinking_enabled = thinking && reasoning_effort != Some("none");
    let drop_thinking = !merged.iter().any(|m| !m.tools.is_empty());

    let last_user_idx: i32 = merged.iter().enumerate().rev()
        .find(|(_, m)| m.role == "user" || m.role == "developer")
        .map(|(i, _)| i as i32)
        .unwrap_or(-1);

    let mut prompt = String::with_capacity(1024);
    prompt.push_str(BOS_TOKEN);

    for (idx, m) in merged.iter().enumerate() {
        if idx == 0 && thinking_enabled && matches!(reasoning_effort, Some("max") | Some("xhigh")) {
            prompt.push_str(REASONING_EFFORT_MAX);
        }
        match m.role.as_str() {
            "system" => {
                prompt.push_str(&m.content);
                if !m.tools.is_empty() {
                    prompt.push_str("\n\n");
                    prompt.push_str(&render_tools_section(&m.tools));
                }
                if let Some(ref rf) = m.response_format {
                    prompt.push_str("\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n");
                    prompt.push_str(&rf.to_json_string());
                }
            }
            "developer" => {
                prompt.push_str(USER_SP);
                prompt.push_str(&m.content);
                if !m.tools.is_empty() {
                    prompt.push_str("\n\n");
                    prompt.push_str(&render_tools_section(&m.tools));
                }
                if let Some(ref rf) = m.response_format {
                    prompt.push_str("\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n");
                    prompt.push_str(&rf.to_json_string());
                }
            }
            "user" => {
                prompt.push_str(USER_SP);
                if !m.content_blocks.is_empty() {
                    let mut parts = Vec::new();
                    for blk in &m.content_blocks {
                        match blk {
                            Block::ToolResult { content, .. } => {
                                parts.push(format!("<tool_result>{content}</tool_result>"));
                            }
                            Block::Text(t) => {
                                if !t.is_empty() { parts.push(t.clone()); }
                            }
                        }
                    }
                    prompt.push_str(&parts.join("\n"));
                } else {
                    prompt.push_str(&m.content);
                }
            }
            "assistant" => {
                let mut tc_content = String::new();
                if !m.tool_calls.is_empty() {
                    let mut calls = Vec::new();
                    for tc in &m.tool_calls {
                        let f = tc.get("function").unwrap_or(tc);
                        let name = f.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        let args_dsml = f.get("arguments").map(encode_args_to_dsml).unwrap_or_default();
                        calls.push(format!("<{DSML_TOKEN}invoke name=\"{name}\">\n{args_dsml}\n</{DSML_TOKEN}invoke>"));
                    }
                    if !m.content.is_empty() {
                        tc_content.push_str("\n\n");
                    }
                    let _ = write!(tc_content, "<{DSML_TOKEN}tool_calls>\n{}\n</{DSML_TOKEN}tool_calls>", calls.join("\n"));
                }
                let mut thinking_part = String::new();
                if thinking_enabled {
                    if !drop_thinking || (idx as i32) > last_user_idx {
                        if let Some(ref r) = m.reasoning {
                            thinking_part.push_str(r);
                        }
                        thinking_part.push_str(THINK_END);
                    }
                }
                prompt.push_str(&thinking_part);
                prompt.push_str(&m.content);
                prompt.push_str(&tc_content);
                prompt.push_str(EOS_TOKEN);
            }
            _ => {
                prompt.push_str(USER_SP);
                prompt.push_str(&m.content);
            }
        }

        let next_is_follow = idx + 1 >= merged.len()
            || merged[idx + 1].role == "assistant";
        if next_is_follow && (m.role == "user" || m.role == "developer") {
            prompt.push_str(ASSISTANT_SP);
            if !drop_thinking && thinking_enabled {
                prompt.push_str(THINK_START);
            } else if drop_thinking && thinking_enabled && (idx as i32) >= last_user_idx {
                prompt.push_str(THINK_START);
            } else {
                prompt.push_str(THINK_END);
            }
        }
    }

    let forced_prefix = if !thinking_enabled {
        forced_tool_name.map(|name| format!("<{DSML_TOKEN}tool_calls>\n<{DSML_TOKEN}invoke name=\"{name}\">\n"))
    } else {
        None
    };
    if let Some(ref pfx) = forced_prefix {
        prompt.push_str(pfx);
    }

    RenderedPrompt { prompt, thinking_enabled, forced_prefix }
}
