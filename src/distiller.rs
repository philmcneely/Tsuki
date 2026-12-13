//! High-speed streaming pure-Rust waking-log distiller (`tsuki distill`).
//!
//! Reads multi-hundred-MB `waking_logs/**/<date>.jsonl` files newest-first in constant RAM
//! (reverse 4 MiB block reader — zero full-file slurp!). Because we scan newest-first,
//! turn `k+1`'s `role: "tool"` execution outputs are indexed BEFORE visiting turn `k`,
//! giving exact ground-truth next-turn tool execution outcomes (`OK` vs `ERROR`) in one pass!
//!
//! Extracts balanced, tool-diverse episodes across:
//!   - `tool_recovery`    : saw a tool error -> issued fixed tool call(s) -> verified OK next turn
//!   - `tool_failure`     : issued tool call(s) -> verified ERROR next turn (or unresolved tool error)
//!   - `tool_success`     : clean tool call(s) -> verified OK next turn ("what worked well")
//!   - `loop_retry_abort` : loops, max-token truncation, retries, or client aborts
//!
//! Optionally runs local-model self-distillation (`--self-distill`) to synthesize:
//!   - `skills/distilled_skills.jsonl` & `skills/DISTILLED_SKILLS.md`
//!   - per-episode `hindsight_note` + `distilled_skill` inside `tasks/distilled_waking.jsonl`

use crate::self_distill::{run_self_distill, SelfDistillConfig};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct DistillArgs {
    pub waking_log_dir: PathBuf,
    pub out_jsonl: PathBuf,
    pub users: Vec<String>,
    pub max_tasks: usize,
    pub max_chars: usize,
    pub max_tools: usize,
    pub include_loops: bool,
    pub include_aborts: bool,
    pub include_retries: bool,
    pub include_tool_errors: bool,
    pub include_successes: bool,
    pub infer_expected_tool: bool,
    pub self_distill: bool,
    pub self_distill_cfg: SelfDistillConfig,
}

impl Default for DistillArgs {
    fn default() -> Self {
        Self {
            waking_log_dir: PathBuf::from("data/waking_logs"),
            out_jsonl: PathBuf::from("tasks/distilled_waking.jsonl"),
            users: Vec::new(),
            max_tasks: 96,
            max_chars: 4000,
            max_tools: 6,
            include_loops: true,
            include_aborts: true,
            include_retries: true,
            include_tool_errors: true,
            include_successes: true,
            infer_expected_tool: true,
            self_distill: false,
            self_distill_cfg: SelfDistillConfig::default(),
        }
    }
}

#[derive(Debug, Clone)]
struct ToolOutcome {
    tool_name: String,
    verdict: ToolVerdict,
    snippet: String,
}

fn fnv1a_hex(data: &[u8]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

fn take_head_chars(s: &str, n: usize) -> &str {
    match s.char_indices().nth(n) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}

fn take_tail_chars(s: &str, n: usize) -> &str {
    let total = s.chars().count();
    if total <= n {
        return s;
    }
    match s.char_indices().nth(total - n) {
        Some((idx, _)) => &s[idx..],
        None => s,
    }
}

/// Fast zero-dependency redactor for common API tokens, secrets, and PII (emails, user home paths)
/// before saving or sending episodes to the local model for self-distillation.
pub fn redact_secrets(input: &str) -> String {
    const PREFIXES: &[&str] = &[
        "sk-",
        "sk_",
        "ghp_",
        "gho_",
        "ghu_",
        "github_pat_",
        "AIza",
        "xoxb-",
        "xoxp-",
        "AKIA",
        "hf_",
        "eyJhbGci",
    ];
    let mut out = input.to_string();
    for pref in PREFIXES {
        let mut search_from = 0usize;
        while let Some(rel) = out[search_from..].find(pref) {
            let start = search_from + rel;
            let rest = &out[start + pref.len()..];
            let tok_len = rest
                .bytes()
                .take_while(|&b| {
                    b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.'
                })
                .count();
            if tok_len >= 12 {
                let end = start + pref.len() + tok_len;
                let replacement = format!("{pref}[REDACTED]");
                out.replace_range(start..end, &replacement);
                search_from = start + replacement.len();
            } else {
                search_from = start + pref.len();
            }
        }
    }
    // Redact `Bearer <long_token>`
    let mut search_from = 0usize;
    while let Some(rel) = out[search_from..].find("Bearer ") {
        let start = search_from + rel + "Bearer ".len();
        let rest = &out[start..];
        let tok_len = rest
            .bytes()
            .take_while(|&b| {
                b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.' || b == b'='
            })
            .count();
        if tok_len >= 16 && !rest.starts_with("[REDACTED]") {
            out.replace_range(start..start + tok_len, "[REDACTED]");
            search_from = start + "[REDACTED]".len();
        } else {
            search_from = start;
        }
    }
    // Redact Windows/Unix user home directory names: `C:\Users\<name>` / `/Users/<name>` / `/home/<name>`
    for marker in ["C:\\Users\\", "c:\\Users\\", "C:/Users/", "c:/Users/", "/Users/", "/home/"] {
        let mut search_from = 0usize;
        while let Some(rel) = out[search_from..].find(marker) {
            let start = search_from + rel;
            let name_start = start + marker.len();
            let rest = &out[name_start..];
            if rest.starts_with("<USER>") {
                search_from = name_start + "<USER>".len();
                continue;
            }
            let uname_len = rest
                .bytes()
                .take_while(|&b| {
                    b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.'
                })
                .count();
            if uname_len >= 2 {
                out.replace_range(name_start..name_start + uname_len, "<USER>");
                search_from = name_start + "<USER>".len();
            } else {
                search_from = name_start;
            }
        }
    }
    // Redact email addresses (`local@domain.tld` -> `<EMAIL>`)
    let mut i = 0usize;
    while i < out.len() {
        let Some(rel_at) = out[i..].find('@') else { break };
        let at = i + rel_at;
        let left_bytes = out[..at].as_bytes();
        let mut l = at;
        while l > 0 {
            let b = left_bytes[l - 1];
            if b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b'+') {
                l -= 1;
            } else {
                break;
            }
        }
        let right_bytes = out[at + 1..].as_bytes();
        let mut r_len = 0usize;
        let mut has_dot = false;
        while r_len < right_bytes.len() {
            let b = right_bytes[r_len];
            if b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-') {
                if b == b'.' {
                    has_dot = true;
                }
                r_len += 1;
            } else {
                break;
            }
        }
        let local_len = at - l;
        if local_len >= 1 && r_len >= 4 && has_dot && !out[l..at + 1 + r_len].contains("<EMAIL>") {
            let end = at + 1 + r_len;
            out.replace_range(l..end, "<EMAIL>");
            i = l + "<EMAIL>".len();
        } else {
            i = at + 1;
        }
    }
    out
}

/// Returns true if any message contains `#nolearn` opt-out marker.
fn has_nolearn_marker(msgs: &[Value]) -> bool {
    for m in msgs {
        if let Some(s) = m.get("content").and_then(|v| v.as_str()) {
            if s.contains("#nolearn") || s.contains("#NOLEARN") {
                return true;
            }
        }
    }
    false
}

fn extract_message_text(m: &Value) -> String {
    match m.get("content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => {
            let mut buf = String::new();
            for item in arr {
                if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                    if !buf.is_empty() {
                        buf.push('\n');
                    }
                    buf.push_str(t);
                }
            }
            buf
        }
        _ => String::new(),
    }
}

/// Multilingual correction cues (Japanese + English).
const CORRECTION_JA: &[&str] = &[
    "違う", "ちがう", "じゃなくて", "ではなく", "間違い", "まちがい",
    "直して", "修正して", "やり直", "そうじゃない", "そうではなく",
    "ダメ", "だめ", "ミス", "バグ", "動かない", "おかしい", "間違って",
    "じゃないよ", "じゃないです", "失敗して", "変えて", "ちゃう",
];
const CORRECTION_EN: &[&str] = &[
    "that's wrong", "thats wrong", "you're wrong", "not what i",
    "instead of", "no, ", "wrong ", "incorrect", "mistake",
    "didn't work", "did not work", "doesn't work", "broken",
    "please fix", "fix that", "fix it", "don't do", "stop using",
    "actually, ", "you missed", "you forgot",
];

fn has_correction_cue(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    CORRECTION_JA.iter().any(|c| text.contains(c)) || CORRECTION_EN.iter().any(|c| low.contains(c))
}

/// Clear praise from the user: a reward that needs no judge.
const PRAISE_JA: &[&str] = &[
    "ありがとう", "すごい", "すごっ", "助かった", "完璧", "最高", "さすが",
    "ばっちり", "バッチリ", "できた！", "できた!", "やっとできた", "うまくいった", "動いた",
];
const PRAISE_EN: &[&str] = &[
    "great", "thanks", "thank you", "perfect", "awesome", "excellent", "amazing",
    "exactly what", "finally worked", "finally works", "finally!", "that worked",
    "it works!", "works now", "well done", "brilliant", "nice",
];

/// ASCII word-boundary phrase match on an already-lowercased string, so `"great"` does not
/// match `"greater"` or `"integrate"`.
fn contains_ascii_phrase_bounded(low: &str, needle: &str) -> bool {
    let bytes = low.as_bytes();
    let nbytes = needle.as_bytes();
    if nbytes.is_empty() || nbytes.len() > bytes.len() {
        return false;
    }
    let check_start = nbytes[0].is_ascii_alphanumeric();
    let check_end = nbytes[nbytes.len() - 1].is_ascii_alphanumeric();
    let mut from = 0usize;
    while let Some(rel) = low[from..].find(needle) {
        let start = from + rel;
        let end = start + nbytes.len();
        let ok_start = !check_start || start == 0 || !bytes[start - 1].is_ascii_alphanumeric();
        let ok_end = !check_end || end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if ok_start && ok_end {
            return true;
        }
        from = start + 1;
    }
    false
}

/// The user's own words: metadata a client puts in front (`<now>…</now>`, `<ctx k="v">…</ctx>`)
/// is dropped.
fn strip_leading_tags(text: &str) -> &str {
    let mut s = text.trim_start();
    while s.starts_with('<') {
        let Some(gt) = s.find('>') else { break };
        let header = &s[1..gt];
        let tag = header.split_whitespace().next().unwrap_or("");
        if tag.is_empty()
            || tag.starts_with('/')
            || !tag.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b':')
        {
            break;
        }
        let close = format!("</{tag}>");
        match s.find(&close) {
            Some(end) => s = s[end + close.len()..].trim_start(),
            None => break,
        }
    }
    s
}

/// Praise opens the message ("Great, thanks! Now …"): the cue must be in its first line, and
/// that line must not be a question.
fn has_praise_cue(text: &str) -> bool {
    let words = strip_leading_tags(text);
    let first: &str = words.lines().next().unwrap_or("");
    let first = take_head_chars(first, 80);
    if first.contains('?') || first.contains('？') {
        return false;
    }
    let ja_direct = PRAISE_JA.iter().any(|c| first.contains(c));
    // "助かる" / "助かります" is praise only when not a polite future request ("〜してもらえると助かる").
    let ja_tasukaru = (first.contains("助かる") || first.contains("助かります"))
        && !["と助か", "ば助か", "たら助か"].iter().any(|p| first.contains(p));
    if ja_direct || ja_tasukaru {
        return true;
    }
    let low = first.to_ascii_lowercase();
    if low.contains("nice to have") || low.contains("thanks in advance") {
        return false;
    }
    PRAISE_EN.iter().any(|c| contains_ascii_phrase_bounded(&low, c))
}

/// What the user said about the run of assistant turns before it, when it was clear praise.
#[derive(Debug, Clone)]
struct Praise {
    text: String,
    /// The praised result took several calls or came after an error: trial and error that
    /// ended well, the clearest reward there is.
    after_trial: bool,
}

/// Key of an assistant turn's text, the same whether read from a later request's history or
/// from the response of its own record.
fn turn_text_key(text: &str) -> Option<String> {
    let norm: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if norm.chars().count() < 8 {
        return None;
    }
    Some(fnv1a_hex(take_head_chars(&norm, 400).as_bytes()))
}

fn tool_call_ids(m: &Value) -> Vec<String> {
    m.get("tool_calls")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|tc| tc.get("id").and_then(|v| v.as_str()))
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

/// Praise in the newest user message of a request, for the assistant turns since the user's
/// previous message. Returns the praise, the key of the praised final turn's text, and the
/// call ids of the last tool-calling turn of the run (the call that finally worked).
fn detect_praise(msgs: &[Value]) -> Option<(Praise, Option<String>, Vec<String>)> {
    let u_idx = msgs.len().checked_sub(1)?;
    if msg_role(&msgs[u_idx]) != "user" {
        return None;
    }
    let u_full = extract_message_text(&msgs[u_idx]);
    let u_text = u_full.trim();
    if u_text.is_empty() || !has_praise_cue(u_text) || has_correction_cue(take_tail_chars(u_text, 400)) {
        return None;
    }
    let u_tail = take_head_chars(strip_leading_tags(u_text), 200);
    let a_idx = (0..u_idx).rev().find(|&i| msg_role(&msgs[i]) == "assistant")?;
    let run_start = (0..a_idx).rev().find(|&i| msg_role(&msgs[i]) == "user").map_or(0, |i| i + 1);
    let run = &msgs[run_start..u_idx];
    let calls: usize = run
        .iter()
        .filter(|m| msg_role(m) == "assistant")
        .map(|m| m.get("tool_calls").and_then(|v| v.as_array()).map_or(0, |a| a.len()))
        .sum();
    let errors = run
        .iter()
        .filter(|m| msg_role(m) == "tool" && classify_tool_output(&tool_message_text(m)) == ToolVerdict::Error)
        .count();
    let last_calls = run
        .iter()
        .rev()
        .find(|m| msg_role(m) == "assistant" && !tool_call_ids(m).is_empty())
        .map(tool_call_ids)
        .unwrap_or_default();
    let praise = Praise {
        text: redact_secrets(take_tail_chars(u_tail, 200)),
        after_trial: errors > 0 || calls >= 3,
    };
    Some((praise, turn_text_key(&extract_message_text(&msgs[a_idx])), last_calls))
}

/// A detour that got there: since the user's last message a call of this same tool failed,
/// other turns came in between, and now the tool works. (A failure right before this turn is
/// a plain recovery instead.)
fn detour_after_error(msgs: &[Value], resp_tools: &[String]) -> bool {
    let run: Vec<&Value> = msgs.iter().rev().take_while(|m| msg_role(m) != "user").collect();
    let mut name_of: HashMap<String, String> = HashMap::new();
    for m in &run {
        if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
            for tc in tcs {
                let id = tc.get("id").and_then(|v| v.as_str()).unwrap_or("");
                let f = tc.get("function").unwrap_or(tc);
                if let Some(n) = f.get("name").and_then(|v| v.as_str()) {
                    name_of.insert(id.to_string(), n.to_string());
                }
            }
        }
    }
    let trailing = run.iter().take_while(|m| msg_role(m) == "tool").count();
    // Newest first: the latest earlier result of the same tool must be its failure, so this is
    // the first time it works since then ("finally"), not one more call in a run that works.
    for m in run.iter().skip(trailing) {
        if msg_role(m) != "tool" {
            continue;
        }
        let same_tool = m
            .get("tool_call_id")
            .and_then(|v| v.as_str())
            .and_then(|id| name_of.get(id).map(String::as_str))
            .or_else(|| m.get("name").and_then(|v| v.as_str()))
            .is_some_and(|n| resp_tools.iter().any(|t| t == n));
        if same_tool {
            return classify_tool_output(&tool_message_text(m)) == ToolVerdict::Error;
        }
    }
    false
}

/// How much one episode counts in the dream. A clear reward counts more; a label read from
/// heuristics counts little, so a wrong one does little harm. The dream caps it at 2.
fn episode_weight(kind: &str, praise: Option<&Praise>, detour: bool) -> f64 {
    match (kind, praise) {
        ("praised", Some(p)) if p.after_trial => 2.0,
        ("praised", _) => 0.5,
        ("tool_recovery" | "user_correction", Some(_)) => 2.0,
        ("tool_recovery" | "user_correction", None) => 1.5,
        ("tool_failure", _) => 1.0,
        ("tool_success", _) if detour => 1.0,
        ("tool_success", _) => 0.5,
        _ => 0.7,
    }
}

/// What happened after the turn, in plain words: the teacher's view when no lesson was
/// written, without distilling the episode into a rule.
fn outcome_note(kind: &str, outcomes: &[(String, ToolOutcome)], prior_err: Option<&str>, correction: Option<&str>, praise: Option<&Praise>) -> String {
    let first_ok = outcomes.first().map(|(_, o)| cut_middle(o.snippet.trim(), 160)).unwrap_or_default();
    let mut s = match kind {
        "user_correction" => format!(
            "The user had said \"{}\"; this answer follows that.",
            cut_middle(correction.unwrap_or("").trim(), 200)
        ),
        "tool_recovery" => format!(
            "After the error \"{}\", this call worked and returned: {first_ok}",
            cut_middle(prior_err.unwrap_or("").trim(), 160)
        ),
        "tool_failure" => format!("This call came back with an error: {first_ok}"),
        _ if !first_ok.is_empty() => format!("This call worked and returned: {first_ok}"),
        _ => String::new(),
    };
    if let Some(p) = praise {
        if !s.is_empty() {
            s.push(' ');
        }
        s.push_str(&format!("The user then said \"{}\".", p.text.trim()));
    }
    s
}

/// Detects when a user explicitly corrected the assistant's immediately preceding turn!
/// Handles both plain-string and multimodal-array OpenAI `user` messages, and looks back
/// up to 6 messages so 1-2 tool calls made while applying the user's fix are also captured.
fn detect_user_correction(msgs: &[Value]) -> Option<(String, String)> {
    let mut last_user_idx = None;
    for (idx, m) in msgs.iter().enumerate().rev().take(6) {
        if m.get("role").and_then(|v| v.as_str()) == Some("user") {
            last_user_idx = Some(idx);
            break;
        }
    }
    let u_idx = last_user_idx?;
    if u_idx == 0 {
        return None;
    }
    // Find the immediately preceding assistant turn before this user message
    let mut prev_asst_idx = None;
    for idx in (0..u_idx).rev() {
        if msgs[idx].get("role").and_then(|v| v.as_str()) == Some("assistant") {
            prev_asst_idx = Some(idx);
            break;
        }
    }
    let a_idx = prev_asst_idx?;

    let u_full = extract_message_text(&msgs[u_idx]);
    let u_trimmed = u_full.trim();
    if u_trimmed.is_empty() {
        return None;
    }
    // Check tail of user message (where actual user utterance sits even if framework prepends metadata)
    let u_tail = take_tail_chars(u_trimmed, 1500);
    if !has_correction_cue(u_tail) {
        return None;
    }

    // Build compact snapshot of the prior assistant mistake (tool calls + text)
    let am = &msgs[a_idx];
    let mut prior = String::new();
    if let Some(tcs) = am.get("tool_calls").and_then(|v| v.as_array()) {
        for tc in tcs.iter().take(2) {
            let f = tc.get("function").unwrap_or(tc);
            let n = f.get("name").and_then(|v| v.as_str()).unwrap_or("?");
            let a = f.get("arguments").and_then(|v| v.as_str()).unwrap_or("");
            prior.push_str(&format!("tool_call: {n}({}) ", take_head_chars(a, 240)));
        }
    }
    let a_txt = extract_message_text(am);
    if !a_txt.trim().is_empty() {
        prior.push_str(take_head_chars(a_txt.trim(), 350));
    }
    if prior.trim().is_empty() {
        return None;
    }
    Some((
        redact_secrets(prior.trim()),
        redact_secrets(take_tail_chars(u_trimmed, 500)),
    ))
}

fn redact_value_strings(v: &mut Value) {
    match v {
        Value::String(s) => {
            if s.len() >= 16 {
                let r = redact_secrets(s);
                if r != *s {
                    *s = r;
                }
            }
        }
        Value::Array(arr) => {
            for item in arr {
                redact_value_strings(item);
            }
        }
        Value::Object(map) => {
            for (_, val) in map.iter_mut() {
                redact_value_strings(val);
            }
        }
        _ => {}
    }
}

fn msg_role(m: &Value) -> &str {
    m.get("role").and_then(|v| v.as_str()).unwrap_or("")
}

/// Size of a message as the model sees it: its text plus the arguments of its tool calls.
fn msg_chars(m: &Value) -> usize {
    let content = match m.get("content") {
        Some(Value::String(s)) => s.chars().count(),
        Some(Value::Array(_)) => extract_message_text(m).chars().count(),
        Some(Value::Null) | None => 0,
        Some(v) => v.to_string().chars().count(),
    };
    let calls: usize = m
        .get("tool_calls")
        .and_then(|v| v.as_array())
        .map(|tcs| {
            tcs.iter()
                .map(|tc| {
                    let f = tc.get("function").unwrap_or(tc);
                    let name = f.get("name").and_then(|v| v.as_str()).map_or(0, |s| s.chars().count());
                    let args = match f.get("arguments") {
                        Some(Value::String(s)) => s.chars().count(),
                        Some(v) => v.to_string().chars().count(),
                        None => 0,
                    };
                    name + args
                })
                .sum()
        })
        .unwrap_or(0);
    content + calls
}

/// Keeps the start and the end of a long text and says how much was left out in between.
/// The start of a tool result says what it is, and the end usually holds the error or the answer.
pub(crate) fn cut_middle(s: &str, cap: usize) -> String {
    let total = s.chars().count();
    if total <= cap {
        return s.to_string();
    }
    let head = (cap * 3) / 5;
    let tail = cap.saturating_sub(head);
    format!(
        "{}\n...[{} characters omitted]...\n{}",
        take_head_chars(s, head),
        total - head - tail,
        take_tail_chars(s, tail)
    )
}

/// Content given as parts (text and images) becomes plain text with an `[image]` marker for each
/// picture. The dream works on text only, and one logged picture is about a megabyte of base64.
fn text_only(m: &Value) -> Value {
    let Some(Value::Array(parts)) = m.get("content") else {
        return m.clone();
    };
    let mut text = String::new();
    for p in parts {
        let piece = match p.get("text").and_then(|v| v.as_str()) {
            Some(t) => t,
            None => "[image]",
        };
        if !text.is_empty() {
            text.push('\n');
        }
        text.push_str(piece);
    }
    let mut out = m.clone();
    if let Some(obj) = out.as_object_mut() {
        obj.insert("content".into(), Value::String(text));
    }
    out
}

/// One message as it goes into an episode: text only, shortened to `cap` characters, redacted.
fn capped_message(m: &Value, cap: usize) -> Value {
    let mut out = text_only(m);
    let long_text = match out.get("content") {
        Some(Value::String(s)) if s.chars().count() > cap => Some(cut_middle(s, cap)),
        _ => None,
    };
    if let Some(text) = long_text {
        if let Some(obj) = out.as_object_mut() {
            obj.insert("content".into(), Value::String(text));
        }
    }
    redact_value_strings(&mut out);
    out
}

/// Cuts a conversation down to about `max_chars` characters for the dream, keeping it a
/// conversation the model could really have seen:
///
/// - the system prompt (its first 1,800 characters);
/// - the user's latest request, always, since without it the turn has no goal;
/// - whole steps, newest first: an assistant message with tool calls stays together with the
///   results of those calls, so no result is left without its call;
/// - a long tool result or message is shortened in the middle instead of pushing everything
///   before it out.
///
/// The newest step and the request are kept even when they alone exceed `max_chars`.
fn trim_messages(messages: &[Value], max_chars: usize) -> Vec<Value> {
    let total: usize = messages.iter().map(msg_chars).sum();
    let no_orphans = {
        let mut ids: HashSet<&str> = HashSet::new();
        messages.iter().all(|m| {
            if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
                ids.extend(tcs.iter().filter_map(|tc| tc.get("id").and_then(|v| v.as_str())));
            }
            msg_role(m) != "tool"
                || m.get("tool_call_id").and_then(|v| v.as_str()).map_or(true, |id| ids.contains(id))
        })
    };
    if total <= max_chars && no_orphans {
        let mut out: Vec<Value> = messages.iter().map(text_only).collect();
        for m in &mut out {
            redact_value_strings(m);
        }
        return out;
    }

    let tool_cap = (max_chars / 4).max(600);
    let text_cap = (max_chars / 4).max(600);
    let request_cap = (max_chars / 4).max(800);

    let mut out: Vec<Value> = Vec::new();
    let mut budget = max_chars as isize;
    let mut start_idx = 0usize;
    if let Some(first) = messages.first() {
        if msg_role(first) == "system" {
            let mut sys_m = text_only(first);
            if let Some(s) = sys_m.get("content").and_then(|v| v.as_str()) {
                if s.chars().count() > 1800 {
                    let cut = format!("{}\n...[truncated]", take_head_chars(s, 1800));
                    if let Some(obj) = sys_m.as_object_mut() {
                        obj.insert("content".into(), Value::String(cut));
                    }
                }
            }
            redact_value_strings(&mut sys_m);
            budget -= msg_chars(&sys_m) as isize;
            out.push(sys_m);
            start_idx = 1;
        }
    }

    // Steps: an assistant message with tool calls plus the results of exactly those calls; any
    // other message is a step of its own. A result whose call is not in the conversation is dropped.
    let body = &messages[start_idx..];
    let mut steps: Vec<Vec<Value>> = Vec::new();
    let mut open_calls: HashSet<String> = HashSet::new();
    for m in body {
        match msg_role(m) {
            "tool" => {
                let id = m.get("tool_call_id").and_then(|v| v.as_str()).unwrap_or("");
                let belongs = !open_calls.is_empty() && (id.is_empty() || open_calls.contains(id));
                if belongs {
                    if let Some(step) = steps.last_mut() {
                        step.push(capped_message(m, tool_cap));
                    }
                }
            }
            role => {
                open_calls.clear();
                if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
                    for (n, tc) in tcs.iter().enumerate() {
                        let id = tc.get("id").and_then(|v| v.as_str()).unwrap_or("");
                        open_calls.insert(if id.is_empty() { format!("#{n}") } else { id.to_string() });
                    }
                }
                let cap = if role == "user" { request_cap } else { text_cap };
                steps.push(vec![capped_message(m, cap)]);
            }
        }
    }
    if steps.is_empty() {
        return out;
    }

    let step_chars = |st: &Vec<Value>| -> isize { st.iter().map(msg_chars).sum::<usize>() as isize };
    let is_user = |st: &Vec<Value>| st.first().map_or(false, |m| msg_role(m) == "user");
    let last = steps.len() - 1;
    let request = (0..steps.len()).rev().find(|&i| is_user(&steps[i]));

    let mut keep = vec![false; steps.len()];
    keep[last] = true;
    budget -= step_chars(&steps[last]);
    if let Some(r) = request {
        if !keep[r] {
            keep[r] = true;
            budget -= step_chars(&steps[r]);
        }
    }
    // Then the steps before the newest one, newest first, as far as the budget goes.
    for i in (0..last).rev() {
        if keep[i] {
            continue;
        }
        let c = step_chars(&steps[i]);
        if budget - c < 0 {
            break;
        }
        keep[i] = true;
        budget -= c;
    }
    for (i, st) in steps.into_iter().enumerate() {
        if keep[i] {
            out.extend(st);
        }
    }
    out
}

fn tool_name(tool: &Value) -> Option<&str> {
    let f = tool.get("function").filter(|v| v.is_object()).unwrap_or(tool);
    f.get("name").and_then(|v| v.as_str()).filter(|s| !s.is_empty())
}

/// Prunes huge 60+ tool schemas down to `max_tools` relevant tools.
fn prune_tools(
    all_tools: &[Value],
    trimmed_msgs: &[Value],
    resp_tool_names: &[String],
    max_tools: usize,
) -> Vec<Value> {
    if all_tools.is_empty() || max_tools == 0 || all_tools.len() <= max_tools {
        return all_tools.to_vec();
    }

    let mut must_keep: Vec<String> = Vec::new();
    let mut keep_set: HashSet<String> = HashSet::new();
    let mut add_keep = |name: &str| {
        if !name.is_empty() && keep_set.insert(name.to_string()) {
            must_keep.push(name.to_string());
        }
    };

    for n in resp_tool_names {
        add_keep(n);
    }
    for m in trimmed_msgs.iter().rev() {
        if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
            for tc in tcs {
                if let Some(n) = tc
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|v| v.as_str())
                {
                    add_keep(n);
                }
            }
        }
        if let Some(n) = m.get("name").and_then(|v| v.as_str()) {
            add_keep(n);
        }
    }

    let mut by_name: HashMap<String, &Value> = HashMap::new();
    for t in all_tools {
        if let Some(n) = tool_name(t) {
            by_name.entry(n.to_string()).or_insert(t);
        }
    }

    let mut selected: Vec<Value> = Vec::with_capacity(max_tools);
    let mut selected_names: HashSet<String> = HashSet::new();

    for n in &must_keep {
        if selected.len() >= max_tools {
            break;
        }
        if let Some(&tv) = by_name.get(n) {
            if selected_names.insert(n.clone()) {
                selected.push(tv.clone());
            }
        }
    }

    let rem = max_tools.saturating_sub(selected.len());
    if rem > 0 {
        let stride = (all_tools.len() / rem.max(1)).max(1);
        for pass in 0..2 {
            let mut idx = 0usize;
            while idx < all_tools.len() && selected.len() < max_tools {
                let tv = &all_tools[idx];
                if let Some(n) = tool_name(tv) {
                    if selected_names.insert(n.to_string()) {
                        selected.push(tv.clone());
                    }
                }
                idx += if pass == 0 { stride } else { 1 };
            }
        }
    }

    selected
}

/// Streams lines of a potentially huge JSONL file in REVERSE order (newest first) using 4 MiB chunks.
fn for_each_line_reverse<F>(path: &Path, mut cb: F) -> std::io::Result<()>
where
    F: FnMut(&str) -> bool,
{
    let mut file = File::open(path)?;
    let file_len = file.metadata()?.len();
    if file_len == 0 {
        return Ok(());
    }

    const CHUNK_SIZE: u64 = 4 * 1024 * 1024;
    let mut pos = file_len;
    let mut carry: Vec<u8> = Vec::new();
    let mut buf = vec![0u8; CHUNK_SIZE as usize];

    while pos > 0 {
        let read_len = pos.min(CHUNK_SIZE) as usize;
        pos -= read_len as u64;
        file.seek(SeekFrom::Start(pos))?;
        file.read_exact(&mut buf[..read_len])?;

        let mut combined = Vec::with_capacity(read_len + carry.len());
        combined.extend_from_slice(&buf[..read_len]);
        combined.extend_from_slice(&carry);
        carry.clear();

        let mut end = combined.len();
        let mut i = end;
        while i > 0 {
            i -= 1;
            if combined[i] == b'\n' {
                let line_bytes = &combined[i + 1..end];
                end = i;
                if !line_bytes.is_empty() {
                    let s = String::from_utf8_lossy(line_bytes);
                    let trimmed = s.trim();
                    if !trimmed.is_empty() && !cb(trimmed) {
                        return Ok(());
                    }
                }
            }
        }

        if pos == 0 {
            if end > 0 {
                let s = String::from_utf8_lossy(&combined[..end]);
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    let _ = cb(trimmed);
                }
            }
        } else {
            carry.extend_from_slice(&combined[..end]);
        }
    }

    Ok(())
}

fn collect_jsonl_files(root: &Path, users: &[String]) -> Vec<PathBuf> {
    let mut files = Vec::new();
    if !root.exists() {
        return files;
    }
    let dirs: Vec<PathBuf> = if users.is_empty() {
        let mut d = Vec::new();
        if let Ok(rd) = fs::read_dir(root) {
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() {
                    d.push(p);
                } else if p.extension().and_then(|x| x.to_str()) == Some("jsonl") {
                    files.push(p);
                }
            }
        }
        d
    } else {
        users.iter().map(|u| root.join(u)).filter(|p| p.exists()).collect()
    };

    for dir in dirs {
        if let Ok(rd) = fs::read_dir(&dir) {
            for e in rd.flatten() {
                let p = e.path();
                if p.is_file() && p.extension().and_then(|x| x.to_str()) == Some("jsonl") {
                    files.push(p);
                }
            }
        }
    }

    files.sort_by(|a, b| {
        let fa = a.file_name().unwrap_or_default();
        let fb = b.file_name().unwrap_or_default();
        fb.cmp(fa).then_with(|| b.cmp(a))
    });
    files
}

fn extract_response_tool_calls(rec: &Value) -> Vec<(Option<String>, String)> {
    let mut out = Vec::new();
    if let Some(tcs) = rec
        .get("response")
        .and_then(|r| r.get("tool_calls"))
        .and_then(|v| v.as_array())
    {
        for tc in tcs {
            let id = tc.get("id").and_then(|v| v.as_str()).map(|s| s.to_string());
            if let Some(n) = tc
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                out.push((id, n.to_string()));
            }
        }
    }
    out
}

fn last_assistant_tool_names(msgs: &[Value]) -> HashSet<String> {
    let mut out = HashSet::new();
    for m in msgs.iter().rev() {
        if m.get("role").and_then(|v| v.as_str()) == Some("assistant") {
            if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
                for tc in tcs {
                    if let Some(n) = tc
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(|v| v.as_str())
                    {
                        out.insert(n.to_string());
                    }
                }
            }
            break;
        }
    }
    out
}

/// What a tool result says about the call that produced it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ToolVerdict {
    /// The tool reported success, or returned ordinary data.
    Ok,
    /// The tool itself reported a failure.
    Error,
    /// Error-like words appear in the output, but nothing shows whether they are the tool's own
    /// report or part of the data it returned (a file that was read, a page that was searched).
    /// Such a turn is used neither as a success nor as a failure.
    Unclear,
}

impl ToolVerdict {
    fn as_str(self) -> &'static str {
        match self {
            ToolVerdict::Ok => "ok",
            ToolVerdict::Error => "error",
            ToolVerdict::Unclear => "unclear",
        }
    }
}

fn json_is_empty(v: &Value) -> bool {
    match v {
        Value::Null | Value::Bool(false) => true,
        Value::String(s) => s.trim().is_empty(),
        Value::Array(a) => a.is_empty(),
        Value::Object(o) => o.is_empty(),
        _ => false,
    }
}

/// Reads the verdict from the fields tools use to report their own status.
fn classify_json_result(v: &Value, depth: usize) -> Option<ToolVerdict> {
    let obj = v.as_object()?;
    let get = |keys: &[&str]| keys.iter().find_map(|k| obj.get(*k));

    if let Some(b) = get(&["isError", "is_error"]).and_then(|x| x.as_bool()) {
        if b {
            return Some(ToolVerdict::Error);
        }
    }
    if let Some(b) = get(&["ok", "success", "succeeded"]).and_then(|x| x.as_bool()) {
        return Some(if b { ToolVerdict::Ok } else { ToolVerdict::Error });
    }
    if let Some(e) = get(&["error", "errors", "err", "exception"]) {
        if !json_is_empty(e) {
            return Some(ToolVerdict::Error);
        }
    }
    if let Some(code) = get(&["exit_code", "exitCode", "returncode", "return_code", "exit_status"]).and_then(|x| x.as_i64()) {
        return Some(if code == 0 { ToolVerdict::Ok } else { ToolVerdict::Error });
    }
    if let Some(st) = get(&["status", "state", "result"]).and_then(|x| x.as_str()) {
        match st.trim().to_ascii_lowercase().as_str() {
            "error" | "failed" | "failure" | "fail" | "timeout" | "timed_out" => return Some(ToolVerdict::Error),
            "ok" | "success" | "succeeded" | "completed" | "done" => return Some(ToolVerdict::Ok),
            _ => {}
        }
    }
    if depth >= 2 {
        return None;
    }
    // A client that shortened a long result: {"truncated": true, "preview": "<start of the result>"}.
    if let Some(prev) = get(&["preview"]).and_then(|x| x.as_str()) {
        return Some(classify_tool_output_at(prev, depth + 1));
    }
    // MCP-style result: {"content": [{"type": "text", "text": "..."}]} (isError was handled above).
    if let Some(parts) = get(&["content"]).and_then(|x| x.as_array()) {
        let text: String = parts
            .iter()
            .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
            .collect::<Vec<_>>()
            .join("\n");
        if !text.trim().is_empty() {
            return Some(classify_tool_output_at(&text, depth + 1));
        }
    }
    // The output of a command wrapped in one field.
    for k in ["stderr", "output", "stdout", "text", "message"] {
        if let Some(text) = obj.get(k).and_then(|x| x.as_str()) {
            if classify_text_result(text) == ToolVerdict::Error {
                return Some(ToolVerdict::Error);
            }
        }
    }
    None
}

/// An integer exit code stated in the text ("exit code: 1", "exited with code 0", "returncode=2").
fn stated_exit_code(low: &str) -> Option<i64> {
    for key in ["exit code", "exited with code", "exit status", "returncode", "return code"] {
        let mut from = 0usize;
        while let Some(rel) = low[from..].find(key) {
            let after = &low[from + rel + key.len()..];
            let digits: String = after
                .trim_start_matches(|c: char| c == ':' || c == '=' || c == ' ')
                .chars()
                .take_while(|c| c.is_ascii_digit() || *c == '-')
                .collect();
            if let Ok(n) = digits.parse::<i64>() {
                return Some(n);
            }
            from += rel + key.len();
        }
    }
    None
}

/// True for a line that is an error report in its own right: `Error: ...`, `ValueError: ...`,
/// `error[E0308]: ...`, `fatal: ...`, `cat: x: No such file or directory`.
fn is_error_line(line: &str) -> bool {
    let l = line.trim();
    let low = l.to_ascii_lowercase();
    const STARTS: &[&str] = &[
        "error", "err:", "failed", "failure:", "fatal", "exception", "traceback (most recent call last)",
        "permission denied", "access denied", "unknown tool", "tool error", "tool execution failed",
        "command not found", "no such file", "invalid ", "unable to ", "could not ", "cannot ", "timed out",
        "timeout", "npm err!", "panic", "unhandled", "エラー", "失敗",
    ];
    if STARTS.iter().any(|p| low.starts_with(p)) {
        return true;
    }
    const ENDS: &[&str] = &["no such file or directory", "command not found", "permission denied", "is not recognized as an internal or external command"];
    if ENDS.iter().any(|p| low.trim_end_matches('.').ends_with(p)) {
        return true;
    }
    // `SomethingError: message` / `SomethingException: message`
    if let Some(colon) = l.find(':') {
        let name = &l[..colon];
        if !name.is_empty()
            && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '_')
            && (name.ends_with("Error") || name.ends_with("Exception"))
        {
            return true;
        }
    }
    false
}

fn classify_text_result(text: &str) -> ToolVerdict {
    let text = text.trim();
    let head = take_head_chars(text, 800);
    let tail = take_tail_chars(text, 400);
    let head_low = head.to_ascii_lowercase();
    let tail_low = tail.to_ascii_lowercase();

    if let Some(code) = stated_exit_code(&head_low).or_else(|| stated_exit_code(&tail_low)) {
        return if code == 0 { ToolVerdict::Ok } else { ToolVerdict::Error };
    }
    // Text that is the start of a JSON result cut short by the client.
    if head.starts_with('{') || head.starts_with('[') {
        let compact: String = head_low.chars().filter(|c| !c.is_whitespace()).collect();
        let failed = ["\"iserror\":true", "\"is_error\":true", "\"ok\":false", "\"success\":false"]
            .iter()
            .any(|p| compact.contains(p))
            || compact.contains("\"error\":\"") && !compact.contains("\"error\":\"\"")
            || compact.contains("\"error\":{\"");
        return if failed { ToolVerdict::Error } else { ToolVerdict::Ok };
    }
    // The tool's own report comes first (or, for a command, last): look at the opening lines and
    // the closing ones, not at words anywhere in the data.
    let first_lines = head.lines().filter(|l| !l.trim().is_empty()).take(3);
    let last_lines = tail.lines().rev().filter(|l| !l.trim().is_empty()).take(2);
    if first_lines.chain(last_lines).any(is_error_line) {
        return ToolVerdict::Error;
    }
    if head_low.contains("traceback (most recent call last)") {
        return ToolVerdict::Error;
    }
    const WEAK: &[&str] = &[
        "error", "failed", "exception", "not found", "denied", "invalid", "timed out", "timeout", "traceback",
    ];
    if WEAK.iter().any(|w| head_low.contains(w)) {
        return ToolVerdict::Unclear;
    }
    ToolVerdict::Ok
}

fn classify_tool_output_at(content: &str, depth: usize) -> ToolVerdict {
    let text = content.trim();
    if text.is_empty() {
        return ToolVerdict::Unclear;
    }
    if let Ok(v) = serde_json::from_str::<Value>(text) {
        match &v {
            Value::Object(_) => return classify_json_result(&v, depth).unwrap_or(ToolVerdict::Ok),
            Value::Array(_) => return ToolVerdict::Ok,
            Value::String(s) => return classify_text_result(s),
            _ => return ToolVerdict::Ok,
        }
    }
    classify_text_result(text)
}

/// Decides from a tool result whether the call failed. It reads what the tool itself reports
/// (an error field, an exit code, an error line at the start or the end) and does not treat a
/// word such as "error" or "invalid" somewhere in the returned data as a failure.
fn classify_tool_output(content: &str) -> ToolVerdict {
    classify_tool_output_at(content, 0)
}

fn tool_message_text(m: &Value) -> String {
    match m.get("content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(_)) => extract_message_text(m),
        Some(v) => v.to_string(),
        None => String::new(),
    }
}

/// The tool results the model is answering in this turn: those after the last assistant message.
fn trailing_tool_results(msgs: &[Value]) -> Vec<&Value> {
    let mut out: Vec<&Value> = msgs.iter().rev().take_while(|m| msg_role(m) == "tool").collect();
    out.reverse();
    out
}

/// The error the model is looking at in this turn, if the latest tool results hold one.
fn last_tool_error_snippet(msgs: &[Value]) -> Option<String> {
    trailing_tool_results(msgs).into_iter().rev().find_map(|m| {
        let text = tool_message_text(m);
        (classify_tool_output(&text) == ToolVerdict::Error)
            .then(|| redact_secrets(&cut_middle(text.trim(), 500)))
    })
}

/// Builds a compact, secret-redacted `observed_response` snapshot for self-distillation & OPSD.
fn extract_observed_response(rec: &Value) -> Value {
    let Some(resp) = rec.get("response").and_then(|v| v.as_object()) else {
        return Value::Null;
    };
    let content = resp
        .get("content")
        .and_then(|v| v.as_str())
        .map(|s| redact_secrets(take_head_chars(s, 3000)))
        .unwrap_or_default();
    let reasoning = resp
        .get("reasoning_content")
        .and_then(|v| v.as_str())
        .map(|s| redact_secrets(take_head_chars(s, 2000)))
        .unwrap_or_default();
    let mut tcs = resp
        .get("tool_calls")
        .cloned()
        .unwrap_or_else(|| Value::Array(Vec::new()));
    redact_value_strings(&mut tcs);
    let finish_reason = resp
        .get("finish_reason")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    json!({
        "content": content,
        "reasoning_content": reasoning,
        "tool_calls": tcs,
        "finish_reason": finish_reason,
    })
}

pub fn run_distill(args: &DistillArgs) -> Result<usize, Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    let files = collect_jsonl_files(&args.waking_log_dir, &args.users);
    if files.is_empty() {
        println!(
            "[tsuki-distill] No waking_logs found in {}",
            args.waking_log_dir.display()
        );
        return Ok(0);
    }

    let mut seen: HashSet<String> = HashSet::new();
    let mut dreams: Vec<Value> = Vec::new();
    let mut scanned_lines = 0usize;
    let mut kind_counts: HashMap<&'static str, usize> = HashMap::new();
    let mut tool_usage_in_dreams: HashMap<String, usize> = HashMap::new();
    let mut pruned_tools_before = 0usize;
    let mut pruned_tools_after = 0usize;
    let mut expected_tool_count = 0usize;

    // Reverse-scan ground-truth outcome map: `tool_call_id -> ToolOutcome`
    // Because we scan newest-first, turn k+1's tool output is already indexed before turn k!
    const MAX_OUTCOME_INDEX: usize = 16384;
    let mut tool_outcomes: HashMap<String, ToolOutcome> = HashMap::new();
    // Praise seen in a newer request, keyed by the praised turn (its text, or the ids of the
    // call that finally worked), found again when the scan reaches that turn's own record.
    let mut praise_by_text: HashMap<String, Praise> = HashMap::new();
    let mut praise_by_call: HashMap<String, Praise> = HashMap::new();

    // With `--self-distill`, over-extract only as much as self-distill is expected to drop:
    // 2x when `--drop-low-value` discards ordinary turns (~half), or +20% when low-value turns
    // are kept at half weight (just enough buffer for mislabelled drops).
    let wanted = args.max_tasks.max(1);
    let extract_limit = if args.self_distill {
        if args.self_distill_cfg.drop_low_value {
            wanted * 2
        } else {
            wanted + wanted.div_ceil(5)
        }
    } else {
        wanted
    };

    // Balanced bucket caps across user corrections, recoveries, failures, clean successes, and loops
    let target = extract_limit;
    let cap_user_corr = ((target as f64) * 0.35).ceil() as usize;
    let cap_recovery = ((target as f64) * 0.35).ceil() as usize;
    let cap_failure = ((target as f64) * 0.30).ceil() as usize;
    let cap_success = if args.include_successes {
        ((target as f64) * 0.35).ceil() as usize
    } else {
        0
    };
    let cap_loop_abort = ((target as f64) * 0.20).ceil() as usize;
    let per_tool_cap = (target / 4).max(2);

    // Avoid scanning 500MB of ancient logs once we've scanned plenty & have enough diversity
    let max_scan_lines = 4000usize.max(extract_limit * 80);

    for fp in &files {
        if dreams.len() >= extract_limit || scanned_lines >= max_scan_lines {
            break;
        }
        let user_fallback = fp
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("default")
            .to_string();

        for_each_line_reverse(fp, |raw| {
            if dreams.len() >= extract_limit || scanned_lines >= max_scan_lines {
                return false;
            }
            scanned_lines += 1;

            let Ok(rec) = serde_json::from_str::<Value>(raw) else {
                return true;
            };
            let Some(req) = rec.get("request").and_then(|v| v.as_object()) else {
                return true;
            };
            let Some(msgs) = req.get("messages").and_then(|v| v.as_array()) else {
                return true;
            };
            if msgs.is_empty() || has_nolearn_marker(msgs) {
                return true;
            }

            // Step 1: Index any `role == "tool"` outcomes present in this (newer) request's history
            // so earlier turns (visited next) know whether their tool_call actually succeeded or errored!
            if tool_outcomes.len() > MAX_OUTCOME_INDEX {
                tool_outcomes.clear();
            }
            for m in msgs.iter().rev().take(12) {
                if m.get("role").and_then(|v| v.as_str()) == Some("tool") {
                    if let Some(tid) = m.get("tool_call_id").and_then(|v| v.as_str()) {
                        if !tid.is_empty() && !tool_outcomes.contains_key(tid) {
                            let tname = m
                                .get("name")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string();
                            let raw_text = tool_message_text(m);
                            let verdict = classify_tool_output(&raw_text);
                            let snippet = redact_secrets(&cut_middle(raw_text.trim(), 550));
                            tool_outcomes.insert(
                                tid.to_string(),
                                ToolOutcome {
                                    tool_name: tname,
                                    verdict,
                                    snippet,
                                },
                            );
                        }
                    }
                }
            }

            if praise_by_text.len() + praise_by_call.len() > MAX_OUTCOME_INDEX {
                praise_by_text.clear();
                praise_by_call.clear();
            }
            if let Some((p, text_key, last_calls)) = detect_praise(msgs) {
                if let Some(k) = text_key {
                    praise_by_text.entry(k).or_insert_with(|| p.clone());
                }
                if p.after_trial {
                    for id in last_calls {
                        praise_by_call.entry(id).or_insert_with(|| p.clone());
                    }
                }
            }

            let Some(sig) = rec.get("signals").and_then(|v| v.as_object()) else {
                return true;
            };
            let b = |k: &str| sig.get(k).and_then(|v| v.as_bool()).unwrap_or(false);

            let resp_fin = rec
                .get("response")
                .and_then(|r| r.get("finish_reason"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let clean_resp = !b("has_loop_suspect")
                && !b("hit_max_tokens")
                && !b("client_aborted")
                && resp_fin != "length";

            let resp_tc_pairs = extract_response_tool_calls(&rec);
            let resp_tcs: Vec<String> = resp_tc_pairs.iter().map(|(_, n)| n.clone()).collect();

            // Look up exact next-turn execution outcomes for this turn's emitted tool calls!
            let mut linked_outcomes: Vec<(String, ToolOutcome)> = Vec::new();
            for (tid_opt, tname) in &resp_tc_pairs {
                if let Some(tid) = tid_opt {
                    if let Some(mut out) = tool_outcomes.get(tid).cloned() {
                        if out.tool_name.is_empty() {
                            out.tool_name = tname.clone();
                        }
                        linked_outcomes.push((tid.clone(), out));
                    }
                }
            }
            let has_linked = !linked_outcomes.is_empty();
            let any_linked_err = linked_outcomes.iter().any(|(_, o)| o.verdict == ToolVerdict::Error);
            // Verified only when every result of this turn's calls is known to be fine; a result
            // that is unclear verifies nothing.
            let all_linked_ok = has_linked
                && resp_tc_pairs.len() == linked_outcomes.len()
                && linked_outcomes.iter().all(|(_, o)| o.verdict == ToolVerdict::Ok);
            // The model is answering a tool error in this turn (judged here from the results
            // themselves; the proxy's `tool_error_in_prompt` signal is a keyword match).
            let prompt_err = trailing_tool_results(msgs)
                .into_iter()
                .any(|m| classify_tool_output(&tool_message_text(m)) == ToolVerdict::Error);

            // Detect explicit user correction followed by clean recovery/fix!
            let user_corr_opt = if clean_resp {
                detect_user_correction(msgs)
            } else {
                None
            };
            let resp_has_body = !resp_tcs.is_empty()
                || rec
                    .get("response")
                    .and_then(|r| r.get("content"))
                    .and_then(|v| v.as_str())
                    .map(|s| s.trim().chars().count() >= 24)
                    .unwrap_or(false);

            // Did the user praise this turn afterwards? Its text, or the call that finally worked.
            let resp_text = rec
                .get("response")
                .and_then(|r| r.get("content"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let praise: Option<Praise> = if clean_resp && !any_linked_err {
                turn_text_key(resp_text)
                    .and_then(|k| praise_by_text.get(&k).cloned())
                    .or_else(|| {
                        resp_tc_pairs
                            .iter()
                            .filter_map(|(id, _)| id.as_ref())
                            .find_map(|id| praise_by_call.get(id).cloned())
                    })
            } else {
                None
            };
            let detour = detour_after_error(msgs, &resp_tcs);

            // Classify episode kind (user corrections, recoveries, verified failures, verified successes, loops)
            let mut triggered: Vec<&'static str> = Vec::new();
            let episode_kind: &'static str;

            if user_corr_opt.is_some() && clean_resp && !any_linked_err && (all_linked_ok || (resp_tcs.is_empty() && resp_has_body)) {
                // Highest-value signal: model made a mistake -> user pointed it out -> model fixed it cleanly!
                triggered.push("user_correction");
                if all_linked_ok {
                    triggered.push("verified_recovery");
                }
                episode_kind = "user_correction";
            } else if praise.is_some() && args.include_tool_errors && prompt_err && all_linked_ok {
                // A fix after an error that the user then praised.
                triggered.push("tool_err");
                triggered.push("verified_recovery");
                triggered.push("praised");
                episode_kind = "tool_recovery";
            } else if praise.is_some() && (all_linked_ok || (resp_tcs.is_empty() && resp_has_body)) {
                // The user said it was good: the reward needs no judge.
                triggered.push("praised");
                if praise.as_ref().is_some_and(|p| p.after_trial) {
                    triggered.push("after_trial");
                }
                episode_kind = "praised";
            } else if args.include_loops && (b("has_loop_suspect") || b("hit_max_tokens")) {
                triggered.push("loop_or_len");
                episode_kind = "loop_retry_abort";
            } else if args.include_aborts && b("client_aborted") {
                triggered.push("abort");
                episode_kind = "loop_retry_abort";
            } else if args.include_retries && b("is_retry") {
                triggered.push("retry");
                episode_kind = "loop_retry_abort";
            } else if args.include_tool_errors && any_linked_err {
                // Exact failing tool call turn whose next-turn result came back ERROR!
                triggered.push("tool_call_failed");
                if prompt_err {
                    triggered.push("tool_err");
                }
                episode_kind = "tool_failure";
            } else if args.include_tool_errors && prompt_err && clean_resp && all_linked_ok {
                // Gold-tier: saw a tool error -> emitted a fix -> verified OK next turn!
                triggered.push("tool_err");
                triggered.push("verified_recovery");
                episode_kind = "tool_recovery";
            } else if args.include_successes && clean_resp && all_linked_ok && !resp_tcs.is_empty() {
                // Verified clean success ("うまくいったもの")
                triggered.push("verified_tool_success");
                if detour {
                    triggered.push("detour");
                }
                episode_kind = "tool_success";
            } else {
                return true;
            }

            // Enforce balanced bucket quotas
            let cur_bucket = *kind_counts.get(episode_kind).unwrap_or(&0);
            let bucket_cap = match episode_kind {
                "user_correction" => cap_user_corr,
                "tool_recovery" => cap_recovery,
                "tool_failure" => cap_failure,
                "tool_success" => cap_success,
                "praised" => cap_recovery,
                _ => cap_loop_abort,
            };
            if cur_bucket >= bucket_cap {
                return true;
            }

            // Enforce per-tool diversity (never throttle user_correction or tool_recovery!)
            if let Some(primary_tool) = resp_tcs.first() {
                let tc_cnt = *tool_usage_in_dreams.get(primary_tool).unwrap_or(&0);
                if !matches!(episode_kind, "tool_recovery" | "user_correction" | "praised") && tc_cnt >= per_tool_cap {
                    return true;
                }
            }

            let trimmed = trim_messages(msgs, args.max_chars);
            let hash_bytes = serde_json::to_vec(&trimmed).unwrap_or_default();
            let h = fnv1a_hex(&hash_bytes);
            if !seen.insert(h.clone()) {
                return true;
            }

            let raw_tools = req
                .get("tools")
                .and_then(|v| v.as_array())
                .cloned()
                .unwrap_or_default();
            let pruned = prune_tools(&raw_tools, &trimmed, &resp_tcs, args.max_tools);
            if !raw_tools.is_empty() {
                pruned_tools_before += raw_tools.len();
                pruned_tools_after += pruned.len();
            }

            let verifier = if !pruned.is_empty() {
                "tool_schema"
            } else {
                "anti_loop"
            };

            let mut require_tool_call = false;
            let mut expected_tool: Option<String> = None;
            if verifier == "tool_schema" && clean_resp && !resp_tcs.is_empty() {
                let pruned_names: HashSet<String> = pruned
                    .iter()
                    .filter_map(|t| tool_name(t).map(|s| s.to_string()))
                    .collect();
                if episode_kind == "tool_recovery" || episode_kind == "tool_success" {
                    require_tool_call = true;
                    if args.infer_expected_tool {
                        let prev_tools = last_assistant_tool_names(&trimmed);
                        let cand = if episode_kind == "tool_recovery" {
                            resp_tcs
                                .iter()
                                .find(|t| pruned_names.contains(*t) && !prev_tools.contains(*t))
                                .or_else(|| resp_tcs.iter().find(|t| pruned_names.contains(*t)))
                        } else {
                            resp_tcs.iter().find(|t| pruned_names.contains(*t))
                        };
                        if let Some(et) = cand {
                            expected_tool = Some(et.clone());
                            expected_tool_count += 1;
                        }
                    }
                }
            }

            let max_tokens = req
                .get("max_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(1024)
                .clamp(256, 1536);

            let user = rec
                .get("user")
                .and_then(|v| v.as_str())
                .unwrap_or(&user_fallback);

            let outcomes_json: Vec<Value> = linked_outcomes
                .iter()
                .map(|(tid, o)| {
                    json!({
                        "tool_call_id": tid,
                        "tool_name": o.tool_name,
                        "is_error": o.verdict == ToolVerdict::Error,
                        "verdict": o.verdict.as_str(),
                        "snippet": o.snippet,
                    })
                })
                .collect();

            let mut task_obj = Map::new();
            task_obj.insert("id".into(), json!(format!("dream_{}", &h[..10])));
            task_obj.insert("source".into(), json!("waking_log"));
            task_obj.insert("episode_kind".into(), json!(episode_kind));
            task_obj.insert("dream_triggers".into(), json!(triggered));
            task_obj.insert("user".into(), json!(user));
            task_obj.insert("verifier".into(), json!(verifier));
            task_obj.insert("require_tool_call".into(), json!(require_tool_call));
            if let Some(et) = expected_tool {
                task_obj.insert("expected_tool".into(), json!(et));
            }
            if !resp_tcs.is_empty() {
                task_obj.insert("observed_tools".into(), json!(resp_tcs));
            }
            task_obj.insert("observed_response".into(), extract_observed_response(&rec));
            if !outcomes_json.is_empty() {
                task_obj.insert("observed_tool_outcomes".into(), Value::Array(outcomes_json));
            }
            let prior_err = if prompt_err { last_tool_error_snippet(msgs) } else { None };
            if let Some(pe) = &prior_err {
                task_obj.insert("prior_error_snippet".into(), json!(pe));
            }
            let note = outcome_note(
                episode_kind,
                &linked_outcomes,
                prior_err.as_deref(),
                user_corr_opt.as_ref().map(|(_, c)| c.as_str()),
                praise.as_ref(),
            );
            if !note.is_empty() {
                // Self-distill replaces this with its own reading when it writes a lesson.
                task_obj.insert("hindsight_note".into(), json!(note));
            }
            task_obj.insert("dream_weight".into(), json!(episode_weight(episode_kind, praise.as_ref(), detour)));
            if let Some(p) = &praise {
                task_obj.insert("praise".into(), json!(if p.after_trial { "after_trial" } else { "first_try" }));
                task_obj.insert("praise_text".into(), json!(p.text));
            }
            if let Some((prior_mistake, user_corr)) = user_corr_opt {
                task_obj.insert("prior_assistant_mistake".into(), json!(prior_mistake));
                task_obj.insert("user_correction_text".into(), json!(user_corr));
            }
            task_obj.insert("messages".into(), Value::Array(trimmed));
            task_obj.insert("tools".into(), Value::Array(pruned));
            task_obj.insert("max_tokens".into(), json!(max_tokens));

            *kind_counts.entry(episode_kind).or_insert(0) += 1;
            if let Some(primary_tool) = resp_tcs.first() {
                *tool_usage_in_dreams.entry(primary_tool.clone()).or_insert(0) += 1;
            }
            dreams.push(Value::Object(task_obj));
            true
        })?;
    }

    // Optional model-driven self-distillation step (skills + hindsight teacher notes)
    if args.self_distill && !dreams.is_empty() {
        let (enriched, _stats) = run_self_distill(dreams, &args.self_distill_cfg)?;
        dreams = trim_balanced_dreams(enriched, wanted, args.include_successes);
    }

    if let Some(parent) = args.out_jsonl.parent() {
        fs::create_dir_all(parent)?;
    }
    let out_f = File::create(&args.out_jsonl)?;
    let mut w = BufWriter::new(out_f);
    for d in &dreams {
        writeln!(w, "{}", serde_json::to_string(d)?)?;
    }
    w.flush()?;

    let mut final_kind_counts: HashMap<String, usize> = HashMap::new();
    for d in &dreams {
        let k = d.get("episode_kind").and_then(|v| v.as_str()).unwrap_or("unknown");
        *final_kind_counts.entry(k.to_string()).or_insert(0) += 1;
    }

    let denom = dreams
        .iter()
        .filter(|d| !d["tools"].as_array().map_or(true, |a| a.is_empty()))
        .count()
        .max(1) as f64;
    let avg_before = if pruned_tools_after > 0 {
        pruned_tools_before as f64 / denom
    } else {
        0.0
    };
    let avg_after = if pruned_tools_after > 0 {
        pruned_tools_after as f64 / denom
    } else {
        0.0
    };

    println!(
        "[tsuki-distill] Extracted {} dream episodes (scanned {} lines across {} files in {:.2}s)",
        dreams.len(),
        scanned_lines,
        files.len(),
        t0.elapsed().as_secs_f64()
    );
    println!(
        "[tsuki-distill] Episode kinds: {:?} | Unique tools: {} | Tool pruning: {:.1} -> {:.1} | Inferred expected_tool: {}",
        final_kind_counts,
        tool_usage_in_dreams.len(),
        avg_before,
        avg_after,
        expected_tool_count
    );
    println!("[tsuki-distill] Wrote -> {}", args.out_jsonl.display());
    Ok(dreams.len())
}

/// Trims an over-extracted episode list down to `max_tasks` while preserving balanced per-kind
/// quotas (sized to `max_tasks`) rather than blindly truncating newest-first. Any unused slots
/// are filled in original order so `max_tasks` is reached whenever enough episodes exist.
fn trim_balanced_dreams(episodes: Vec<Value>, max_tasks: usize, include_successes: bool) -> Vec<Value> {
    if episodes.len() <= max_tasks {
        return episodes;
    }
    let cap_user_corr = ((max_tasks as f64) * 0.35).ceil() as usize;
    let cap_recovery = ((max_tasks as f64) * 0.35).ceil() as usize;
    let cap_failure = ((max_tasks as f64) * 0.30).ceil() as usize;
    let cap_success = if include_successes {
        ((max_tasks as f64) * 0.35).ceil() as usize
    } else {
        0
    };
    let cap_loop_abort = ((max_tasks as f64) * 0.20).ceil() as usize;

    let mut counts: HashMap<String, usize> = HashMap::new();
    let mut kept: Vec<Value> = Vec::with_capacity(max_tasks);
    let mut overflow: Vec<Value> = Vec::new();
    for ep in episodes {
        let kind = ep
            .get("episode_kind")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown");
        let cap = match kind {
            "user_correction" => cap_user_corr,
            "tool_recovery" => cap_recovery,
            "tool_failure" => cap_failure,
            "tool_success" => cap_success,
            "praised" => cap_recovery,
            _ => cap_loop_abort,
        };
        let cur = *counts.get(kind).unwrap_or(&0);
        if kept.len() < max_tasks && cur < cap {
            *counts.entry(kind.to_string()).or_insert(0) += 1;
            kept.push(ep);
        } else {
            overflow.push(ep);
        }
    }
    for ep in overflow {
        if kept.len() >= max_tasks {
            break;
        }
        kept.push(ep);
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    fn verdict(s: &str) -> ToolVerdict {
        classify_tool_output(s)
    }

    #[test]
    fn praise_after_trial_marks_the_call_that_worked() {
        let msgs = vec![
            json!({"role": "user", "content": "open the config"}),
            call("c1", "fs_read", "{}"),
            json!({"role": "tool", "tool_call_id": "c1", "content": "Error: file not found"}),
            call("c2", "fs_read", "{}"),
            json!({"role": "tool", "tool_call_id": "c2", "content": "max_rows = 100"}),
            json!({"role": "assistant", "content": "The config sets max_rows to 100."}),
            json!({"role": "user", "content": "Finally, thanks!"}),
        ];
        let (p, text_key, last) = detect_praise(&msgs).expect("praise");
        assert!(p.after_trial);
        assert_eq!(last, vec!["c2".to_string()]);
        assert_eq!(text_key, turn_text_key("The config sets max_rows   to 100."));
        assert_eq!(episode_weight("praised", Some(&p), false), 2.0);
    }

    #[test]
    fn praise_on_the_first_try_counts_less_and_a_correction_is_not_praise() {
        let first = vec![
            json!({"role": "user", "content": "how many rows?"}),
            json!({"role": "assistant", "content": "There are 482113 rows."}),
            json!({"role": "user", "content": "すごい！ありがとう"}),
        ];
        let (p, _, _) = detect_praise(&first).expect("praise");
        assert!(!p.after_trial);
        assert_eq!(episode_weight("praised", Some(&p), false), 0.5);
        let corrected = vec![
            json!({"role": "user", "content": "how many rows?"}),
            json!({"role": "assistant", "content": "There are 482113 rows."}),
            json!({"role": "user", "content": "thanks, but that's wrong: use replica-2"}),
        ];
        assert!(detect_praise(&corrected).is_none());
        // A question that happens to contain a cue is not praise; client metadata is skipped.
        let question = vec![
            json!({"role": "user", "content": "load it"}),
            json!({"role": "assistant", "content": "The overlay is loaded now."}),
            json!({"role": "user", "content": "<now>Fri, Dec 11, 2026</now>\nm, so is this overlay? I still don't understand how it works"}),
        ];
        assert!(detect_praise(&question).is_none());
        let tagged = vec![
            json!({"role": "user", "content": "load it"}),
            json!({"role": "assistant", "content": "The overlay is loaded now."}),
            json!({"role": "user", "content": "<now>Fri, Dec 11, 2026</now>\nGreat, thanks! Next, the report."}),
        ];
        assert!(detect_praise(&tagged).is_some());
        assert_eq!(episode_weight("tool_success", None, true), 1.0);
        assert_eq!(episode_weight("tool_success", None, false), 0.5);
    }

    #[test]
    fn praise_word_boundaries_polite_requests_and_attr_tags() {
        // Substring false positives must not fire.
        assert!(!has_praise_cue("Filter rows greater than 100."));
        assert!(!has_praise_cue("Integrate the two services."));
        assert!(!has_praise_cue("Finally, check the stderr log."));
        assert!(!has_praise_cue("Nice to have: dark mode."));
        assert!(!has_praise_cue("Thanks in advance for checking."));
        assert!(!has_praise_cue("ここを直してもらえると助かる"));
        assert!(!has_praise_cue("確認していただければ助かります"));
        // Real praise still fires, including after XML tags with attributes.
        assert!(has_praise_cue("<now tz=\"UTC\">2026-12-12</now>\nGreat! Now export CSV."));
        assert!(has_praise_cue("Finally worked, moving on."));
        assert!(has_praise_cue("助かった！次をお願いします"));
        assert!(has_praise_cue("助かる！ありがとう"));
    }

    #[test]
    fn trim_balanced_dreams_keeps_per_kind_balance() {
        let mut eps = Vec::new();
        // 10 tool_success newest, followed by 4 tool_recovery and 4 user_correction.
        for i in 0..10 {
            eps.push(json!({"id": format!("s{i}"), "episode_kind": "tool_success"}));
        }
        for i in 0..4 {
            eps.push(json!({"id": format!("r{i}"), "episode_kind": "tool_recovery"}));
        }
        for i in 0..4 {
            eps.push(json!({"id": format!("u{i}"), "episode_kind": "user_correction"}));
        }
        let kept = trim_balanced_dreams(eps, 10, true);
        assert_eq!(kept.len(), 10);
        let n_s = kept.iter().filter(|e| e["episode_kind"] == "tool_success").count();
        let n_r = kept.iter().filter(|e| e["episode_kind"] == "tool_recovery").count();
        let n_u = kept.iter().filter(|e| e["episode_kind"] == "user_correction").count();
        assert_eq!(n_s, 4); // ceil(10 * 0.35) = 4
        assert_eq!(n_r, 4);
        assert_eq!(n_u, 2); // remaining slots filled from user_correction
    }

    #[test]
    fn data_that_mentions_errors_is_not_a_failed_call() {
        // A source file read with `cat`: the words are in the data, not in the tool's report.
        let source = "MASK = (1 << 64) - 1\n\ndef time_multiply(a, b):\n    # raise an error on invalid input\n    if b == 0:\n        raise ValueError('invalid divisor')\n    return (a * b) & MASK\n";
        assert_ne!(verdict(source), ToolVerdict::Error);
        // A chat log read with `cat`.
        assert_ne!(verdict("Hi\n[User current time: 2026-12-09 11:50]\nHi! How can I help?\nThe build failed yesterday, can you look?"), ToolVerdict::Error);
        // Test output that prints numbers under a heading with the word "error".
        assert_ne!(verdict("OLD inv-multiply: 1135527163341905 -> [1135, 972]\nmax error = 0 ticks\nall 2000 cases match"), ToolVerdict::Error);
        // Such results are not counted as verified successes either.
        assert_eq!(verdict(source), ToolVerdict::Unclear);
    }

    #[test]
    fn ordinary_results_are_ok() {
        assert_eq!(verdict(r#"{"events":[]}"#), ToolVerdict::Ok);
        assert_eq!(verdict(r#"{"ok":true,"path":"x.html","edits":[{"line":1113,"replaced":1}]}"#), ToolVerdict::Ok);
        assert_eq!(verdict(r#"{"imapConfigured":true,"lastError":null,"total":34,"emails":[{"subject":"Payment failed"}]}"#), ToolVerdict::Ok);
        assert_eq!(verdict(r#"{"error": null, "result": "done"}"#), ToolVerdict::Ok);
        assert_eq!(verdict("total 12\n-rw-r--r-- 1 user user 120 notes.txt"), ToolVerdict::Ok);
        assert_eq!(verdict("build finished\nexit code: 0"), ToolVerdict::Ok);
        // A long result the client shortened: the preview is the start of a JSON result.
        assert_eq!(
            verdict(r#"{"truncated":true,"originalChars":15554,"preview":"{\"imapConfigured\":true,\"lastError\":null,\"emails\":[{\"subject\":\"Invalid login attempt"}"#),
            ToolVerdict::Ok
        );
    }

    #[test]
    fn what_the_tool_reports_as_an_error_is_an_error() {
        assert_eq!(verdict("Traceback (most recent call last):\n  File \"gpt_tools.py\", line 12, in <module>\nKeyError: 'x'"), ToolVerdict::Error);
        assert_eq!(verdict("Error running 'extract': Traceback (most recent call last): ..."), ToolVerdict::Error);
        assert_eq!(verdict("cat: /sd/py/nope.py: No such file or directory"), ToolVerdict::Error);
        assert_eq!(verdict("running tests...\n3 passed\nexit code: 2"), ToolVerdict::Error);
        assert_eq!(verdict("some output\nmore output\nValueError: bad value"), ToolVerdict::Error);
        assert_eq!(verdict(r#"{"ok":false,"message":"file is locked"}"#), ToolVerdict::Error);
        assert_eq!(verdict(r#"{"error":"old_string not found in file"}"#), ToolVerdict::Error);
        assert_eq!(verdict(r#"{"isError":true,"content":[{"type":"text","text":"boom"}]}"#), ToolVerdict::Error);
        assert_eq!(verdict(r#"{"content":[{"type":"text","text":"Error: page.goto: Timeout 50000ms exceeded"}]}"#), ToolVerdict::Error);
        assert_eq!(verdict(r#"{"stdout":"","stderr":"bash: foo: command not found","exit_code":127}"#), ToolVerdict::Error);
        assert_eq!(verdict(r#"{"truncated":true,"preview":"{\"ok\":false,\"error\":\"quota exceeded"}"#), ToolVerdict::Error);
    }

    fn user(text: &str) -> Value {
        json!({"role": "user", "content": text})
    }
    fn call(id: &str, name: &str, args: &str) -> Value {
        json!({"role": "assistant", "content": "", "tool_calls": [{"id": id, "type": "function", "function": {"name": name, "arguments": args}}]})
    }
    fn result(id: &str, text: &str) -> Value {
        json!({"role": "tool", "tool_call_id": id, "content": text})
    }
    fn roles(msgs: &[Value]) -> Vec<&str> {
        msgs.iter().map(msg_role).collect()
    }
    /// Every tool result in the conversation follows the assistant message that made its call.
    fn no_orphan_results(msgs: &[Value]) -> bool {
        let mut open: HashSet<String> = HashSet::new();
        for m in msgs {
            match msg_role(m) {
                "tool" => {
                    let id = m.get("tool_call_id").and_then(|v| v.as_str()).unwrap_or("");
                    if !open.contains(id) {
                        return false;
                    }
                }
                _ => {
                    open.clear();
                    if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
                        open.extend(tcs.iter().filter_map(|t| t.get("id").and_then(|v| v.as_str()).map(String::from)));
                    }
                }
            }
        }
        true
    }

    #[test]
    fn trimming_keeps_the_request_and_the_call_with_its_result() {
        // A huge tool result used to push the user's request and the call itself out.
        let big = format!("START {} END", "x".repeat(20_000));
        let msgs = vec![
            json!({"role": "system", "content": "You are an assistant."}),
            user("Please check my calendar for today."),
            call("c1", "list_events", r#"{"days":1}"#),
            result("c1", &big),
        ];
        let t = trim_messages(&msgs, 4000);
        assert_eq!(roles(&t), ["system", "user", "assistant", "tool"]);
        assert_eq!(t[1]["content"], "Please check my calendar for today.");
        let kept = t[3]["content"].as_str().unwrap();
        assert!(kept.starts_with("START") && kept.ends_with("END"), "start and end of the result are kept");
        assert!(kept.contains("characters omitted"));
        assert!(t.iter().map(msg_chars).sum::<usize>() <= 4000);
        assert!(no_orphan_results(&t));
    }

    #[test]
    fn trimming_drops_whole_steps_oldest_first() {
        let mut msgs = vec![json!({"role": "system", "content": "sys"}), user("Find the bug in time_mul.py and fix it.")];
        for i in 0..12 {
            msgs.push(call(&format!("c{i}"), "run_python", &format!("{{\"code\":\"step {i} {}\"}}", "y".repeat(300))));
            msgs.push(result(&format!("c{i}"), &format!("output of step {i} {}", "z".repeat(500))));
        }
        let t = trim_messages(&msgs, 4000);
        assert_eq!(msg_role(&t[0]), "system");
        assert_eq!(t[1]["content"], "Find the bug in time_mul.py and fix it.", "the request survives a long tool loop");
        assert!(no_orphan_results(&t));
        // The newest step is there, the oldest is not.
        let all = serde_json::to_string(&t).unwrap();
        assert!(all.contains("output of step 11") && all.contains("step 11 "));
        assert!(!all.contains("output of step 0 "));
        // Steps are whole: as many calls as results.
        let n_calls = t.iter().filter(|m| m.get("tool_calls").is_some()).count();
        let n_results = t.iter().filter(|m| msg_role(m) == "tool").count();
        assert_eq!(n_calls, n_results);
        assert!(n_calls >= 2);
    }

    #[test]
    fn trimming_keeps_parallel_calls_together_and_drops_stray_results() {
        let msgs = vec![
            json!({"role": "system", "content": "sys"}),
            result("gone", "a result whose call is not in the conversation"),
            user("Check mail and calendar."),
            json!({"role": "assistant", "content": "", "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "check_emails", "arguments": "{}"}},
                {"id": "b", "type": "function", "function": {"name": "list_events", "arguments": "{}"}}]}),
            result("a", &"m".repeat(9000)),
            result("b", r#"{"events":[]}"#),
        ];
        let t = trim_messages(&msgs, 3000);
        assert_eq!(roles(&t), ["system", "user", "assistant", "tool", "tool"]);
        assert!(no_orphan_results(&t));
        assert_eq!(t[4]["content"], r#"{"events":[]}"#);
    }

    #[test]
    fn pictures_become_a_marker() {
        let picture = json!({"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{}", "A".repeat(50_000))}});
        let msgs = vec![
            json!({"role": "system", "content": "sys"}),
            json!({"role": "user", "content": [{"type": "text", "text": "What is in this picture?"}, picture]}),
        ];
        for limit in [100, 4000] {
            let t = trim_messages(&msgs, limit);
            assert_eq!(t[1]["content"], "What is in this picture?\n[image]");
            assert!(serde_json::to_string(&t).unwrap().len() < 500);
        }
    }

    #[test]
    fn a_short_conversation_is_left_as_it_is() {
        let msgs = vec![json!({"role": "system", "content": "sys"}), user("hi"), json!({"role": "assistant", "content": "hello"}), user("thanks")];
        assert_eq!(trim_messages(&msgs, 4000), msgs);
    }

    // ---- whole pipeline on a small synthetic log ----

    fn log_line(messages: Vec<Value>, response: Value, signals: Value) -> String {
        let tools = json!([{"type": "function", "function": {"name": "run_python", "description": "Run Python code", "parameters": {"type": "object", "properties": {"code": {"type": "string"}}}}},
                           {"type": "function", "function": {"name": "command_with_return", "description": "Run a shell command", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}]);
        json!({"ts": "2026-12-10T00:00:00Z", "user": "u", "request": {"messages": messages, "tools": tools, "max_tokens": 1024}, "response": response, "signals": signals}).to_string()
    }
    fn resp_call(id: &str, name: &str, args: &str) -> Value {
        json!({"content": "", "finish_reason": "tool_calls", "tool_calls": [{"id": id, "type": "function", "function": {"name": name, "arguments": args}}]})
    }

    #[test]
    fn episodes_are_labelled_from_what_the_tools_reported() {
        let dir = std::env::temp_dir().join(format!("tsuki_distill_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let logs = dir.join("logs").join("u");
        fs::create_dir_all(&logs).unwrap();
        let sys = json!({"role": "system", "content": "You are an assistant."});
        let no_sig = json!({});
        // Conversation A: `cat` of a file whose text contains "error" -> not a failure.
        let a_req = user("Show me time_mul.py");
        let a_call = call("a1", "command_with_return", r#"{"command":"cat /sd/py/time_mul.py"}"#);
        let a_res = result("a1", "MASK = 1\n# raise an error on invalid input\ndef f(): pass");
        // Conversation B: a failing call, then a fix that works.
        let b_req = user("Run the timing test.");
        let b_call1 = call("b1", "run_python", r#"{"code":"import time_mul\ntime_mul.run()"}"#);
        let b_res1 = result("b1", "Traceback (most recent call last):\n  File \"x.py\", line 1\nModuleNotFoundError: No module named 'time_mul'");
        let b_call2 = call("b2", "run_python", r#"{"code":"import sys\nsys.path.append('/sd/py')\nimport time_mul\ntime_mul.run()"}"#);
        let b_res2 = result("b2", "all 2000 cases match\nexit code: 0");
        let lines = [
            log_line(vec![sys.clone(), a_req.clone()], resp_call("a1", "command_with_return", r#"{"command":"cat /sd/py/time_mul.py"}"#), no_sig.clone()),
            log_line(vec![sys.clone(), a_req, a_call, a_res], json!({"content": "Here is the file, it defines f().", "finish_reason": "stop"}), no_sig.clone()),
            log_line(vec![sys.clone(), b_req.clone()], resp_call("b1", "run_python", r#"{"code":"import time_mul\ntime_mul.run()"}"#), no_sig.clone()),
            log_line(vec![sys.clone(), b_req.clone(), b_call1.clone(), b_res1.clone()], resp_call("b2", "run_python", r#"{"code":"import sys\nsys.path.append('/sd/py')\nimport time_mul\ntime_mul.run()"}"#), json!({"tool_error_in_prompt": true})),
            log_line(vec![sys, b_req, b_call1, b_res1, b_call2, b_res2], json!({"content": "The timing test passes: all 2000 cases match.", "finish_reason": "stop"}), no_sig),
        ];
        fs::write(logs.join("2026-12-10.jsonl"), lines.join("\n") + "\n").unwrap();

        let out = dir.join("episodes.jsonl");
        let args = DistillArgs { waking_log_dir: dir.join("logs"), out_jsonl: out.clone(), ..DistillArgs::default() };
        let n = run_distill(&args).unwrap();
        let eps: Vec<Value> = fs::read_to_string(&out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        let _ = fs::remove_dir_all(&dir);
        assert_eq!(n, eps.len());
        let kind_of = |call_id: &str| -> Vec<String> {
            eps.iter()
                .filter(|e| e["observed_response"]["tool_calls"][0]["id"] == call_id)
                .map(|e| e["episode_kind"].as_str().unwrap().to_string())
                .collect()
        };
        assert_eq!(kind_of("a1"), Vec::<String>::new(), "an unclear result is neither a success nor a failure");
        assert_eq!(kind_of("b1"), ["tool_failure"]);
        assert_eq!(kind_of("b2"), ["tool_recovery"]);
        for e in &eps {
            let msgs = e["messages"].as_array().unwrap();
            assert!(msgs.iter().any(|m| msg_role(m) == "user"), "every episode keeps the user's request");
            assert!(no_orphan_results(msgs));
        }
        let rec = eps.iter().find(|e| e["episode_kind"] == "tool_recovery").unwrap();
        assert!(rec["prior_error_snippet"].as_str().unwrap().contains("ModuleNotFoundError"));
    }
}
