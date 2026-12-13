//! Model-driven self-distillation (`self_distill.rs`):
//!
//! Uses the local model itself (via OpenAI-compatible `/v1/chat/completions`, e.g. SmallTide)
//! to reflect on real waking-log episodes (tool_recovery, tool_failure, tool_success,
//! loop_retry_abort) together with their actual next-turn execution outcomes, and distill:
//!
//!   1. Reusable Skill Library (`skills/distilled_skills.jsonl` + `skills/DISTILLED_SKILLS.md`)
//!      capturing what worked, what failed, and concrete trigger/do/avoid rules.
//!   2. Per-episode `hindsight_note` + `distilled_skill` fields attached directly to
//!      `tasks/distilled_waking.jsonl` so `tsuki dream --opsd` can run dense token-level
//!      Hindsight On-Policy Self-Distillation on the exact same Method-B 48L engine.

use crate::http_client::http_post_json;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use crate::distiller::cut_middle;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct SelfDistillConfig {
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub skills_dir: std::path::PathBuf,
    pub concurrency: usize,
    pub timeout_secs: u64,
    pub drop_low_value: bool,
}

impl Default for SelfDistillConfig {
    fn default() -> Self {
        Self {
            base_url: "http://127.0.0.1:8001".into(),
            model: "inkling-2-mini".into(),
            api_key: None,
            skills_dir: std::path::PathBuf::from("skills"),
            concurrency: 2,
            timeout_secs: 120,
            // Volume over sharp rules: an episode with no lesson is still trained, at half weight.
            drop_low_value: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistilledSkill {
    pub skill_name: String,
    pub title: String,
    pub category: String, // "tool_recovery" | "tool_failure" | "tool_success" | "workflow"
    pub tools: Vec<String>,
    pub when_to_use: String,
    pub skill_rule: String,
    pub avoid: String,
    pub hindsight_note: String,
    pub success_count: usize,
    pub recovery_count: usize,
    pub failure_count: usize,
    pub source_episodes: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct ModelDistillJson {
    /// One sentence: what the assistant did and what came of it.
    #[serde(default)]
    what_happened: String,
    /// The model's own reading of the turn: `mistake`, `good` or `unclear`. It is a second
    /// opinion on the label the log scan gave the episode.
    #[serde(default)]
    action_was: String,
    #[serde(default)]
    cause: String,
    #[serde(default = "default_true", alias = "reward_clear")]
    worth_keeping: bool,
    #[serde(default)]
    skill_name: String,
    #[serde(default)]
    title: String,
    #[serde(default)]
    category: String,
    #[serde(default)]
    when_to_use: String,
    #[serde(default)]
    skill_rule: String,
    #[serde(default)]
    avoid: String,
    #[serde(default)]
    hindsight_note: String,
}

fn default_true() -> bool {
    true
}

fn take_chars(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i >= max_chars {
            out.push_str("...[truncated]");
            break;
        }
        out.push(ch);
    }
    out
}

fn normalize_slug(raw: &str, fallback: &str) -> String {
    let mut out = String::new();
    let mut prev_us = false;
    for ch in raw.trim().chars() {
        let c = ch.to_ascii_lowercase();
        if c.is_ascii_alphanumeric() {
            out.push(c);
            prev_us = false;
        } else if !prev_us && !out.is_empty() {
            out.push('_');
            prev_us = true;
        }
        if out.len() >= 48 {
            break;
        }
    }
    let trimmed = out.trim_matches('_').to_string();
    if trimmed.len() >= 3 {
        trimmed
    } else {
        fallback.to_string()
    }
}

/// Extracts the first balanced JSON object `{...}` from a model reply (handles markdown fences and `<think>`).
fn extract_json_object(raw: &str) -> Option<String> {
    let stripped = if let Some(idx) = raw.rfind("</think>") {
        &raw[idx + "</think>".len()..]
    } else {
        raw
    };

    let bytes = stripped.as_bytes();
    let mut start = None;
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;

    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => {
                if depth == 0 {
                    start = Some(i);
                }
                depth += 1;
            }
            b'}' => {
                if depth > 0 {
                    depth -= 1;
                    if depth == 0 {
                        if let Some(s) = start {
                            return Some(stripped[s..=i].to_string());
                        }
                    }
                }
            }
            _ => {}
        }
    }
    None
}

/// Cuts a text at the end of a sentence (or a word) so that a shortened rule still reads as one.
fn cut_sentence(s: &str, max_chars: usize) -> String {
    let s = s.trim();
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let head: String = s.chars().take(max_chars).collect();
    let min_keep = max_chars / 2;
    // A full stop ends a sentence only when a space follows it: the dots in `System.IO.File`,
    // `/mnt/c/...` or `file.py` do not.
    let chars: Vec<(usize, char)> = head.char_indices().collect();
    let sentence_end = chars
        .iter()
        .enumerate()
        .filter(|(n, (i, c))| {
            *i >= min_keep
                && match c {
                    '。' => true,
                    '.' | ';' => chars.get(n + 1).map_or(false, |(_, next)| next.is_whitespace()),
                    _ => false,
                }
        })
        .map(|(_, (i, c))| i + c.len_utf8())
        .last();
    if let Some(end) = sentence_end {
        return head[..end].trim_end_matches(';').trim().to_string();
    }
    match head.rfind(' ') {
        Some(sp) if sp >= min_keep => format!("{}…", head[..sp].trim_end_matches(|c: char| c == ',' || c == ':')),
        _ => format!("{head}…"),
    }
}

fn message_text(m: &Value) -> String {
    match m.get("content") {
        Some(Value::String(st)) => st.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .map(|p| p.get("text").and_then(|t| t.as_str()).unwrap_or("[image]"))
            .collect::<Vec<_>>()
            .join("\n"),
        Some(Value::Null) | None => String::new(),
        Some(other) => other.to_string(),
    }
}

fn indent(text: &str) -> String {
    text.trim().replace('\n', "\n    ")
}

fn push_tool_calls(s: &mut String, label: &str, m: &Value, max_calls: usize, arg_chars: usize) {
    if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
        for tc in tcs.iter().take(max_calls) {
            let f = tc.get("function").unwrap_or(tc);
            let n = f.get("name").and_then(|v| v.as_str()).unwrap_or("?");
            let a = match f.get("arguments") {
                Some(Value::String(st)) => st.clone(),
                Some(other) => other.to_string(),
                None => String::new(),
            };
            s.push_str(&format!("  {label} {n}({})\n", indent(&cut_middle(&a, arg_chars))));
        }
        if tcs.len() > max_calls {
            s.push_str(&format!("  (and {} more calls)\n", tcs.len() - max_calls));
        }
    }
}

/// What the log scan's label means, in words the model can check against the evidence.
fn label_meaning(kind: &str, triggers: &[&str]) -> &'static str {
    match kind {
        "tool_failure" => "a tool call made in THIS_TURN came back with an error",
        "tool_recovery" => "THIS_TURN answered a tool error, and the calls it made then succeeded",
        "tool_success" => "the calls made in THIS_TURN succeeded",
        "user_correction" => "the user's message looked like a correction of the assistant, and THIS_TURN is the assistant's next attempt",
        "praised" => "the user clearly praised the result of THIS_TURN afterwards",
        _ if triggers.contains(&"abort") => "the client aborted THIS_TURN before it finished",
        _ if triggers.contains(&"retry") => "THIS_TURN is a second attempt at a request the client sent again",
        _ => "THIS_TURN ran into a repetition loop or hit the length limit",
    }
}

/// The evidence for one episode as the model reads it: the request, the steps since, the turn to
/// judge, and what happened next. `known` lists the lessons already in the library.
fn build_episode_summary(ep: &Value, known: &str) -> String {
    let kind = ep.get("episode_kind").and_then(|v| v.as_str()).unwrap_or("unknown");
    let triggers: Vec<&str> = ep
        .get("dream_triggers")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str()).collect())
        .unwrap_or_default();
    let mut s = String::new();

    if let Some(tools) = ep.get("tools").and_then(|v| v.as_array()) {
        let names: Vec<&str> = tools
            .iter()
            .filter_map(|t| {
                let f = t.get("function").filter(|v| v.is_object()).unwrap_or(t);
                f.get("name").and_then(|v| v.as_str())
            })
            .collect();
        if !names.is_empty() {
            s.push_str(&format!("AVAILABLE_TOOLS: {}\n\n", names.join(", ")));
        }
    }

    let msgs: Vec<&Value> = ep
        .get("messages")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter(|m| m.get("role").and_then(|v| v.as_str()) != Some("system")).collect())
        .unwrap_or_default();
    let role_of = |m: &Value| m.get("role").and_then(|v| v.as_str()).unwrap_or("?").to_string();
    let request_idx = msgs.iter().rposition(|m| role_of(m) == "user");

    s.push_str("USER_REQUEST:\n");
    match request_idx {
        Some(i) => s.push_str(&format!("  {}\n", indent(&cut_middle(message_text(msgs[i]).trim(), 700)))),
        None => s.push_str("  (not in the recorded context)\n"),
    }

    let after: &[&Value] = match request_idx {
        Some(i) => &msgs[i + 1..],
        None => &msgs[..],
    };
    s.push_str("\nSTEPS_SINCE_THE_REQUEST (before THIS_TURN):\n");
    if after.is_empty() {
        s.push_str("  (none: THIS_TURN is the first step)\n");
    }
    let skip = after.len().saturating_sub(8);
    if skip > 0 {
        s.push_str(&format!("  ({skip} earlier steps not shown)\n"));
    }
    for m in &after[skip..] {
        let role = role_of(m);
        let text = message_text(m);
        if role == "tool" {
            s.push_str(&format!("  [tool result] {}\n", indent(&cut_middle(text.trim(), 350))));
            continue;
        }
        if !text.trim().is_empty() {
            s.push_str(&format!("  [{role} said] {}\n", indent(&cut_middle(text.trim(), 300))));
        }
        push_tool_calls(&mut s, "[assistant called]", m, 2, 300);
    }

    if let Some(prior_err) = ep.get("prior_error_snippet").and_then(|v| v.as_str()) {
        if !prior_err.trim().is_empty() {
            s.push_str(&format!(
                "\nTOOL_ERROR_THE_ASSISTANT_WAS_ANSWERING:\n  {}\n",
                indent(&cut_middle(prior_err.trim(), 450))
            ));
        }
    }
    if let Some(pm) = ep.get("prior_assistant_mistake").and_then(|v| v.as_str()) {
        if !pm.trim().is_empty() {
            s.push_str(&format!(
                "\nWHAT_THE_ASSISTANT_DID_BEFORE_THE_USER_OBJECTED:\n  {}\n",
                indent(&cut_middle(pm.trim(), 450))
            ));
        }
    }
    if let Some(uc) = ep.get("user_correction_text").and_then(|v| v.as_str()) {
        if !uc.trim().is_empty() {
            s.push_str(&format!("\nWHAT_THE_USER_THEN_SAID:\n  {}\n", indent(&cut_middle(uc.trim(), 450))));
        }
    }

    s.push_str("\nTHIS_TURN (the assistant's action you are judging):\n");
    if let Some(resp) = ep.get("observed_response") {
        push_tool_calls(&mut s, "called", resp, 4, 600);
        if let Some(c) = resp.get("content").and_then(|v| v.as_str()) {
            if !c.trim().is_empty() {
                s.push_str(&format!("  said: {}\n", indent(&cut_middle(c.trim(), 400))));
            }
        }
    }

    s.push_str("\nWHAT_HAPPENED_NEXT (the results of THIS_TURN's calls):\n");
    let outs = ep.get("observed_tool_outcomes").and_then(|v| v.as_array());
    match outs {
        Some(outs) if !outs.is_empty() => {
            for o in outs.iter().take(4) {
                let n = o.get("tool_name").and_then(|v| v.as_str()).unwrap_or("?");
                let status = match o.get("verdict").and_then(|v| v.as_str()) {
                    Some("error") => "ERROR",
                    Some("ok") => "OK",
                    Some(_) => "UNCLEAR",
                    None if o.get("is_error").and_then(|v| v.as_bool()).unwrap_or(false) => "ERROR",
                    None => "OK",
                };
                let snip = o.get("snippet").and_then(|v| v.as_str()).unwrap_or("");
                s.push_str(&format!("  [{status}] {n}: {}\n", indent(&cut_middle(snip.trim(), 450))));
            }
        }
        _ => s.push_str("  (not recorded)\n"),
    }
    if let Some(p) = ep.get("praise_text").and_then(|v| v.as_str()) {
        if !p.trim().is_empty() {
            s.push_str(&format!("\nWHAT_THE_USER_SAID_AFTERWARDS:\n  {}\n", indent(&cut_middle(p.trim(), 300))));
        }
    }

    s.push_str(&format!(
        "\nLABEL_FROM_THE_LOG_SCAN (may be wrong): {kind} = {}\n",
        label_meaning(kind, &triggers)
    ));
    if !known.trim().is_empty() {
        s.push_str(&format!("\nKNOWN_LESSONS (reuse the exact skill_name if yours is the same lesson):\n{known}"));
    }
    s
}

/// The instructions for reading one episode with hindsight. The note is the teacher's view of
/// the turn, written from what happened afterwards; it is not a rule distilled for every case.
const DISTILL_SYSTEM_PROMPT: &str = r#"You read one turn of an AI assistant's real work, together with what happened after it, and write down what the assistant would have done in this turn if it had already known how things turned out.

Your note is never shown to the assistant while it works. Overnight a copy of the assistant reads the conversation with your note added and answers THIS_TURN again, and the assistant is trained a little toward that answer. Many conversations are trained this way each night, each only a little, so the assistant picks up how things are done here gradually, the way a person learns on the job. You do not need to find a rule that holds everywhere. A plain, concrete note about this conversation is what is wanted.

You are given the user's request, the steps since the request, THIS_TURN, and what happened next: the results of its calls, and what the user said afterwards when that was recorded. An automatic scan has labelled the episode; the label is a guess and can be wrong.

1. What happened. Say whether THIS_TURN was a mistake, was good, or cannot be told.
   - Judge from what happened next and from what the user said, not from the label.
   - Clear praise from the user afterwards ("great", "thanks, that's it", "やっとできた") means the result was good.
   - A result that only contains words like "error" or "failed" inside data it returned (a file, a page, a list) is not a failure.
   - An action that was reasonable and failed for an outside reason (a site that is down) is not the assistant's mistake.
   - A call repeated unchanged right after it failed is a mistake.

2. The note (hindsight_note). One or two short sentences (under ~30 words), written as the teacher's view of THIS_TURN:
   - When THIS_TURN fixed an earlier error, followed a user's correction, or succeeded after several tries, say what to do at the first try: the exact tool, parameter or value that worked.
   - When THIS_TURN itself failed, state briefly what went wrong from the error shown; do not invent fixes not in the evidence.
   - When THIS_TURN was good on the first try, state briefly what approach or convention worked without copying one-off IDs, timestamps, or filenames.
   - Stay with this conversation. Concrete environment details (a path prefix, a cluster name, a time zone, a channel) are useful; do not widen them into advice for other situations.
   - Write nothing the evidence does not show. No common-sense advice ("be careful", "verify first").

3. worth_keeping: true when the evidence gives a clear reward signal: an error followed by a fix that worked, a user's correction, the user's praise, or a non-trivial call whose result shows it did what was asked. false for an ordinary turn with no clear signal; it is still kept, at lower weight.

4. Optional lesson. Fill skill_name, title, when_to_use, skill_rule and avoid only when this conversation shows a convention of this environment that will come up again (a path prefix, a required parameter, which cluster or channel to use), and the evidence shows it working. Otherwise leave them as empty strings. If KNOWN_LESSONS already holds the same lesson, reuse its exact skill_name. A new name starts with the tool and says the action: db_query_use_replica.

Privacy. No personal names, email addresses, account details, secrets or user folder names in hindsight_note or the lesson fields; write <path>, <id> or <name>. A fact about the environment that the note is about (a directory, a parameter, a command that works) stays as it is.

Write in English. Output only one JSON object with exactly these keys, in this order:
{
  "what_happened": "one sentence: what the assistant did in THIS_TURN and what came of it",
  "action_was": "mistake" or "good" or "unclear",
  "cause": "one sentence, or an empty string when unclear",
  "worth_keeping": true or false,
  "hindsight_note": "the teacher's view of THIS_TURN, one or two short sentences",
  "skill_name": "snake_case or empty",
  "title": "a short title or empty",
  "category": "user_correction" or "tool_recovery" or "tool_failure" or "tool_success",
  "when_to_use": "one sentence starting with When, or empty",
  "skill_rule": "what to do, or empty",
  "avoid": "the specific mistake seen here, or empty"
}"#;

fn call_model_distill(
    cfg: &SelfDistillConfig,
    ep: &Value,
    known: &str,
) -> Result<ModelDistillJson, String> {
    let summary = build_episode_summary(ep, known);
    let body = json!({
        "model": cfg.model,
        "messages": [
            {"role": "system", "content": DISTILL_SYSTEM_PROMPT},
            {"role": "user", "content": summary}
        ],
        "temperature": 0.2,
        "top_p": 0.9,
        "max_tokens": 16384,
        "reasoning_effort": "medium",
        "chat_template_kwargs": {"enable_thinking": true},
        "stream": false
    });

    let url = format!("{}/v1/chat/completions", cfg.base_url.trim_end_matches('/'));
    let payload = serde_json::to_vec(&body).map_err(|e| e.to_string())?;
    let resp = http_post_json(&url, &payload, cfg.api_key.as_deref(), cfg.timeout_secs)?;
    if resp.status < 200 || resp.status >= 300 {
        return Err(format!(
            "HTTP {}: {}",
            resp.status,
            String::from_utf8_lossy(&resp.body)
        ));
    }

    let v: Value = serde_json::from_slice(&resp.body).map_err(|e| format!("parse resp: {e}"))?;
    let content = v
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|s| s.as_str())
        .unwrap_or("");
    let json_str = extract_json_object(content)
        .ok_or_else(|| format!("no JSON object found in model reply: {}", take_chars(content, 200)))?;
    let parsed: ModelDistillJson =
        serde_json::from_str(&json_str).map_err(|e| format!("invalid distill JSON: {e} | raw={}", take_chars(&json_str, 200)))?;
    Ok(parsed)
}

/// True when the model's reading of the turn (`mistake`, `good`, `unclear`) contradicts the label
/// the log scan gave the episode. A reply without a reading contradicts nothing.
fn label_disagrees(episode_kind: &str, action_was: &str) -> bool {
    // User praise outranks "unclear", but if the model clearly sees a mistake (e.g. a false
    // positive praise cue), leave the episode out rather than training a mistake upward.
    if episode_kind == "praised" {
        return action_was == "mistake";
    }
    let labelled_failed = matches!(episode_kind, "tool_failure" | "loop_retry_abort");
    match action_was {
        "good" => labelled_failed,
        // Both tool_failure and loop_retry_abort are trained negatively, so both need a clear mistake.
        "unclear" => labelled_failed,
        "mistake" => !labelled_failed,
        _ => false,
    }
}

/// How much verified evidence a lesson has: a user's correction and a fix that worked count for
/// more than a plain success, and a failure alone shows what went wrong, not what works.
fn skill_evidence(sk: &DistilledSkill) -> usize {
    let corrected = if sk.category == "user_correction" { 3 } else { 0 };
    corrected + sk.recovery_count * 2 + sk.success_count
}

/// The lessons already in the library, one line each, for the model to reuse names from.
fn known_lessons_text(skills: &BTreeMap<String, DistilledSkill>) -> String {
    let mut items: Vec<&DistilledSkill> = skills.values().collect();
    items.sort_by(|a, b| skill_evidence(b).cmp(&skill_evidence(a)).then_with(|| a.skill_name.cmp(&b.skill_name)));
    let mut out = String::new();
    for sk in items.into_iter().take(30) {
        let what = if sk.when_to_use.trim().is_empty() { &sk.skill_rule } else { &sk.when_to_use };
        out.push_str(&format!("- {}: {}\n", sk.skill_name, cut_sentence(what, 140)));
    }
    out
}

fn load_existing_skills(path: &Path) -> BTreeMap<String, DistilledSkill> {
    let mut map = BTreeMap::new();
    let Ok(f) = File::open(path) else {
        return map;
    };
    for line in BufReader::new(f).lines().map_while(Result::ok) {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if let Ok(sk) = serde_json::from_str::<DistilledSkill>(t) {
            map.insert(sk.skill_name.clone(), sk);
        }
    }
    map
}

fn write_skill_library(
    skills_dir: &Path,
    skills: &BTreeMap<String, DistilledSkill>,
) -> Result<(std::path::PathBuf, std::path::PathBuf), Box<dyn std::error::Error>> {
    fs::create_dir_all(skills_dir)?;
    let jsonl_path = skills_dir.join("distilled_skills.jsonl");
    let md_path = skills_dir.join("DISTILLED_SKILLS.md");

    {
        let mut w = BufWriter::new(File::create(&jsonl_path)?);
        for sk in skills.values() {
            writeln!(w, "{}", serde_json::to_string(sk)?)?;
        }
        w.flush()?;
    }

    {
        let mut w = BufWriter::new(File::create(&md_path)?);
        writeln!(w, "# Tsuki Distilled Agent Skills")?;
        writeln!(w)?;
        writeln!(
            w,
            "> Automatically self-distilled by the local model from real waking tool-use successes, recoveries, and failures."
        )?;
        writeln!(w)?;

        let sections = [
            ("user_correction", "## User-Corrected Skills (ユーザー指摘から学んだスキル)"),
            ("tool_recovery", "## Tool Recovery Skills (失敗からの修正パターン)"),
            ("tool_success", "## Verified Successful Workflows (うまくいった成功パターン)"),
            ("tool_failure", "## Failure Avoidance Rules (失敗回避ルール)"),
        ];

        let mut emitted: HashSet<String> = HashSet::new();
        for (cat, heading) in sections {
            let mut items: Vec<&DistilledSkill> = skills
                .values()
                .filter(|s| s.category == cat)
                .collect();
            items.sort_by(|a, b| {
                let ca = a.success_count + a.recovery_count + a.failure_count;
                let cb = b.success_count + b.recovery_count + b.failure_count;
                cb.cmp(&ca).then_with(|| a.skill_name.cmp(&b.skill_name))
            });
            if items.is_empty() {
                continue;
            }
            writeln!(w, "{heading}")?;
            writeln!(w)?;
            for sk in items {
                emitted.insert(sk.skill_name.clone());
                let tools_str = if sk.tools.is_empty() {
                    "-".to_string()
                } else {
                    sk.tools.join(", ")
                };
                writeln!(
                    w,
                    "### `{}` — {} (ok:{} / rec:{} / fail:{})",
                    sk.skill_name,
                    sk.title,
                    sk.success_count,
                    sk.recovery_count,
                    sk.failure_count
                )?;
                writeln!(w, "- **Tools**: `{tools_str}`")?;
                if !sk.when_to_use.is_empty() {
                    writeln!(w, "- **When**: {}", sk.when_to_use)?;
                }
                if !sk.skill_rule.is_empty() {
                    writeln!(w, "- **Do**: {}", sk.skill_rule)?;
                }
                if !sk.avoid.is_empty() {
                    writeln!(w, "- **Avoid**: {}", sk.avoid)?;
                }
                writeln!(w)?;
            }
        }

        // Any remaining custom category
        let rest: Vec<&DistilledSkill> = skills
            .values()
            .filter(|s| !emitted.contains(&s.skill_name))
            .collect();
        if !rest.is_empty() {
            writeln!(w, "## Other Distilled Skills")?;
            writeln!(w)?;
            for sk in rest {
                writeln!(w, "### `{}` — {}", sk.skill_name, sk.title)?;
                if !sk.when_to_use.is_empty() {
                    writeln!(w, "- **When**: {}", sk.when_to_use)?;
                }
                if !sk.skill_rule.is_empty() {
                    writeln!(w, "- **Do**: {}", sk.skill_rule)?;
                }
                if !sk.avoid.is_empty() {
                    writeln!(w, "- **Avoid**: {}", sk.avoid)?;
                }
                writeln!(w)?;
            }
        }
        w.flush()?;
    }

    Ok((jsonl_path, md_path))
}

#[derive(Debug, Default)]
pub struct SelfDistillStats {
    pub attempted: usize,
    pub succeeded: usize,
    pub kept: usize,
    pub dropped: usize,
    pub parse_errors: usize,
    pub total_skills: usize,
    pub new_skills: usize,
    /// Episodes the model read differently from their label (a "failure" that was no mistake, a
    /// "success" that was one). They are left out of the night's training.
    pub mislabelled: usize,
}

/// Runs the local model over extracted waking episodes to distill:
///   - `distilled_skill` and `hindsight_note` onto each episode
///   - deduplicated persistent skill library under `cfg.skills_dir`
pub fn run_self_distill(
    episodes: Vec<Value>,
    cfg: &SelfDistillConfig,
) -> Result<(Vec<Value>, SelfDistillStats), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    let n = episodes.len();
    if n == 0 {
        return Ok((episodes, SelfDistillStats::default()));
    }

    println!(
        "[tsuki-self-distill] Distilling {} waking episodes via {} ({}, conc={})...",
        n, cfg.base_url, cfg.model, cfg.concurrency
    );

    let jsonl_path = cfg.skills_dir.join("distilled_skills.jsonl");
    let mut skill_map = load_existing_skills(&jsonl_path);
    let skills_before = skill_map.len();
    let known = Arc::new(known_lessons_text(&skill_map));

    let results: Arc<Mutex<Vec<Option<Result<ModelDistillJson, String>>>>> =
        Arc::new(Mutex::new((0..n).map(|_| None).collect()));
    let next_idx = Arc::new(Mutex::new(0usize));
    let ep_arc = Arc::new(episodes);
    let cfg_arc = Arc::new(cfg.clone());

    let workers = cfg.concurrency.max(1).min(n);
    let mut handles = Vec::with_capacity(workers);
    for _ in 0..workers {
        let ep_c = Arc::clone(&ep_arc);
        let cfg_c = Arc::clone(&cfg_arc);
        let res_c = Arc::clone(&results);
        let idx_c = Arc::clone(&next_idx);
        let known_c = Arc::clone(&known);
        handles.push(thread::spawn(move || loop {
            let idx = {
                let mut g = idx_c.lock().unwrap();
                if *g >= ep_c.len() {
                    break;
                }
                let cur = *g;
                *g += 1;
                cur
            };
            let r = call_model_distill(&cfg_c, &ep_c[idx], &known_c);
            let mut rg = res_c.lock().unwrap();
            rg[idx] = Some(r);
        }));
    }
    for h in handles {
        let _ = h.join();
    }

    let episodes = Arc::try_unwrap(ep_arc).unwrap_or_else(|a| (*a).clone());
    let results = Arc::try_unwrap(results).unwrap().into_inner().unwrap();

    let mut stats = SelfDistillStats {
        attempted: n,
        ..Default::default()
    };
    let mut enriched = Vec::with_capacity(n);

    for (mut ep, res_opt) in episodes.into_iter().zip(results.into_iter()) {
        let ep_id = ep
            .get("id")
            .and_then(|v| v.as_str())
            .unwrap_or("dream_ep")
            .to_string();
        let ep_kind = ep
            .get("episode_kind")
            .and_then(|v| v.as_str())
            .unwrap_or("tool_failure")
            .to_string();
        let ep_tools: Vec<String> = ep
            .get("observed_tools")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_default();

        match res_opt {
            Some(Ok(dj)) => {
                stats.succeeded += 1;
                // The model's reading of the turn is a second opinion on the label. Where the two
                // disagree the episode is left out: training a "failure" that was no mistake
                // pushes the model away from a correct action.
                let action = dj.action_was.trim().to_ascii_lowercase();
                if label_disagrees(&ep_kind, &action) {
                    stats.mislabelled += 1;
                    println!(
                        "[tsuki-self-distill] left out {ep_id}: labelled {ep_kind}, but the action was {action} ({})",
                        take_chars(dj.what_happened.trim(), 160)
                    );
                    continue;
                }
                if let Some(obj) = ep.as_object_mut() {
                    obj.insert(
                        "distill_review".into(),
                        json!({
                            "what_happened": dj.what_happened.trim(),
                            "action_was": action,
                            "cause": dj.cause.trim(),
                            "worth_keeping": dj.worth_keeping,
                        }),
                    );
                }
                if !dj.worth_keeping && cfg.drop_low_value {
                    stats.dropped += 1;
                    continue;
                }
                // The model's hindsight view of the turn is the teacher's note; without one the
                // scan's plain account of what happened stays.
                if !dj.hindsight_note.trim().is_empty() {
                    if let Some(obj) = ep.as_object_mut() {
                        obj.insert("hindsight_note".into(), json!(dj.hindsight_note.trim()));
                    }
                }
                if !dj.worth_keeping && ep_kind != "praised" {
                    // No clear reward: still a conversation to learn from, at half weight.
                    if let Some(obj) = ep.as_object_mut() {
                        let w = obj.get("dream_weight").and_then(|v| v.as_f64()).unwrap_or(1.0);
                        obj.insert("dream_weight".into(), json!(w * 0.5));
                    }
                }
                if !dj.worth_keeping || dj.skill_rule.trim().is_empty() {
                    // Most conversations carry no convention worth a skill: trained, not listed.
                    stats.kept += 1;
                    enriched.push(ep);
                    continue;
                }
                let fallback_slug = format!("{}_{}", ep_kind, &ep_id[ep_id.len().saturating_sub(6)..]);
                let slug = normalize_slug(&dj.skill_name, &fallback_slug);
                let cat = match dj.category.trim() {
                    "user_correction" | "tool_recovery" | "tool_failure" | "tool_success" => dj.category.trim().to_string(),
                    _ => match ep_kind.as_str() {
                        "user_correction" | "tool_recovery" | "tool_failure" | "tool_success" => ep_kind.clone(),
                        "praised" => "tool_success".to_string(),
                        _ => "tool_failure".to_string(),
                    },
                };
                let title = if dj.title.trim().is_empty() {
                    slug.replace('_', " ")
                } else {
                    dj.title.trim().to_string()
                };
                let hindsight = if dj.hindsight_note.trim().is_empty() {
                    dj.skill_rule.trim().to_string()
                } else {
                    dj.hindsight_note.trim().to_string()
                };

                // Attach distilled skill & hindsight directly onto the Dream task!
                if let Some(obj) = ep.as_object_mut() {
                    obj.insert("hindsight_note".into(), json!(hindsight));
                    obj.insert(
                        "distilled_skill".into(),
                        json!({
                            "skill_name": slug,
                            "title": title,
                            "category": cat,
                            "when_to_use": dj.when_to_use.trim(),
                            "skill_rule": dj.skill_rule.trim(),
                            "avoid": dj.avoid.trim(),
                        }),
                    );
                }

                // Merge into persistent skill library
                let entry = skill_map.entry(slug.clone()).or_insert_with(|| DistilledSkill {
                    skill_name: slug.clone(),
                    title: title.clone(),
                    category: cat.clone(),
                    tools: Vec::new(),
                    when_to_use: dj.when_to_use.trim().to_string(),
                    skill_rule: dj.skill_rule.trim().to_string(),
                    avoid: dj.avoid.trim().to_string(),
                    hindsight_note: hindsight.clone(),
                    success_count: 0,
                    recovery_count: 0,
                    failure_count: 0,
                    source_episodes: Vec::new(),
                });
                match ep_kind.as_str() {
                    "tool_success" | "praised" => entry.success_count += 1,
                    "tool_recovery" | "user_correction" => entry.recovery_count += 1,
                    _ => entry.failure_count += 1,
                }
                for t in &ep_tools {
                    if !entry.tools.contains(t) {
                        entry.tools.push(t.clone());
                    }
                }
                if !entry.source_episodes.contains(&ep_id) {
                    entry.source_episodes.push(ep_id);
                }
                // A lesson that is seen again keeps its wording (the longer text is not the
                // better one); only fields that were empty are filled in.
                if entry.avoid.is_empty() && !dj.avoid.trim().is_empty() {
                    entry.avoid = dj.avoid.trim().to_string();
                }
                if entry.skill_rule.is_empty() {
                    entry.skill_rule = dj.skill_rule.trim().to_string();
                }
                if entry.when_to_use.is_empty() {
                    entry.when_to_use = dj.when_to_use.trim().to_string();
                }

                stats.kept += 1;
                enriched.push(ep);
            }
            Some(Err(err)) => {
                stats.parse_errors += 1;
                eprintln!("[tsuki-self-distill] warn ({ep_id}): {err}");
                // Keep raw episode even if model call failed so nothing is silently lost
                stats.kept += 1;
                enriched.push(ep);
            }
            None => {
                stats.kept += 1;
                enriched.push(ep);
            }
        }
    }

    let (sk_jsonl, sk_md) = write_skill_library(&cfg.skills_dir, &skill_map)?;
    stats.total_skills = skill_map.len();
    stats.new_skills = skill_map.len().saturating_sub(skills_before);

    println!(
        "[tsuki-self-distill] Done in {:.2}s | ok={}/{} | kept={} dropped={} mislabelled={} err={} | skills={} (+{} new)",
        t0.elapsed().as_secs_f64(),
        stats.succeeded,
        stats.attempted,
        stats.kept,
        stats.dropped,
        stats.mislabelled,
        stats.parse_errors,
        stats.total_skills,
        stats.new_skills
    );
    println!(
        "[tsuki-self-distill] Skill library -> {} & {}",
        sk_jsonl.display(),
        sk_md.display()
    );

    let qd_path = write_quick_dream_prompt(&cfg.skills_dir, &skill_map)?;
    println!("[tsuki-self-distill] Quick Dream prompt -> {}", qd_path.display());

    Ok((enriched, stats))
}

/// Writes a compact (`<= 3000` chars) list of the lessons (`skills/QUICK_DREAM_PROMPT.md`) for a
/// person to read. Nothing adds it to the prompt of live requests: the proxy only records, and
/// lessons reach the model only through the dream.
pub fn write_quick_dream_prompt(
    skills_dir: &Path,
    skills: &BTreeMap<String, DistilledSkill>,
) -> Result<std::path::PathBuf, Box<dyn std::error::Error>> {
    fs::create_dir_all(skills_dir)?;
    let qd_path = skills_dir.join("QUICK_DREAM_PROMPT.md");
    let mut items: Vec<&DistilledSkill> = skills.values().collect();
    // Lessons with verified evidence first (a correction, a fix that worked, a success); a lesson
    // known only from failures comes last.
    items.sort_by(|a, b| {
        skill_evidence(b)
            .cmp(&skill_evidence(a))
            .then_with(|| b.failure_count.cmp(&a.failure_count))
            .then_with(|| a.skill_name.cmp(&b.skill_name))
    });

    let mut out = String::from("## Learned Local Environment Skills (Tsuki Quick Dream)\n");
    const MAX_CHARS: usize = 3000;
    for sk in items {
        let rule = cut_sentence(&sk.skill_rule, 240);
        if rule.is_empty() {
            continue;
        }
        // Each line says when it applies, then what to do: a rule without its trigger gets
        // applied where it does not belong.
        let when = cut_sentence(&sk.when_to_use, 140);
        let when_part = if when.is_empty() {
            String::new()
        } else {
            format!("{} ", when.trim_end_matches('.').to_string() + ":")
        };
        let avoid_part = if sk.avoid.trim().is_empty() {
            String::new()
        } else {
            format!(" Avoid: {}", cut_sentence(&sk.avoid, 120))
        };
        let line = format!("- {when_part}{rule}{avoid_part}\n");
        if out.chars().count() + line.chars().count() > MAX_CHARS {
            continue;
        }
        out.push_str(&line);
    }
    fs::write(&qd_path, out)?;
    Ok(qd_path)
}

#[derive(Debug, Deserialize)]
struct ConsolidatedSkillItem {
    #[serde(default)]
    skill_name: String,
    #[serde(default)]
    title: String,
    #[serde(default)]
    category: String,
    #[serde(default)]
    merged_from: Vec<String>,
    #[serde(default)]
    when_to_use: String,
    #[serde(default)]
    skill_rule: String,
    #[serde(default)]
    avoid: String,
}

#[derive(Debug, Deserialize)]
struct ConsolidateResp {
    #[serde(default)]
    skills: Vec<ConsolidatedSkillItem>,
}

/// Merges near-duplicate skills in `skills/distilled_skills.jsonl` using the local model itself,
/// updates `DISTILLED_SKILLS.md`, and refreshes `QUICK_DREAM_PROMPT.md`.
pub fn run_consolidate_skills(
    cfg: &SelfDistillConfig,
    max_skills: usize,
) -> Result<usize, Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    let jsonl_path = cfg.skills_dir.join("distilled_skills.jsonl");
    let existing = load_existing_skills(&jsonl_path);
    if existing.len() <= 1 {
        println!(
            "[tsuki-skills] Only {} skill(s) in {}; nothing to consolidate.",
            existing.len(),
            jsonl_path.display()
        );
        if !existing.is_empty() {
            let _ = write_quick_dream_prompt(&cfg.skills_dir, &existing);
        }
        return Ok(existing.len());
    }

    let mut catalog = String::new();
    for sk in existing.values() {
        catalog.push_str(&format!(
            "- slug: {} | cat: {} | tools: [{}] | ok:{} rec:{} fail:{}\n  when: {}\n  do: {}\n  avoid: {}\n",
            sk.skill_name,
            sk.category,
            sk.tools.join(","),
            sk.success_count,
            sk.recovery_count,
            sk.failure_count,
            cut_sentence(&sk.when_to_use, 240),
            cut_sentence(&sk.skill_rule, 420),
            cut_sentence(&sk.avoid, 240),
        ));
    }

    let sys = format!(
        r#"You tidy the lesson library of an AI assistant. Each lesson was written from one real episode of the assistant's work. The counts show its evidence: ok = times the action worked, rec = times it fixed an earlier error or a user's correction, fail = times the mistake it warns about was seen.

Produce at most {max_skills} lessons.

Merging
- Merge two lessons only when they have the same trigger and ask for the same action. Lessons about the same tool with different triggers stay separate.
- A merged lesson keeps the specifics that make it usable: tool names, parameter names, the text of the error, the command that works. Do not blur them into general advice.
- Write nothing that is not in the lessons you merge.

Choosing what stays
- Prefer lessons with rec or ok evidence. A lesson known only from failures says what went wrong, not what works.
- When two lessons disagree, keep the one whose action is shown to work, and drop a lesson that forbids what another lesson shows working.
- Drop lessons that are common sense for any assistant, and lessons true only for one file, id, date or person.
- Remove personal names, email addresses, private facts and user folder names.

Each lesson: when_to_use is one sentence starting with When and names a trigger the assistant can see; skill_rule is one or two sentences with one concrete action; avoid is one sentence or an empty string.

Output only one JSON object:
{{"skills": [{{"skill_name": "snake_case", "title": "short title", "category": "user_correction|tool_recovery|tool_success|tool_failure", "merged_from": ["old_slug_1", "old_slug_2"], "when_to_use": "...", "skill_rule": "...", "avoid": "..."}}]}}
Every merged_from lists the exact slugs from the input that the lesson came from, at least one."#
    );

    let body = json!({
        "model": cfg.model,
        "messages": [
            {"role": "system", "content": sys},
            {"role": "user", "content": catalog}
        ],
        "temperature": 0.1,
        "top_p": 0.9,
        "max_tokens": 16384,
        "reasoning_effort": "medium",
        "chat_template_kwargs": {"enable_thinking": true},
        "stream": false
    });
    let url = format!("{}/v1/chat/completions", cfg.base_url.trim_end_matches('/'));
    let payload = serde_json::to_vec(&body)?;
    println!(
        "[tsuki-skills] Consolidating {} skills -> max {} via {}...",
        existing.len(),
        max_skills,
        cfg.base_url
    );
    let resp = http_post_json(&url, &payload, cfg.api_key.as_deref(), cfg.timeout_secs.max(180))?;
    if resp.status < 200 || resp.status >= 300 {
        return Err(format!("HTTP {}: {}", resp.status, String::from_utf8_lossy(&resp.body)).into());
    }
    let v: Value = serde_json::from_slice(&resp.body)?;
    let content = v
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|s| s.as_str())
        .unwrap_or("");
    let json_str = extract_json_object(content)
        .ok_or_else(|| format!("no JSON object in consolidate reply: {}", take_chars(content, 240)))?;
    let parsed: ConsolidateResp = serde_json::from_str(&json_str)?;
    if parsed.skills.is_empty() {
        return Err("Consolidator returned 0 skills; keeping existing library unchanged.".into());
    }

    let mut merged_map: BTreeMap<String, DistilledSkill> = BTreeMap::new();
    for (i, item) in parsed.skills.into_iter().take(max_skills).enumerate() {
        let slug = normalize_slug(&item.skill_name, &format!("skill_{i}"));
        let mut ok_c = 0usize;
        let mut rec_c = 0usize;
        let mut fail_c = 0usize;
        let mut tools: Vec<String> = Vec::new();
        let mut eps: Vec<String> = Vec::new();
        let mut hindsight = String::new();
        for old_slug in &item.merged_from {
            if let Some(old) = existing.get(old_slug) {
                ok_c += old.success_count;
                rec_c += old.recovery_count;
                fail_c += old.failure_count;
                for t in &old.tools {
                    if !tools.contains(t) {
                        tools.push(t.clone());
                    }
                }
                for e in &old.source_episodes {
                    if !eps.contains(e) {
                        eps.push(e.clone());
                    }
                }
                if hindsight.is_empty() {
                    hindsight = old.hindsight_note.clone();
                }
            }
        }
        if ok_c + rec_c + fail_c == 0 {
            ok_c = 1;
        }
        let cat = match item.category.trim() {
            "user_correction" | "tool_recovery" | "tool_success" | "tool_failure" => item.category.trim().to_string(),
            _ => if rec_c > 0 { "tool_recovery".into() } else if ok_c > 0 { "tool_success".into() } else { "tool_failure".into() },
        };
        merged_map.insert(
            slug.clone(),
            DistilledSkill {
                skill_name: slug.clone(),
                title: if item.title.trim().is_empty() { slug.replace('_', " ") } else { item.title.trim().to_string() },
                category: cat,
                tools,
                when_to_use: item.when_to_use.trim().to_string(),
                skill_rule: item.skill_rule.trim().to_string(),
                avoid: item.avoid.trim().to_string(),
                hindsight_note: if hindsight.is_empty() { item.skill_rule.trim().to_string() } else { hindsight },
                success_count: ok_c,
                recovery_count: rec_c,
                failure_count: fail_c,
                source_episodes: eps,
            },
        );
    }

    let (sk_jsonl, sk_md) = write_skill_library(&cfg.skills_dir, &merged_map)?;
    let qd_md = write_quick_dream_prompt(&cfg.skills_dir, &merged_map)?;
    println!(
        "[tsuki-skills] Consolidated {} -> {} canonical skills in {:.2}s",
        existing.len(),
        merged_map.len(),
        t0.elapsed().as_secs_f64()
    );
    println!(
        "[tsuki-skills] Updated -> {}, {}, {}",
        sk_jsonl.display(),
        sk_md.display(),
        qd_md.display()
    );
    Ok(merged_map.len())
}

/// Appends verified `tool_recovery` & `tool_success` OPSD episodes into a bounded rolling
/// experience-replay JSONL (`max_replay` newest unique episodes) to prevent multi-night forgetting.
pub fn update_replay_pool(
    distilled_jsonl: &Path,
    replay_jsonl: &Path,
    max_replay: usize,
) -> Result<usize, Box<dyn std::error::Error>> {
    let mut by_id: Vec<(String, Value)> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    // Newest episodes first from tonight's distilled file
    if let Ok(f) = File::open(distilled_jsonl) {
        for line in BufReader::new(f).lines().map_while(Result::ok) {
            let Ok(ep) = serde_json::from_str::<Value>(&line) else { continue };
            let kind = ep.get("episode_kind").and_then(|v| v.as_str()).unwrap_or("");
            let has_hs = !ep.get("hindsight_note").and_then(|v| v.as_str()).unwrap_or("").trim().is_empty();
            if has_hs
                && matches!(
                    kind,
                    "user_correction" | "tool_recovery" | "tool_success" | "praised"
                )
            {
                let id = ep.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
                if !id.is_empty() && seen.insert(id.clone()) {
                    by_id.push((id, ep));
                }
            }
        }
    }
    // Fill remaining slots with prior replay episodes
    if let Ok(f) = File::open(replay_jsonl) {
        for line in BufReader::new(f).lines().map_while(Result::ok) {
            if by_id.len() >= max_replay {
                break;
            }
            let Ok(ep) = serde_json::from_str::<Value>(&line) else { continue };
            let id = ep.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
            if !id.is_empty() && seen.insert(id.clone()) {
                by_id.push((id, ep));
            }
        }
    }
    by_id.truncate(max_replay);

    if let Some(parent) = replay_jsonl.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut w = BufWriter::new(File::create(replay_jsonl)?);
    for (_, ep) in &by_id {
        writeln!(w, "{}", serde_json::to_string(ep)?)?;
    }
    w.flush()?;
    Ok(by_id.len())
}

/// Days the distilled-episode archive keeps (about two months).
pub const DISTILLED_ARCHIVE_KEEP_DAYS: i64 = 60;

/// Days since 1970-01-01 for a civil date (Howard Hinnant's algorithm).
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = if m > 2 { m - 3 } else { m + 9 };
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

/// `YYYY-MM-DD` -> days since 1970-01-01, or `None` for anything else.
fn parse_day(s: &str) -> Option<i64> {
    let b = s.as_bytes();
    if b.len() != 10 || b[4] != b'-' || b[7] != b'-' {
        return None;
    }
    let y: i64 = s[0..4].parse().ok()?;
    let m: i64 = s[5..7].parse().ok()?;
    let d: i64 = s[8..10].parse().ok()?;
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    Some(days_from_civil(y, m, d))
}

/// Keeps tonight's distilled episodes in `archive_dir/<today>.jsonl` (`today` is `YYYY-MM-DD`), so
/// they outlive the next night's overwrite of `distilled_jsonl` and can be dreamed again later
/// (a better dream, a new base model). A second sleep on the same day adds only episodes whose
/// `id` the day's file does not hold yet. Day files older than `keep_days` are deleted: an episode
/// carries an excerpt of the conversation, so it is not kept for good.
/// Returns (episodes added, day files deleted).
pub fn archive_distilled(
    distilled_jsonl: &Path,
    archive_dir: &Path,
    today: &str,
    keep_days: i64,
) -> Result<(usize, usize), Box<dyn std::error::Error>> {
    let today_n = parse_day(today).ok_or_else(|| format!("not a YYYY-MM-DD date: {today}"))?;
    fs::create_dir_all(archive_dir)?;
    let day_path = archive_dir.join(format!("{today}.jsonl"));

    // An episode without an id is told apart by its whole line.
    let key = |line: &str| -> String {
        serde_json::from_str::<Value>(line)
            .ok()
            .and_then(|v| v.get("id").and_then(|x| x.as_str()).map(|s| format!("id:{s}")))
            .unwrap_or_else(|| format!("line:{line}"))
    };
    let mut seen: HashSet<String> = HashSet::new();
    if let Ok(f) = File::open(&day_path) {
        for line in BufReader::new(f).lines().map_while(Result::ok) {
            if !line.trim().is_empty() {
                seen.insert(key(&line));
            }
        }
    }
    let mut added = 0usize;
    if let Ok(f) = File::open(distilled_jsonl) {
        let mut w = BufWriter::new(fs::OpenOptions::new().create(true).append(true).open(&day_path)?);
        for line in BufReader::new(f).lines().map_while(Result::ok) {
            if line.trim().is_empty() || !seen.insert(key(&line)) {
                continue;
            }
            writeln!(w, "{line}")?;
            added += 1;
        }
        w.flush()?;
    }

    let mut removed = 0usize;
    for entry in fs::read_dir(archive_dir)?.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        let Some(day) = name.strip_suffix(".jsonl").and_then(parse_day) else { continue };
        if today_n - day > keep_days && fs::remove_file(entry.path()).is_ok() {
            removed += 1;
        }
    }
    Ok((added, removed))
}

pub fn print_skills_status(skills_dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let jsonl_path = skills_dir.join("distilled_skills.jsonl");
    let map = load_existing_skills(&jsonl_path);
    println!("=== tsuki skills ({} canonical skills in {}) ===", map.len(), skills_dir.display());
    for sk in map.values() {
        println!(
            "  {:40} | {:13} | ok:{} rec:{} fail:{} | tools=[{}]",
            sk.skill_name,
            sk.category,
            sk.success_count,
            sk.recovery_count,
            sk.failure_count,
            sk.tools.join(",")
        );
    }
    let qd_path = skills_dir.join("QUICK_DREAM_PROMPT.md");
    if qd_path.exists() {
        println!("\nQuick Dream sheet: {}", qd_path.display());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn skill(name: &str, cat: &str, ok: usize, rec: usize, fail: usize) -> DistilledSkill {
        DistilledSkill {
            skill_name: name.into(),
            title: name.into(),
            category: cat.into(),
            tools: vec!["edit_file".into()],
            when_to_use: format!("When {name} applies."),
            skill_rule: format!("Do the {name} thing."),
            avoid: String::new(),
            hindsight_note: String::new(),
            success_count: ok,
            recovery_count: rec,
            failure_count: fail,
            source_episodes: Vec::new(),
        }
    }

    #[test]
    fn a_shortened_rule_ends_at_a_sentence_or_a_word() {
        assert_eq!(cut_sentence("Short rule.", 80), "Short rule.");
        let long = "Read the file again and copy the current text exactly. Then retry the edit with that text and nothing else changed at all.";
        assert_eq!(cut_sentence(long, 70), "Read the file again and copy the current text exactly.");
        let no_stop = "one two three four five six seven eight nine ten eleven twelve thirteen";
        let cut = cut_sentence(no_stop, 30);
        assert!(cut.ends_with('…') && !cut.contains("...[truncated]"));
        assert!(no_stop.starts_with(cut.trim_end_matches('…')));
        // Dots inside code or a path are not sentence ends.
        let code = "Write the script with [System.IO.File]::WriteAllText(path, text) and run it from /mnt/c/work/run.py afterwards, then check the output.";
        let cut = cut_sentence(code, 90);
        assert!(!cut.ends_with("System.") && !cut.ends_with("System.IO."), "{cut}");
        assert!(cut.ends_with('…'), "{cut}");
        assert!(cut_sentence("日本語の規則です。これは二つ目の文です。これは三つ目の文です。", 12).ends_with('。'));
    }

    #[test]
    fn the_evidence_shows_the_request_the_action_and_the_outcome() {
        let ep = json!({
            "episode_kind": "tool_failure",
            "dream_triggers": ["tool_call_failed"],
            "tools": [{"type": "function", "function": {"name": "edit_file"}}],
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "Rename the function to spawn_boss."},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "read_file", "arguments": "{\"path\":\"game.js\"}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "function spawnBoss() {}"}
            ],
            "observed_response": {"content": "", "tool_calls": [{"id": "c2", "function": {"name": "edit_file", "arguments": "{\"old_text\":\"\",\"new_text\":\"x\"}"}}]},
            "observed_tool_outcomes": [{"tool_name": "edit_file", "is_error": true, "verdict": "error", "snippet": "old_text is empty"}]
        });
        let s = build_episode_summary(&ep, "- edit_file_copy_exact_text: When edit_file says the text was not found.\n");
        let pos = |needle: &str| s.find(needle).unwrap_or_else(|| panic!("missing {needle:?} in:\n{s}"));
        assert!(pos("USER_REQUEST:") < pos("Rename the function to spawn_boss."));
        assert!(pos("[assistant called] read_file") < pos("[tool result] function spawnBoss"));
        assert!(pos("THIS_TURN") < pos("called edit_file"));
        assert!(pos("WHAT_HAPPENED_NEXT") < pos("[ERROR] edit_file: old_text is empty"));
        assert!(s.contains("tool_failure = a tool call made in THIS_TURN came back with an error"));
        assert!(s.contains("KNOWN_LESSONS") && s.contains("edit_file_copy_exact_text"));
        assert!(!s.contains("sys"), "the system prompt is not part of the evidence");
    }

    #[test]
    fn the_models_reading_can_overrule_the_label() {
        assert!(label_disagrees("tool_failure", "good"));
        assert!(label_disagrees("tool_failure", "unclear"));
        assert!(!label_disagrees("tool_failure", "mistake"));
        assert!(label_disagrees("loop_retry_abort", "good"));
        assert!(label_disagrees("loop_retry_abort", "unclear"));
        assert!(!label_disagrees("loop_retry_abort", "mistake"));
        assert!(label_disagrees("tool_success", "mistake"));
        assert!(label_disagrees("tool_recovery", "mistake"));
        assert!(!label_disagrees("tool_recovery", "good"));
        assert!(!label_disagrees("tool_success", "unclear"));
        // Praised turns trust user praise over "unclear", but reject explicit mistakes.
        assert!(!label_disagrees("praised", "good"));
        assert!(!label_disagrees("praised", "unclear"));
        assert!(label_disagrees("praised", "mistake"));
        // An older model reply without the field changes nothing.
        assert!(!label_disagrees("tool_failure", ""));
    }

    #[test]
    fn replay_pool_includes_praised_and_model_json_accepts_reward_clear_alias() {
        let parsed: ModelDistillJson =
            serde_json::from_str(r#"{"reward_clear": false, "hindsight_note": "ok"}"#).unwrap();
        assert!(!parsed.worth_keeping);

        let dir = std::env::temp_dir().join(format!("tsuki_replay_praised_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let distilled = dir.join("distilled.jsonl");
        let replay = dir.join("replay.jsonl");
        fs::write(
            &distilled,
            "{\"id\":\"p1\",\"episode_kind\":\"praised\",\"hindsight_note\":\"Used replica-2.\"}\n\
             {\"id\":\"f1\",\"episode_kind\":\"tool_failure\",\"hindsight_note\":\"Bad path.\"}\n",
        )
        .unwrap();
        let n = update_replay_pool(&distilled, &replay, 8).unwrap();
        assert_eq!(n, 1);
        let body = fs::read_to_string(&replay).unwrap();
        assert!(body.contains("\"id\":\"p1\""));
        assert!(!body.contains("\"id\":\"f1\""));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_lesson_sheet_gives_the_trigger_and_puts_verified_lessons_first() {
        let dir = std::env::temp_dir().join(format!("tsuki_sheet_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut skills = BTreeMap::new();
        for sk in [skill("a_failure_only", "tool_failure", 0, 0, 5), skill("b_recovered", "tool_recovery", 0, 1, 0), skill("c_corrected", "user_correction", 0, 1, 0)] {
            skills.insert(sk.skill_name.clone(), sk);
        }
        let path = write_quick_dream_prompt(&dir, &skills).unwrap();
        let sheet = fs::read_to_string(path).unwrap();
        let _ = fs::remove_dir_all(&dir);
        let lines: Vec<&str> = sheet.lines().skip(1).collect();
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0], "- When c_corrected applies: Do the c_corrected thing.");
        assert!(lines[1].contains("b_recovered") && lines[2].contains("a_failure_only"));
    }

    #[test]
    fn the_archive_keeps_each_episode_once_and_drops_days_past_the_limit() {
        assert_eq!(parse_day("1970-01-01"), Some(0));
        assert_eq!(parse_day("2026-03-01").unwrap() - parse_day("2026-02-28").unwrap(), 1);
        assert_eq!(parse_day("2024-03-01").unwrap() - parse_day("2024-02-28").unwrap(), 2);
        assert_eq!(parse_day("notes.txt"), None);

        let dir = std::env::temp_dir().join(format!("tsuki_archive_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let arch = dir.join("archive");
        fs::create_dir_all(&arch).unwrap();
        let tonight = dir.join("distilled.jsonl");
        fs::write(&tonight, "{\"id\":\"a\",\"x\":1}\n{\"id\":\"b\",\"x\":2}\n\n").unwrap();
        // 61 days before 2026-12-12 goes, 60 days before stays, a file that is not a day stays.
        fs::write(arch.join("2026-10-12.jsonl"), "{}\n").unwrap();
        fs::write(arch.join("2026-10-13.jsonl"), "{}\n").unwrap();
        fs::write(arch.join("README.txt"), "keep").unwrap();

        assert_eq!(archive_distilled(&tonight, &arch, "2026-12-12", 60).unwrap(), (2, 1));
        // A second sleep the same day: "a" is already there, "c" is new.
        fs::write(&tonight, "{\"id\":\"a\",\"x\":1}\n{\"id\":\"c\",\"x\":3}\n").unwrap();
        assert_eq!(archive_distilled(&tonight, &arch, "2026-12-12", 60).unwrap(), (1, 0));

        let day = fs::read_to_string(arch.join("2026-12-12.jsonl")).unwrap();
        let ids: Vec<String> = day
            .lines()
            .map(|l| serde_json::from_str::<Value>(l).unwrap()["id"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(ids, ["a", "b", "c"]);
        assert!(!arch.join("2026-10-12.jsonl").exists());
        assert!(arch.join("2026-10-13.jsonl").exists() && arch.join("README.txt").exists());
        assert!(archive_distilled(&tonight, &arch, "12/12/2026", 60).is_err());
        let _ = fs::remove_dir_all(&dir);
    }
}
