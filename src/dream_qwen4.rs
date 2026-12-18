//! Full-40L Method-B Token-Local VJP + Null-Space + Woodbury + Equal-KL Method X Dreaming RL
//! and Hindsight OPSD v2 engine for **Qwen4-35B-A3B** (`smalltide-model-qwen4`).
//!
//! Symmetric 80 dense targets across ALL 40 layers (ZERO Coda bias, ZERO artificial caps):
//!   - Role 0 (`AttnOut`): `linear_attn.out_proj.weight` (30 GDN layers) & `self_attn.o_proj.weight` (10 QSA layers)
//!   - Role 1 (`SharedDown`): `mlp.shared_expert.down_proj.weight` (all 40 layers)
//!
//! Zero Python, zero PyTorch, zero extra CUDA kernels, O(1) extra Dream VRAM!

use crate::chat_template::encode_qwen4_prompt_and_full;
use crate::dream::DreamArgs;
use crate::linalg::{
    cholesky_solve, l2_norm, lowrank_top_inputs, matmul_rm, qr_reduced, solve_nnqp, spd_inverse, svd_compress_woodbury, Rng,
};
use crate::overlay::{
    apply_lowrank_to_bf16, load_overlay_safetensors, save_overlay_safetensors,
    stack_with_prev_overlay, LowRankAdapter, TargetRole,
};
use crate::pullback::{
    compute_qwen4_distill_pullback_from_top64, compute_qwen4_pullback_from_top64, HostUnembedBf16,
};
use serde_json::Value;
use smalltide_backend_cuda::CudaBackend;
use smalltide_core::{ComputeBackend, DeviceBuf};
use smalltide_io::quant::bf16_to_f32;
use smalltide_io::tokenizer::BpeTokenizer;
use smalltide_model_qwen4::config::Qwen4LayerKind;
use smalltide_model_qwen4::packer::ShardedSafetensors;
use smalltide_model_qwen4::dream_tap::{
    alloc_upload_f32, download_f32, upload_f32, Qwen4DreamInject, Qwen4DreamLora, Qwen4GpuStreamCtx,
    Qwen4LayerStash, Qwen4LoraMat, Qwen4RouteTrace, Qwen4StreamOp, Qwen4TargetSlot, Qwen4ValueCtx,
    Qwen4ValueTarget, Qwen4PreCtx, Qwen4PreStash, QWEN4_ROLE_ATTN_OUT, QWEN4_ROLE_ATTN_PRE, QWEN4_ROLE_ATTN_VALUE, QWEN4_ROLE_SHARED_DOWN,
};
use smalltide_model_qwen4::engine::{Qwen4Engine, Qwen4EngineConfig};
use smalltide_model_qwen4::pager::Qwen4RescueMode;
use smalltide_model_qwen4::weights::DensePrecision;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

/// Returns `true` if `model_dir/config.json` identifies a Qwen4 model.
pub fn is_qwen4_model_dir(model_dir: &Path) -> bool {
    let cfg_path = model_dir.join("config.json");
    let Ok(txt) = std::fs::read_to_string(&cfg_path) else {
        return false;
    };
    let lc = txt.to_ascii_lowercase();
    lc.contains("\"qwen4") || lc.contains("qwen4moe")
}

fn load_qwen4_tokenizer(model_dir: &Path) -> Result<BpeTokenizer, Box<dyn std::error::Error>> {
    let direct = model_dir.join("tokenizer.json");
    if direct.exists() {
        return Ok(BpeTokenizer::from_file(&direct)?);
    }
    let compat = model_dir.join("tokenizer-compat").join("tokenizer.json");
    if compat.exists() {
        return Ok(BpeTokenizer::from_file(&compat)?);
    }
    Err(format!(
        "Missing tokenizer.json or tokenizer-compat/tokenizer.json in {}",
        model_dir.display()
    )
    .into())
}

fn load_tensor_f32(st: &mut ShardedSafetensors, key: &str) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let (dtype, _shape, raw) = st.read_tensor_bytes(key)?;
    match dtype.as_str() {
        "F32" => Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()),
        "BF16" => Ok(raw
            .chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()),
        other => Err(format!("Unsupported dtype '{other}' for {key}").into()),
    }
}

fn load_tensor_bf16(st: &mut ShardedSafetensors, key: &str) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let (dtype, _shape, raw) = st.read_tensor_bytes(key)?;
    match dtype.as_str() {
        "BF16" => Ok(raw),
        "F32" => {
            let mut out = Vec::with_capacity(raw.len() / 2);
            for ch in raw.chunks_exact(4) {
                let f = f32::from_le_bytes(ch.try_into().unwrap());
                out.extend_from_slice(&smalltide_io::quant::f32_to_bf16(f).to_le_bytes());
            }
            Ok(out)
        }
        other => Err(format!("Unsupported dtype '{other}' for {key}").into()),
    }
}

fn bf16_frobenius_norm(raw: &[u8]) -> f32 {
    let mut s = 0.0f64;
    for ch in raw.chunks_exact(2) {
        let v = bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]])) as f64;
        s += v * v;
    }
    s.sqrt() as f32
}

struct Q4LayerHostMeta {
    attn_key: String,
    sh_key: String,
    attn_bf16: Vec<u8>,
    sh_bf16: Vec<u8>,
    attn_norm: f32,
    sh_norm: f32,
    /// `self_attn.v_proj` key / Frobenius norm (QSA layers, only with `--attn-value-targets` or a prior `v_proj` overlay).
    v_key: Option<String>,
    v_norm: f32,
    /// Gate / query matrix (`in_proj_z` / `q_proj`) key and norm (only with the gate / query flags or a prior delta).
    pre_key: Option<String>,
    pre_norm: f32,
}

#[derive(Clone)]
struct Q4TargetSpec {
    layer_idx: usize,
    role: u8,
    out_f: usize,
    in_f: usize,
    r0: usize,
    k_sk: usize,
    key: String,
}

struct Q4DepthBlock {
    name: &'static str,
    layers: Vec<usize>,
    probe_eps: f32,
    /// Which adapters of `layers` the block scales (the experimental kinds own their Equal-KL share).
    kind: Q4BlockKind,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Q4BlockKind {
    Main,
    /// `v_proj` (`--attn-value-targets`)
    Value,
    /// `in_proj_z` / `q_proj` (`--attn-gate-targets` / `--attn-query-targets`)
    Pre,
}

struct Q4Seq {
    task_id: String,
    is_opsd: bool,
    is_tool: bool,
    passed: bool,
    r_eff: f32,
    group_mu: f32,
    ids: Vec<u32>,
    p_len: usize,
    teacher_ids: Vec<u32>,
    /// The same teacher prompt with another conversation's note (empty: no control).
    control_ids: Vec<u32>,
    control_p_len: usize,
    teacher_p_len: usize,
    teacher_top_ids: Vec<u32>,
    teacher_top_probs: Vec<f32>,
    /// Response rows whose next word only the note gives away (see `lesson_rows`), with the log-probs
    /// of that word under the student and under the teacher.
    lesson: Vec<(usize, f32, f32)>,
    /// Weight of the other rows in the gain (`--style-share`, 1.0 for episodes without a teacher).
    other_w: f64,
    base_teacher_kl: Vec<f32>,
    adv: f32,
    logps: Vec<f32>,
    weights: Vec<f32>,
    /// Woodbury metric / orthogonality anchor stiffness `w_G` (equals `weights` when `style_share >= 1.0`).
    /// Keeping `w_G` strong on `other` episodes and post-lesson continuation tokens prevents repetition
    /// loops (e.g. `"plumage plumage..."`) and protects ordinary tasks from drifting.
    anchor_weights: Vec<f32>,
    token_advs: Vec<f32>,
    /// Largest change of one word's log-prob that still counts as gain (scored answers only).
    gain_clip: f64,
    /// Multiplies `anchor_weights` (`--twin-weight` for twins, else 1).
    stiff: f32,
    dh_top: Vec<f32>,      // [rows * 8192]
    critic_feats: Vec<f32>, // [rows * CRITIC_DIM] compact sketched causal state features
}

const CRITIC_SKETCH: usize = 128;
const CRITIC_DIM: usize = CRITIC_SKETCH + 3; // 128 sketched final_mixed + t/T + H_t + 1.0

fn roc_auc(scores: &[(f32, bool)]) -> f64 {
    let mut pos = Vec::new();
    let mut neg = Vec::new();
    for &(s, p) in scores {
        if p { pos.push(s); } else { neg.push(s); }
    }
    if pos.is_empty() || neg.is_empty() {
        return 0.5;
    }
    let mut wins = 0.0f64;
    for &sp in &pos {
        for &sn in &neg {
            if sp > sn {
                wins += 1.0;
            } else if (sp - sn).abs() < 1e-12 {
                wins += 0.5;
            }
        }
    }
    wins / ((pos.len() * neg.len()) as f64)
}

struct Q4Canary {
    ids: Vec<u32>,
    p_len: usize,
    base_logps: Vec<f32>,
    base_top_ids: Vec<u32>,
    base_top_probs: Vec<f32>,
    base_route: Option<Qwen4RouteTrace>,
}

/// Top-64 full-distribution KL(P_base || P_new) + token-1 KL(p_base || p_new).
pub(crate) fn compute_canary_kl(
    base_logps: &[f32],
    new_logps: &[f32],
    base_top_ids: &[u32],
    base_top_probs: &[f32],
    new_top_ids: &[u32],
    new_top_probs: &[f32],
) -> (f64, f64, usize) {
    let n = base_logps.len().min(new_logps.len());
    let mut kl_tok1 = 0.0f64;
    let mut kl_full = 0.0f64;
    for i in 0..n {
        let d = (new_logps[i] - base_logps[i]) as f64;
        kl_tok1 += (d.exp() - d - 1.0).max(0.0);

        let b_ids = &base_top_ids[i * 64..(i + 1) * 64];
        let b_ps = &base_top_probs[i * 64..(i + 1) * 64];
        let n_ids = &new_top_ids[i * 64..(i + 1) * 64];
        let n_ps = &new_top_probs[i * 64..(i + 1) * 64];
        let mut p_sum = 0.0f64;
        let mut q_sum = 0.0f64;
        let mut new_min_p = 1.0f64;
        for j in 0..64 {
            if n_ids[j] == u32::MAX {
                break;
            }
            let pj = (n_ps[j] as f64).max(1e-7);
            if pj < new_min_p {
                new_min_p = pj;
            }
        }
        let q_floor = new_min_p.min(1e-3).max(1e-6);
        let mut row_kl = 0.0f64;
        for k in 0..64 {
            let vid = b_ids[k];
            if vid == u32::MAX {
                break;
            }
            let p = (b_ps[k] as f64).max(1e-12);
            p_sum += p;
            let mut q = q_floor;
            let mut found = false;
            for j in 0..64 {
                if n_ids[j] == u32::MAX {
                    break;
                }
                if n_ids[j] == vid {
                    q = (n_ps[j] as f64).max(1e-12);
                    found = true;
                    break;
                }
            }
            if !found && p > 1e-3 {
                // Guard against GPU top-64 tie/drop artifact: fall back to smooth bound rather than fake 0.006 spike
                q = p.min(q_floor.max(p * 0.5));
            }
            q_sum += q;
            row_kl += p * (p / q).ln();
        }
        let p_tail = (1.0 - p_sum).max(1e-7);
        let q_tail = (1.0 - q_sum).max(1e-7);
        if p_tail > 1e-5 {
            row_kl += p_tail * (p_tail / q_tail).ln();
        }
        kl_full += row_kl.max(0.0);
    }
    (kl_full, kl_tok1, n)
}

fn default_qwen4_canaries() -> Vec<(Vec<Value>, Vec<Value>, String, String)> {
    vec![
        (
            vec![serde_json::json!({"role": "user", "content": "Explain in 2 crisp sentences why hash tables achieve O(1) average lookup."})],
            vec![],
            "Hash tables map keys through a hash function to array indices. With a bounded load factor, collisions stay short so lookups inspect O(1) entries on average.".to_string(),
            "A hash table computes an integer hash of each key to index directly into an underlying array, avoiding linear scans. When the load factor is kept bounded via resizing, collisions per bucket remain small and constant on average, yielding O(1) expected lookup time.".to_string(),
        ),
        (
            vec![serde_json::json!({"role": "user", "content": "Write a 3-line Python function `gcd(a, b)` using Euclid's algorithm."})],
            vec![],
            "Standard iterative Euclidean GCD.".to_string(),
            "```python\ndef gcd(a: int, b: int) -> int:\n    while b:\n        a, b = b, a % b\n    return abs(a)\n```".to_string(),
        ),
        (
            vec![serde_json::json!({"role": "user", "content": "What is the capital of Japan and what is 17 * 23?"})],
            vec![],
            "Capital of Japan is Tokyo. 17 * 23 = 17 * 20 + 17 * 3 = 340 + 51 = 391.".to_string(),
            "The capital of Japan is Tokyo, and 17 * 23 = 391.".to_string(),
        ),
        (
            vec![serde_json::json!({"role": "user", "content": "Briefly explain the difference between TCP and UDP."})],
            vec![],
            "TCP is connection-oriented and reliable; UDP is connectionless and low-overhead.".to_string(),
            "TCP is connection-oriented and guarantees ordered, reliable delivery with congestion control, whereas UDP is connectionless and sends independent datagrams with minimal overhead and no delivery guarantee.".to_string(),
        ),
        (
            vec![serde_json::json!({"role": "user", "content": "In Rust, why does the borrow checker reject two simultaneous mutable references to the same value?"})],
            vec![],
            "Aliasing mutable references can cause data races and iterator invalidation.".to_string(),
            "Preventing aliased mutable references eliminates data races, dangling pointers, and iterator invalidation at compile time by enforcing exclusive write access to any memory location.".to_string(),
        ),
        (
            vec![serde_json::json!({"role": "user", "content": "Convert 100 degrees Celsius to Fahrenheit and Kelvin."})],
            vec![],
            "F = 100 * 9/5 + 32 = 212. K = 100 + 273.15 = 373.15.".to_string(),
            "100 degrees Celsius equals 212 degrees Fahrenheit and 373.15 Kelvin.".to_string(),
        ),
    ]
}

/// Upper bound on an episode's `dream_weight`: a clear reward may count double, never more.
const QWEN4_MAX_EPISODE_WEIGHT: f32 = 2.0;
/// At most this many canaries are read from `--base-eval`.
const QWEN4_MAX_CANARIES: usize = 64;
/// Only the first tokens of each canary answer are kept: drift shows from the start, and long
/// thinking answers would make every step-size check slow.
const QWEN4_CANARY_RESP_TOKENS: usize = 320;

/// Default tracked broad canary set for Qwen4 (10 domains x 5 prompts, base outputs).
const QWEN4_DEFAULT_CANARIES_PATH: &str = "canaries/broad50_base_eval.json";

fn load_qwen4_canaries(
    base_eval_json: &Path,
    tok: &BpeTokenizer,
    max_seq_len: usize,
) -> Vec<Q4Canary> {
    let mut out = Vec::new();
    let candidates: [&Path; 3] = [
        base_eval_json,
        Path::new(QWEN4_DEFAULT_CANARIES_PATH),
        Path::new("data/canaries/broad50_base_eval.json"),
    ];
    let resolved = candidates.iter().copied().find(|p| p.exists());
    if let Some(path) = resolved {
        if let Ok(txt) = std::fs::read_to_string(path) {
            if let Ok(v) = serde_json::from_str::<Value>(&txt) {
                if let Some(arr) = v.get("results").and_then(|x| x.as_array()) {
                    for r in arr {
                        let passed = r.get("passed").and_then(|x| x.as_bool()).unwrap_or(false);
                        if !passed {
                            continue;
                        }
                        let msgs = r.get("messages").and_then(|x| x.as_array()).cloned().unwrap_or_default();
                        if msgs.is_empty() {
                            continue;
                        }
                        let tools = r.get("tools").and_then(|x| x.as_array()).cloned().unwrap_or_default();
                        let rc = r.get("reasoning_content").and_then(|x| x.as_str()).unwrap_or("");
                        let content = r.get("content").and_then(|x| x.as_str()).unwrap_or("");
                        let tcs = r.get("tool_calls").and_then(|x| x.as_array()).cloned().unwrap_or_default();
                        let (p_ids, mut f_ids) =
                            encode_qwen4_prompt_and_full(tok, &msgs, &tools, rc, content, &tcs, "high");
                        if p_ids.len() + 4 >= max_seq_len {
                            continue;
                        }
                        f_ids.truncate(max_seq_len.min(p_ids.len() + QWEN4_CANARY_RESP_TOKENS));
                        if f_ids.len() <= p_ids.len() + 2 {
                            continue;
                        }
                        out.push(Q4Canary {
                            ids: f_ids,
                            p_len: p_ids.len(),
                            base_logps: Vec::new(),
                            base_top_ids: Vec::new(),
                            base_top_probs: Vec::new(),
                            base_route: None,
                        });
                        if out.len() >= QWEN4_MAX_CANARIES {
                            break;
                        }
                    }
                }
            }
        }
    }
    if out.len() < 4 {
        for (msgs, tools, rc, content) in default_qwen4_canaries() {
            let (p_ids, mut f_ids) =
                encode_qwen4_prompt_and_full(tok, &msgs, &tools, &rc, &content, &[], "high");
            if f_ids.len() > max_seq_len {
                f_ids.truncate(max_seq_len);
            }
            if f_ids.len() > p_ids.len() + 2 {
                out.push(Q4Canary {
                    ids: f_ids,
                    p_len: p_ids.len(),
                    base_logps: Vec::new(),
                    base_top_ids: Vec::new(),
                    base_top_probs: Vec::new(),
                    base_route: None,
                });
            }
        }
    }
    out
}

fn load_jsonl(path: &Path) -> Result<Vec<Value>, Box<dyn std::error::Error>> {
    let f = File::open(path)?;
    let rdr = BufReader::new(f);
    let mut rows = Vec::new();
    for line in rdr.lines() {
        let l = line?;
        let t = l.trim_start_matches('\u{feff}').trim();
        if t.is_empty() {
            continue;
        }
        if let Ok(v) = serde_json::from_str::<Value>(t) {
            rows.push(v);
        }
    }
    Ok(rows)
}

fn filter_essential_tools_q4(tools: &[Value], obs_tcs: &[Value], expected: Option<&str>, max_tools: usize) -> Vec<Value> {
    if tools.len() <= max_tools {
        return tools.to_vec();
    }
    let mut keep_names: Vec<String> = Vec::new();
    if let Some(exp) = expected {
        keep_names.push(exp.to_string());
    }
    for tc in obs_tcs {
        if let Some(n) = tc.get("function").and_then(|f| f.get("name")).and_then(|x| x.as_str()) {
            keep_names.push(n.to_string());
        }
    }
    let mut out = Vec::new();
    for t in tools {
        let n = t.get("function").unwrap_or(t).get("name").and_then(|x| x.as_str()).unwrap_or("");
        if keep_names.iter().any(|k| k == n) {
            out.push(t.clone());
        }
    }
    for t in tools {
        if out.len() >= max_tools {
            break;
        }
        let n = t.get("function").unwrap_or(t).get("name").and_then(|x| x.as_str()).unwrap_or("");
        if !keep_names.iter().any(|k| k == n) {
            out.push(t.clone());
        }
    }
    out
}

fn fit_qwen4_sequence(
    tok: &BpeTokenizer,
    messages: &[Value],
    tools: &[Value],
    rc: &str,
    content: &str,
    tcs: &[Value],
    expected_tool: Option<&str>,
    max_seq_len: usize,
) -> Option<(Vec<u32>, Vec<u32>)> {
    let prompt_only = rc.is_empty() && content.is_empty() && tcs.is_empty();
    let mut cur_msgs = messages.to_vec();
    let mut cur_tools = tools.to_vec();
    for step in 0..10 {
        let (p_ids, mut f_ids) =
            encode_qwen4_prompt_and_full(tok, &cur_msgs, &cur_tools, rc, content, tcs, "high");
        let margin = if prompt_only { 4 } else { 16 };
        if p_ids.len() + margin <= max_seq_len {
            if f_ids.len() > max_seq_len {
                f_ids.truncate(max_seq_len);
            }
            if prompt_only || f_ids.len() > p_ids.len() + 2 {
                return Some((p_ids, f_ids));
            }
            return None;
        }
        if step == 0 && cur_tools.len() > 6 {
            cur_tools = filter_essential_tools_q4(&cur_tools, tcs, expected_tool, 6);
        } else if cur_msgs.len() > 2 {
            // Drop oldest non-system message
            if let Some(pos) = cur_msgs.iter().position(|m| m.get("role").and_then(|x| x.as_str()) != Some("system")) {
                if pos + 1 < cur_msgs.len() {
                    cur_msgs.remove(pos);
                    continue;
                }
            }
            // Trim system prompt if still too long
            if let Some(sys) = cur_msgs.first_mut() {
                if let Some(s) = sys.get("content").and_then(|x| x.as_str()) {
                    if s.len() > 1600 {
                        let cut: String = s.chars().take(s.chars().count() / 2).collect();
                        sys["content"] = Value::String(cut);
                        continue;
                    }
                }
            }
            break;
        } else {
            // Trim longest message content by 30% so long waking prompts still fit!
            if let Some(longest) = cur_msgs
                .iter_mut()
                .max_by_key(|m| m.get("content").and_then(|x| x.as_str()).map_or(0, |s| s.len()))
            {
                if let Some(s) = longest.get("content").and_then(|x| x.as_str()) {
                    let nc = s.chars().count();
                    if nc > 600 {
                        let cut: String = s.chars().take((nc * 7) / 10).collect();
                        longest["content"] = Value::String(cut);
                        continue;
                    }
                }
            }
            break;
        }
    }
    None
}

pub(crate) fn build_clean_teacher_messages_q4(messages: &[Value], task: &Value) -> Option<Vec<Value>> {
    Some(append_teacher_notes_q4(messages, &teacher_notes_q4(task)?))
}

/// The note lines the teacher reads for this episode.
pub(crate) fn teacher_notes_q4(task: &Value) -> Option<String> {
    let ds = task.get("distilled_skill");
    let skill_rule = ds
        .and_then(|d| d.get("skill_rule"))
        .or_else(|| task.get("skill_rule"))
        .and_then(|x| x.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let avoid = ds
        .and_then(|d| d.get("avoid"))
        .or_else(|| task.get("avoid"))
        .and_then(|x| x.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let hindsight = task
        .get("hindsight_note")
        .and_then(|x| x.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty());

    // The hindsight view of this conversation comes first; a lesson written for the same
    // convention, when there is one, follows it.
    let mut notes = Vec::new();
    if let Some(h) = hindsight {
        notes.push(format!("- {h}"));
    }
    if let Some(sr) = skill_rule.filter(|sr| Some(*sr) != hindsight) {
        notes.push(format!("- {sr}"));
    }
    if let Some(av) = avoid {
        notes.push(format!("- Avoid: {av}"));
    }
    if notes.is_empty() {
        return None;
    }
    // No header line: a fixed label seen in every teacher prompt is what the model learns first.
    Some(notes.join("\n"))
}

/// `messages` with `guidance` added to the end of the system prompt.
pub(crate) fn append_teacher_notes_q4(messages: &[Value], guidance: &str) -> Vec<Value> {
    let mut out = messages.to_vec();
    if let Some(first) = out.first_mut() {
        if first.get("role").and_then(|x| x.as_str()) == Some("system") {
            let cur = first.get("content").and_then(|x| x.as_str()).unwrap_or("");
            first["content"] = Value::String(format!("{cur}\n\n{guidance}"));
            return out;
        }
    }
    out.insert(0, serde_json::json!({"role": "system", "content": guidance}));
    out
}

/// For every note, the index of another conversation's note that serves as its control: same
/// episode kind when possible, drawn from the half that shares the least text with it.
/// `None` when there is no other note.
pub(crate) fn pick_control_notes(notes: &[(String, String)]) -> Vec<Option<usize>> {
    let grams: Vec<HashSet<(char, char)>> = notes
        .iter()
        .map(|(_, n)| {
            let cs: Vec<char> = n.to_lowercase().chars().collect();
            cs.windows(2).map(|w| (w[0], w[1])).collect()
        })
        .collect();
    (0..notes.len())
        .map(|i| {
            let pool = |same_kind: bool| -> Vec<(f64, usize)> {
                let mut v: Vec<(f64, usize)> = (0..notes.len())
                    .filter(|&j| j != i && notes[j].1 != notes[i].1 && (!same_kind || notes[j].0 == notes[i].0))
                    .map(|j| {
                        let inter = grams[i].intersection(&grams[j]).count() as f64;
                        (inter / (grams[i].len() + grams[j].len()).max(1) as f64, j)
                    })
                    .collect();
                v.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                v
            };
            let mut cand = pool(true);
            if cand.len() < 4 {
                cand = pool(false);
            }
            let half = cand.len().div_ceil(2);
            (half > 0).then(|| cand[(i * 7919 + 13) % half].1)
        })
        .collect()
}

/// Removes from the teacher what any note would have caused; the control teacher read another
/// conversation's note. Per token, `a = ln(teacher / student)` is what this note asks for and
/// `b = ln(control / student)` what the other note asks for: only the part of `a` that `b` shares
/// (same sign, at most all of `a`) is taken out, `q ~ student * exp(a - shared)`. So the result never
/// asks for more than the teacher did, and never teaches the opposite of the other note, which the
/// plain ratio `teacher * student / control` does. Top-64 lists (`u32::MAX` ends a row).
pub(crate) fn contrast_teacher_top64(
    s_ids: &[u32],
    s_ps: &[f32],
    t_ids: &mut [u32],
    t_ps: &mut [f32],
    c_ids: &[u32],
    c_ps: &[f32],
) {
    const K: usize = 64;
    let row = |ids: &[u32], ps: &[f32], i: usize| -> (HashMap<u32, f64>, f64) {
        let mut m = HashMap::with_capacity(K);
        let mut floor = 1.0f64;
        for k in i * K..(i + 1) * K {
            if ids[k] == u32::MAX {
                break;
            }
            let p = (ps[k] as f64).max(1e-12);
            floor = floor.min(p);
            m.insert(ids[k], p);
        }
        (m, floor)
    };
    for i in 0..t_ids.len() / K {
        let (s, sf) = row(s_ids, s_ps, i);
        let (t, tf) = row(t_ids, t_ps, i);
        let (c, cf) = row(c_ids, c_ps, i);
        if t.is_empty() || c.is_empty() || s.is_empty() {
            continue;
        }
        let mass: f64 = t.values().sum::<f64>().min(1.0);
        let mut q: Vec<(u32, f64)> = t
            .keys()
            .chain(s.keys().filter(|id| !t.contains_key(id)))
            .map(|id| {
                let get = |m: &HashMap<u32, f64>, f: f64| m.get(id).copied().unwrap_or(f);
                let ps = get(&s, sf);
                let a = (get(&t, tf) / ps).ln();
                let shared = (get(&c, cf) / ps).ln().clamp(a.min(0.0), a.max(0.0));
                (*id, ps * (a - shared).exp())
            })
            .collect();
        q.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        q.truncate(K);
        let z: f64 = q.iter().map(|x| x.1).sum::<f64>().max(1e-30);
        for k in 0..K {
            let (id, p) = q.get(k).copied().unwrap_or((u32::MAX, 0.0));
            t_ids[i * K + k] = id;
            t_ps[i * K + k] = (p / z * mass) as f32;
        }
    }
}

/// Tokens each prompt of the talk check may write.
const TALK_TOKENS: usize = 320;

struct TalkSample {
    words: HashSet<String>,
    looped: bool,
}

struct TalkVerdict {
    loops: usize,
    base_loops: usize,
    /// (word, answers using it under the base model, under the new one)
    habits: Vec<(String, usize, usize)>,
}

/// The same run of 12 tokens three times: the answer goes in circles.
fn has_loop(ids: &[u32]) -> bool {
    let mut seen: HashMap<&[u32], usize> = HashMap::new();
    ids.windows(12).any(|w| {
        let n = seen.entry(w).or_insert(0);
        *n += 1;
        *n >= 3
    })
}

/// Lower-case words of 3+ letters; text without spaces (Japanese, ...) counts as character pairs.
fn talk_words(text: &str) -> HashSet<String> {
    let mut out = HashSet::new();
    for run in text.to_lowercase().split(|c: char| !c.is_alphabetic()) {
        if run.is_ascii() {
            if run.len() >= 3 {
                out.insert(run.to_string());
            }
        } else {
            let cs: Vec<char> = run.chars().collect();
            out.extend(cs.windows(2).map(|w| w.iter().collect::<String>()));
        }
    }
    out
}

fn talk_verdict(base: &[TalkSample], new: &[TalkSample]) -> TalkVerdict {
    let count = |v: &[TalkSample]| {
        let mut m: HashMap<String, usize> = HashMap::new();
        for w in v.iter().flat_map(|t| t.words.iter()) {
            *m.entry(w.clone()).or_insert(0) += 1;
        }
        m
    };
    let (cb, cn) = (count(base), count(new));
    let n = new.len();
    let mut habits: Vec<(String, usize, usize)> = cn
        .into_iter()
        .map(|(w, k)| {
            let b = cb.get(&w).copied().unwrap_or(0);
            (w, b, k)
        })
        .filter(|&(_, b, k)| b <= n / 12 && k >= b + (n * 35).div_ceil(100).max(3))
        .collect();
    habits.sort_by(|a, b| (b.2 - b.1).cmp(&(a.2 - a.1)).then(a.0.cmp(&b.0)));
    let loops = |v: &[TalkSample]| v.iter().filter(|t| t.looped).count();
    TalkVerdict { loops: loops(new), base_loops: loops(base), habits }
}

/// Loads `overlay` (`None` = clean base weights) and lets it answer every prompt greedily.
fn talk_sample(
    engine: &mut Qwen4Engine<CudaBackend>,
    tok: &BpeTokenizer,
    prompts: &[&[u32]],
    overlay: Option<&str>,
) -> Result<Vec<TalkSample>, Box<dyn std::error::Error>> {
    engine.reload_overlay(overlay)?;
    let mut out = Vec::with_capacity(prompts.len());
    for p in prompts {
        let _ = vram_aware(engine);
        engine.reset()?;
        let mut t = smalltide_model_qwen4::engine::argmax_logits(engine.prefill(p)?);
        let mut ids = Vec::with_capacity(TALK_TOKENS);
        while !engine.is_stop_token(t) && ids.len() < TALK_TOKENS {
            ids.push(t);
            t = engine.decode_step_greedy(t)?;
        }
        out.push(TalkSample { words: talk_words(&tok.decode(&ids)), looped: has_loop(&ids) });
    }
    engine.reset()?;
    Ok(out)
}

/// Adds `adv * mean_t(q - p)` per token: how strongly this episode asks for each token.
/// Moves the target of every row that is not a lesson row back towards the student:
/// `q <- share * q + (1 - share) * p`. A few words per answer carry the lesson; copying the teacher on
/// all the others spends the step (and the side effects) on style.
pub(crate) fn keep_student_outside_lessons(s_ids: &[u32], s_ps: &[f32], t_ids: &mut [u32], t_ps: &mut [f32], lesson: &[(usize, f32, f32)], share: f32) {
    for i in 0..t_ids.len() / 64 {
        if lesson.iter().any(|l| l.0 == i) {
            continue;
        }
        let r = i * 64..(i + 1) * 64;
        let mut mix: HashMap<u32, f32> = HashMap::new();
        for (ids, ps, w) in [(&s_ids[r.clone()], &s_ps[r.clone()], 1.0 - share), (&t_ids[r.clone()], &t_ps[r.clone()], share)] {
            for (&id, &p) in ids.iter().zip(ps).filter(|(&id, _)| id != u32::MAX) {
                *mix.entry(id).or_default() += w * p;
            }
        }
        let mut v: Vec<(u32, f32)> = mix.into_iter().filter(|x| x.1 > 0.0).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        for k in 0..64 {
            (t_ids[r.start + k], t_ps[r.start + k]) = v.get(k).copied().unwrap_or((u32::MAX, 0.0));
        }
    }
}

/// The words an episode is there to teach: the teacher finds the observed word at least 3x as likely
/// as the student and as a teacher with another conversation's note, and the student gives it < 50%.
pub(crate) fn lesson_rows(s_lp: &[f32], t_lp: &[f32], c_lp: Option<&[f32]>) -> Vec<(usize, f32, f32)> {
    (0..s_lp.len())
        .filter(|&i| s_lp[i] < 0.5f32.ln() && t_lp[i] - c_lp.map_or(s_lp[i], |c| c[i].max(s_lp[i])) > 3.0f32.ln())
        .map(|i| (i, s_lp[i], t_lp[i]))
        .collect()
}

/// For multi-turn `user_correction` / `tool_recovery` episodes where a later user or tool message
/// already reveals the answer, extract the pre-mistake prefix (everything before the first
/// `assistant` turn, requiring at least one `user` turn) so the student learns unspoiled Turn-1
/// recall from the corrected tool call.
fn turn1_prefix_messages(msgs: &[Value]) -> Option<Vec<Value>> {
    let first_asst = msgs.iter().position(|m| {
        matches!(
            m.get("role")
                .and_then(|x| x.as_str())
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref(),
            Some("assistant" | "model")
        )
    })?;
    if first_asst == 0 {
        return None;
    }
    let prefix = &msgs[..first_asst];
    let has_user = prefix.iter().any(|m| {
        matches!(
            m.get("role")
                .and_then(|x| x.as_str())
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref(),
            Some("user" | "human")
        )
    });
    if has_user { Some(prefix.to_vec()) } else { None }
}

/// Computes paired per-token weights `(w_r, w_g)` for focused OPSD (`style_share < 1.0`):
/// - `w_r`: gradient / subspace-sketch leverage (`lesson` sums to ~1.0 capped at `0.25`/word so
///   1-2 token rare words like `"plumage"` cannot dominate; non-lesson tokens sum to `style_share`;
///   `other` episodes without lesson tokens sum to `style_share`).
/// - `w_g`: Woodbury orthogonality anchor stiffness (`G = (1/nr) sum_t w_g[t] x_t x_t^T`):
///   * `other` episodes (`n_les == 0`) keep FULL stiffness `1.0` so rule updates stay orthogonal
///     to ordinary conversations;
///   * immediate post-lesson continuation tokens (`i+1`, `i+2` not in `lesson`) get strong
///     stiffness `max(w_oth, 0.40 * w_les)` so emitting a rare lesson word cannot self-loop;
///   * remaining non-lesson tokens in lesson episodes keep stiffness `max(w_oth, 0.50)`.
/// When `style_share >= 1.0`, both vectors are all `1.0` (backwards compatible).
pub(crate) fn lesson_focus_and_anchor_weights(
    nr: usize,
    lesson: &[(usize, f32, f32)],
    style_share: f32,
) -> (Vec<f32>, Vec<f32>) {
    if style_share >= 1.0 || nr == 0 {
        return (vec![1.0f32; nr], vec![1.0f32; nr]);
    }
    let s = style_share.clamp(0.0, 1.0);
    let mut is_les = vec![false; nr];
    let mut n_les = 0usize;
    for &(i, _, _) in lesson {
        if i < nr && !is_les[i] {
            is_les[i] = true;
            n_les += 1;
        }
    }
    if n_les == 0 {
        return (vec![s; nr], vec![1.0f32; nr]);
    }
    let n_oth = nr - n_les;
    let nr_f = nr as f32;
    let w_les = (nr_f / n_les as f32).min(nr_f * 0.25);
    let w_oth = if n_oth > 0 { s * nr_f / n_oth as f32 } else { 0.0 };
    let mut is_post = vec![false; nr];
    for i in 0..nr {
        if is_les[i] {
            if i + 1 < nr && !is_les[i + 1] {
                is_post[i + 1] = true;
            }
            if i + 2 < nr && !is_les[i + 2] {
                is_post[i + 2] = true;
            }
        }
    }
    let w_post = w_oth.max(0.40 * w_les);
    let w_bg = w_oth.max(0.50);
    let mut w_r = Vec::with_capacity(nr);
    let mut w_g = Vec::with_capacity(nr);
    for i in 0..nr {
        if is_les[i] {
            w_r.push(w_les);
            w_g.push(w_les);
        } else if is_post[i] {
            w_r.push(w_oth);
            w_g.push(w_post);
        } else {
            w_r.push(w_oth);
            w_g.push(w_bg);
        }
    }
    (w_r, w_g)
}

/// Per-token gradient leverage for focused OPSD (`style_share < 1.0`).
pub(crate) fn lesson_focus_weights(nr: usize, lesson: &[(usize, f32, f32)], style_share: f32) -> Vec<f32> {
    lesson_focus_and_anchor_weights(nr, lesson, style_share).0
}

/// Mean over rows of the probability mass the target moves: `sum_v max(q - p, 0)`.
fn push_size(s_ids: &[u32], s_ps: &[f32], t_ids: &[u32], t_ps: &[f32]) -> f64 {
    let rows = (t_ids.len() / 64).max(1);
    let mut tot = 0.0f64;
    for i in 0..rows {
        let r = i * 64..(i + 1) * 64;
        let s: HashMap<u32, f32> = s_ids[r.clone()].iter().copied().zip(s_ps[r.clone()].iter().copied()).collect();
        for (&id, &q) in t_ids[r.clone()].iter().zip(&t_ps[r]) {
            if id != u32::MAX {
                tot += (q - s.get(&id).copied().unwrap_or(0.0)).max(0.0) as f64;
            }
        }
    }
    tot / rows as f64
}

fn add_token_push(acc: &mut HashMap<u32, f64>, adv: f32, s_ids: &[u32], s_ps: &[f32], t_ids: &[u32], t_ps: &[f32]) {
    let w = adv as f64 / (t_ids.len() / 64).max(1) as f64;
    for (ids, ps, sign) in [(t_ids, t_ps, w), (s_ids, s_ps, -w)] {
        for (&id, &p) in ids.iter().zip(ps) {
            if id != u32::MAX {
                *acc.entry(id).or_insert(0.0) += sign * p as f64;
            }
        }
    }
}

fn build_qwen4_lora_gpu(
    b: &CudaBackend,
    adapters: &[LowRankAdapter],
    n_layers: usize,
    max_rows: usize,
    stream: smalltide_core::Stream,
) -> Result<Qwen4DreamLora, Box<dyn std::error::Error>> {
    let mut attn_out: Vec<Option<Qwen4LoraMat>> = vec![None; n_layers];
    let mut shared_down: Vec<Option<Qwen4LoraMat>> = vec![None; n_layers];
    let mut attn_value: Vec<Option<Qwen4LoraMat>> = vec![None; n_layers];
    let mut attn_pre: Vec<Option<Qwen4LoraMat>> = vec![None; n_layers];
    let mut max_rank = 1usize;
    let mut max_out = 2048usize;
    for ad in adapters {
        if ad.rank == 0 {
            continue;
        }
        max_rank = max_rank.max(ad.rank);
        max_out = max_out.max(ad.out_f);
        let mat = Qwen4LoraMat {
            d_a: alloc_upload_f32(b, &ad.a, stream)?,
            d_b: alloc_upload_f32(b, &ad.b, stream)?,
            rank: ad.rank,
            in_f: ad.in_f,
            out_f: ad.out_f,
        };
        match ad.role {
            TargetRole::Qwen4AttnOut => attn_out[ad.layer_idx] = Some(mat),
            TargetRole::Qwen4SharedDown => shared_down[ad.layer_idx] = Some(mat),
            TargetRole::Qwen4AttnValue => attn_value[ad.layer_idx] = Some(mat),
            TargetRole::Qwen4AttnPre => attn_pre[ad.layer_idx] = Some(mat),
            _ => {}
        }
    }
    let d_tmp = b.alloc_device((max_rows * max_rank * 4).max(16))?;
    let d_b_t = b.alloc_device((max_out * max_rank * 4).max(16))?;
    Ok(Qwen4DreamLora {
        attn_out,
        shared_down,
        scales: vec![0.0f32; n_layers],
        attn_value,
        value_scales: vec![0.0f32; n_layers],
        attn_pre,
        pre_scales: vec![0.0f32; n_layers],
        d_tmp,
        d_b_t,
        max_rank,
    })
}

fn free_qwen4_lora_gpu(b: &CudaBackend, lora: Qwen4DreamLora) {
    for m in lora.attn_out.into_iter().flatten() {
        let _ = b.free_device(m.d_a);
        let _ = b.free_device(m.d_b);
    }
    for m in lora.shared_down.into_iter().flatten() {
        let _ = b.free_device(m.d_a);
        let _ = b.free_device(m.d_b);
    }
    for m in lora.attn_value.into_iter().chain(lora.attn_pre).flatten() {
        let _ = b.free_device(m.d_a);
        let _ = b.free_device(m.d_b);
    }
    let _ = b.free_device(lora.d_tmp);
    let _ = b.free_device(lora.d_b_t);
}

/// Evaluates objective gain + Canary KL for a candidate `Qwen4DreamLora` scaling vector `scales[0..40]`.
/// When `extra_canaries` is provided (same prompts, different reference distributions — e.g. clean base
/// weights under `--max-base-can-kl`), its KL is measured on the exact same forward outputs at zero
/// extra GPU cost and returned as `(extra_kl_full, extra_kl_tok1)`.
#[allow(clippy::too_many_arguments)]
fn eval_qwen4_candidate(
    engine: &mut Qwen4Engine<CudaBackend>,
    usc: &smalltide_model_qwen4::dream_tap::Qwen4UnembedScratch,
    lora: &mut Qwen4DreamLora,
    layer_scales: &[f32],
    value_scales: &[f32],
    pre_scales: &[f32],
    canaries: &[Q4Canary],
    extra_canaries: Option<&[Q4Canary]>,
    cal_seqs: &[&Q4Seq],
    cal_routes: &[Option<Qwen4RouteTrace>],
    use_frozen_routes: bool,
    eval_chunk: usize,
) -> Result<(f64, f64, f64, f64, f64, f64), Box<dyn std::error::Error>> {
    lora.scales.copy_from_slice(layer_scales);
    lora.value_scales.copy_from_slice(value_scales);
    lora.pre_scales.copy_from_slice(pre_scales);

    // 1. Canary KL (+ optional second reference set, e.g. cumulative drift from clean base)
    let mut sum_kl_full = 0.0f64;
    let mut sum_kl_tok1 = 0.0f64;
    let mut n_can_toks = 0usize;
    let mut sum_ex_full = 0.0f64;
    let mut sum_ex_tok1 = 0.0f64;
    let mut n_ex_toks = 0usize;
    let mut sum_flip = 0.0f64;
    let mut n_flip = 0usize;
    for (ci, can) in canaries.iter().enumerate() {
        let replay = if use_frozen_routes { can.base_route.as_ref() } else { None };
        let mut rec = if !use_frozen_routes && can.base_route.is_some() {
            Some(Qwen4RouteTrace::new(engine.cfg.num_hidden_layers, can.ids.len()))
        } else {
            None
        };
        let cap = vram_aware(engine).prefill_for_dream(
            &can.ids,
            can.p_len - 1,
            can.ids.len() - 1,
            false,
            Some(lora),
            None,
            rec.as_mut(),
            replay,
            None,
            Some(eval_chunk),
        )?;
        let targets = &can.ids[can.p_len..];
        let uout = engine.dream_unembed_top64(usc, &cap.final_mixed, targets, true)?;
        let (kf, kt, nt) = compute_canary_kl(
            &can.base_logps,
            &uout.logps,
            &can.base_top_ids,
            &can.base_top_probs,
            &uout.top_ids,
            &uout.top_probs,
        );
        sum_kl_full += kf;
        sum_kl_tok1 += kt;
        n_can_toks += nt;
        if let Some(ex_list) = extra_canaries {
            if let Some(ex) = ex_list.get(ci) {
                let (ekf, ekt, ent) = compute_canary_kl(
                    &ex.base_logps,
                    &uout.logps,
                    &ex.base_top_ids,
                    &ex.base_top_probs,
                    &uout.top_ids,
                    &uout.top_probs,
                );
                sum_ex_full += ekf;
                sum_ex_tok1 += ekt;
                n_ex_toks += ent;
            }
        }
        if let (Some(br), Some(nr)) = (&can.base_route, &rec) {
            sum_flip += br.set_flip_fraction(nr);
            n_flip += 1;
        }
    }
    let can_kl_full = sum_kl_full / (n_can_toks.max(1) as f64);
    let can_kl_tok1 = sum_kl_tok1 / (n_can_toks.max(1) as f64);
    let ex_kl_full = if n_ex_toks > 0 { sum_ex_full / (n_ex_toks as f64) } else { can_kl_full };
    let ex_kl_tok1 = if n_ex_toks > 0 { sum_ex_tok1 / (n_ex_toks as f64) } else { can_kl_tok1 };
    let flip_frac = if n_flip > 0 { sum_flip / n_flip as f64 } else { 0.0 };

    // 2. Calibration objective gain (Huberized RLVR + OPSD Forward-KL reduction!)
    let mut total_gain = 0.0f64;
    for (ci, seq) in cal_seqs.iter().enumerate() {
        let replay = if use_frozen_routes { cal_routes[ci].as_ref() } else { None };
        let cap = vram_aware(engine).prefill_for_dream(
            &seq.ids,
            seq.p_len - 1,
            seq.ids.len() - 1,
            false,
            Some(lora),
            None,
            None,
            replay,
            None,
            Some(eval_chunk),
        )?;
        let targets = &seq.ids[seq.p_len..];
        let want_t64 = seq.is_opsd && !seq.teacher_top_ids.is_empty();
        let uout = engine.dream_unembed_top64(usc, &cap.final_mixed, targets, want_t64)?;
        let nr = targets.len();
        if want_t64 {
            // Exact OPSD Forward-KL gain: mean_t (KL_base(q||p0) - KL_new(q||p_new))
            let focused = seq.other_w < 1.0;
            let n_les = seq.lesson.len();
            let n_oth = nr.saturating_sub(n_les);
            let mut sum_dkl = 0.0f64;
            for i in 0..nr {
                let les_entry = seq.lesson.iter().find(|l| l.0 == i).copied();
                if focused {
                    if let Some((_, s_lp, t_lp)) = les_entry {
                        // Exact full-vocab log-prob progress towards the teacher on the observed lesson
                        // token: avoids the Top-64 tail cliff where entering/leaving rank 64 jumped by ~12 nats.
                        let d = ((t_lp - s_lp).abs() - (t_lp - uout.logps[i]).abs()) as f64;
                        let w = 1.0 / n_les.max(1) as f64;
                        sum_dkl += w * d.clamp(-6.0, 6.0);
                        continue;
                    }
                }
                let t_ids = &seq.teacher_top_ids[i * 64..(i + 1) * 64];
                let t_ps = &seq.teacher_top_probs[i * 64..(i + 1) * 64];
                let n_ids = &uout.top_ids[i * 64..(i + 1) * 64];
                let n_ps = &uout.top_probs[i * 64..(i + 1) * 64];
                let mut n_min_p = 1.0f64;
                for j in 0..64 {
                    if n_ids[j] == u32::MAX {
                        break;
                    }
                    let pj = (n_ps[j] as f64).max(1e-7);
                    if pj < n_min_p {
                        n_min_p = pj;
                    }
                }
                let p_floor = n_min_p.min(1e-3).max(1e-6);
                let mut new_kl = 0.0f64;
                for k in 0..64 {
                    let tid = t_ids[k];
                    if tid == u32::MAX {
                        break;
                    }
                    let q = (t_ps[k] as f64).max(1e-12);
                    let mut p_new = p_floor;
                    for j in 0..64 {
                        if n_ids[j] == u32::MAX {
                            break;
                        }
                        if n_ids[j] == tid {
                            p_new = (n_ps[j] as f64).max(1e-12);
                            break;
                        }
                    }
                    new_kl += q * (q / p_new).ln();
                }
                if focused {
                    let w = if n_les > 0 {
                        seq.other_w / n_oth.max(1) as f64
                    } else {
                        seq.other_w / nr.max(1) as f64
                    };
                    sum_dkl += w * (seq.base_teacher_kl[i] as f64 - new_kl.max(0.0)).clamp(-0.5, 0.5);
                } else {
                    let clip = if les_entry.is_some() { 2.0 } else { 0.5 };
                    sum_dkl += (seq.base_teacher_kl[i] as f64 - new_kl.max(0.0)).clamp(-clip, clip);
                }
            }
            let denom = if focused {
                if n_les > 0 { 1.0 + if n_oth > 0 { seq.other_w } else { 0.0 } } else { 1.0 }
            } else {
                nr.max(1) as f64
            };
            total_gain += (seq.adv as f64) * (sum_dkl / denom);
        } else {
            // Huberized RLVR objective: mean_t adv_t * w_t * clamp(logp_new - logp_base, -0.5, 0.5)
            let mut sum_g = 0.0f64;
            for i in 0..nr {
                let d = ((uout.logps[i] - seq.logps[i]) as f64).clamp(-seq.gain_clip, seq.gain_clip);
                let a = seq.token_advs[i] as f64;
                let w = seq.weights[i] as f64;
                sum_g += a * w * d;
            }
            total_gain += sum_g / nr.max(1) as f64;
        }
    }
    let avg_gain = total_gain / cal_seqs.len().max(1) as f64;
    Ok((avg_gain, can_kl_full, can_kl_tok1, flip_frac, ex_kl_full, ex_kl_tok1))
}

/// Rows of a scored answer that are taught under `--fork-focus`, given the row where it parts from an
/// answer with the opposite result: everything after the fork for a good answer, only the next
/// `n_fail` words for a bad one (pushing a whole long answer down damages ordinary words).
pub(crate) fn fork_rows(nr: usize, fork: usize, good: bool, n_fail: usize) -> std::ops::Range<usize> {
    let start = fork.min(nr);
    start..if good { nr } else { (start + n_fail).min(nr) }
}

/// `--fork-focus`: clears the credit of every word outside `fork_rows`. Those words keep their
/// anchor weight, so the update is also told not to change them. Returns (answers, words) taught.
fn focus_on_forks(seqs: &mut [Q4Seq], n_fail: usize) -> (usize, usize) {
    let mut by_tid: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, s) in seqs.iter().enumerate() {
        if !s.is_opsd && s.adv != 0.0 {
            by_tid.entry(s.task_id.clone()).or_default().push(i);
        }
    }
    let (mut n_seq, mut n_rows) = (0usize, 0usize);
    for idxs in by_tid.values() {
        for &i in idxs {
            let resp = |j: usize| &seqs[j].ids[seqs[j].p_len..];
            let fork = idxs
                .iter()
                .filter(|&&j| seqs[j].adv * seqs[i].adv < 0.0)
                .map(|&j| resp(i).iter().zip(resp(j)).take_while(|(a, b)| a == b).count())
                .max();
            let Some(fork) = fork else { continue };
            let nr = resp(i).len();
            let keep = fork_rows(nr, fork, seqs[i].adv > 0.0, n_fail);
            n_seq += 1;
            n_rows += keep.len();
            for (r, a) in seqs[i].token_advs.iter_mut().enumerate() {
                if !keep.contains(&r) {
                    *a = 0.0;
                }
            }
            seqs[i].gain_clip = 4.0;
        }
    }
    (n_seq, n_rows)
}

/// Called before every sequence the dream runs through the model: lets SmallTide yield
/// VRAM-resident experts (they stream from RAM / NVMe instead) when the OS reports this process
/// over its VRAM budget, e.g. because another program started using the GPU. Without it Windows
/// would silently move the excess into shared system RAM. Checked at most once a second.
fn vram_aware(engine: &mut Qwen4Engine<CudaBackend>) -> &mut Qwen4Engine<CudaBackend> {
    if let Err(e) = engine.maybe_adapt_vram_pressure(false) {
        eprintln!("[qwen4-dream] WARNING: VRAM-pressure check failed: {e}");
    }
    engine
}

/// Main entry point for **Qwen4-35B-A3B** Full-40L Method-B Dreaming RL & OPSD v2.
pub fn run_dream_qwen4(args: &DreamArgs) -> Result<(), Box<dyn std::error::Error>> {
    let t_total = Instant::now();
    eprintln!("========================================================================");
    eprintln!("  tsuki — Qwen4-35B-A3B Full-40L Method-B Dreaming RL & Hindsight OPSD");
    eprintln!("  Model:   {}", args.model_dir.display());
    eprintln!("  Targets: 40 layers x 2 dense (AttnOut + SharedDown = 80 targets, 0 Coda bias)");
    if args.attn_value_targets {
        eprintln!("  + EXPERIMENTAL --attn-value-targets: self_attn.v_proj of the 10 QSA layers (v first, o_proj on residual)");
    }
    eprintln!("========================================================================");

    // 1. Initialize CUDA backend & Qwen4Engine (BF16 dense + NVFP4 experts, 1 lane)
    let backend = Arc::new(CudaBackend::new(0)?);
    let (used_b0, budget_b0) = backend.resident_vram_info().unwrap_or((0, 0));
    eprintln!(
        "[qwen4-dream] Initial Process GPU VRAM: {:.2} GiB used / {:.2} GiB budget",
        used_b0 as f64 / 1073741824.0,
        budget_b0 as f64 / 1073741824.0
    );

    let mut ecfg = Qwen4EngineConfig::new(&args.model_dir);
    ecfg.lanes = 1;
    ecfg.enable_mtp = false;
    ecfg.dflash2_dir = None;
    ecfg.max_seq = args.max_seq_len + 64;
    ecfg.kv_pool_tokens = args.max_seq_len + 64;
    ecfg.kv_initial_tokens = args.max_seq_len + 64;
    // Fit the engine to the VRAM this process may use: all of the free VRAM, or `--vram-limit-mb`
    // for the whole process (what it already holds, i.e. the CUDA context, comes off the limit).
    const MIB: usize = 1024 * 1024;
    let dev = backend.device_info()?;
    let free_now = dev.free_vram_bytes;
    // What the OS lets this process keep resident (Windows: the WDDM budget minus what other
    // programs hold). Going over it does not fail on Windows, it spills into shared system RAM.
    let os_avail = if budget_b0 > 0 { free_now.min(budget_b0.saturating_sub(used_b0) as usize) } else { free_now };
    let avail = if args.vram_limit_mb > 0 {
        os_avail.min((args.vram_limit_mb * MIB).saturating_sub((used_b0 as usize).max(256 * MIB)))
    } else {
        os_avail
    };
    // SmallTide yields VRAM-resident experts when the process comes within this distance of its VRAM
    // budget (2.2% of the card). The plan stays clear of it, and the dream checks it between sequences.
    let card_mib = if args.vram_limit_mb > 0 { args.vram_limit_mb } else { dev.total_vram_bytes / MIB };
    let pressure_trigger_mib = (card_mib * 22 / 1000).clamp(256, 2048);
    if args.vram_limit_mb > 0 {
        for (k, v) in [
            ("SMALLTIDE_VRAM_PRESSURE_BUDGET_MB", args.vram_limit_mb),
            ("SMALLTIDE_VRAM_PRESSURE_TRIGGER_MIB", pressure_trigger_mib),
        ] {
            if std::env::var_os(k).is_none() {
                std::env::set_var(k, v.to_string());
            }
        }
    }
    let chunk = if args.chunk > 0 { args.chunk.clamp(64, 4096) } else { 1024 };
    // BF16 dense (4.34 GiB) + every expert (16.91 GiB) + the dream's own buffers need about 23 GiB.
    let dense_fp8 = match args.dense.trim().to_ascii_lowercase().as_str() {
        "fp8" => true,
        "bf16" => false,
        "" | "auto" => avail < 23 * 1024 * MIB,
        other => return Err(format!("--dense: expected auto, fp8 or bf16 (got {other:?})").into()),
    };
    // VRAM kept free of experts for what is allocated after them: the dream's own buffers
    // (measured: ~270 MiB at 256 rows, ~490 MiB at 1024, ~600 MiB at 2048), a small margin, and the
    // distance to the budget that SmallTide's VRAM-pressure check wants to keep.
    let headroom_mb = 200 + chunk * 28 / 100 + 128 + pressure_trigger_mib;
    eprintln!(
        "[qwen4-dream] VRAM plan: {:.2} GiB usable{} | dense {} | chunk {} rows | {} MiB kept for dream buffers",
        avail as f64 / 1073741824.0,
        if args.vram_limit_mb > 0 { format!(" (--vram-limit-mb {})", args.vram_limit_mb) } else { String::new() },
        if dense_fp8 { "FP8" } else { "BF16" },
        chunk,
        headroom_mb
    );
    ecfg.prefill_chunk = chunk;
    let dense_precision = if dense_fp8 { DensePrecision::Fp8 } else { DensePrecision::Bf16 };
    ecfg.dense_precision = dense_precision;
    ecfg.lm_head_precision = dense_precision;
    ecfg.pager.vram_headroom_mb = headroom_mb + (free_now - avail) / MIB;
    ecfg.pager.rescue_mode = Qwen4RescueMode::Exact;
    ecfg.pager.priors_update = false;
    if args.expert_vram_mb > 0 {
        ecfg.pager.vram_budget_mb = args.expert_vram_mb;
    }
    if args.expert_ram_mb > 0 {
        ecfg.pager.ram_budget_mb = args.expert_ram_mb;
    } else {
        // Experts that do not fit in VRAM are far faster from pinned RAM than from NVMe, and once
        // the RAM tier holds every expert (16.9 GiB for Qwen4-35B) the pager swaps them in place
        // instead of going through the small rescue ring: measured about 9x faster on a 10 GB budget.
        // Let the RAM tier take what the machine can spare: up to 60% of the RAM, leaving 4 GiB of
        // what is free now (never less than the engine default). The pager uses only what it needs.
        let (ram_total, ram_free) = smalltide_cli::auto_profile::query_system_ram();
        let spare_mb = ((ram_total / 10 * 6).min(ram_free.saturating_sub(4 << 30)) / MIB as u64) as usize;
        ecfg.pager.ram_budget_mb = ecfg.pager.ram_budget_mb.max(spare_mb);
        eprintln!(
            "[qwen4-dream] RAM tier for experts outside VRAM: up to {:.1} GiB ({:.0} GiB RAM, {:.0} GiB free)",
            ecfg.pager.ram_budget_mb as f64 / 1024.0,
            ram_total as f64 / 1073741824.0,
            ram_free as f64 / 1073741824.0
        );
    }

    let mut engine = Qwen4Engine::load(backend.clone(), ecfg)?;
    let (used_b1, _) = backend.resident_vram_info().unwrap_or((0, 0));
    let vram_after_engine = used_b1.saturating_sub(used_b0);
    eprintln!(
        "[qwen4-dream] Engine loaded ({} layers, H={}, C={}, V={}): {:.2} GiB VRAM used",
        engine.cfg.num_hidden_layers,
        engine.cfg.hidden_size,
        engine.cfg.hc_count,
        engine.cfg.vocab_size,
        vram_after_engine as f64 / 1073741824.0,
    );
    // A dream that continues from an earlier overlay (every night after the first) needs that
    // overlay in the GPU weights. BF16 weights are patched layer by layer while the host copies
    // are built; FP8 weights cannot be patched that way, so SmallTide merges the overlay into the
    // base weights and quantizes them again, exactly as its server does on a hot reload.
    let mut gpu_overlay_loaded = false;
    if dense_fp8 {
        if let Some(p) = args.init_overlay.as_ref().filter(|p| p.exists()) {
            engine.reload_overlay(Some(&p.to_string_lossy()))?;
            eprintln!("[qwen4-dream] Earlier overlay merged into the FP8 weights: {}", p.display());
            gpu_overlay_loaded = true;
        }
    }
    run_dream_qwen4_core(args, &mut engine, &backend, t_total, false, gpu_overlay_loaded).map(|_| ())
}

/// Runs a Qwen4 dream **inside a live SmallTide server** (`tsuki serve`), on the engine that is
/// already serving: the same dense weights (FP8 as served), the same MoE expert pool and the same
/// TideLM RAM/NVMe pager. Nothing is loaded twice, so the only extra VRAM is the dream statistics.
/// The caller (the server's host-job step) guarantees every lane is idle.
pub fn run_dream_qwen4_hosted(
    args: &mut DreamArgs,
    engine: &mut Qwen4Engine<CudaBackend>,
) -> Result<Value, Box<dyn std::error::Error>> {
    let t_total = Instant::now();
    let backend = engine.backend.clone();
    eprintln!("========================================================================");
    eprintln!("  tsuki — Qwen4-35B-A3B Full-40L Method-B Dream, HOSTED on the live SmallTide engine");
    eprintln!("  Model:   {}", engine.model_dir.display());
    eprintln!("  Borrowing the server's dense weights, expert pool + pager and KV pool (no second model copy)");
    eprintln!("========================================================================");

    let same_dir = |a: &Path, b: &Path| match (a.canonicalize(), b.canonicalize()) {
        (Ok(x), Ok(y)) => x == y,
        _ => a == b,
    };
    if !same_dir(&args.model_dir, &engine.model_dir) {
        return Err(format!(
            "hosted dream: --model-dir {} is not the model this server is serving ({})",
            args.model_dir.display(),
            engine.model_dir.display()
        )
        .into());
    }
    let max_fit = engine.max_seq().saturating_sub(64);
    if args.max_seq_len > max_fit {
        eprintln!(
            "[qwen4-dream] hosted: --max-seq-len {} -> {} (server SMALLTIDE_MAX_SEQ={})",
            args.max_seq_len,
            max_fit,
            engine.max_seq()
        );
        args.max_seq_len = max_fit;
    }

    // The dream must see base + `--init-overlay`. If the server is serving something else, switch
    // for the duration of the dream and switch back afterwards.
    let served = engine.weights.overlay_path.clone();
    let want: Option<String> = args
        .init_overlay
        .as_ref()
        .filter(|p| p.exists())
        .map(|p| p.display().to_string());
    let same_overlay = match (&served, &want) {
        (None, None) => true,
        (Some(a), Some(b)) => same_dir(Path::new(a), Path::new(b)),
        _ => false,
    };
    if !same_overlay {
        eprintln!(
            "[qwen4-dream] hosted: server serves overlay {:?} but the dream starts from {:?}; switching for the dream",
            served, want
        );
        engine.reload_overlay(Some(want.as_deref().unwrap_or("none")))?;
    }

    let (used_start, _) = backend.resident_vram_info().unwrap_or((0, 0));
    engine.hosted_dream_begin()?;
    let mark = backend.alloc_mark();
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run_dream_qwen4_core(args, engine, &backend, t_total, true, false)
    }));
    let st = engine.hosted_dream_end();

    // Free whatever the dream still holds (error / early-return paths), leaving alone what the engine
    // itself allocated meanwhile (KV growth, expert-pool resizes under VRAM pressure).
    let engine_ranges = st.as_ref().map(|s| s.engine_alloc_ranges.clone()).unwrap_or_default();
    let mut swept = 0usize;
    let mut swept_bytes = 0usize;
    let mut engine_kept_bytes = 0usize;
    for buf in backend.device_bufs_since(mark) {
        if engine_ranges.iter().any(|&(lo, hi)| buf.id >= lo && buf.id < hi) {
            engine_kept_bytes += buf.size_bytes;
            continue;
        }
        swept += 1;
        swept_bytes += buf.size_bytes;
        let _ = backend.free_device(buf);
    }
    let (used_end, _) = backend.resident_vram_info().unwrap_or((0, 0));
    if swept > 0 {
        eprintln!(
            "[qwen4-dream] hosted: released {} leftover dream buffer(s) ({:.1} MiB)",
            swept,
            swept_bytes as f64 / 1048576.0
        );
    }
    if !same_overlay {
        engine.reload_overlay(Some(served.as_deref().unwrap_or("none")))?;
    }

    let mut summary = match res {
        Ok(r) => r?,
        Err(p) => {
            let msg = p
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_else(|| "panic".to_string());
            return Err(format!("hosted dream panicked: {msg}").into());
        }
    };
    if let (Some(st), Some(obj)) = (st, summary.as_object_mut()) {
        let ps = &engine.pager.stats;
        let s0 = &st.stats_start;
        let pool_end = engine.pager.vram_cap + engine.pager.ring_cap;
        let hosted = serde_json::json!({
            "second_model_copy": false,
            "process_vram_gib_before": used_start as f64 / 1073741824.0,
            "process_vram_gib_after": used_end as f64 / 1073741824.0,
            "expert_pool_slots_before": st.pool_slots_start,
            "expert_pool_slots_after": pool_end,
            "experts_all_resident": engine.pager.all_resident,
            "vram_hits": ps.vram_hits.saturating_sub(s0.vram_hits),
            "ram_rescues": ps.ram_rescues.saturating_sub(s0.ram_rescues),
            "nvme_rescues": ps.nvme_rescues.saturating_sub(s0.nvme_rescues),
            "rescues_skipped": ps.rescues_skipped.saturating_sub(s0.rescues_skipped),
            "leftover_buffers_released": swept,
            "engine_side_new_buffers_mib": engine_kept_bytes as f64 / 1048576.0,
        });
        eprintln!("[qwen4-dream] hosted: {hosted}");
        obj.insert("hosted".to_string(), hosted.clone());
        // Keep the on-disk summary in step with the reply.
        let summary_path = args.out_overlay.with_file_name("summary.json");
        if summary_path.exists() {
            let _ = std::fs::write(&summary_path, serde_json::to_string_pretty(&summary)?);
        }
    }
    Ok(summary)
}

/// The dream itself, on an engine that is already loaded: `hosted = false` for the standalone
/// process (own BF16 engine), `true` on a live server's engine (see `run_dream_qwen4_hosted`).
fn run_dream_qwen4_core(
    args: &DreamArgs,
    engine: &mut Qwen4Engine<CudaBackend>,
    backend: &Arc<CudaBackend>,
    t_total: Instant,
    hosted: bool,
    gpu_overlay_loaded: bool,
) -> Result<Value, Box<dyn std::error::Error>> {
    let backend: &CudaBackend = backend;
    // The GPU weights already hold the earlier overlay in hosted mode (the server loaded it) and
    // when the standalone engine merged it itself (FP8 dense weights).
    let patch_gpu = !hosted && !gpu_overlay_loaded;
    let tok = load_qwen4_tokenizer(&args.model_dir)?;
    let (used_b1, _) = backend.resident_vram_info().unwrap_or((0, 0));

    let n_layers = engine.cfg.num_hidden_layers;
    let h = engine.cfg.hidden_size;
    let c = engine.cfg.hc_count;
    let hc_h = engine.cfg.hc_hidden_size();
    let inter = engine.cfg.moe_intermediate_size;
    let vocab = engine.cfg.vocab_size;
    let eps = engine.cfg.rms_norm_eps;
    let stream = engine.compute_stream;

    // 2. Load Host RAM lm_head + per-layer VJP metadata (mlp_hc_norm, router_f32, base target BF16)
    eprintln!("[qwen4-dream] Loading Host RAM lm_head & per-layer VJP metadata...");
    let t_meta = Instant::now();
    let host_unembed = HostUnembedBf16::load_from_sharded(&args.model_dir, "lm_head.weight", vocab, h)?;
    let mut st = ShardedSafetensors::open(&args.model_dir)?;
    let final_hc_norm_w =
        load_tensor_f32(&mut st, "model.language_model.hyper_connection_mixer.hc_norm.weight")?;
    let mut mlp_hc_norms: Vec<Vec<f32>> = Vec::with_capacity(n_layers);
    let mut router_f32_host: Vec<Vec<f32>> = Vec::with_capacity(n_layers);
    let mut layer_meta: Vec<Q4LayerHostMeta> = Vec::with_capacity(n_layers);

    let init_ov = if let Some(ref p) = args.init_overlay {
        if p.exists() {
            Some(load_overlay_safetensors(p)?)
        } else {
            eprintln!(
                "[qwen4-dream] WARNING: --init-overlay {} does not exist; dreaming from the base weights.",
                p.display()
            );
            None
        }
    } else {
        None
    };

    // `--canary-ref-base` / `--max-base-can-kl`: keep the base and the overlaid copy of every
    // target the earlier overlay touched, so Phase 0 can measure the canary references on the base
    // weights and then put the overlaid weights back.
    let want_base_ref = args.canary_ref_base || args.max_base_can_kl > 0.0;
    let ref_base = want_base_ref && init_ov.is_some() && patch_gpu;
    if want_base_ref && init_ov.is_some() && !patch_gpu {
        eprintln!(
            "[qwen4-dream] WARNING: --canary-ref-base / --max-base-can-kl needs the standalone BF16 engine; the canary references come from the overlaid weights."
        );
    }
    let mut ref_swaps = Vec::new(); // (layer, role, base weights, overlaid weights)

    for l in 0..n_layers {
        let lp = format!("model.language_model.layers.{l}");
        mlp_hc_norms.push(load_tensor_f32(&mut st, &format!("{lp}.mlp_hyper_connection.hc_norm.weight"))?);
        router_f32_host.push(load_tensor_f32(&mut st, &format!("{lp}.mlp.gate.weight"))?);

        let attn_key = engine.dream_target_key(l, QWEN4_ROLE_ATTN_OUT);
        let sh_key = engine.dream_target_key(l, QWEN4_ROLE_SHARED_DOWN);
        let mut attn_bf16 = load_tensor_bf16(&mut st, &attn_key)?;
        let mut sh_bf16 = load_tensor_bf16(&mut st, &sh_key)?;

        // Apply --init-overlay (multi-night continuation!) directly to both host BF16 & GPU weights
        if let Some(ref prev) = init_ov {
            if let Some((rk, in_f, out_f, a, b)) = prev.get(&attn_key) {
                let ad = LowRankAdapter {
                    key: attn_key.clone(),
                    layer_idx: l,
                    role: TargetRole::Qwen4AttnOut,
                    out_f: *out_f,
                    in_f: *in_f,
                    rank: *rk,
                    a: a.clone(),
                    b: b.clone(),
                };
                let base_w = ref_base.then(|| attn_bf16.clone());
                attn_bf16 = apply_lowrank_to_bf16(&attn_bf16, &ad, 1.0);
                if let Some(bw) = base_w {
                    ref_swaps.push((l, QWEN4_ROLE_ATTN_OUT, bw, attn_bf16.clone()));
                }
                if patch_gpu {
                    engine.patch_layer_bf16(l, QWEN4_ROLE_ATTN_OUT, &attn_bf16)?;
                }
            }
            if let Some((rk, in_f, out_f, a, b)) = prev.get(&sh_key) {
                let ad = LowRankAdapter {
                    key: sh_key.clone(),
                    layer_idx: l,
                    role: TargetRole::Qwen4SharedDown,
                    out_f: *out_f,
                    in_f: *in_f,
                    rank: *rk,
                    a: a.clone(),
                    b: b.clone(),
                };
                let base_w = ref_base.then(|| sh_bf16.clone());
                sh_bf16 = apply_lowrank_to_bf16(&sh_bf16, &ad, 1.0);
                if let Some(bw) = base_w {
                    ref_swaps.push((l, QWEN4_ROLE_SHARED_DOWN, bw, sh_bf16.clone()));
                }
                if patch_gpu {
                    engine.patch_layer_bf16(l, QWEN4_ROLE_SHARED_DOWN, &sh_bf16)?;
                }
            }
        }

        // Experimental `v_proj` target (QSA layers): loaded only when asked for, or when the prior
        // overlay already carries a `v_proj` delta (so a continued run starts from the served weights).
        let mut v_key: Option<String> = None;
        let mut v_norm = 0.0f32;
        if matches!(engine.cfg.layer_kinds[l], Qwen4LayerKind::FullAttention) {
            let vk = engine.dream_target_key(l, QWEN4_ROLE_ATTN_VALUE);
            let prev_v = init_ov.as_ref().and_then(|m| m.get(&vk));
            if args.attn_value_targets || prev_v.is_some() {
                let mut v_bf16 = load_tensor_bf16(&mut st, &vk)?;
                if let Some((rk, in_f, out_f, a, b)) = prev_v {
                    let ad = LowRankAdapter {
                        key: vk.clone(),
                        layer_idx: l,
                        role: TargetRole::Qwen4AttnValue,
                        out_f: *out_f,
                        in_f: *in_f,
                        rank: *rk,
                        a: a.clone(),
                        b: b.clone(),
                    };
                    let base_w = ref_base.then(|| v_bf16.clone());
                    v_bf16 = apply_lowrank_to_bf16(&v_bf16, &ad, 1.0);
                    if let Some(bw) = base_w {
                        ref_swaps.push((l, QWEN4_ROLE_ATTN_VALUE, bw, v_bf16.clone()));
                    }
                    if patch_gpu {
                    engine.patch_layer_bf16(l, QWEN4_ROLE_ATTN_VALUE, &v_bf16)?;
                }
                }
                v_norm = bf16_frobenius_norm(&v_bf16);
                v_key = Some(vk);
            }
        }

        // Experimental gate / query target, under the same rule.
        let mut pre_key: Option<String> = None;
        let mut pre_norm = 0.0f32;
        {
            let pk = engine.dream_target_key(l, QWEN4_ROLE_ATTN_PRE);
            let prev_p = init_ov.as_ref().and_then(|m| m.get(&pk));
            let is_gdn = matches!(engine.cfg.layer_kinds[l], Qwen4LayerKind::LinearAttention);
            let wanted = args.attn_gate_targets || (args.attn_query_targets && !is_gdn);
            if wanted || prev_p.is_some() {
                let mut p_bf16 = load_tensor_bf16(&mut st, &pk)?;
                if let Some((rk, in_f, out_f, a, b)) = prev_p {
                    let ad = LowRankAdapter {
                        key: pk.clone(),
                        layer_idx: l,
                        role: TargetRole::Qwen4AttnPre,
                        out_f: *out_f,
                        in_f: *in_f,
                        rank: *rk,
                        a: a.clone(),
                        b: b.clone(),
                    };
                    let base_w = ref_base.then(|| p_bf16.clone());
                    p_bf16 = apply_lowrank_to_bf16(&p_bf16, &ad, 1.0);
                    if let Some(bw) = base_w {
                        ref_swaps.push((l, QWEN4_ROLE_ATTN_PRE, bw, p_bf16.clone()));
                    }
                    if patch_gpu {
                        engine.patch_layer_bf16(l, QWEN4_ROLE_ATTN_PRE, &p_bf16)?;
                    }
                }
                pre_norm = bf16_frobenius_norm(&p_bf16);
                pre_key = wanted.then_some(pk);
            }
        }

        let attn_norm = bf16_frobenius_norm(&attn_bf16);
        let sh_norm = bf16_frobenius_norm(&sh_bf16);
        layer_meta.push(Q4LayerHostMeta {
            attn_key,
            sh_key,
            attn_bf16,
            sh_bf16,
            attn_norm,
            sh_norm,
            v_key,
            v_norm,
            pre_key,
            pre_norm,
        });
    }
    eprintln!(
        "[qwen4-dream] Host metadata ready in {:.2}s (init_overlay={})",
        t_meta.elapsed().as_secs_f64(),
        init_ov.as_ref().map_or(0, |m| m.len())
    );

    // 3. Load Canaries + Training Sequences (RLVR, OPSD v2, or Hybrid!)
    let mut canaries = load_qwen4_canaries(&args.base_eval_json, &tok, args.max_seq_len);
    eprintln!("[qwen4-dream] Canaries loaded: {}", canaries.len());

    let mut seqs: Vec<Q4Seq> = Vec::new();
    let want_opsd = args.opsd_tasks_jsonl.is_some();
    let want_rlvr = !want_opsd || args.hybrid_rlvr;

    if want_rlvr && args.rollouts_jsonl.exists() {
        let raw_rows = load_jsonl(&args.rollouts_jsonl)?;
        let mut by_task: BTreeMap<String, Vec<Value>> = BTreeMap::new();
        for r in raw_rows {
            let tid = r
                .get("task_id")
                .or_else(|| r.get("id"))
                .and_then(|x| x.as_str())
                .unwrap_or("unknown")
                .to_string();
            if let Some(samples) = r.get("samples").and_then(|x| x.as_array()) {
                let p_msgs = r.get("messages").cloned();
                let p_tools = r.get("tools").cloned();
                for sm in samples {
                    let mut obj = sm.clone();
                    if let Some(map) = obj.as_object_mut() {
                        map.entry("task_id".to_string()).or_insert_with(|| Value::String(tid.clone()));
                        if !map.contains_key("messages") {
                            if let Some(ref pm) = p_msgs {
                                map.insert("messages".to_string(), pm.clone());
                            }
                        }
                        if !map.contains_key("tools") {
                            if let Some(ref pt) = p_tools {
                                map.insert("tools".to_string(), pt.clone());
                            }
                        }
                    }
                    by_task.entry(tid.clone()).or_default().push(obj);
                }
            } else {
                by_task.entry(tid).or_default().push(r);
            }
        }
        let mut task_defs: HashMap<String, Value> = HashMap::new();
        if args.night1_tasks_jsonl.exists() {
            if let Ok(trows) = load_jsonl(&args.night1_tasks_jsonl) {
                for t in trows {
                    if let Some(id) = t.get("id").or_else(|| t.get("task_id")).and_then(|x| x.as_str()) {
                        task_defs.insert(id.to_string(), t);
                    }
                }
            }
        }
        for (tid, group) in &by_task {
            // Preserve exact zero-sum group centering!
            // If non-truncated rollouts already have reward variance, use only those (clean logic signal).
            // Otherwise, if failures are due to max_tokens truncation, keep all rollouts with 0.5x weight
            // so the model still learns concise reasoning without dominating logic gradients.
            let non_trunc: Vec<&Value> = group
                .iter()
                .filter(|g| g.get("finish_reason").and_then(|x| x.as_str()) != Some("length"))
                .collect();
            let calc_reffs = |slice: &[&Value]| -> Vec<f32> {
                slice
                    .iter()
                    .map(|g| {
                        let passed = g.get("passed").and_then(|x| x.as_bool()).unwrap_or(false);
                        let rew = g.get("reward").and_then(|x| x.as_f64()).unwrap_or(if passed { 1.0 } else { 0.0 }) as f32;
                        0.5 * (if passed { 1.0 } else { 0.0 }) + 0.5 * rew
                    })
                    .collect()
            };
            let nt_reffs = calc_reffs(&non_trunc);
            let nt_has_var = if nt_reffs.len() >= 2 {
                let mn = nt_reffs.iter().copied().fold(f32::INFINITY, f32::min);
                let mx = nt_reffs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                (mx - mn) > 0.1
            } else {
                false
            };
            let (active_group, reffs, trunc_scale): (Vec<&Value>, Vec<f32>, f32) = if nt_has_var {
                (non_trunc, nt_reffs, 1.0)
            } else {
                let all_refs: Vec<&Value> = group.iter().collect();
                let all_reffs = calc_reffs(&all_refs);
                let has_trunc = all_refs.iter().any(|g| g.get("finish_reason").and_then(|x| x.as_str()) == Some("length"));
                (all_refs, all_reffs, if has_trunc { 0.5 } else { 1.0 })
            };
            let mu = reffs.iter().sum::<f32>() / (reffs.len().max(1) as f32);
            let tdef = task_defs.get(tid);
            for (g, &reff) in active_group.iter().zip(reffs.iter()) {
                let adv = (reff - mu) * trunc_scale;
                // `"anchor": true`: not scored, only kept as "do not change this answer".
                let is_anchor = g.get("anchor").and_then(|x| x.as_bool()).unwrap_or(false);
                let adv = if is_anchor { 0.0 } else { adv };
                if adv.abs() < 0.05 && !is_anchor {
                    continue;
                }
                let msgs = g
                    .get("messages")
                    .and_then(|x| x.as_array())
                    .or_else(|| tdef.and_then(|t| t.get("messages")).and_then(|x| x.as_array()))
                    .cloned()
                    .unwrap_or_default();
                if msgs.is_empty() {
                    continue;
                }
                let tools = g
                    .get("tools")
                    .and_then(|x| x.as_array())
                    .or_else(|| tdef.and_then(|t| t.get("tools")).and_then(|x| x.as_array()))
                    .cloned()
                    .unwrap_or_default();
                let rc = g.get("reasoning_content").and_then(|x| x.as_str()).unwrap_or("");
                let content = g.get("content").and_then(|x| x.as_str()).unwrap_or("");
                let tcs = g.get("tool_calls").and_then(|x| x.as_array()).cloned().unwrap_or_default();
                let Some((p_ids, f_ids)) =
                    fit_qwen4_sequence(&tok, &msgs, &tools, rc, content, &tcs, None, args.max_seq_len)
                else {
                    continue;
                };
                seqs.push(Q4Seq {
                    task_id: tid.clone(),
                    is_opsd: false,
                    is_tool: !tools.is_empty(),
                    passed: g.get("passed").and_then(|x| x.as_bool()).unwrap_or(false),
                    r_eff: reff,
                    group_mu: mu,
                    p_len: p_ids.len(),
                    ids: f_ids,
                    teacher_ids: Vec::new(),
                    control_ids: Vec::new(),
                    control_p_len: 0,
                    teacher_p_len: 0,
                    teacher_top_ids: Vec::new(),
                    teacher_top_probs: Vec::new(),
                    lesson: Vec::new(),
                    other_w: 1.0,
                    gain_clip: 0.5,
                    stiff: if g.get("twin").and_then(|x| x.as_bool()).unwrap_or(false) { args.twin_weight } else { 1.0 },
                    base_teacher_kl: Vec::new(),
                    adv,
                    logps: Vec::new(),
                    weights: Vec::new(),
                    anchor_weights: Vec::new(),
                    token_advs: Vec::new(),
                    dh_top: Vec::new(),
                    critic_feats: Vec::new(),
                });
            }
        }
    }

    // Load OPSD episodes (+ optional experience replay)
    let mut opsd_paths = Vec::new();
    if let Some(ref p) = args.opsd_tasks_jsonl {
        opsd_paths.push(p.clone());
    }
    if let Some(ref p) = args.replay_opsd_jsonl {
        if p.exists() {
            opsd_paths.push(p.clone());
        }
    }
    // (sequence index, messages, tools, expected tool) of every OPSD episode, and its (kind, note).
    let mut ctrl_src: Vec<(usize, Vec<Value>, Vec<Value>, Option<String>)> = Vec::new();
    let mut ctrl_notes: Vec<(String, String)> = Vec::new();
    for op_path in &opsd_paths {
        let rows = load_jsonl(op_path)?;
        for t in rows {
            let tid = t.get("id").and_then(|x| x.as_str()).unwrap_or("opsd").to_string();
            let msgs = t.get("messages").and_then(|x| x.as_array()).cloned().unwrap_or_default();
            let tools = t.get("tools").and_then(|x| x.as_array()).cloned().unwrap_or_default();
            let Some(obs) = t.get("observed_response") else {
                continue;
            };
            let rc = obs.get("reasoning_content").and_then(|x| x.as_str()).unwrap_or("");
            let content = obs.get("content").and_then(|x| x.as_str()).unwrap_or("");
            let tcs = obs.get("tool_calls").and_then(|x| x.as_array()).cloned().unwrap_or_default();
            let exp_tool = t.get("expected_tool").and_then(|x| x.as_str());
            let kind = t.get("episode_kind").and_then(|x| x.as_str()).unwrap_or("");
            let is_failed = matches!(kind, "tool_failure" | "loop_retry_abort");
            let is_praised = kind == "praised";
            // Per-episode weight from the distiller (clear reward -> higher). Capped so that one
            // episode, even a wrongly labelled one, never pulls hard.
            let w = (t.get("dream_weight").and_then(|x| x.as_f64()).unwrap_or(1.0) as f32).clamp(0.0, QWEN4_MAX_EPISODE_WEIGHT);
            if w <= 0.0 {
                continue;
            }

            let is_recovery = matches!(kind, "user_correction" | "tool_recovery");
            let recovery_t1_msgs = if is_recovery && !tcs.is_empty() {
                turn1_prefix_messages(&msgs)
            } else {
                None
            };
            let eff_msgs: &[Value] = recovery_t1_msgs.as_deref().unwrap_or(&msgs);
            let (eff_rc, eff_content) = if recovery_t1_msgs.is_some() {
                // Multi-turn correction/recovery: strip the failed turn + spoiler error/correction
                // message and train direct Turn-1 tool-call recall with the hindsight note in
                // teacher only (otherwise student already sees the answer in the prompt -> 0 grad).
                ("", "")
            } else {
                (rc, content)
            };

            let Some((p_ids, f_ids)) =
                fit_qwen4_sequence(&tok, eff_msgs, &tools, eff_rc, eff_content, &tcs, exp_tool, args.max_seq_len)
            else {
                continue;
            };
            let resp_ids = &f_ids[p_ids.len()..];
            if is_failed {
                // OPSD v2: failed trajectories use teacher-guided token-level Reverse-KL suppression
                // whenever a hindsight note / lesson exists (suppressing only the tokens the teacher
                // disagrees with, rather than punishing the entire response uniformly).
                let teacher_opt = build_clean_teacher_messages_q4(eff_msgs, &t).and_then(|t_msgs| {
                    let (tp_ids, _) = fit_qwen4_sequence(
                        &tok,
                        &t_msgs,
                        &tools,
                        "",
                        "",
                        &[],
                        exp_tool,
                        args.max_seq_len - resp_ids.len().min(args.max_seq_len / 2),
                    )?;
                    if tp_ids.len() + resp_ids.len() > args.max_seq_len {
                        return None;
                    }
                    let mut t_full = tp_ids.clone();
                    t_full.extend_from_slice(resp_ids);
                    Some((tp_ids.len(), t_full))
                });
                let has_teacher = teacher_opt.is_some();
                let (tp_len, t_full) = teacher_opt.unwrap_or((0, Vec::new()));
                seqs.push(Q4Seq {
                    task_id: tid,
                    is_opsd: has_teacher,
                    is_tool: !tools.is_empty(),
                    passed: false,
                    r_eff: 0.0,
                    group_mu: 0.35 * args.opsd_weight * w,
                    p_len: p_ids.len(),
                    ids: f_ids,
                    teacher_ids: t_full,
                    control_ids: Vec::new(),
                    control_p_len: 0,
                    teacher_p_len: tp_len,
                    teacher_top_ids: Vec::new(),
                    teacher_top_probs: Vec::new(),
                    lesson: Vec::new(),
                    other_w: 1.0,
                    gain_clip: 0.5,
                    stiff: 1.0,
                    base_teacher_kl: Vec::new(),
                    adv: -0.35 * args.opsd_weight * w,
                    logps: Vec::new(),
                    weights: Vec::new(),
                    anchor_weights: Vec::new(),
                    token_advs: Vec::new(),
                    dh_top: Vec::new(),
                    critic_feats: Vec::new(),
                });
            } else if let Some(t_msgs) = build_clean_teacher_messages_q4(eff_msgs, &t) {
                // OPSD Forward-KL: includes praised episodes whenever a hindsight_note or lesson
                // is present, so the update follows teacher divergence rather than 1-sample REINFORCE.
                let Some((tp_ids, _)) =
                    fit_qwen4_sequence(&tok, &t_msgs, &tools, "", "", &[], exp_tool, args.max_seq_len - resp_ids.len().min(args.max_seq_len / 2))
                else {
                    continue;
                };
                if tp_ids.len() + resp_ids.len() > args.max_seq_len {
                    continue;
                }
                // For focused OPSD on tool_success episodes with reasoning: also build a No-Spoiler
                // Direct Tool-Call Twin (`rc = ""`, `tcs`) so `<think>` mentioning the answer cannot
                // zero out the student->teacher gradient on `<tool_call>` arguments, while `other`
                // twins anchor `<tool_call>` space in Woodbury `G`.
                let want_twin = args.style_share < 1.0 && recovery_t1_msgs.is_none() && !eff_rc.is_empty() && !tcs.is_empty();
                let twin_built = if want_twin {
                    fit_qwen4_sequence(&tok, eff_msgs, &tools, "", "", &tcs, exp_tool, args.max_seq_len)
                        .and_then(|(dp_ids, df_ids)| {
                            let d_resp = &df_ids[dp_ids.len()..];
                            let (dtp_ids, _) = fit_qwen4_sequence(
                                &tok,
                                &t_msgs,
                                &tools,
                                "",
                                "",
                                &[],
                                exp_tool,
                                args.max_seq_len - d_resp.len().min(args.max_seq_len / 2),
                            )?;
                            if dtp_ids.len() + d_resp.len() > args.max_seq_len {
                                return None;
                            }
                            let mut dt_full = dtp_ids.clone();
                            dt_full.extend_from_slice(d_resp);
                            Some((dp_ids.len(), df_ids, dtp_ids.len(), dt_full))
                        })
                } else {
                    None
                };
                let main_scale = if twin_built.is_some() { 0.50f32 } else { 1.0f32 };
                let mut t_full = tp_ids.clone();
                t_full.extend_from_slice(resp_ids);
                ctrl_src.push((seqs.len(), eff_msgs.to_vec(), tools.clone(), exp_tool.map(str::to_string)));
                ctrl_notes.push((kind.to_string(), teacher_notes_q4(&t).unwrap_or_default()));
                seqs.push(Q4Seq {
                    task_id: tid.clone(),
                    is_opsd: true,
                    is_tool: !tools.is_empty(),
                    passed: true,
                    r_eff: 1.0,
                    group_mu: 0.0,
                    p_len: p_ids.len(),
                    ids: f_ids,
                    teacher_p_len: tp_ids.len(),
                    teacher_ids: t_full,
                    control_ids: Vec::new(),
                    control_p_len: 0,
                    teacher_top_ids: Vec::new(),
                    teacher_top_probs: Vec::new(),
                    lesson: Vec::new(),
                    other_w: 1.0,
                    gain_clip: 0.5,
                    stiff: 1.0,
                    base_teacher_kl: Vec::new(),
                    adv: args.opsd_weight * w * main_scale,
                    logps: Vec::new(),
                    weights: Vec::new(),
                    anchor_weights: Vec::new(),
                    token_advs: Vec::new(),
                    dh_top: Vec::new(),
                    critic_feats: Vec::new(),
                });
                if let Some((dp_len, df_ids, dtp_len, dt_full)) = twin_built {
                    ctrl_src.push((seqs.len(), eff_msgs.to_vec(), tools.clone(), exp_tool.map(str::to_string)));
                    ctrl_notes.push((kind.to_string(), teacher_notes_q4(&t).unwrap_or_default()));
                    seqs.push(Q4Seq {
                        task_id: format!("{tid}#tc"),
                        is_opsd: true,
                        is_tool: !tools.is_empty(),
                        passed: true,
                        r_eff: 1.0,
                        group_mu: 0.0,
                        p_len: dp_len,
                        ids: df_ids,
                        teacher_p_len: dtp_len,
                        teacher_ids: dt_full,
                        control_ids: Vec::new(),
                        control_p_len: 0,
                        teacher_top_ids: Vec::new(),
                        teacher_top_probs: Vec::new(),
                        lesson: Vec::new(),
                        other_w: 1.0,
                    gain_clip: 0.5,
                    stiff: 1.0,
                        base_teacher_kl: Vec::new(),
                        adv: args.opsd_weight * w * 0.75,
                        logps: Vec::new(),
                        weights: Vec::new(),
                        anchor_weights: Vec::new(),
                        token_advs: Vec::new(),
                        dh_top: Vec::new(),
                        critic_feats: Vec::new(),
                    });
                }
            } else if is_praised {
                // Fallback when a praised turn carries neither hindsight_note nor distilled_skill.
                seqs.push(Q4Seq {
                    task_id: tid,
                    is_opsd: false,
                    is_tool: !tools.is_empty(),
                    passed: true,
                    r_eff: 1.0,
                    group_mu: 1.0 - 0.35 * args.opsd_weight * w,
                    p_len: p_ids.len(),
                    ids: f_ids,
                    teacher_ids: Vec::new(),
                    control_ids: Vec::new(),
                    control_p_len: 0,
                    teacher_p_len: 0,
                    teacher_top_ids: Vec::new(),
                    teacher_top_probs: Vec::new(),
                    lesson: Vec::new(),
                    other_w: 1.0,
                    gain_clip: 0.5,
                    stiff: 1.0,
                    base_teacher_kl: Vec::new(),
                    adv: 0.35 * args.opsd_weight * w,
                    logps: Vec::new(),
                    weights: Vec::new(),
                    anchor_weights: Vec::new(),
                    token_advs: Vec::new(),
                    dh_top: Vec::new(),
                    critic_feats: Vec::new(),
                });
            }
        }
    }

    if args.teacher_contrast {
        for ((si, msgs, tools, exp_tool), pick) in ctrl_src.iter().zip(pick_control_notes(&ctrl_notes)) {
            let note = pick.map_or("- Handle the request as usual.", |j| ctrl_notes[j].1.as_str());
            let seq = &mut seqs[*si];
            let resp = &seq.ids[seq.p_len..];
            let c_msgs = append_teacher_notes_q4(msgs, note);
            let room = args.max_seq_len - resp.len().min(args.max_seq_len / 2);
            if let Some((cp_ids, _)) = fit_qwen4_sequence(&tok, &c_msgs, tools, "", "", &[], exp_tool.as_deref(), room) {
                if cp_ids.len() + resp.len() <= args.max_seq_len {
                    let mut c_full = cp_ids;
                    seq.control_p_len = c_full.len();
                    c_full.extend_from_slice(resp);
                    seq.control_ids = c_full;
                }
            }
        }
    }

    if args.attn_value_targets && args.value_check > 0 && seqs.len() > args.value_check {
        // `--value-check N`: an evenly spaced small batch (keeps +adv / -adv rollouts of several tasks).
        let n = args.value_check;
        let stride = seqs.len() as f64 / n as f64;
        let keep: Vec<usize> = (0..n).map(|j| ((j as f64 * stride) as usize).min(seqs.len() - 1)).collect();
        let mut idx = 0usize;
        seqs.retain(|_| {
            let k = keep.contains(&idx);
            idx += 1;
            k
        });
    }
    if seqs.is_empty() {
        return Err("No usable training sequences found for Qwen4 dream!".into());
    }
    let total_train_toks: usize = seqs.iter().map(|s| s.ids.len() - s.p_len).sum();
    let total_ctx_toks: usize = seqs.iter().map(|s| s.ids.len()).sum();
    let max_resp_rows = seqs
        .iter()
        .map(|s| s.ids.len() - s.p_len)
        .chain(canaries.iter().map(|c| c.ids.len() - c.p_len))
        .max()
        .unwrap_or(1)
        .max(1);
    eprintln!(
        "[qwen4-dream] Loaded {} sequences ({} RLVR, {} OPSD, {} total ctx tokens / {} response tokens, max_resp={})",
        seqs.len(),
        seqs.iter().filter(|s| !s.is_opsd).count(),
        seqs.iter().filter(|s| s.is_opsd).count(),
        total_ctx_toks,
        total_train_toks,
        max_resp_rows
    );

    // 4. Build symmetric 80 targets across all 40 layers (ZERO Coda bias!)
    let rank = args.rank.max(4);
    let k_sk_q = (rank * 2).clamp(48, 64);
    let mut targets: Vec<Q4TargetSpec> = Vec::with_capacity(n_layers * 2);
    for l in 0..n_layers {
        let attn_in = match engine.cfg.layer_kinds[l] {
            Qwen4LayerKind::LinearAttention => engine.cfg.linear_num_value_heads * engine.cfg.linear_value_head_dim,
            Qwen4LayerKind::FullAttention => engine.cfg.num_attention_heads * engine.cfg.head_dim,
        };
        let r0_a = args.r0.min(attn_in / 4);
        let r0_s = args.r0.min(inter / 4);
        targets.push(Q4TargetSpec {
            layer_idx: l,
            role: QWEN4_ROLE_ATTN_OUT,
            out_f: h,
            in_f: attn_in,
            r0: r0_a,
            k_sk: (r0_a + 16).max(k_sk_q),
            key: layer_meta[l].attn_key.clone(),
        });
        targets.push(Q4TargetSpec {
            layer_idx: l,
            role: QWEN4_ROLE_SHARED_DOWN,
            out_f: h,
            in_f: inter,
            r0: r0_s,
            k_sk: (r0_s + 16).max(k_sk_q),
            key: layer_meta[l].sh_key.clone(),
        });
    }
    let pre_on = args.attn_gate_targets || args.attn_query_targets;
    let n_main_targets = targets.len();
    if args.attn_gate_targets && engine.cfg.gdn_use_silu_gate {
        return Err("--attn-gate-targets supports only the sigmoid output gate (output_gate_type=sigmoid)".into());
    }
    let pre_zf = engine.cfg.num_attention_heads * engine.cfg.head_dim;
    for l in 0..n_layers {
        if let Some(pk) = layer_meta[l].pre_key.as_ref() {
            let r0_p = args.r0.min(h / 4);
            let is_gdn = matches!(engine.cfg.layer_kinds[l], Qwen4LayerKind::LinearAttention);
            targets.push(Q4TargetSpec {
                layer_idx: l,
                role: QWEN4_ROLE_ATTN_PRE,
                out_f: if is_gdn { 4096 } else { pre_zf * 2 },
                in_f: h,
                r0: r0_p,
                k_sk: (r0_p + 16).max(k_sk_q),
                key: pk.clone(),
            });
        }
    }
    let max_out_f = targets.iter().map(|t| t.out_f).max().unwrap_or(h).max(h);
    let max_g_cols = targets.iter().map(|t| t.k_sk).max().unwrap_or(80).max(k_sk_q);

    // Allocate compact reusable GPU scratch (`O(1)` VRAM!)
    let usc = engine.alloc_dream_unembed_scratch(128)?;
    // Standalone: the engine was loaded with the dream's own chunk size. Hosted: at most 256 rows.
    let eval_chunk = if hosted { 256 } else { engine.prefill_chunk }.min(engine.prefill_chunk).min(engine.sc.max_rows);
    let relay_chunk = if args.relay_chunk == 0 { eval_chunk } else { args.relay_chunk }.clamp(16, eval_chunk.max(16));
    let sketch_chunk = eval_chunk;
    let b = &*backend;
    let d_x_buf = b.alloc_device(sketch_chunk * 4096 * 4)?;
    let d_tmp_proj = b.alloc_device(sketch_chunk * max_g_cols * 4)?;
    let d_g_rand = b.alloc_device(max_resp_rows * max_g_cols * 4)?;
    let d_dy_buf = b.alloc_device(relay_chunk * max_out_f * 4)?;
    let d_sh_act = b.alloc_device(relay_chunk * inter * 4)?;
    let d_sh_mid = b.alloc_device(relay_chunk * inter * 4)?;
    let d_sh_dx = b.alloc_device(relay_chunk * h * 4)?;
    let w_tmp_elems = (h * inter).max(engine.cfg.num_experts * h).max(h * 4096);
    let d_w_tmp = b.alloc_device(w_tmp_elems * 4)?;
    let d_moe_gu = b.alloc_device(relay_chunk * 8 * 2 * inter * 4)?;
    // `[rows * 8 pairs, TSUKI_ALIGN_STRIDE = 16]` f32: the MoE VJP kernels index 16 floats per pair.
    // (This was sized for 8 per pair, so chunks above 128 rows wrote up to 64 KiB past the end.)
    let d_moe_align = b.alloc_device(relay_chunk * 8 * 16 * 4)?;
    let d_moe_gx_pair = b.alloc_device(relay_chunk * 8 * h * 4)?;
    let neg_logits_host = vec![-20.0f32; relay_chunk * engine.cfg.num_experts];
    let d_moe_neg_logits = alloc_upload_f32(b, &neg_logits_host, stream)?;
    let d_moe_dx = b.alloc_device(relay_chunk * h * 4)?;
    let d_moe_x = b.alloc_device(relay_chunk * h * 4)?;
    let d_moe_route = b.alloc_device(relay_chunk * 16 * 4)?;
    let pinned_stage = b.alloc_pinned((relay_chunk * 4096 * 4).max(8 * 1024 * 1024))?;

    let mut layer_targets: Vec<Vec<Qwen4TargetSlot>> = (0..n_layers).map(|_| Vec::new()).collect();
    for ts in &targets {
        let d_sk = b.alloc_device(ts.in_f * ts.k_sk * 4)?;
        b.zero_f32(d_sk, ts.in_f * ts.k_sk, stream)?;
        layer_targets[ts.layer_idx].push(Qwen4TargetSlot {
            role: ts.role,
            out_f: ts.out_f,
            in_f: ts.in_f,
            r0: ts.r0,
            rank,
            d_u0: None,
            d_q: None,
            d_sk: Some(d_sk),
            k_sk: ts.k_sk,
            d_g: None,
            d_r: None,
        });
    }

    let make_empty_stash = || Qwen4LayerStash {
        x_attn: Vec::new(),
        inj_a: Vec::new(),
        x_sh_act: Vec::new(),
        sh_g: Vec::new(),
        sh_u: Vec::new(),
        sh_gate: Vec::new(),
        inj_m: Vec::new(),
        x_mixed_m: Vec::new(),
        hyper_mid: Vec::new(),
        mlp_hc_up: Vec::new(),
        route: Vec::new(),
    };
    let mut ctx = Qwen4GpuStreamCtx {
        op: Qwen4StreamOp::Phase0U0Sketch,
        max_chunk: relay_chunk,
        max_seq_rows: max_resp_rows,
        max_g_cols,
        layer_targets,
        d_x_buf,
        d_tmp_proj,
        d_g_rand,
        d_dy_buf,
        d_sh_act,
        d_sh_mid,
        d_sh_dx,
        d_w_tmp,
        d_moe_gu,
        d_moe_align,
        d_moe_gx_pair,
        d_moe_neg_logits,
        d_moe_dx,
        d_moe_x,
        d_moe_route,
        pinned_stage,
        use_moe_vjp: true,
        relay_active: args.relay != "off",
        relay_skipped_pairs: 0,
        stashes: (0..n_layers).map(|_| make_empty_stash()).collect(),
        mlp_hc_norms,
        router_f32_host,
        seq_dh_top: Vec::new(),
        seq_row_sqrt_w: Vec::new(),
        seq_row_weights: Vec::new(),
        capture_probe_dy: false,
        probe_dy_attn: (0..n_layers).map(|_| Vec::new()).collect(),
        probe_dy_sh_down: (0..n_layers).map(|_| Vec::new()).collect(),
        value: None,
        pre: None,
    };
    if pre_on {
        ctx.pre = Some(Qwen4PreCtx {
            gate: args.attn_gate_targets,
            query: args.attn_query_targets,
            d_dout: b.alloc_device(relay_chunk * 4096 * 4)?,
            d_q_rot: b.alloc_device(relay_chunk * 4096 * 4)?,
            d_dq: b.alloc_device(relay_chunk * 4096 * 4)?,
            d_topk: b.alloc_device((relay_chunk * engine.cfg.budget_groups() * 4).max(16))?,
            stash: vec![Qwen4PreStash::default(); n_layers],
            probe_dy: vec![Vec::new(); n_layers],
            capture_block_out: None,
            cap_block_out: Vec::new(),
        });
    }

    // Experimental `v_proj` targets of the QSA layers (`--attn-value-targets`, default off).
    let value_on = args.attn_value_targets;
    let value_check = if value_on { args.value_check } else { 0 };
    let (n_q, n_kv, hd) = (engine.cfg.num_attention_heads, engine.cfg.num_key_value_heads, engine.cfg.head_dim);
    let v_out = n_kv * hd;
    let zf = n_q * hd;
    let mut value_layers: Vec<usize> = Vec::new();
    let max_ctx_rows = seqs
        .iter()
        .map(|s| s.ids.len())
        .chain(canaries.iter().map(|c| c.ids.len()))
        .max()
        .unwrap_or(1)
        + 1;
    if value_on {
        let r0_v = args.r0.min(h / 4);
        let k_sk_v = (r0_v + 16).max(k_sk_q);
        let max_k = k_sk_v.max(k_sk_q);
        let sub_rows = 64usize;
        let wide = if value_check > 0 { max_k.max(h) } else { max_k };
        let per = n_q / n_kv.max(1);
        let mut vtargets: Vec<Option<Qwen4ValueTarget>> = (0..n_layers).map(|_| None).collect();
        for l in 0..n_layers {
            if !matches!(engine.cfg.layer_kinds[l], Qwen4LayerKind::FullAttention) {
                continue;
            }
            let d_sk = b.alloc_device(h * k_sk_v * 4)?;
            b.zero_f32(d_sk, h * k_sk_v, stream)?;
            let d_x_full = b.alloc_device(max_ctx_rows * h * 4)?;
            vtargets[l] = Some(Qwen4ValueTarget {
                in_f: h,
                out_f: v_out,
                r0: r0_v,
                k_sk: k_sk_v,
                rank: 0,
                d_sk: Some(d_sk),
                d_q: None,
                d_g: None,
                d_r: None,
                d_x_full: Some(d_x_full),
                d_x_q: None,
                d_pull: None,
                d_c: None,
                d_r_corr: None,
                d_grad: None,
                d_gx: None,
                keep_dy: false,
                xbar_q: Vec::new(),
                gate: Vec::new(),
                xbar_full: Vec::new(),
                dy_w_seq: Vec::new(),
            });
            value_layers.push(l);
        }
        ctx.value = Some(Qwen4ValueCtx {
            targets: vtargets,
            sub_rows,
            max_seq: max_ctx_rows,
            d_probs: b.alloc_device(sub_rows * n_q * max_ctx_rows * 4)?,
            d_w: b.alloc_device(max_ctx_rows * max_k * 4)?,
            d_xbar: b.alloc_device(sub_rows * n_q * wide * 4)?,
            d_g_rand: b.alloc_device(max_resp_rows * n_q * max_k * 4)?,
            d_u: b.alloc_device(relay_chunk * h * 4)?,
            d_z: b.alloc_device(relay_chunk * zf * 4)?,
            d_zg: b.alloc_device(relay_chunk * per * hd * 4)?,
            d_xg: b.alloc_device(relay_chunk * per * wide * 4)?,
            d_delta: b.alloc_device(relay_chunk * h * 4)?,
            capture_block_out: None,
            cap_block_out: Vec::new(),
        });
    }

    let (used_b2, _) = backend.resident_vram_info().unwrap_or((0, 0));
    let dream_extra_mib = used_b2.saturating_sub(used_b1) as f64 / 1048576.0;
    eprintln!(
        "[qwen4-dream] Dream GPU scratch allocated ({} targets across 40 layers): +{:.1} MiB extra VRAM!",
        targets.len(),
        dream_extra_mib
    );

    let mut rng = Rng::new(2026_0404);
    // Separate stream for the `v_proj` sketches so the existing targets see the exact same randoms.
    let mut rng_v = Rng::new(2026_1211);
    let mut value_vram_peak = used_b2;
    let fill_g_rand = |rng: &mut Rng, rows: usize, cols: usize, dst: DeviceBuf| -> Result<(), Box<dyn std::error::Error>> {
        let mut g = vec![0.0f32; rows * cols];
        let sc = 1.0 / (cols as f32).sqrt();
        for x in &mut g {
            *x = rng.next_normal() * sc;
        }
        upload_f32(b, dst, &g, stream)?;
        Ok(())
    };
    let fill_g_rand_weighted = |rng: &mut Rng, row_scales: &[f32], cols: usize, dst: DeviceBuf| -> Result<(), Box<dyn std::error::Error>> {
        let rows = row_scales.len();
        let mut g = vec![0.0f32; rows * cols];
        let sc = 1.0 / (cols as f32).sqrt();
        for (r, &rs) in row_scales.iter().enumerate() {
            let s = sc * rs;
            let row = &mut g[r * cols..(r + 1) * cols];
            if s != 0.0 {
                for x in row {
                    *x = rng.next_normal() * s;
                }
            }
        }
        upload_f32(b, dst, &g, stream)?;
        Ok(())
    };

    // =========================================================================
    // PHASE 0: On-GPU Canary U0 Null-Space Sketch + Baseline Canary Logps/Routes
    // =========================================================================
    if let Some(path) = args.peek.as_ref() {
        let mut out = String::new();
        for seq in &seqs {
            let cap = vram_aware(engine).prefill_for_dream(
                &seq.ids,
                seq.p_len - 1,
                seq.ids.len() - 1,
                false,
                None,
                None,
                None,
                None,
                None,
                Some(eval_chunk),
            )?;
            let words = &seq.ids[seq.p_len..];
            let uout = engine.dream_unembed_top64(&usc, &cap.final_mixed, words, true)?;
            let rows: Vec<Value> = (0..words.len())
                .map(|i| {
                    let mut top: Vec<(f32, u32)> = (i * 64..(i + 1) * 64)
                        .map(|j| (uout.top_probs[j], uout.top_ids[j]))
                        .collect();
                    top.sort_by(|a, b| b.0.total_cmp(&a.0));
                    let top: Vec<Value> =
                        top.iter().take(10).map(|&(p, id)| serde_json::json!([tok.decode(&[id]), p])).collect();
                    serde_json::json!({
                        "upto": tok.decode(&words[..i + 1]).chars().count(),
                        "word": tok.decode(&words[i..i + 1]),
                        "p": uout.logps[i].exp(),
                        "top": top,
                    })
                })
                .collect();
            let line = serde_json::json!({"task_id": seq.task_id, "text": tok.decode(words), "rows": rows});
            out.push_str(&serde_json::to_string(&line)?);
            out.push('\n');
        }
        // Rows named by `"peek_row"` in the input: what every trainable matrix sees at that word. The
        // canary sketch adds `x[row]` to column `col` when the random matrix is a single one there.
        let want: HashMap<String, usize> = load_jsonl(&args.rollouts_jsonl)?
            .iter()
            .filter_map(|r| Some((r.get("task_id")?.as_str()?.to_string(), r.get("peek_row")?.as_u64()? as usize)))
            .collect();
        let uniform = ctx.layer_targets.iter().flatten().all(|t| t.k_sk == ctx.max_g_cols);
        if !want.is_empty() && uniform {
            ctx.op = Qwen4StreamOp::Phase0U0Sketch;
            let mut names = Vec::new();
            for seq in &seqs {
                let Some(&row) = want.get(&seq.task_id) else { continue };
                let nr = seq.ids.len() - seq.p_len;
                if row >= nr || names.len() >= max_g_cols {
                    continue;
                }
                let mut g = vec![0.0f32; nr * max_g_cols];
                g[row * max_g_cols + names.len()] = 1.0;
                upload_f32(b, ctx.d_g_rand, &g, stream)?;
                let _ = vram_aware(engine).prefill_for_dream(
                    &seq.ids,
                    seq.p_len - 1,
                    seq.ids.len() - 1,
                    false,
                    None,
                    None,
                    None,
                    None,
                    Some(&mut ctx),
                    Some(eval_chunk),
                )?;
                names.push(seq.task_id.clone());
            }
            let (mut bin, mut slots) = (Vec::<u8>::new(), Vec::new());
            for (l, layer) in ctx.layer_targets.iter().enumerate() {
                for slot in layer {
                    let Some(d_sk) = slot.d_sk else { continue };
                    let sk = download_f32(b, d_sk, slot.in_f * slot.k_sk, stream)?;
                    bin.extend(sk.iter().flat_map(|v| v.to_le_bytes()));
                    slots.push(serde_json::json!({"layer": l, "role": slot.role, "in_f": slot.in_f, "cols": slot.k_sk}));
                }
            }
            std::fs::write(path.with_extension("keys.bin"), bin)?;
            let head = serde_json::json!({"names": names, "slots": slots});
            std::fs::write(path.with_extension("keys.json"), serde_json::to_string(&head)?)?;
        } else if !want.is_empty() {
            eprintln!("[peek] inner states skipped: targets use different sketch widths");
        }
        std::fs::write(path, out)?;
        eprintln!("[peek] {} answers -> {}", seqs.len(), path.display());
        return Ok(serde_json::json!({"mode": "peek"}));
    }

    let t_p0 = Instant::now();
    // `--canary-ref-base`: references (logps, top-64, routes) from the base weights; the null space
    // below still comes from the overlaid weights, where tonight's update is applied.
    if ref_base {
        for (l, role, base_w, _) in &ref_swaps {
            engine.patch_layer_bf16(*l, *role, base_w)?;
        }
        for can in &mut canaries {
            let mut rtr = Qwen4RouteTrace::new(n_layers, can.ids.len());
            let cap = vram_aware(engine).prefill_for_dream(
                &can.ids,
                can.p_len - 1,
                can.ids.len() - 1,
                false,
                None,
                None,
                Some(&mut rtr),
                None,
                None,
                Some(eval_chunk),
            )?;
            let uout = engine.dream_unembed_top64(&usc, &cap.final_mixed, &can.ids[can.p_len..], true)?;
            can.base_logps = uout.logps;
            can.base_top_ids = uout.top_ids;
            can.base_top_probs = uout.top_probs;
            can.base_route = Some(rtr);
        }
        for (l, role, _, overlaid_w) in &ref_swaps {
            engine.patch_layer_bf16(*l, *role, overlaid_w)?;
        }
        eprintln!(
            "[Phase 0] Canary references taken from the base weights ({} targets swapped) in {:.2}s",
            ref_swaps.len(),
            t_p0.elapsed().as_secs_f64()
        );
    }
    drop(ref_swaps);
    // With `--canary-ref-base`, `canaries` holds base-weight references (for Stage 4 cumulative
    // drift gating), while `stage3_canaries` captures the overlaid-weight references from the
    // Phase 0 U0 pass so Stage 3 NNQP measures incremental per-block curvature without the fixed
    // KL(base || init_overlay) offset.
    let mut stage3_canaries: Vec<Q4Canary> = Vec::new();
    ctx.op = Qwen4StreamOp::Phase0U0Sketch;
    for can in &mut canaries {
        let nr = can.ids.len() - can.p_len;
        fill_g_rand(&mut rng, nr, max_g_cols, ctx.d_g_rand)?;
        if let Some(v) = ctx.value.as_ref() {
            let k_v = v.targets.iter().flatten().map(|t| t.k_sk).max().unwrap_or(0);
            if k_v > 0 {
                fill_g_rand(&mut rng_v, nr * n_q, k_v, v.d_g_rand)?;
            }
        }
        let mut rtr = Qwen4RouteTrace::new(n_layers, can.ids.len());
        let cap = vram_aware(engine).prefill_for_dream(
            &can.ids,
            can.p_len - 1,
            can.ids.len() - 1,
            false,
            None,
            None,
            Some(&mut rtr),
            None,
            Some(&mut ctx),
            Some(eval_chunk),
        )?;
        let targets_tok = &can.ids[can.p_len..];
        let uout = engine.dream_unembed_top64(&usc, &cap.final_mixed, targets_tok, true)?;
        if ref_base {
            stage3_canaries.push(Q4Canary {
                ids: can.ids.clone(),
                p_len: can.p_len,
                base_logps: uout.logps,
                base_top_ids: uout.top_ids,
                base_top_probs: uout.top_probs,
                base_route: Some(rtr),
            });
        } else {
            can.base_logps = uout.logps;
            can.base_top_ids = uout.top_ids;
            can.base_top_probs = uout.top_probs;
            can.base_route = Some(rtr);
        }
    }

    // Orthonormalize U0 on CPU & upload d_u0; re-zero d_sk for Stage 1 Q_l sketch!
    // `--protect-soft F`: the input directions of the earlier overlay (right singular vectors of each
    // delta, with their strengths) are kept on the host and turned into a penalty in the Stage 2B
    // solve. Nothing is fenced off, so the free space never shrinks over the nights.
    let (mut prot_dirs, mut prot_share, mut prot_n) = (0usize, 0.0f64, 0usize);
    let mut soft_dirs: HashMap<(usize, u8), (Vec<f32>, usize, Vec<f64>)> = HashMap::new();
    for l in 0..n_layers {
        for slot in &mut ctx.layer_targets[l] {
            if let Some(d_sk) = slot.d_sk {
                let sk = download_f32(b, d_sk, slot.in_f * slot.k_sk, stream)?;
                let (u_full, k_got) = qr_reduced(&sk, slot.in_f, slot.k_sk);
                let r0_eff = slot.r0.min(k_got);
                let mut u0 = vec![0.0f32; slot.in_f * r0_eff];
                for r in 0..slot.in_f {
                    for c_i in 0..r0_eff {
                        u0[r * r0_eff + c_i] = u_full[r * k_got + c_i];
                    }
                }
                let prev = (args.protect_soft > 0.0)
                    .then(|| targets.iter().find(|t| t.layer_idx == l && t.role == slot.role))
                    .flatten()
                    .and_then(|t| init_ov.as_ref().and_then(|m| m.get(&t.key)));
                if let Some((rk, in_f, out_f, a_ov, b_ov)) = prev {
                    if *in_f == slot.in_f {
                        let (v, nk, share, sig2) = lowrank_top_inputs(a_ov, b_ov, *rk, *in_f, *out_f, 256);
                        if nk > 0 {
                            let smax = sig2.iter().cloned().fold(0.0f64, f64::max).max(1e-300);
                            let rel: Vec<f64> = sig2.iter().map(|x| x / smax).collect();
                            soft_dirs.insert((l, slot.role), (v, nk, rel));
                            prot_dirs += nk;
                            prot_share += share;
                            prot_n += 1;
                        }
                    }
                }
                slot.r0 = r0_eff;
                if r0_eff > 0 {
                    slot.d_u0 = Some(alloc_upload_f32(b, &u0, stream)?);
                }
                // Re-allocate / zero d_sk for Stage 1 Q_l sketch with k_sk_q columns
                slot.k_sk = k_sk_q;
                b.zero_f32(d_sk, slot.in_f * k_sk_q, stream)?;
            }
        }
    }
    // `v_proj` targets: canary range of `xbar` -> U0 (kept on host; projected out of the Stage 1 sketch below).
    let mut host_u0_v: Vec<Vec<f32>> = (0..n_layers).map(|_| Vec::new()).collect();
    if let Some(v) = ctx.value.as_mut() {
        for &l in &value_layers {
            let Some(vt) = v.targets[l].as_mut() else { continue };
            let Some(d_sk) = vt.d_sk else { continue };
            let sk = download_f32(b, d_sk, h * vt.k_sk, stream)?;
            let (u_full, k_got) = qr_reduced(&sk, h, vt.k_sk);
            let r0_eff = vt.r0.min(k_got);
            let mut u0 = vec![0.0f32; h * r0_eff];
            for r in 0..h {
                for c_i in 0..r0_eff {
                    u0[r * r0_eff + c_i] = u_full[r * k_got + c_i];
                }
            }
            host_u0_v[l] = u0;
            vt.r0 = r0_eff;
            vt.k_sk = k_sk_q;
            b.zero_f32(d_sk, h * k_sk_q, stream)?;
        }
    }
    if prot_n > 0 {
        eprintln!(
            "[Phase 0] protect-soft: {} targets, {} earlier-overlay directions (avg {:.1}% of each delta's energy)",
            prot_n,
            prot_dirs,
            100.0 * prot_share / prot_n as f64
        );
    }
    eprintln!("[Phase 0] Canary U0 null-space ready in {:.2}s", t_p0.elapsed().as_secs_f64());

    // =========================================================================
    // OPTIONAL: `--kl-floor-diag` — Measure live-route vs frozen-route KL floor at tau=0 and
    // under tiny/real LoRA scales (with per-layer top-8 flip & worst-canary breakdown).
    // =========================================================================
    if args.kl_floor_diag {
        eprintln!("\n[Qwen4 --kl-floor-diag] Running live-route / frozen-route floor diagnostic on {} canaries...", canaries.len());
        let run_diag = |label: &str,
                        eng: &mut Qwen4Engine<CudaBackend>,
                        lora_opt: Option<&Qwen4DreamLora>,
                        frozen: bool|
         -> Result<(), Box<dyn std::error::Error>> {
            let mut sum_kf = 0.0f64;
            let mut sum_kt = 0.0f64;
            let mut n_toks = 0usize;
            let mut layer_flips = vec![0usize; n_layers];
            let mut layer_cells = vec![0usize; n_layers];
            let mut per_can: Vec<(usize, f64, f64, f64)> = Vec::new();
            for (ci, can) in canaries.iter().enumerate() {
                let replay = if frozen { can.base_route.as_ref() } else { None };
                let mut rec = Some(Qwen4RouteTrace::new(n_layers, can.ids.len()));
                let cap = vram_aware(eng).prefill_for_dream(
                    &can.ids,
                    can.p_len - 1,
                    can.ids.len() - 1,
                    false,
                    lora_opt,
                    None,
                    rec.as_mut(),
                    replay,
                    None,
                    Some(eval_chunk),
                )?;
                let targets = &can.ids[can.p_len..];
                let uout = eng.dream_unembed_top64(&usc, &cap.final_mixed, targets, true)?;
                let (kf, kt, nt) = compute_canary_kl(
                    &can.base_logps,
                    &uout.logps,
                    &can.base_top_ids,
                    &can.base_top_probs,
                    &uout.top_ids,
                    &uout.top_probs,
                );
                sum_kf += kf;
                sum_kt += kt;
                n_toks += nt;
                let mut cflip = 0.0f64;
                if let (Some(br), Some(nr)) = (&can.base_route, &rec) {
                    cflip = br.set_flip_fraction(nr);
                    for l in 0..n_layers {
                        let nt_l = (br.routes[l].len() / 16).min(nr.routes[l].len() / 16);
                        for t in 0..nt_l {
                            let mut sa = [0u32; 8];
                            let mut sb = [0u32; 8];
                            sa.copy_from_slice(&br.routes[l][t * 16..t * 16 + 8]);
                            sb.copy_from_slice(&nr.routes[l][t * 16..t * 16 + 8]);
                            sa.sort_unstable();
                            sb.sort_unstable();
                            if sa != sb {
                                layer_flips[l] += 1;
                            }
                            layer_cells[l] += 1;
                        }
                    }
                }
                per_can.push((ci, kf / nt.max(1) as f64, kt / nt.max(1) as f64, cflip));
            }
            let tot_cells: usize = layer_cells.iter().sum();
            let tot_flips: usize = layer_flips.iter().sum();
            let flip_pct = 100.0 * tot_flips as f64 / tot_cells.max(1) as f64;
            eprintln!(
                "  [{label}] kl_full={:.6}  kl_t1={:.6}  top8_flip={:.2}%",
                sum_kf / n_toks.max(1) as f64,
                sum_kt / n_toks.max(1) as f64,
                flip_pct
            );
            // Print 8-block flip averages (B0..B7)
            let mut blk_str = String::new();
            for bi in 0..8 {
                let f: usize = (bi * 5..(bi * 5 + 5).min(n_layers)).map(|l| layer_flips[l]).sum();
                let c: usize = (bi * 5..(bi * 5 + 5).min(n_layers)).map(|l| layer_cells[l]).sum();
                blk_str.push_str(&format!(" B{bi}={:.1}%", 100.0 * f as f64 / c.max(1) as f64));
            }
            eprintln!("    flips/block:{blk_str}");
            per_can.sort_by(|a, b| b.1.total_cmp(&a.1));
            let worst: Vec<String> = per_can
                .iter()
                .take(5)
                .map(|(ci, kf, kt, fl)| format!("#{ci}(kf={kf:.4},kt={kt:.4},fl={:.1}%)", fl * 100.0))
                .collect();
            eprintln!("    worst canaries: {}", worst.join(" "));
            Ok(())
        };

        run_diag("tau=0.000 lora=None frozen", engine, None, true)?;
        run_diag("tau=0.000 lora=None live  ", engine, None, false)?;

        // Test 1: `b = ALL ZEROS` at `scale = 1.0` -> `apply_lora_branch` runs, mathematically adds 0.0!
        // If this gives non-zero KL / flips, `apply_lora_branch` / `tsuki_gemm_abt_scale_add` has a bug!
        let in_f0 = match engine.cfg.layer_kinds[0] {
            Qwen4LayerKind::LinearAttention => engine.cfg.linear_num_value_heads * engine.cfg.linear_value_head_dim,
            Qwen4LayerKind::FullAttention => engine.cfg.num_attention_heads * engine.cfg.head_dim,
        };
        let zero_b_ad = vec![LowRankAdapter {
            key: layer_meta[0].attn_key.clone(),
            layer_idx: 0,
            role: TargetRole::Qwen4AttnOut,
            out_f: h,
            in_f: in_f0,
            rank: 1,
            a: vec![1.0f32 / (in_f0 as f32).sqrt(); in_f0],
            b: vec![0.0f32; h],
        }];
        let mut lora_zb = build_qwen4_lora_gpu(b, &zero_b_ad, n_layers, engine.prefill_chunk.min(engine.sc.max_rows), stream)?;
        lora_zb.scales[0] = 1.0;
        run_diag("L00 zero_B scale=1.0 frozen", engine, Some(&lora_zb), true)?;
        run_diag("L00 zero_B scale=1.0 live  ", engine, Some(&lora_zb), false)?;
        free_qwen4_lora_gpu(b, lora_zb);

        // Test 2: non-zero rank-1 adapter on L00 at tiny scales (1e-7, 1e-5, 1e-3) via LoRA vs actual BF16 patch!
        eprintln!(
            "  [norms] L00 attn_norm={:.4}  L20 attn_norm={:.4}",
            layer_meta[0].attn_norm, layer_meta[20].attn_norm
        );
        let a0 = vec![1.0f32 / (in_f0 as f32).sqrt(); in_f0];
        let mut b0 = vec![1.0f32 / (h as f32).sqrt(); h];
        for v in &mut b0 {
            *v *= 0.01 * layer_meta[0].attn_norm;
        }
        let ad0 = LowRankAdapter {
            key: layer_meta[0].attn_key.clone(),
            layer_idx: 0,
            role: TargetRole::Qwen4AttnOut,
            out_f: h,
            in_f: in_f0,
            rank: 1,
            a: a0,
            b: b0,
        };
        let mut lora_d = build_qwen4_lora_gpu(b, &[ad0.clone()], n_layers, engine.prefill_chunk.min(engine.sc.max_rows), stream)?;
        for sc in [1e-7f32, 1e-5, 1e-3] {
            lora_d.scales.fill(0.0);
            lora_d.scales[0] = sc;
            run_diag(&format!("L00 LoRA scale={sc:.0e} frozen"), engine, Some(&lora_d), true)?;
            run_diag(&format!("L00 LoRA scale={sc:.0e} live  "), engine, Some(&lora_d), false)?;
        }
        free_qwen4_lora_gpu(b, lora_d);

        // Test 3: actual BF16-baked patch on L00 (no LoRA side-branch at all!)
        if patch_gpu {
            for sc in [1e-3f32, 1e-2, 1e-1] {
                let patched = apply_lowrank_to_bf16(&layer_meta[0].attn_bf16, &ad0, sc);
                let changed_elems = patched
                    .chunks_exact(2)
                    .zip(layer_meta[0].attn_bf16.chunks_exact(2))
                    .filter(|(a, b)| a != b)
                    .count();
                engine.patch_layer_bf16(0, QWEN4_ROLE_ATTN_OUT, &patched)?;
                run_diag(&format!("L00 BF16 scale={sc:.0e} (chg={changed_elems}) frozen"), engine, None, true)?;
                run_diag(&format!("L00 BF16 scale={sc:.0e} (chg={changed_elems}) live  "), engine, None, false)?;
            }
            engine.patch_layer_bf16(0, QWEN4_ROLE_ATTN_OUT, &layer_meta[0].attn_bf16)?;
        }
        engine.free_dream_unembed_scratch(usc);
        return Ok(serde_json::json!({"mode": "kl-floor-diag"}));
    }

    // =========================================================================
    // STAGE 1: On-GPU Null-Space Q_l Sketch + Exact Top-64 Pullback (`dh_top`)
    // =========================================================================
    // Deterministic projection matrix for Closed-Form Token-Level Value Critic `V(s_t)` (`[H, 128]`)
    let need_critic = args.critic_kappa > 0.0 || args.critic_diag;
    let critic_proj: Vec<f32> = if need_critic {
        let mut crng = Rng::new(0xC817_1C04);
        let sc = 1.0f32 / (CRITIC_SKETCH as f32).sqrt();
        (0..(h * CRITIC_SKETCH)).map(|_| crng.next_normal() * sc).collect()
    } else {
        Vec::new()
    };

    let t_s1 = Instant::now();
    // When `--style-share < 1.0`, wait until `seq.lesson` and `seq.weights` are known before
    // building the Q_l basis, so the k_sk_q sketch columns span the lesson tokens rather than being
    // swamped by ~98% non-lesson tokens.
    let weighted_sketch =
        args.focus_basis || (args.style_share < 1.0 && seqs.iter().any(|s| s.is_opsd && s.adv > 0.0));
    ctx.op = if weighted_sketch {
        Qwen4StreamOp::None
    } else {
        Qwen4StreamOp::Stage1QSketchFused
    };
    let mut sum_ent = 0.0f64;
    // [episodes with lesson words, without]: (episodes, push of the teacher, push after the contrast)
    let mut push_sizes = [(0usize, 0.0f64, 0.0f64); 2];
    let (mut push_raw, mut push_net) = (HashMap::<u32, f64>::new(), HashMap::<u32, f64>::new());
    for seq in &mut seqs {
        let nr = seq.ids.len() - seq.p_len;
        if !weighted_sketch {
            fill_g_rand(&mut rng, nr, k_sk_q, ctx.d_g_rand)?;
            if let Some(v) = ctx.value.as_ref() {
                fill_g_rand(&mut rng_v, nr * n_q, k_sk_q, v.d_g_rand)?;
            }
        }
        let cap = vram_aware(engine).prefill_for_dream(
            &seq.ids,
            seq.p_len - 1,
            seq.ids.len() - 1,
            true,
            None,
            None,
            None,
            None,
            if weighted_sketch { None } else { Some(&mut ctx) },
            Some(eval_chunk),
        )?;
        let targets_tok = &seq.ids[seq.p_len..];
        let uout = engine.dream_unembed_top64(&usc, &cap.final_mixed, targets_tok, true)?;
        seq.logps = uout.logps;

        if need_critic && !seq.is_opsd {
            // Sketch `cap.final_mixed [nr, H]` -> `[nr, 128]` + `[t/T, H_t, 1.0]` (strictly causal pre-token state!)
            let mut feats = vec![0.0f32; nr * CRITIC_DIM];
            let inv_t = 1.0f32 / (nr.max(1) as f32);
            let n_thr = std::thread::available_parallelism().map_or(1, |n| n.get()).min(8).min(nr.max(1));
            let rows_per = nr.div_ceil(n_thr).max(1);
            let fm_sl = cap.final_mixed.as_slice();
            let ent_sl = uout.entropies.as_slice();
            let proj_sl = critic_proj.as_slice();
            std::thread::scope(|scope| {
                for (ti, f_chunk) in feats.chunks_mut(rows_per * CRITIC_DIM).enumerate() {
                    let r0 = ti * rows_per;
                    let cnt = f_chunk.len() / CRITIC_DIM;
                    scope.spawn(move || {
                        for lr in 0..cnt {
                            let r = r0 + lr;
                            let x = &fm_sl[r * h..(r + 1) * h];
                            let dst = &mut f_chunk[lr * CRITIC_DIM..(lr + 1) * CRITIC_DIM];
                            for d in 0..h {
                                let xv = x[d];
                                if xv == 0.0 { continue; }
                                let prow = &proj_sl[d * CRITIC_SKETCH..(d + 1) * CRITIC_SKETCH];
                                for j in 0..CRITIC_SKETCH {
                                    dst[j] += xv * prow[j];
                                }
                            }
                            // L2-normalize sketched state so ridge penalty is well-conditioned
                            let nrm = l2_norm(&dst[..CRITIC_SKETCH]).max(1e-6);
                            for j in 0..CRITIC_SKETCH {
                                dst[j] /= nrm;
                            }
                            dst[CRITIC_SKETCH] = (r as f32) * inv_t;
                            dst[CRITIC_SKETCH + 1] = ent_sl[r].min(6.0) / 6.0;
                            dst[CRITIC_SKETCH + 2] = 1.0;
                        }
                    });
                }
            });
            seq.critic_feats = feats;
        }

        if seq.is_opsd && !seq.passed {
            // Failed episode with hindsight note: teacher-guided token-level Reverse-KL suppression.
            // Only tokens where the teacher (having read the note) assigns lower log-prob than the
            // student are suppressed; correct reasoning / unrelated words get 0 advantage.
            let t_cap = vram_aware(engine).prefill_for_dream(
                &seq.teacher_ids,
                seq.teacher_p_len - 1,
                seq.teacher_ids.len() - 1,
                false,
                None,
                None,
                None,
                None,
                None,
                Some(eval_chunk),
            )?;
            let t_out = engine.dream_unembed_top64(&usc, &t_cap.final_mixed, targets_tok, false)?;
            drop(t_cap);
            let (base_w, dh_top, ment) = compute_qwen4_pullback_from_top64(
                &uout.entropies,
                &uout.top_ids,
                &uout.top_probs,
                targets_tok,
                &cap.final_hyper,
                &cap.final_hc_up,
                &final_hc_norm_w,
                &host_unembed,
                nr,
                c,
                h,
                vocab,
                eps,
                args.entropy_alpha,
            );
            let adv_mag = seq.adv.abs();
            let mut tok_adv = vec![0.0f32; nr];
            let mut neg_rows = Vec::new();
            for i in 0..nr {
                let diff = t_out.logps[i] - seq.logps[i];
                if diff < -0.5 {
                    tok_adv[i] = diff.clamp(-2.0, 0.0) * adv_mag;
                    neg_rows.push((i, seq.logps[i], t_out.logps[i]));
                }
            }
            let (w_r, w_g) = if args.style_share < 1.0 {
                lesson_focus_and_anchor_weights(nr, &neg_rows, args.style_share)
            } else {
                (base_w.clone(), base_w)
            };
            seq.weights = w_r;
            seq.anchor_weights = w_g;
            seq.token_advs = tok_adv;
            seq.dh_top = dh_top;
            sum_ent += ment as f64;
        } else if seq.is_opsd {
            // Forward pass with clean Hindsight Teacher prompt on the exact same response tokens!
            let t_cap = vram_aware(engine).prefill_for_dream(
                &seq.teacher_ids,
                seq.teacher_p_len - 1,
                seq.teacher_ids.len() - 1,
                false,
                None,
                None,
                None,
                None,
                None,
                Some(eval_chunk),
            )?;
            let mut t_out = engine.dream_unembed_top64(&usc, &t_cap.final_mixed, targets_tok, true)?;
            drop(t_cap);
            add_token_push(&mut push_raw, seq.adv, &uout.top_ids, &uout.top_probs, &t_out.top_ids, &t_out.top_probs);
            let size_raw = push_size(&uout.top_ids, &uout.top_probs, &t_out.top_ids, &t_out.top_probs);
            seq.lesson = lesson_rows(&seq.logps, &t_out.logps, None);
            if !seq.control_ids.is_empty() {
                let c_cap = vram_aware(engine).prefill_for_dream(
                    &seq.control_ids,
                    seq.control_p_len - 1,
                    seq.control_ids.len() - 1,
                    false,
                    None,
                    None,
                    None,
                    None,
                    None,
                    Some(eval_chunk),
                )?;
                let c_out = engine.dream_unembed_top64(&usc, &c_cap.final_mixed, targets_tok, true)?;
                seq.lesson = lesson_rows(&seq.logps, &t_out.logps, Some(&c_out.logps));
                contrast_teacher_top64(
                    &uout.top_ids,
                    &uout.top_probs,
                    &mut t_out.top_ids,
                    &mut t_out.top_probs,
                    &c_out.top_ids,
                    &c_out.top_probs,
                );
                add_token_push(&mut push_net, seq.adv, &uout.top_ids, &uout.top_probs, &t_out.top_ids, &t_out.top_probs);
            }
            if args.style_share < 1.0 && seq.adv > 0.0 {
                seq.other_w = args.style_share.max(0.0) as f64;
                keep_student_outside_lessons(
                    &uout.top_ids, &uout.top_probs, &mut t_out.top_ids, &mut t_out.top_probs, &seq.lesson, args.style_share.max(0.0),
                );
            }
            let size_net = push_size(&uout.top_ids, &uout.top_probs, &t_out.top_ids, &t_out.top_probs);
            let sz = &mut push_sizes[usize::from(seq.lesson.is_empty())];
            *sz = (sz.0 + 1, sz.1 + size_raw, sz.2 + size_net);
            let (weights, dh_top, ment) = compute_qwen4_distill_pullback_from_top64(
                &uout.entropies,
                &uout.top_ids,
                &uout.top_probs,
                &t_out.top_ids,
                &t_out.top_probs,
                &cap.final_hyper,
                &cap.final_hc_up,
                &final_hc_norm_w,
                &host_unembed,
                nr,
                c,
                h,
                vocab,
                eps,
            );
            // Cache teacher distribution + base KL for calibration
            let mut base_kls = vec![0.0f32; nr];
            for i in 0..nr {
                let t_ids = &t_out.top_ids[i * 64..(i + 1) * 64];
                let t_ps = &t_out.top_probs[i * 64..(i + 1) * 64];
                let s_ids = &uout.top_ids[i * 64..(i + 1) * 64];
                let s_ps = &uout.top_probs[i * 64..(i + 1) * 64];
                let mut s_min_p = 1.0f64;
                for j in 0..64 {
                    if s_ids[j] == u32::MAX {
                        break;
                    }
                    let pj = (s_ps[j] as f64).max(1e-7);
                    if pj < s_min_p {
                        s_min_p = pj;
                    }
                }
                let p_floor = s_min_p.min(1e-3).max(1e-6);
                let mut kl = 0.0f64;
                for k in 0..64 {
                    let tid = t_ids[k];
                    if tid == u32::MAX {
                        break;
                    }
                    let q = (t_ps[k] as f64).max(1e-12);
                    let mut p = p_floor;
                    for j in 0..64 {
                        if s_ids[j] == u32::MAX {
                            break;
                        }
                        if s_ids[j] == tid {
                            p = (s_ps[j] as f64).max(1e-12);
                            break;
                        }
                    }
                    kl += q * (q / p).ln();
                }
                base_kls[i] = kl.max(0.0) as f32;
            }
            seq.teacher_top_ids = t_out.top_ids;
            seq.teacher_top_probs = t_out.top_probs;
            seq.base_teacher_kl = base_kls;
            let (w_r, w_g) = if args.style_share < 1.0 && seq.adv > 0.0 {
                lesson_focus_and_anchor_weights(nr, &seq.lesson, args.style_share)
            } else {
                (weights.clone(), weights)
            };
            seq.weights = w_r;
            seq.anchor_weights = w_g;
            seq.token_advs = vec![seq.adv; nr];
            seq.dh_top = dh_top;
            sum_ent += ment as f64;
        } else {
            let (weights, dh_top, ment) = compute_qwen4_pullback_from_top64(
                &uout.entropies,
                &uout.top_ids,
                &uout.top_probs,
                targets_tok,
                &cap.final_hyper,
                &cap.final_hc_up,
                &final_hc_norm_w,
                &host_unembed,
                nr,
                c,
                h,
                vocab,
                eps,
                args.entropy_alpha,
            );
            seq.anchor_weights = weights.clone();
            seq.weights = weights;
            seq.token_advs = vec![seq.adv; nr];
            seq.dh_top = dh_top;
            sum_ent += ment as f64;
        }
    }

    if args.fork_focus > 0 {
        let (n_pairs, n_rows) = focus_on_forks(&mut seqs, args.fork_focus);
        eprintln!("[Stage 1] Fork focus: {n_pairs} answers taught from where they part, {n_rows} words taught");
    }
    for seq in seqs.iter_mut().filter(|s| s.stiff != 1.0) {
        for w in &mut seq.anchor_weights {
            *w *= seq.stiff;
        }
    }

    if weighted_sketch {
        ctx.op = Qwen4StreamOp::Stage1QSketchFused;
        for seq in &seqs {
            let nr = seq.ids.len() - seq.p_len;
            let seq_norm = 1.0f32 / (nr.max(1) as f32);
            let adv_sc = seq.adv.abs().max(0.1);
            let row_scales: Vec<f32> = (0..nr)
                .map(|i| {
                    let sc = match args.focus_basis {
                        false => adv_sc,
                        true if seq.token_advs[i] != 0.0 || seq.stiff != 1.0 => 1.0,
                        true => 0.02,
                    };
                    (seq.weights[i].max(0.0) * seq_norm * sc).sqrt()
                })
                .collect();
            fill_g_rand_weighted(&mut rng, &row_scales, k_sk_q, ctx.d_g_rand)?;
            if let Some(v) = ctx.value.as_ref() {
                let mut v_scales = Vec::with_capacity(nr * n_q);
                for &rs in &row_scales {
                    for _ in 0..n_q {
                        v_scales.push(rs);
                    }
                }
                fill_g_rand_weighted(&mut rng_v, &v_scales, k_sk_q, v.d_g_rand)?;
            }
            let _ = vram_aware(engine).prefill_for_dream(
                &seq.ids,
                seq.p_len - 1,
                seq.ids.len() - 1,
                false,
                None,
                None,
                None,
                None,
                Some(&mut ctx),
                Some(eval_chunk),
            )?;
        }
    }

    // Orthonormalize Q_l (re-projected orthogonal to U0) + allocate Woodbury (d_g, d_r)
    let mut host_q: Vec<Vec<Vec<f32>>> = (0..n_layers).map(|_| Vec::new()).collect();
    for l in 0..n_layers {
        for slot in &mut ctx.layer_targets[l] {
            let d_sk = slot.d_sk.take().unwrap();
            let sk = download_f32(b, d_sk, slot.in_f * k_sk_q, stream)?;
            let _ = b.free_device(d_sk);

            // Re-project sketch out of U0 to guarantee machine-precision Canary null-space orthogonality!
            let mut sk_clean = sk;
            if let Some(d_u0) = slot.d_u0 {
                let u0 = download_f32(b, d_u0, slot.in_f * slot.r0, stream)?;
                // sk_clean -= U0 @ (U0^T @ sk_clean)
                let mut u0t_sk = vec![0.0f64; slot.r0 * k_sk_q];
                for i in 0..slot.in_f {
                    for r in 0..slot.r0 {
                        let uv = u0[i * slot.r0 + r] as f64;
                        for j in 0..k_sk_q {
                            u0t_sk[r * k_sk_q + j] += uv * (sk_clean[i * k_sk_q + j] as f64);
                        }
                    }
                }
                for i in 0..slot.in_f {
                    for j in 0..k_sk_q {
                        let mut sub = 0.0f64;
                        for r in 0..slot.r0 {
                            sub += (u0[i * slot.r0 + r] as f64) * u0t_sk[r * k_sk_q + j];
                        }
                        sk_clean[i * k_sk_q + j] -= sub as f32;
                    }
                }
                let _ = b.free_device(d_u0);
                slot.d_u0 = None;
            }
            let (q_mat, k_got) = qr_reduced(&sk_clean, slot.in_f, k_sk_q);
            slot.rank = k_got;
            if k_got > 0 {
                slot.d_q = Some(alloc_upload_f32(b, &q_mat, stream)?);
                let d_g = b.alloc_device(k_got * k_got * 4)?;
                b.zero_f32(d_g, k_got * k_got, stream)?;
                slot.d_g = Some(d_g);
                let d_r = b.alloc_device(slot.out_f * k_got * 4)?;
                b.zero_f32(d_r, slot.out_f * k_got, stream)?;
                slot.d_r = Some(d_r);
            }
            host_q[l].push(q_mat);
        }
    }
    // `v_proj` targets: null-space basis of `xbar`, per-KV-head Woodbury buffers, and the `o_proj`
    // pullback `(Wo Wo^T + lambda I)^-1` (lambda = 0.05 * mean diag, same convention as the Gram ridge).
    let mut host_q_v: Vec<Vec<f32>> = (0..n_layers).map(|_| Vec::new()).collect();
    let mut value_pull_secs = 0.0f64;
    if value_on {
        let t_pull = Instant::now();
        let d_wo = b.alloc_device(h * zf * 4)?;
        let d_gram = b.alloc_device(h * h * 4)?;
        let mut grams: Vec<Vec<f32>> = Vec::with_capacity(value_layers.len());
        for &l in &value_layers {
            let Some(vt) = ctx.value.as_mut().and_then(|v| v.targets[l].as_mut()) else { continue };
            let d_sk = vt.d_sk.take().unwrap();
            let mut sk = download_f32(b, d_sk, h * k_sk_q, stream)?;
            let _ = b.free_device(d_sk);
            let (u0, r0) = (&host_u0_v[l], vt.r0);
            if r0 > 0 {
                let mut u0t_sk = vec![0.0f64; r0 * k_sk_q];
                for i in 0..h {
                    for r in 0..r0 {
                        let uv = u0[i * r0 + r] as f64;
                        for j in 0..k_sk_q {
                            u0t_sk[r * k_sk_q + j] += uv * (sk[i * k_sk_q + j] as f64);
                        }
                    }
                }
                for i in 0..h {
                    for j in 0..k_sk_q {
                        let mut sub = 0.0f64;
                        for r in 0..r0 {
                            sub += (u0[i * r0 + r] as f64) * u0t_sk[r * k_sk_q + j];
                        }
                        sk[i * k_sk_q + j] -= sub as f32;
                    }
                }
            }
            let (q_mat, k_got) = qr_reduced(&sk, h, k_sk_q);
            vt.rank = k_got;
            if k_got > 0 {
                vt.d_q = Some(alloc_upload_f32(b, &q_mat, stream)?);
                let d_g = b.alloc_device(n_kv * k_got * k_got * 4)?;
                b.zero_f32(d_g, n_kv * k_got * k_got, stream)?;
                vt.d_g = Some(d_g);
                let d_r = b.alloc_device(v_out * k_got * 4)?;
                b.zero_f32(d_r, v_out * k_got, stream)?;
                vt.d_r = Some(d_r);
                vt.d_x_q = Some(b.alloc_device(max_ctx_rows * k_got * 4)?);
            }
            if value_check > 0 {
                let d_grad = b.alloc_device(v_out * h * 4)?;
                b.zero_f32(d_grad, v_out * h, stream)?;
                vt.d_grad = Some(d_grad);
                if k_got > 0 {
                    let d_gx = b.alloc_device(v_out * k_got * k_got * 4)?;
                    b.zero_f32(d_gx, v_out * k_got * k_got, stream)?;
                    vt.d_gx = Some(d_gx);
                }
                vt.keep_dy = true;
            } else if let Some(xf) = vt.d_x_full.take() {
                let _ = b.free_device(xf);
            }
            host_q_v[l] = q_mat;

            // Gram of the (init-overlay-patched) BF16 `o_proj` rows: Wo Wo^T [h, h]
            let wo_f32: Vec<f32> = layer_meta[l]
                .attn_bf16
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect();
            upload_f32(b, d_wo, &wo_f32, stream)?;
            b.tsuki_gemm_abt_scale_add(d_gram, d_wo, d_wo, h, zf, h, 1.0, 0.0, stream)?;
            let mut gram = download_f32(b, d_gram, h * h, stream)?;
            let mut diag = 0.0f64;
            for i in 0..h {
                diag += gram[i * h + i] as f64;
            }
            let lam = ((diag / h as f64) * 0.05).max(1e-8) as f32;
            for i in 0..h {
                gram[i * h + i] += lam;
            }
            grams.push(gram);
        }
        let _ = b.free_device(d_wo);
        let _ = b.free_device(d_gram);
        let n_par = grams.len().max(1);
        let thr_per = (std::thread::available_parallelism().map_or(1, |n| n.get()) / n_par).max(1);
        let invs: Vec<Vec<f32>> = std::thread::scope(|scope| {
            let handles: Vec<_> = grams.iter().map(|g| scope.spawn(move || spd_inverse(g, h, thr_per))).collect();
            handles.into_iter().map(|j| j.join().expect("spd_inverse thread")).collect()
        });
        for (vi, &l) in value_layers.iter().enumerate() {
            if let Some(vt) = ctx.value.as_mut().and_then(|v| v.targets[l].as_mut()) {
                vt.d_pull = Some(alloc_upload_f32(b, &invs[vi], stream)?);
            }
        }
        value_pull_secs = t_pull.elapsed().as_secs_f64();
        if let Some((used_now, _)) = backend.resident_vram_info() {
            value_vram_peak = value_vram_peak.max(used_now);
        }
        eprintln!(
            "[Stage 1] v_proj targets: {} QSA layers, basis rank {} + o_proj pullback ready in {:.2}s",
            value_layers.len(),
            k_sk_q,
            value_pull_secs
        );
    }
    eprintln!(
        "[Stage 1] Null-Space Q_l + Top-64 Pullback done in {:.2}s (mean_ent={:.3})",
        t_s1.elapsed().as_secs_f64(),
        sum_ent / seqs.len().max(1) as f64
    );
    // What tonight's teacher asks for, summed over the episodes. One word far ahead of the rest
    // means the dream would teach a habit, not the notes.
    for (name, (n, raw, net)) in ["with lesson words", "without"].iter().zip(push_sizes) {
        let k = n.max(1) as f64;
        eprintln!("[Stage 1] {n} episodes {name}: probability moved per token {:.4} -> {:.4} after removing the shared part", raw / k, net / k);
    }
    for (name, push) in [("teacher", &push_raw), ("teacher minus control", &push_net)] {
        let mut v: Vec<(u32, f64)> = push.iter().map(|(&id, &x)| (id, x)).collect();
        if v.is_empty() {
            continue;
        }
        v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let up: f64 = v.iter().map(|x| x.1.max(0.0)).sum::<f64>().max(1e-12);
        let top: Vec<String> = v.iter().take(12).map(|x| format!("{:?} {:.1}%", tok.decode(&[x.0]), 100.0 * x.1 / up)).collect();
        eprintln!("[Stage 1] {name} asks for (total {up:.3}): {}", top.join("  "));
    }

    // =========================================================================
    // OPTIONAL: Closed-Form Leave-One-Out Token-Level Value Critic `V(s_t)`!
    // Unbiased token-level credit assignment: A_{i,t} = r_i - [(1 - kappa)*mu + kappa*V_loo(s_t)]
    // =========================================================================
    if need_critic {
        let t_cr = Instant::now();
        let rlvr_indices: Vec<usize> = seqs
            .iter()
            .enumerate()
            .filter(|(_, s)| !s.is_opsd && !s.critic_feats.is_empty())
            .map(|(i, _)| i)
            .collect();
        if rlvr_indices.len() >= 8 {
            let mut per_xtx: Vec<Vec<f64>> = Vec::with_capacity(rlvr_indices.len());
            let mut per_xty: Vec<Vec<f64>> = Vec::with_capacity(rlvr_indices.len());
            let mut tot_xtx = vec![0.0f64; CRITIC_DIM * CRITIC_DIM];
            let mut tot_xty = vec![0.0f64; CRITIC_DIM];

            for &si in &rlvr_indices {
                let s = &seqs[si];
                let nr = s.ids.len() - s.p_len;
                let w_seq = 1.0f64 / (nr.max(1) as f64);
                let y = s.r_eff as f64;
                let mut xtx = vec![0.0f64; CRITIC_DIM * CRITIC_DIM];
                let mut xty = vec![0.0f64; CRITIC_DIM];
                // Subsample up to 128 evenly spaced rows per sequence for instant <50ms normal equations
                let step = (nr / 128).max(1);
                let mut n_used = 0usize;
                let mut r = 0usize;
                while r < nr {
                    let f = &s.critic_feats[r * CRITIC_DIM..(r + 1) * CRITIC_DIM];
                    for a in 0..CRITIC_DIM {
                        let fa = f[a] as f64;
                        xty[a] += fa * y;
                        let row = &mut xtx[a * CRITIC_DIM..(a + 1) * CRITIC_DIM];
                        for b_i in a..CRITIC_DIM {
                            row[b_i] += fa * (f[b_i] as f64);
                        }
                    }
                    n_used += 1;
                    r += step;
                }
                let sc = w_seq * (nr as f64 / n_used.max(1) as f64);
                for a in 0..CRITIC_DIM {
                    xty[a] *= sc;
                    tot_xty[a] += xty[a];
                    for b_i in a..CRITIC_DIM {
                        let v = xtx[a * CRITIC_DIM + b_i] * sc;
                        xtx[a * CRITIC_DIM + b_i] = v;
                        xtx[b_i * CRITIC_DIM + a] = v;
                        tot_xtx[a * CRITIC_DIM + b_i] += v;
                        if a != b_i {
                            tot_xtx[b_i * CRITIC_DIM + a] += v;
                        }
                    }
                }
                per_xtx.push(xtx);
                per_xty.push(xty);
            }

            let mean_diag = (0..CRITIC_DIM).map(|i| tot_xtx[i * CRITIC_DIM + i]).sum::<f64>() / CRITIC_DIM as f64;
            let ridge = (mean_diag * 2.0).max(1e-2);
            let mut auc25 = Vec::new();
            let mut auc50 = Vec::new();
            let mut auc75 = Vec::new();
            let mut loo_g = vec![0.0f32; CRITIC_DIM * CRITIC_DIM];
            let mut loo_rhs = vec![0.0f32; CRITIC_DIM];
            let kappa = args.critic_kappa.clamp(0.0, 1.0);

            for (idx, &si) in rlvr_indices.iter().enumerate() {
                for j in 0..(CRITIC_DIM * CRITIC_DIM) {
                    loo_g[j] = (tot_xtx[j] - per_xtx[idx][j]) as f32;
                }
                for d in 0..CRITIC_DIM {
                    loo_g[d * CRITIC_DIM + d] += ridge as f32;
                    loo_rhs[d] = (tot_xty[d] - per_xty[idx][d]) as f32;
                }
                let w = cholesky_solve(&loo_g, &loo_rhs, CRITIC_DIM, 1);
                let s = &mut seqs[si];
                let nr = s.ids.len() - s.p_len;
                let mut preds = vec![0.0f32; nr];
                for r in 0..nr {
                    let f = &s.critic_feats[r * CRITIC_DIM..(r + 1) * CRITIC_DIM];
                    let mut v = 0.0f32;
                    for d in 0..CRITIC_DIM {
                        v += f[d] * w[d];
                    }
                    preds[r] = v.clamp(0.0, 1.0);
                }
                auc25.push((preds[(nr / 4).min(nr - 1)], s.passed));
                auc50.push((preds[(nr / 2).min(nr - 1)], s.passed));
                auc75.push((preds[((nr * 3) / 4).min(nr - 1)], s.passed));
                if kappa > 0.0 {
                    for r in 0..nr {
                        let base = (1.0 - kappa) * s.group_mu + kappa * preds[r];
                        s.token_advs[r] = s.r_eff - base;
                    }
                }
                s.critic_feats.clear();
                s.critic_feats.shrink_to_fit();
            }
            eprintln!(
                "[Qwen4 Critic] Leave-One-Out ridge V(s_t) on {} seqs in {:.2}s | AUC@25%={:.3}  AUC@50%={:.3}  AUC@75%={:.3} | applied kappa={:.2}",
                rlvr_indices.len(),
                t_cr.elapsed().as_secs_f64(),
                roc_auc(&auc25),
                roc_auc(&auc50),
                roc_auc(&auc75),
                kappa
            );
            if args.critic_diag {
                engine.free_dream_unembed_scratch(usc);
                return Ok(serde_json::json!({"mode": "critic-diag"}));
            }
        }
    }

    // =========================================================================
    // OPTIONAL: `--relay-check N` Exact Finite-Difference Verification across 40 Layers!
    // =========================================================================
    if args.relay_check > 0 {
        eprintln!("\n[Qwen4 --relay-check] Verifying Full-40L Method-B VJP against exact central finite differences...");
        let check_layers: Vec<usize> = if args.relay_check_layers.is_empty() {
            vec![39, 38, 37, 36, 35, 30, 24, 16, 8, 0]
        } else {
            args.relay_check_layers.iter().copied().filter(|&l| l < n_layers).collect()
        };
        let n_seq = args.relay_check.min(seqs.len());
        // Step per response row. Smaller steps drown in BF16 / f32 rounding; `fd_along` is also taken at
        // a third of the step, and a layer whose two values disagree has no usable reading.
        let fd_eps = 0.06f32;
        let d_delta = b.alloc_device(max_resp_rows * max_out_f * 4)?;
        let mut local_ratio: BTreeMap<usize, ([f64; 3], usize)> = BTreeMap::new();

        // Also test MoE VJP ON vs OFF (when relay_check_dirs == 0, skip random probes for speed!)
        let mut stats: BTreeMap<(usize, u8), (f64, f64, f64, f64, usize)> = BTreeMap::new();
        for si in 0..n_seq {
            let seq = &seqs[si];
            let nr = seq.ids.len() - seq.p_len;
            let targets_tok = &seq.ids[seq.p_len..];

            // Compute EXACT RLVR `dh_top` (`d/dH sum_t logp(target_t)`) regardless of whether seq is OPSD or RLVR!
            let cap_base = vram_aware(engine).prefill_for_dream(
                &seq.ids,
                seq.p_len - 1,
                seq.ids.len() - 1,
                true,
                None,
                None,
                None,
                None,
                None,
                Some(relay_chunk),
            )?;
            let u_base = engine.dream_unembed_top64(&usc, &cap_base.final_mixed, targets_tok, true)?;
            let (_w_rl, dh_top_rlvr, _) = compute_qwen4_pullback_from_top64(
                &u_base.entropies,
                &u_base.top_ids,
                &u_base.top_probs,
                targets_tok,
                &cap_base.final_hyper,
                &cap_base.final_hc_up,
                &final_hc_norm_w,
                &host_unembed,
                nr,
                c,
                h,
                vocab,
                eps,
                0.0,
            );

            // 1. Run Method-B backward relay with capture_probe_dy = true & record exact baseline routes!
            ctx.op = Qwen4StreamOp::Stage2BWoodbury;
            ctx.capture_probe_dy = true;
            for l in 0..n_layers {
                ctx.probe_dy_attn[l].clear();
                ctx.probe_dy_sh_down[l].clear();
                if let Some(p) = ctx.pre.as_mut() {
                    p.probe_dy[l].clear();
                }
            }
            ctx.seq_dh_top = dh_top_rlvr;
            ctx.seq_row_sqrt_w = vec![1.0f32; nr];
            ctx.seq_row_weights = vec![1.0f32; nr];
            let mut base_rt = Qwen4RouteTrace::new(n_layers, seq.ids.len());
            let _ = vram_aware(engine).prefill_for_dream(
                &seq.ids,
                seq.p_len - 1,
                seq.ids.len() - 1,
                false,
                None,
                None,
                Some(&mut base_rt),
                None,
                Some(&mut ctx),
                Some(relay_chunk),
            )?;
            ctx.capture_probe_dy = false;

            // 2. For each layer & role, test along Method-B direction + random directions with frozen routes!
            for &l in &check_layers {
                for &role in &[QWEN4_ROLE_ATTN_OUT, QWEN4_ROLE_SHARED_DOWN, QWEN4_ROLE_ATTN_PRE] {
                    let g_pred: Vec<f32> = match role {
                        QWEN4_ROLE_ATTN_OUT => ctx.probe_dy_attn[l].clone(),
                        QWEN4_ROLE_SHARED_DOWN => ctx.probe_dy_sh_down[l].clone(),
                        _ => ctx.pre.as_ref().map(|p| p.probe_dy[l].clone()).unwrap_or_default(),
                    };
                    let g_norm = l2_norm(&g_pred) as f64;
                    if g_norm < 1e-10 {
                        continue;
                    }
                    // The gate / query logits are O(1) each: probe them at 0.5% rms so the signal clears f32 noise.
                    let fd_eps = if role == QWEN4_ROLE_ATTN_PRE { 5e-3 * (g_pred.len() as f32).sqrt() } else { fd_eps };
                    if role == QWEN4_ROLE_ATTN_PRE {
                        // Local check: a token's gate / query only moves its own attention output, so
                        // <dy_attn, d(block_out)> along the predicted gradient must equal ||g|| exactly.
                        let dir: Vec<f32> = g_pred.iter().map(|&v| v / (g_norm as f32)).collect();
                        upload_f32(b, d_delta, &dir, stream)?;
                        // Three step sizes: a ratio that moves towards 1 as the step shrinks is curvature, not an error.
                        for (ei, div) in [1.0f32, 4.0, 16.0].into_iter().enumerate() {
                        let fd_eps = fd_eps / div;
                        let mut caps: Vec<Vec<f32>> = Vec::new();
                        for sign in [1.0f32, -1.0] {
                            ctx.op = Qwen4StreamOp::None;
                            if let Some(p) = ctx.pre.as_mut() {
                                p.capture_block_out = Some(l);
                                p.cap_block_out.clear();
                            }
                            let _ = vram_aware(engine).prefill_for_dream(
                                &seq.ids,
                                seq.p_len - 1,
                                seq.ids.len() - 1,
                                false,
                                None,
                                Some(Qwen4DreamInject { layer_idx: l, role, d_delta, eps: sign * fd_eps }),
                                None,
                                Some(&base_rt),
                                Some(&mut ctx),
                                Some(relay_chunk),
                            )?;
                            caps.push(ctx.pre.as_mut().map(|p| std::mem::take(&mut p.cap_block_out)).unwrap_or_default());
                        }
                        if let Some(p) = ctx.pre.as_mut() {
                            p.capture_block_out = None;
                        }
                        let dirderiv: f64 = ctx.probe_dy_attn[l]
                            .iter()
                            .zip(caps[0].iter().zip(&caps[1]))
                            .map(|(&g, (&p, &m))| g as f64 * (p as f64 - m as f64) / (2.0 * fd_eps as f64))
                            .sum();
                        local_ratio.entry(l).or_insert(([0.0; 3], 0)).0[ei] += dirderiv / g_norm;
                        }
                        local_ratio.entry(l).or_insert(([0.0; 3], 0)).1 += 1;
                    }
                    // Probe 1: unit direction along g_pred -> exact <g_true, g_pred / ||g_pred||>
                    let fd_eps_row = fd_eps;
                    let mut along = [0.0f64; 2];
                    for (ai, div) in [3.0f32, 1.0].into_iter().enumerate() {
                    let fd_eps = if role == QWEN4_ROLE_ATTN_PRE { fd_eps_row } else { fd_eps_row * (nr as f32).sqrt() } / div;
                    let u_dir: Vec<f32> = g_pred.iter().map(|&v| v / (g_norm as f32)).collect();
                    upload_f32(b, d_delta, &u_dir, stream)?;
                    let cap_p = vram_aware(engine).prefill_for_dream(
                        &seq.ids,
                        seq.p_len - 1,
                        seq.ids.len() - 1,
                        false,
                        None,
                        Some(Qwen4DreamInject { layer_idx: l, role, d_delta, eps: fd_eps }),
                        None,
                        Some(&base_rt),
                        None,
                        Some(relay_chunk),
                    )?;
                    let lp_p = engine.dream_unembed_top64(&usc, &cap_p.final_mixed, targets_tok, false)?.logps;
                    let cap_m = vram_aware(engine).prefill_for_dream(
                        &seq.ids,
                        seq.p_len - 1,
                        seq.ids.len() - 1,
                        false,
                        None,
                        Some(Qwen4DreamInject { layer_idx: l, role, d_delta, eps: -fd_eps }),
                        None,
                        Some(&base_rt),
                        None,
                        Some(relay_chunk),
                    )?;
                    let lp_m = engine.dream_unembed_top64(&usc, &cap_m.final_mixed, targets_tok, false)?.logps;
                    along[ai] = lp_p
                        .iter()
                        .zip(lp_m.iter())
                        .map(|(&a, &b)| (a as f64 - b as f64) / (2.0 * fd_eps as f64))
                        .sum();
                    }
                    let [fd_small, fd_along] = along;
                    let mut u_dir = vec![0.0f32; g_pred.len()];
                    eprintln!("  seq {si} L{l:02} role {role}: fd_along/||g|| at 1/3 step {:+.3}, full step {:+.3}", fd_small / g_norm, fd_along / g_norm);

                    // Also test K random Gaussian probes (with ||z|| = sqrt(nr) so signal >> BF16 floor!)
                    let k_dirs = args.relay_check_dirs;
                    let mut sum_fd_sq = 0.0f64;
                    let mut sum_pred_sq = 0.0f64;
                    let mut sum_dot = 0.0f64;
                    let z_scale = (nr as f32).sqrt();
                    for _ in 0..k_dirs {
                        for x in &mut u_dir {
                            *x = rng.next_normal();
                        }
                        let rn = l2_norm(&u_dir).max(1e-8);
                        let mul = z_scale / rn;
                        for x in &mut u_dir {
                            *x *= mul;
                        }
                        upload_f32(b, d_delta, &u_dir, stream)?;
                        let cp = vram_aware(engine).prefill_for_dream(
                            &seq.ids,
                            seq.p_len - 1,
                            seq.ids.len() - 1,
                            false,
                            None,
                            Some(Qwen4DreamInject { layer_idx: l, role, d_delta, eps: fd_eps }),
                            None,
                            Some(&base_rt),
                            None,
                            Some(relay_chunk),
                        )?;
                        let lpp = engine.dream_unembed_top64(&usc, &cp.final_mixed, targets_tok, false)?.logps;
                        let cm = vram_aware(engine).prefill_for_dream(
                            &seq.ids,
                            seq.p_len - 1,
                            seq.ids.len() - 1,
                            false,
                            None,
                            Some(Qwen4DreamInject { layer_idx: l, role, d_delta, eps: -fd_eps }),
                            None,
                            Some(&base_rt),
                            None,
                            Some(relay_chunk),
                        )?;
                        let lpm = engine.dream_unembed_top64(&usc, &cm.final_mixed, targets_tok, false)?.logps;
                        let fd_z: f64 = lpp
                            .iter()
                            .zip(lpm.iter())
                            .map(|(&a, &b)| (a as f64 - b as f64) / (2.0 * fd_eps as f64))
                            .sum();
                        let pred_z: f64 = g_pred
                            .iter()
                            .zip(u_dir.iter())
                            .map(|(&a, &b)| (a as f64) * (b as f64))
                            .sum();
                        sum_fd_sq += fd_z * fd_z;
                        sum_pred_sq += pred_z * pred_z;
                        sum_dot += pred_z * fd_z;
                    }
                    let rand_cos = if k_dirs > 0 && sum_pred_sq > 1e-18 && sum_fd_sq > 1e-18 {
                        sum_dot / (sum_pred_sq.sqrt() * sum_fd_sq.sqrt())
                    } else {
                        0.0
                    };
                    // Using `E[<g_true, z>^2] = (z_scale^2 / D) ||g_true||^2` -> unbiased ||g_true||!
                    let est_true_norm = if k_dirs > 0 {
                        ((sum_fd_sq / k_dirs as f64) * (u_dir.len() as f64) / (z_scale as f64 * z_scale as f64)).sqrt()
                    } else {
                        g_norm
                    };
                    let cos_along = (fd_along / est_true_norm.max(1e-12)).clamp(-1.0, 1.0);
                    let e = stats.entry((l, role)).or_insert((0.0, 0.0, 0.0, 0.0, 0));
                    e.0 += g_norm;
                    e.1 += fd_along;
                    e.2 += fd_along / g_norm;
                    e.3 += if k_dirs > 0 { cos_along } else { rand_cos };
                    e.4 += 1;
                }
            }
        }
        let _ = b.free_device(d_delta);

        eprintln!("  Layer | Role       |  ||g_pred|| |     fd_along | fd_along/||g|| |   est_cos");
        eprintln!("  ------+------------+-------------+--------------+----------------+----------");
        for ((l, role), (s_gn, s_fd, s_rat, s_cos, cnt)) in &stats {
            let rname = match *role {
                QWEN4_ROLE_ATTN_OUT => "AttnOut   ",
                QWEN4_ROLE_ATTN_PRE => "Gate/Query",
                _ => "SharedDown",
            };
            let n = *cnt as f64;
            eprintln!(
                "  L{:02}   | {} | {:11.3} | {:+12.3} | {:+14.4} | {:+9.4}",
                l,
                rname,
                s_gn / n,
                s_fd / n,
                s_rat / n,
                s_cos / n
            );
        }
        for (l, (r, n)) in &local_ratio {
            let kind = if matches!(engine.cfg.layer_kinds[*l], Qwen4LayerKind::LinearAttention) { "in_proj_z" } else { "q_proj" };
            eprintln!("  L{l:02} {kind}: local finite difference / predicted = {:.4} / {:.4} / {:.4} at step 1, 1/4, 1/16 (1.0 = exact)", r[0] / *n as f64, r[1] / *n as f64, r[2] / *n as f64);
        }
        engine.free_dream_unembed_scratch(usc);
        return Ok(serde_json::json!({"mode": "diagnostic"}));
    }

    // =========================================================================
    // STAGE 2B: Full-40L Method-B Token-Local VJP + On-GPU Woodbury `(G, R)`
    // =========================================================================
    let t_s2 = Instant::now();
    ctx.op = Qwen4StreamOp::Stage2BWoodbury;
    let mut s2_toks = 0usize;
    // `--value-check`: weighted `dy_attn` of every checked sequence, `[seq][value layer][nr * h]`.
    let mut check_dy: Vec<Vec<Vec<f32>>> = Vec::new();
    for (si, seq) in seqs.iter().enumerate() {
        let nr = seq.ids.len() - seq.p_len;
        let seq_norm = 1.0f32 / (nr.max(1) as f32);
        if value_check > 0 {
            if let Some(v) = ctx.value.as_mut() {
                for vt in v.targets.iter_mut().flatten() {
                    vt.dy_w_seq.clear();
                }
            }
        }
        ctx.seq_dh_top = seq.dh_top.clone();
        // Exact Weighted Least Squares Woodbury with separate orthogonality anchor `w_G` and
        // gradient leverage `w_R`:
        //   X_w = sqrt(w_G / nr) * X                    -->  G = sum_i (1/nr_i) sum_t w_G[t] X X^T
        //   Y_w = adv_t * (w_R / nr) / sqrt(w_G / nr) * dy  -->  R = sum_i (1/nr_i) sum_t adv_t w_R[t] dy X^T
        // When `w_G == w_R` (e.g. `style_share >= 1.0`), `Y_w` reduces identically to `adv_t * sqrt(w / nr) * dy`.
        ctx.seq_row_sqrt_w = (0..nr)
            .map(|i| (seq.anchor_weights[i].max(0.0) * seq_norm).sqrt())
            .collect();
        ctx.seq_row_weights = (0..nr)
            .map(|i| {
                let sq = ctx.seq_row_sqrt_w[i];
                if sq > 1e-8 {
                    seq.token_advs[i] * (seq.weights[i].max(0.0) * seq_norm) / sq
                } else {
                    0.0
                }
            })
            .collect();
        let _ = vram_aware(engine).prefill_for_dream(
            &seq.ids,
            seq.p_len - 1,
            seq.ids.len() - 1,
            false,
            None,
            None,
            None,
            None,
            Some(&mut ctx),
            Some(relay_chunk),
        )?;
        if value_check > 0 {
            if let Some(v) = ctx.value.as_mut() {
                check_dy.push(
                    value_layers
                        .iter()
                        .map(|&l| v.targets[l].as_mut().map(|vt| std::mem::take(&mut vt.dy_w_seq)).unwrap_or_default())
                        .collect(),
                );
            }
        }
        s2_toks += nr;
        if (si + 1) % 20 == 0 || si + 1 == seqs.len() {
            let dt = t_s2.elapsed().as_secs_f64().max(1e-6);
            eprintln!(
                "  [Stage 2B] {}/{} seqs ({} resp tok) in {:.1}s ({:.0} resp tok/s)",
                si + 1,
                seqs.len(),
                s2_toks,
                dt,
                s2_toks as f64 / dt
            );
        }
    }

    // -------------------------------------------------------------------------
    // `--attn-value-targets`: solve `v_proj` FIRST (per KV head: C_g = R_g (G_g + lambda I)^-1),
    // then Stage 2C subtracts what it explains from the `o_proj` targets of the same layers.
    // -------------------------------------------------------------------------
    let mut value_adapters: Vec<LowRankAdapter> = Vec::new();
    let mut value_corr: Vec<Option<Vec<f32>>> = (0..n_layers).map(|_| None).collect();
    let mut value_c_full: Vec<Vec<f32>> = (0..n_layers).map(|_| Vec::new()).collect(); // [k, v_out] before rank truncation
    let mut value_r_full: Vec<Vec<f32>> = (0..n_layers).map(|_| Vec::new()).collect(); // [v_out, k] (--value-check)
    let mut value_solve_secs = 0.0f64;
    let mut value_resid_secs = 0.0f64;
    let mut value_resid_frac: Vec<(usize, f64)> = Vec::new();
    if value_on {
        let t_v = Instant::now();
        for &l in &value_layers {
            let rank_o = ctx.layer_targets[l]
                .iter()
                .find(|sl| sl.role == QWEN4_ROLE_ATTN_OUT)
                .map_or(0, |sl| sl.rank);
            let Some(vt) = ctx.value.as_mut().and_then(|v| v.targets[l].as_mut()) else { continue };
            let k = vt.rank;
            let (Some(d_g), Some(d_r)) = (vt.d_g, vt.d_r) else { continue };
            if k == 0 {
                continue;
            }
            let g_all = download_f32(b, d_g, n_kv * k * k, stream)?;
            let r_all = download_f32(b, d_r, v_out * k, stream)?; // [v_out, k]
            let mut c_t = vec![0.0f32; k * v_out]; // [k, v_out]
            for g in 0..n_kv {
                let mut g_mat = g_all[g * k * k..(g + 1) * k * k].to_vec();
                let mut diag_sum = 0.0f64;
                for i in 0..k {
                    diag_sum += g_mat[i * k + i] as f64;
                }
                let ridge = ((diag_sum / k as f64) * 0.05).max(1e-4) as f32;
                for i in 0..k {
                    g_mat[i * k + i] += ridge;
                }
                let mut r_t = vec![0.0f32; k * hd];
                for i in 0..hd {
                    for j in 0..k {
                        r_t[j * hd + i] = r_all[(g * hd + i) * k + j];
                    }
                }
                let cg = cholesky_solve(&g_mat, &r_t, k, hd); // [k, hd]
                for j in 0..k {
                    for i in 0..hd {
                        c_t[j * v_out + g * hd + i] = cg[j * hd + i];
                    }
                }
            }
            let (a_mat, b_mat, r_out) = svd_compress_woodbury(&host_q_v[l], &c_t, h, v_out, k, rank);
            let finite = a_mat.iter().all(|v| v.is_finite()) && b_mat.iter().all(|v| v.is_finite());
            if !finite || r_out == 0 {
                continue;
            }
            // The rank-truncated fit in `Q` coordinates: C = B (A Q)  [v_out, k]
            let aq = matmul_rm(&a_mat, &host_q_v[l], r_out, h, k);
            let c_fit = matmul_rm(&b_mat, &aq, v_out, r_out, k);
            vt.d_c = Some(alloc_upload_f32(b, &c_fit, stream)?);
            if rank_o > 0 {
                let d_corr = b.alloc_device(h * rank_o * 4)?;
                b.zero_f32(d_corr, h * rank_o, stream)?;
                vt.d_r_corr = Some(d_corr);
            }
            value_c_full[l] = c_t;
            if value_check > 0 {
                value_r_full[l] = r_all;
            }
            let key = layer_meta[l].v_key.clone().unwrap_or_else(|| engine.dream_target_key(l, QWEN4_ROLE_ATTN_VALUE));
            value_adapters.push(LowRankAdapter {
                key,
                layer_idx: l,
                role: TargetRole::Qwen4AttnValue,
                out_f: v_out,
                in_f: h,
                rank: r_out,
                a: a_mat,
                b: b_mat, // un-normalized ridge fit until Stage 2C is done
            });
        }
        value_solve_secs = t_v.elapsed().as_secs_f64();

        if value_check == 0 {
            // Stage 2C: forward-only pass, R_o -= sum_t delta_t (z_t Q_o)^T  (v first, o_proj on the residual)
            let t_c = Instant::now();
            ctx.op = Qwen4StreamOp::Stage2CValueResid;
            ctx.seq_dh_top = Vec::new();
            for seq in seqs.iter() {
                let nr = seq.ids.len() - seq.p_len;
                let seq_norm = 1.0f32 / (nr.max(1) as f32);
                ctx.seq_row_sqrt_w = (0..nr).map(|i| (seq.anchor_weights[i].max(0.0) * seq_norm).sqrt()).collect();
                ctx.seq_row_weights = Vec::new();
                let _ = vram_aware(engine).prefill_for_dream(
                    &seq.ids,
                    seq.p_len - 1,
                    seq.ids.len() - 1,
                    false,
                    None,
                    None,
                    None,
                    None,
                    Some(&mut ctx),
                    Some(relay_chunk),
                )?;
            }
            for &l in &value_layers {
                let rank_o = ctx.layer_targets[l]
                    .iter()
                    .find(|sl| sl.role == QWEN4_ROLE_ATTN_OUT)
                    .map_or(0, |sl| sl.rank);
                let d_r_o = ctx.layer_targets[l].iter().find(|sl| sl.role == QWEN4_ROLE_ATTN_OUT).and_then(|sl| sl.d_r);
                let Some(vt) = ctx.value.as_mut().and_then(|v| v.targets[l].as_mut()) else { continue };
                if let Some(d_corr) = vt.d_r_corr.take() {
                    let corr = download_f32(b, d_corr, h * rank_o, stream)?;
                    let _ = b.free_device(d_corr);
                    if let Some(d_r_o) = d_r_o {
                        let r_o = download_f32(b, d_r_o, h * rank_o, stream)?;
                        let (n_r, n_c) = (l2_norm(&r_o) as f64, l2_norm(&corr) as f64);
                        value_resid_frac.push((l, if n_r > 0.0 { n_c / n_r } else { 0.0 }));
                    }
                    value_corr[l] = Some(corr);
                }
            }
            value_resid_secs = t_c.elapsed().as_secs_f64();
            ctx.op = Qwen4StreamOp::Stage2BWoodbury;
            eprintln!(
                "[Stage 2C] v_proj solved in {:.2}s; residual pass over {} seqs in {:.2}s | ||corr||/||R_o|| per layer: {}",
                value_solve_secs,
                seqs.len(),
                value_resid_secs,
                value_resid_frac.iter().map(|(l, f)| format!("L{l}={f:.3}")).collect::<Vec<_>>().join(" ")
            );
        }

        // Normalize ||B||_F == 0.01 * ||Wv||_F (same 1% step convention as the other targets)
        for ad in &mut value_adapters {
            let b_norm = l2_norm(&ad.b);
            let w_norm = layer_meta[ad.layer_idx].v_norm;
            if b_norm.is_finite() && b_norm > 1e-12 && w_norm > 0.0 {
                let sc = 0.01 * w_norm / b_norm;
                for v in &mut ad.b {
                    *v *= sc;
                }
            } else {
                ad.a.fill(0.0);
                ad.b.fill(0.0);
            }
        }
    }

    // -------------------------------------------------------------------------
    // `--value-check N`: numeric check of the v_proj update, then exit.
    //   cos    = <dWv, grad> / (|dWv| |grad|), grad = exact gradient of the local loss
    //            L = sum_t <dy_t, block_out_t> w.r.t. v_proj (attention fixed, F32, no KV quantization)
    //   fd/an  = central finite difference of the SAME local loss through the real forward
    //            (FP8 value cache, serving attention kernel) divided by the analytic <grad, dWv>
    // -------------------------------------------------------------------------
    if value_check > 0 {
        let mut lora_v = build_qwen4_lora_gpu(b, &value_adapters, n_layers, engine.prefill_chunk.min(engine.sc.max_rows), stream)?;
        ctx.op = Qwen4StreamOp::None;
        let fd_scales = [1.0f32, 0.1f32];
        eprintln!("\n[Qwen4 --value-check] {} trajectories, {} QSA layers (dWv normalized to 1% of |Wv|)", seqs.len(), value_layers.len());
        eprintln!("  layer |  cos(rank-{rank}) | cos(full-k) | |grad Q|/|grad| | fd/analytic @1.0 | fd/analytic @0.1 |   <grad,dWv>");
        let mut rows_json: Vec<Value> = Vec::new();
        for (vi, &l) in value_layers.iter().enumerate() {
            let Some(ad) = value_adapters.iter().find(|a| a.layer_idx == l) else { continue };
            let Some(d_grad) = ctx.value.as_ref().and_then(|v| v.targets[l].as_ref()).and_then(|vt| vt.d_grad) else { continue };
            let grad = download_f32(b, d_grad, v_out * h, stream)?; // [v_out, h]
            let r = ad.rank;
            let k = host_q_v[l].len() / h.max(1);
            let g_norm = grad.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
            // <grad, B A> = sum_ij B[i,j] (grad A^T)[i,j]
            let a_t: Vec<f32> = {
                let mut t = vec![0.0f32; h * r];
                for j in 0..r {
                    for c_i in 0..h {
                        t[c_i * r + j] = ad.a[j * h + c_i];
                    }
                }
                t
            };
            let gat = matmul_rm(&grad, &a_t, v_out, h, r); // [v_out, r]
            let inner: f64 = gat.iter().zip(ad.b.iter()).map(|(&x, &y)| (x as f64) * (y as f64)).sum();
            // |B A|^2 = sum (B^T B) o (A A^T)
            let mut dw2 = 0.0f64;
            for p_i in 0..r {
                for q_i in 0..r {
                    let mut btb = 0.0f64;
                    for i in 0..v_out {
                        btb += (ad.b[i * r + p_i] as f64) * (ad.b[i * r + q_i] as f64);
                    }
                    let mut aat = 0.0f64;
                    for c_i in 0..h {
                        aat += (ad.a[p_i * h + c_i] as f64) * (ad.a[q_i * h + c_i] as f64);
                    }
                    dw2 += btb * aat;
                }
            }
            let dw_norm = dw2.max(0.0).sqrt();
            let cos_r = if g_norm > 0.0 && dw_norm > 0.0 { inner / (g_norm * dw_norm) } else { 0.0 };
            // Before rank truncation: dW = C Q^T, <grad, dW> = sum (grad Q)[i,j] C[i,j]
            let gq = matmul_rm(&grad, &host_q_v[l], v_out, h, k); // [v_out, k]
            let gq_norm = gq.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
            let c_t = &value_c_full[l];
            let mut inner_k = 0.0f64;
            for i in 0..v_out {
                for j in 0..k {
                    inner_k += (gq[i * k + j] as f64) * (c_t[j * v_out + i] as f64);
                }
            }
            let c_norm = c_t.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
            let cos_k = if g_norm > 0.0 && c_norm > 0.0 { inner_k / (g_norm * c_norm) } else { 0.0 };
            let in_basis = if g_norm > 0.0 { gq_norm / g_norm } else { 0.0 };
            // Where the cosine goes, all inside the basis (vs grad Q):
            //   cos_pull  : R_v (pseudo-inverse pullback) before the Gram solve
            //   cos_in    : shared-Gram ridge solution C (what the update uses)
            //   cos_exact : per-output-dim Gram with the gate inside (exact ridge), and its cosine to C
            let cosf = |a: &[f64], bb: &[f64]| -> f64 {
                let (mut ab, mut aa, mut b2) = (0.0f64, 0.0f64, 0.0f64);
                for (x, y) in a.iter().zip(bb.iter()) {
                    ab += x * y;
                    aa += x * x;
                    b2 += y * y;
                }
                if aa > 0.0 && b2 > 0.0 { ab / (aa.sqrt() * b2.sqrt()) } else { 0.0 }
            };
            let gq64: Vec<f64> = gq.iter().map(|&x| x as f64).collect(); // [v_out, k]
            let c_vk: Vec<f64> = {
                let mut t = vec![0.0f64; v_out * k];
                for i in 0..v_out {
                    for j in 0..k {
                        t[i * k + j] = c_t[j * v_out + i] as f64;
                    }
                }
                t
            };
            let r_vk: Vec<f64> = value_r_full[l].iter().map(|&x| x as f64).collect();
            let cos_pull = if r_vk.len() == gq64.len() { cosf(&r_vk, &gq64) } else { 0.0 };
            let cos_in = cosf(&c_vk, &gq64);
            let (mut cos_exact, mut cos_exact_vs_shared) = (0.0f64, 0.0f64);
            if let Some(d_gx) = ctx.value.as_ref().and_then(|v| v.targets[l].as_ref()).and_then(|vt| vt.d_gx) {
                if r_vk.len() == v_out * k {
                    let gx = download_f32(b, d_gx, v_out * k * k, stream)?;
                    let mut c_ex = vec![0.0f64; v_out * k];
                    for i in 0..v_out {
                        let mut g_mat = gx[i * k * k..(i + 1) * k * k].to_vec();
                        let mut diag_sum = 0.0f64;
                        for a in 0..k {
                            diag_sum += g_mat[a * k + a] as f64;
                        }
                        let ridge = ((diag_sum / k as f64) * 0.05).max(1e-12) as f32;
                        for a in 0..k {
                            g_mat[a * k + a] += ridge;
                        }
                        let rhs: Vec<f32> = (0..k).map(|j| value_r_full[l][i * k + j]).collect();
                        let ci = cholesky_solve(&g_mat, &rhs, k, 1);
                        for j in 0..k {
                            c_ex[i * k + j] = ci[j] as f64;
                        }
                    }
                    cos_exact = cosf(&c_ex, &gq64);
                    cos_exact_vs_shared = cosf(&c_ex, &c_vk);
                }
            }
            // Reference: the existing o_proj target of the same layer, ridge solution vs its own gradient R_o.
            let mut cos_o_ref = 0.0f64;
            if let Some(slot) = ctx.layer_targets[l].iter().find(|sl| sl.role == QWEN4_ROLE_ATTN_OUT) {
                if let (Some(d_g), Some(d_r)) = (slot.d_g, slot.d_r) {
                    let ko = slot.rank;
                    if ko > 0 {
                        let mut g_mat = download_f32(b, d_g, ko * ko, stream)?;
                        let r_o = download_f32(b, d_r, slot.out_f * ko, stream)?; // [out_f, ko]
                        let mut diag_sum = 0.0f64;
                        for a in 0..ko {
                            diag_sum += g_mat[a * ko + a] as f64;
                        }
                        let ridge = ((diag_sum / ko as f64) * 0.05).max(1e-4) as f32;
                        for a in 0..ko {
                            g_mat[a * ko + a] += ridge;
                        }
                        let mut r_t = vec![0.0f32; ko * slot.out_f];
                        for i in 0..slot.out_f {
                            for j in 0..ko {
                                r_t[j * slot.out_f + i] = r_o[i * ko + j];
                            }
                        }
                        let c_o = cholesky_solve(&g_mat, &r_t, ko, slot.out_f);
                        let a64: Vec<f64> = c_o.iter().map(|&x| x as f64).collect();
                        let b64: Vec<f64> = r_t.iter().map(|&x| x as f64).collect();
                        cos_o_ref = cosf(&a64, &b64);
                    }
                }
            }

            // Finite differences of the local loss through the real forward pass.
            let zero_sc = vec![0.0f32; n_layers];
            let mut fd_ratio = [0.0f64; 2];
            for (fi, &fs) in fd_scales.iter().enumerate() {
                let mut l_pm = [0.0f64; 2];
                for (pi, sign) in [1.0f32, -1.0f32].iter().enumerate() {
                    lora_v.scales.copy_from_slice(&zero_sc);
                    lora_v.value_scales.copy_from_slice(&zero_sc);
                    lora_v.value_scales[l] = sign * fs;
                    for (si, seq) in seqs.iter().enumerate() {
                        let nr = seq.ids.len() - seq.p_len;
                        let seq_norm = 1.0f32 / (nr.max(1) as f32);
                        if let Some(v) = ctx.value.as_mut() {
                            v.capture_block_out = Some(l);
                            v.cap_block_out.clear();
                        }
                        let _ = vram_aware(engine).prefill_for_dream(
                            &seq.ids,
                            seq.p_len - 1,
                            seq.ids.len() - 1,
                            false,
                            Some(&lora_v),
                            None,
                            None,
                            None,
                            Some(&mut ctx),
                            Some(eval_chunk),
                        )?;
                        let cap = ctx.value.as_mut().map(|v| std::mem::take(&mut v.cap_block_out)).unwrap_or_default();
                        let dyw = &check_dy[si][vi];
                        if cap.len() != nr * h || dyw.len() != nr * h {
                            continue;
                        }
                        for t in 0..nr {
                            let sqw = ((seq.anchor_weights[t].max(0.0) * seq_norm).sqrt()) as f64;
                            let mut dot = 0.0f64;
                            for d in 0..h {
                                dot += (dyw[t * h + d] as f64) * (cap[t * h + d] as f64);
                            }
                            l_pm[pi] += sqw * dot;
                        }
                    }
                }
                let fd = (l_pm[0] - l_pm[1]) / (2.0 * fs as f64);
                fd_ratio[fi] = if inner.abs() > 0.0 { fd / inner } else { 0.0 };
            }
            if let Some(v) = ctx.value.as_mut() {
                v.capture_block_out = None;
            }
            eprintln!(
                "  L{l:02}   |     {cos_r:+.4}    |   {cos_k:+.4}   |      {in_basis:.4}     |      {:+.4}      |      {:+.4}      | {inner:+.4e}",
                fd_ratio[0], fd_ratio[1]
            );
            eprintln!(
                "        in-basis: cos(R_v,gradQ)={cos_pull:+.4} cos(C,gradQ)={cos_in:+.4} | exact-Gram: cos(C_ex,gradQ)={cos_exact:+.4} cos(C_ex,C)={cos_exact_vs_shared:+.4} | o_proj ref cos(C_o,R_o)={cos_o_ref:+.4}"
            );
            rows_json.push(serde_json::json!({
                "layer": l,
                "cos_rank_r": cos_r,
                "cos_full_k": cos_k,
                "grad_in_basis_frac": in_basis,
                "fd_over_analytic_s1": fd_ratio[0],
                "fd_over_analytic_s0p1": fd_ratio[1],
                "in_basis_cos_pullback_r": cos_pull,
                "in_basis_cos_shared_gram": cos_in,
                "in_basis_cos_exact_gram": cos_exact,
                "cos_exact_vs_shared_gram": cos_exact_vs_shared,
                "o_proj_ref_cos_solution_vs_gradient": cos_o_ref,
                "inner": inner,
                "grad_norm": g_norm,
            }));
        }
        let check_path = args.out_overlay.with_file_name("value_check.json");
        if let Some(parent) = check_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::write(
            &check_path,
            serde_json::to_string_pretty(&serde_json::json!({
                "trajectories": seqs.len(),
                "response_tokens": total_train_toks,
                "rank": rank,
                "basis_cols": k_sk_q,
                "layers": rows_json,
            }))?,
        )?;
        eprintln!("[Qwen4 --value-check] saved {}", check_path.display());
        free_qwen4_lora_gpu(b, lora_v);
        engine.free_dream_unembed_scratch(usc);
        return Ok(serde_json::json!({"mode": "diagnostic"}));
    }

    // Solve closed-form Woodbury `G @ C^T = R^T` + Eckart-Young SVD compression to `rank` + 1% norm!
    let mut adapters: Vec<LowRankAdapter> = Vec::with_capacity(n_layers * 2);
    let mut n_dropped_targets = 0usize;
    let mut soft_seen: Vec<f64> = Vec::new();
    for l in 0..n_layers {
        for (si, slot) in ctx.layer_targets[l].iter_mut().enumerate() {
            let k_got = slot.rank;
            if k_got == 0 {
                continue;
            }
            let d_g = slot.d_g.take().unwrap();
            let d_r = slot.d_r.take().unwrap();
            let mut g_mat = download_f32(b, d_g, k_got * k_got, stream)?;
            let mut r_mat = download_f32(b, d_r, slot.out_f * k_got, stream)?; // [out_f, k_got]
            if slot.role == QWEN4_ROLE_ATTN_OUT {
                // `--attn-value-targets`: o_proj fits what the already-solved v_proj did not explain.
                if let Some(corr) = value_corr[l].as_ref() {
                    if corr.len() == r_mat.len() {
                        for (rv, cv) in r_mat.iter_mut().zip(corr.iter()) {
                            *rv -= *cv;
                        }
                    }
                }
            }
            let _ = b.free_device(d_g);
            let _ = b.free_device(d_r);
            if let Some(d_q) = slot.d_q.take() {
                let _ = b.free_device(d_q);
            }

            // Ridge regularization: lambda = ridge_mult * mean_diag(G) (default 0.05)
            let mut diag_sum = 0.0f64;
            for i in 0..k_got {
                diag_sum += g_mat[i * k_got + i] as f64;
            }
            let ridge_mult = if args.ridge_mult > 0.0 { args.ridge_mult as f64 } else { 0.05 };
            let ridge = ((diag_sum / k_got as f64) * ridge_mult).max(1e-4) as f32;
            for i in 0..k_got {
                g_mat[i * k_got + i] += ridge;
            }
            // `--protect-soft F`: + F * (tr G / k) * sum_j s_j u_j u_j^T with u_j = Q^T v_j, i.e. changing
            // the output along an earlier-overlay input direction v_j costs as much as F average data
            // directions (times its relative strength s_j). Tonight's data can still win it over.
            if let Some((v, nk, rel)) = soft_dirs.get(&(l, slot.role)) {
                let (nk, q) = (*nk, &host_q[l][si]);
                let lam = args.protect_soft as f64 * diag_sum / k_got as f64;
                let mut u = vec![0.0f64; k_got * nk]; // [k_got, nk] = Q^T V
                for i in 0..slot.in_f {
                    let qr = &q[i * k_got..(i + 1) * k_got];
                    let vr = &v[i * nk..(i + 1) * nk];
                    for a in 0..k_got {
                        let qa = qr[a] as f64;
                        if qa == 0.0 {
                            continue;
                        }
                        for j in 0..nk {
                            u[a * nk + j] += qa * vr[j] as f64;
                        }
                    }
                }
                let mut seen = 0.0f64;
                for j in 0..nk {
                    let w = lam * rel[j];
                    for a in 0..k_got {
                        let ua = u[a * nk + j];
                        seen += rel[j] * ua * ua;
                        for c in 0..k_got {
                            g_mat[a * k_got + c] += (w * ua * u[c * nk + j]) as f32;
                        }
                    }
                }
                soft_seen.push(seen / rel.iter().sum::<f64>().max(1e-300));
            }

            // Transpose R [out_f, k_got] -> R_t [k_got, out_f] for `cholesky_solve(G, R_t)`
            let mut r_t = vec![0.0f32; k_got * slot.out_f];
            for o in 0..slot.out_f {
                for j in 0..k_got {
                    r_t[j * slot.out_f + o] = r_mat[o * k_got + j];
                }
            }
            let c_t = cholesky_solve(&g_mat, &r_t, k_got, slot.out_f); // [k_got, out_f]
            let (mut a_mat, mut b_mat, r_out) =
                svd_compress_woodbury(&host_q[l][si], &c_t, slot.in_f, slot.out_f, k_got, rank);

            // Unit-normalize ||B||_F == 0.01 * ||W||_F (exact 1% weight step scale)
            let w_norm = match slot.role {
                QWEN4_ROLE_ATTN_OUT => layer_meta[l].attn_norm,
                QWEN4_ROLE_ATTN_PRE => layer_meta[l].pre_norm,
                _ => layer_meta[l].sh_norm,
            };
            let b_norm = l2_norm(&b_mat);
            if b_norm.is_finite() && b_norm > 1e-12 && a_mat.iter().all(|v| v.is_finite()) && b_mat.iter().all(|v| v.is_finite()) {
                let target_b = 0.01 * w_norm;
                let sc = target_b / b_norm;
                for v in &mut b_mat {
                    *v *= sc;
                }
            } else {
                // A target with no usable solution must never pass silently: it contributes nothing.
                let nf = |v: &[f32]| v.iter().filter(|x| !x.is_finite()).count();
                eprintln!(
                    "[Stage 2B] WARNING: L{l} role={} has no usable solution and is dropped (non-finite: G {}/{}, R {}/{}, C {}/{}, Q {}/{}; |B|={b_norm:e})",
                    slot.role,
                    nf(&g_mat),
                    g_mat.len(),
                    nf(&r_mat),
                    r_mat.len(),
                    nf(&c_t),
                    c_t.len(),
                    nf(&host_q[l][si]),
                    host_q[l][si].len()
                );
                n_dropped_targets += 1;
                a_mat.fill(0.0);
                b_mat.fill(0.0);
            }

            let (role_enum, key) = match slot.role {
                QWEN4_ROLE_ATTN_OUT => (TargetRole::Qwen4AttnOut, layer_meta[l].attn_key.clone()),
                QWEN4_ROLE_ATTN_PRE => (TargetRole::Qwen4AttnPre, layer_meta[l].pre_key.clone().unwrap_or_default()),
                _ => (TargetRole::Qwen4SharedDown, layer_meta[l].sh_key.clone()),
            };
            adapters.push(LowRankAdapter {
                key,
                layer_idx: l,
                role: role_enum,
                out_f: slot.out_f,
                in_f: slot.in_f,
                rank: r_out,
                a: a_mat,
                b: b_mat,
            });
        }
    }
    if !soft_seen.is_empty() {
        eprintln!(
            "[Stage 2B] protect-soft: {} targets; tonight's subspace holds {:.1}% of the earlier overlay's (strength-weighted) input directions",
            soft_seen.len(),
            100.0 * soft_seen.iter().sum::<f64>() / soft_seen.len() as f64
        );
    }
    adapters.extend(value_adapters.iter().cloned());
    if let Some(p) = ctx.pre.take() {
        for d in [p.d_dout, p.d_q_rot, p.d_dq, p.d_topk] {
            let _ = b.free_device(d);
        }
    }
    if let Some(v) = ctx.value.take() {
        for vt in v.targets.into_iter().flatten() {
            for d in [vt.d_sk, vt.d_q, vt.d_g, vt.d_r, vt.d_x_full, vt.d_x_q, vt.d_pull, vt.d_c, vt.d_r_corr, vt.d_grad, vt.d_gx]
                .into_iter()
                .flatten()
            {
                let _ = b.free_device(d);
            }
        }
        for d in [v.d_probs, v.d_w, v.d_xbar, v.d_g_rand, v.d_u, v.d_z, v.d_zg, v.d_xg, v.d_delta] {
            let _ = b.free_device(d);
        }
    }
    eprintln!(
        "[Stage 2B] Full-40L Method-B VJP + Woodbury solved {} LoRA targets (rank={}) in {:.2}s",
        adapters.len(),
        rank,
        t_s2.elapsed().as_secs_f64()
    );
    if n_dropped_targets > 0 {
        eprintln!("[Stage 2B] WARNING: {n_dropped_targets} target(s) had no usable solution; the overlay will not contain them.");
    }

    // =========================================================================
    // STAGE 3: Symmetric 8-Block Equal-KL Huberized Non-Negative Method X QP
    // =========================================================================
    let t_s3 = Instant::now();
    // 8 symmetric blocks of 5 layers each across ALL 40 layers (ZERO Coda bias!)
    let mut blocks: Vec<Q4DepthBlock> = vec![
        Q4DepthBlock { name: "B0_L00-04", layers: (0..5).collect(), probe_eps: 0.30, kind: Q4BlockKind::Main },
        Q4DepthBlock { name: "B1_L05-09", layers: (5..10).collect(), probe_eps: 0.30, kind: Q4BlockKind::Main },
        Q4DepthBlock { name: "B2_L10-14", layers: (10..15).collect(), probe_eps: 0.30, kind: Q4BlockKind::Main },
        Q4DepthBlock { name: "B3_L15-19", layers: (15..20).collect(), probe_eps: 0.30, kind: Q4BlockKind::Main },
        Q4DepthBlock { name: "B4_L20-24", layers: (20..25).collect(), probe_eps: 0.30, kind: Q4BlockKind::Main },
        Q4DepthBlock { name: "B5_L25-29", layers: (25..30).collect(), probe_eps: 0.30, kind: Q4BlockKind::Main },
        Q4DepthBlock { name: "B6_L30-34", layers: (30..35).collect(), probe_eps: 0.30, kind: Q4BlockKind::Main },
        Q4DepthBlock { name: "B7_L35-39", layers: (35..40).collect(), probe_eps: 0.30, kind: Q4BlockKind::Main },
    ];
    if value_on && !value_adapters.is_empty() {
        // The v_proj adapters get their own Equal-KL blocks (lower / upper QSA layers) and the same line search.
        let lo: Vec<usize> = value_layers.iter().copied().filter(|&l| l < n_layers / 2).collect();
        let hi: Vec<usize> = value_layers.iter().copied().filter(|&l| l >= n_layers / 2).collect();
        if !lo.is_empty() {
            blocks.push(Q4DepthBlock { name: "V0_QSA_lower", layers: lo, probe_eps: 0.30, kind: Q4BlockKind::Value });
        }
        if !hi.is_empty() {
            blocks.push(Q4DepthBlock { name: "V1_QSA_upper", layers: hi, probe_eps: 0.30, kind: Q4BlockKind::Value });
        }
    }
    if pre_on {
        // Gate (GDN) and q_proj (QSA) adapters: own Equal-KL blocks per half of the network, same line search.
        for (is_gdn, names) in [(true, ["Z0_GDN_lower", "Z1_GDN_upper"]), (false, ["Q0_QSA_lower", "Q1_QSA_upper"])] {
            for (half, name) in names.into_iter().enumerate() {
                let layers: Vec<usize> = (0..n_layers)
                    .filter(|&l| layer_meta[l].pre_key.is_some())
                    .filter(|&l| matches!(engine.cfg.layer_kinds[l], Qwen4LayerKind::LinearAttention) == is_gdn)
                    .filter(|&l| (l >= n_layers / 2) == (half == 1))
                    .collect();
                if !layers.is_empty() {
                    blocks.push(Q4DepthBlock { name, layers, probe_eps: 0.30, kind: Q4BlockKind::Pre });
                }
            }
        }
    }
    let n_blk = blocks.len();
    // (layer scales, v_proj scales, gate / query scales) for a per-block scale vector
    let split_scales = |blk_scales: &[f32]| -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut sc = vec![0.0f32; n_layers];
        let mut vsc = vec![0.0f32; n_layers];
        let mut psc = vec![0.0f32; n_layers];
        for (bi, blk) in blocks.iter().enumerate() {
            for &l in &blk.layers {
                match blk.kind {
                    Q4BlockKind::Main => sc[l] = blk_scales[bi],
                    Q4BlockKind::Value => vsc[l] = blk_scales[bi],
                    Q4BlockKind::Pre => psc[l] = blk_scales[bi],
                }
            }
        }
        (sc, vsc, psc)
    };

    // Select up to 32 strictly PAIRED, balanced calibration sequences (matched +adv/-adv per task,
    // stratified across Tool & Code tasks, plus OPSD episodes if present) so Stage 3/4 measures
    // true zero-sum contrastive preference gain rather than unbalanced length/entropy drift!
    let mut cal_indices: Vec<usize> = Vec::new();
    {
        let mut by_tid: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
        let mut opsd_idx: Vec<usize> = Vec::new();
        for (i, s) in seqs.iter().enumerate() {
            if s.is_opsd && s.passed {
                opsd_idx.push(i);
            } else {
                by_tid.entry(s.task_id.as_str()).or_default().push(i);
            }
        }
        let mut tool_pairs: Vec<(usize, usize)> = Vec::new();
        let mut code_pairs: Vec<(usize, usize)> = Vec::new();
        for idxs in by_tid.values() {
            let best_pos = idxs.iter().copied().filter(|&i| seqs[i].adv > 0.0).max_by(|&a, &b| seqs[a].adv.total_cmp(&seqs[b].adv));
            let best_neg = idxs.iter().copied().filter(|&i| seqs[i].adv < 0.0).min_by(|&a, &b| seqs[a].adv.total_cmp(&seqs[b].adv));
            if let (Some(p), Some(n)) = (best_pos, best_neg) {
                if seqs[p].is_tool {
                    tool_pairs.push((p, n));
                } else {
                    code_pairs.push((p, n));
                }
            }
        }
        let max_pairs: usize = if opsd_idx.is_empty() { 16 } else { 10 };
        let half = max_pairs / 2;
        let take_tool = tool_pairs.len().min(half.max(max_pairs.saturating_sub(code_pairs.len())));
        let take_code = code_pairs.len().min(max_pairs.saturating_sub(take_tool));
        let pick_even = |v: &[(usize, usize)], k: usize, out: &mut Vec<usize>| {
            if k == 0 || v.is_empty() {
                return;
            }
            let stride = v.len() as f64 / k as f64;
            for j in 0..k {
                let (p, n) = v[((j as f64 * stride) as usize).min(v.len() - 1)];
                out.push(p);
                out.push(n);
            }
        };
        pick_even(&tool_pairs, take_tool, &mut cal_indices);
        pick_even(&code_pairs, take_code, &mut cal_indices);
        let opsd_budget = 32usize.saturating_sub(cal_indices.len());
        if args.style_share < 1.0 && opsd_budget > 0 {
            let les_idx: Vec<usize> = opsd_idx.iter().copied().filter(|&i| !seqs[i].lesson.is_empty()).collect();
            let oth_idx: Vec<usize> = opsd_idx.iter().copied().filter(|&i| seqs[i].lesson.is_empty()).collect();
            let target_les = ((opsd_budget * 3) / 4).max(1).min(les_idx.len());
            let target_oth = opsd_budget.saturating_sub(target_les).min(oth_idx.len());
            let extra_les = opsd_budget.saturating_sub(target_les + target_oth).min(les_idx.len().saturating_sub(target_les));
            pick_strided(&les_idx, target_les + extra_les, &mut cal_indices);
            pick_strided(&oth_idx, target_oth, &mut cal_indices);
        } else {
            pick_strided(&opsd_idx, opsd_budget, &mut cal_indices);
        }
        if cal_indices.is_empty() {
            let all_idx: Vec<usize> = (0..seqs.len()).collect();
            pick_strided(&all_idx, 32, &mut cal_indices);
        }
    }
    let cal_seqs: Vec<&Q4Seq> = cal_indices.iter().map(|&i| &seqs[i]).collect();

    let use_frozen_s3 = args.routes != "live";
    let mut cal_routes: Vec<Option<Qwen4RouteTrace>> = Vec::with_capacity(cal_seqs.len());
    if use_frozen_s3 {
        for seq in &cal_seqs {
            let mut rtr = Qwen4RouteTrace::new(n_layers, seq.ids.len());
            let _ = vram_aware(engine).prefill_for_dream(
                &seq.ids,
                seq.p_len - 1,
                seq.ids.len() - 1,
                false,
                None,
                None,
                Some(&mut rtr),
                None,
                None,
                Some(eval_chunk),
            )?;
            cal_routes.push(Some(rtr));
        }
    } else {
        cal_routes.resize_with(cal_seqs.len(), || None);
    }

    let mut lora_gpu = build_qwen4_lora_gpu(b, &adapters, n_layers, engine.prefill_chunk.min(engine.sc.max_rows), stream)?;

    // Probe each block independently -> equalize KL curvature -> solve NNQP!
    // When `--canary-ref-base` is active, probe incremental KL against `stage3_canaries`
    // (the overlaid weights) so prior-night drift does not distort per-block curvature.
    let s3_canaries: &[Q4Canary] = if stage3_canaries.is_empty() { &canaries } else { &stage3_canaries };
    let mut blk_gain = vec![0.0f64; n_blk];
    let mut blk_kl = vec![0.0f64; n_blk];
    let mut blk_eps = vec![0.0f64; n_blk];
    eprintln!("[Stage 3] Probing {} symmetric depth blocks (routes={})...", n_blk, if use_frozen_s3 { "frozen" } else { "live" });
    for (bi, blk) in blocks.iter().enumerate() {
        let mut probe = vec![0.0f32; n_blk];
        probe[bi] = blk.probe_eps;
        let (sc, vsc, psc) = split_scales(&probe);
        let (gain, kl_full, kl_t1, flip, _, _) = eval_qwen4_candidate(
            &mut *engine,
            &usc,
            &mut lora_gpu,
            &sc,
            &vsc,
            &psc,
            s3_canaries,
            None,
            &cal_seqs,
            &cal_routes,
            use_frozen_s3,
            eval_chunk,
        )?;
        blk_gain[bi] = gain;
        blk_kl[bi] = kl_full.max(kl_t1).max(1e-9);
        blk_eps[bi] = blk.probe_eps as f64;
        let g_per_sqrt_kl = gain / blk_kl[bi].sqrt();
        eprintln!(
            "  {} (eps={:.2}): gain={:+.5}  can_kl_full={:.6}  can_kl_t1={:.6}  g/sqrt(KL)={:+.4}  flip={:.2}%",
            blk.name,
            blk.probe_eps,
            gain,
            kl_full,
            kl_t1,
            g_per_sqrt_kl,
            flip * 100.0
        );
    }

    // Build Equal-KL diagonal + slight pairwise regularization NNQP:
    //   Maximize sum_i (gain_i / eps_i) * s_i  subject to  sum_i (kl_i / eps_i^2) * s_i^2 <= budget, s_i >= 0
    // In normalized KL coordinates u_i = s_i * sqrt(kl_i) / eps_i:
    //   slope_i = gain_i / sqrt(kl_i), H = I (plus small 0.05 off-diagonal safety coupling)
    let mut h_mat = vec![0.0f64; n_blk * n_blk];
    let mut rhs = vec![0.0f64; n_blk];
    for i in 0..n_blk {
        rhs[i] = (blk_gain[i] / blk_kl[i].sqrt()).max(0.0);
        for j in 0..n_blk {
            h_mat[i * n_blk + j] = if i == j { 1.0 } else { 0.05 };
        }
    }
    let mut u_opt = solve_nnqp(&h_mat, &rhs, n_blk, 2000);
    // Anti-collapse per-block KL share ceiling (default 1.0 = off; e.g. 0.30 prevents B7 from taking
    // ~50% of the KL budget and starving mid-spine context blocks like B4/B5).
    if args.max_block_share < 0.999 {
        let cap = (args.max_block_share as f64).clamp(0.15, 1.0);
        cap_block_kl_shares(&mut u_opt, cap);
    }
    // Prune negligible (<2% KL-share) noise blocks so tiny early-layer scales (e.g. B0=0.1%)
    // do not wake up 40-layer MoE top-8 routing cascades for practically zero gain.
    let pruned = prune_small_kl_blocks(&mut u_opt, 0.02);
    if !pruned.is_empty() {
        let desc: Vec<String> = pruned
            .iter()
            .map(|&(bi, pct)| format!("{}({:.1}%)", blocks[bi].name, pct * 100.0))
            .collect();
        eprintln!("[Stage 3] pruned negligible blocks (<2% KL share): {}", desc.join(" "));
    }
    let mut base_blk_scales = vec![0.0f32; n_blk];
    let u_norm: f64 = u_opt.iter().map(|x| x * x).sum::<f64>().sqrt();
    if u_norm > 1e-12 {
        let target_sqrt_kl = (args.max_can_kl as f64).sqrt();
        for i in 0..n_blk {
            let u_i = u_opt[i] / u_norm * target_sqrt_kl;
            base_blk_scales[i] = (u_i * blk_eps[i] / blk_kl[i].sqrt()) as f32;
        }
    }
    eprintln!(
        "[Stage 3] NNQP solved in {:.2}s | raw block scales: {:?}",
        t_s3.elapsed().as_secs_f64(),
        base_blk_scales.iter().map(|&x| (x * 1000.0).round() / 1000.0).collect::<Vec<_>>()
    );

    // =========================================================================
    // STAGE 4: Hard Canary KL Ray Line Search + Live-Route & BF16 Serve-Time Audit!
    // =========================================================================
    let t_s4 = Instant::now();
    let live_gate = args.max_live_can_kl > 0.0 && use_frozen_s3;
    let two_tier_base_kl = args.max_base_can_kl > 0.0 && ref_base;
    let step_canaries: &[Q4Canary] = if two_tier_base_kl { s3_canaries } else { &canaries };
    let mut taus: Vec<f32> = vec![0.0, 0.125, 0.25, 0.4, 0.6, 0.8, 1.0, 1.25, 1.6, 2.0, 2.6];
    if live_gate {
        // Live-route KL can bind far earlier than the frozen one: give the search smaller steps.
        taus.splice(1..1, [0.03, 0.0625]);
    }
    let mut best_tau = 0.0f32;
    let mut best_gain = 0.0f64;
    let mut best_kl_full = 0.0f64;
    let mut best_kl_t1 = 0.0f64;
    let mut best_base_kl_full = 0.0f64;
    let mut best_base_kl_t1 = 0.0f64;
    let mut best_flip = 0.0f64;

    eprintln!(
        "[Stage 4] Hard Canary KL ray line search (max_can_kl={:.5}{}, eval_routes={})...",
        args.max_can_kl,
        if args.max_base_can_kl > 0.0 { format!(", max_base_can_kl={:.5}", args.max_base_can_kl) } else { String::new() },
        if use_frozen_s3 { "frozen + live audit" } else { "live" }
    );
    if ref_base {
        let zero_sc = vec![0.0f32; n_layers];
        let (_, zkf, zkt, _, _, _) = eval_qwen4_candidate(
            &mut *engine,
            &usc,
            &mut lora_gpu,
            &zero_sc,
            &zero_sc,
            &zero_sc,
            &canaries,
            None,
            &[],
            &[],
            use_frozen_s3,
            eval_chunk,
        )?;
        best_base_kl_full = zkf;
        best_base_kl_t1 = zkt;
        eprintln!(
            "  tau=0.000 (init_overlay vs base): can_kl_full={:.6}  can_kl_t1={:.6}",
            zkf, zkt
        );
    }
    // Measure Qwen4's discrete MoE routing / sparse-indexer butterfly-effect floor for THIS exact
    // active block mask at tau = 1e-5 (~1e-7 relative weight perturbation, zero real learning step).
    // Measured against `s3_canaries` (the overlaid weights) so under `--canary-ref-base` prior-night
    // drift from base is NOT subtracted out.
    let mut live_floor_kl_full = 0.0f64;
    let mut live_floor_kl_t1 = 0.0f64;
    let mut live_floor_flip = 0.0f64;
    let has_active_blocks = base_blk_scales.iter().any(|&x| x.abs() > 1e-8);
    if use_frozen_s3 && has_active_blocks {
        let floor_blk: Vec<f32> = base_blk_scales.iter().map(|&x| x * 1e-5).collect();
        let (f_sc, f_vsc, f_psc) = split_scales(&floor_blk);
        let (_, fkf, fkt, ffl, _, _) = eval_qwen4_candidate(
            &mut *engine,
            &usc,
            &mut lora_gpu,
            &f_sc,
            &f_vsc,
            &f_psc,
            s3_canaries,
            None,
            &[],
            &[],
            false,
            eval_chunk,
        )?;
        live_floor_kl_full = fkf;
        live_floor_kl_t1 = fkt;
        live_floor_flip = ffl;
        eprintln!(
            "  [Stage 4 Live-Route Floor] tau=1e-5: floor_kl_full={:.6}  floor_kl_t1={:.6}  top8_flip={:.2}%",
            live_floor_kl_full,
            live_floor_kl_t1,
            live_floor_flip * 100.0
        );
    }
    for &tau in &taus {
        if tau == 0.0 {
            continue;
        }
        let tau_scales: Vec<f32> = base_blk_scales.iter().map(|&x| x * tau).collect();
        let (sc, vsc, psc) = split_scales(&tau_scales);
        let (gain, kl_full, kl_t1, flip, _, _) = eval_qwen4_candidate(
            &mut *engine,
            &usc,
            &mut lora_gpu,
            &sc,
            &vsc,
            &psc,
            step_canaries,
            None,
            &cal_seqs,
            &cal_routes,
            use_frozen_s3,
            eval_chunk,
        )?;
        let kl_eff = kl_full.max(kl_t1);
        let step_ok = kl_eff <= args.max_can_kl as f64;
        // Under two-tier `--max-base-can-kl`, measure cumulative KL on `canaries` using the base
        // weights' own frozen routes (not `s3_canaries`' overlaid routes, which would add a ~0.004
        // routing-mismatch offset). Only run when the step cap already passed (canaries only: ~1.5s).
        let (bkf, bkt) = if two_tier_base_kl && step_ok {
            let (_, kbf, kbt, _, _, _) = eval_qwen4_candidate(
                &mut *engine,
                &usc,
                &mut lora_gpu,
                &sc,
                &vsc,
                &psc,
                &canaries,
                None,
                &[],
                &[],
                use_frozen_s3,
                eval_chunk,
            )?;
            (kbf, kbt)
        } else {
            (kl_full, kl_t1)
        };
        let base_kl_eff = bkf.max(bkt);
        let base_ok = args.max_base_can_kl <= 0.0 || !step_ok || base_kl_eff <= args.max_base_can_kl as f64;
        let mut ok = step_ok && base_ok;
        // `--max-live-can-kl`: the same canaries with live routes (no calibration sequences, so cheap),
        // gating on excess KL above the tau=1e-5 discrete routing floor.
        let mut live_note = String::new();
        if live_gate {
            let (_, lkf, lkt, lfl, _, _) = eval_qwen4_candidate(
                &mut *engine,
                &usc,
                &mut lora_gpu,
                &sc,
                &vsc,
                &psc,
                step_canaries,
                None,
                &[],
                &[],
                false,
                eval_chunk,
            )?;
            let excess_lkf = (lkf - live_floor_kl_full).max(0.0);
            let live_ok = excess_lkf <= args.max_live_can_kl as f64;
            ok &= live_ok;
            live_note = format!(
                "  live_kl_full={:.6} (excess={:.6})  live_kl_t1={:.6}  top8_flip={:.2}%{}",
                lkf,
                excess_lkf,
                lkt,
                lfl * 100.0,
                if live_ok { "" } else { "  OVER_LIVE_KL" }
            );
        }
        let base_note = if two_tier_base_kl && step_ok {
            format!("  base_kl={:.6}/{:.6}{}", bkf, bkt, if base_ok { "" } else { " OVER_BASE_KL" })
        } else {
            String::new()
        };
        eprintln!(
            "  tau={:.3}: gain={:+.5}  can_kl_full={:.6}  can_kl_t1={:.6}  flip={:.2}%  {}{}{}",
            tau,
            gain,
            kl_full,
            kl_t1,
            flip * 100.0,
            if ok { "OK" } else if !step_ok { "OVER_KL" } else { "OVER_BASE_KL" },
            base_note,
            live_note
        );
        if ok && gain > best_gain {
            best_tau = tau;
            best_gain = gain;
            best_kl_full = kl_full;
            best_kl_t1 = kl_t1;
            best_base_kl_full = bkf;
            best_base_kl_t1 = bkt;
            best_flip = flip;
        }
    }

    // Brake: a night moves only part of the way to the best step it found, so learning comes
    // from many nights, each a little, rather than from one night as far as it can go.
    let step_scale = args.step_scale.clamp(0.0, 1.0);
    if best_tau > 0.0 && step_scale < 1.0 {
        let orig_tau = best_tau;
        best_tau *= step_scale;
        let scaled_blk: Vec<f32> = base_blk_scales.iter().map(|&x| x * best_tau).collect();
        let (sc, vsc, psc) = split_scales(&scaled_blk);
        let (sg, skf, skt, sfl, _, _) = eval_qwen4_candidate(
            &mut *engine,
            &usc,
            &mut lora_gpu,
            &sc,
            &vsc,
            &psc,
            step_canaries,
            None,
            &cal_seqs,
            &cal_routes,
            use_frozen_s3,
            eval_chunk,
        )?;
        let (sbkf, sbkt) = if two_tier_base_kl {
            let (_, kbf, kbt, _, _, _) = eval_qwen4_candidate(
                &mut *engine,
                &usc,
                &mut lora_gpu,
                &sc,
                &vsc,
                &psc,
                &canaries,
                None,
                &[],
                &[],
                use_frozen_s3,
                eval_chunk,
            )?;
            (kbf, kbt)
        } else {
            (skf, skt)
        };
        best_gain = sg;
        best_kl_full = skf;
        best_kl_t1 = skt;
        best_base_kl_full = sbkf;
        best_base_kl_t1 = sbkt;
        best_flip = sfl;
        eprintln!(
            "  [Stage 4] step scale {step_scale:.2}: tau {orig_tau:.3} -> {best_tau:.3}  (gain={sg:+.5}  can_kl_full={skf:.6}  can_kl_t1={skt:.6}{})",
            if two_tier_base_kl { format!("  base_kl={sbkf:.6}/{sbkt:.6}") } else { String::new() }
        );
    }
    let best_scales: Vec<f32> = base_blk_scales.iter().map(|&x| x * best_tau).collect();
    let (mut final_layer_scales, mut final_value_scales, mut final_pre_scales) = split_scales(&best_scales);

    // Live-route audit: guard against actual divergence (live_gain <= 0 or excess live KL above
    // the tau=1e-5 discrete routing butterfly floor exceeding max(0.012, 8*max_can_kl)).
    let mut live_audit_gain = best_gain;
    let mut live_audit_kl_full = best_kl_full;
    let mut live_audit_kl_t1 = best_kl_t1;
    let mut live_audit_flip = best_flip;
    let mut live_audit_kl_excess = best_kl_full;
    let mut live_audit_kl_t1_excess = best_kl_t1;
    let live_kl_cap = ((args.max_can_kl as f64) * 8.0).max(0.012);
    if best_tau > 0.0 && use_frozen_s3 {
        let mut cur_tau = best_tau;
        for _attempt in 0..4 {
            let cur_scales: Vec<f32> = base_blk_scales.iter().map(|&x| x * cur_tau).collect();
            (final_layer_scales, final_value_scales, final_pre_scales) = split_scales(&cur_scales);
            let (lg, lkf, lkt, lfl, _, _) = eval_qwen4_candidate(
                &mut *engine,
                &usc,
                &mut lora_gpu,
                &final_layer_scales,
                &final_value_scales,
                &final_pre_scales,
                step_canaries,
                None,
                &cal_seqs,
                &cal_routes,
                false,
                eval_chunk,
            )?;
            live_audit_gain = lg;
            live_audit_kl_full = lkf;
            live_audit_kl_t1 = lkt;
            live_audit_flip = lfl;
            live_audit_kl_excess = (lkf - live_floor_kl_full).max(0.0);
            live_audit_kl_t1_excess = (lkt - live_floor_kl_t1).max(0.0);
            let live_ok = lg > 0.0
                && live_audit_kl_excess <= live_kl_cap
                && live_audit_kl_t1_excess <= live_kl_cap * 2.5;
            eprintln!(
                "[Stage 4 Live-Route Audit] tau={:.3}: gain={:+.5}  live_kl_full={:.6} (excess={:.6})  live_kl_t1={:.6} (excess={:.6})  top8_flip={:.2}%  {}",
                cur_tau,
                lg,
                lkf,
                live_audit_kl_excess,
                lkt,
                live_audit_kl_t1_excess,
                lfl * 100.0,
                if live_ok { "SAFE" } else { "BACKOFF_0.5X" }
            );
            best_tau = cur_tau;
            if live_ok {
                break;
            }
            cur_tau *= 0.5;
        }
    }

    // Did the words of the lessons become more likely? (live routes, exactly the exported scales)
    let mut lesson_report = serde_json::json!({"words": 0});
    if best_tau > 0.0 {
        lora_gpu.scales.copy_from_slice(&final_layer_scales);
        lora_gpu.value_scales.copy_from_slice(&final_value_scales);
        lora_gpu.pre_scales.copy_from_slice(&final_pre_scales);
        let (mut n, mut eps, mut sum_s, mut sum_t, mut sum_new) = (0usize, 0usize, 0.0f64, 0.0f64, 0.0f64);
        for seq in seqs.iter().filter(|q| !q.lesson.is_empty()) {
            let cap = vram_aware(engine).prefill_for_dream(
                &seq.ids, seq.p_len - 1, seq.ids.len() - 1, false, Some(&lora_gpu), None, None, None, None, Some(eval_chunk),
            )?;
            let out = engine.dream_unembed_top64(&usc, &cap.final_mixed, &seq.ids[seq.p_len..], false)?;
            eps += 1;
            for &(i, s_lp, t_lp) in &seq.lesson {
                n += 1;
                sum_s += s_lp as f64;
                sum_t += t_lp as f64;
                sum_new += out.logps[i] as f64;
            }
        }
        if n > 0 {
            let k = n as f64;
            let way = (sum_new - sum_s) / (sum_t - sum_s).max(1e-9);
            eprintln!(
                "[Lesson words] {n} words in {eps} episodes: mean log-prob {:.3} -> {:.3} (teacher {:.3}), {:+.1}% of the way",
                sum_s / k, sum_new / k, sum_t / k, way * 100.0
            );
            lesson_report = serde_json::json!({"words": n, "episodes": eps, "before": sum_s / k, "after": sum_new / k, "teacher": sum_t / k, "share_of_way": way});
        }
    }

    free_qwen4_lora_gpu(b, lora_gpu);

    // Export BF16 overlay `.safetensors` (only non-zero finite adapters; stacked with `--init-overlay` if provided!)
    let mut nz_adapters: Vec<LowRankAdapter> = Vec::new();
    let mut nz_scales: Vec<f32> = Vec::new();
    for ad in &adapters {
        let sc = match ad.role {
            TargetRole::Qwen4AttnValue => final_value_scales[ad.layer_idx],
            TargetRole::Qwen4AttnPre => final_pre_scales[ad.layer_idx],
            _ => final_layer_scales[ad.layer_idx],
        };
        if sc.is_finite() && sc.abs() > 1e-8 && ad.a.iter().all(|v| v.is_finite()) && ad.b.iter().all(|v| v.is_finite()) {
            nz_adapters.push(ad.clone());
            nz_scales.push(sc);
        }
    }
    let export = |mult: f32| {
        let scales: Vec<f32> = nz_scales.iter().map(|s| s * mult).collect();
        if let Some(ref prev_map) = init_ov {
            let q4_only: HashMap<String, (usize, usize, usize, Vec<f32>, Vec<f32>)> = prev_map
                .iter()
                .filter(|(k, _)| k.starts_with("model.language_model."))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            if !q4_only.is_empty() {
                return stack_with_prev_overlay(&q4_only, &nz_adapters, &scales, args.max_stacked_rank);
            }
        }
        (nz_adapters.clone(), scales)
    };
    let (mut export_adapters, mut export_scales) = export(1.0);

    let mut meta = BTreeMap::new();
    meta.insert("tsuki_engine".into(), "qwen4-35b-a3b".into());
    meta.insert("tsuki_method".into(), "full40l_method_b_woodbury".into());
    meta.insert("best_tau".into(), format!("{best_tau:.4}"));
    meta.insert("step_scale".into(), format!("{step_scale:.4}"));
    meta.insert("cal_gain".into(), format!("{best_gain:.6}"));
    meta.insert("live_gain".into(), format!("{live_audit_gain:.6}"));
    meta.insert("can_kl_full".into(), format!("{best_kl_full:.6}"));
    meta.insert("live_kl_full".into(), format!("{live_audit_kl_full:.6}"));
    meta.insert("live_kl_floor".into(), format!("{live_floor_kl_full:.6}"));
    meta.insert("live_kl_excess".into(), format!("{live_audit_kl_excess:.6}"));
    meta.insert("live_top8_flip".into(), format!("{live_audit_flip:.5}"));
    meta.insert("train_seqs".into(), format!("{}", seqs.len()));
    meta.insert("train_tokens".into(), format!("{total_train_toks}"));

    let mut n_bytes = save_overlay_safetensors(&args.out_overlay, &export_adapters, &export_scales, &meta)?;

    // Talk check: every number above scores fixed text, which cannot show a model that rambles or
    // picked up a pet word once it writes freely. So let the new weights write, and compare with the
    // clean base model (not with last night: a habit that grows a little every night would pass).
    let mut talk_ok = true;
    let mut talk_report = serde_json::json!({"prompts": 0});
    if args.talk_check > 0 && best_tau > 0.0 {
        let t_talk = Instant::now();
        let mut prompts: Vec<&[u32]> = Vec::new();
        let room = engine.max_seq().saturating_sub(TALK_TOKENS + 8);
        let n_can = args.talk_check / 3;
        let (mut pick_s, mut pick_c) = (Vec::new(), Vec::new());
        let seq_idx: Vec<usize> = (0..seqs.len()).filter(|&i| seqs[i].p_len <= room).collect();
        let can_idx: Vec<usize> = (0..canaries.len()).filter(|&i| canaries[i].p_len <= room).collect();
        pick_strided(&seq_idx, args.talk_check - n_can, &mut pick_s);
        pick_strided(&can_idx, n_can, &mut pick_c);
        prompts.extend(pick_s.iter().map(|&i| &seqs[i].ids[..seqs[i].p_len]));
        prompts.extend(pick_c.iter().map(|&i| &canaries[i].ids[..canaries[i].p_len]));
        let out_path = args.out_overlay.to_string_lossy().to_string();
        let base_txt = talk_sample(engine, &tok, &prompts, None)?;
        // A second set of prompts, only used when the first one looks bad by repeats alone.
        let mut more: Vec<&[u32]> = Vec::new();
        let (mut more_s, mut more_c) = (Vec::new(), Vec::new());
        let rest = |all: &[usize], used: &[usize]| all.iter().copied().filter(|i| !used.contains(i)).collect::<Vec<_>>();
        pick_strided(&rest(&seq_idx, &pick_s), args.talk_check - n_can, &mut more_s);
        pick_strided(&rest(&can_idx, &pick_c), n_can, &mut more_c);
        more.extend(more_s.iter().map(|&i| &seqs[i].ids[..seqs[i].p_len]));
        more.extend(more_c.iter().map(|&i| &canaries[i].ids[..canaries[i].p_len]));
        let mut more_base: Option<Vec<TalkSample>> = None;
        let mut start_txt: Option<Vec<TalkSample>> = None;
        let mut tries = Vec::new();
        let mut mult = 1.0f32;
        for attempt in 0..4 {
            let new_txt = talk_sample(engine, &tok, &prompts, Some(&out_path))?;
            let mut v = talk_verdict(&base_txt, &new_txt);
            if !v.habits.is_empty() {
                // A word that was already common before tonight is not tonight's doing.
                if let (None, Some(p)) = (&start_txt, &args.init_overlay) {
                    start_txt = Some(talk_sample(engine, &tok, &prompts, Some(&p.to_string_lossy()))?);
                }
                if let Some(st) = &start_txt {
                    v.habits.retain(|(w, _, n)| *n > st.iter().filter(|t| t.words.contains(w)).count());
                }
            }
            // Repeats are rare and random: 1 against 3 of 24 is chance, and it used to halve healthy
            // nights. So ask 24 more before judging; a damaged model repeats on every fourth or fifth.
            let mut n_asked = prompts.len();
            let mut slack = 1;
            if v.loops > v.base_loops + slack && v.habits.is_empty() && !more.is_empty() {
                if more_base.is_none() {
                    more_base = Some(talk_sample(engine, &tok, &more, None)?);
                }
                let more_new = talk_sample(engine, &tok, &more, Some(&out_path))?;
                v.loops += more_new.iter().filter(|t| t.looped).count();
                v.base_loops += more_base.iter().flatten().filter(|t| t.looped).count();
                n_asked += more.len();
                slack = 4;
            }
            talk_ok = v.loops <= v.base_loops + slack && v.habits.is_empty();
            let words: Vec<String> = v.habits.iter().take(4).map(|(w, b, n)| format!("{w:?} {b}->{n}")).collect();
            eprintln!(
                "[Talk Check] tau={:.3}: {} prompts, endless repeats {} (base {}), new pet words: {}  {}",
                best_tau * mult,
                n_asked,
                v.loops,
                v.base_loops,
                if words.is_empty() { "none".into() } else { words.join(", ") },
                if talk_ok { "OK" } else { "BAD" }
            );
            tries.push(serde_json::json!({"tau": best_tau * mult, "prompts": n_asked, "loops": v.loops, "base_loops": v.base_loops, "pet_words": words, "ok": talk_ok}));
            if talk_ok || attempt == 3 {
                break;
            }
            mult *= 0.5;
            (export_adapters, export_scales) = export(mult);
            meta.insert("best_tau".into(), format!("{:.4}", best_tau * mult));
            n_bytes = save_overlay_safetensors(&args.out_overlay, &export_adapters, &export_scales, &meta)?;
        }
        best_tau *= mult;
        talk_report = serde_json::json!({"prompts": prompts.len(), "ok": talk_ok, "tries": tries, "secs": t_talk.elapsed().as_secs_f64()});
        if !talk_ok {
            eprintln!("[Talk Check] still BAD at the weakest step: this night must not be used.");
        }
    }

    // Save companion summary.json (100% compatible with `tsuki promote` & Morning Report!)
    let summary_path = args.out_overlay.with_file_name("summary.json");
    let mut sum_blk_kl_est = 0.0f64;
    let blk_kl_est: Vec<f64> = (0..n_blk)
        .map(|bi| {
            let sc = (base_blk_scales[bi] * best_tau) as f64;
            let k = blk_kl[bi] * (sc / blk_eps[bi].max(1e-6)).powi(2);
            sum_blk_kl_est += k;
            k
        })
        .collect();
    let block_shares: Vec<Value> = blocks
        .iter()
        .enumerate()
        .map(|(bi, blk)| {
            let share_pct = if sum_blk_kl_est > 1e-12 {
                100.0 * blk_kl_est[bi] / sum_blk_kl_est
            } else {
                0.0
            };
            serde_json::json!({
                "block": blk.name,
                "name": blk.name,
                "layers": blk.layers,
                "probe_gain": blk_gain[bi],
                "probe_kl": blk_kl[bi],
                "fisher_snr": blk_gain[bi] / blk_kl[bi].sqrt(),
                "kl_share_pct": share_pct,
                "final_scale": base_blk_scales[bi] * best_tau,
            })
        })
        .collect();
    let live_within_kl = live_audit_kl_excess <= live_kl_cap
        && live_audit_kl_t1_excess <= live_kl_cap * 2.5
        && live_audit_gain > 0.0
        && talk_ok;
    let mut summary = serde_json::json!({
        "engine": "qwen4-35b-a3b",
        "model_dir": args.model_dir.to_string_lossy(),
        "out_overlay": args.out_overlay.to_string_lossy(),
        "overlay_bytes": n_bytes,
        "n_targets": export_adapters.len(),
        "train_seqs": seqs.len(),
        "train_tokens": total_train_toks,
        "extra_vram_mib": dream_extra_mib,
        "best_tau": best_tau,
        "step_scale": step_scale,
        "best_surr": live_audit_gain.max(0.0).max(best_gain),
        "cal_gain": best_gain,
        "canary_k3_kl": live_audit_kl_excess,
        "can_kl_full": best_kl_full,
        "can_kl_tok1": best_kl_t1,
        "base_can_kl_full": best_base_kl_full,
        "base_can_kl_tok1": best_base_kl_t1,
        "live_audit_gain": live_audit_gain,
        "live_audit_kl_full": live_audit_kl_full,
        "live_audit_kl_floor": live_floor_kl_full,
        "live_audit_kl_excess": live_audit_kl_excess,
        "live_audit_kl_tok1": live_audit_kl_t1,
        "live_audit_kl_tok1_floor": live_floor_kl_t1,
        "live_audit_kl_tok1_excess": live_audit_kl_t1_excess,
        "live_audit_flip": live_audit_flip,
        "live_audit_flip_floor": live_floor_flip,
        "audit_bf16_bake": {
            "within_kl": live_within_kl,
            "live_kl_full": live_audit_kl_full,
            "live_kl_floor": live_floor_kl_full,
            "live_kl_excess": live_audit_kl_excess,
            "live_top8_flip": live_audit_flip,
        },
        "talk_check": talk_report,
        "lesson_words": lesson_report,
        "elapsed_secs": t_total.elapsed().as_secs_f64(),
        "blocks": block_shares,
    });
    if args.expert_vram_mb > 0 {
        let (used_end, _) = backend.resident_vram_info().unwrap_or((0, 0));
        let ps = engine.pager.stats.clone();
        summary["small_vram"] = serde_json::json!({
            "expert_vram_mb": args.expert_vram_mb,
            "process_vram_gib_at_end": used_end as f64 / 1073741824.0,
            "vram_resident_experts": ps.vram_resident,
            "ram_warm_experts": ps.ram_warm,
            "nvme_cold_experts": ps.nvme_cold,
            "vram_hits": ps.vram_hits,
            "ram_rescues": ps.ram_rescues,
            "nvme_rescues": ps.nvme_rescues,
            "rescues_skipped": ps.rescues_skipped,
            "routed_weight_skipped_frac": if ps.routed_weight_total > 0.0 { ps.routed_weight_skipped / ps.routed_weight_total } else { 0.0 },
        });
        eprintln!("[qwen4-dream] small-VRAM run: process VRAM at end {:.2} GiB | experts VRAM/RAM/NVMe = {}/{}/{} | hits={} ram_rescues={} nvme_rescues={} skipped={}",
            used_end as f64 / 1073741824.0, ps.vram_resident, ps.ram_warm, ps.nvme_cold, ps.vram_hits, ps.ram_rescues, ps.nvme_rescues, ps.rescues_skipped);
    }
    if value_on {
        // Extra keys only with the experimental flag, so the default summary.json is byte-compatible.
        summary["attn_value_targets"] = serde_json::json!({
            "layers": value_layers,
            "solve_order": "v_proj first, o_proj on the residual (Stage 2C forward pass)",
            "extra_vram_peak_mib": value_vram_peak.saturating_sub(used_b1) as f64 / 1048576.0,
            "pullback_secs": value_pull_secs,
            "solve_secs": value_solve_secs,
            "residual_pass_secs": value_resid_secs,
            "resid_corr_over_r_o": value_resid_frac.iter().map(|(l, f)| serde_json::json!({"layer": l, "frac": f})).collect::<Vec<_>>(),
            "final_value_scales": value_layers.iter().map(|&l| final_value_scales[l]).collect::<Vec<_>>(),
        });
    }
    if pre_on {
        summary["attn_pre_targets"] = serde_json::json!({
            "gate": args.attn_gate_targets,
            "query": args.attn_query_targets,
            "style_share": args.style_share,
            "n_targets": targets.len() - n_main_targets,
            "final_pre_scales": final_pre_scales,
        });
    }
    std::fs::write(&summary_path, serde_json::to_string_pretty(&summary)?)?;

    // Free remaining GPU scratch cleanly
    engine.free_dream_unembed_scratch(usc);
    let _ = b.free_device(ctx.d_x_buf);
    let _ = b.free_device(ctx.d_tmp_proj);
    let _ = b.free_device(ctx.d_g_rand);
    let _ = b.free_device(ctx.d_dy_buf);
    let _ = b.free_device(ctx.d_sh_act);
    let _ = b.free_device(ctx.d_sh_mid);
    let _ = b.free_device(ctx.d_sh_dx);
    let _ = b.free_device(ctx.d_w_tmp);
    let _ = b.free_device(ctx.d_moe_gu);
    let _ = b.free_device(ctx.d_moe_align);
    let _ = b.free_device(ctx.d_moe_gx_pair);
    let _ = b.free_device(ctx.d_moe_neg_logits);
    let _ = b.free_device(ctx.d_moe_dx);
    let _ = b.free_device(ctx.d_moe_x);
    let _ = b.free_device(ctx.d_moe_route);
    let _ = b.free_pinned(ctx.pinned_stage);

    eprintln!("========================================================================");
    eprintln!(
        "  Qwen4 Dream COMPLETE in {:.2}s | extra VRAM +{:.1} MiB | tau={:.3} | live_gain={:+.5} | live_KL={:.6} (excess={:.6}, flip={:.2}%)",
        t_total.elapsed().as_secs_f64(),
        dream_extra_mib,
        best_tau,
        live_audit_gain,
        live_audit_kl_full,
        live_audit_kl_excess,
        live_audit_flip * 100.0
    );
    eprintln!(
        "  Overlay saved ({} targets, {:.2} MiB): {}",
        export_adapters.len(),
        n_bytes as f64 / 1048576.0,
        args.out_overlay.display()
    );
    eprintln!("  Summary saved: {}", summary_path.display());
    eprintln!("========================================================================");
    Ok(summary)
}

/// Evenly samples up to `max_n` entries across `indices` so Stage 3/4 calibration reflects the
/// full night (including later episodes and replay) rather than only the newest prefix.
pub(crate) fn pick_strided(indices: &[usize], max_n: usize, out: &mut Vec<usize>) {
    let k = indices.len().min(max_n);
    if k == 0 {
        return;
    }
    if k == indices.len() {
        out.extend_from_slice(indices);
        return;
    }
    let stride = indices.len() as f64 / k as f64;
    for j in 0..k {
        let pos = ((j as f64 * stride) as usize).min(indices.len() - 1);
        out.push(indices[pos]);
    }
}

/// Caps each block's normalized KL share (`u_i^2 / sum_j u_j^2`) at `max_share` via water-filling,
/// redistributing any excess KL budget proportionally across the remaining positive blocks.
pub(crate) fn cap_block_kl_shares(u: &mut [f64], max_share: f64) {
    let total_sq: f64 = u.iter().map(|&x| x * x).sum();
    if total_sq <= 1e-24 || max_share >= 1.0 {
        return;
    }
    let pos_cnt = u.iter().filter(|&&x| x > 0.0).count();
    if pos_cnt == 0 || max_share * (pos_cnt as f64) < 1.0 {
        return;
    }
    let mut shares: Vec<f64> = u.iter().map(|&x| (x * x) / total_sq).collect();
    for _ in 0..16 {
        let mut excess = 0.0f64;
        let mut free_sum = 0.0f64;
        for &s in &shares {
            if s > max_share {
                excess += s - max_share;
            } else if s > 0.0 && s < max_share - 1e-12 {
                free_sum += s;
            }
        }
        if excess <= 1e-12 || free_sum <= 1e-12 {
            break;
        }
        for s in &mut shares {
            if *s > max_share {
                *s = max_share;
            } else if *s > 0.0 && *s < max_share - 1e-12 {
                *s += excess * (*s / free_sum);
            }
        }
    }
    for (ui, &s) in u.iter_mut().zip(shares.iter()) {
        if *ui > 0.0 {
            *ui = (s * total_sq).sqrt();
        }
    }
}

/// Zeroes out NNQP blocks whose normalized KL share (`u_i^2 / sum_j u_j^2`) is below `min_share`
/// (never pruning all blocks). Returns `(block_idx, share)` for every pruned non-zero block.
pub(crate) fn prune_small_kl_blocks(u: &mut [f64], min_share: f64) -> Vec<(usize, f64)> {
    let total_sq: f64 = u.iter().map(|&x| x * x).sum();
    if total_sq <= 1e-24 {
        return Vec::new();
    }
    let mut pruned = Vec::new();
    let keep_any = u.iter().any(|&x| (x * x) / total_sq >= min_share);
    if !keep_any {
        return pruned;
    }
    for (i, val) in u.iter_mut().enumerate() {
        let share = (*val * *val) / total_sq;
        if *val > 0.0 && share < min_share {
            *val = 0.0;
            pruned.push((i, share));
        }
    }
    pruned
}

#[cfg(test)]
mod tests {
    #[test]
    fn fork_rows_teach_the_good_tail_and_only_the_start_of_the_bad_one() {
        assert_eq!(super::fork_rows(10, 4, true, 3), 4..10);
        assert_eq!(super::fork_rows(50, 4, false, 3), 4..7);
        assert_eq!(super::fork_rows(5, 4, false, 3), 4..5);
        assert_eq!(super::fork_rows(5, 9, true, 3), 5..5);
    }

    use super::*;

    fn row(v: &[(u32, f32)]) -> (Vec<u32>, Vec<f32>) {
        let (mut a, mut b) = (vec![u32::MAX; 64], vec![0.0f32; 64]);
        for (k, &(id, p)) in v.iter().enumerate() {
            (a[k], b[k]) = (id, p);
        }
        (a, b)
    }

    #[test]
    fn contrast_drops_the_label_and_keeps_the_rule() {
        // token 1 = usual word, 2 = word any note provokes, 3 = value only this note provokes
        let (si, sp) = row(&[(1, 0.98), (2, 0.01), (3, 0.001)]);
        let (ci, cp) = row(&[(1, 0.50), (2, 0.49), (3, 0.001)]);
        let (mut ti, mut tp) = row(&[(2, 0.50), (3, 0.30), (1, 0.20)]);
        contrast_teacher_top64(&si, &sp, &mut ti, &mut tp, &ci, &cp);
        let get = |id: u32| ti.iter().position(|&x| x == id).map_or(0.0, |k| tp[k]);
        assert!(get(2) < 0.02, "label word {}", get(2));
        assert!(get(3) > 0.40, "rule value {}", get(3));
        // outside the lesson words the target goes back to the student, the lesson row is untouched
        let (si, sp) = row(&[(1, 0.60), (4, 0.40)]);
        let (mut ti, mut tp) = row(&[(4, 1.0)]);
        keep_student_outside_lessons(&si, &sp, &mut ti, &mut tp, &[(0, -1.0, 0.0)], 0.0);
        assert_eq!((ti[0], tp[0]), (4, 1.0));
        keep_student_outside_lessons(&si, &sp, &mut ti, &mut tp, &[], 0.5);
        assert!(ti[0] == 4 && (tp[0] - 0.7).abs() < 1e-5 && ti[1] == 1 && (tp[1] - 0.3).abs() < 1e-5 && ti[2] == u32::MAX);
        // what only the other note asks for is not turned into its opposite
        let (si, sp) = row(&[(1, 0.60), (4, 0.40)]);
        let (c4, p4) = row(&[(4, 0.90), (1, 0.10)]);
        let (mut ti, mut tp) = (si.clone(), sp.clone());
        contrast_teacher_top64(&si, &sp, &mut ti, &mut tp, &c4, &p4);
        assert!((tp[ti.iter().position(|&x| x == 4).unwrap()] - 0.40).abs() < 0.01);
        let (si, sp) = row(&[(1, 0.98), (2, 0.01), (3, 0.001)]);
        // a note that does nothing beyond the control leaves the student as it is
        let (mut ti, mut tp) = (ci.clone(), cp.clone());
        contrast_teacher_top64(&si, &sp, &mut ti, &mut tp, &ci, &cp);
        assert!((tp[ti.iter().position(|&x| x == 1).unwrap()] - 0.98).abs() < 0.01);
    }

    #[test]
    fn talk_check_finds_loops_and_pet_words() {
        let ok: Vec<u32> = (0..300).collect();
        let bad: Vec<u32> = (0..300).map(|i| i % 20).collect();
        assert!(!has_loop(&ok) && has_loop(&bad));
        let mk = |s: &str| TalkSample { words: talk_words(s), looped: false };
        let base: Vec<_> = (0..24).map(|_| mk("The user wants a query.")).collect();
        let new: Vec<_> = (0..24).map(|i| mk(if i < 12 { "The Domain is a query." } else { "The user wants a query." })).collect();
        let v = talk_verdict(&base, &new);
        assert_eq!(v.habits.len(), 1);
        assert_eq!(v.habits[0], ("domain".to_string(), 0, 12));
        assert!(talk_verdict(&base, &base).habits.is_empty());
        assert!(talk_words("猫の名前").contains("名前"));
    }

    #[test]
    fn control_note_is_another_note() {
        let n = |k: &str, t: &str| (k.to_string(), t.to_string());
        let v = vec![n("a", "Use red."), n("a", "Use red."), n("a", "Search runs in osk-2."), n("b", "猫の名前はタマ。")];
        for (i, p) in pick_control_notes(&v).into_iter().enumerate() {
            assert_ne!(v[p.unwrap()].1, v[i].1);
        }
        assert_eq!(pick_control_notes(&v[..1]), vec![None]);
    }

    #[test]
    fn pick_strided_covers_full_range_without_duplicates() {
        let idx: Vec<usize> = (0..100).collect();
        let mut out = Vec::new();
        pick_strided(&idx, 32, &mut out);
        assert_eq!(out.len(), 32);
        assert_eq!(out[0], 0);
        assert!(*out.last().unwrap() >= 95);
        for w in out.windows(2) {
            assert!(w[0] < w[1], "strictly increasing: {:?}", out);
        }
        // When fewer than max_n, returns all elements unchanged.
        let small = vec![3, 7, 11];
        let mut out2 = Vec::new();
        pick_strided(&small, 32, &mut out2);
        assert_eq!(out2, small);
    }

    #[test]
    fn prune_small_kl_blocks_drops_tiny_early_noise_only() {
        // Mirrors tonight's KL shares: B0=0.1%, B1=0.8%, B2=0.8%, B3=8.2%, B4=41.3%, B5=23.2%, B6=25.2%, B7=0.4%
        let shares = [0.001f64, 0.008, 0.008, 0.082, 0.413, 0.232, 0.252, 0.004];
        let mut u: Vec<f64> = shares.iter().map(|&s| s.sqrt()).collect();
        let pruned = prune_small_kl_blocks(&mut u, 0.02);
        let pruned_idx: Vec<usize> = pruned.iter().map(|&(i, _)| i).collect();
        assert_eq!(pruned_idx, vec![0, 1, 2, 7]);
        assert_eq!(u[0], 0.0);
        assert_eq!(u[1], 0.0);
        assert_eq!(u[2], 0.0);
        assert!(u[3] > 0.0 && u[4] > 0.0 && u[5] > 0.0 && u[6] > 0.0);
        assert_eq!(u[7], 0.0);
    }

    #[test]
    fn lesson_focus_weights_balance_lesson_and_other_tokens() {
        // Default style_share = 1.0 keeps every token at 1.0 (backwards compatible).
        let les = vec![(2, -6.0, -1.0), (10, -5.0, -1.0), (20, -7.0, -1.0), (30, -6.0, -1.0)];
        assert_eq!(lesson_focus_weights(200, &les, 1.0), vec![1.0; 200]);

        // Focused episode with 4 lesson words out of 200 and style_share = 0.2:
        // After dividing by nr = 200, lesson words sum to 1.0 and other 196 words sum to 0.2.
        let w = lesson_focus_weights(200, &les, 0.2);
        let les_sum: f32 = les.iter().map(|&(i, _, _)| w[i]).sum::<f32>() / 200.0;
        let oth_sum: f32 = (0..200).filter(|i| !les.iter().any(|l| l.0 == *i)).map(|i| w[i]).sum::<f32>() / 200.0;
        assert!((les_sum - 1.0).abs() < 1e-4, "les_sum={les_sum}");
        assert!((oth_sum - 0.2).abs() < 1e-4, "oth_sum={oth_sum}");

        // Single lesson word is capped at 0.25 normalized leverage so 1-2 token rare words
        // cannot dominate or blow up into repetition loops.
        let (wr1, wg1) = lesson_focus_and_anchor_weights(200, &[(5, -6.0, -1.0)], 0.2);
        assert!((wr1[5] / 200.0 - 0.25).abs() < 1e-4);
        // Immediate post-lesson tokens (6, 7) keep strong anti-loop anchor in G.
        assert!((wg1[6] - 0.40 * wr1[5]).abs() < 1e-3);
        assert!((wg1[7] - 0.40 * wr1[5]).abs() < 1e-3);
        assert!(wg1[100] >= 0.50);

        // Episode without lesson words gets style_share gradient weight, FULL 1.0 anchor in G.
        let (wr0, wg0) = lesson_focus_and_anchor_weights(200, &[], 0.2);
        let sum0: f32 = wr0.iter().sum::<f32>() / 200.0;
        let gsum0: f32 = wg0.iter().sum::<f32>() / 200.0;
        assert!((sum0 - 0.2).abs() < 1e-4);
        assert!((gsum0 - 1.0).abs() < 1e-4);
    }

    #[test]
    fn turn1_prefix_strips_correction_and_recovery_spoilers() {
        let corr = vec![
            serde_json::json!({"role": "system", "content": "sys"}),
            serde_json::json!({"role": "user", "content": "orig ask"}),
            serde_json::json!({"role": "assistant", "content": ""}),
            serde_json::json!({"role": "tool", "content": "error: use edge-7"}),
            serde_json::json!({"role": "user", "content": "no, use edge-7"}),
        ];
        let pref = turn1_prefix_messages(&corr).expect("should strip to turn 1");
        assert_eq!(pref.len(), 2);
        assert_eq!(pref[1]["content"], "orig ask");

        // Single-turn conversation has no assistant spoiler to strip.
        assert!(turn1_prefix_messages(&corr[..2]).is_none());
    }

    #[test]
    fn cap_block_kl_shares_redistributes_excess_above_ceiling() {
        // B7 has 50% KL share; capping at 30% should redistribute 20% to B4/B5/B6 proportionally.
        let shares = [0.0f64, 0.0, 0.0, 0.0, 0.05, 0.15, 0.30, 0.50];
        let mut u: Vec<f64> = shares.iter().map(|&s| s.sqrt()).collect();
        cap_block_kl_shares(&mut u, 0.30);
        let tot: f64 = u.iter().map(|&x| x * x).sum();
        for (i, &x) in u.iter().enumerate() {
            let s = (x * x) / tot;
            assert!(s <= 0.30 + 1e-9, "block {i} share {s} exceeded 0.30");
        }
        assert!((u[4] * u[4] / tot) > 0.08, "B4 should receive redistributed budget");
    }
}
