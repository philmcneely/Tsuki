//! Pure-GPU Streaming RD-NS-ROLL + 3-Pass Joint Null-Space + F32 Additive LoRA Side-Branch +
//! Equal-KL Huberized Non-Negative Method X Dreaming RL engine for Inkling-2-Mini.
//!
//! Zero 1.2 GB/seq logits PCIe D2H (on-GPU `unembed_logp_ent_top64`),
//! Zero 3.1 GB/seq activation PCIe D2H (on-GPU streaming `U0`, `Q_l`, Woodbury, `dh @ W_o`, `moe_router_dy`),
//! Zero BF16 1-ULP quantization cliff during Stage 3 & Stage 4 (F32 Additive LoRA `y += sc * B(Ax)`),
//! O(L^0) constant extra VRAM (~80-130 MiB even across all 48 logical layers!).

use crate::chat_template::render_prompt_and_full;
use crate::linalg::{
    cholesky_solve, l2_norm, matmul_at_b_add, matmul_rm, project_nullspace, qr_reduced,
    solve_nnqp, svd_compress_woodbury, Rng,
};
use crate::overlay::{
    apply_lowrank_to_bf16, apply_lowrank_to_f32, load_overlay_safetensors,
    save_overlay_safetensors, stack_with_prev_overlay, LowRankAdapter, TargetRole,
};
use crate::pullback::{
    compute_distill_pullback_from_gpu_top64, compute_pullback_from_gpu_top64, HostUnembedBf16,
};
use serde_json::Value;
use smalltide_backend_cuda::CudaBackend;
use smalltide_core::{ComputeBackend, DeviceBuf, Inkling2Config, TideConfig};
use smalltide_io::dense_loader::Inkling2DenseHost;
use smalltide_io::quant::bf16_to_f32;
use smalltide_io::stide_pack::StidePackReader;
use smalltide_io::tokenizer::BpeTokenizer;
use smalltide_model_inkling2::dream_tap::{
    alloc_and_upload_f32, download_f32_from_device, upload_f32_to_device, CodaBoundarySnapshot,
    DreamInject, DreamTapConfig, GpuLoraMatrix, GpuLoraSideBranch, GpuStreamContext, GpuStreamOp,
    GpuTargetSlot, RouteTrace,
};
use smalltide_model_inkling2::engine::Inkling2Engine;
use smalltide_model_inkling2::weights::Inkling2DenseGpu;
use smalltide_tide::runtime::TideExecutor;
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct DreamArgs {
    pub model_dir: PathBuf,
    pub rollouts_jsonl: PathBuf,
    /// Optional self-distilled waking episodes JSONL (`tasks/distilled_waking.jsonl`) with
    /// `observed_response` + `hindsight_note` for Hindsight On-Policy Self-Distillation (OPSD).
    pub opsd_tasks_jsonl: Option<PathBuf>,
    /// Optional experience-replay OPSD JSONL from prior nights (verified successes/recoveries).
    pub replay_opsd_jsonl: Option<PathBuf>,
    /// When true AND `--opsd-tasks` is set, combine BOTH OPSD and RLVR rollouts in one unified Dream!
    pub hybrid_rlvr: bool,
    /// Relative gradient scale for OPSD sequences when mixing with RLVR (default 1.0).
    pub opsd_weight: f32,
    pub base_eval_json: PathBuf,
    pub night1_tasks_jsonl: PathBuf,
    pub out_overlay: PathBuf,
    pub init_overlay: Option<PathBuf>,
    /// With `init_overlay` (Qwen4, standalone BF16): take the canary reference answers from the base
    /// weights instead of the overlaid ones, so the canary KL limit bounds the total drift from the
    /// base over all nights or steps, not only tonight's step.
    pub canary_ref_base: bool,
    /// Qwen4, frozen-route line search: also measure each tau's canary KL with live routes and
    /// reject a tau whose live full-token KL exceeds this. `0` = off (the frozen-route KL alone
    /// decides, which can read ~30x below the live drift).
    pub max_live_can_kl: f32,
    /// Qwen4: the night's step is this fraction of the best tau the line search found (the live
    /// audit then checks the smaller step). `1` = no brake.
    pub step_scale: f32,
    pub rank: usize,
    /// Cumulative rank cap when stacking across nights (`64` => `<= ~32 MB`, `0` = uncapped).
    pub max_stacked_rank: usize,
    pub r0: usize,
    pub r0_loop: usize,
    pub max_can_kl: f32,
    pub entropy_alpha: f32,
    pub max_seq_len: usize,
    pub dense_fp8: bool,
    pub coda_only: bool,
    pub ab_bf16_vs_f32: bool,
    pub critic_diag: bool,
    pub kl_floor_diag: bool,
    /// `auto` (frozen in full-layer mode, live in `--coda-only`), `frozen`, or `live`.
    pub routes: String,
    pub route_ab: bool,
    /// Full-layer mode: Coda (L18..L23) may take at most this fraction of the KL budget; the rest
    /// is reserved for the layers upstream of Coda. 1.0 = no cap (pure gain-per-KL allocation).
    pub coda_kl_cap: f32,
    /// Per-block anti-collapse KL share ceiling (default 0.35): prevents any single block from taking 90-100%.
    pub max_block_share: f32,
    /// Fraction (0..1) of the measured re-roll floor that is NOT charged against `max_can_kl`
    /// when layers upstream of Coda are updated. 0 = strict (floor counts in full).
    pub kl_floor_credit: f32,
    /// > 0: also export `<out>.placebo.safetensors`, the same update at this fraction of its
    /// step (a pure re-roll control for serve-time evals).
    pub placebo_scale: f32,
    pub critic_kappa: f32,
    /// Stage 2B target gradients: `off` = the raw Coda pullback `dh_coda` for every layer,
    /// `upstream` = Method-B relayed per-layer `dh` for the layers upstream of Coda (Coda keeps
    /// `dh_coda`), `all` = relayed `dh` everywhere.
    pub relay: String,
    /// Prefill chunk (and relay stash capacity, rows) used while Stage 2B relays.
    pub relay_chunk: usize,
    /// > 0: finite-difference check of the relay on this many trajectories after Stage 1, then exit.
    pub relay_check: usize,
    /// Random probe directions per layer for the gradient-norm estimate of `--relay-check`.
    pub relay_check_dirs: usize,
    /// Logical layers (0..47) checked by `--relay-check` (empty = a default spread).
    pub relay_check_layers: Vec<usize>,
    pub nvfp4_slots: Option<usize>,
    pub mxfp8_slots: Option<usize>,
    /// Qwen4 only, experimental, default off: also update `self_attn.v_proj` of the 10 QSA layers
    /// (attention pattern held fixed; `v_proj` is solved first, `o_proj` on the residual).
    pub attn_value_targets: bool,
    /// > 0 (with `attn_value_targets`): numeric check of the `v_proj` update on this many
    /// trajectories (cosine to the exact local gradient + finite differences), then exit.
    pub value_check: usize,
    /// Qwen4 only: cap the VRAM-resident NVFP4 expert pool (MiB); the rest streams from RAM / NVMe.
    /// `0` (default) = auto-fit as before. Used to emulate a small-VRAM GPU.
    pub expert_vram_mb: usize,
    /// Qwen4 only: Tier-1 RAM budget for experts (MiB) when the pool is capped. `0` = engine default.
    pub expert_ram_mb: usize,
    /// Qwen4 standalone: keep the whole dream process within this much VRAM (MiB). The expert pool
    /// is sized to fit and the experts that do not fit stream from RAM / NVMe. `0` = the free VRAM.
    #[serde(default)]
    pub vram_limit_mb: usize,
    /// Qwen4 standalone: rows per forward / backward chunk. `0` = auto (1024). Larger chunks fetch
    /// paged experts less often per token; each step of 256 rows costs about 0.2 GiB of VRAM.
    #[serde(default)]
    pub chunk: usize,
    /// Qwen4 standalone: precision of the dense weights and the LM head while dreaming: `auto`
    /// (BF16 when the whole model fits in VRAM that way, else FP8), `fp8` or `bf16`.
    #[serde(default)]
    pub dense: String,
    /// (Qwen4) Where to dream: `None`/`"auto"` = on a running `tsuki serve` server at the default
    /// URL if it serves this model (no second model copy), else standalone; a URL = that server;
    /// `"none"` = always standalone (own engine in this process).
    #[serde(default)]
    pub server: Option<String>,
    /// (Qwen4 standalone) What to do with a model server that is running on this machine when the
    /// dream starts: `""`/`"auto"` = stop a SmallTide server when the GPU cannot hold the dream next
    /// to it and start it again afterwards; `"stop"` = always stop and restart whatever serves
    /// there; `"keep"` = never touch it.
    #[serde(default)]
    pub server_policy: String,
}

struct PreparedSeq {
    task_id: String,
    group_idx: usize,
    is_opsd: bool,
    is_tool: bool,
    passed: bool,
    r_eff: f32,
    group_mu: f32,
    ids: Vec<u32>,
    p_len: usize,
    /// Optional Hindsight Teacher sequence (OPSD mode): `[teacher_prompt_ids..., same_resp_ids...]`.
    teacher_ids: Vec<u32>,
    teacher_p_len: usize,
    /// Cached teacher Top-64 distribution & base per-token `KL(q_teacher || p_base)` (calibration seqs only).
    teacher_top_ids: Vec<u32>,
    teacher_top_probs: Vec<f32>,
    base_teacher_kl: Vec<f32>,
    adv: f32,
    logps: Vec<f32>,
    weights: Vec<f32>,
    token_advs: Vec<f32>, // [rows] token-level A_{i,t} (equals scalar adv when critic_kappa == 0; opsd_weight in OPSD)
    dh_coda: Vec<f32>,    // [rows * H] computed at adv=1.0; scaled per-row by token_advs at Stage 2B!
    dh_fin: Vec<f32>,     // [rows * H] gradient at the final mix output (relay seed; empty when --relay off)
}

struct PhysLayerMeta {
    wo_bf16: Vec<u8>,
    gate_bf16: Vec<u8>,
    router_f32: Vec<f32>,
    wo_norm: f32,
    gate_norm: f32,
    router_norm: f32,
    attn_sconv_lag0: Vec<f32>,
    mlp_sconv_lag0: Vec<f32>,
}

#[derive(Clone)]
struct TargetSpec {
    ip: usize,
    role: TargetRole,
    out_f: usize,
    in_f: usize,
    r0: usize,
    k_sk: usize,
    key: String,
}

struct DepthBlock {
    name: &'static str,
    layers: Vec<usize>,
    probe_eps: f32,
}

fn bf16_bytes_to_f32_vec(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(2)
        .map(|ch| bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]])))
        .collect()
}

fn subsample_hidden(h_normed: &[f32], rows: usize, h: usize, max_toks: usize) -> Vec<f32> {
    if rows <= max_toks {
        return h_normed.to_vec();
    }
    let mut out = Vec::with_capacity(max_toks * h);
    for i in 0..max_toks {
        let r = (i * (rows - 1)) / (max_toks - 1).max(1);
        out.extend_from_slice(&h_normed[r * h..(r + 1) * h]);
    }
    out
}

fn huber_clip_token_rows(raw: &[f32], h: usize) -> Vec<f32> {
    let n_tok = raw.len() / h;
    if n_tok == 0 {
        return Vec::new();
    }
    let mut norms: Vec<f32> = Vec::with_capacity(n_tok);
    for t in 0..n_tok {
        let sl = &raw[t * h..(t + 1) * h];
        let sq: f64 = sl.iter().map(|&v| (v as f64) * (v as f64)).sum();
        norms.push(sq.sqrt() as f32);
    }
    let mut sorted = norms.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let cap = 3.0 * sorted[n_tok / 2].max(1e-6);

    let mut out = raw.to_vec();
    for t in 0..n_tok {
        if norms[t] > cap {
            let sc = cap / norms[t];
            for v in &mut out[t * h..(t + 1) * h] {
                *v *= sc;
            }
        }
    }
    out
}

fn zero_device_f32(
    b: &CudaBackend,
    buf: DeviceBuf,
    n_f32: usize,
    stream: smalltide_core::Stream,
) -> Result<(), Box<dyn std::error::Error>> {
    b.zero_f32(buf, n_f32, stream)?;
    Ok(())
}

/// Exact Full-Distribution Forward KL over Top-64 sparse softmax support (+ residual tail):
///   `KL(p_ref || p_cur) = sum_{v in top64(ref)} p_ref(v) ln(p_ref(v)/p_cur(v)) + tail_kl`.
fn compute_top64_forward_kl(
    ref_ids: &[u32],
    ref_probs: &[f32],
    cur_ids: &[u32],
    cur_probs: &[f32],
    rows: usize,
) -> f64 {
    if rows == 0 {
        return 0.0;
    }
    let mut kl_tot = 0.0f64;
    for r in 0..rows {
        let base = r * 64;
        let r_i = &ref_ids[base..base + 64];
        let r_p = &ref_probs[base..base + 64];
        let c_i = &cur_ids[base..base + 64];
        let c_p = &cur_probs[base..base + 64];

        let mut s_ref = 0.0f64;
        let mut s_cur = 0.0f64;
        let mut min_cur_p = 1.0f64;
        for k in 0..64 {
            if c_i[k] == u32::MAX {
                break;
            }
            let p = c_p[k] as f64;
            s_cur += p;
            if p > 0.0 && p < min_cur_p {
                min_cur_p = p;
            }
        }
        let p_floor = ((1.0 - s_cur).max(1e-7)).min(min_cur_p.max(1e-7));
        let mut row_kl = 0.0f64;
        for k in 0..64 {
            let vid = r_i[k];
            if vid == u32::MAX {
                break;
            }
            let p0 = r_p[k] as f64;
            if p0 <= 1e-12 {
                continue;
            }
            s_ref += p0;
            let mut pc = p_floor;
            for j in 0..64 {
                if c_i[j] == u32::MAX {
                    break;
                }
                if c_i[j] == vid {
                    pc = (c_p[j] as f64).max(1e-9);
                    break;
                }
            }
            row_kl += p0 * (p0 / pc).ln();
        }
        let t0 = (1.0 - s_ref).max(1e-9);
        let tc = (1.0 - s_cur).max(1e-9);
        if t0 > 1e-6 {
            row_kl += t0 * (t0 / tc).ln();
        }
        kl_tot += row_kl.max(0.0);
    }
    kl_tot / (rows as f64)
}

/// Per-token exact Top-64 Forward KL `KL(q_ref || p_cur)` for OPSD calibration & Stage 3/4 KL reduction.
fn compute_top64_forward_kl_per_token(
    ref_ids: &[u32],
    ref_probs: &[f32],
    cur_ids: &[u32],
    cur_probs: &[f32],
    rows: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows];
    for r in 0..rows {
        let base = r * 64;
        let r_i = &ref_ids[base..base + 64];
        let r_p = &ref_probs[base..base + 64];
        let c_i = &cur_ids[base..base + 64];
        let c_p = &cur_probs[base..base + 64];

        let mut s_ref = 0.0f64;
        let mut s_cur = 0.0f64;
        let mut min_cur_p = 1.0f64;
        for k in 0..64 {
            if c_i[k] == u32::MAX {
                break;
            }
            let p = c_p[k] as f64;
            s_cur += p;
            if p > 0.0 && p < min_cur_p {
                min_cur_p = p;
            }
        }
        let p_floor = ((1.0 - s_cur).max(1e-7)).min(min_cur_p.max(1e-7));
        let mut row_kl = 0.0f64;
        for k in 0..64 {
            let vid = r_i[k];
            if vid == u32::MAX {
                break;
            }
            let p0 = r_p[k] as f64;
            if p0 <= 1e-12 {
                continue;
            }
            s_ref += p0;
            let mut pc = p_floor;
            for j in 0..64 {
                if c_i[j] == u32::MAX {
                    break;
                }
                if c_i[j] == vid {
                    pc = (c_p[j] as f64).max(1e-9);
                    break;
                }
            }
            row_kl += p0 * (p0 / pc).ln();
        }
        let t0 = (1.0 - s_ref).max(1e-9);
        let tc = (1.0 - s_cur).max(1e-9);
        if t0 > 1e-6 {
            row_kl += t0 * (t0 / tc).ln();
        }
        out[r] = row_kl.max(0.0) as f32;
    }
    out
}

/// Filters tool schemas down to only tools referenced in `observed_tools` / `expected_tool` / `tcs`
/// so long waking episodes never overflow `max_seq_len` just because of distractor schemas.
fn filter_essential_tools(tools: &[Value], ep: &Value, tcs: &[Value]) -> Vec<Value> {
    let mut keep = std::collections::HashSet::<String>::new();
    if let Some(et) = ep.get("expected_tool").and_then(|v| v.as_str()) {
        keep.insert(et.to_string());
    }
    if let Some(arr) = ep.get("observed_tools").and_then(|v| v.as_array()) {
        for v in arr {
            if let Some(s) = v.as_str() {
                keep.insert(s.to_string());
            }
        }
    }
    for tc in tcs {
        if let Some(n) = tc
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(|v| v.as_str())
        {
            keep.insert(n.to_string());
        }
    }
    let filtered: Vec<Value> = tools
        .iter()
        .filter(|t| {
            let f = t.get("function").filter(|v| v.is_object()).unwrap_or(t);
            f.get("name")
                .and_then(|v| v.as_str())
                .map(|n| keep.contains(n))
                .unwrap_or(false)
        })
        .cloned()
        .collect();
    if filtered.is_empty() {
        tools.iter().take(2).cloned().collect()
    } else {
        filtered
    }
}

/// Drops the oldest non-system message while keeping system + latest user/tool turns.
fn drop_oldest_non_system(msgs: &mut Vec<Value>) -> bool {
    let start = if msgs
        .first()
        .and_then(|m| m.get("role"))
        .and_then(|v| v.as_str())
        == Some("system")
    {
        1
    } else {
        0
    };
    if msgs.len() <= start + 1 {
        return false;
    }
    msgs.remove(start);
    while msgs.len() > start + 1
        && msgs[start].get("role").and_then(|v| v.as_str()) == Some("tool")
    {
        msgs.remove(start);
    }
    true
}

/// Injects concise hindsight guidance & distilled skill rules into the teacher's system prompt.
fn inject_hindsight_into_messages(msgs: &[Value], hindsight_block: &str) -> Vec<Value> {
    let mut out = msgs.to_vec();
    if let Some(first) = out.first_mut() {
        if first.get("role").and_then(|v| v.as_str()) == Some("system") {
            let orig = first
                .get("content")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let merged = format!("{orig}\n\n{hindsight_block}");
            if let Some(obj) = first.as_object_mut() {
                obj.insert("content".into(), Value::String(merged));
            }
            return out;
        }
    }
    out.insert(
        0,
        serde_json::json!({
            "role": "system",
            "content": hindsight_block,
        }),
    );
    out
}

/// Exact ROC-AUC for binary labels `y` and continuous predictions `scores`.
fn compute_roc_auc(y: &[bool], scores: &[f64]) -> (f64, usize) {
    let mut pos = Vec::new();
    let mut neg = Vec::new();
    for (&yi, &si) in y.iter().zip(scores.iter()) {
        if yi {
            pos.push(si);
        } else {
            neg.push(si);
        }
    }
    let pairs = pos.len() * neg.len();
    if pairs == 0 {
        return (0.5, 0);
    }
    let mut wins = 0.0f64;
    for &p in &pos {
        for &n in &neg {
            if p > n {
                wins += 1.0;
            } else if (p - n).abs() < 1e-12 {
                wins += 0.5;
            }
        }
    }
    (wins / pairs as f64, pairs)
}

/// Exact Leave-One-Trajectory-Out (LOO) Closed-Form Ridge Value Critic on sketched `final_normed` + `[1, t/T, (t/T)^2, H_t]`.
/// Uses per-trajectory Gram subtraction `G_loo = G_all - G_i`, `b_loo = b_all - b_i` so each trajectory's
/// predictions `V_{-i}(s_{i,t})` have ZERO self-reward leakage while sharing the other siblings in its prompt group!
fn fit_and_eval_loo_ridge_critic(
    seq_feats: &[Vec<f32>], // per trajectory: [rows, d_feat]
    seqs: &[PreparedSeq],
    d_feat: usize,
    lambda_mult: f64,
) -> Vec<Vec<f32>> {
    let n_seq = seqs.len();
    // 1. Precompute per-trajectory Gram G_i [d, d] and RHS b_i [d] (normalized to equal weight per trajectory!)
    let mut g_all = vec![0.0f64; d_feat * d_feat];
    let mut b_all = vec![0.0f64; d_feat];
    let mut g_per_seq: Vec<Vec<f64>> = Vec::with_capacity(n_seq);
    let mut b_per_seq: Vec<Vec<f64>> = Vec::with_capacity(n_seq);

    for (si, (feat, seq)) in seq_feats.iter().zip(seqs.iter()).enumerate() {
        let rows = seq.logps.len().max(1);
        let row_w = 1.0f64 / rows as f64;
        let target = seq.r_eff as f64;
        // Compute G_i = row_w * X^T X via fast f32 matmul_at_b_add then convert to f64
        let mut gi_f32 = vec![0.0f32; d_feat * d_feat];
        matmul_at_b_add(&mut gi_f32, feat, feat, rows, d_feat, d_feat);
        let mut gi = vec![0.0f64; d_feat * d_feat];
        for idx in 0..gi.len() {
            let v = (gi_f32[idx] as f64) * row_w;
            gi[idx] = v;
            g_all[idx] += v;
        }
        let mut bi = vec![0.0f64; d_feat];
        for r in 0..rows {
            let frow = &feat[r * d_feat..(r + 1) * d_feat];
            for c in 0..d_feat {
                bi[c] += (frow[c] as f64) * target * row_w;
            }
        }
        for c in 0..d_feat {
            b_all[c] += bi[c];
        }
        g_per_seq.push(gi);
        b_per_seq.push(bi);
        let _ = si;
    }

    // 2. For each trajectory i, solve exact LOO ridge `(G_all - G_i + lam*I) w_i = (b_all - b_i)`
    let mut preds_all: Vec<Vec<f32>> = Vec::with_capacity(n_seq);
    let mut g_buf = vec![0.0f32; d_feat * d_feat];
    let mut b_buf = vec![0.0f32; d_feat];

    for i in 0..n_seq {
        let gi = &g_per_seq[i];
        let bi = &b_per_seq[i];
        let mut tr = 0.0f64;
        for d in 0..d_feat {
            tr += (g_all[d * d_feat + d] - gi[d * d_feat + d]).max(0.0);
        }
        let lam = lambda_mult * (tr / d_feat as f64).max(1e-4);
        for idx in 0..g_buf.len() {
            g_buf[idx] = (g_all[idx] - gi[idx]) as f32;
        }
        for d in 0..d_feat {
            g_buf[d * d_feat + d] += lam as f32;
            b_buf[d] = (b_all[d] - bi[d]) as f32;
        }
        let w_i = cholesky_solve(&g_buf, &b_buf, d_feat, 1);
        let rows = seqs[i].logps.len();
        let feat = &seq_feats[i];
        let mut v_seq = Vec::with_capacity(rows);
        for r in 0..rows {
            let frow = &feat[r * d_feat..(r + 1) * d_feat];
            let mut dot = 0.0f64;
            for c in 0..d_feat {
                dot += (frow[c] as f64) * (w_i[c] as f64);
            }
            v_seq.push(dot as f32);
        }
        preds_all.push(v_seq);
    }

    // 3. Report LOO ROC-AUC at 25%, 50%, 75% progress (Overall, Within-Group, Tool-only, Code-only)
    println!("\n=== [tsuki Critic Diagnostic] Exact Leave-One-Trajectory-Out Ridge V(s_t) (d={d_feat}, lam_mult={lambda_mult}) ===");
    for &(label, frac) in &[("25%", 0.25f64), ("50%", 0.50), ("75%", 0.75)] {
        let mut y_all = Vec::new();
        let mut s_all = Vec::new();
        let mut y_tool = Vec::new();
        let mut s_tool = Vec::new();
        let mut y_code = Vec::new();
        let mut s_code = Vec::new();
        let mut by_grp: HashMap<usize, (Vec<bool>, Vec<f64>)> = HashMap::new();

        for i in 0..n_seq {
            let rows = preds_all[i].len();
            if rows == 0 {
                continue;
            }
            let pos = (((rows - 1) as f64) * frac).round() as usize;
            let sc = preds_all[i][pos.min(rows - 1)] as f64;
            let pass = seqs[i].passed;
            y_all.push(pass);
            s_all.push(sc);
            if seqs[i].is_tool {
                y_tool.push(pass);
                s_tool.push(sc);
            } else {
                y_code.push(pass);
                s_code.push(sc);
            }
            let e = by_grp.entry(seqs[i].group_idx).or_default();
            e.0.push(pass);
            e.1.push(sc);
        }
        let (auc_all, _) = compute_roc_auc(&y_all, &s_all);
        let (auc_tool, n_pt) = compute_roc_auc(&y_tool, &s_tool);
        let (auc_code, n_pc) = compute_roc_auc(&y_code, &s_code);

        // Within-group micro-averaged pairwise AUC (the exact metric that reduces GRPO variance!)
        let mut wg_wins = 0.0f64;
        let mut wg_pairs = 0usize;
        let mut wg_macro_sum = 0.0f64;
        let mut wg_groups = 0usize;
        for (gy, gs) in by_grp.values() {
            let (gauc, gp) = compute_roc_auc(gy, gs);
            if gp > 0 {
                wg_wins += gauc * gp as f64;
                wg_pairs += gp;
                wg_macro_sum += gauc;
                wg_groups += 1;
            }
        }
        let wg_micro = if wg_pairs > 0 { wg_wins / wg_pairs as f64 } else { 0.5 };
        let wg_macro = if wg_groups > 0 { wg_macro_sum / wg_groups as f64 } else { 0.5 };
        println!(
            "  Progress {:>3} | Overall LOO AUC={:.4} | Within-Group micro={:.4} macro={:.4} (g={}) | Tool AUC={:.4} (p={}) | Code AUC={:.4} (p={})",
            label, auc_all, wg_micro, wg_macro, wg_groups, auc_tool, n_pt, auc_code, n_pc
        );
    }
    println!("================================================================================\n");
    preds_all
}

/// Copy of a recorded route trace that only pins the layers upstream of Coda. Coda layers are left
/// `UNSET`, i.e. routed live: their routing response to an update is real, low-noise signal, while
/// upstream of Coda any perturbation re-rolls the Top-8 sets (see `--route-ab`).
fn deep_only_trace(tr: &RouteTrace, coda_logical_base: usize) -> RouteTrace {
    let mut out = tr.clone();
    let start = (coda_logical_base.min(out.n_logical)) * out.seq_len * 8;
    out.ids[start..].fill(RouteTrace::UNSET);
    out
}

pub fn run_dream(args: &DreamArgs) -> Result<(), Box<dyn std::error::Error>> {
    let t_total = Instant::now();
    let mode_label = if args.coda_only {
        "Pure-GPU Coda-Only (L18..L23, 6 logical layers)"
    } else {
        "Pure-GPU Full 48-Logical-Layer (L00..L23, 3-Pass Joint U0 + F32 Additive LoRA)"
    };
    // Frozen-route linearization: probes and the KL guard replay the reference pass's Top-8 expert
    // sets, so the forward pass is smooth in the update and the measured KL is the systematic drift
    // rather than the scale-independent routing-avalanche jitter (see `--route-ab`).
    let frozen_routes = match args.routes.as_str() {
        "frozen" => true,
        "live" => false,
        "auto" => !args.coda_only,
        other => return Err(format!("--routes must be auto|frozen|live, got '{other}'").into()),
    };
    let relay_mode = if args.coda_only && args.relay == "all" {
        "off"
    } else {
        args.relay.as_str()
    };
    let relay_on = match relay_mode {
        "off" => false,
        "upstream" | "all" => true,
        other => return Err(format!("--relay must be off|upstream|all, got '{other}'").into()),
    };
    if (relay_on || args.relay_check > 0) && args.coda_only {
        return Err("--relay / --relay-check need the full-layer mode (not --coda-only)".into());
    }
    let relay_all = relay_mode == "all";
    let want_dh_fin = relay_on || args.relay_check > 0;
    println!(
        "=== tsuki v1.0 (Pure Rust + CUDA Streaming + Dr. GRPO + SVD-64 + KL-TRPO QP + {} routes) — {mode_label} ===",
        if frozen_routes { "frozen" } else { "live" }
    );

    // 1. Load tokenizer & model config
    let tok = BpeTokenizer::from_file(&args.model_dir.join("tokenizer.json"))?;
    let cfg = Inkling2Config::default();
    let h = cfg.hidden_size;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let n_exp = cfg.n_routed_experts;
    let vocab = cfg.unpadded_vocab_size;
    let eps = cfg.rms_norm_eps;
    let softcap = cfg.final_logit_softcapping;
    let loop_start = cfg.loop_start_layer;
    let loop_end = cfg.loop_end_exclusive;
    let core_len = loop_end - loop_start;
    let coda_start = loop_end;
    let coda_logical_base = loop_start + cfg.loop_passes * core_len;
    let n_phys = cfg.num_physical_layers;

    let phys_layers: Vec<usize> = if args.coda_only {
        (coda_start..n_phys).collect()
    } else {
        (0..n_phys).collect()
    };
    let blocks: Vec<DepthBlock> = if args.coda_only {
        (coda_start..n_phys)
            .map(|li| {
                let name: &'static str = match li {
                    18 => "L18",
                    19 => "L19",
                    20 => "L20",
                    21 => "L21",
                    22 => "L22",
                    _ => "L23",
                };
                DepthBlock {
                    name,
                    layers: vec![li],
                    probe_eps: 0.50,
                }
            })
            .collect()
    } else {
        vec![
            DepthBlock {
                name: "B0_Prelude(L00-05)",
                layers: (0..6).collect(),
                probe_eps: 0.08,
            },
            DepthBlock {
                name: "B1_LoopEarly(L06-09)",
                layers: (6..10).collect(),
                probe_eps: 0.06,
            },
            DepthBlock {
                name: "B2_LoopMid(L10-13)",
                layers: (10..14).collect(),
                probe_eps: 0.06,
            },
            DepthBlock {
                name: "B3_LoopLate(L14-17)",
                layers: (14..18).collect(),
                probe_eps: 0.06,
            },
            DepthBlock {
                name: "B4_CodaEarly(L18-20)",
                layers: (18..21).collect(),
                probe_eps: 0.15,
            },
            DepthBlock {
                name: "B5_CodaLate(L21-23)",
                layers: (21..24).collect(),
                probe_eps: 0.15,
            },
        ]
    };

    let capture_ils: Vec<usize> = if args.coda_only {
        (coda_logical_base..cfg.num_logical_layers()).collect()
    } else {
        (0..cfg.num_logical_layers()).collect()
    };

    // Build target specs
    let mut targets: Vec<TargetSpec> = Vec::new();
    let mut phys_target_indices: Vec<Vec<usize>> = vec![Vec::new(); n_phys];
    for &ip in &phys_layers {
        let is_loop = cfg.is_loop_core_layer(ip);
        let r0_use = if is_loop { args.r0_loop } else { args.r0 };

        phys_target_indices[ip].push(targets.len());
        targets.push(TargetSpec {
            ip,
            role: TargetRole::WoUd,
            out_f: h,
            in_f: q_dim,
            r0: r0_use,
            k_sk: (r0_use + 8).min(q_dim / 2),
            key: format!("model.llm.layers.{ip}.attn.wo_ud.weight"),
        });

        phys_target_indices[ip].push(targets.len());
        targets.push(TargetSpec {
            ip,
            role: TargetRole::GateAttn,
            out_f: q_dim,
            in_f: h,
            r0: r0_use,
            k_sk: (r0_use + 8).min(h / 2),
            key: format!("model.llm.layers.{ip}.attn.gate_attn.weight"),
        });

        // Zero Coda target privilege: in full-layer mode, ALL 24 physical layers get the EXACT
        // same symmetric (`wo_ud`, `gate_attn`) targets. Router targets are only attached in `--coda-only` ablation.
        if args.coda_only && ip >= coda_start {
            phys_target_indices[ip].push(targets.len());
            targets.push(TargetSpec {
                ip,
                role: TargetRole::Router,
                out_f: n_exp,
                in_f: h,
                r0: args.r0,
                k_sk: (args.r0 + 8).min(h / 2),
                key: format!("model.llm.layers.{ip}.mlp.gate.weight"),
            });
        }
    }
    let n_targets = targets.len();
    // 4x oversampled subspace for reward-guided Eckart-Young SVD compression (zero seed variance!)
    let q_work_rank = (args.rank * 4).min(64).max(args.rank);
    let max_g_cols = targets
        .iter()
        .map(|t| t.k_sk.max(t.r0).max(q_work_rank))
        .max()
        .unwrap_or(136);

    // 2. Load Dream trajectories: supports Pure RLVR, Pure OPSD (`--opsd-tasks`), and Hybrid OPSD+RLVR (`--hybrid-rlvr`)
    //    plus optional Experience Replay (`--replay-opsd`)!
    let has_opsd = args.opsd_tasks_jsonl.is_some() || args.replay_opsd_jsonl.is_some();
    let load_rlvr = !has_opsd || args.hybrid_rlvr;
    let mut dream_seqs: Vec<PreparedSeq> = Vec::new();
    let mut used_groups = 0usize;
    let mut unique_dream_tokens = 0usize;
    let mut opsd_loaded = 0usize;
    let mut opsd_autofitted = 0usize;

    let mut opsd_files: Vec<PathBuf> = Vec::new();
    if let Some(ref p) = args.opsd_tasks_jsonl {
        opsd_files.push(p.clone());
    }
    if let Some(ref p) = args.replay_opsd_jsonl {
        if p.exists() {
            opsd_files.push(p.clone());
        }
    }

    for opsd_path in &opsd_files {
        let f = File::open(opsd_path)?;
        for line in BufReader::new(f).lines() {
            let s = line?;
            if s.trim().is_empty() {
                continue;
            }
            let ep: Value = serde_json::from_str(&s)?;
            let Some(obs) = ep.get("observed_response").and_then(|v| v.as_object()) else {
                continue;
            };
            let ep_kind = ep
                .get("episode_kind")
                .and_then(|v| v.as_str())
                .unwrap_or("waking");
            let hindsight_note = ep
                .get("hindsight_note")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            let skill_rule = ep
                .get("distilled_skill")
                .and_then(|v| v.get("skill_rule"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            let skill_avoid = ep
                .get("distilled_skill")
                .and_then(|v| v.get("avoid"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            if hindsight_note.is_empty() && skill_rule.is_empty() {
                continue;
            }
            // Clean domain-only guidance (use crisp `skill_rule` + `avoid` directly; only fall back
            // to `hindsight_note` when `skill_rule` is empty, avoiding meta-chatter like "Your call used...")
            let mut h_block = String::from("Domain guidance for this request:");
            if !skill_rule.is_empty() {
                h_block.push_str(&format!("\n- Rule: {skill_rule}"));
                if !skill_avoid.is_empty() {
                    h_block.push_str(&format!("\n- Avoid: {skill_avoid}"));
                }
            } else {
                if !hindsight_note.is_empty() {
                    h_block.push_str(&format!("\n- Rule: {hindsight_note}"));
                }
                if !skill_avoid.is_empty() {
                    h_block.push_str(&format!("\n- Avoid: {skill_avoid}"));
                }
            }

            let mut msgs = ep
                .get("messages")
                .and_then(|x| x.as_array())
                .cloned()
                .unwrap_or_default();
            let mut tools = ep
                .get("tools")
                .and_then(|x| x.as_array())
                .cloned()
                .unwrap_or_default();
            let rc = obs
                .get("reasoning_content")
                .and_then(|x| x.as_str())
                .unwrap_or("");
            let ct = obs.get("content").and_then(|x| x.as_str()).unwrap_or("");
            let tcs = obs
                .get("tool_calls")
                .and_then(|x| x.as_array())
                .cloned()
                .unwrap_or_default();
            if rc.is_empty() && ct.is_empty() && tcs.is_empty() {
                continue;
            }

            // Auto-fit long waking prompts so real episodes never silently drop on tool-schema bloat!
            let encode_pair = |m: &[Value], tls: &[Value]| -> (Vec<u32>, Vec<u32>, Vec<u32>) {
                let (s_p_str, s_full_str) = render_prompt_and_full(m, tls, rc, ct, &tcs);
                let s_p = tok.encode(&s_p_str);
                let s_full = tok.encode(&s_full_str);
                let t_msgs = inject_hindsight_into_messages(m, &h_block);
                let (t_p_str, _) = render_prompt_and_full(&t_msgs, tls, "", "", &[]);
                let t_p = tok.encode(&t_p_str);
                (s_p, s_full, t_p)
            };

            let (mut s_p_ids, mut s_full_raw, mut t_p_ids) = encode_pair(&msgs, &tools);
            let mut did_fit = false;
            if s_p_ids.len().max(t_p_ids.len()) + 64 >= args.max_seq_len && tools.len() > 2 {
                tools = filter_essential_tools(&tools, &ep, &tcs);
                let (a, b, c) = encode_pair(&msgs, &tools);
                s_p_ids = a;
                s_full_raw = b;
                t_p_ids = c;
                did_fit = true;
            }
            while s_p_ids.len().max(t_p_ids.len()) + 64 >= args.max_seq_len {
                if !drop_oldest_non_system(&mut msgs) {
                    break;
                }
                let (a, b, c) = encode_pair(&msgs, &tools);
                s_p_ids = a;
                s_full_raw = b;
                t_p_ids = c;
                did_fit = true;
            }

            if s_full_raw.len() <= s_p_ids.len() + 8 {
                continue;
            }
            let resp_ids_all = &s_full_raw[s_p_ids.len()..];
            let max_prompt = s_p_ids.len().max(t_p_ids.len());
            if max_prompt + 16 >= args.max_seq_len {
                continue;
            }
            let keep_resp = resp_ids_all.len().min(args.max_seq_len - max_prompt);
            if keep_resp < 8 {
                continue;
            }
            if did_fit {
                opsd_autofitted += 1;
            }
            let mut s_ids = s_p_ids.clone();
            s_ids.extend_from_slice(&resp_ids_all[..keep_resp]);
            let mut t_ids = t_p_ids.clone();
            t_ids.extend_from_slice(&resp_ids_all[..keep_resp]);

            let task_id = ep
                .get("id")
                .and_then(|x| x.as_str())
                .unwrap_or("opsd_ep")
                .to_string();
            let cur_group_idx = used_groups;
            used_groups += 1;
            opsd_loaded += 1;
            unique_dream_tokens += s_ids.len();
            dream_seqs.push(PreparedSeq {
                ids: s_ids,
                p_len: s_p_ids.len(),
                teacher_ids: t_ids,
                teacher_p_len: t_p_ids.len(),
                teacher_top_ids: Vec::new(),
                teacher_top_probs: Vec::new(),
                base_teacher_kl: Vec::new(),
                task_id,
                group_idx: cur_group_idx,
                is_opsd: true,
                is_tool: !tools.is_empty(),
                passed: ep_kind != "tool_failure" && ep_kind != "loop_retry_abort",
                r_eff: 1.0,
                group_mu: 0.0,
                adv: args.opsd_weight,
                token_advs: Vec::new(),
                logps: Vec::new(),
                weights: Vec::new(),
                dh_coda: Vec::new(),
                dh_fin: Vec::new(),
            });
        }
    }
    if has_opsd {
        println!(
            "[tsuki-OPSD] Loaded {} self-distilled hindsight episodes (auto-fitted={}, {} student tok) from {} file(s)",
            opsd_loaded,
            opsd_autofitted,
            unique_dream_tokens,
            opsd_files.len()
        );
    }

    let mut rlvr_loaded = 0usize;
    if load_rlvr {
        let f = File::open(&args.rollouts_jsonl)?;
        for line in BufReader::new(f).lines() {
            let s = line?;
            if s.trim().is_empty() {
                continue;
            }
            let grp: Value = serde_json::from_str(&s)?;
            let Some(samples) = grp.get("samples").and_then(|x| x.as_array()) else {
                continue;
            };
            let raw_rews: Vec<f64> = samples
                .iter()
                .map(|x| x.get("reward").and_then(|v| v.as_f64()).unwrap_or(0.0))
                .collect();
            let passes: Vec<bool> = samples
                .iter()
                .map(|x| x.get("passed").and_then(|v| v.as_bool()).unwrap_or(false))
                .collect();
            let n_pass = passes.iter().filter(|&&p| p).count();
            if raw_rews.is_empty() || n_pass == 0 {
                continue;
            }
            let rews: Vec<f64> = raw_rews
                .iter()
                .zip(passes.iter())
                .map(|(&rr, &p)| 0.5 * (if p { 1.0 } else { 0.0 }) + 0.5 * rr)
                .collect();
            let mu = rews.iter().sum::<f64>() / rews.len() as f64;
            let std = (rews.iter().map(|r| (r - mu).powi(2)).sum::<f64>() / rews.len() as f64).sqrt();
            if std < 1e-3 {
                continue;
            }
            let cur_group_idx = used_groups;
            used_groups += 1;

            let task_id = grp
                .get("task_id")
                .or_else(|| grp.get("id"))
                .and_then(|x| x.as_str())
                .unwrap_or("unknown")
                .to_string();
            let msgs = grp.get("messages").and_then(|x| x.as_array()).cloned().unwrap_or_default();
            let tools = grp.get("tools").and_then(|x| x.as_array()).cloned().unwrap_or_default();
            let is_tool = !tools.is_empty();
            for ((samp, &r), &passed) in samples.iter().zip(rews.iter()).zip(passes.iter()) {
                let adv = (r - mu) as f32;
                let rc = samp.get("reasoning_content").and_then(|x| x.as_str()).unwrap_or("");
                let ct = samp.get("content").and_then(|x| x.as_str()).unwrap_or("");
                let tcs = samp
                    .get("tool_calls")
                    .and_then(|x| x.as_array())
                    .cloned()
                    .unwrap_or_default();
                let (p_str, full_str) = render_prompt_and_full(&msgs, &tools, rc, ct, &tcs);
                let p_ids = tok.encode(&p_str);
                let mut full_ids = tok.encode(&full_str);
                if full_ids.len() > args.max_seq_len {
                    full_ids.truncate(args.max_seq_len);
                }
                if full_ids.len() <= p_ids.len() + 8 {
                    continue;
                }
                unique_dream_tokens += full_ids.len();
                rlvr_loaded += 1;
                dream_seqs.push(PreparedSeq {
                    ids: full_ids,
                    p_len: p_ids.len(),
                    teacher_ids: Vec::new(),
                    teacher_p_len: 0,
                    teacher_top_ids: Vec::new(),
                    teacher_top_probs: Vec::new(),
                    base_teacher_kl: Vec::new(),
                    task_id: task_id.clone(),
                    group_idx: cur_group_idx,
                    is_opsd: false,
                    is_tool,
                    passed,
                    r_eff: r as f32,
                    group_mu: mu as f32,
                    adv,
                    token_advs: Vec::new(),
                    logps: Vec::new(),
                    weights: Vec::new(),
                    dh_coda: Vec::new(),
                    dh_fin: Vec::new(),
                });
            }
        }
    }
    if has_opsd && rlvr_loaded > 0 {
        println!(
            "[tsuki-HYBRID] Combined {} OPSD episodes (weight={:.2}) + {} RLVR trajectories = {} total",
            opsd_loaded,
            args.opsd_weight,
            rlvr_loaded,
            dream_seqs.len()
        );
    }
    let opsd_mode = has_opsd && rlvr_loaded == 0;
    if dream_seqs.is_empty() {
        return Err(if opsd_mode {
            "No valid OPSD hindsight episodes found (need observed_response + hindsight_note/skill_rule)!"
        } else {
            "No variance-bearing dream trajectories found!"
        }
        .into());
    }

    // 3. Load held-out-clean Canary anchors
    let mut night1_by_id: HashMap<String, Value> = HashMap::new();
    {
        let f = File::open(&args.night1_tasks_jsonl)?;
        for line in BufReader::new(f).lines() {
            let s = line?;
            if s.trim().is_empty() {
                continue;
            }
            let t: Value = serde_json::from_str(&s)?;
            if let Some(id) = t.get("id").and_then(|x| x.as_str()) {
                night1_by_id.insert(id.to_string(), t);
            }
        }
    }
    let base_eval: Value = serde_json::from_str(&std::fs::read_to_string(&args.base_eval_json)?)?;
    let mut canary_seqs: Vec<(Vec<u32>, usize)> = Vec::new();
    let mut unique_can_tokens = 0usize;
    let canary_rows_opt = base_eval
        .get("night1")
        .and_then(|x| x.get("rows"))
        .and_then(|x| x.as_array())
        .or_else(|| base_eval.get("main").and_then(|x| x.get("rows")).and_then(|x| x.as_array()))
        .or_else(|| base_eval.get("rows").and_then(|x| x.as_array()))
        .or_else(|| {
            base_eval.as_object().and_then(|m| {
                m.values()
                    .find_map(|v| v.get("rows").and_then(|r| r.as_array()))
            })
        });
    if let Some(rows) = canary_rows_opt {
        let mut all_cands: Vec<(Vec<u32>, usize)> = Vec::new();
        for row in rows {
            if !row.get("passed").and_then(|x| x.as_bool()).unwrap_or(false) {
                continue;
            }
            let tid = row.get("task_id").and_then(|x| x.as_str()).unwrap_or("");
            let Some(task) = night1_by_id.get(tid) else {
                continue;
            };
            let msgs = task.get("messages").and_then(|x| x.as_array()).cloned().unwrap_or_default();
            let tools = task.get("tools").and_then(|x| x.as_array()).cloned().unwrap_or_default();
            let rc = row.get("reasoning_content").and_then(|x| x.as_str()).unwrap_or("");
            let ct = row.get("content").and_then(|x| x.as_str()).unwrap_or("");
            let tcs = row.get("tool_calls").and_then(|x| x.as_array()).cloned().unwrap_or_default();
            let (p_str, full_str) = render_prompt_and_full(&msgs, &tools, rc, ct, &tcs);
            let p_ids = tok.encode(&p_str);
            let mut full_ids = tok.encode(&full_str);
            let cap_len = args.max_seq_len.min(1536);
            if full_ids.len() > cap_len {
                full_ids.truncate(cap_len);
            }
            if full_ids.len() > p_ids.len() + 8 {
                all_cands.push((full_ids, p_ids.len()));
            }
        }
        // Evenly stratified selection across the entire task suite so ALL task families
        // (e.g. tool calls + Python + Rust) are protected in both Null-Space U0 and KL guard!
        let max_can = 10usize;
        if all_cands.len() <= max_can {
            for item in all_cands {
                unique_can_tokens += item.0.len();
                canary_seqs.push(item);
            }
        } else {
            let n_c = all_cands.len();
            for i in 0..max_can {
                let idx = (i * (n_c - 1)) / (max_can - 1);
                let item = all_cands[idx].clone();
                unique_can_tokens += item.0.len();
                canary_seqs.push(item);
            }
        }
    }
    let total_unique_tokens = unique_dream_tokens + unique_can_tokens;
    println!(
        "[tsuki] Prepared {} dreams ({} tok) + {} canaries ({} tok) = {} unique tok | {} targets ({} phys / {} logical)",
        dream_seqs.len(),
        unique_dream_tokens,
        canary_seqs.len(),
        unique_can_tokens,
        total_unique_tokens,
        n_targets,
        phys_layers.len(),
        capture_ils.len()
    );

    // 4. Load native CUDA Inkling2Engine (optionally stacking onto `--init-overlay` for Multi-Night Dreaming!)
    let t_load = Instant::now();
    let prev_overlay_map = if let Some(ref init_path) = args.init_overlay {
        println!("[tsuki] Continual Multi-Night mode: loading init overlay {}", init_path.display());
        std::env::set_var("SMALLTIDE_OVERLAY", init_path);
        Some(load_overlay_safetensors(init_path)?)
    } else {
        std::env::remove_var("SMALLTIDE_OVERLAY");
        None
    };

    let sf_path = args.model_dir.join("model-00001-of-00001.safetensors");
    let stide_path = args.model_dir.join("experts.stide");
    let host_unembed = HostUnembedBf16::load_from_safetensors(&sf_path, vocab, h)?;
    let dense_host = Inkling2DenseHost::load_from_safetensors_with_bf16(&cfg, &sf_path, !args.dense_fp8)?;
    std::env::remove_var("SMALLTIDE_OVERLAY");

    let final_norm = dense_host.final_norm.clone();
    let output_res_query = dense_host.output_res_query.clone();
    let sconv_inv = 1.0f32 / ((cfg.sconv_kernel_size + 1) as f32).sqrt();
    let k_sc = cfg.sconv_kernel_size;

    let mut phys_meta: Vec<PhysLayerMeta> = Vec::with_capacity(n_phys);
    for ip in 0..n_phys {
        let ly = &dense_host.layers[ip];
        let wo_f = bf16_bytes_to_f32_vec(&ly.wo.data);
        let ga_f = bf16_bytes_to_f32_vec(&ly.gate_attn.data);
        let a_lag0: Vec<f32> = (0..h)
            .map(|d| (ly.attn_sconv[d * k_sc + (k_sc - 1)] + 1.0) * sconv_inv)
            .collect();
        let m_lag0: Vec<f32> = (0..h)
            .map(|d| (ly.mlp_sconv[d * k_sc + (k_sc - 1)] + 1.0) * sconv_inv)
            .collect();
        phys_meta.push(PhysLayerMeta {
            wo_bf16: ly.wo.data.clone(),
            gate_bf16: ly.gate_attn.data.clone(),
            router_f32: ly.router_weight.clone(),
            wo_norm: l2_norm(&wo_f),
            gate_norm: l2_norm(&ga_f),
            router_norm: l2_norm(&ly.router_weight),
            attn_sconv_lag0: a_lag0,
            mlp_sconv_lag0: m_lag0,
        });
    }

    let backend = Arc::new(CudaBackend::new_auto()?);
    let info_start = backend.device_info()?;
    let max_chunk = 1024usize;
    smalltide_model_inkling2::engine::set_prefill_chunk(max_chunk);
    let dense_gpu = Inkling2DenseGpu::upload(backend.clone(), dense_host)?;

    let pack = StidePackReader::open(&stide_path)?;
    let mut tide_cfg = TideConfig::default();
    tide_cfg.pinned_staging_mib = 256;
    let free_gib = info_start.free_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let (nvfp4_slots, mxfp8_slots) = match (args.nvfp4_slots, args.mxfp8_slots) {
        (Some(n), Some(m)) => (n, m),
        _ if free_gib >= 24.0 => (2560, 512),
        _ => (2048, 128),
    };
    let tide = TideExecutor::new(
        backend.clone(),
        cfg.clone(),
        tide_cfg,
        nvfp4_slots,
        mxfp8_slots,
        10 * 1024 * 1024 * 1024usize,
        Some(pack),
    )?;
    let max_ctx = (args.max_seq_len + 64).max(2048);
    let mut engine = Inkling2Engine::new(cfg.clone(), dense_gpu, tide, max_ctx, None, false)?;
    engine.preallocate_rows_buffers()?;
    engine.tide.allocate_pools()?;
    engine.prefill_min_share = 0.0;
    let ops = engine.tide.scheduler.plan_pre_prefill(None);
    engine.tide.execute_transfers(&ops, true, false)?;
    backend.sync_stream(engine.tide.copy_stream)?;

    let info_loaded = backend.device_info()?;
    let model_vram_gib = (info_start.free_vram_bytes.saturating_sub(info_loaded.free_vram_bytes))
        as f64
        / (1024.0 * 1024.0 * 1024.0);
    let mut peak_extra_vram_mib = 0.0f64;
    let mut sample_vram = || {
        if let Ok(info) = backend.device_info() {
            let ex = info_loaded.free_vram_bytes.saturating_sub(info.free_vram_bytes) as f64
                / (1024.0 * 1024.0);
            if ex > peak_extra_vram_mib {
                peak_extra_vram_mib = ex;
            }
        }
    };
    println!(
        "[tsuki] Native CUDA Inkling2Engine ready in {:.2}s | Model+KV VRAM={:.2} GiB (slots={}/{}) | Free={:.2} GiB",
        t_load.elapsed().as_secs_f64(),
        model_vram_gib,
        nvfp4_slots,
        mxfp8_slots,
        info_loaded.free_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
    );

    let t_train = Instant::now();
    let stream = engine.tide.compute_stream;
    let mut rng = Rng::new(2026);
    let unembed_sc = engine.alloc_unembed_scratch(64)?;

    // Allocate O(1)-depth reusable GPU streaming scratch (~75 MiB total regardless of model depth!)
    let d_sconv_a: Vec<DeviceBuf> = (0..n_phys)
        .map(|ip| alloc_and_upload_f32(&*backend, &phys_meta[ip].attn_sconv_lag0, stream))
        .collect::<Result<Vec<_>, _>>()?;
    let d_sconv_m: Vec<DeviceBuf> = (0..n_phys)
        .map(|ip| alloc_and_upload_f32(&*backend, &phys_meta[ip].mlp_sconv_lag0, stream))
        .collect::<Result<Vec<_>, _>>()?;

    let max_seq_rows = args.max_seq_len.max(2048);
    let d_x_buf = backend.alloc_device(max_chunk * q_dim * 4)?;
    let d_y_buf = backend.alloc_device(max_chunk * q_dim * 4)?;
    let d_dh_att = backend.alloc_device(max_chunk * h * 4)?;
    let d_dy_wo = backend.alloc_device(max_chunk * h * 4)?;
    let d_tmp_proj = backend.alloc_device(max_chunk * max_g_cols * 4)?;
    let d_g_rand = backend.alloc_device(max_seq_rows * max_g_cols * 4)?;
    let d_wo_f32 = backend.alloc_device(h * q_dim * 4)?;
    let d_row_sw = backend.alloc_device(max_seq_rows * 4)?;
    let d_dh_coda = backend.alloc_device(max_seq_rows * h * 4)?;

    let mut gpu_ctx = GpuStreamContext {
        op: GpuStreamOp::Phase0U0Sketch,
        max_chunk,
        max_seq_rows,
        max_g_cols,
        writer_scale: 1.0f32 / (phys_layers.len() as f32).sqrt(),
        phys_targets: vec![Vec::new(); n_phys],
        d_sconv_a,
        d_sconv_m,
        d_x_buf,
        d_y_buf,
        d_dh_att,
        d_dy_wo,
        d_tmp_proj,
        d_g_rand,
        d_wo_f32,
        d_row_sw,
        d_dh_coda,
        relay: None,
    };

    let rebuild_ctx_targets = |ctx: &mut GpuStreamContext,
                               d_u0: &[Option<DeviceBuf>],
                               d_q: &[Option<DeviceBuf>],
                               d_sk: &[Option<DeviceBuf>],
                               k_sk_override: Option<usize>,
                               rank_override: Option<usize>,
                               d_g: &[Option<DeviceBuf>],
                               d_r: &[Option<DeviceBuf>]| {
        for v in &mut ctx.phys_targets {
            v.clear();
        }
        for (ti, ts) in targets.iter().enumerate() {
            let role_u8 = match ts.role {
                TargetRole::WoUd => 0,
                TargetRole::GateAttn => 1,
                TargetRole::Router => 2,
            TargetRole::Qwen4AttnOut | TargetRole::Qwen4SharedDown | TargetRole::Qwen4AttnValue => unreachable!(),
                TargetRole::Qwen4AttnOut | TargetRole::Qwen4SharedDown | TargetRole::Qwen4AttnValue => unreachable!(),
            };
            ctx.phys_targets[ts.ip].push(GpuTargetSlot {
                role: role_u8,
                out_f: ts.out_f,
                in_f: ts.in_f,
                r0: ts.r0,
                rank: rank_override.unwrap_or(args.rank),
                d_u0: d_u0.get(ti).copied().flatten(),
                d_q: d_q.get(ti).copied().flatten(),
                d_sk: d_sk.get(ti).copied().flatten(),
                k_sk: k_sk_override.unwrap_or(ts.k_sk),
                d_g: d_g.get(ti).copied().flatten(),
                d_r: d_r.get(ti).copied().flatten(),
            });
        }
    };

    // =========================================================================
    // PHASE 0: On-GPU Canary Null-Space U0 Sketches + On-GPU ref_lp (ZERO D2H!)
    // =========================================================================
    let t0 = Instant::now();
    let d_u0_sk: Vec<Option<DeviceBuf>> = targets
        .iter()
        .map(|ts| -> Result<Option<DeviceBuf>, Box<dyn std::error::Error>> {
            let buf = backend.alloc_device(ts.in_f * ts.k_sk * 4)?;
            zero_device_f32(&backend, buf, ts.in_f * ts.k_sk, stream)?;
            Ok(Some(buf))
        })
        .collect::<Result<Vec<_>, _>>()?;
    gpu_ctx.op = GpuStreamOp::Phase0U0Sketch;
    rebuild_ctx_targets(&mut gpu_ctx, &[], &[], &d_u0_sk, None, None, &[], &[]);
    sample_vram();

    let cal_can_n = canary_seqs.len().min(10);
    let mut can_ref_lps: Vec<Vec<f32>> = Vec::with_capacity(canary_seqs.len());
    let mut can_ref_top: Vec<(Vec<u32>, Vec<f32>)> = Vec::with_capacity(canary_seqs.len());
    let mut can_ref_hiddens: Vec<Vec<f32>> = Vec::with_capacity(canary_seqs.len());
    let mut can_boundaries: Vec<Option<CodaBoundarySnapshot>> = Vec::with_capacity(canary_seqs.len());
    // `can_routes`: every logical layer pinned. `can_routes_deep`: only layers upstream of Coda.
    let mut can_routes: Vec<Option<Arc<RouteTrace>>> = Vec::with_capacity(canary_seqs.len());
    let mut can_routes_deep: Vec<Option<Arc<RouteTrace>>> = Vec::with_capacity(canary_seqs.len());

    engine.set_dream_route_record(true);
    for (ci, (ids, p_len)) in canary_seqs.iter().enumerate() {
        let seq_rows = ids.len() - *p_len;
        let g_host: Vec<f32> = (0..seq_rows * max_g_cols)
            .map(|_| rng.next_normal())
            .collect();
        upload_f32_to_device(&*backend, gpu_ctx.d_g_rand, &g_host, stream)?;

        let cap = engine.prefill_with_gpu_stream_and_boundary(
            ids,
            DreamTapConfig {
                pos_start: p_len - 1,
                pos_end: ids.len() - 1,
                min_layer: 0,
                logical_layers: capture_ils.clone(),
                capture_layers: false,
                capture_moe_tmp: false,
                moe_tmp_min_logical: coda_logical_base,
                pass_patch: None,
            },
            &gpu_ctx,
            ci < cal_can_n,
        )?;
        let g_out =
            engine.unembed_logp_ent_top64_with_scratch(&unembed_sc, &cap.final_normed, &ids[*p_len..], true)?;
        can_ref_lps.push(g_out.logps);
        can_ref_top.push((g_out.top_ids, g_out.top_probs));
        can_ref_hiddens.push(subsample_hidden(&cap.final_normed, cap.rows, h, 64));
        can_boundaries.push(cap.coda_boundary);
        let tr = engine.take_dream_route_trace();
        can_routes_deep.push(tr.as_ref().map(|t| Arc::new(deep_only_trace(t, coda_logical_base))));
        can_routes.push(tr.map(Arc::new));
    }
    engine.set_dream_route_record(false);

    // =========================================================================
    // OPTIONAL CONTROL EXPERIMENT (`--kl-floor-diag`): Canary KL at EXACTLY ZERO update.
    // Separates "any deep perturbation avalanches through Top-8 routing" from "the forward pass
    // itself is not reproducible" (non-resident experts are skipped + renormalized under
    // `RescuePolicy::Disabled`, and residency drifts as the scheduler adapts between passes).
    // =========================================================================
    if args.kl_floor_diag {
        use smalltide_core::RescuePolicy;
        let n_diag = canary_seqs.len().min(6);
        let residency = |eng: &Inkling2Engine<CudaBackend>| -> (usize, Vec<usize>) {
            let table = eng.tide.scheduler.cache.gpu_slot_table();
            let per: Vec<usize> = (0..n_phys)
                .map(|ip| (0..n_exp).filter(|&e| table[ip * n_exp + e] == u32::MAX).count())
                .collect();
            (per.iter().sum(), per)
        };
        // One full (no boundary cache) or Coda-cached pass over the first `n_diag` canaries.
        let mut run_pass = |eng: &mut Inkling2Engine<CudaBackend>,
                            use_cache: bool|
         -> Result<(Vec<(Vec<u32>, Vec<f32>)>, Vec<Vec<f32>>, f64), Box<dyn std::error::Error>> {
            let (t0w, s0w) = {
                let tel = &eng.tide.scheduler.telemetry;
                (tel.prefill_weight_total, tel.prefill_weight_skipped)
            };
            let mut tops = Vec::with_capacity(n_diag);
            let mut lps = Vec::with_capacity(n_diag);
            for ci in 0..n_diag {
                let (ref ids, p_len) = canary_seqs[ci];
                let tap_cfg = DreamTapConfig {
                    pos_start: p_len - 1,
                    pos_end: ids.len() - 1,
                    min_layer: 0,
                    logical_layers: Vec::new(),
                    capture_layers: false,
                    capture_moe_tmp: false,
                    moe_tmp_min_logical: coda_logical_base,
                    pass_patch: None,
                };
                let cap = match (use_cache, can_boundaries[ci].as_ref()) {
                    (true, Some(bnd)) => eng.prefill_from_coda_boundary(ids, tap_cfg, bnd)?,
                    _ => eng.prefill_with_dream_tap(ids, tap_cfg)?,
                };
                let g = eng.unembed_logp_ent_top64_with_scratch(&unembed_sc, &cap.final_normed, &ids[p_len..], true)?;
                tops.push((g.top_ids, g.top_probs));
                lps.push(g.logps);
            }
            let tel = &eng.tide.scheduler.telemetry;
            let dt = tel.prefill_weight_total - t0w;
            let skipped_pct = if dt > 0.0 { 100.0 * (tel.prefill_weight_skipped - s0w) / dt } else { 0.0 };
            Ok((tops, lps, skipped_pct))
        };
        let compare = |a: &[(Vec<u32>, Vec<f32>)], a_lp: &[Vec<f32>], b: &[(Vec<u32>, Vec<f32>)], b_lp: &[Vec<f32>]| -> (f64, f64, f64) {
            let mut kl = 0.0f64;
            let mut dsum = 0.0f64;
            let mut flips = 0usize;
            let mut n = 0usize;
            for ci in 0..a.len() {
                let rows = a_lp[ci].len();
                kl += compute_top64_forward_kl(&a[ci].0, &a[ci].1, &b[ci].0, &b[ci].1, rows);
                for r in 0..rows {
                    dsum += ((a_lp[ci][r] - b_lp[ci][r]) as f64).abs();
                    if a[ci].0[r * 64] != b[ci].0[r * 64] {
                        flips += 1;
                    }
                    n += 1;
                }
            }
            (kl / a.len().max(1) as f64, dsum / n.max(1) as f64, 100.0 * flips as f64 / n.max(1) as f64)
        };
        let ref0: Vec<(Vec<u32>, Vec<f32>)> = can_ref_top[..n_diag].to_vec();
        let ref0_lp: Vec<Vec<f32>> = can_ref_lps[..n_diag].to_vec();

        println!("\n=== [tsuki KL-Floor Control] Canary KL with ZERO update applied ({n_diag} anchors) ===");
        let (miss, per) = residency(&engine);
        println!("  VRAM-resident experts: {}/{} (missing per layer: {:?})", n_phys * n_exp - miss, n_phys * n_exp, per);
        println!("  rescue_policy = {:?} (non-resident experts are {})", engine.tide.scheduler.tide_cfg.rescue_policy,
            if matches!(engine.tide.scheduler.tide_cfg.rescue_policy, RescuePolicy::Exact) { "staged exactly" } else { "SKIPPED + renormalized" });
        for (label, use_cache) in [("full recompute #1", false), ("full recompute #2", false), ("L17 boundary cache", true)] {
            let (tops, lps, sk) = run_pass(&mut engine, use_cache)?;
            let (kl, dlp, fl) = compare(&ref0, &ref0_lp, &tops, &lps);
            println!("  [as-configured] {label:20} vs Phase-0 ref | KL={kl:.6} | mean|dlogp|={dlp:.5} | top1 flips={fl:.2}% | skipped expert mass={sk:.2}%");
        }
        engine.tide.scheduler.tide_cfg.rescue_policy = RescuePolicy::Exact;
        let (ex_tops, ex_lps, sk) = run_pass(&mut engine, false)?;
        let (kl, dlp, fl) = compare(&ref0, &ref0_lp, &ex_tops, &ex_lps);
        println!("  [Exact]         new exact reference  vs Phase-0 ref | KL={kl:.6} | mean|dlogp|={dlp:.5} | top1 flips={fl:.2}% | skipped expert mass={sk:.2}%");
        for label in ["full recompute #1", "full recompute #2"] {
            let (tops, lps, sk) = run_pass(&mut engine, false)?;
            let (kl, dlp, fl) = compare(&ex_tops, &ex_lps, &tops, &lps);
            println!("  [Exact]         {label:20} vs Exact ref   | KL={kl:.6} | mean|dlogp|={dlp:.5} | top1 flips={fl:.2}% | skipped expert mass={sk:.2}%");
        }
        let (miss, _) = residency(&engine);
        println!("  VRAM-resident experts after diag: {}/{}", n_phys * n_exp - miss, n_phys * n_exp);
        println!("==========================================================================\n");
        return Ok(());
    }

    // Download compact sketches once -> CPU QR -> upload U0 -> free U0 sketches!
    let mut u0_bases_host: Vec<(Vec<f32>, usize)> = Vec::with_capacity(n_targets);
    let mut d_u0_bases: Vec<Option<DeviceBuf>> = Vec::with_capacity(n_targets);
    for (ti, ts) in targets.iter().enumerate() {
        let sk_buf = d_u0_sk[ti].unwrap();
        let sk = download_f32_from_device(&*backend, sk_buf, ts.in_f * ts.k_sk, stream)?;
        let _ = backend.free_device(sk_buf);
        let (q_full, k_act) = qr_reduced(&sk, ts.in_f, ts.k_sk);
        let rk = ts.r0.min(k_act);
        let mut u0 = vec![0.0f32; ts.in_f * rk];
        for i in 0..ts.in_f {
            for j in 0..rk {
                u0[i * rk + j] = q_full[i * k_act + j];
            }
        }
        d_u0_bases.push(Some(alloc_and_upload_f32(&*backend, &u0, stream)?));
        u0_bases_host.push((u0, rk));
    }
    println!(
        "[tsuki] Phase 0 (On-GPU Canary U0 r0={}/{} + On-GPU ref_lp) done in {:.2}s",
        args.r0,
        args.r0_loop,
        t0.elapsed().as_secs_f64()
    );

    // =========================================================================
    // STAGE 1 (FUSED): Single Pass = Pullback + On-GPU Null-Space Q_l + L17 Boundary Cache!
    // =========================================================================
    let t1 = Instant::now();
    // Exact zero-mean prompt-paired calibration set for Stage 3 & Stage 4:
    // Previously `.step_by(N / 20)` picked unpaired single trajectories from different groups,
    // breaking `sum(adv) == 0` centering in Stage 3 block gains and Stage 4 `tau` selection!
    // Now pick `(best_pass, worst_fail)` pairs from up to 20 evenly strided groups (<= 40 seqs)
    // with exact centered pair advantages `+-0.5 * (r_win - r_lose)` so `sum(adv) == 0` per prompt!
    let mut cal_dream_idx: Vec<usize> = Vec::new();
    let mut cal_dream_adv: Vec<f32> = Vec::new();
    // 1. Add up to 16 (or 24 if pure OPSD) evenly strided OPSD episodes to calibration set
    let opsd_indices: Vec<usize> = dream_seqs
        .iter()
        .enumerate()
        .filter(|(_, s)| s.is_opsd)
        .map(|(i, _)| i)
        .collect();
    if !opsd_indices.is_empty() {
        let max_cal_opsd = if rlvr_loaded == 0 { 24usize } else { 12usize };
        if opsd_indices.len() <= max_cal_opsd {
            for &di in &opsd_indices {
                cal_dream_idx.push(di);
                cal_dream_adv.push(args.opsd_weight);
            }
        } else {
            let n = opsd_indices.len();
            for i in 0..max_cal_opsd {
                let di = opsd_indices[(i * (n - 1)) / (max_cal_opsd - 1)];
                cal_dream_idx.push(di);
                cal_dream_adv.push(args.opsd_weight);
            }
        }
    }
    // 2. Add up to 20 (or 12 in hybrid) exact zero-mean RLVR prompt pairs to calibration set
    if rlvr_loaded > 0 {
        let mut groups_map: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (di, item) in dream_seqs.iter().enumerate() {
            if !item.is_opsd {
                groups_map.entry(item.group_idx).or_default().push(di);
            }
        }
        let mut valid_pairs: Vec<(usize, usize, f32)> = Vec::new();
        for (_g, idxs) in &groups_map {
            let mut best_i = None;
            let mut best_r = f32::NEG_INFINITY;
            let mut worst_i = None;
            let mut worst_r = f32::INFINITY;
            for &di in idxs {
                let r = dream_seqs[di].r_eff;
                if r > best_r {
                    best_r = r;
                    best_i = Some(di);
                }
                if r < worst_r {
                    worst_r = r;
                    worst_i = Some(di);
                }
            }
            if let (Some(wi), Some(li)) = (best_i, worst_i) {
                if wi != li && (best_r - worst_r) > 1e-4 {
                    valid_pairs.push((wi, li, 0.5 * (best_r - worst_r)));
                }
            }
        }
        let max_pairs = if opsd_indices.is_empty() { 20usize } else { 12usize };
        let chosen_pairs: Vec<(usize, usize, f32)> = if valid_pairs.len() <= max_pairs {
            valid_pairs
        } else {
            let np = valid_pairs.len();
            (0..max_pairs)
                .map(|i| valid_pairs[(i * (np - 1)) / (max_pairs - 1)])
                .collect()
        };
        for &(wi, li, ha) in &chosen_pairs {
            cal_dream_idx.push(wi);
            cal_dream_adv.push(ha);
            cal_dream_idx.push(li);
            cal_dream_adv.push(-ha);
        }
    }
    let mut is_cal_dream = vec![false; dream_seqs.len()];
    for &di in &cal_dream_idx {
        is_cal_dream[di] = true;
    }
    let mut dream_boundaries: Vec<Option<CodaBoundarySnapshot>> = (0..dream_seqs.len()).map(|_| None).collect();
    let mut dream_routes: Vec<Option<Arc<RouteTrace>>> = (0..dream_seqs.len()).map(|_| None).collect();

    let d_q_sk: Vec<Option<DeviceBuf>> = targets
        .iter()
        .map(|ts| -> Result<Option<DeviceBuf>, Box<dyn std::error::Error>> {
            let buf = backend.alloc_device(ts.in_f * q_work_rank * 4)?;
            zero_device_f32(&backend, buf, ts.in_f * q_work_rank, stream)?;
            Ok(Some(buf))
        })
        .collect::<Result<Vec<_>, _>>()?;
    gpu_ctx.op = GpuStreamOp::Stage1QSketchFused;
    rebuild_ctx_targets(
        &mut gpu_ctx,
        &d_u0_bases,
        &[],
        &d_q_sk,
        Some(q_work_rank),
        None,
        &[],
        &[],
    );
    sample_vram();

    // Deterministic Gaussian projection [h, 128] for Closed-Form Ridge Value Critic V(s_t)
    let critic_sketch_dim = 128usize;
    let critic_feat_dim = critic_sketch_dim + 4; // [sketch_128, 1.0, t/T, (t/T)^2, H_t]
    let mut critic_rng = Rng::new(7777);
    let crit_scale = 1.0f32 / (critic_sketch_dim as f32).sqrt();
    let critic_proj: Vec<f32> = (0..h * critic_sketch_dim)
        .map(|_| critic_rng.next_normal() * crit_scale)
        .collect();
    let mut critic_feats: Vec<Vec<f32>> = Vec::with_capacity(dream_seqs.len());

    let mut ent_sum = 0.0f32;
    let mut opsd_kl_sum = 0.0f64;
    let mut opsd_kl_cnt = 0usize;
    for (di, item) in dream_seqs.iter_mut().enumerate() {
        let seq_rows = item.ids.len() - item.p_len;
        // For OPSD episodes: run Hindsight Teacher prefill FIRST using the EXACT SAME weights in memory (0 extra weight VRAM!)
        let teacher_top_opt = if item.is_opsd {
            engine.set_dream_route_record(false);
            let t_cap = engine.prefill_with_dream_tap(
                &item.teacher_ids,
                DreamTapConfig {
                    pos_start: item.teacher_p_len - 1,
                    pos_end: item.teacher_ids.len() - 1,
                    min_layer: 0,
                    logical_layers: Vec::new(),
                    capture_layers: false,
                    capture_moe_tmp: false,
                    moe_tmp_min_logical: coda_logical_base,
                    pass_patch: None,
                },
            )?;
            let t_tgts = &item.teacher_ids[item.teacher_p_len..];
            let t_out = engine.unembed_logp_ent_top64_with_scratch(
                &unembed_sc,
                &t_cap.final_normed,
                t_tgts,
                true,
            )?;
            Some((t_out.logps, t_out.top_ids, t_out.top_probs))
        } else {
            None
        };

        // Reserve the last column of g_host as 1.0f32 so GPU accumulates sum(x_null) ∝ mu_hat (MeJA Mean-Orth) for free!
        let mut g_host = vec![0.0f32; seq_rows * q_work_rank];
        for r in 0..seq_rows {
            for c in 0..q_work_rank.saturating_sub(1) {
                g_host[r * q_work_rank + c] = rng.next_normal();
            }
            g_host[r * q_work_rank + (q_work_rank - 1)] = 1.0f32;
        }
        upload_f32_to_device(&*backend, gpu_ctx.d_g_rand, &g_host, stream)?;

        engine.set_dream_route_record(is_cal_dream[di]);
        let cap = engine.prefill_with_gpu_stream_and_boundary(
            &item.ids,
            DreamTapConfig {
                pos_start: item.p_len - 1,
                pos_end: item.ids.len() - 1,
                min_layer: 0,
                logical_layers: capture_ils.clone(),
                capture_layers: false,
                capture_moe_tmp: false,
                moe_tmp_min_logical: coda_logical_base,
                pass_patch: None,
            },
            &gpu_ctx,
            args.coda_only || is_cal_dream[di],
        )?;
        let rows = cap.rows;
        let tgts = &item.ids[item.p_len..];
        let g_out = engine.unembed_logp_ent_top64_with_scratch(&unembed_sc, &cap.final_normed, tgts, true)?;

        if !opsd_mode && !item.is_opsd {
            // Extract compact 132-dim Critic state features from already-on-host `cap.final_normed` & `g_out.entropies`
            let sk_h = matmul_rm(&cap.final_normed, &critic_proj, rows, h, critic_sketch_dim);
            let mut seq_f = vec![0.0f32; rows * critic_feat_dim];
            let denom = (rows.saturating_sub(1)).max(1) as f32;
            for r in 0..rows {
                let srow = &sk_h[r * critic_sketch_dim..(r + 1) * critic_sketch_dim];
                let norm = (srow.iter().map(|&v| v * v).sum::<f32>()).sqrt().max(1e-6);
                let dst = &mut seq_f[r * critic_feat_dim..(r + 1) * critic_feat_dim];
                for c in 0..critic_sketch_dim {
                    dst[c] = srow[c] / norm;
                }
                let frac = (r as f32) / denom;
                dst[critic_sketch_dim] = 1.0;
                dst[critic_sketch_dim + 1] = frac;
                dst[critic_sketch_dim + 2] = frac * frac;
                dst[critic_sketch_dim + 3] = g_out.entropies.get(r).copied().unwrap_or(0.0) * 0.25;
            }
            critic_feats.push(seq_f);
        } else if !opsd_mode {
            critic_feats.push(vec![0.0f32; rows * critic_feat_dim]);
        }

        let (pb, opsd_rev_advs) = if let Some((t_logps, t_ids, t_probs)) = teacher_top_opt {
            let base_kls = compute_top64_forward_kl_per_token(
                &t_ids,
                &t_probs,
                &g_out.top_ids,
                &g_out.top_probs,
                rows,
            );
            let mean_kl = base_kls.iter().map(|&v| v as f64).sum::<f64>() / rows.max(1) as f64;
            opsd_kl_sum += mean_kl;
            opsd_kl_cnt += 1;
            let (pb, rev_advs) = if item.passed {
                // Verified passing/recovered episode: exact Top-64 Forward-KL dense distribution matching!
                let pb = compute_distill_pullback_from_gpu_top64(
                    g_out.logps,
                    g_out.entropies,
                    &g_out.top_ids,
                    &g_out.top_probs,
                    &g_out.top_logits,
                    &t_ids,
                    &t_probs,
                    &cap.final_blocks,
                    &cap.final_cur,
                    &cap.final_pre_norm,
                    &final_norm,
                    &output_res_query,
                    &host_unembed,
                    rows,
                    cap.num_blocks,
                    h,
                    vocab,
                    1.0f32,
                    softcap,
                    eps,
                    want_dh_fin,
                );
                (pb, None)
            } else {
                // Failed episode: On-Policy Reverse-KL token advantage `clamp(log q_teacher(y_t) - log p_student(y_t), -2, 0)`!
                // Suppresses ONLY the exact wrong token(s) where the teacher disagrees, without injecting
                // backtracking/self-doubt text from teacher-forcing a derailed prefix!
                let rev: Vec<f32> = t_logps
                    .iter()
                    .zip(g_out.logps.iter())
                    .map(|(&tlp, &slp)| (tlp - slp).clamp(-2.0, 0.0) * args.opsd_weight)
                    .collect();
                let pb = compute_pullback_from_gpu_top64(
                    g_out.logps,
                    g_out.entropies,
                    &g_out.top_ids,
                    &g_out.top_probs,
                    &g_out.top_logits,
                    tgts,
                    &cap.final_blocks,
                    &cap.final_cur,
                    &cap.final_pre_norm,
                    &final_norm,
                    &output_res_query,
                    &host_unembed,
                    rows,
                    cap.num_blocks,
                    h,
                    vocab,
                    1.0f32,
                    softcap,
                    eps,
                    0.0,
                    want_dh_fin,
                );
                (pb, Some(rev))
            };
            if is_cal_dream[di] {
                item.teacher_top_ids = t_ids;
                item.teacher_top_probs = t_probs;
                item.base_teacher_kl = base_kls;
            }
            item.teacher_ids.clear();
            item.teacher_ids.shrink_to_fit();
            (pb, rev_advs)
        } else {
            (
                compute_pullback_from_gpu_top64(
                    g_out.logps,
                    g_out.entropies,
                    &g_out.top_ids,
                    &g_out.top_probs,
                    &g_out.top_logits,
                    tgts,
                    &cap.final_blocks,
                    &cap.final_cur,
                    &cap.final_pre_norm,
                    &final_norm,
                    &output_res_query,
                    &host_unembed,
                    rows,
                    cap.num_blocks,
                    h,
                    vocab,
                    1.0f32,
                    softcap,
                    eps,
                    args.entropy_alpha,
                    want_dh_fin,
                ),
                None,
            )
        };
        if let Some(ra) = opsd_rev_advs {
            item.token_advs = ra;
        }
        ent_sum += pb.mean_entropy;
        item.logps = pb.logps;
        item.weights = pb.weights;
        item.dh_coda = if relay_all && args.relay_check == 0 { Vec::new() } else { pb.dh_coda };
        item.dh_fin = pb.dh_fin;
        dream_boundaries[di] = cap.coda_boundary;
        dream_routes[di] = engine
            .take_dream_route_trace()
            .map(|t| Arc::new(deep_only_trace(&t, coda_logical_base)));
    }
    engine.set_dream_route_record(false);

    if opsd_kl_cnt > 0 {
        println!(
            "[tsuki-OPSD] Stage 1 Hindsight Teacher->Student dense pullback done ({} seqs) | mean base KL(q_teacher || p_student) = {:.4}",
            opsd_kl_cnt,
            opsd_kl_sum / opsd_kl_cnt as f64
        );
    }
    if opsd_mode || has_opsd {
        drop(critic_feats);
        for item in &mut dream_seqs {
            if item.is_opsd {
                if item.token_advs.is_empty() {
                    item.token_advs = vec![args.opsd_weight; item.logps.len()];
                }
            } else {
                item.token_advs = vec![item.r_eff - item.group_mu; item.logps.len()];
            }
        }
    } else {
        // Run Exact Leave-One-Trajectory-Out Ridge Value Critic Diagnostic (~15ms on CPU!)
        let critic_preds = fit_and_eval_loo_ridge_critic(&critic_feats, &dream_seqs, critic_feat_dim, 0.25);
        drop(critic_feats);

        if args.critic_diag {
            println!("[tsuki] --critic-diag complete in {:.2}s. Cleaning up and exiting.", t_train.elapsed().as_secs_f64());
            for ti in 0..n_targets {
                if let Some(b) = d_q_sk[ti] { let _ = backend.free_device(b); }
                if let Some(b) = d_u0_bases[ti] { let _ = backend.free_device(b); }
            }
            for buf in gpu_ctx.d_sconv_a.drain(..) { let _ = backend.free_device(buf); }
            for buf in gpu_ctx.d_sconv_m.drain(..) { let _ = backend.free_device(buf); }
            let _ = backend.free_device(gpu_ctx.d_x_buf);
            let _ = backend.free_device(gpu_ctx.d_y_buf);
            let _ = backend.free_device(gpu_ctx.d_dh_att);
            let _ = backend.free_device(gpu_ctx.d_dy_wo);
            let _ = backend.free_device(gpu_ctx.d_tmp_proj);
            let _ = backend.free_device(gpu_ctx.d_g_rand);
            let _ = backend.free_device(gpu_ctx.d_wo_f32);
            let _ = backend.free_device(gpu_ctx.d_row_sw);
            let _ = backend.free_device(gpu_ctx.d_dh_coda);
            engine.free_unembed_scratch(unembed_sc);
            return Ok(());
        }

        // Assign per-token advantages: A_{i,t} = r_eff - ((1 - kappa) * mu_g + kappa * V_{-i}(s_{i,t}))
        // At kappa=0.0, this reduces identically to Dr. GRPO scalar `r_eff - mu_g`.
        let kappa = args.critic_kappa.clamp(0.0, 1.0);
        for (i, item) in dream_seqs.iter_mut().enumerate() {
            let rows = item.logps.len();
            let mut tadv = Vec::with_capacity(rows);
            for t in 0..rows {
                let v_pred = critic_preds[i][t].clamp(0.0, 1.0);
                let baseline = (1.0 - kappa) * item.group_mu + kappa * v_pred;
                tadv.push(item.r_eff - baseline);
            }
            item.token_advs = tadv;
        }
    }

    // Download compact oversampled Q sketches -> re-orthogonalize vs U0 AND Dream input mean (MeJA) -> QR -> upload Q -> free U0 & Q_sk!
    let k_rand = q_work_rank.saturating_sub(1).max(1);
    let mut q_bases_host: Vec<(Vec<f32>, usize)> = Vec::with_capacity(n_targets);
    let mut d_q_bases: Vec<Option<DeviceBuf>> = Vec::with_capacity(n_targets);
    for (ti, ts) in targets.iter().enumerate() {
        let sk_buf = d_q_sk[ti].unwrap();
        let sk = download_f32_from_device(&*backend, sk_buf, ts.in_f * q_work_rank, stream)?;
        let _ = backend.free_device(sk_buf);
        let _ = backend.free_device(d_u0_bases[ti].unwrap());

        let (ref u0, r0) = u0_bases_host[ti];
        // Extract Dream input-mean direction from last sketch column, orthogonalize vs U0, and extend U0!
        let mut mu_col = vec![0.0f32; ts.in_f];
        for i in 0..ts.in_f {
            mu_col[i] = sk[i * q_work_rank + (q_work_rank - 1)];
        }
        let mut mu_orth = project_nullspace(&mu_col, u0, 1, ts.in_f, r0);
        let mu_norm = l2_norm(&mu_orth);
        let (u0_ext, r0_ext) = if mu_norm > 1e-6 {
            for v in &mut mu_orth {
                *v /= mu_norm;
            }
            let r_new = r0 + 1;
            let mut u_new = vec![0.0f32; ts.in_f * r_new];
            for i in 0..ts.in_f {
                for j in 0..r0 {
                    u_new[i * r_new + j] = u0[i * r0 + j];
                }
                u_new[i * r_new + r0] = mu_orth[i];
            }
            (u_new, r_new)
        } else {
            (u0.clone(), r0)
        };

        let mut sk_t = vec![0.0f32; k_rand * ts.in_f];
        for i in 0..ts.in_f {
            for j in 0..k_rand {
                sk_t[j * ts.in_f + i] = sk[i * q_work_rank + j];
            }
        }
        let sk_tn = project_nullspace(&sk_t, &u0_ext, k_rand, ts.in_f, r0_ext);
        let mut sk_n = vec![0.0f32; ts.in_f * k_rand];
        for i in 0..ts.in_f {
            for j in 0..k_rand {
                sk_n[i * k_rand + j] = sk_tn[j * ts.in_f + i];
            }
        }
        let (q, ka) = qr_reduced(&sk_n, ts.in_f, k_rand);
        d_q_bases.push(Some(alloc_and_upload_f32(&*backend, &q, stream)?));
        q_bases_host.push((q, ka));
    }
    drop(u0_bases_host);
    println!(
        "[tsuki] Stage 1 (FUSED On-GPU Pullback + Null-Space Q_work={} + L17 Cache, {} targets) done in {:.2}s | mean_ent={:.3}",
        q_work_rank,
        n_targets,
        t1.elapsed().as_secs_f64(),
        ent_sum / dream_seqs.len() as f32
    );

    // =========================================================================
    // --relay-check: finite-difference check of the Method-B relay on real trajectories.
    //   J(theta) = sum_t logp_t with the Top-8 routes pinned to the reference pass. For logical
    //   layer `il` the post-attention hidden state is perturbed by `eps * u`:
    //     a = dJ/du along u = relayed dh / |.|        (= |g| cos(relay, g))
    //     b = dJ/du along u = raw dh_coda / |.|       (= |g| cos(raw,   g))
    //     |g| from K isotropic unit probes: |g|^2 ~= N * mean(D_i^2)
    // =========================================================================
    if args.relay_check > 0 {
        let t_chk = Instant::now();
        let rc = if args.relay_chunk == 0 { 256 } else { args.relay_chunk }.clamp(64, max_chunk);
        smalltide_model_inkling2::engine::set_prefill_chunk(rc);
        let mut rl = engine.alloc_dream_relay(rc, 1, max_seq_rows, false, false)?;
        let layers: Vec<usize> = if args.relay_check_layers.is_empty() {
            vec![47, 44, 42, 41, 36, 30, 29, 24, 18, 17, 12, 6, 5, 0]
        } else {
            args.relay_check_layers.clone()
        };
        rl.capture_layers = layers.clone();
        println!(
            "[tsuki-relay-check] relay stash = {:.1} MiB (chunk {} rows), K={} random probes/layer, layers {:?}",
            rl.bytes as f64 / (1024.0 * 1024.0),
            rc,
            args.relay_check_dirs,
            layers
        );
        let d_delta = backend.alloc_device(max_seq_rows * h * 4)?;
        gpu_ctx.op = GpuStreamOp::RelayOnly;
        for v in &mut gpu_ctx.phys_targets {
            v.clear();
        }
        let mut chk_rng = Rng::new(4242);
        let mut order: Vec<usize> = (0..dream_seqs.len()).filter(|&di| dream_seqs[di].ids.len() - dream_seqs[di].p_len >= 96).collect();
        order.sort_by_key(|&di| dream_seqs[di].ids.len());
        // Spread over the middle of the length distribution (30% .. 70% quantiles).
        let nq = args.relay_check;
        let picked: Vec<usize> = (0..nq)
            .map(|i| {
                let q = if nq == 1 { 0.5 } else { 0.3 + 0.4 * (i as f64) / ((nq - 1) as f64) };
                order[((order.len() - 1) as f64 * q).round() as usize]
            })
            .collect();
        let phys_name = |il: usize| -> String {
            if il < loop_start {
                format!("L{:02}", il)
            } else if il < coda_logical_base {
                format!("L{:02}p{}", loop_start + (il - loop_start) % core_len, (il - loop_start) / core_len)
            } else {
                format!("L{:02}", loop_end + (il - coda_logical_base))
            }
        };
        let dot64 = |a: &[f32], b: &[f32]| -> f64 { a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum() };
        // il -> (cos_relay, cos_raw, ratio, dJ/du relay, dJ/du raw, |g| estimate) per trajectory
        let mut agg: BTreeMap<usize, Vec<(f64, f64, f64, f64, f64, f64)>> = BTreeMap::new();
        for &di in &picked {
            let item = &dream_seqs[di];
            let rows = item.ids.len() - item.p_len;
            let tgts = &item.ids[item.p_len..];
            let n_el = (rows * h) as f64;
            let tap_cfg = || DreamTapConfig {
                pos_start: item.p_len - 1,
                pos_end: item.ids.len() - 1,
                min_layer: 0,
                logical_layers: capture_ils.clone(),
                capture_layers: false,
                capture_moe_tmp: false,
                moe_tmp_min_logical: coda_logical_base,
                pass_patch: None,
            };
            // Pass A: live reference pass at the relay chunking; records every layer's Top-8 sets.
            engine.set_dream_route_replay(None);
            engine.set_dream_inject(None);
            engine.set_dream_route_record(true);
            gpu_ctx.relay = None;
            let cap = engine.prefill_with_gpu_stream(&item.ids, tap_cfg(), &gpu_ctx)?;
            let trace = engine.take_dream_route_trace().map(Arc::new);
            engine.set_dream_route_record(false);
            let g_out = engine.unembed_logp_ent_top64_with_scratch(&unembed_sc, &cap.final_normed, tgts, true)?;
            let pb = compute_pullback_from_gpu_top64(
                g_out.logps,
                g_out.entropies,
                &g_out.top_ids,
                &g_out.top_probs,
                &g_out.top_logits,
                tgts,
                &cap.final_blocks,
                &cap.final_cur,
                &cap.final_pre_norm,
                &final_norm,
                &output_res_query,
                &host_unembed,
                rows,
                cap.num_blocks,
                h,
                vocab,
                1.0f32,
                softcap,
                eps,
                args.entropy_alpha,
                true,
            );
            // Pass B: pinned routes + relay; captures each checked layer's relayed dh.
            engine.set_dream_route_replay(trace.clone());
            upload_f32_to_device(&*backend, rl.d_dh_fin, &pb.dh_fin, stream)?;
            gpu_ctx.relay = Some(rl.clone());
            let cap_b = engine.prefill_with_gpu_stream(&item.ids, tap_cfg(), &gpu_ctx)?;
            gpu_ctx.relay = None;
            let eval_j = |eng: &mut Inkling2Engine<CudaBackend>, inj: Option<(usize, f32)>| -> Result<f64, Box<dyn std::error::Error>> {
                eng.set_dream_inject(inj.map(|(il, e)| DreamInject { il, delta: d_delta, eps: e }));
                let c = eng.prefill_with_gpu_stream(&item.ids, tap_cfg(), &gpu_ctx)?;
                let g = eng.unembed_logp_ent_top64_with_scratch(&unembed_sc, &c.final_normed, tgts, false)?;
                Ok(g.logps.iter().map(|&x| x as f64).sum())
            };
            let j0 = eval_j(&mut engine, None)?;
            let j0b = eval_j(&mut engine, None)?;
            println!(
                "[tsuki-relay-check] seq {di}: {} rows | J0={:.4} (repeat diff {:.2e}) | relay {:.2}s, pairs skipped {}/{}",
                rows,
                j0,
                (j0 - j0b).abs(),
                cap_b.relay_secs,
                cap_b.relay_skipped_pairs,
                cap_b.relay_pairs
            );
            println!("    layer      |h|_rms   cos(relay,raw)  dJ/du relay (rho .001/.002)   dJ/du raw (.001/.002)     |g| est   cos(relay,g)  cos(raw,g)  ratio   lin(rand)  probe-corr relay/raw");
            let n_raw = dot64(&pb.dh_coda, &pb.dh_coda).sqrt();
            for &il in &layers {
                let Some(d_rel) = cap_b.relay_dh.iter().find(|(l, _)| *l == il).map(|x| &x.1) else { continue };
                let ffn_norm = cap_b.relay_ffn_sq.iter().find(|(l, _)| *l == il).map(|x| x.1.sqrt()).unwrap_or(0.0);
                if d_rel.len() != rows * h || ffn_norm <= 0.0 {
                    println!("    {:<9} relay capture missing ({} values)", phys_name(il), d_rel.len());
                    continue;
                }
                let n_rel = dot64(d_rel, d_rel).sqrt();
                let cos_rr = dot64(d_rel, &pb.dh_coda) / (n_rel * n_raw).max(1e-30);
                let fd = |eng: &mut Inkling2Engine<CudaBackend>, dir: &[f32], dnorm: f64, rho: f64| -> Result<f64, Box<dyn std::error::Error>> {
                    let u: Vec<f32> = dir.iter().map(|&x| (x as f64 / dnorm.max(1e-30)) as f32).collect();
                    upload_f32_to_device(&*backend, d_delta, &u, stream)?;
                    let e = (rho * ffn_norm) as f32;
                    let jp = eval_j(eng, Some((il, e)))?;
                    let jm = eval_j(eng, Some((il, -e)))?;
                    Ok((jp - jm) / (2.0 * e as f64))
                };
                let a1 = fd(&mut engine, d_rel, n_rel, 0.001)?;
                let a2 = fd(&mut engine, d_rel, n_rel, 0.002)?;
                let b1 = fd(&mut engine, &pb.dh_coda, n_raw, 0.001)?;
                let b2 = fd(&mut engine, &pb.dh_coda, n_raw, 0.002)?;
                // Isotropic probes.
                let k_dirs = args.relay_check_dirs.max(4);
                let (mut s_dd, mut s_dr, mut s_rr, mut s_dc, mut s_cc) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
                let (mut lin_num, mut lin_a, mut lin_b) = (0.0f64, 0.0f64, 0.0f64);
                let mut delta = vec![0.0f32; rows * h];
                for k in 0..k_dirs {
                    for v in delta.iter_mut() {
                        *v = chk_rng.next_normal();
                    }
                    let dn = dot64(&delta, &delta).sqrt();
                    // Two step sizes per probe: the forward is not smooth below the activation /
                    // KV-cache quantization steps, which adds step-independent noise to J. The
                    // cross product D(e) * D(2e) is an estimate of the signal power that this
                    // noise does not inflate (independent between the two measurements).
                    let _ = k;
                    let d = fd(&mut engine, &delta, dn, 0.02)?;
                    let d2 = fd(&mut engine, &delta, dn, 0.04)?;
                    let dm = 0.5 * (d + d2);
                    let p_rel = dot64(d_rel, &delta) / dn;
                    let p_raw = dot64(&pb.dh_coda, &delta) / dn;
                    s_dd += d * d2;
                    s_dr += dm * p_rel;
                    s_rr += p_rel * p_rel;
                    s_dc += dm * p_raw;
                    s_cc += p_raw * p_raw;
                    lin_num += d * d2;
                    lin_a += d * d;
                    lin_b += d2 * d2;
                }
                // A non-positive cross product means the probes are below the noise at this layer:
                // no gradient-norm estimate, the cosines are reported as NaN (the two directional
                // derivatives stay valid on their own).
                let g_est = if s_dd > 0.0 { (n_el * s_dd / k_dirs as f64).sqrt() } else { f64::NAN };
                let (a_m, b_m) = (0.5 * (a1 + a2), 0.5 * (b1 + b2));
                let (cos_rel, cos_raw) = (a_m / g_est, b_m / g_est);
                let ratio = if b_m.abs() > 1e-30 { a_m / b_m } else { f64::NAN };
                let s_dd = 0.5 * (lin_a + lin_b); // probe-corr denominators use the raw power
                let lin = lin_num / (lin_a * lin_b).sqrt().max(1e-30);
                let corr_rel = s_dr / (s_dd * s_rr).sqrt().max(1e-30);
                let corr_raw = s_dc / (s_dd * s_cc).sqrt().max(1e-30);
                println!(
                    "    {:<9} {:>8.4}  {:>+8.4}       {:>+11.4e} / {:>+11.4e}   {:>+11.4e} / {:>+11.4e}   {:>9.3e}  {:>+8.4}     {:>+8.4}   {:>+7.2}  {:>+6.3}    {:>+6.3} / {:>+6.3}",
                    phys_name(il),
                    ffn_norm / n_el.sqrt(),
                    cos_rr,
                    a1,
                    a2,
                    b1,
                    b2,
                    g_est,
                    cos_rel,
                    cos_raw,
                    ratio,
                    lin,
                    corr_rel,
                    corr_raw
                );
                agg.entry(il).or_default().push((cos_rel, cos_raw, ratio, a_m, b_m, g_est));
            }
            engine.set_dream_inject(None);
            engine.set_dream_route_replay(None);
        }
        println!("[tsuki-relay-check] mean over {} trajectories:", picked.len());
        println!("    layer      cos(relay,g)  cos(raw dh_coda,g)   dJ/du relay : dJ/du raw (ratio of sums)");
        let mut rows_json = Vec::new();
        for (il, v) in agg.iter().rev() {
            let ok: Vec<_> = v.iter().filter(|x| x.0.is_finite() && x.1.is_finite()).collect();
            let n = ok.len().max(1) as f64;
            let (cr, cc) = (ok.iter().map(|x| x.0).sum::<f64>() / n, ok.iter().map(|x| x.1).sum::<f64>() / n);
            let (sa, sb) = (v.iter().map(|x| x.3).sum::<f64>(), v.iter().map(|x| x.4).sum::<f64>());
            println!("    {:<9} {:>+8.4}      {:>+8.4}             {:>+7.2}", phys_name(*il), cr, cc, if sb.abs() > 1e-12 { sa / sb } else { f64::NAN });
            rows_json.push(serde_json::json!({"logical": il, "layer": phys_name(*il), "cos_relay": cr, "cos_raw": cc, "per_seq": v.iter().map(|x| serde_json::json!([x.3, x.4, if x.5.is_finite() { serde_json::json!(x.5) } else { Value::Null }])).collect::<Vec<_>>()}));
        }
        if let Some(p) = args.out_overlay.parent() {
            let _ = std::fs::create_dir_all(p);
            std::fs::write(p.join("tsuki_relay_check.json"), serde_json::to_string_pretty(&serde_json::json!({"trajectories": picked.len(), "probe_dirs": args.relay_check_dirs, "layers": rows_json}))?)?;
        }
        println!("[tsuki-relay-check] done in {:.1}s", t_chk.elapsed().as_secs_f64());
        return Ok(());
    }

    // =========================================================================
    // STAGE 2B: On-GPU Oversampled Woodbury (k_work -> Exact Jacobi SVD rank-r!)
    //           Uses L17 Boundary Cache in Coda mode (8x faster — skips 42/48 layers!)
    // =========================================================================
    let t2 = Instant::now();
    let d_g_accs: Vec<Option<DeviceBuf>> = (0..n_targets)
        .map(|ti| -> Result<Option<DeviceBuf>, Box<dyn std::error::Error>> {
            let k = q_bases_host[ti].1;
            let buf = backend.alloc_device(k * k * 4)?;
            zero_device_f32(&backend, buf, k * k, stream)?;
            Ok(Some(buf))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let d_r_accs: Vec<Option<DeviceBuf>> = (0..n_targets)
        .map(|ti| -> Result<Option<DeviceBuf>, Box<dyn std::error::Error>> {
            let k = q_bases_host[ti].1;
            let out_f = targets[ti].out_f;
            let buf = backend.alloc_device(k * out_f * 4)?;
            zero_device_f32(&backend, buf, k * out_f, stream)?;
            Ok(Some(buf))
        })
        .collect::<Result<Vec<_>, _>>()?;

    gpu_ctx.op = GpuStreamOp::Stage2BWoodbury;
    rebuild_ctx_targets(
        &mut gpu_ctx,
        &[],
        &d_q_bases,
        &[],
        None,
        Some(q_work_rank),
        &d_g_accs,
        &d_r_accs,
    );
    // Ensure each target slot uses its actual `ka` rank (normally == q_work_rank)
    for (ti, ts) in targets.iter().enumerate() {
        let ka = q_bases_host[ti].1;
        let role_u8 = match ts.role {
            TargetRole::WoUd => 0,
            TargetRole::GateAttn => 1,
            TargetRole::Router => 2,
            TargetRole::Qwen4AttnOut | TargetRole::Qwen4SharedDown | TargetRole::Qwen4AttnValue => unreachable!(),
        };
        if let Some(slot) = gpu_ctx.phys_targets[ts.ip].iter_mut().find(|s| s.role == role_u8) {
            slot.rank = ka;
        }
    }
    // Method-B relay: per-layer targets instead of the raw Coda pullback (see `--relay`).
    let (mut relay_secs, mut relay_pairs, mut relay_skipped, mut relay_bytes) = (0.0f64, 0u64, 0u64, 0usize);
    let relay_rows = if args.relay_chunk == 0 { 256 } else { args.relay_chunk }.clamp(64, max_chunk);
    if relay_on {
        let rank_max = q_bases_host.iter().map(|q| q.1).max().unwrap_or(q_work_rank);
        let rl = engine.alloc_dream_relay(relay_rows, rank_max, max_seq_rows, true, relay_mode == "upstream")?;
        relay_bytes = rl.bytes;
        gpu_ctx.relay = Some(rl);
        gpu_ctx.op = GpuStreamOp::Stage2BRelay;
        smalltide_model_inkling2::engine::set_prefill_chunk(relay_rows);
    }
    sample_vram();

    for (di, item) in dream_seqs.iter().enumerate() {
        // Exact symmetric Dr. GRPO zero-length-bias weighting: normalize every trajectory to identical
        // total weight `sum_t w_t = 1024.0` so `sum(adv * w) == 0.0` (exact baseline centering + 0% length bias!).
        let rows = item.weights.len();
        let seq_norm = 1024.0f32 / (rows.max(1) as f32);
        let sw: Vec<f32> = item.weights.iter().map(|&w| (w * seq_norm).sqrt()).collect();
        let mut dh_scaled = vec![0.0f32; rows * h];
        if !item.dh_coda.is_empty() {
            for r in 0..rows {
                let a_t = item.token_advs[r];
                let src = &item.dh_coda[r * h..(r + 1) * h];
                let dst = &mut dh_scaled[r * h..(r + 1) * h];
                for d in 0..h {
                    dst[d] = src[d] * a_t;
                }
            }
            upload_f32_to_device(&*backend, gpu_ctx.d_dh_coda, &dh_scaled, stream)?;
        }
        upload_f32_to_device(&*backend, gpu_ctx.d_row_sw, &sw, stream)?;
        if let Some(rl) = gpu_ctx.relay.as_ref() {
            // Same per-token advantage on the relay seed (the relay is linear and token-local).
            for r in 0..rows {
                let a_t = item.token_advs[r];
                let src = &item.dh_fin[r * h..(r + 1) * h];
                let dst = &mut dh_scaled[r * h..(r + 1) * h];
                for d in 0..h {
                    dst[d] = src[d] * a_t;
                }
            }
            upload_f32_to_device(&*backend, rl.d_dh_fin, &dh_scaled, stream)?;
        }

        let tap_cfg = DreamTapConfig {
            pos_start: item.p_len - 1,
            pos_end: item.ids.len() - 1,
            min_layer: 0,
            logical_layers: capture_ils.clone(),
            capture_layers: false,
            capture_moe_tmp: false,
            moe_tmp_min_logical: coda_logical_base,
            pass_patch: None,
        };
        let cap2 = if args.coda_only {
            if let Some(ref bnd) = dream_boundaries[di] {
                engine.prefill_from_coda_boundary_with_gpu_stream(&item.ids, tap_cfg, &gpu_ctx, bnd)?
            } else {
                engine.prefill_with_gpu_stream(&item.ids, tap_cfg, &gpu_ctx)?
            }
        } else {
            engine.prefill_with_gpu_stream(&item.ids, tap_cfg, &gpu_ctx)?
        };
        relay_secs += cap2.relay_secs;
        relay_pairs += cap2.relay_pairs;
        relay_skipped += cap2.relay_skipped_pairs;
    }
    if relay_on {
        sample_vram();
        smalltide_model_inkling2::engine::set_prefill_chunk(max_chunk);
        if let Some(rl) = gpu_ctx.relay.take() {
            engine.free_dream_relay(rl);
        }
        println!(
            "[tsuki] Stage 2B relay ({}): {:.2}s inside the backward relay | stash {:.1} MiB (chunk {} rows) | routed pairs skipped (expert not resident): {}/{}",
            args.relay,
            relay_secs,
            relay_bytes as f64 / (1024.0 * 1024.0),
            relay_rows,
            relay_skipped,
            relay_pairs
        );
    }
    let stage2b_fwd_s = t2.elapsed().as_secs_f64();
    // Release non-calibration L17 boundary snapshots immediately to keep host RAM minimal
    for di in 0..dream_seqs.len() {
        if !is_cal_dream[di] {
            dream_boundaries[di] = None;
        }
    }

    // Download tiny (G, R) -> Cholesky -> Exact Jacobi SVD rank-r compression -> LowRankAdapter!
    let mut adapters: Vec<LowRankAdapter> = Vec::with_capacity(n_targets);
    for (ti, ts) in targets.iter().enumerate() {
        let (ref q, k) = q_bases_host[ti];
        let g_buf = d_g_accs[ti].unwrap();
        let r_buf = d_r_accs[ti].unwrap();
        let mut g = download_f32_from_device(&*backend, g_buf, k * k, stream)?;
        let r_mat = download_f32_from_device(&*backend, r_buf, k * ts.out_f, stream)?;
        let _ = backend.free_device(g_buf);
        let _ = backend.free_device(r_buf);
        let _ = backend.free_device(d_q_bases[ti].unwrap());

        let tr: f32 = (0..k).map(|i| g[i * k + i]).sum();
        let lam = 0.25 * (tr / k.max(1) as f32).max(1e-4);
        for i in 0..k {
            g[i * k + i] += lam;
        }
        let c_t = cholesky_solve(&g, &r_mat, k, ts.out_f);

        // Exact Eckart-Young top-r SVD of the k_work-dim Woodbury solution inside Null(U0)!
        let (a, mut b, r_eff) = svd_compress_woodbury(q, &c_t, ts.in_f, ts.out_f, k, args.rank);

        let pm = &phys_meta[ts.ip];
        let w_norm = match ts.role {
            TargetRole::WoUd => pm.wo_norm,
            TargetRole::GateAttn => pm.gate_norm,
            TargetRole::Router => pm.router_norm,
            TargetRole::Qwen4AttnOut | TargetRole::Qwen4SharedDown | TargetRole::Qwen4AttnValue => unreachable!(),
        };
        let bn = l2_norm(&b);
        if bn > 1e-8 && w_norm > 1e-8 {
            let sc = 0.01 * w_norm / bn;
            for v in &mut b {
                *v *= sc;
            }
        } else {
            b.fill(0.0);
        }
        adapters.push(LowRankAdapter {
            key: ts.key.clone(),
            layer_idx: ts.ip,
            role: ts.role,
            out_f: ts.out_f,
            in_f: ts.in_f,
            rank: r_eff,
            a,
            b,
        });
    }

    // Free O(1) streaming scratch immediately before Stage 3!
    for buf in gpu_ctx.d_sconv_a.drain(..) { let _ = backend.free_device(buf); }
    for buf in gpu_ctx.d_sconv_m.drain(..) { let _ = backend.free_device(buf); }
    let _ = backend.free_device(gpu_ctx.d_x_buf);
    let _ = backend.free_device(gpu_ctx.d_y_buf);
    let _ = backend.free_device(gpu_ctx.d_dh_att);
    let _ = backend.free_device(gpu_ctx.d_dy_wo);
    let _ = backend.free_device(gpu_ctx.d_tmp_proj);
    let _ = backend.free_device(gpu_ctx.d_g_rand);
    let _ = backend.free_device(gpu_ctx.d_wo_f32);
    let _ = backend.free_device(gpu_ctx.d_row_sw);
    let _ = backend.free_device(gpu_ctx.d_dh_coda);
    println!(
        "[tsuki] Stage 2B (On-GPU 3-Pass Woodbury + Cholesky, {} targets) done in {:.2}s",
        n_targets,
        t2.elapsed().as_secs_f64()
    );

    // =========================================================================
    // Attach F32 Additive LoRA Side-Branch (`y += scale * (x @ A^T) @ B^T`)!
    // =========================================================================
    let mut lora_wo: Vec<Option<GpuLoraMatrix>> = vec![None; n_phys];
    let mut lora_gate: Vec<Option<GpuLoraMatrix>> = vec![None; n_phys];
    let mut lora_router: Vec<Option<GpuLoraMatrix>> = vec![None; n_phys];
    let mut lora_bufs: Vec<DeviceBuf> = Vec::new();
    for ad in &adapters {
        let da = alloc_and_upload_f32(&*backend, &ad.a, stream)?;
        let db = alloc_and_upload_f32(&*backend, &ad.b, stream)?;
        lora_bufs.push(da);
        lora_bufs.push(db);
        let mat = GpuLoraMatrix {
            a: da,
            b: db,
            rank: ad.rank,
        };
        match ad.role {
            TargetRole::WoUd => lora_wo[ad.layer_idx] = Some(mat),
            TargetRole::GateAttn => lora_gate[ad.layer_idx] = Some(mat),
            TargetRole::Router => lora_router[ad.layer_idx] = Some(mat),
            TargetRole::Qwen4AttnOut | TargetRole::Qwen4SharedDown | TargetRole::Qwen4AttnValue => unreachable!(),
        }
    }
    let d_z_lora = backend.alloc_device(max_chunk * args.rank.max(16) * 4)?;
    lora_bufs.push(d_z_lora);
    engine.set_dream_lora(Some(GpuLoraSideBranch {
        wo: lora_wo,
        gate: lora_gate,
        router: lora_router,
        scales: vec![0.0f32; n_phys],
        pass_masks: vec![0b111u8; n_phys],
        d_z: d_z_lora,
    }));
    sample_vram();

    // In `--coda-only` mode, patch BF16 `wo`/`gate` + F32 `router` directly in Stage 3 & Stage 4
    // for 100% bit-for-bit train-serve parity with SmallTide's `DenseOverlay`!
    // In Full-48L mode, keep F32 Additive LoRA side-branch (zero upload across 54 targets).
    let bake_mode = std::cell::Cell::new(args.coda_only);
    let mut active_baked_scales = vec![0.0f32; n_phys];

    let mut set_block_scales = |eng: &mut Inkling2Engine<CudaBackend>,
                                block_scales: &[f32]|
     -> Result<(), Box<dyn std::error::Error>> {
        if bake_mode.get() {
            if let Some(lr) = eng.dream_lora_mut() {
                lr.scales.fill(0.0);
            }
            let mut want = vec![0.0f32; n_phys];
            for (bi, blk) in blocks.iter().enumerate() {
                let sc = block_scales[bi];
                for &ip in &blk.layers {
                    want[ip] = sc;
                }
            }
            for &ip in &phys_layers {
                let sc = want[ip];
                if (sc - active_baked_scales[ip]).abs() < 1e-8 {
                    continue;
                }
                let pm = &phys_meta[ip];
                if sc == 0.0 {
                    eng.patch_layer_weights(
                        ip,
                        Some(&pm.wo_bf16),
                        Some(&pm.gate_bf16),
                        Some(&pm.router_f32),
                    )?;
                } else {
                    let t_idxs = &phys_target_indices[ip];
                    let wo_p = apply_lowrank_to_bf16(&pm.wo_bf16, &adapters[t_idxs[0]], sc);
                    let ga_p = apply_lowrank_to_bf16(&pm.gate_bf16, &adapters[t_idxs[1]], sc);
                    let rt_p = t_idxs
                        .get(2)
                        .map(|&ri| apply_lowrank_to_f32(&pm.router_f32, &adapters[ri], sc));
                    eng.patch_layer_weights(
                        ip,
                        Some(&wo_p),
                        Some(&ga_p),
                        rt_p.as_deref(),
                    )?;
                }
                active_baked_scales[ip] = sc;
            }
        } else if let Some(lr) = eng.dream_lora_mut() {
            lr.scales.fill(0.0);
            for (bi, blk) in blocks.iter().enumerate() {
                let sc = block_scales[bi];
                for &ip in &blk.layers {
                    lr.scales[ip] = sc;
                }
            }
        }
        Ok(())
    };

    // Helper: returns true if ALL layers upstream of Coda (`0..18`) have scale == 0.0 -> safe to use L17 boundary cache (8x faster!)
    let is_coda_only_scales = |block_scales: &[f32]| -> bool {
        for (bi, blk) in blocks.iter().enumerate() {
            if block_scales[bi] != 0.0 && blk.layers.iter().any(|&ip| ip < coda_start) {
                return false;
            }
        }
        true
    };

    // Helper: measure Canary KL on first `n_can` anchors (uses L17 boundary cache automatically when possible!)
    let eval_can_kl = |eng: &mut Inkling2Engine<CudaBackend>,
                       n_can: usize,
                       use_coda_cache: bool,
                       route_mode: u8|
     -> Result<f64, Box<dyn std::error::Error>> {
        let mut kl_sum = 0.0f64;
        for ci in 0..n_can {
            let (ref ids, p_len) = canary_seqs[ci];
            // 0 = live Top-8, 1 = upstream-of-Coda pinned (the guard), 2 = every layer pinned.
            eng.set_dream_route_replay(match route_mode {
                1 => can_routes_deep[ci].clone(),
                2 => can_routes[ci].clone(),
                _ => None,
            });
            let tap_cfg = DreamTapConfig {
                pos_start: p_len - 1,
                pos_end: ids.len() - 1,
                min_layer: 0,
                logical_layers: Vec::new(),
                capture_layers: false,
                capture_moe_tmp: false,
                moe_tmp_min_logical: coda_logical_base,
                pass_patch: None,
            };
            let cap = if use_coda_cache {
                if let Some(ref bnd) = can_boundaries[ci] {
                    eng.prefill_from_coda_boundary(ids, tap_cfg, bnd)?
                } else {
                    eng.prefill_with_dream_tap(ids, tap_cfg)?
                }
            } else {
                eng.prefill_with_dream_tap(ids, tap_cfg)?
            };
            eng.set_dream_route_replay(None);
            let g_out = eng.unembed_logp_ent_top64_with_scratch(&unembed_sc, &cap.final_normed, &ids[p_len..], true)?;
            let (ref r_ids, ref r_probs) = can_ref_top[ci];
            let seq_kl = compute_top64_forward_kl(
                r_ids,
                r_probs,
                &g_out.top_ids,
                &g_out.top_probs,
                g_out.logps.len(),
            );
            kl_sum += seq_kl;
        }
        Ok(kl_sum / n_can.max(1) as f64)
    };

    // =========================================================================
    // OPTIONAL CONTROLLED A/B EXPERIMENT: BF16 Direct Merge vs F32 Additive LoRA
    // on the EXACT SAME `B1_LoopEarly (L06-09)` adapter & Canary inputs!
    // =========================================================================
    let mut ab_rows: Vec<Value> = Vec::new();
    if args.ab_bf16_vs_f32 && !args.coda_only {
        let t_ab = Instant::now();
        let ab_can_n = canary_seqs.len().min(4);
        println!("\n[tsuki-AB] Controlled A/B KL Curve on B1_LoopEarly (L06-09) — SAME adapter, SAME inputs:");
        let test_scales = [0.0005f32, 0.002, 0.01, 0.03, 0.06];
        for &sc in &test_scales {
            // 1. F32 Additive Side-Branch
            let mut bsc = vec![0.0f32; blocks.len()];
            bsc[1] = sc;
            set_block_scales(&mut engine, &bsc)?;
            let kl_f32 = eval_can_kl(&mut engine, ab_can_n, false, 0)?;

            // 2. BF16 Direct Merge (disable F32 side-branch, patch BF16 weights on GPU, then restore)
            let zeros = vec![0.0f32; blocks.len()];
            set_block_scales(&mut engine, &zeros)?;
            for &ip in &blocks[1].layers {
                let pm = &phys_meta[ip];
                let t_idxs = &phys_target_indices[ip];
                let wo_p = apply_lowrank_to_bf16(&pm.wo_bf16, &adapters[t_idxs[0]], sc);
                let ga_p = apply_lowrank_to_bf16(&pm.gate_bf16, &adapters[t_idxs[1]], sc);
                engine.patch_layer_weights(ip, Some(&wo_p), Some(&ga_p), None)?;
            }
            let kl_bf16 = eval_can_kl(&mut engine, ab_can_n, false, 0)?;
            for &ip in &blocks[1].layers {
                let pm = &phys_meta[ip];
                engine.patch_layer_weights(ip, Some(&pm.wo_bf16), Some(&pm.gate_bf16), None)?;
            }
            println!(
                "  sc={:6.4} | KL(F32_Add)={:.6} | KL(BF16_Bake)={:.6} | ratio(BF16/F32)={:.1}x",
                sc,
                kl_f32,
                kl_bf16,
                kl_bf16 / kl_f32.max(1e-9)
            );
            ab_rows.push(serde_json::json!({
                "scale": sc,
                "kl_f32_additive": (kl_f32 * 1e6).round() / 1e6,
                "kl_bf16_direct_bake": (kl_bf16 * 1e6).round() / 1e6,
                "ratio_bf16_over_f32": ((kl_bf16 / kl_f32.max(1e-9)) * 10.0).round() / 10.0,
            }));
        }
        println!("[tsuki-AB] Done in {:.2}s\n", t_ab.elapsed().as_secs_f64());
    }

    // =========================================================================
    // OPTIONAL CONTROLLED A/B (`--route-ab`): live Top-8 routing vs frozen expert sets, on the
    // SAME adapter and the SAME Canary inputs, across three decades of step size. A smooth
    // (systematic) response has KL ~ scale^2; a routing avalanche has KL independent of scale.
    // =========================================================================
    let mut route_ab_rows: Vec<Value> = Vec::new();
    if args.route_ab {
        let t_ab = Instant::now();
        let ab_can_n = canary_seqs.len().min(4);
        let test_scales = [0.0f32, 0.0003, 0.03, 0.3, 1.0, 2.0];
        for (bi, blk) in blocks.iter().enumerate() {
            let deep = blk.layers.iter().any(|&ip| ip < coda_start);
            if args.coda_only || !(deep || bi + 1 == blocks.len()) {
                continue;
            }
            println!("\n[tsuki-route-AB] {} — same adapter, same {} Canary anchors:", blk.name, ab_can_n);
            for &sc in &test_scales {
                let mut bsc = vec![0.0f32; blocks.len()];
                bsc[bi] = sc;
                set_block_scales(&mut engine, &bsc)?;
                // Live pass: record the routes it actually takes, to count Top-8 set flips.
                let mut kl_live = 0.0f64;
                let mut flip_sum = 0.0f64;
                engine.set_dream_route_record(true);
                for ci in 0..ab_can_n {
                    let (ref ids, p_len) = canary_seqs[ci];
                    let tap_cfg = DreamTapConfig {
                        pos_start: p_len - 1,
                        pos_end: ids.len() - 1,
                        min_layer: 0,
                        logical_layers: Vec::new(),
                        capture_layers: false,
                        capture_moe_tmp: false,
                        moe_tmp_min_logical: coda_logical_base,
                        pass_patch: None,
                    };
                    let cap = engine.prefill_with_dream_tap(ids, tap_cfg)?;
                    let g = engine.unembed_logp_ent_top64_with_scratch(&unembed_sc, &cap.final_normed, &ids[p_len..], true)?;
                    let (ref r_ids, ref r_probs) = can_ref_top[ci];
                    kl_live += compute_top64_forward_kl(r_ids, r_probs, &g.top_ids, &g.top_probs, g.logps.len());
                    if let (Some(tr), Some(rf)) = (engine.take_dream_route_trace(), can_routes[ci].as_ref()) {
                        flip_sum += rf.set_flip_fraction(&tr);
                    }
                }
                engine.set_dream_route_record(false);
                kl_live /= ab_can_n.max(1) as f64;
                let flip_pct = 100.0 * flip_sum / ab_can_n.max(1) as f64;
                let kl_guard = eval_can_kl(&mut engine, ab_can_n, false, 1)?;
                let kl_frozen = eval_can_kl(&mut engine, ab_can_n, false, 2)?;
                println!(
                    "  sc={:7.4} | KL(live)={:.7} | Top-8 set flips={:6.3}% of (layer,token) cells | KL(upstream pinned, Coda live)={:.7} | KL(all pinned)={:.7}",
                    sc, kl_live, flip_pct, kl_guard, kl_frozen
                );
                route_ab_rows.push(serde_json::json!({
                    "block": blk.name,
                    "scale": sc,
                    "kl_live": (kl_live * 1e7).round() / 1e7,
                    "top8_set_flip_pct": (flip_pct * 1e3).round() / 1e3,
                    "kl_upstream_pinned": (kl_guard * 1e7).round() / 1e7,
                    "kl_all_pinned": (kl_frozen * 1e7).round() / 1e7,
                }));
            }
        }
        set_block_scales(&mut engine, &vec![0.0f32; blocks.len()])?;
        println!("[tsuki-route-AB] Done in {:.2}s\n", t_ab.elapsed().as_secs_f64());
    }

    // =========================================================================
    // STAGE 3: Non-Negative Method X on per-block forward probes (with L17 Boundary Cache!)
    // =========================================================================
    let t3 = Instant::now();
    let n_blk = blocks.len();

    let mut a_vec: Vec<f32> = Vec::new();
    let mut w_vec: Vec<f32> = Vec::new();
    for (ci, &di) in cal_dream_idx.iter().enumerate() {
        let item = &dream_seqs[di];
        // Match Dr. GRPO zero-length-bias weighting + exact zero-mean paired calibration advantage!
        let seq_norm = 1024.0f32 / (item.weights.len().max(1) as f32);
        let c_adv = cal_dream_adv[ci];
        for &wt in &item.weights {
            a_vec.push(c_adv);
            w_vec.push(wt * seq_norm);
        }
    }
    let n_drm_tok = a_vec.len().max(1);
    let n_can_dim: usize = (0..cal_can_n).map(|ci| can_ref_hiddens[ci].len()).sum();

    let mut u_norm_cols: Vec<Vec<f32>> = vec![Vec::with_capacity(n_drm_tok); n_blk];
    let mut c_norm_cols: Vec<Vec<f32>> = vec![Vec::with_capacity(n_can_dim); n_blk];
    let mut u_raw_cols: Vec<Vec<f32>> = vec![Vec::with_capacity(n_drm_tok); n_blk];
    let mut c_raw_cols: Vec<Vec<f32>> = vec![Vec::with_capacity(n_can_dim); n_blk];
    let mut kl_unit_scales: Vec<f64> = vec![0.0; n_blk];
    let mut blk_kls: Vec<f64> = vec![0.0; n_blk];
    let mut blk_snrs: Vec<f64> = vec![0.0; n_blk];
    let mut blk_raw_gains: Vec<f64> = vec![0.0; n_blk];

    println!(
        "[tsuki] Stage 3 ({} routes + L17 Boundary Cache + {}, {} blocks):",
        if frozen_routes { "frozen" } else { "live" },
        if args.coda_only || frozen_routes { "KL-TRPO Method X QP" } else { "Equal-KL Method X QP" },
        n_blk
    );
    let mut probe_eps_used: Vec<f32> = blocks.iter().map(|b| b.probe_eps).collect();
    let mut blk_floors: Vec<f64> = vec![0.0; n_blk];
    let mut blk_gain_t: Vec<f64> = vec![0.0; n_blk];
    for (bi, blk) in blocks.iter().enumerate() {
        let mut pe = blk.probe_eps;
        let mut attempt = 0usize;
        // Upstream of Coda, even with pinned routes a residual step-size-independent KL remains
        // (activation/KV quantization re-rolls). Measure it with a placebo step (1/1000 of the
        // probe) so the probe can be sized by, and the QP curvature taken from, the EXCESS KL.
        let deep = blk.layers.iter().any(|&ip| ip < coda_start);
        let mut floor_kl = 0.0f64;
        if frozen_routes && deep {
            let mut sc = vec![0.0f32; n_blk];
            sc[bi] = pe * 1.0e-3;
            set_block_scales(&mut engine, &sc)?;
            floor_kl = eval_can_kl(&mut engine, cal_can_n, false, 1)?;
        }
        blk_floors[bi] = floor_kl;
        let (raw_dlp, raw_dh, probe_kl) = loop {
            let mut sc = vec![0.0f32; n_blk];
            sc[bi] = pe;
            let use_cache = is_coda_only_scales(&sc);
            set_block_scales(&mut engine, &sc)?;

            let mut raw_dh = Vec::with_capacity(n_can_dim);
            let mut kl_sum = 0.0f64;
            for ci in 0..cal_can_n {
                let (ref ids, p_len) = canary_seqs[ci];
                let tap_cfg = DreamTapConfig {
                    pos_start: p_len - 1,
                    pos_end: ids.len() - 1,
                    min_layer: 0,
                    logical_layers: Vec::new(),
                    capture_layers: false,
                    capture_moe_tmp: false,
                    moe_tmp_min_logical: coda_logical_base,
                    pass_patch: None,
                };
                engine.set_dream_route_replay(if frozen_routes { can_routes_deep[ci].clone() } else { None });
                let cap = match (use_cache, can_boundaries[ci].as_ref()) {
                    (true, Some(bnd)) => engine.prefill_from_coda_boundary(ids, tap_cfg, bnd)?,
                    _ => engine.prefill_with_dream_tap(ids, tap_cfg)?,
                };
                engine.set_dream_route_replay(None);
                let g_out = engine.unembed_logp_ent_top64_with_scratch(
                    &unembed_sc,
                    &cap.final_normed,
                    &ids[p_len..],
                    true,
                )?;
                let (ref r_ids, ref r_probs) = can_ref_top[ci];
                kl_sum += compute_top64_forward_kl(
                    r_ids,
                    r_probs,
                    &g_out.top_ids,
                    &g_out.top_probs,
                    g_out.logps.len(),
                );

                let hs = subsample_hidden(&cap.final_normed, cap.rows, h, 64);
                for (&hn, &ho) in hs.iter().zip(can_ref_hiddens[ci].iter()) {
                    raw_dh.push(hn - ho);
                }
            }
            let probe_kl = (kl_sum / cal_can_n.max(1) as f64).max(1e-8);

            // Size the probe by its measured KL instead of a hand-tuned per-depth eps: Coda blocks
            // land in the linear regime; upstream blocks get a budget-scale probe whose excess KL
            // (and whose gain) stand clear of the placebo floor.
            if frozen_routes && attempt < 3 {
                let excess = probe_kl - floor_kl;
                let (lo, hi, target) = if deep {
                    let m = args.max_can_kl as f64;
                    (0.2 * m, 0.8 * m, 0.45 * m)
                } else {
                    (2.5e-5, 4.0e-4, 1.0e-4)
                };
                if !(lo..=hi).contains(&excess) {
                    let f = (target / excess.max(target / 16.0)).sqrt().clamp(0.25, 4.0) as f32;
                    let new_pe = (pe * f).clamp(1.0e-3, 6.0);
                    if (new_pe - pe).abs() > 0.02 * pe {
                        println!(
                            "  {:20} | eps={:.4} gave probe_KL={:.7} (floor {:.7}) -> eps={:.4}",
                            blk.name, pe, probe_kl, floor_kl, new_pe
                        );
                        pe = new_pe;
                        attempt += 1;
                        continue;
                    }
                }
            }

            let mut raw_dlp = Vec::with_capacity(n_drm_tok);
            for &di in &cal_dream_idx {
                let item = &dream_seqs[di];
                let tap_cfg = DreamTapConfig {
                    pos_start: item.p_len - 1,
                    pos_end: item.ids.len() - 1,
                    min_layer: 0,
                    logical_layers: Vec::new(),
                    capture_layers: false,
                    capture_moe_tmp: false,
                    moe_tmp_min_logical: coda_logical_base,
                    pass_patch: None,
                };
                engine.set_dream_route_replay(if frozen_routes { dream_routes[di].clone() } else { None });
                let cap = match (use_cache, dream_boundaries[di].as_ref()) {
                    (true, Some(bnd)) => engine.prefill_from_coda_boundary(&item.ids, tap_cfg, bnd)?,
                    _ => engine.prefill_with_dream_tap(&item.ids, tap_cfg)?,
                };
                engine.set_dream_route_replay(None);
                let g_out = engine.unembed_logp_ent_top64_with_scratch(
                    &unembed_sc,
                    &cap.final_normed,
                    &item.ids[item.p_len..],
                    item.is_opsd && item.passed,
                )?;
                if item.is_opsd && item.passed {
                    let new_kls = compute_top64_forward_kl_per_token(
                        &item.teacher_top_ids,
                        &item.teacher_top_probs,
                        &g_out.top_ids,
                        &g_out.top_probs,
                        g_out.logps.len(),
                    );
                    for (&bk, &nk) in item.base_teacher_kl.iter().zip(new_kls.iter()) {
                        raw_dlp.push(bk - nk);
                    }
                } else if item.is_opsd {
                    // Failed OPSD episode: exact Reverse-KL token-advantage gain `A_t * (logp_new - logp_old)`
                    for ((&ln, &lo), &ta) in g_out.logps.iter().zip(item.logps.iter()).zip(item.token_advs.iter()) {
                        raw_dlp.push(ta * (ln - lo));
                    }
                } else {
                    for (&ln, &lo) in g_out.logps.iter().zip(item.logps.iter()) {
                        raw_dlp.push(ln - lo);
                    }
                }
            }
            break (raw_dlp, raw_dh, probe_kl);
        };
        probe_eps_used[bi] = pe;
        // Curvature from the excess KL; never trust an excess that is inside the floor's own noise.
        let probe_kl = if deep && frozen_routes {
            (probe_kl - floor_kl).max(0.25 * floor_kl).max(1e-8)
        } else {
            probe_kl
        };

        let sqrt_kl = probe_kl.sqrt();
        blk_kls[bi] = probe_kl;
        kl_unit_scales[bi] = (pe as f64) / sqrt_kl;

        u_raw_cols[bi] = raw_dlp.iter().map(|&v| v / pe).collect();
        c_raw_cols[bi] = raw_dh.iter().map(|&v| v / pe).collect();

        u_norm_cols[bi] = raw_dlp.iter().map(|&v| (v as f64 / sqrt_kl) as f32).collect();

        let dh_hub = huber_clip_token_rows(&raw_dh, h);
        let rms = (dh_hub.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()
            / dh_hub.len().max(1) as f64)
            .sqrt()
            .max(1e-8);
        c_norm_cols[bi] = dh_hub.iter().map(|&v| (v as f64 / rms) as f32).collect();

        let snr: f64 = u_norm_cols[bi]
            .iter()
            .zip(w_vec.iter().zip(a_vec.iter()))
            .map(|(&u, (&w, &a))| (u as f64) * (w as f64) * (a as f64))
            .sum::<f64>()
            / n_drm_tok as f64;
        blk_snrs[bi] = snr;
        let raw_gain: f64 = u_raw_cols[bi]
            .iter()
            .zip(w_vec.iter().zip(a_vec.iter()))
            .map(|(&u, (&w, &a))| (u as f64) * (w as f64) * (a as f64))
            .sum::<f64>()
            / n_drm_tok as f64;
        // Prompt-pair clustered standard error of the gain (pairs [2p, 2p+1] share the same prompt!).
        let mut seq_gain: Vec<f64> = Vec::with_capacity(cal_dream_idx.len());
        let mut off = 0usize;
        for &di in &cal_dream_idx {
            let n_t = dream_seqs[di].weights.len();
            let mut sg = 0.0f64;
            for t in off..(off + n_t).min(raw_dlp.len()) {
                sg += (raw_dlp[t] as f64) * (w_vec[t] as f64) * (a_vec[t] as f64);
            }
            seq_gain.push(sg);
            off += n_t;
        }
        let pair_gains: Vec<f64> = if has_opsd {
            seq_gain.clone()
        } else {
            seq_gain.chunks(2).map(|ch| ch.iter().sum::<f64>()).collect()
        };
        let n_grp = pair_gains.len().max(2) as f64;
        let pg_mean = pair_gains.iter().sum::<f64>() / n_grp;
        let pg_var = pair_gains.iter().map(|v| (v - pg_mean) * (v - pg_mean)).sum::<f64>() / (n_grp - 1.0);
        let gain_se = (pg_var * n_grp).sqrt() / n_drm_tok as f64 / pe as f64;
        let t_stat = raw_gain / gain_se.max(1e-12);
        blk_gain_t[bi] = t_stat;
        // Symmetric block credit across ALL depths (zero asymmetric handicap against upstream layers!)
        let credited = raw_gain.max(0.0);
        blk_raw_gains[bi] = credited;
        println!(
            "  {:20} | eps={:.4} | d_gain/eps={:+.6} (t={:+.2}, credited {:+.6}) | excess_KL={:.6} floor={:.6} | Fisher_SNR(g/sqrtKL)={:+.5}",
            blk.name, pe, raw_gain, t_stat, credited, probe_kl, floor_kl, snr
        );
    }

    // Solve Non-Negative Method X QP:
    // - Coda-only: exact v0.2 Raw-Drift QP (beta_can=20.0, ridge=1e-4) preserving true curvature sensitivity!
    // - Full 48L: Equal-KL Huberized QP normalizing multi-decade deep-vs-coda scales.
    let mut h_mat = vec![0.0f64; n_blk * n_blk];
    let mut rhs = vec![0.0f64; n_blk];
    let mut gamma_phys_unit = vec![0.0f32; n_blk];
    let mut gamma_kl_share = vec![0.0f64; n_blk];

    if args.coda_only || frozen_routes {
        // Exact Scale-Invariant KL-Calibrated TRPO Layer QP (zero magic scale constants!):
        //   H_ij = (sqrt(KL_i)/pe_i) * (sqrt(KL_j)/pe_j) * (cos(c_i, c_j) + 0.15 * delta_ij)
        // Diagonal H_ii = 1.15 * KL_i / pe_i^2 matches TRUE measured Canary KL curvature,
        // automatically concentrating budget on highest Fisher-SNR layers (e.g. L19-L21 + L23)
        // instead of overfitting L23 via uncalibrated hidden-state norm!
        let c_norms: Vec<f64> = (0..n_blk)
            .map(|i| {
                c_raw_cols[i]
                    .iter()
                    .map(|&v| (v as f64) * (v as f64))
                    .sum::<f64>()
                    .sqrt()
                    .max(1e-12)
            })
            .collect();
        let s_kl: Vec<f64> = (0..n_blk)
            .map(|i| blk_kls[i].sqrt() / (probe_eps_used[i] as f64).max(1e-6))
            .collect();
        // Anti-collapse diagonal ridge damping (0.50 instead of 0.15) so correlated depth blocks
        // share updates smoothly across Prelude + Loop Core + Coda instead of collapsing onto 1 block.
        let damp = 0.50f64;
        for i in 0..n_blk {
            rhs[i] = blk_raw_gains[i].max(0.0);
            for j in 0..=i {
                let mut dot = 0.0f64;
                for t in 0..n_can_dim {
                    dot += (c_raw_cols[i][t] as f64) * (c_raw_cols[j][t] as f64);
                }
                let cos_ij = (dot / (c_norms[i] * c_norms[j])).clamp(-0.95, 1.0);
                let val = s_kl[i] * s_kl[j] * (cos_ij + if i == j { damp } else { 0.0 });
                h_mat[i * n_blk + j] = val;
                h_mat[j * n_blk + i] = val;
            }
        }
        let mut gamma_raw = solve_nnqp(&h_mat, &rhs, n_blk, 1200);
        // Coda KL cap: keep Coda strictly subordinate (`coda_kl_cap`, default 15%) and reserve
        // the majority of the budget for Prelude + Loop Core.
        let cap = args.coda_kl_cap.clamp(0.0, 1.0) as f64;
        if !args.coda_only && cap < 1.0 {
            let is_deep: Vec<bool> =
                blocks.iter().map(|b| b.layers.iter().any(|&ip| ip < coda_start)).collect();
            let solve_group = |want_deep: bool| -> (Vec<f64>, f64) {
                let idx: Vec<usize> = (0..n_blk).filter(|&i| is_deep[i] == want_deep).collect();
                let m = idx.len();
                let mut g = vec![0.0f64; n_blk];
                if m == 0 {
                    return (g, 0.0);
                }
                let mut hh = vec![0.0f64; m * m];
                let mut rr = vec![0.0f64; m];
                for (a, &i) in idx.iter().enumerate() {
                    rr[a] = rhs[i];
                    for (b, &j) in idx.iter().enumerate() {
                        hh[a * m + b] = h_mat[i * n_blk + j];
                    }
                }
                let sol = solve_nnqp(&hh, &rr, m, 1200);
                let mut k = 0.0f64;
                for a in 0..m {
                    for b in 0..m {
                        k += sol[a] * hh[a * m + b] * sol[b];
                    }
                    g[idx[a]] = sol[a];
                }
                (g, k)
            };
            let (g_deep, k_deep) = solve_group(true);
            let (g_coda, k_coda) = solve_group(false);
            if k_deep > 1e-18 && k_coda > 1e-18 {
                let a_c = (cap / k_coda).sqrt();
                let a_d = ((1.0 - cap) / k_deep).sqrt();
                for i in 0..n_blk {
                    gamma_raw[i] = a_c * g_coda[i] + a_d * g_deep[i];
                }
                println!(
                    "  [coda-kl-cap] Coda capped at {:.0}% of the KL budget; {:.0}% reserved upstream of Coda",
                    cap * 100.0,
                    (1.0 - cap) * 100.0
                );
            } else if k_deep <= 1e-18 {
                println!("  [coda-kl-cap] no upstream block has a positive gain; nothing to reserve");
            }
        }
        // Per-block anti-collapse cap: prevent ANY single block (e.g. L23 or B0) from taking > max_block_share
        // of the total diagonal KL weight when multiple blocks have positive Fisher SNR!
        let max_blk = args.max_block_share.clamp(0.15, 1.0) as f64;
        let pos_blks: Vec<usize> = (0..n_blk).filter(|&i| rhs[i] > 1e-12 && h_mat[i * n_blk + i] > 1e-18).collect();
        if pos_blks.len() >= 2 && max_blk < 0.999 {
            // Seed any positive-SNR block that NNQP zeroed out with a small SNR-proportional floor before capping
            let mut w_diag: Vec<f64> = (0..n_blk).map(|i| gamma_raw[i] * gamma_raw[i] * h_mat[i * n_blk + i]).collect();
            let w_tot: f64 = w_diag.iter().sum();
            if w_tot > 1e-18 {
                // Blend 70% QP + 30% SNR-proportional across positive blocks (respecting coda_kl_cap!)
                let mut snr_w = vec![0.0f64; n_blk];
                let snr_sum: f64 = pos_blks.iter().map(|&i| blk_snrs[i].max(0.0)).sum();
                if snr_sum > 1e-12 {
                    for &i in &pos_blks {
                        snr_w[i] = blk_snrs[i].max(0.0) / snr_sum;
                    }
                    if !args.coda_only && cap < 1.0 {
                        let c_sum: f64 = (0..n_blk).filter(|&i| !blocks[i].layers.iter().any(|&ip| ip < coda_start)).map(|i| snr_w[i]).sum();
                        let d_sum: f64 = (0..n_blk).filter(|&i| blocks[i].layers.iter().any(|&ip| ip < coda_start)).map(|i| snr_w[i]).sum();
                        if c_sum > 1e-12 && d_sum > 1e-12 {
                            for i in 0..n_blk {
                                let deep = blocks[i].layers.iter().any(|&ip| ip < coda_start);
                                snr_w[i] = if deep { snr_w[i] * (1.0 - cap) / d_sum } else { snr_w[i] * cap / c_sum };
                            }
                        }
                    }
                    for i in 0..n_blk {
                        let qp_share = w_diag[i] / w_tot;
                        w_diag[i] = 0.70 * qp_share + 0.30 * snr_w[i];
                    }
                } else {
                    for i in 0..n_blk {
                        w_diag[i] /= w_tot;
                    }
                }
                // Iterative water-filling clamp so no block exceeds max_blk
                for _ in 0..8 {
                    let mut excess = 0.0f64;
                    let mut free_sum = 0.0f64;
                    for &i in &pos_blks {
                        if w_diag[i] > max_blk {
                            excess += w_diag[i] - max_blk;
                            w_diag[i] = max_blk;
                        } else if w_diag[i] > 0.0 {
                            free_sum += w_diag[i];
                        }
                    }
                    if excess <= 1e-9 || free_sum <= 1e-12 {
                        break;
                    }
                    for &i in &pos_blks {
                        if w_diag[i] < max_blk - 1e-9 {
                            w_diag[i] += excess * (w_diag[i] / free_sum);
                        }
                    }
                }
                for i in 0..n_blk {
                    gamma_raw[i] = if h_mat[i * n_blk + i] > 1e-18 && w_diag[i] > 0.0 {
                        (w_diag[i] / h_mat[i * n_blk + i]).sqrt()
                    } else {
                        0.0
                    };
                }
            }
        }
        // Scale gamma_phys_unit so that the predicted quadratic Canary KL at tau=1.0 equals 0.55 * max_can_kl!
        let mut pred_kl = 0.0f64;
        for i in 0..n_blk {
            for j in 0..n_blk {
                pred_kl += gamma_raw[i] * h_mat[i * n_blk + j] * gamma_raw[j];
            }
        }
        let target_kl = (args.max_can_kl as f64) * 0.55;
        let unit_mult = if pred_kl > 1e-16 {
            (target_kl / pred_kl).sqrt()
        } else {
            0.0
        };
        let kl_w_sum: f64 = (0..n_blk).map(|i| gamma_raw[i] * gamma_raw[i] * h_mat[i * n_blk + i]).sum();
        for i in 0..n_blk {
            gamma_phys_unit[i] = (gamma_raw[i] * unit_mult) as f32;
            gamma_kl_share[i] = gamma_raw[i] * gamma_raw[i] * h_mat[i * n_blk + i] / kl_w_sum.max(1e-18);
        }
    } else {
        let beta_can = 1.0f64;
        let beta_drm = 0.25f64;
        let ridge = 0.25f64;
        for i in 0..n_blk {
            rhs[i] = blk_snrs[i].max(0.0);
            for j in 0..=i {
                let mut cc = 0.0f64;
                for t in 0..n_can_dim {
                    cc += (c_norm_cols[i][t] as f64) * (c_norm_cols[j][t] as f64);
                }
                cc /= n_can_dim.max(1) as f64;
                let mut uu = 0.0f64;
                for t in 0..n_drm_tok {
                    uu += (u_norm_cols[i][t] as f64) * (u_norm_cols[j][t] as f64) * (w_vec[t] as f64);
                }
                uu /= n_drm_tok as f64;
                let val = beta_can * cc + beta_drm * uu + if i == j { ridge } else { 0.0 };
                h_mat[i * n_blk + j] = val;
                h_mat[j * n_blk + i] = val;
            }
        }
        let gamma_kl_raw = solve_nnqp(&h_mat, &rhs, n_blk, 800);
        let kl_l2 = (gamma_kl_raw.iter().map(|v| v * v).sum::<f64>()).sqrt();
        let target_sqrt_kl_at_tau1 = (args.max_can_kl as f64 * 0.55).sqrt();
        let kl_sum_w: f64 = gamma_kl_raw.iter().sum();
        for i in 0..n_blk {
            if kl_l2 > 1e-12 {
                let g_kl = (gamma_kl_raw[i] / kl_l2) * target_sqrt_kl_at_tau1;
                gamma_phys_unit[i] = (g_kl * kl_unit_scales[i]) as f32;
                gamma_kl_share[i] = gamma_kl_raw[i] / kl_sum_w.max(1e-12);
            }
        }
    }
    println!(
        "[tsuki] Stage 3 (Method X QP) done in {:.2}s:",
        t3.elapsed().as_secs_f64()
    );
    for (bi, blk) in blocks.iter().enumerate() {
        println!(
            "    {:20} | KL_share={:5.1}% | phys_scale_at_tau1={:.4}",
            blk.name,
            gamma_kl_share[bi] * 100.0,
            gamma_phys_unit[bi]
        );
    }

    // =========================================================================
    // STAGE 4: Hard KL-Guarded Ray Line Search (early KL short-circuit + midpoint!)
    // =========================================================================
    let t4 = Instant::now();
    let eval_can_n = canary_seqs.len().min(10);
    let taus: &[f32] = if args.coda_only || frozen_routes {
        &[0.25, 0.50, 1.00, 1.50, 2.00, 2.50]
    } else {
        &[0.35, 0.65, 1.00, 1.40, 1.90, 2.50]
    };
    let mut best_tau = 0.0f32;
    let mut best_surr = 0.0f32;
    let mut best_kl = 0.0f32;
    let mut last_ok_tau = 0.0f32;
    let mut first_fail_tau: Option<f32> = None;

    // Re-roll floor of the COMBINED direction (two placebo draws at ~1/1000 step). It is zero
    // when only Coda moves. `--kl-floor-credit` decides how much of it the guard forgives.
    let mut comb_floor = 0.0f64;
    if frozen_routes && !is_coda_only_scales(&gamma_phys_unit) {
        for &f in &[1.0e-3f32, 2.0e-3] {
            let sc: Vec<f32> = gamma_phys_unit.iter().map(|&g| f * g).collect();
            set_block_scales(&mut engine, &sc)?;
            comb_floor += 0.5 * eval_can_kl(&mut engine, eval_can_n, false, 1)?;
        }
        set_block_scales(&mut engine, &vec![0.0f32; n_blk])?;
    }
    let floor_credit = (args.kl_floor_credit.clamp(0.0, 1.0) as f64 * comb_floor) as f32;

    let mut eval_tau = |eng: &mut Inkling2Engine<CudaBackend>,
                        tau: f32|
     -> Result<(bool, f32, f32), Box<dyn std::error::Error>> {
        let sc: Vec<f32> = gamma_phys_unit.iter().map(|&g| tau * g).collect();
        let use_cache = is_coda_only_scales(&sc);
        set_block_scales(eng, &sc)?;

        let mean_kl = eval_can_kl(eng, eval_can_n, use_cache, if frozen_routes { 1 } else { 0 })? as f32;
        if mean_kl - floor_credit > args.max_can_kl {
            println!(
                "  tau={:4.2} | surr_all=  (skip) | can_k3_kl={:.6} | SKIP_KL",
                tau, mean_kl
            );
            return Ok((false, 0.0, mean_kl));
        }

        let mut surr_sum = 0.0f64;
        for (ci, &di) in cal_dream_idx.iter().enumerate() {
            let item = &dream_seqs[di];
            let tap_cfg = DreamTapConfig {
                pos_start: item.p_len - 1,
                pos_end: item.ids.len() - 1,
                min_layer: 0,
                logical_layers: Vec::new(),
                capture_layers: false,
                capture_moe_tmp: false,
                moe_tmp_min_logical: coda_logical_base,
                pass_patch: None,
            };
            eng.set_dream_route_replay(if frozen_routes { dream_routes[di].clone() } else { None });
            let cap = if use_cache {
                if let Some(ref bnd) = dream_boundaries[di] {
                    eng.prefill_from_coda_boundary(&item.ids, tap_cfg, bnd)?
                } else {
                    eng.prefill_with_dream_tap(&item.ids, tap_cfg)?
                }
            } else {
                eng.prefill_with_dream_tap(&item.ids, tap_cfg)?
            };
            eng.set_dream_route_replay(None);
            let g_out = eng.unembed_logp_ent_top64_with_scratch(
                &unembed_sc,
                &cap.final_normed,
                &item.ids[item.p_len..],
                item.is_opsd && item.passed,
            )?;
            let mut seq_s = 0.0f64;
            if item.is_opsd && item.passed {
                let new_kls = compute_top64_forward_kl_per_token(
                    &item.teacher_top_ids,
                    &item.teacher_top_probs,
                    &g_out.top_ids,
                    &g_out.top_probs,
                    g_out.logps.len(),
                );
                let w_opsd = cal_dream_adv[ci] as f64;
                for (&bk, &nk) in item.base_teacher_kl.iter().zip(new_kls.iter()) {
                    seq_s += w_opsd * (bk - nk) as f64;
                }
            } else if item.is_opsd {
                for ((&nlp, &olp), &ta) in g_out.logps.iter().zip(item.logps.iter()).zip(item.token_advs.iter()) {
                    let adv = ta as f64;
                    let ratio = ((nlp - olp) as f64).clamp(-8.0, 8.0).exp();
                    let clipped = ratio.clamp(0.8, 1.28);
                    seq_s += (ratio * adv).min(clipped * adv) - adv;
                }
            } else {
                let adv = cal_dream_adv[ci] as f64;
                for (&nlp, &olp) in g_out.logps.iter().zip(item.logps.iter()) {
                    let ratio = ((nlp - olp) as f64).clamp(-8.0, 8.0).exp();
                    let clipped = ratio.clamp(0.8, 1.28);
                    seq_s += (ratio * adv).min(clipped * adv) - adv;
                }
            }
            surr_sum += seq_s / g_out.logps.len().max(1) as f64;
        }
        let mean_surr = (surr_sum / cal_dream_idx.len().max(1) as f64) as f32;
        println!(
            "  tau={:4.2} | surr_all={:+.6} | can_k3_kl={:.6} | OK",
            tau, mean_surr, mean_kl
        );
        Ok((true, mean_surr, mean_kl))
    };

    println!(
        "[tsuki] Stage 4 (Ray Line Search, hard {} Canary KL <= {:.4}; re-roll floor of this direction={:.6}, forgiven={:.6}):",
        if frozen_routes { "upstream-pinned" } else { "live" },
        args.max_can_kl,
        comb_floor,
        floor_credit
    );
    for &tau in taus {
        let (ok, mean_surr, mean_kl) = eval_tau(&mut engine, tau)?;
        if ok {
            last_ok_tau = tau;
            if mean_surr > best_surr + 1e-6 {
                best_surr = mean_surr;
                best_tau = tau;
                best_kl = mean_kl;
            }
        } else {
            first_fail_tau = Some(tau);
            break;
        }
    }
    // 2-step bisection at the exact KL frontier when we have a bracket [last_ok_tau, first_fail_tau]
    if let Some(mut hi_tau) = first_fail_tau {
        let mut lo_tau = last_ok_tau;
        for _ in 0..2 {
            if lo_tau > 0.0 && (hi_tau - lo_tau) >= 0.12 {
                let mid_tau = 0.5 * (lo_tau + hi_tau);
                let (ok, mean_surr, mean_kl) = eval_tau(&mut engine, mid_tau)?;
                if ok {
                    lo_tau = mid_tau;
                    if mean_surr > best_surr + 1e-6 {
                        best_surr = mean_surr;
                        best_tau = mid_tau;
                        best_kl = mean_kl;
                    }
                } else {
                    hi_tau = mid_tau;
                }
            } else {
                break;
            }
        }
    }
    println!(
        "[tsuki] Stage 4 done in {:.2}s | selected tau={:.2} (surr={:+.6}, KL={:.6})",
        t4.elapsed().as_secs_f64(),
        best_tau,
        best_surr,
        best_kl
    );

    // =========================================================================
    // POST-SELECTION AUDIT (frozen-route mode): what does the chosen step look like with live
    // routing, how much of that is step-size-independent jitter, and does it survive the BF16
    // bake that SmallTide's `DenseOverlay` applies at serve time?
    // =========================================================================
    let mut audit_kl_live = f64::NAN;
    let mut audit_kl_floor = f64::NAN;
    let mut audit_bake: Option<(bool, f32, f32)> = None;
    let mut audit_placebo_bake_live = f64::NAN;
    if frozen_routes && best_tau > 0.0 {
        let sc: Vec<f32> = gamma_phys_unit.iter().map(|&g| best_tau * g).collect();
        let use_cache = is_coda_only_scales(&sc);
        if !bake_mode.get() {
            // Entering bake mode zeroes the F32 side-branch; leaving it must first restore the
            // original BF16 weights (done by the zero-scale call while still in bake mode).
            println!("[tsuki] Audit: BF16-baked weights (serve-time parity) at tau={:.2}:", best_tau);
            bake_mode.set(true);
            audit_bake = Some(eval_tau(&mut engine, best_tau)?);
            if args.placebo_scale > 0.0 {
                // The exported placebo as SmallTide will serve it: BF16-baked, live routing.
                let sc_p: Vec<f32> = sc.iter().map(|&v| v * args.placebo_scale).collect();
                set_block_scales(&mut engine, &sc_p)?;
                audit_placebo_bake_live = eval_can_kl(&mut engine, eval_can_n, use_cache, 0)?;
                println!(
                    "[tsuki] Audit: BF16-baked placebo ({}x step) live KL={:.6}",
                    args.placebo_scale, audit_placebo_bake_live
                );
            }
            set_block_scales(&mut engine, &vec![0.0f32; n_blk])?;
            bake_mode.set(false);
        }
        set_block_scales(&mut engine, &sc)?;
        audit_kl_live = eval_can_kl(&mut engine, eval_can_n, use_cache, 0)?;
        let sc_tiny: Vec<f32> = sc.iter().map(|&v| v * 1.0e-3).collect();
        set_block_scales(&mut engine, &sc_tiny)?;
        audit_kl_floor = eval_can_kl(&mut engine, eval_can_n, use_cache, 0)?;
        set_block_scales(&mut engine, &vec![0.0f32; n_blk])?;
        println!(
            "[tsuki] Audit: guard KL={:.6} | live KL={:.6} | live KL of the SAME direction at 1/1000 step (re-roll floor)={:.6}",
            best_kl, audit_kl_live, audit_kl_floor
        );
    }

    // Clean up F32 LoRA side-branch & reusable unembed scratch GPU buffers
    engine.set_dream_lora(None);
    for buf in lora_bufs {
        let _ = backend.free_device(buf);
    }
    engine.free_unembed_scratch(unembed_sc);

    let info_end = backend.device_info()?;
    let end_extra_vram_mib = info_loaded
        .free_vram_bytes
        .saturating_sub(info_end.free_vram_bytes) as f64
        / (1024.0 * 1024.0);
    let train_s = t_train.elapsed().as_secs_f64();
    let unique_tok_per_s = total_unique_tokens as f64 / train_s.max(1e-6);

    // 5. Export SmallTide-native BF16 overlay.safetensors (stacking onto `--init-overlay` when provided!)
    let mut layer_scale: HashMap<usize, f32> = HashMap::new();
    for (bi, blk) in blocks.iter().enumerate() {
        let sc = best_tau * gamma_phys_unit[bi];
        for &ip in &blk.layers {
            layer_scale.insert(ip, sc);
        }
    }
    let raw_scales: Vec<f32> = adapters
        .iter()
        .map(|ad| *layer_scale.get(&ad.layer_idx).unwrap_or(&0.0))
        .collect();
    let (active_adapters, active_scales) = if let Some(ref prev_map) = prev_overlay_map {
        stack_with_prev_overlay(prev_map, &adapters, &raw_scales, args.max_stacked_rank)
    } else {
        let mut aa = Vec::new();
        let mut as_ = Vec::new();
        for (ad, &sc) in adapters.iter().zip(raw_scales.iter()) {
            if sc.abs() >= 1e-4 {
                aa.push(ad.clone());
                as_.push(sc);
            }
        }
        (aa, as_)
    };

    let mut meta = BTreeMap::new();
    meta.insert("format".into(), "tsuki_inkling2_bf16_lora_v1".into());
    meta.insert(
        "algorithm".into(),
        if args.coda_only {
            "tsuki_v03_gpu_coda_fixedX".into()
        } else {
            "tsuki_v03_gpu_full48_f32lora_equalKL".into()
        },
    );
    meta.insert("rank".into(), args.rank.to_string());
    meta.insert("best_tau".into(), format!("{best_tau:.4}"));
    meta.insert("best_surr".into(), format!("{best_surr:.6}"));
    meta.insert("canary_k3_kl".into(), format!("{best_kl:.6}"));
    meta.insert("train_elapsed_s".into(), format!("{train_s:.2}"));

    let bytes_written = if !active_adapters.is_empty() {
        save_overlay_safetensors(&args.out_overlay, &active_adapters, &active_scales, &meta)?
    } else {
        save_overlay_safetensors(&args.out_overlay, &adapters, &vec![0.0f32; adapters.len()], &meta)?
    };
    let size_mb = bytes_written as f64 / (1024.0 * 1024.0);
    if args.placebo_scale > 0.0 && prev_overlay_map.is_none() && !active_adapters.is_empty() {
        let p_scales: Vec<f32> = active_scales.iter().map(|&v| v * args.placebo_scale).collect();
        let p_path = args.out_overlay.with_extension("placebo.safetensors");
        let mut p_meta = meta.clone();
        p_meta.insert("placebo_scale".into(), format!("{}", args.placebo_scale));
        save_overlay_safetensors(&p_path, &active_adapters, &p_scales, &p_meta)?;
        println!("[tsuki] Placebo overlay ({}x step) -> {}", args.placebo_scale, p_path.display());
    }

    let block_summary: Vec<Value> = blocks
        .iter()
        .enumerate()
        .map(|(bi, blk)| {
            serde_json::json!({
                "block": blk.name,
                "probe_eps": probe_eps_used[bi],
                "probe_floor_kl": (blk_floors[bi] * 1e7).round() / 1e7,
                "gain_t_stat": (blk_gain_t[bi] * 100.0).round() / 100.0,
                "probe_kl": (blk_kls[bi] * 1e6).round() / 1e6,
                "fisher_snr": (blk_snrs[bi] * 1e5).round() / 1e5,
                "kl_share_pct": (gamma_kl_share[bi] * 1000.0).round() / 10.0,
                "final_scale": ((best_tau * gamma_phys_unit[bi]) as f64 * 1e4).round() / 1e4,
            })
        })
        .collect();

    let summary = serde_json::json!({
        "engine": "tsuki-v10-frozenroute-drgrpo-svd64-kltrpo-gpu",
        "mode": if args.coda_only { "coda_only" } else { "full_48_logical_layers" },
        "out_overlay": args.out_overlay.to_string_lossy(),
        "overlay_size_mb": (size_mb * 100.0).round() / 100.0,
        "num_targets_total": adapters.len(),
        "num_targets_exported": active_adapters.len(),
        "physical_layers": phys_layers.len(),
        "logical_layers": capture_ils.len(),
        "unique_input_tokens": total_unique_tokens,
        "unique_tok_per_sec": (unique_tok_per_s * 10.0).round() / 10.0,
        "dream_trajectories": dream_seqs.len(),
        "used_groups": used_groups,
        "canary_anchors": canary_seqs.len(),
        "blocks": block_summary,
        "ab_bf16_vs_f32": ab_rows,
        "routes": if frozen_routes { "upstream_pinned" } else { "live" },
        "coda_kl_cap": args.coda_kl_cap,
        "relay": args.relay,
        "relay_secs": (relay_secs * 100.0).round() / 100.0,
        "relay_stash_mib": (relay_bytes as f64 / (1024.0 * 1024.0) * 10.0).round() / 10.0,
        "relay_skipped_pairs": relay_skipped,
        "stage2b_forward_s": (stage2b_fwd_s * 100.0).round() / 100.0,
        "guard_reroll_floor_kl": (comb_floor * 1e6).round() / 1e6,
        "guard_floor_forgiven_kl": (floor_credit as f64 * 1e6).round() / 1e6,
        "audit_placebo_baked_live_kl": if audit_placebo_bake_live.is_finite() { serde_json::json!((audit_placebo_bake_live * 1e6).round() / 1e6) } else { Value::Null },
        "route_ab": route_ab_rows,
        "audit_live_kl": if audit_kl_live.is_finite() { serde_json::json!((audit_kl_live * 1e6).round() / 1e6) } else { Value::Null },
        "audit_live_jitter_floor_kl": if audit_kl_floor.is_finite() { serde_json::json!((audit_kl_floor * 1e6).round() / 1e6) } else { Value::Null },
        "audit_bf16_bake": match audit_bake {
            Some((ok, surr, kl)) => serde_json::json!({"within_kl": ok, "surr": (surr as f64 * 1e6).round() / 1e6, "frozen_kl": (kl as f64 * 1e6).round() / 1e6}),
            None => Value::Null,
        },
        "best_tau": best_tau,
        "best_surr": (best_surr as f64 * 1e6).round() / 1e6,
        "canary_k3_kl": (best_kl as f64 * 1e6).round() / 1e6,
        "model_vram_gib": (model_vram_gib * 100.0).round() / 100.0,
        "peak_extra_vram_mib": (peak_extra_vram_mib * 10.0).round() / 10.0,
        "end_extra_vram_mib": (end_extra_vram_mib * 10.0).round() / 10.0,
        "train_elapsed_s": (train_s * 100.0).round() / 100.0,
        "total_elapsed_s": (t_total.elapsed().as_secs_f64() * 100.0).round() / 100.0,
    });
    if let Some(p) = args.out_overlay.parent() {
        std::fs::write(
            p.join("tsuki_rust_summary.json"),
            serde_json::to_string_pretty(&summary)?,
        )?;
    }
    println!("\n=== tsuki v1.0 Pure-GPU Summary ===");
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}
