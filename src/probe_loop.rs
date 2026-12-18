//! 4-Way Pass-Selective Forward Probe (`tsuki probe-loop`) for Inkling-2-Mini Loop Core (`L06..L17`).
//!
//! Directly answers the reviewer's diagnostic question on real 30B `Inkling-2-Mini`:
//!   1. For shared Loop Core weights `W_l` executed across 3 passes (`Pass 0, Pass 1, Pass 2`),
//!      apply the EXACT SAME candidate update `dW_l` to:
//!        - Pass 0 only (`mask = 0b001`)
//!        - Pass 1 only (`mask = 0b010`)
//!        - Pass 2 only (`mask = 0b100`)
//!        - All 3 passes (`mask = 0b111`)
//!      and measure `(lin_gain, h_drift, cos(d0,d1,d2), linearity_err)`.
//!   2. Compare:
//!        - Variant A: Pass-2-only Canary Null-Space `U0^(2)` (r0=64) + Pass-2 Woodbury
//!        - Variant B: 3-Pass Joint Canary Null-Space `U0^(0,1,2)` (r0=128) + 3-Pass Shared Woodbury (`g0+g1+g2`)

use crate::chat_template::render_prompt_and_full;
use crate::linalg::{
    cholesky_solve, l2_norm, matmul_at_b_add, matmul_rm, project_nullspace, qr_reduced, Rng,
};
use crate::overlay::{
    apply_lowrank_to_bf16, apply_lowrank_to_f32, LowRankAdapter, TargetRole,
};
use crate::pullback::{compute_logps_and_pullback, compute_logps_only, HostUnembedBf16};
use serde_json::Value;
use smalltide_backend_cuda::CudaBackend;
use smalltide_core::{ComputeBackend, Inkling2Config, TideConfig};
use smalltide_io::dense_loader::Inkling2DenseHost;
use smalltide_io::quant::bf16_to_f32;
use smalltide_io::stide_pack::StidePackReader;
use smalltide_io::tokenizer::BpeTokenizer;
use smalltide_model_inkling2::dream_tap::{DreamTapConfig, PassPatchSpec};
use smalltide_model_inkling2::engine::Inkling2Engine;
use smalltide_model_inkling2::weights::Inkling2DenseGpu;
use smalltide_tide::runtime::TideExecutor;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

pub struct ProbeLoopArgs {
    pub model_dir: PathBuf,
    pub rollouts_jsonl: PathBuf,
    pub base_eval_json: PathBuf,
    pub night1_tasks_jsonl: PathBuf,
    pub probe_layers: Vec<usize>,
    pub eps: f32,
    pub no_router: bool,
    pub rank: usize,
    pub r0_single: usize,
    pub r0_joint: usize,
    pub max_dreams: usize,
    pub max_canaries: usize,
    pub max_seq_len: usize,
}

impl Default for ProbeLoopArgs {
    fn default() -> Self {
        Self {
            model_dir: PathBuf::from("../smalltide/models/Inkling-2-Mini-Unbound-noloop-v2-cand"),
            rollouts_jsonl: PathBuf::from("../smalltide/experiments/ns_roll/night1_rollouts_g8.jsonl"),
            base_eval_json: PathBuf::from("../smalltide/experiments/ns_roll/base_inkling_eval.json"),
            night1_tasks_jsonl: PathBuf::from("tasks/night1_hard_coding_tool.jsonl"),
            probe_layers: vec![6, 9, 12, 15, 17],
            eps: 0.03,
            no_router: false,
            rank: 16,
            r0_single: 64,
            r0_joint: 128,
            max_dreams: 8,
            max_canaries: 4,
            max_seq_len: 1792,
        }
    }
}

struct SeqItem {
    ids: Vec<u32>,
    p_len: usize,
    adv: f32,
    logps: Vec<f32>,
    weights: Vec<f32>,
    dh_coda: Vec<f32>,
}

struct LayerBaseHost {
    ip: usize,
    wo_bf16: Vec<u8>,
    wo_f32: Vec<f32>,
    wo_norm: f32,
    gate_bf16: Vec<u8>,
    gate_norm: f32,
    router_f32: Vec<f32>,
    router_norm: f32,
    attn_sconv_lag0: Vec<f32>,
    mlp_sconv_lag0: Vec<f32>,
}

fn bf16_to_f32_vec(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(2)
        .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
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

fn cosine_f64(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na < 1e-16 || nb < 1e-16 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

pub fn run_probe_loop(args: &ProbeLoopArgs) -> Result<(), Box<dyn std::error::Error>> {
    let t_total = Instant::now();
    println!("=== tsuki probe-loop — 4-Way Pass-Selective Loop Core Probe (P0 / P1 / P2 / All3) ===");
    println!(
        "Layers={:?} | eps={} | no_router={} | r0_single={} vs r0_joint={} | dreams={} | canaries={}",
        args.probe_layers, args.eps, args.no_router, args.r0_single, args.r0_joint, args.max_dreams, args.max_canaries
    );

    let tok = BpeTokenizer::from_file(&args.model_dir.join("tokenizer.json"))?;
    let cfg = Inkling2Config::default();
    let h = cfg.hidden_size;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let n_exp = cfg.n_routed_experts;
    let vocab = cfg.unpadded_vocab_size;
    let eps_norm = cfg.rms_norm_eps;
    let softcap = cfg.final_logit_softcapping;
    let core_len = cfg.loop_end_exclusive - cfg.loop_start_layer; // 12

    // 1. Prepare compact dream & canary subsets
    let mut all_dreams: Vec<SeqItem> = Vec::new();
    {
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
            let rews: Vec<f64> = samples
                .iter()
                .map(|x| x.get("reward").and_then(|v| v.as_f64()).unwrap_or(0.0))
                .collect();
            let n_pass = samples
                .iter()
                .filter(|x| x.get("passed").and_then(|v| v.as_bool()).unwrap_or(false))
                .count();
            if rews.is_empty() || n_pass == 0 {
                continue;
            }
            let mu = rews.iter().sum::<f64>() / rews.len() as f64;
            let std = (rews.iter().map(|r| (r - mu).powi(2)).sum::<f64>() / rews.len() as f64).sqrt();
            if std < 1e-3 {
                continue;
            }
            let msgs = grp
                .get("messages")
                .and_then(|x| x.as_array())
                .cloned()
                .unwrap_or_default();
            let tools = grp
                .get("tools")
                .and_then(|x| x.as_array())
                .cloned()
                .unwrap_or_default();
            for (samp, &r) in samples.iter().zip(rews.iter()) {
                let adv = ((r - mu) / (std + 1e-4)) as f32;
                if adv.abs() < 0.2 {
                    continue;
                }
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
                if full_ids.len() > p_ids.len() + 8 {
                    all_dreams.push(SeqItem {
                        ids: full_ids,
                        p_len: p_ids.len(),
                        adv,
                        logps: Vec::new(),
                        weights: Vec::new(),
                        dh_coda: Vec::new(),
                    });
                }
            }
        }
    }
    let step = (all_dreams.len() / args.max_dreams.max(1)).max(1);
    let mut dreams: Vec<SeqItem> = all_dreams
        .into_iter()
        .step_by(step)
        .take(args.max_dreams)
        .collect();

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
    let mut canaries: Vec<(Vec<u32>, usize)> = Vec::new();
    if let Some(rows) = base_eval
        .get("night1")
        .and_then(|x| x.get("rows"))
        .and_then(|x| x.as_array())
    {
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
            let cap = args.max_seq_len.min(1280);
            if full_ids.len() > cap {
                full_ids.truncate(cap);
            }
            if full_ids.len() > p_ids.len() + 8 {
                canaries.push((full_ids, p_ids.len()));
            }
            if canaries.len() >= args.max_canaries {
                break;
            }
        }
    }
    println!(
        "[probe-loop] Selected {} dreams + {} canaries (max_seq_len={})",
        dreams.len(),
        canaries.len(),
        args.max_seq_len
    );

    // 2. Boot native CUDA engine
    std::env::remove_var("SMALLTIDE_OVERLAY");
    let sf_path = args.model_dir.join("model-00001-of-00001.safetensors");
    let stide_path = args.model_dir.join("experts.stide");
    let host_unembed = HostUnembedBf16::load_from_safetensors(&sf_path, vocab, h)?;
    let dense_host = Inkling2DenseHost::load_from_safetensors_with_bf16(&cfg, &sf_path, true)?;

    let final_norm = dense_host.final_norm.clone();
    let output_res_query = dense_host.output_res_query.clone();
    let sconv_inv = 1.0f32 / ((cfg.sconv_kernel_size + 1) as f32).sqrt();
    let k_sc = cfg.sconv_kernel_size;

    let mut base_layers: Vec<LayerBaseHost> = Vec::new();
    for &ip in &args.probe_layers {
        let ly = &dense_host.layers[ip];
        let wo_f32 = bf16_to_f32_vec(&ly.wo.data);
        let ga_f32 = bf16_to_f32_vec(&ly.gate_attn.data);
        let a_lag0 = (0..h)
            .map(|d| (ly.attn_sconv[d * k_sc + (k_sc - 1)] + 1.0) * sconv_inv)
            .collect();
        let m_lag0 = (0..h)
            .map(|d| (ly.mlp_sconv[d * k_sc + (k_sc - 1)] + 1.0) * sconv_inv)
            .collect();
        base_layers.push(LayerBaseHost {
            ip,
            wo_bf16: ly.wo.data.clone(),
            wo_norm: l2_norm(&wo_f32),
            wo_f32,
            gate_bf16: ly.gate_attn.data.clone(),
            gate_norm: l2_norm(&ga_f32),
            router_norm: l2_norm(&ly.router_weight),
            router_f32: ly.router_weight.clone(),
            attn_sconv_lag0: a_lag0,
            mlp_sconv_lag0: m_lag0,
        });
    }

    let backend = Arc::new(CudaBackend::new_auto()?);
    smalltide_model_inkling2::engine::set_prefill_chunk(1024);
    let dense_gpu = Inkling2DenseGpu::upload(backend.clone(), dense_host)?;
    let pack = StidePackReader::open(&stide_path)?;
    let mut tide_cfg = TideConfig::default();
    tide_cfg.pinned_staging_mib = 256;
    let tide = TideExecutor::new(
        backend.clone(),
        cfg.clone(),
        tide_cfg,
        2560,
        512,
        10 * 1024 * 1024 * 1024usize,
        Some(pack),
    )?;
    let mut engine = Inkling2Engine::new(
        cfg.clone(),
        dense_gpu,
        tide,
        (args.max_seq_len + 64).max(2048),
        None,
        false,
    )?;
    engine.preallocate_rows_buffers()?;
    engine.tide.allocate_pools()?;
    engine.prefill_min_share = 0.0;
    let ops = engine.tide.scheduler.plan_pre_prefill(None);
    engine.tide.execute_transfers(&ops, true, false)?;
    backend.sync_stream(engine.tide.copy_stream)?;
    println!(
        "[probe-loop] Engine ready in {:.1}s",
        t_total.elapsed().as_secs_f64()
    );

    // Logical layers to capture: for each ip in probe_layers, all 3 passes!
    // Slot order: layer_idx * 3 + pass
    let mut capture_ils: Vec<usize> = Vec::new();
    for &ip in &args.probe_layers {
        for pass in 0..3 {
            let il = cfg.loop_start_layer + pass * core_len + (ip - cfg.loop_start_layer);
            capture_ils.push(il);
        }
    }
    let n_pl = args.probe_layers.len();
    let n_targets = n_pl * 3; // [wo, gate, router] per probed physical layer

    let target_dims = |ti: usize| -> (usize, TargetRole, usize, usize, String) {
        let pl_i = ti / 3;
        let ip = args.probe_layers[pl_i];
        match ti % 3 {
            0 => (ip, TargetRole::WoUd, h, q_dim, format!("model.llm.layers.{ip}.attn.wo_ud.weight")),
            1 => (ip, TargetRole::GateAttn, q_dim, h, format!("model.llm.layers.{ip}.attn.gate_attn.weight")),
            _ => (ip, TargetRole::Router, n_exp, h, format!("model.llm.layers.{ip}.mlp.gate.weight")),
        }
    };

    // 3. Phase 0: Capture Canary activations across ALL 3 passes -> build BOTH U0^(2) and Joint U0^(0,1,2)!
    let t0 = Instant::now();
    let mut rng = Rng::new(777);
    let ov_single = args.r0_single + 8;
    let ov_joint = args.r0_joint + 8;
    let mut u0_p2_sk: Vec<Vec<f32>> = (0..n_targets)
        .map(|ti| {
            let (_, _, _, in_f, _) = target_dims(ti);
            vec![0.0f32; in_f * ov_single.min(in_f / 2)]
        })
        .collect();
    let mut u0_joint_sk: Vec<Vec<f32>> = (0..n_targets)
        .map(|ti| {
            let (_, _, _, in_f, _) = target_dims(ti);
            vec![0.0f32; in_f * ov_joint.min(in_f / 2)]
        })
        .collect();
    let mut can_ref_hiddens: Vec<Vec<f32>> = Vec::new();

    for (ids, p_len) in &canaries {
        let cap = engine.prefill_with_dream_tap(
            ids,
            DreamTapConfig {
                pos_start: p_len - 1,
                pos_end: ids.len() - 1,
                min_layer: 0,
                logical_layers: capture_ils.clone(),
                capture_layers: true,
                capture_moe_tmp: false,
                moe_tmp_min_logical: 0,
                pass_patch: None,
            },
        )?;
        let rows = cap.rows;
        can_ref_hiddens.push(subsample_hidden(&cap.final_normed, rows, h, 64));

        for pass in 0..3 {
            let g_single: Vec<f32> = (0..rows * ov_single).map(|_| rng.next_normal()).collect();
            let g_joint: Vec<f32> = (0..rows * ov_joint).map(|_| rng.next_normal()).collect();
            for pl_i in 0..n_pl {
                let lt = &cap.layers[pl_i * 3 + pass];
                let x_wo: Vec<f32> = lt
                    .attn_raw
                    .iter()
                    .zip(lt.gate_raw.iter())
                    .map(|(&a, &g)| a / (1.0 + (-g).exp()))
                    .collect();
                for (sub, (x_ref, in_f)) in
                    [(&x_wo, q_dim), (&lt.nq, h), (&lt.moe_norm, h)].into_iter().enumerate()
                {
                    let ti = pl_i * 3 + sub;
                    let kj = u0_joint_sk[ti].len() / in_f;
                    matmul_at_b_add(&mut u0_joint_sk[ti], x_ref, &g_joint, rows, in_f, kj);
                    if pass == 2 {
                        let ks = u0_p2_sk[ti].len() / in_f;
                        matmul_at_b_add(&mut u0_p2_sk[ti], x_ref, &g_single, rows, in_f, ks);
                    }
                }
            }
        }
    }

    let build_u0 = |sketches: &[Vec<f32>], r_keep_max: usize| -> Vec<(Vec<f32>, usize)> {
        (0..n_targets)
            .map(|ti| {
                let (_, _, _, in_f, _) = target_dims(ti);
                let sk = &sketches[ti];
                let k_sk = sk.len() / in_f;
                let (q_full, k_act) = qr_reduced(sk, in_f, k_sk);
                let rk = r_keep_max.min(k_act);
                let mut u0 = vec![0.0f32; in_f * rk];
                for i in 0..in_f {
                    for j in 0..rk {
                        u0[i * rk + j] = q_full[i * k_act + j];
                    }
                }
                (u0, rk)
            })
            .collect()
    };
    let u0_p2 = build_u0(&u0_p2_sk, args.r0_single);
    let u0_joint = build_u0(&u0_joint_sk, args.r0_joint);
    println!(
        "[probe-loop] Phase 0 (Canary U0^P2 r0={} + Joint U0^(0,1,2) r0={}) done in {:.1}s",
        args.r0_single,
        args.r0_joint,
        t0.elapsed().as_secs_f64()
    );

    // 4. Phase 1: Single pass over dreams -> capture ALL 3 passes + moe_tmp -> build BOTH Variant A & B adapters!
    let t1 = Instant::now();
    let mut q_sk_a: Vec<Vec<f32>> = (0..n_targets)
        .map(|ti| vec![0.0f32; target_dims(ti).3 * args.rank])
        .collect();
    let mut q_sk_b: Vec<Vec<f32>> = (0..n_targets)
        .map(|ti| vec![0.0f32; target_dims(ti).3 * args.rank])
        .collect();

    // First pass: pullback + Q_l sketches for both A (P2-only U0) and B (Joint 3-Pass U0)
    for item in dreams.iter_mut() {
        let cap = engine.prefill_with_dream_tap(
            &item.ids,
            DreamTapConfig {
                pos_start: item.p_len - 1,
                pos_end: item.ids.len() - 1,
                min_layer: 0,
                logical_layers: capture_ils.clone(),
                capture_layers: true,
                capture_moe_tmp: false,
                moe_tmp_min_logical: 0,
                pass_patch: None,
            },
        )?;
        let rows = cap.rows;
        let logits = engine.unembed_rows_softcap(&cap.final_normed, rows)?;
        let pb = compute_logps_and_pullback(
            &logits,
            &item.ids[item.p_len..],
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
            item.adv,
            softcap,
            eps_norm,
            0.5,
        );
        item.logps = pb.logps;
        item.weights = pb.weights;
        item.dh_coda = pb.dh_coda;

        for pass in 0..3 {
            let g_mat: Vec<f32> = (0..rows * args.rank).map(|_| rng.next_normal()).collect();
            for pl_i in 0..n_pl {
                let lt = &cap.layers[pl_i * 3 + pass];
                let mut x_wo = vec![0.0f32; rows * q_dim];
                let mut x_ga = vec![0.0f32; rows * h];
                let mut x_rt = vec![0.0f32; rows * h];
                for r in 0..rows {
                    let sw = item.weights[r].sqrt();
                    for d in 0..q_dim {
                        x_wo[r * q_dim + d] =
                            (lt.attn_raw[r * q_dim + d] / (1.0 + (-lt.gate_raw[r * q_dim + d]).exp()))
                                * sw;
                    }
                    for d in 0..h {
                        x_ga[r * h + d] = lt.nq[r * h + d] * sw;
                        x_rt[r * h + d] = lt.moe_norm[r * h + d] * sw;
                    }
                }
                for (sub, (xr, in_f)) in [(&x_wo, q_dim), (&x_ga, h), (&x_rt, h)].into_iter().enumerate() {
                    let ti = pl_i * 3 + sub;
                    let (ref uj, rj) = u0_joint[ti];
                    let xtj = project_nullspace(xr, uj, rows, in_f, rj);
                    matmul_at_b_add(&mut q_sk_b[ti], &xtj, &g_mat, rows, in_f, args.rank);
                    if pass == 2 {
                        let (ref us, rs) = u0_p2[ti];
                        let xts = project_nullspace(xr, us, rows, in_f, rs);
                        matmul_at_b_add(&mut q_sk_a[ti], &xts, &g_mat, rows, in_f, args.rank);
                    }
                }
            }
        }
    }

    let finalize_q = |sketches: &[Vec<f32>], u0s: &[(Vec<f32>, usize)]| -> Vec<(Vec<f32>, usize)> {
        (0..n_targets)
            .map(|ti| {
                let (_, _, _, in_f, _) = target_dims(ti);
                let (ref u0, r0) = u0s[ti];
                let sk = &sketches[ti];
                let mut sk_t = vec![0.0f32; args.rank * in_f];
                for i in 0..in_f {
                    for j in 0..args.rank {
                        sk_t[j * in_f + i] = sk[i * args.rank + j];
                    }
                }
                let sk_tn = project_nullspace(&sk_t, u0, args.rank, in_f, r0);
                let mut sk_n = vec![0.0f32; in_f * args.rank];
                for i in 0..in_f {
                    for j in 0..args.rank {
                        sk_n[i * args.rank + j] = sk_tn[j * in_f + i];
                    }
                }
                qr_reduced(&sk_n, in_f, args.rank)
            })
            .collect()
    };
    let qb_a = finalize_q(&q_sk_a, &u0_p2);
    let qb_b = finalize_q(&q_sk_b, &u0_joint);

    // Second pass: Woodbury (G, R) for BOTH Variant A (Pass 2 only) and Variant B (All 3 passes!)
    let mut g_a: Vec<Vec<f32>> = (0..n_targets).map(|ti| vec![0.0f32; qb_a[ti].1 * qb_a[ti].1]).collect();
    let mut r_a: Vec<Vec<f32>> = (0..n_targets)
        .map(|ti| vec![0.0f32; qb_a[ti].1 * target_dims(ti).2])
        .collect();
    let mut g_b: Vec<Vec<f32>> = (0..n_targets).map(|ti| vec![0.0f32; qb_b[ti].1 * qb_b[ti].1]).collect();
    let mut r_b: Vec<Vec<f32>> = (0..n_targets)
        .map(|ti| vec![0.0f32; qb_b[ti].1 * target_dims(ti).2])
        .collect();

    for item in &dreams {
        let cap = engine.prefill_with_dream_tap(
            &item.ids,
            DreamTapConfig {
                pos_start: item.p_len - 1,
                pos_end: item.ids.len() - 1,
                min_layer: 0,
                logical_layers: capture_ils.clone(),
                capture_layers: true,
                capture_moe_tmp: true,
                moe_tmp_min_logical: 0,
                pass_patch: None,
            },
        )?;
        let rows = cap.rows;
        for pass in 0..3 {
            for pl_i in 0..n_pl {
                let lt = &cap.layers[pl_i * 3 + pass];
                let bl = &base_layers[pl_i];

                // wo_ud
                let mut x_wo = vec![0.0f32; rows * q_dim];
                let mut gate_sig = vec![0.0f32; rows * q_dim];
                let mut dy_wo = vec![0.0f32; rows * h];
                let mut dh_att_raw = vec![0.0f32; rows * h];
                for r in 0..rows {
                    let sw = item.weights[r].sqrt();
                    for d in 0..q_dim {
                        let g = 1.0 / (1.0 + (-lt.gate_raw[r * q_dim + d]).exp());
                        gate_sig[r * q_dim + d] = g;
                        x_wo[r * q_dim + d] = lt.attn_raw[r * q_dim + d] * g * sw;
                    }
                    for d in 0..h {
                        let v = item.dh_coda[r * h + d] * bl.attn_sconv_lag0[d];
                        dh_att_raw[r * h + d] = v;
                        dy_wo[r * h + d] = v * sw;
                    }
                }
                {
                    let ti = pl_i * 3;
                    let (ref qb, kb) = qb_b[ti];
                    let zb = matmul_rm(&x_wo, qb, rows, q_dim, kb);
                    matmul_at_b_add(&mut g_b[ti], &zb, &zb, rows, kb, kb);
                    matmul_at_b_add(&mut r_b[ti], &zb, &dy_wo, rows, kb, h);
                    if pass == 2 {
                        let (ref qa, ka) = qb_a[ti];
                        let za = matmul_rm(&x_wo, qa, rows, q_dim, ka);
                        matmul_at_b_add(&mut g_a[ti], &za, &za, rows, ka, ka);
                        matmul_at_b_add(&mut r_a[ti], &za, &dy_wo, rows, ka, h);
                    }
                }

                // gate_attn
                let g_attn_out = matmul_rm(&dh_att_raw, &bl.wo_f32, rows, h, q_dim);
                let mut x_ga = vec![0.0f32; rows * h];
                let mut dy_ga = vec![0.0f32; rows * q_dim];
                for r in 0..rows {
                    let sw = item.weights[r].sqrt();
                    for d in 0..h {
                        x_ga[r * h + d] = lt.nq[r * h + d] * sw;
                    }
                    for d in 0..q_dim {
                        let g = gate_sig[r * q_dim + d];
                        dy_ga[r * q_dim + d] =
                            g_attn_out[r * q_dim + d] * lt.attn_raw[r * q_dim + d] * g * (1.0 - g) * sw;
                    }
                }
                {
                    let ti = pl_i * 3 + 1;
                    let (ref qb, kb) = qb_b[ti];
                    let zb = matmul_rm(&x_ga, qb, rows, h, kb);
                    matmul_at_b_add(&mut g_b[ti], &zb, &zb, rows, kb, kb);
                    matmul_at_b_add(&mut r_b[ti], &zb, &dy_ga, rows, kb, q_dim);
                    if pass == 2 {
                        let (ref qa, ka) = qb_a[ti];
                        let za = matmul_rm(&x_ga, qa, rows, h, ka);
                        matmul_at_b_add(&mut g_a[ti], &za, &za, rows, ka, ka);
                        matmul_at_b_add(&mut r_a[ti], &za, &dy_ga, rows, ka, q_dim);
                    }
                }

                // router
                let mut x_rt = vec![0.0f32; rows * h];
                let mut dy_rt = vec![0.0f32; rows * n_exp];
                for r in 0..rows {
                    let sw = item.weights[r].sqrt();
                    for d in 0..h {
                        x_rt[r * h + d] = lt.moe_norm[r * h + d] * sw;
                    }
                    let mut aligns = [0.0f32; 8];
                    let mut ws = [0.0f32; 8];
                    let mut w_sum = 0.0f32;
                    for k in 0..8 {
                        let wk = lt.route_w[r * 8 + k];
                        ws[k] = wk;
                        w_sum += wk;
                        if wk.abs() < 1e-8 {
                            continue;
                        }
                        let inv_w = 1.0 / wk;
                        let off = (r * 8 + k) * h;
                        let mut dot = 0.0f64;
                        for d in 0..h {
                            dot += ((lt.moe_tmp[off + d] * inv_w) as f64)
                                * ((item.dh_coda[r * h + d] * bl.mlp_sconv_lag0[d]) as f64);
                        }
                        aligns[k] = dot as f32;
                    }
                    let inv_ws = 1.0 / w_sum.max(1e-8);
                    let mean_a: f32 = (0..8).map(|k| (ws[k] * inv_ws) * aligns[k]).sum();
                    for k in 0..8 {
                        let eid = (lt.route_ids[r * 8 + k] as usize).min(n_exp - 1);
                        dy_rt[r * n_exp + eid] += (ws[k] * inv_ws) * (aligns[k] - mean_a) * sw;
                    }
                }
                {
                    let ti = pl_i * 3 + 2;
                    let (ref qb, kb) = qb_b[ti];
                    let zb = matmul_rm(&x_rt, qb, rows, h, kb);
                    matmul_at_b_add(&mut g_b[ti], &zb, &zb, rows, kb, kb);
                    matmul_at_b_add(&mut r_b[ti], &zb, &dy_rt, rows, kb, n_exp);
                    if pass == 2 {
                        let (ref qa, ka) = qb_a[ti];
                        let za = matmul_rm(&x_rt, qa, rows, h, ka);
                        matmul_at_b_add(&mut g_a[ti], &za, &za, rows, ka, ka);
                        matmul_at_b_add(&mut r_a[ti], &za, &dy_rt, rows, ka, n_exp);
                    }
                }
            }
        }
    }

    let solve_adapters = |g_accs: &[Vec<f32>],
                          r_accs: &[Vec<f32>],
                          q_bases: &[(Vec<f32>, usize)]|
     -> Vec<LowRankAdapter> {
        (0..n_targets)
            .map(|ti| {
                let (ip, role, out_f, in_f, key) = target_dims(ti);
                let pl_i = ti / 3;
                let (ref q, k) = q_bases[ti];
                let mut g = g_accs[ti].clone();
                let tr: f32 = (0..k).map(|i| g[i * k + i]).sum();
                let lam = 0.25 * (tr / k.max(1) as f32).max(1e-4);
                for i in 0..k {
                    g[i * k + i] += lam;
                }
                let c_t = cholesky_solve(&g, &r_accs[ti], k, out_f);
                let mut b = vec![0.0f32; out_f * k];
                for r in 0..out_f {
                    for j in 0..k {
                        b[r * k + j] = c_t[j * out_f + r];
                    }
                }
                let mut a = vec![0.0f32; k * in_f];
                for j in 0..k {
                    for c in 0..in_f {
                        a[j * in_f + c] = q[c * k + j];
                    }
                }
                let w_norm = match role {
                    TargetRole::WoUd => base_layers[pl_i].wo_norm,
                    TargetRole::GateAttn => base_layers[pl_i].gate_norm,
                    TargetRole::Router => base_layers[pl_i].router_norm,
                    TargetRole::CtrlMlpDown
                    | TargetRole::CtrlMlpGain
                    | TargetRole::CtrlMlpForget
                    | TargetRole::Qwen4AttnOut
                    | TargetRole::Qwen4SharedDown
                    | TargetRole::Qwen4AttnValue | TargetRole::Qwen4AttnPre | TargetRole::QueryUd => unreachable!(),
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
                LowRankAdapter {
                    key,
                    layer_idx: ip,
                    role,
                    out_f,
                    in_f,
                    rank: k,
                    a,
                    b,
                }
            })
            .collect()
    };

    let adapters_a = solve_adapters(&g_a, &r_a, &qb_a);
    let adapters_b = solve_adapters(&g_b, &r_b, &qb_b);
    println!(
        "[probe-loop] Built Variant A (P2-only U0) & Variant B (3-Pass Joint U0) adapters in {:.1}s",
        t1.elapsed().as_secs_f64()
    );

    // Pre-collect dream weights/advantages
    let mut a_vec = Vec::new();
    let mut w_vec = Vec::new();
    for d in &dreams {
        for &wt in &d.weights {
            a_vec.push(d.adv);
            w_vec.push(wt);
        }
    }
    let n_drm_tok = a_vec.len().max(1);
    let n_can_tok: usize = can_ref_hiddens.iter().map(|v| v.len() / h).sum::<usize>().max(1);

    // 5. Run the 4-Way Pass-Selective Forward Probe (P0, P1, P2, All3) for Variant A vs Variant B!
    let masks: [(u8, &str); 4] = [
        (0b001, "Pass0"),
        (0b010, "Pass1"),
        (0b100, "Pass2"),
        (0b111, "All-3"),
    ];

    println!("\n==================== 4-WAY PASS-SELECTIVE LOOP PROBE (eps={}) ====================", args.eps);
    for (v_name, adapters) in [
        ("Variant A (OLD: Pass-2-only U0, r0=64)", &adapters_a),
        ("Variant B (NEW: 3-Pass Joint U0^(0,1,2), r0=128)", &adapters_b),
    ] {
        println!("\n--- {v_name} ---");
        for pl_i in 0..n_pl {
            let bl = &base_layers[pl_i];
            let p_wo = apply_lowrank_to_bf16(&bl.wo_bf16, &adapters[pl_i * 3], args.eps);
            let p_ga = apply_lowrank_to_bf16(&bl.gate_bf16, &adapters[pl_i * 3 + 1], args.eps);
            let p_rt = if args.no_router {
                bl.router_f32.clone()
            } else {
                apply_lowrank_to_f32(&bl.router_f32, &adapters[pl_i * 3 + 2], args.eps)
            };

            let mut dlp_by_mask: Vec<Vec<f32>> = Vec::with_capacity(4);
            let mut dh_by_mask: Vec<Vec<f32>> = Vec::with_capacity(4);
            let mut gains = [0.0f64; 4];
            let mut drifts = [0.0f64; 4];

            for (mi, &(mask, _label)) in masks.iter().enumerate() {
                let spec = PassPatchSpec {
                    ip: bl.ip,
                    pass_mask: mask,
                    base_wo: bl.wo_bf16.clone(),
                    patched_wo: p_wo.clone(),
                    base_gate: bl.gate_bf16.clone(),
                    patched_gate: p_ga.clone(),
                    base_router: bl.router_f32.clone(),
                    patched_router: p_rt.clone(),
                };

                let mut dlp = Vec::with_capacity(n_drm_tok);
                for item in &dreams {
                    let cap = engine.prefill_with_dream_tap(
                        &item.ids,
                        DreamTapConfig {
                            pos_start: item.p_len - 1,
                            pos_end: item.ids.len() - 1,
                            min_layer: 0,
                            logical_layers: Vec::new(),
                            capture_layers: false,
                            capture_moe_tmp: false,
                            moe_tmp_min_logical: 0,
                            pass_patch: Some(spec.clone()),
                        },
                    )?;
                    let logits = engine.unembed_rows_softcap(&cap.final_normed, cap.rows)?;
                    let lp_p = compute_logps_only(&logits, &item.ids[item.p_len..], cap.rows, vocab);
                    for (&ln, &lo) in lp_p.iter().zip(item.logps.iter()) {
                        dlp.push((ln - lo) / args.eps);
                    }
                }

                let mut dh = Vec::new();
                for (ci, (ids, p_len)) in canaries.iter().enumerate() {
                    let cap = engine.prefill_with_dream_tap(
                        ids,
                        DreamTapConfig {
                            pos_start: p_len - 1,
                            pos_end: ids.len() - 1,
                            min_layer: 0,
                            logical_layers: Vec::new(),
                            capture_layers: false,
                            capture_moe_tmp: false,
                            moe_tmp_min_logical: 0,
                            pass_patch: Some(spec.clone()),
                        },
                    )?;
                    let hs = subsample_hidden(&cap.final_normed, cap.rows, h, 64);
                    for (&hn, &ho) in hs.iter().zip(can_ref_hiddens[ci].iter()) {
                        dh.push((hn - ho) / args.eps);
                    }
                }

                gains[mi] = dlp
                    .iter()
                    .zip(w_vec.iter().zip(a_vec.iter()))
                    .map(|(&u, (&w, &a))| (u as f64) * (w as f64) * (a as f64))
                    .sum::<f64>()
                    / n_drm_tok as f64;
                drifts[mi] = dh.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / n_can_tok as f64;
                dlp_by_mask.push(dlp);
                dh_by_mask.push(dh);
            }

            // Compute inter-pass cosines & 3-pass superposition linearity error
            let c01 = cosine_f64(&dlp_by_mask[0], &dlp_by_mask[1]);
            let c12 = cosine_f64(&dlp_by_mask[1], &dlp_by_mask[2]);
            let c02 = cosine_f64(&dlp_by_mask[0], &dlp_by_mask[2]);
            let mut lin_err_sq = 0.0f64;
            let mut all_sq = 0.0f64;
            for i in 0..dh_by_mask[3].len() {
                let sum3 = (dh_by_mask[0][i] + dh_by_mask[1][i] + dh_by_mask[2][i]) as f64;
                let a3 = dh_by_mask[3][i] as f64;
                lin_err_sq += (a3 - sum3).powi(2);
                all_sq += a3 * a3;
            }
            let lin_err = if all_sq > 1e-16 {
                (lin_err_sq / all_sq).sqrt()
            } else {
                0.0
            };

            println!("  Layer L{:02}:", bl.ip);
            for (mi, &(_, label)) in masks.iter().enumerate() {
                let snr = gains[mi] / drifts[mi].sqrt().max(1e-8);
                println!(
                    "    {:5} | lin_gain={:+.6} | h_drift={:10.2} | SNR(g/sqrt_d)={:+.6}",
                    label,
                    gains[mi],
                    drifts[mi],
                    snr
                );
            }
            println!(
                "    Inter-pass cos(dlp): (P0,P1)={:+.3}, (P1,P2)={:+.3}, (P0,P2)={:+.3} | All3_nonlinearity={:.1}%",
                c01,
                c12,
                c02,
                lin_err * 100.0
            );
        }
    }

    println!(
        "\n[probe-loop] Complete in {:.1}s",
        t_total.elapsed().as_secs_f64()
    );
    Ok(())
}
