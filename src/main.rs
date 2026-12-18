mod chat_template;
mod collect;
mod compare;
mod distiller;
mod dream;
mod dream_qwen4;
mod http_client;
mod linalg;
mod overlay;
mod probe_loop;
mod pullback;
mod scheduler;
mod self_distill;
mod server_ctl;
mod store;
mod verifiers;

use collect::{run_collect, run_eval, CollectArgs, EvalArgs};
use compare::{run_compare, CompareArgs};
use distiller::{run_distill, DistillArgs};
use dream::{run_dream, DreamArgs};
use dream_qwen4::{is_qwen4_model_dir, run_dream_qwen4, run_dream_qwen4_hosted};

/// Default SmallTide endpoint probed for a dream-hosting server (`TSUKI_SERVER` overrides it).
const DEFAULT_SERVER_URL: &str = "http://127.0.0.1:8001";

fn run_dream_auto(args: &DreamArgs) -> Result<(), Box<dyn std::error::Error>> {
    let is_qwen4 = is_qwen4_model_dir(&args.model_dir);
    let run_standalone = |a: &DreamArgs| -> Result<(), Box<dyn std::error::Error>> {
        if is_qwen4 {
            run_dream_qwen4(a)
        } else {
            run_dream(a)
        }
    };
    let server_arg = args.server.as_deref().map(str::trim).unwrap_or("");
    if server_arg.eq_ignore_ascii_case("none") || server_arg.eq_ignore_ascii_case("off") {
        // No server is looked at: dream in this process and leave everything else alone.
        return run_standalone(args);
    }
    let explicit = !server_arg.is_empty() && !server_arg.eq_ignore_ascii_case("auto");
    let url = if explicit {
        server_arg.to_string()
    } else {
        std::env::var("TSUKI_SERVER")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_SERVER_URL.to_string())
    };
    // A server started with `tsuki serve` can run Qwen4 dreams on its own engine.
    if is_qwen4 {
        match probe_dream_host(&url) {
            Some(server_model) if explicit || same_path(&server_model, &args.model_dir) => {
                return dream_on_server(&url, args);
            }
            Some(server_model) => eprintln!(
                "[tsuki] {url} can host dreams but serves another model ({}); dreaming standalone.",
                server_model.display()
            ),
            None => {}
        }
    }
    // Standalone: the dream loads the model in this process. If a server holds the GPU and there is
    // no room next to it, the server makes way for the dream and is started again afterwards.
    let stopped = stop_server_for_dream(&url, args)?;
    let result = run_standalone(args);
    if let Some(srv) = stopped {
        if let Err(e) = server_ctl::restart_server(&srv, 600) {
            eprintln!("[tsuki] WARNING: {e}");
        }
    }
    result
}

/// Decides whether the model server at `url` has to stop for a standalone dream, and stops it.
fn stop_server_for_dream(
    url: &str,
    args: &DreamArgs,
) -> Result<Option<server_ctl::StoppedServer>, Box<dyn std::error::Error>> {
    let policy = args.server_policy.trim().to_ascii_lowercase();
    if policy == "keep" || !server_ctl::is_local(url) || !server_ctl::server_answers(url) {
        return Ok(None);
    }
    let Some(found) = server_ctl::find_server(url) else {
        return Ok(None);
    };
    let name = found.exe.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
    if policy != "stop" {
        // The whole model (FP8 dense + every expert) plus the dream's buffers: about 21 GiB.
        let free = {
            use smalltide_core::ComputeBackend;
            let b = smalltide_backend_cuda::CudaBackend::new(0)?;
            b.device_info()?.free_vram_bytes
        };
        let mut need = 21usize << 30;
        if args.vram_limit_mb > 0 {
            need = need.min(args.vram_limit_mb << 20);
        }
        if free >= need {
            eprintln!(
                "[tsuki] The server at {url} keeps running: {:.1} GiB of VRAM is free, enough for the dream next to it.",
                free as f64 / 1073741824.0
            );
            return Ok(None);
        }
        eprintln!(
            "[tsuki] Only {:.1} GiB of VRAM is free next to the server at {url}: the dream needs the GPU to itself.",
            free as f64 / 1073741824.0
        );
        if !name.contains("smalltide") {
            eprintln!(
                "[tsuki] The process serving there ({name}, pid {}) is not SmallTide, so it is left running. \
                 Pass --stop-server to stop it for the dream and start it again afterwards, or stop it yourself.",
                found.pid
            );
            return Ok(None);
        }
    }
    Ok(server_ctl::stop_server(url)?)
}

fn same_path(a: &std::path::Path, b: &std::path::Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(x), Ok(y)) => x == y,
        _ => a == b,
    }
}

fn host_job_url(base_url: &str) -> String {
    let b = base_url.trim().trim_end_matches('/');
    let b = b.strip_suffix("/v1").unwrap_or(b);
    format!("{b}/v1/host/job")
}

/// Asks the server at `base_url` whether it can run a dream on its own engine (`tsuki serve`).
/// Returns the model directory it serves, or `None` if there is no such server.
fn probe_dream_host(base_url: &str) -> Option<PathBuf> {
    let resp = http_client::http_get(&host_job_url(base_url), None, 3).ok()?;
    if resp.status != 200 {
        return None;
    }
    let v: serde_json::Value = serde_json::from_slice(&resp.body).ok()?;
    if v.get("host_job").and_then(|x| x.as_bool()) != Some(true) {
        return None;
    }
    Some(PathBuf::from(v.get("model_dir").and_then(|x| x.as_str()).unwrap_or("")))
}

/// Runs the dream inside the server at `base_url` (started with `tsuki serve`), on the engine that
/// is already serving, and waits for it. Files are read and written by the server process, so every
/// path is made absolute first.
fn dream_on_server(base_url: &str, args: &DreamArgs) -> Result<(), Box<dyn std::error::Error>> {
    if probe_dream_host(base_url).is_none() {
        return Err(format!(
            "{base_url} cannot host a dream: start the server with `tsuki serve <same arguments as smalltide-cli serve>` (or pass `--server none` to dream standalone with a second copy of the model)"
        )
        .into());
    }
    let cwd = std::env::current_dir()?;
    let abs = |p: &mut PathBuf| {
        if !p.as_os_str().is_empty() && p.is_relative() {
            *p = cwd.join(&*p);
        }
    };
    let mut a = args.clone();
    a.server = None;
    abs(&mut a.model_dir);
    abs(&mut a.rollouts_jsonl);
    abs(&mut a.base_eval_json);
    abs(&mut a.night1_tasks_jsonl);
    abs(&mut a.out_overlay);
    for p in [&mut a.opsd_tasks_jsonl, &mut a.replay_opsd_jsonl, &mut a.init_overlay] {
        if let Some(p) = p.as_mut() {
            abs(p);
        }
    }
    eprintln!(
        "[tsuki] Dreaming on the live server at {base_url} (its weights, expert pool and pager; no second model copy)."
    );
    eprintln!("[tsuki] Progress is printed in the server's log. The server queues chat requests until the dream ends.");
    let body = serde_json::json!({ "tsuki_dream": a });
    let resp = http_client::http_post_json(
        &host_job_url(base_url),
        body.to_string().as_bytes(),
        None,
        7 * 24 * 3600,
    )?;
    let v: serde_json::Value = serde_json::from_slice(&resp.body)
        .map_err(|e| format!("bad reply from {base_url} (HTTP {}): {e}", resp.status))?;
    if v.get("ok").and_then(|x| x.as_bool()) != Some(true) {
        return Err(format!(
            "dream on server failed: {}",
            v.get("error").and_then(|x| x.as_str()).unwrap_or("unknown error")
        )
        .into());
    }
    let s = &v["summary"];
    let f = |k: &str| s.get(k).and_then(|x| x.as_f64()).unwrap_or(0.0);
    eprintln!(
        "[tsuki] Dream on server COMPLETE in {:.1}s | extra VRAM +{:.1} MiB | tau={:.3} | live_gain={:+.5} | live_KL={:.6}",
        f("elapsed_secs"),
        f("extra_vram_mib"),
        f("best_tau"),
        f("live_audit_gain"),
        f("live_audit_kl_full")
    );
    if let Some(h) = s.get("hosted") {
        eprintln!("[tsuki] hosted: {h}");
    }
    eprintln!("[tsuki] Overlay: {}", a.out_overlay.display());
    Ok(())
}

/// Host-job handler installed by `tsuki serve`: runs a dream on the live serving engine.
fn hosted_dream_job(
    engine: &mut smalltide_model_qwen4::engine::Qwen4Engine<smalltide_backend_cuda::CudaBackend>,
    body: &str,
) -> String {
    let fail = |msg: String| serde_json::json!({ "ok": false, "error": msg }).to_string();
    let v: serde_json::Value = match serde_json::from_str(body) {
        Ok(v) => v,
        Err(e) => return fail(format!("invalid json: {e}")),
    };
    let Some(da) = v.get("tsuki_dream") else {
        return fail("expected {\"tsuki_dream\": <dream args>}".to_string());
    };
    let mut args: DreamArgs = match serde_json::from_value(da.clone()) {
        Ok(a) => a,
        Err(e) => return fail(format!("dream args do not match this tsuki version: {e}")),
    };
    match run_dream_qwen4_hosted(&mut args, engine) {
        Ok(summary) => serde_json::json!({ "ok": true, "summary": summary }).to_string(),
        Err(e) => {
            eprintln!("[tsuki] hosted dream failed: {e}");
            fail(format!("{e}"))
        }
    }
}

/// `tsuki serve <args>`: the SmallTide Qwen4 server (same arguments and `.env` handling as
/// `smalltide-cli serve`) with Tsuki's dream available on the live engine.
fn cmd_serve(raw: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    if raw.iter().any(|a| a == "-h" || a == "--help") {
        eprintln!(
            "tsuki serve — SmallTide Qwen4 server + in-process dreaming\n\n\
             Takes exactly the arguments of `smalltide-cli serve` (e.g. `tsuki serve .env.qwen4`).\n\
             `tsuki dream` / `tsuki sleep` then run on this server's own engine: the dense weights, the\n\
             MoE expert pool and the RAM/NVMe pager are shared, so a dream adds only its statistics\n\
             (~0.25 GiB) instead of a second copy of the model. Chat requests queue while a dream runs."
        );
        return Ok(());
    }
    let mut argv = vec!["tsuki".to_string(), "serve".to_string()];
    argv.extend(raw.iter().cloned());
    smalltide_cli::serve_qwen4_hosted(argv, Box::new(hosted_dream_job));
    Ok(())
}
use probe_loop::{run_probe_loop, ProbeLoopArgs};
use scheduler::{
    hot_reload_server_overlay, install_windows_schedule, is_idle_enough,
    uninstall_windows_schedule, waking_idle_minutes, ScheduleInstallArgs,
};
use self_distill::{
    archive_distilled, print_skills_status, run_consolidate_skills, update_replay_pool,
    SelfDistillConfig, DISTILLED_ARCHIVE_KEEP_DAYS,
};
use std::path::PathBuf;
use store::{
    current_active_overlay, print_store_status, promote_candidate, rollback_overlay, GateConfig,
};

fn usage() {
    eprintln!(
        "tsuki — Pure-Rust Backprop-Free Dreaming RL & Self-Distillation Engine (Zero Python)\n\n\
         Subcommands:\n  \
           tsuki distill  [OPTIONS]  Link tool outcomes & self-distill skills/hindsight from waking_logs\n  \
           tsuki skills   [CMD]      show | consolidate (merge duplicates + update Quick Dream prompt)\n  \
           tsuki collect  [OPTIONS]  Collect & RLVR-score G rollouts/task from SmallTide/OpenAI\n  \
           tsuki eval     [OPTIONS]  Deterministic temp=0 evaluation (+ Canary anchor export)\n  \
           tsuki dream    [OPTIONS]  Full-48L Method-B VJP + Woodbury (RLVR, OPSD, or Hybrid)\n  \
           tsuki serve    [ARGS]     SmallTide Qwen4 server that also hosts dreams on its live engine\n  \
           tsuki sleep    [OPTIONS]  Full overnight cycle: idle-check -> distill -> dream -> gate -> promote\n  \
           tsuki promote  <OVERLAY>  Run Eval Gate, archive version, write morning report & promote\n  \
           tsuki rollback            Atomically roll back overlays/current to previous version\n  \
           tsuki status              Show active overlay, history, skills count & waking idle time\n  \
           tsuki schedule [CMD]      install | uninstall | status (Windows nightly Task Scheduler)\n  \
           tsuki compare  --a A --b B  Paired bootstrap of two `collect` files (B - A)\n\n\
         Run `tsuki <subcommand> --help` for subcommand-specific options."
    );
}

fn next_arg(raw: &[String], i: &mut usize, flag: &str) -> String {
    *i += 1;
    raw.get(*i).cloned().unwrap_or_else(|| {
        eprintln!("Missing value for {flag}");
        std::process::exit(1);
    })
}

fn cmd_distill(raw: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut args = DistillArgs::default();
    let mut i = 0;
    while i < raw.len() {
        let k = raw[i].as_str();
        match k {
            "-h" | "--help" => {
                eprintln!(
                    "tsuki distill — Stream waking_logs newest-first, link tool outcomes & self-distill skills\n\n\
                     Options:\n  \
                       --log-dir <DIR>         Waking logs directory (default: data/waking_logs)\n  \
                       --out <JSONL>           Output tasks JSONL (default: tasks/distilled_waking.jsonl)\n  \
                       --user <ID>             Filter to user folder (repeatable)\n  \
                       --max-tasks <N>         Max distilled episodes (default: 96)\n  \
                       --max-chars <N>         Max trimmed prompt chars (default: 4000)\n  \
                       --max-tools <N>         Prune tool schemas to N relevant tools (default: 8)\n  \
                       --no-successes          Skip verified clean-success tool episodes\n  \
                       --no-expected-tool      Do not infer expected_tool from recoveries/successes\n  \
                       --self-distill          Use local model to distill skills + hindsight notes\n  \
                       --base-url <URL>        Model server URL for --self-distill (default: http://127.0.0.1:8001)\n  \
                       --model <NAME>          Model name for --self-distill (default: inkling-2-mini)\n  \
                       --api-key <KEY>         Optional Bearer API key\n  \
                       --skills-dir <DIR>      Output skills directory (default: skills)\n  \
                       --concurrency <N>       Parallel self-distill threads (default: 2)\n  \
                       --drop-low-value        Drop episodes marked worth_keeping=false (default: keep them at half weight)"
                );
                return Ok(());
            }
            "--log-dir" => args.waking_log_dir = PathBuf::from(next_arg(raw, &mut i, k)),
            "--out" => args.out_jsonl = PathBuf::from(next_arg(raw, &mut i, k)),
            "--user" => args.users.push(next_arg(raw, &mut i, k)),
            "--max-tasks" => args.max_tasks = next_arg(raw, &mut i, k).parse()?,
            "--max-chars" => args.max_chars = next_arg(raw, &mut i, k).parse()?,
            "--max-tools" => args.max_tools = next_arg(raw, &mut i, k).parse()?,
            "--no-successes" => args.include_successes = false,
            "--no-expected-tool" => args.infer_expected_tool = false,
            "--self-distill" => args.self_distill = true,
            "--base-url" => {
                args.self_distill_cfg.base_url = next_arg(raw, &mut i, k);
                args.self_distill = true;
            }
            "--model" => args.self_distill_cfg.model = next_arg(raw, &mut i, k),
            "--api-key" => args.self_distill_cfg.api_key = Some(next_arg(raw, &mut i, k)),
            "--skills-dir" => args.self_distill_cfg.skills_dir = PathBuf::from(next_arg(raw, &mut i, k)),
            "--concurrency" => args.self_distill_cfg.concurrency = next_arg(raw, &mut i, k).parse()?,
            "--keep-all" => args.self_distill_cfg.drop_low_value = false,
            "--drop-low-value" => args.self_distill_cfg.drop_low_value = true,
            other => return Err(format!("Unknown distill option: {other}").into()),
        }
        i += 1;
    }
    run_distill(&args)?;
    Ok(())
}

fn cmd_collect(raw: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut args = CollectArgs::default();
    let mut custom_tasks = Vec::new();
    let mut i = 0;
    while i < raw.len() {
        let k = raw[i].as_str();
        match k {
            "-h" | "--help" => {
                eprintln!(
                    "tsuki collect — Concurrent OpenAI rollout collector + pure-Rust RLVR verifiers\n\n\
                     Options:\n  \
                       --base-url <URL>        Server base URL (default: http://127.0.0.1:8001)\n  \
                       --model <NAME>          Model name (default: inkling-2-mini)\n  \
                       --api-key <KEY>         Optional Bearer API key\n  \
                       --tasks <JSONL>         Tasks JSONL file (repeatable)\n  \
                       --out <JSONL>           Output rollouts JSONL\n  \
                       --group-size, -G <N>    Rollouts per task (default: 4)\n  \
                       --concurrency <N>       Parallel worker threads (default: 2)\n  \
                       --max-tokens <N>        Max completion tokens (default: 8192)\n  \
                       --temperature <F>       Sampling temperature (default: 0.7)\n  \
                       --top-p <F>             Top-p nucleus sampling (default: 0.95)\n  \
                       --timeout <SECS>        HTTP timeout seconds (default: 240)\n  \
                       --seed <N>              Base RNG seed (default: 1000)\n  \
                       --limit <N>             Cap number of tasks (0 = all)"
                );
                return Ok(());
            }
            "--base-url" => args.base_url = next_arg(raw, &mut i, k),
            "--model" => args.model = next_arg(raw, &mut i, k),
            "--api-key" => args.api_key = Some(next_arg(raw, &mut i, k)),
            "--tasks" => custom_tasks.push(PathBuf::from(next_arg(raw, &mut i, k))),
            "--out" => args.out_jsonl = PathBuf::from(next_arg(raw, &mut i, k)),
            "--group-size" | "-G" => args.group_size = next_arg(raw, &mut i, k).parse()?,
            "--concurrency" => args.concurrency = next_arg(raw, &mut i, k).parse()?,
            "--max-tokens" => args.max_tokens = next_arg(raw, &mut i, k).parse()?,
            "--temperature" => args.temperature = next_arg(raw, &mut i, k).parse()?,
            "--top-p" => args.top_p = next_arg(raw, &mut i, k).parse()?,
            "--timeout" => args.timeout_secs = next_arg(raw, &mut i, k).parse()?,
            "--seed" => args.base_seed = next_arg(raw, &mut i, k).parse()?,
            "--limit" => args.limit = next_arg(raw, &mut i, k).parse()?,
            other => return Err(format!("Unknown collect option: {other}").into()),
        }
        i += 1;
    }
    if !custom_tasks.is_empty() {
        args.tasks_files = custom_tasks;
    }
    run_collect(&args)
}

fn cmd_eval(raw: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut args = EvalArgs::default();
    let mut i = 0;
    while i < raw.len() {
        let k = raw[i].as_str();
        match k {
            "-h" | "--help" => {
                eprintln!(
                    "tsuki eval — Deterministic (temp=0, G=1) evaluation & Canary anchor export\n\n\
                     Options:\n  \
                       --base-url <URL>        Server base URL (default: http://127.0.0.1:8001)\n  \
                       --model <NAME>          Model name (default: inkling-2-mini)\n  \
                       --api-key <KEY>         Optional Bearer API key\n  \
                       --tasks <JSONL>         Main suite JSONL\n  \
                       --gate-tasks <JSONL>    Optional blind eval_gate JSONL\n  \
                       --no-gate               Skip blind eval_gate suite\n  \
                       --out <JSON>            Save structured eval JSON\n  \
                       --concurrency <N>       Parallel worker threads (default: 2)\n  \
                       --max-tokens <N>        Max completion tokens (default: 8192)\n  \
                       --limit <N>             Cap number of tasks per suite (0 = all)"
                );
                return Ok(());
            }
            "--base-url" => args.base_url = next_arg(raw, &mut i, k),
            "--model" => args.model = next_arg(raw, &mut i, k),
            "--api-key" => args.api_key = Some(next_arg(raw, &mut i, k)),
            "--tasks" => args.tasks_jsonl = PathBuf::from(next_arg(raw, &mut i, k)),
            "--gate-tasks" => args.gate_jsonl = Some(PathBuf::from(next_arg(raw, &mut i, k))),
            "--no-gate" => args.gate_jsonl = None,
            "--out" => args.out_json = Some(PathBuf::from(next_arg(raw, &mut i, k))),
            "--concurrency" => args.concurrency = next_arg(raw, &mut i, k).parse()?,
            "--max-tokens" => args.max_tokens = next_arg(raw, &mut i, k).parse()?,
            "--timeout" => args.timeout_secs = next_arg(raw, &mut i, k).parse()?,
            "--limit" => args.limit = next_arg(raw, &mut i, k).parse()?,
            other => return Err(format!("Unknown eval option: {other}").into()),
        }
        i += 1;
    }
    run_eval(&args)
}

fn default_dream_args() -> DreamArgs {
    DreamArgs {
        model_dir: PathBuf::from("../smalltide/models/Inkling-2-Mini-Unbound-noloop-v2-cand"),
        rollouts_jsonl: PathBuf::from("../smalltide/experiments/ns_roll/night1_rollouts_g8.jsonl"),
        opsd_tasks_jsonl: None,
        replay_opsd_jsonl: None,
        hybrid_rlvr: false,
        opsd_weight: 1.0,
        base_eval_json: PathBuf::from("../smalltide/experiments/ns_roll/base_inkling_eval.json"),
        night1_tasks_jsonl: PathBuf::from("tasks/night1_hard_coding_tool.jsonl"),
        out_overlay: PathBuf::from("overlays/tsuki_rust_full48_night1/overlay.safetensors"),
        init_overlay: None,
        canary_ref_base: false,
        max_base_can_kl: 0.0,
        protect_soft: 0.0,
        max_live_can_kl: 0.0,
        step_scale: 0.8,
        rank: 16,
        max_stacked_rank: 128,
        r0: 64,
        r0_loop: 128,
        max_can_kl: 0.0007,
        entropy_alpha: 0.5,
        max_seq_len: 4096,
        dense_fp8: false,
        coda_only: false,
        ab_bf16_vs_f32: false,
        critic_diag: false,
        kl_floor_diag: false,
        routes: "auto".into(),
        route_ab: false,
        coda_kl_cap: 1.0,
        max_block_share: 1.0,
        kl_floor_credit: 1.0,
        placebo_scale: 0.0,
        critic_kappa: 0.0,
        relay: "all".into(),
        relay_chunk: 0,
        relay_check: 0,
        relay_check_dirs: 32,
        relay_check_layers: Vec::new(),
        nvfp4_slots: None,
        mxfp8_slots: None,
        router_targets: false,
        loop_ctrl_targets: false,
        ridge_mult: 0.0,
        attn_value_targets: false,
        attn_gate_targets: false,
        attn_query_targets: false,
        style_share: 1.0,
        fork_focus: 0,
        twin_weight: 1.0,
        focus_basis: false,
        peek: None,
        teacher_contrast: true,
        talk_check: 24,
        value_check: 0,
        expert_vram_mb: 0,
        expert_ram_mb: 0,
        vram_limit_mb: 0,
        chunk: 0,
        dense: "auto".into(),
        server: None,
        server_policy: String::new(),
    }
}

fn cmd_dream(raw: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut args = default_dream_args();
    let mut base_eval_explicit = false;
    let mut spine_first = false;
    let mut max_block_share_explicit = false;
    let mut step_scale_explicit = false;
    let mut ridge_mult_explicit = false;
    let mut max_can_kl_explicit = false;
    let mut rsi_override: Option<bool> = None;
    let mut i = 0;
    while i < raw.len() {
        let k = raw[i].as_str();
        match k {
            "--spine-first" => spine_first = true,
            "-h" | "--help" => {
                eprintln!(
                    "tsuki dream — Backprop-free RD-NS-ROLL + Fixed Method X -> SmallTide BF16 overlay\n\n\
                     Options:\n  \
                       --model-dir <DIR>       Inkling-2-Mini checkpoint dir\n  \
                       --rollouts <JSONL>      Collected rollout groups JSONL (RLVR mode)\n  \
                       --opsd-tasks <JSONL>    Self-distilled waking episodes JSONL (Hindsight OPSD mode)\n  \
                       --replay-opsd <JSONL>   Prior-night experience replay OPSD JSONL\n  \
                       --hybrid-rlvr           Combine BOTH --opsd-tasks and --rollouts in one Dream\n  \
                       --opsd-weight <F>       Relative weight for OPSD episodes (default: 1.0)\n  \
                       --base-eval <JSON>      Base eval JSON (default: broad50 canaries if present)\n  \
                       --tasks <JSONL>         Task definitions JSONL matching legacy base-eval\n  \
                       --out-overlay, --out <PATH>  Output SmallTide overlay.safetensors\n  \
                       --rank <N>              LoRA/Woodbury rank per night (default: 16)\n  \
                       --max-stacked-rank <N>  Cumulative rank cap across nights via SVD (default: 128 = <=64MB, 0=uncapped)\n  \
                       --r0 <N>                Canary Null-Space rank (default: 64)\n  \
                       --protect-soft <F>      (With --init-overlay) make changes along the earlier overlay's input\n  \
                                               directions cost F x more, by strength; nothing is fenced off (default: 0 = off)\n  \
                       --max-can-kl <F>        Hard Canary k3-KL ceiling (default: 0.0007)\n  \
                       --canary-ref-base       (With --init-overlay) canary references from the base weights, so\n  \
                                               the KL ceiling bounds the total drift from the base\n  \
                       --max-live-can-kl <F>   Also reject a step whose live-route canary KL excess exceeds F (default: 0 = off)\n  \
                       --step-scale <F>        Take this fraction of the best step found (default: 0.8; 1 = no brake)\n  \
                       --coda-only             Update only Coda L18..L23 (default: all 24 physical layers)\n  \
                       --routes <MODE>         auto|frozen|live: replay the reference Top-8 expert sets in\n  \
                                               probes + KL guard (auto = frozen unless --coda-only)\n  \
                       --route-ab              Print the live-vs-frozen routing KL curve per deep block\n  \
                       --coda-kl-cap <F>       Max fraction of the KL budget Coda may take in full-layer\n  \
                                               mode; the rest is reserved upstream (default: 0.15, 1 = off)\n  \
                       --max-block-share <F>   Max KL share any single block may take (default: 0.35, anti-collapse)\n  \
                       --spine-first           Two phases: upstream layers first, then a small Coda\n  \
                                               re-fit on top using the --coda-kl-cap share of the budget\n  \
                       --kl-floor-credit <F>   Fraction of the measured re-roll floor NOT charged to\n  \
                                               --max-can-kl when upstream layers move (default: 0)\n  \
                       --export-placebo <F>    Also write <out>.placebo.safetensors at F x the step\n  \
                       --relay <MODE>          off|upstream|all: Stage 2B targets from the Method-B relay\n  \
                                               (per-layer dh) instead of the raw Coda pullback (default: all)\n  \
                       --relay-chunk <N>       Backward (relay) chunk rows during Stage 2B (default: same as the\n  \
                                               forward chunk; 256 on Inkling-2)\n  \
                       --relay-check <N>       Finite-difference check of the relay on N trajectories, then exit\n  \
                       --router-targets        (Inkling) also update all 24 MoE routers (mlp.gate.weight, ~+18 MiB VRAM)\n  \
                       --loop-ctrl-targets     (Inkling) also update 36 Loop Core MLP controllers (controllers.mlp.*, ~+28 MiB VRAM)\n  \
                       --ridge-mult <F>        Woodbury ridge multiplier lambda = F * mean_diag(G) (default: 0.25 Inkling / 0.05 Qwen4)\n  \
                       --rsi-targets           High-volume pretrain/SFT-style RSI preset (default ON for Inkling-2-Mini; opt-in for Qwen4):\n  \
                                               router + loop-ctrl targets, step_scale=0.45, ridge_mult=0.75, max_block_share=0.45, max_can_kl=0.0010\n  \
                       --no-rsi-targets        Disable RSI preset on Inkling-2-Mini (fast 48-target baseline)\n  \
                       --attn-value-targets    (Qwen4, experimental, default off) also update self_attn.v_proj of\n  \
                                               the 10 QSA layers: v_proj is solved first, o_proj on the residual\n  \
                       --value-check <N>       With --attn-value-targets: numeric check of the v_proj update on N\n  \
                                               trajectories (cosine to the local gradient + finite differences), then exit\n  \
                       --expert-vram-mb <N>    (Qwen4) cap the VRAM-resident expert pool to N MiB; the rest streams\n  \
                                               from RAM / NVMe (default: 0 = auto-fit). Emulates a small-VRAM GPU\n  \
                       --expert-ram-mb <N>     (Qwen4) Tier-1 RAM budget for paged experts in MiB (default: engine default)\n  \
                       --vram-limit-mb <N>     (Qwen4 standalone) keep the dream process within N MiB of VRAM: the expert\n  \
                                               pool is sized to fit, the rest streams from RAM / NVMe (default: free VRAM)\n  \
                       --chunk <N>             (Qwen4 standalone) rows per chunk (default: 1024). Larger = fewer expert\n  \
                                               fetches per token on small GPUs, about +0.2 GiB VRAM per 256 rows\n  \
                       --dense <auto|fp8|bf16> (Qwen4 standalone) dense-weight precision while dreaming (default: auto =\n  \
                                               BF16 when the whole model fits in VRAM, else FP8, which is 2.2 GiB smaller)\n  \
                       --stop-server           Always stop the model server on this machine for the dream and\n  \
                                               start it again afterwards (default: only a SmallTide server, and only\n  \
                                               when the GPU cannot hold the dream next to it)\n  \
                       --keep-server           Never stop the model server\n  \
                       --server <URL|auto|none> (Qwen4) Dream on a running `tsuki serve` server's own engine\n  \
                                               (shared weights + expert pool + pager, ~0.25 GiB extra). auto (default):\n  \
                                               use TSUKI_SERVER or http://127.0.0.1:8001 if it serves this model,\n  \
                                               else standalone; none: always standalone (second model copy)\n  \
                       --relay-check-dirs <K>  Random probes per layer for the check (default: 32)\n  \
                       --relay-check-layers a,b,..  Logical layers (0..47) to check\n  \
                       --kl-floor-diag         Canary KL at exactly zero update, then exit\n  \
                       --entropy-alpha <F>     Soft fork weight `1 + alpha*H_t` (default: 0.5)\n  \
                       --max-seq-len <N>       Max tokens per trajectory (default: 4096)\n  \
                       --nvfp4-slots <N>       Override NVFP4 VRAM expert slots\n  \
                       --mxfp8-slots <N>       Override MXFP8 VRAM expert slots"
                );
                return Ok(());
            }
            "--model-dir" => args.model_dir = PathBuf::from(next_arg(raw, &mut i, k)),
            "--rollouts" => args.rollouts_jsonl = PathBuf::from(next_arg(raw, &mut i, k)),
            "--opsd-tasks" => args.opsd_tasks_jsonl = Some(PathBuf::from(next_arg(raw, &mut i, k))),
            "--replay-opsd" => args.replay_opsd_jsonl = Some(PathBuf::from(next_arg(raw, &mut i, k))),
            "--hybrid-rlvr" => args.hybrid_rlvr = true,
            "--opsd-weight" => args.opsd_weight = next_arg(raw, &mut i, k).parse()?,
            "--base-eval" => {
                args.base_eval_json = PathBuf::from(next_arg(raw, &mut i, k));
                base_eval_explicit = true;
            }
            "--tasks" => args.night1_tasks_jsonl = PathBuf::from(next_arg(raw, &mut i, k)),
            "--out-overlay" | "--out" => args.out_overlay = PathBuf::from(next_arg(raw, &mut i, k)),
            "--init-overlay" => args.init_overlay = Some(PathBuf::from(next_arg(raw, &mut i, k))),
            "--canary-ref-base" => args.canary_ref_base = true,
            "--protect-soft" => args.protect_soft = next_arg(raw, &mut i, k).parse()?,
            "--max-base-can-kl" => args.max_base_can_kl = next_arg(raw, &mut i, k).parse()?,
            "--max-live-can-kl" => args.max_live_can_kl = next_arg(raw, &mut i, k).parse()?,
            "--step-scale" => {
                args.step_scale = next_arg(raw, &mut i, k).parse()?;
                step_scale_explicit = true;
            }
            "--ridge-mult" => {
                args.ridge_mult = next_arg(raw, &mut i, k).parse()?;
                ridge_mult_explicit = true;
            }
            "--rank" => args.rank = next_arg(raw, &mut i, k).parse()?,
            "--max-stacked-rank" => args.max_stacked_rank = next_arg(raw, &mut i, k).parse()?,
            "--r0" => args.r0 = next_arg(raw, &mut i, k).parse()?,
            "--r0-loop" => args.r0_loop = next_arg(raw, &mut i, k).parse()?,
            "--coda-only" => args.coda_only = true,
            "--ab-bf16-vs-f32" => args.ab_bf16_vs_f32 = true,
            "--critic-diag" => args.critic_diag = true,
            "--kl-floor-diag" => args.kl_floor_diag = true,
            "--routes" => args.routes = next_arg(raw, &mut i, k),
            "--route-ab" => args.route_ab = true,
            "--coda-kl-cap" => args.coda_kl_cap = next_arg(raw, &mut i, k).parse()?,
            "--max-block-share" => {
                args.max_block_share = next_arg(raw, &mut i, k).parse()?;
                max_block_share_explicit = true;
            }
            "--kl-floor-credit" => args.kl_floor_credit = next_arg(raw, &mut i, k).parse()?,
            "--export-placebo" => args.placebo_scale = next_arg(raw, &mut i, k).parse()?,
            "--critic-kappa" => args.critic_kappa = next_arg(raw, &mut i, k).parse()?,
            "--relay" => args.relay = next_arg(raw, &mut i, k),
            "--relay-chunk" => args.relay_chunk = next_arg(raw, &mut i, k).parse()?,
            "--router-targets" => args.router_targets = true,
            "--loop-ctrl-targets" => args.loop_ctrl_targets = true,
            "--rsi-targets" => rsi_override = Some(true),
            "--no-rsi-targets" => rsi_override = Some(false),
            "--attn-value-targets" => args.attn_value_targets = true,
            "--attn-gate-targets" => args.attn_gate_targets = true,
            "--attn-query-targets" => args.attn_query_targets = true,
            "--style-share" => args.style_share = next_arg(raw, &mut i, k).parse()?,
            "--peek" => args.peek = Some(PathBuf::from(next_arg(raw, &mut i, k))),
            "--twin-weight" => args.twin_weight = next_arg(raw, &mut i, k).parse()?,
            "--focus-basis" => args.focus_basis = true,
            "--fork-focus" => args.fork_focus = next_arg(raw, &mut i, k).parse()?,
            "--no-teacher-contrast" => args.teacher_contrast = false,
            "--talk-check" => args.talk_check = next_arg(raw, &mut i, k).parse()?,
            "--value-check" => args.value_check = next_arg(raw, &mut i, k).parse()?,
            "--expert-vram-mb" => args.expert_vram_mb = next_arg(raw, &mut i, k).parse()?,
            "--expert-ram-mb" => args.expert_ram_mb = next_arg(raw, &mut i, k).parse()?,
            "--vram-limit-mb" => args.vram_limit_mb = next_arg(raw, &mut i, k).parse()?,
            "--chunk" => args.chunk = next_arg(raw, &mut i, k).parse()?,
            "--dense" => args.dense = next_arg(raw, &mut i, k),
            "--server" => args.server = Some(next_arg(raw, &mut i, k)),
            "--stop-server" => args.server_policy = "stop".into(),
            "--keep-server" => args.server_policy = "keep".into(),
            "--relay-check" => args.relay_check = next_arg(raw, &mut i, k).parse()?,
            "--relay-check-dirs" => args.relay_check_dirs = next_arg(raw, &mut i, k).parse()?,
            "--relay-check-layers" => {
                args.relay_check_layers = next_arg(raw, &mut i, k)
                    .split(',')
                    .filter(|x| !x.trim().is_empty())
                    .map(|x| x.trim().parse::<usize>())
                    .collect::<Result<Vec<_>, _>>()?
            }
            "--max-can-kl" => {
                args.max_can_kl = next_arg(raw, &mut i, k).parse()?;
                max_can_kl_explicit = true;
            }
            "--entropy-alpha" => args.entropy_alpha = next_arg(raw, &mut i, k).parse()?,
            "--max-seq-len" => args.max_seq_len = next_arg(raw, &mut i, k).parse()?,
            "--nvfp4-slots" => args.nvfp4_slots = Some(next_arg(raw, &mut i, k).parse()?),
            "--mxfp8-slots" => args.mxfp8_slots = Some(next_arg(raw, &mut i, k).parse()?),
            other => return Err(format!("Unknown dream option: {other}").into()),
        }
        i += 1;
    }
    let is_qwen4 = dream_qwen4::is_qwen4_model_dir(&args.model_dir);
    let rsi_mode = match rsi_override {
        Some(v) => v,
        None => !is_qwen4 && !args.coda_only && !args.dense_fp8 && args.relay != "off",
    };
    if rsi_mode {
        // Pretrain/SFT-like high-volume defaults: extra targets (default ON for Inkling-2-Mini),
        // stronger ridge damping for single-prompt quirks (ridge_mult=0.75), gentler per-round step
        // (step_scale=0.45 -> ~3.2x smaller KL per round), spread KL across blocks (max_block_share=0.45),
        // and tighter per-round KL ceiling.
        if is_qwen4 {
            args.attn_value_targets = true;
        } else {
            args.router_targets = true;
            args.loop_ctrl_targets = true;
        }
        if !max_block_share_explicit {
            args.max_block_share = 0.45;
        }
        if !step_scale_explicit {
            args.step_scale = 0.45;
        }
        if !ridge_mult_explicit {
            args.ridge_mult = 0.75;
        }
        if !max_can_kl_explicit && args.max_can_kl > 0.0010 {
            args.max_can_kl = 0.0010;
        }
    }
    if !base_eval_explicit {
        if is_qwen4 {
            if let Some(p) = [
                "canaries/broad50_base_eval.json",
                "data/canaries/broad50_base_eval.json",
            ]
            .into_iter()
            .map(PathBuf::from)
            .find(|p| p.exists())
            {
                args.base_eval_json = p;
            }
        } else if let Some(p) = dream::default_inkling_canaries_path() {
            args.base_eval_json = p;
        }
    }
    if !spine_first {
        return run_dream_auto(&args);
    }
    // Spine first, hands last: (A) update only the layers upstream of Coda with the bulk of the
    // KL budget, then (B) re-linearize on top of that update and let Coda make a small final
    // adjustment with the remaining `--coda-kl-cap` share. Coda never fits the base model's
    // upstream outputs that phase A is about to change.
    if args.coda_only || args.init_overlay.is_some() {
        return Err("--spine-first cannot be combined with --coda-only or --init-overlay".into());
    }
    let hand_share = args.coda_kl_cap.clamp(0.0, 0.9);
    let total_kl = args.max_can_kl;
    let final_out = args.out_overlay.clone();
    let spine_out = final_out.with_extension("spine.safetensors");
    println!(
        "[tsuki] --spine-first: phase A (upstream of Coda) KL <= {:.6}, then phase B (Coda) KL <= {:.6}",
        total_kl * (1.0 - hand_share),
        total_kl * hand_share
    );
    let mut a = default_dream_args();
    std::mem::swap(&mut a, &mut args);
    let mut phase_a = a;
    phase_a.coda_kl_cap = 0.0;
    phase_a.max_can_kl = total_kl * (1.0 - hand_share);
    phase_a.out_overlay = spine_out.clone();
    run_dream(&phase_a)?;
    if hand_share <= 0.0 {
        std::fs::copy(&spine_out, &final_out)?;
        return Ok(());
    }
    let mut phase_b = phase_a;
    phase_b.coda_only = true;
    phase_b.coda_kl_cap = 1.0;
    phase_b.route_ab = false;
    phase_b.placebo_scale = 0.0;
    phase_b.relay = "off".into(); // phase B is Coda-only: the Coda keeps the raw pullback
    phase_b.relay_check = 0;
    phase_b.init_overlay = Some(spine_out);
    phase_b.max_can_kl = total_kl * hand_share;
    phase_b.out_overlay = final_out;
    run_dream(&phase_b)
}

fn cmd_sleep(raw: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut distill_args = DistillArgs::default();
    let mut collect_args = CollectArgs::default();
    let mut dream_args = default_dream_args();
    // Flagship default for nightly `tsuki sleep`: Qwen4-35B-A3B-NVFP4 (auto-detects Inkling-2-Mini if --model-dir overrides!)
    let qwen4_default = {
        let cand = PathBuf::from("../smalltide/models/Qwen4-35B-A3B-NVFP4");
        if cand.exists() {
            cand
        } else if let Ok(home) = std::env::var("HOME") {
            let h = PathBuf::from(home).join("models/Qwen4-35B-A3B-NVFP4");
            if h.exists() { h } else { cand }
        } else {
            cand
        }
    };
    if qwen4_default.exists() {
        dream_args.model_dir = qwen4_default;
    }
    let mut seed_tasks: Vec<PathBuf> = vec![PathBuf::from("tasks/night1_hard_coding_tool.jsonl")];
    let mut use_distill = true;
    distill_args.self_distill = true;
    let mut opsd_mode = false;
    let mut hybrid_mode = false;
    let mut consolidate_skills = false;
    let mut auto_promote = false;
    let mut reload_server = true;
    let mut idle_mins = 0.0f64;
    let mut dry_run = false;
    let mut model_explicit = false;
    let mut out_overlay_explicit = false;
    let mut max_can_kl_explicit = false;
    let mut step_scale_explicit = false;
    let mut ridge_mult_explicit = false;
    let mut rsi_override: Option<bool> = None;
    let mut base_eval_explicit = false;
    let mut overlays_root_override: Option<PathBuf> = None;
    let replay_path = PathBuf::from("data/replay_opsd.jsonl");

    let mut i = 0;
    while i < raw.len() {
        let k = raw[i].as_str();
        match k {
            "-h" | "--help" => {
                eprintln!(
                    "tsuki sleep — Pure-Rust End-to-End Overnight Cycle (idle-check -> self-distill -> dream -> gate -> promote)\n\n\
                     Options:\n  \
                       --base-url <URL>        Live inference server URL (default: http://127.0.0.1:8001)\n  \
                       --model <NAME>          Served model name for self-distill/collect (auto from --model-dir)\n  \
                       --model-dir <DIR>       Model checkpoint dir (default: Qwen4-35B-A3B-NVFP4; auto-detects Inkling/Qwen4)\n  \
                       --log-dir <DIR>         Waking logs dir (default: data/waking_logs)\n  \
                       --max-dreams <N>        Max distilled waking episodes (default: 96)\n  \
                       --max-can-kl <F>        Hard Canary KL budget (default: 0.0010; 0.0015 with Inkling --no-rsi-targets)\n  \
                       --base-eval <JSON>      Canary reference JSON (default: broad50 canaries if present)\n  \
                       --step-scale <F>        Take this fraction of the best step found (default: 0.45; 0.8 with Inkling --no-rsi-targets; 1 = no brake)\n  \
                       --ridge-mult <F>        Damping of one-conversation quirks (default: 0.75; 0 = engine default)\n  \
                       --canary-ref-base       (With active overlay) canary references from the base weights\n  \
                       --max-live-can-kl <F>   Reject a step whose live-route canary KL excess exceeds F (default: 0 = off)\n  \
                       --seed-tasks <JSONL>    Seed RLVR tasks JSONL (repeatable)\n  \
                       --opsd                  Dream directly via Hindsight OPSD on self-distilled waking logs\n  \
                       --hybrid                Combine BOTH waking OPSD and RLVR rollouts in one Dream\n  \
                       --consolidate-skills    Run local model skill consolidation + refresh Quick Dream prompt\n  \
                       --idle-mins <N>         Abort cleanly if waking_logs had activity within N minutes (default: 0)\n  \
                       --auto-promote          Run Eval Gate, archive version, write morning report & promote\n  \
                       --no-distill            Skip waking_logs distillation (use seed tasks only)\n  \
                       --no-self-distill       Skip model self-distillation during distill\n  \
                       --skills-dir <DIR>      Output skills dir (default: skills)\n  \
                       --group-size, -G <N>    Rollouts per task (default: 4)\n  \
                       --concurrency <N>       Parallel rollout threads (default: 2)\n  \
                       --out-overlay <PATH>    Output candidate overlay.safetensors\n  \
                       --overlays-root <DIR>   Overlay store root (default: overlays for Qwen4, overlays/inkling2 for Inkling-2-Mini)\n  \
                       --dry-run               Distill only and print plan without running GPU"
                );
                return Ok(());
            }
            "--base-url" => {
                let u = next_arg(raw, &mut i, k);
                collect_args.base_url = u.clone();
                distill_args.self_distill_cfg.base_url = u;
            }
            "--model" => {
                let m = next_arg(raw, &mut i, k);
                collect_args.model = m.clone();
                distill_args.self_distill_cfg.model = m;
                model_explicit = true;
            }
            "--model-dir" => dream_args.model_dir = PathBuf::from(next_arg(raw, &mut i, k)),
            "--log-dir" => distill_args.waking_log_dir = PathBuf::from(next_arg(raw, &mut i, k)),
            "--max-dreams" => distill_args.max_tasks = next_arg(raw, &mut i, k).parse()?,
            "--max-can-kl" => {
                dream_args.max_can_kl = next_arg(raw, &mut i, k).parse()?;
                max_can_kl_explicit = true;
            }
            "--base-eval" => {
                dream_args.base_eval_json = PathBuf::from(next_arg(raw, &mut i, k));
                base_eval_explicit = true;
            }
            "--step-scale" => {
                dream_args.step_scale = next_arg(raw, &mut i, k).parse()?;
                step_scale_explicit = true;
            }
            "--ridge-mult" => {
                dream_args.ridge_mult = next_arg(raw, &mut i, k).parse()?;
                ridge_mult_explicit = true;
            }
            "--canary-ref-base" => dream_args.canary_ref_base = true,
            "--protect-soft" => dream_args.protect_soft = next_arg(raw, &mut i, k).parse()?,
            "--max-base-can-kl" => dream_args.max_base_can_kl = next_arg(raw, &mut i, k).parse()?,
            "--max-live-can-kl" => dream_args.max_live_can_kl = next_arg(raw, &mut i, k).parse()?,
            "--max-stacked-rank" => dream_args.max_stacked_rank = next_arg(raw, &mut i, k).parse()?,
            "--router-targets" => dream_args.router_targets = true,
            "--loop-ctrl-targets" => dream_args.loop_ctrl_targets = true,
            "--rsi-targets" => rsi_override = Some(true),
            "--no-rsi-targets" => rsi_override = Some(false),
            "--seed-tasks" => seed_tasks.push(PathBuf::from(next_arg(raw, &mut i, k))),
            "--opsd" => opsd_mode = true,
            "--hybrid" => {
                opsd_mode = true;
                hybrid_mode = true;
            }
            "--consolidate-skills" => consolidate_skills = true,
            "--idle-mins" => idle_mins = next_arg(raw, &mut i, k).parse()?,
            "--auto-promote" => auto_promote = true,
            "--reload-server" => reload_server = true,
            "--no-reload" => reload_server = false,
            "--no-distill" => use_distill = false,
            "--no-self-distill" => distill_args.self_distill = false,
            "--skills-dir" => distill_args.self_distill_cfg.skills_dir = PathBuf::from(next_arg(raw, &mut i, k)),
            "--group-size" | "-G" => collect_args.group_size = next_arg(raw, &mut i, k).parse()?,
            "--concurrency" => {
                let c: usize = next_arg(raw, &mut i, k).parse()?;
                collect_args.concurrency = c;
                distill_args.self_distill_cfg.concurrency = c;
            }
            "--out-overlay" => {
                dream_args.out_overlay = PathBuf::from(next_arg(raw, &mut i, k));
                out_overlay_explicit = true;
            }
            "--overlays-root" => overlays_root_override = Some(PathBuf::from(next_arg(raw, &mut i, k))),
            "--dry-run" => dry_run = true,
            other => return Err(format!("Unknown sleep option: {other}").into()),
        }
        i += 1;
    }

    // Apply identical nightly RL settings to BOTH Qwen4 and Inkling-2-Mini; Inkling-2-Mini defaults to RSI mode.
    let is_qwen4 = dream_qwen4::is_qwen4_model_dir(&dream_args.model_dir);
    let rsi_mode = match rsi_override {
        Some(v) => v,
        None => !is_qwen4 && !dream_args.coda_only && !dream_args.dense_fp8 && dream_args.relay != "off",
    };
    // Gentle nights (many conversations, each learned a little): always on Qwen4, and on
    // Inkling-2-Mini with its default targets. `tsuki dream` keeps its own, stronger Qwen4 defaults.
    let gentle = rsi_mode || is_qwen4;
    if !max_can_kl_explicit {
        dream_args.max_can_kl = if gentle { 0.0010 } else { 0.0015 };
    }
    if rsi_mode {
        if is_qwen4 {
            dream_args.attn_value_targets = true;
        } else {
            dream_args.router_targets = true;
            dream_args.loop_ctrl_targets = true;
        }
        if dream_args.max_block_share >= 0.999 {
            dream_args.max_block_share = 0.45;
        }
    }
    if gentle {
        if !step_scale_explicit {
            dream_args.step_scale = 0.45;
        }
        if !ridge_mult_explicit {
            dream_args.ridge_mult = 0.75;
        }
    }
    println!(
        "[tsuki-sleep] Strength: step-scale {} | ridge-mult {} | max-can-kl {}",
        dream_args.step_scale, dream_args.ridge_mult, dream_args.max_can_kl
    );
    dream_args.relay_chunk = if is_qwen4 { 64 } else { 0 };
    if !out_overlay_explicit {
        dream_args.out_overlay = PathBuf::from(if is_qwen4 {
            "overlays/qwen4_nightly/overlay.safetensors"
        } else {
            "overlays/inkling2_nightly/overlay.safetensors"
        });
    }
    if !model_explicit {
        let default_name = if is_qwen4 { "qwen4-35b-a3b" } else { "inkling-2-mini" };
        distill_args.self_distill_cfg.model = default_name.into();
        collect_args.model = default_name.into();
    }
    if !base_eval_explicit {
        if is_qwen4 {
            if let Some(p) = [
                "canaries/broad50_base_eval.json",
                "data/canaries/broad50_base_eval.json",
            ]
            .into_iter()
            .map(PathBuf::from)
            .find(|p| p.exists())
            {
                dream_args.base_eval_json = p;
            }
        } else if let Some(p) = dream::default_inkling_canaries_path() {
            dream_args.base_eval_json = p;
        }
    }

    // Idle guard: never compete with an active daytime user session!
    if !is_idle_enough(&distill_args.waking_log_dir, idle_mins) {
        let cur_idle = waking_idle_minutes(&distill_args.waking_log_dir).unwrap_or(0.0);
        println!(
            "[tsuki-sleep] User active (last waking log {:.1} min ago < idle threshold {:.0} min). Skipping dream safely.",
            cur_idle, idle_mins
        );
        return Ok(());
    }

    // Automatically chain onto currently promoted overlay if one exists.
    // Keep Qwen4 (`overlays/`) and Inkling-2-Mini (`overlays/inkling2/`) in separate overlay stores
    // so switching models never overwrites the other model's promoted overlay or history.
    let overlays_root = overlays_root_override.unwrap_or_else(|| {
        PathBuf::from(if is_qwen4 { "overlays" } else { "overlays/inkling2" })
    });
    let gate_cfg = GateConfig {
        overlays_root,
        skills_dir: distill_args.self_distill_cfg.skills_dir.clone(),
        ..Default::default()
    };
    if dream_args.init_overlay.is_none() {
        if let Some(cur_ov) = current_active_overlay(&gate_cfg.overlays_root) {
            println!("[tsuki-sleep] Chaining onto active overlay: {}", cur_ov.display());
            dream_args.init_overlay = Some(cur_ov);
        }
    }

    let mut task_files = Vec::new();
    if use_distill {
        let n = run_distill(&distill_args)?;
        if n > 0 {
            task_files.push(distill_args.out_jsonl.clone());
            let rep_n = update_replay_pool(&distill_args.out_jsonl, &replay_path, 32)?;
            println!("[tsuki-sleep] Updated experience replay pool ({rep_n} verified episodes)");
            if !dry_run {
                // Keep the night's episodes past tomorrow's overwrite, for at most two months.
                let (stamp, _) = store::utc_now_strings();
                let archive_dir = PathBuf::from("data/distilled_archive");
                match archive_distilled(
                    &distill_args.out_jsonl,
                    &archive_dir,
                    &stamp[..10],
                    DISTILLED_ARCHIVE_KEEP_DAYS,
                ) {
                    Ok((added, removed)) => println!(
                        "[tsuki-sleep] Archived {added} distilled episodes in {} ({removed} day files past {} days deleted)",
                        archive_dir.display(),
                        DISTILLED_ARCHIVE_KEEP_DAYS
                    ),
                    // The night goes on without the archive.
                    Err(e) => eprintln!("[tsuki-sleep] WARNING: could not archive distilled episodes: {e}"),
                }
            }
        }
        if consolidate_skills && distill_args.self_distill {
            let _ = run_consolidate_skills(&distill_args.self_distill_cfg, 12);
        }
    }
    if opsd_mode && !hybrid_mode {
        dream_args.opsd_tasks_jsonl = Some(distill_args.out_jsonl.clone());
        if replay_path.exists() {
            dream_args.replay_opsd_jsonl = Some(replay_path.clone());
        }
        if dry_run {
            println!(
                "[tsuki-sleep] dry-run complete (OPSD mode) | opsd_tasks={} | out_overlay={}",
                distill_args.out_jsonl.display(),
                dream_args.out_overlay.display()
            );
            return Ok(());
        }
        if dream_args.server.is_none() {
            // The server the night's data came from is the one that makes way for the dream.
            dream_args.server = Some(collect_args.base_url.clone());
        }
        run_dream_auto(&dream_args)?;
        if auto_promote {
            let entry = promote_candidate(&dream_args.out_overlay, None, None, None, &gate_cfg)?;
            if reload_server && (entry.verdict == "PROMOTED" || entry.verdict == "MANUAL") {
                let _ = hot_reload_server_overlay(
                    &collect_args.base_url,
                    current_active_overlay(&gate_cfg.overlays_root).as_deref(),
                );
            }
        }
        return Ok(());
    }

    task_files.extend(seed_tasks);
    collect_args.tasks_files = task_files;
    dream_args.rollouts_jsonl = collect_args.out_jsonl.clone();
    if hybrid_mode {
        dream_args.opsd_tasks_jsonl = Some(distill_args.out_jsonl.clone());
        if replay_path.exists() {
            dream_args.replay_opsd_jsonl = Some(replay_path.clone());
        }
        dream_args.hybrid_rlvr = true;
    }

    if dry_run {
        println!(
            "[tsuki-sleep] dry-run complete (hybrid={}) | task_files={:?} | G={} | out_overlay={}",
            hybrid_mode,
            collect_args.tasks_files,
            collect_args.group_size,
            dream_args.out_overlay.display()
        );
        return Ok(());
    }

    run_collect(&collect_args)?;
    if dream_args.server.is_none() {
        // The server the night's data came from is the one that makes way for the dream.
        dream_args.server = Some(collect_args.base_url.clone());
    }
    run_dream_auto(&dream_args)?;
    if auto_promote {
        let entry = promote_candidate(&dream_args.out_overlay, None, None, None, &gate_cfg)?;
        if reload_server && (entry.verdict == "PROMOTED" || entry.verdict == "MANUAL") {
            let _ = hot_reload_server_overlay(
                &collect_args.base_url,
                current_active_overlay(&gate_cfg.overlays_root).as_deref(),
            );
        }
    }
    Ok(())
}

fn cmd_skills(raw: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let sub = raw.first().map(|s| s.as_str()).unwrap_or("show");
    let mut cfg = SelfDistillConfig::default();
    let mut max_skills = 12usize;
    let mut i = if raw.is_empty() || raw[0].starts_with('-') { 0 } else { 1 };
    while i < raw.len() {
        let k = raw[i].as_str();
        match k {
            "-h" | "--help" => {
                eprintln!(
                    "tsuki skills — Manage self-distilled skills & Quick Dream prompt sheet\n\n\
                     Subcommands:\n  \
                       tsuki skills show         [--skills-dir <DIR>]\n  \
                       tsuki skills consolidate  [--base-url <URL>] [--max-skills <N>] [--skills-dir <DIR>]"
                );
                return Ok(());
            }
            "--skills-dir" => cfg.skills_dir = PathBuf::from(next_arg(raw, &mut i, k)),
            "--base-url" => cfg.base_url = next_arg(raw, &mut i, k),
            "--model" => cfg.model = next_arg(raw, &mut i, k),
            "--api-key" => cfg.api_key = Some(next_arg(raw, &mut i, k)),
            "--max-skills" => max_skills = next_arg(raw, &mut i, k).parse()?,
            other => return Err(format!("Unknown skills option: {other}").into()),
        }
        i += 1;
    }
    match sub {
        "consolidate" => {
            run_consolidate_skills(&cfg, max_skills)?;
        }
        _ => {
            print_skills_status(&cfg.skills_dir)?;
        }
    }
    Ok(())
}

fn cmd_promote(raw: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    if raw.is_empty() || raw[0] == "-h" || raw[0] == "--help" {
        eprintln!(
            "tsuki promote <OVERLAY.safetensors> [OPTIONS]\n\n\
             Options:\n  \
               --summary <JSON>          Dream summary JSON (auto-discovered beside overlay if omitted)\n  \
               --base-eval-jsonl <FILE>  Baseline held-out `collect` JSONL for regression gate\n  \
               --cand-eval-jsonl <FILE>  Candidate held-out `collect` JSONL for regression gate\n  \
               --max-regression <F>      Max tolerated held-out drop (default: 0.005)\n  \
               --force                   Promote even if Eval Gate fails\n  \
               --note <TEXT>             Optional note saved in manifest & morning report"
        );
        return Ok(());
    }
    let overlay_path = PathBuf::from(&raw[0]);
    let mut cfg = GateConfig::default();
    let mut summary: Option<PathBuf> = None;
    let mut base_eval: Option<PathBuf> = None;
    let mut cand_eval: Option<PathBuf> = None;
    let mut base_url = "http://127.0.0.1:8001".to_string();
    let mut reload_server = true;
    let mut i = 1;
    while i < raw.len() {
        let k = raw[i].as_str();
        match k {
            "--summary" => summary = Some(PathBuf::from(next_arg(raw, &mut i, k))),
            "--base-eval-jsonl" => base_eval = Some(PathBuf::from(next_arg(raw, &mut i, k))),
            "--cand-eval-jsonl" => cand_eval = Some(PathBuf::from(next_arg(raw, &mut i, k))),
            "--max-regression" => cfg.max_regression = next_arg(raw, &mut i, k).parse()?,
            "--force" => cfg.force = true,
            "--note" => cfg.note = next_arg(raw, &mut i, k),
            "--overlays-root" => cfg.overlays_root = PathBuf::from(next_arg(raw, &mut i, k)),
            "--base-url" => base_url = next_arg(raw, &mut i, k),
            "--no-reload" => reload_server = false,
            other => return Err(format!("Unknown promote option: {other}").into()),
        }
        i += 1;
    }
    let entry = promote_candidate(
        &overlay_path,
        summary.as_deref(),
        base_eval.as_deref(),
        cand_eval.as_deref(),
        &cfg,
    )?;
    if reload_server && (entry.verdict == "PROMOTED" || entry.verdict == "MANUAL") {
        let _ = hot_reload_server_overlay(
            &base_url,
            current_active_overlay(&cfg.overlays_root).as_deref(),
        );
    }
    Ok(())
}

fn cmd_schedule(raw: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let sub = raw.first().map(|s| s.as_str()).unwrap_or("status");
    let mut args = ScheduleInstallArgs::default();
    let mut i = if raw.is_empty() || raw[0].starts_with('-') { 0 } else { 1 };
    while i < raw.len() {
        let k = raw[i].as_str();
        match k {
            "-h" | "--help" => {
                eprintln!(
                    "tsuki schedule — Manage Windows nightly Task Scheduler & idle guard\n\n\
                     Subcommands:\n  \
                       tsuki schedule install   [--time 02:30] [--idle-mins 20] [--base-url <URL>] [--print-only]\n  \
                       tsuki schedule uninstall [--task-name TsukiNightlyDream]\n  \
                       tsuki schedule status"
                );
                return Ok(());
            }
            "--task-name" => args.task_name = next_arg(raw, &mut i, k),
            "--time" => args.time_hhmm = next_arg(raw, &mut i, k),
            "--idle-mins" => args.idle_mins = next_arg(raw, &mut i, k).parse()?,
            "--base-url" => args.base_url = next_arg(raw, &mut i, k),
            "--model" => args.model = next_arg(raw, &mut i, k),
            "--model-dir" => args.model_dir = PathBuf::from(next_arg(raw, &mut i, k)),
            "--rlvr" => args.opsd = false,
            "--print-only" => args.print_only = true,
            other => return Err(format!("Unknown schedule option: {other}").into()),
        }
        i += 1;
    }
    match sub {
        "install" => install_windows_schedule(&args),
        "uninstall" => uninstall_windows_schedule(&args.task_name),
        _ => {
            let d = DistillArgs::default();
            match waking_idle_minutes(&d.waking_log_dir) {
                Some(m) => println!("[tsuki-schedule] Waking logs idle for {:.1} min ({})", m, d.waking_log_dir.display()),
                None => println!("[tsuki-schedule] No waking logs found in {}", d.waking_log_dir.display()),
            }
            Ok(())
        }
    }
}

fn main() {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    if raw.is_empty() || raw[0] == "-h" || raw[0] == "--help" {
        usage();
        return;
    }
    let res = match raw[0].as_str() {
        "distill" => cmd_distill(&raw[1..]),
        "skills" => cmd_skills(&raw[1..]),
        "collect" => cmd_collect(&raw[1..]),
        "eval" => cmd_eval(&raw[1..]),
        "dream" => cmd_dream(&raw[1..]),
        "serve" => cmd_serve(&raw[1..]),
        "promote" => cmd_promote(&raw[1..]),
        "rollback" => {
            let mut base_url = "http://127.0.0.1:8001".to_string();
            let mut reload_server = true;
            let mut root = GateConfig::default().overlays_root;
            let mut i = 1;
            while i < raw.len() {
                match raw[i].as_str() {
                    "--base-url" => base_url = next_arg(&raw, &mut i, "--base-url"),
                    "--overlays-root" => root = PathBuf::from(next_arg(&raw, &mut i, "--overlays-root")),
                    "--no-reload" => reload_server = false,
                    _ => {}
                }
                i += 1;
            }
            rollback_overlay(&root).map(|_| {
                if reload_server {
                    let _ = hot_reload_server_overlay(&base_url, current_active_overlay(&root).as_deref());
                }
            })
        }
        "status" => {
            let mut g = GateConfig::default();
            let mut custom_root = false;
            let mut i = 1;
            while i < raw.len() {
                if raw[i] == "--overlays-root" {
                    g.overlays_root = PathBuf::from(next_arg(&raw, &mut i, "--overlays-root"));
                    custom_root = true;
                }
                i += 1;
            }
            let d = DistillArgs::default();
            let mut r = print_store_status(&g.overlays_root, &g.skills_dir, &d.waking_log_dir);
            let inkling_root = PathBuf::from("overlays/inkling2");
            if r.is_ok() && !custom_root && inkling_root.join("active.json").exists() {
                println!("\n--- Inkling-2-Mini Overlay Store ({}) ---", inkling_root.display());
                r = print_store_status(&inkling_root, &g.skills_dir, &d.waking_log_dir);
            }
            r
        }
        "schedule" => cmd_schedule(&raw[1..]),
        "probe-loop" => {
            let mut a = ProbeLoopArgs::default();
            let mut i = 1;
            while i < raw.len() {
                match raw[i].as_str() {
                    "--eps" => a.eps = next_arg(&raw, &mut i, "--eps").parse().unwrap(),
                    "--no-router" => a.no_router = true,
                    "--layers" => {
                        a.probe_layers = next_arg(&raw, &mut i, "--layers")
                            .split(',')
                            .map(|s| s.trim().parse().unwrap())
                            .collect();
                    }
                    _ => {}
                }
                i += 1;
            }
            run_probe_loop(&a)
        }
        "sleep" => cmd_sleep(&raw[1..]),
        "compare" => {
            let mut a = CompareArgs { a_jsonl: PathBuf::new(), b_jsonl: PathBuf::new(), boot: 20000, seed: 20261209 };
            let mut i = 1;
            while i < raw.len() {
                match raw[i].as_str() {
                    "--a" => a.a_jsonl = PathBuf::from(next_arg(&raw, &mut i, "--a")),
                    "--b" => a.b_jsonl = PathBuf::from(next_arg(&raw, &mut i, "--b")),
                    "--boot" => a.boot = next_arg(&raw, &mut i, "--boot").parse().unwrap_or(20000).max(100),
                    "--seed" => a.seed = next_arg(&raw, &mut i, "--seed").parse().unwrap_or(1),
                    other => {
                        eprintln!("Unknown compare flag '{other}'. Usage: tsuki compare --a A.jsonl --b B.jsonl [--boot N] [--seed S]");
                        std::process::exit(1);
                    }
                }
                i += 1;
            }
            run_compare(&a)
        }
        other => {
            eprintln!("Unknown subcommand '{other}'.");
            usage();
            std::process::exit(1);
        }
    };
    if let Err(e) = res {
        eprintln!("[tsuki] ERROR: {e}");
        std::process::exit(1);
    }
}
