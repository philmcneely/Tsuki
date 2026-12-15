"""Tsuki (月) CLI entrypoint."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .config import load_config
from .dreams import distill_waking_logs
from .gate import evaluate_server
from .overlay import OverlayStore
from .night import load_settings, parse_dream_at
from .proxy import parse_route_spec, parse_routes_json, serve_proxy
from .rollout import collect_rollouts, load_tasks
from .sleep import run_sleep_cycle
from .trainers import train_hf_peft_grpo, train_inkling2_grpo


def cmd_logs(log_dir: Path, user: str | None = None) -> None:
    if not log_dir.exists():
        print(f"No waking logs yet in {log_dir}")
        return
    files = sorted((log_dir / user).glob("*.jsonl")) if user else sorted(log_dir.rglob("*.jsonl"))
    if not files:
        print(f"No waking logs yet in {log_dir}")
        return
    total = aborts = retries = max_tok = loops = tools = tool_rec = 0
    by_user: dict[str, int] = {}
    for fp in files:
        n = 0
        rel = fp.relative_to(log_dir)
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                n += 1
                total += 1
                u = str(rec.get("user") or fp.parent.name)
                by_user[u] = by_user.get(u, 0) + 1
                sig = rec.get("signals") or {}
                aborts += int(bool(sig.get("client_aborted")))
                retries += int(bool(sig.get("is_retry")))
                max_tok += int(bool(sig.get("hit_max_tokens")))
                loops += int(bool(sig.get("has_loop_suspect")))
                tools += int(bool(sig.get("has_tool_calls")))
                tool_rec += int(bool(sig.get("tool_error_in_prompt")))
        print(f"  {rel}: {n} turns ({fp.stat().st_size / 1024:.1f} KiB)")
    print(
        f"Total: {total} turns | users={by_user} | tools={tools} | tool_err_recoveries={tool_rec} | "
        f"retries={retries} | aborts={aborts} | max_tok={max_tok} | loop_suspects={loops}"
    )


def _parse_csv(items: list[str]) -> list[str]:
    out: list[str] = []
    for item in items:
        for part in item.split(","):
            s = part.strip()
            if s:
                out.append(s)
    return out


def _parse_user_keys(items: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        if "=" in item:
            k, v = item.split("=", 1)
            if k.strip() and v.strip():
                out[k.strip()] = v.strip()
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="tsuki", description="Tsuki (月) — Overnight RLVR/GRPO trainer & waking-log proxy")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_proxy = sub.add_parser(
        "proxy",
        help="Run transparent OpenAI waking-log proxy (it also starts the nightly dream)",
        description="Settings come from TSUKI_* variables: tsuki.env in the Tsuki folder, or real environment "
        "variables (which win over the file). The options below override both.",
    )
    p_proxy.add_argument("--env-file", default=None, help="Settings file to read instead of tsuki.env")
    p_proxy.add_argument("--listen", default=None, help="Bind host:port (TSUKI_PROXY_LISTEN, default 0.0.0.0:8000)")
    p_proxy.add_argument("--upstream", default=None, help="Model server URL (TSUKI_SERVER, default http://127.0.0.1:8001)")
    p_proxy.add_argument("--log-dir", default=None, help="Per-user daily JSONL waking logs (TSUKI_LOG_DIR, default data/waking_logs)")
    p_proxy.add_argument("--redact", action="append", default=[], help="Regex to redact from logs (TSUKI_REDACT; repeatable)")
    p_proxy.add_argument("--user-key", action="append", default=[], help="Map exact API key to user: KEY=USER (TSUKI_USER_KEYS; repeatable)")
    p_proxy.add_argument("--log-users", action="append", default=[], help="Only log these users (TSUKI_LOG_USERS; comma-separated or repeatable)")
    p_proxy.add_argument("--ignore-users", action="append", default=[], help="Never log these users (TSUKI_IGNORE_USERS; comma-separated or repeatable)")
    p_proxy.add_argument("--route", action="append", default=[], help="Route model to another upstream: match|url[|target_model[|api_key_or_$ENV]] (repeatable)")
    p_proxy.add_argument("--routes-file", default=None, help="JSON file of model routes (TSUKI_ROUTES_FILE)")
    p_proxy.add_argument("--dream-at", default=None, help="Start of the nightly dream, HH:MM local time, or off (TSUKI_DREAM_AT, default 00:00)")
    p_proxy.add_argument("--idle-mins", type=float, default=None, help="Minutes without a request before the dream starts (TSUKI_IDLE_MINS, default 20)")
    p_proxy.add_argument("--dream-now", action="store_true", help="Start one dream right away, whatever the time and traffic, then keep the nightly timer")

    p_logs = sub.add_parser("logs", help="Summarize captured daytime waking logs")
    p_logs.add_argument("--log-dir", default="data/waking_logs", help="Directory containing JSONL waking logs")
    p_logs.add_argument("--user", default=None, help="Filter summary to a single user")

    p_dream = sub.add_parser("dream", help="Distill daytime waking logs into dream RLVR tasks")
    p_dream.add_argument("--config", required=True, help="Path to Tsuki TOML config")
    p_dream.add_argument("--out", default="", help="Optional output JSONL path")

    p_collect = sub.add_parser("collect", help="Collect & verify GRPO rollouts from a running OpenAI server")
    p_collect.add_argument("--config", required=True, help="Path to Tsuki TOML config")
    p_collect.add_argument("--out", required=True, help="Output rollouts JSONL path")
    p_collect.add_argument("--limit", type=int, default=0, help="Optional task limit")

    p_train = sub.add_parser("train", help="Train a Dr. GRPO overlay from a collected rollouts JSONL")
    p_train.add_argument("--config", required=True, help="Path to Tsuki TOML config")
    p_train.add_argument("--rollouts", required=True, help="Input rollouts JSONL path")
    p_train.add_argument("--out", required=True, help="Output overlay path (.safetensors or PEFT dir)")

    p_eval = sub.add_parser("eval", help="Run the held-out Eval Gate against the live server")
    p_eval.add_argument("--config", required=True, help="Path to Tsuki TOML config")

    p_sleep = sub.add_parser("sleep", help="Run a complete automated overnight RL cycle")
    p_sleep.add_argument("--config", required=True, help="Path to Tsuki TOML config")
    p_sleep.add_argument("--dry-run", action="store_true", help="Inspect task/dream count without running GPU work")

    p_ov = sub.add_parser("overlays", help="List versioned overlays and show the active one")
    p_ov.add_argument("--dir", default="overlays", help="Overlays directory")

    p_rb = sub.add_parser("rollback", help="Roll back `overlays/active.json` to the previous promoted overlay")
    p_rb.add_argument("--dir", default="overlays", help="Overlays directory")

    args = ap.parse_args(argv)
    if args.cmd == "proxy":
        try:
            st = load_settings(args.env_file)
            if args.listen:
                st.listen = args.listen
            if args.upstream:
                st.upstream = args.upstream
            if args.log_dir:
                st.log_dir = args.log_dir
            if args.dream_at is not None:
                st.dream_at = args.dream_at
            if args.idle_mins is not None:
                st.idle_mins = args.idle_mins
            cli_routes = []
            if args.routes_file:
                rf = Path(args.routes_file)
                if not rf.is_file():
                    raise FileNotFoundError(f"--routes-file: routes file not found: {rf}")
                cli_routes.extend(parse_routes_json(json.loads(rf.read_bytes().decode("utf-8-sig"))))
            for spec in args.route:
                cli_routes.append(parse_route_spec(spec))
            all_routes = cli_routes + list(st.routes)
            parse_dream_at(st.dream_at)
        except (ValueError, FileNotFoundError) as exc:
            raise SystemExit(f"[tsuki-proxy] {exc}") from None
        serve_proxy(
            listen=st.listen,
            upstream=st.upstream,
            log_dir=st.log_dir,
            redact=st.redact + args.redact,
            user_keys={**st.user_keys, **_parse_user_keys(args.user_key)},
            log_users=(st.log_users + _parse_csv(args.log_users)) or None,
            ignore_users=st.ignore_users + _parse_csv(args.ignore_users),
            routes=all_routes,
            settings=st,
            dream_now=args.dream_now,
        )
    elif args.cmd == "logs":
        cmd_logs(Path(args.log_dir), user=args.user)
    elif args.cmd == "dream":
        cfg = load_config(args.config)
        dreams = distill_waking_logs(cfg.dreams)
        print(f"Distilled {len(dreams)} dream tasks from {cfg.dreams.waking_log_dir}")
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with out_p.open("w", encoding="utf-8") as f:
                for d in dreams:
                    f.write(json.dumps(d, ensure_ascii=False) + "\n")
            print(f"Wrote -> {out_p}")
    elif args.cmd == "collect":
        cfg = load_config(args.config)
        tasks = load_tasks(cfg.tasks_files, limit=args.limit or cfg.max_tasks_per_night)
        dreams = distill_waking_logs(cfg.dreams)
        combined = (dreams + tasks)[: (args.limit or cfg.max_tasks_per_night)]
        groups = collect_rollouts(cfg.rollout, combined, out_jsonl=args.out)
        print(f"Collected {len(groups)} rollout groups -> {args.out}")
    elif args.cmd == "train":
        cfg = load_config(args.config)
        with Path(args.rollouts).open("r", encoding="utf-8") as f:
            groups = [json.loads(line) for line in f if line.strip()]
        store = OverlayStore(cfg.overlay.dir)
        prev = store.active_overlay_file()
        if cfg.trainer.backend == "inkling2":
            summary = train_inkling2_grpo(cfg.trainer, groups, Path(args.out), prev_overlay=prev)
        elif cfg.trainer.backend == "hf_peft":
            summary = train_hf_peft_grpo(
                cfg.trainer, groups, Path(args.out), prev_adapter_dir=prev, export_gguf_script=cfg.overlay.export_gguf_script
            )
        else:
            raise ValueError(f"Unknown backend: {cfg.trainer.backend}")
        print(json.dumps(asdict(summary), indent=2))
    elif args.cmd == "eval":
        cfg = load_config(args.config)
        metrics = evaluate_server(cfg.rollout, cfg.gate.eval_tasks)
        print(json.dumps(asdict(metrics), indent=2))
    elif args.cmd == "sleep":
        cfg = load_config(args.config)
        res = run_sleep_cycle(cfg, dry_run=args.dry_run)
        print(json.dumps(res, indent=2))
    elif args.cmd == "overlays":
        store = OverlayStore(args.dir)
        for row in store.list_overlays():
            mark = "*" if row["active"] else " "
            print(f"{mark} {row['id']}  ({row['path']})")
    elif args.cmd == "rollback":
        store = OverlayStore(args.dir)
        prev = store.rollback()
        print(f"Rolled back active overlay -> {prev or '(base model / none)'}")


if __name__ == "__main__":
    main()
