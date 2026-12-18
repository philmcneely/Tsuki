"""Tsuki's own settings (`tsuki.env`) and the nightly dream timer of the waking-log proxy.

Settings are `TSUKI_*` variables: `KEY=VALUE` lines in `tsuki.env` in the Tsuki folder, or
real environment variables (which win over the file).

The proxy is the one Tsuki process that runs all day and sees every request, so it is the
one that starts the night: once a day, after `TSUKI_DREAM_AT` and when no request has
arrived for `TSUKI_IDLE_MINS`, it runs `tsuki sleep` in the Tsuki folder. No OS scheduler
is involved; a nightly job that an earlier Tsuki version registered (Windows Task Scheduler
/ crontab) is removed when the proxy starts with its own timer on.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import shlex
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE_NAME = "tsuki.env"
LEGACY_TASK = "TsukiNightlyDream"
LEGACY_CRON_TAG = "# TSUKI_NIGHTLY_DREAM:"
_OFF_WORDS = frozenset({"", "off", "none", "no", "never", "false", "0", "disabled"})

KNOWN_KEYS = (
    "TSUKI_PROXY_LISTEN",
    "TSUKI_SERVER",
    "TSUKI_LOG_DIR",
    "TSUKI_REDACT",
    "TSUKI_USER_KEYS",
    "TSUKI_LOG_USERS",
    "TSUKI_IGNORE_USERS",
    "TSUKI_ROUTES",
    "TSUKI_ROUTES_FILE",
    "TSUKI_DREAM_AT",
    "TSUKI_IDLE_MINS",
    "TSUKI_DREAM_WINDOW_HOURS",
    "TSUKI_DREAM_REPLY",
    "TSUKI_MODEL",
    "TSUKI_MODEL_DIR",
    "TSUKI_SLEEP_ARGS",
    "TSUKI_SLEEP_COMMAND",
)


@dataclass
class Settings:
    listen: str = "0.0.0.0:8000"            # TSUKI_PROXY_LISTEN
    upstream: str = "http://127.0.0.1:8001"  # TSUKI_SERVER
    log_dir: str = "data/waking_logs"        # TSUKI_LOG_DIR
    redact: list[str] = field(default_factory=list)          # TSUKI_REDACT  one regex (join several with |)
    user_keys: dict[str, str] = field(default_factory=dict)  # TSUKI_USER_KEYS  key=user,key=user
    log_users: list[str] = field(default_factory=list)       # TSUKI_LOG_USERS  a,b
    ignore_users: list[str] = field(default_factory=list)    # TSUKI_IGNORE_USERS
    routes: list[Any] = field(default_factory=list)          # TSUKI_ROUTES_FILE / TSUKI_ROUTES / TSUKI_ROUTE_*
    dream_at: str = "00:00"                  # TSUKI_DREAM_AT  HH:MM or off
    idle_mins: float = 20.0                  # TSUKI_IDLE_MINS
    window_hours: float = 2.0                # TSUKI_DREAM_WINDOW_HOURS (start window only; a running dream always finishes)
    dream_reply: str = ""                    # TSUKI_DREAM_REPLY  what chat clients are told during a dream ("" = built-in text)
    model: str = ""                          # TSUKI_MODEL
    model_dir: str = ""                      # TSUKI_MODEL_DIR
    extra_args: list[str] = field(default_factory=list)      # TSUKI_SLEEP_ARGS
    command: list[str] = field(default_factory=list)         # TSUKI_SLEEP_COMMAND (replaces the whole command)
    source: Path | None = None               # the tsuki.env that was read, if any
    file_vars: dict[str, str] = field(default_factory=dict)  # what that file set (handed on to `tsuki sleep`)


def parse_env_text(text: str, name: str = ENV_FILE_NAME) -> dict[str, str]:
    """`KEY=VALUE` lines; `#` starts a comment line; quotes around a value are dropped."""
    out: dict[str, str] = {}
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            raise ValueError(f"{name} line {n}: expected KEY=VALUE, got {raw!r}")
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
            val = val[1:-1]
        out[key] = val
    return out


def find_env_file(explicit: str | os.PathLike[str] | None = None) -> Path | None:
    """`--env-file`, then `TSUKI_ENV_FILE`, then `tsuki.env` here, then in the Tsuki folder."""
    for given, what in ((explicit, "--env-file"), (os.environ.get("TSUKI_ENV_FILE", "").strip(), "TSUKI_ENV_FILE")):
        if given:
            p = Path(given)
            if not p.is_file():
                raise FileNotFoundError(f"{what}: settings file not found: {p}")
            return p
    for cand in (Path.cwd() / ENV_FILE_NAME, REPO_ROOT / ENV_FILE_NAME):
        if cand.is_file():
            return cand
    return None


def _csv(v: str) -> list[str]:
    return [x.strip() for x in v.split(",") if x.strip()]


def _split_args(v: str) -> list[str]:
    # posix=False keeps Windows backslashes; strip the quotes it leaves around quoted words.
    return [a[1:-1] if len(a) >= 2 and a[0] == a[-1] and a[0] in "\"'" else a for a in shlex.split(v, posix=False)]


def load_settings(explicit: str | os.PathLike[str] | None = None, environ: dict[str, str] | None = None) -> Settings:
    env = dict(os.environ if environ is None else environ)
    s = Settings()
    path = find_env_file(explicit)
    if path is not None:
        # utf-8-sig: Windows editors and PowerShell like to put a BOM in front.
        s.file_vars = parse_env_text(path.read_bytes().decode("utf-8-sig"), path.name)
        s.source = path.resolve()
        unknown = sorted(
            k for k in s.file_vars
            if k.startswith("TSUKI_")
            and k not in KNOWN_KEYS
            and k != "TSUKI_ENV_FILE"
            and not k.startswith("TSUKI_ROUTE_")
        )
        if unknown:
            raise ValueError(f"{path.name}: unknown setting(s) {', '.join(unknown)} (known: {', '.join(KNOWN_KEYS)}, TSUKI_ROUTE_<NAME>)")

    def get(key: str) -> str | None:
        v = env.get(key)
        if v is None or v.strip() == "":
            v = s.file_vars.get(key)
        return v.strip() if v is not None and v.strip() != "" else None

    if (v := get("TSUKI_PROXY_LISTEN")) is not None:
        s.listen = v
    if (v := get("TSUKI_SERVER")) is not None:
        s.upstream = v
    if (v := get("TSUKI_LOG_DIR")) is not None:
        s.log_dir = v
    if (v := get("TSUKI_REDACT")) is not None:
        s.redact = [v]
    if (v := get("TSUKI_USER_KEYS")) is not None:
        for item in _csv(v):
            if "=" not in item:
                raise ValueError(f"TSUKI_USER_KEYS: expected KEY=USER,KEY=USER, got {item!r}")
            k, u = item.split("=", 1)
            s.user_keys[k.strip()] = u.strip()
    if (v := get("TSUKI_LOG_USERS")) is not None:
        s.log_users = _csv(v)
    if (v := get("TSUKI_IGNORE_USERS")) is not None:
        s.ignore_users = _csv(v)
    # An empty TSUKI_DREAM_AT in the file means "off", so it is read without the blank filter.
    raw_at = env.get("TSUKI_DREAM_AT", s.file_vars.get("TSUKI_DREAM_AT"))
    if raw_at is not None:
        s.dream_at = raw_at.strip() or "off"
    if (v := get("TSUKI_IDLE_MINS")) is not None:
        s.idle_mins = float(v)
    if (v := get("TSUKI_DREAM_WINDOW_HOURS")) is not None:
        s.window_hours = float(v)
    if (v := get("TSUKI_DREAM_REPLY")) is not None:
        s.dream_reply = v
    if (v := get("TSUKI_MODEL")) is not None:
        s.model = v
    if (v := get("TSUKI_MODEL_DIR")) is not None:
        s.model_dir = v
    if (v := get("TSUKI_SLEEP_ARGS")) is not None:
        s.extra_args = _split_args(v)
    if (v := get("TSUKI_SLEEP_COMMAND")) is not None:
        s.command = _split_args(v)

    # Multi-upstream model routes (TSUKI_ROUTES_FILE, TSUKI_ROUTES, TSUKI_ROUTE_<NAME>)
    merged_env = {**s.file_vars, **env}
    route_keys: list[str] = [k for k in s.file_vars if k.startswith("TSUKI_ROUTE_")]
    for k in sorted(env):
        if k.startswith("TSUKI_ROUTE_") and k not in s.file_vars:
            route_keys.append(k)
    routes_file_val = get("TSUKI_ROUTES_FILE")
    routes_inline_val = get("TSUKI_ROUTES")
    if routes_file_val or routes_inline_val or route_keys:
        from .proxy import parse_route_spec, parse_routes_json

        if routes_file_val:
            rf = Path(routes_file_val)
            if not rf.is_absolute():
                base_dir = s.source.parent if s.source is not None else REPO_ROOT
                rf = (base_dir / rf) if (base_dir / rf).exists() else (Path.cwd() / rf)
            if not rf.is_file():
                raise FileNotFoundError(f"TSUKI_ROUTES_FILE: routes file not found: {rf}")
            raw_obj = json.loads(rf.read_bytes().decode("utf-8-sig"))
            s.routes.extend(parse_routes_json(raw_obj, environ=merged_env))

        if routes_inline_val:
            if routes_inline_val.lstrip().startswith(("[", "{")):
                s.routes.extend(parse_routes_json(json.loads(routes_inline_val), environ=merged_env))
            else:
                for item in routes_inline_val.split(";"):
                    item = item.strip()
                    if item:
                        s.routes.append(parse_route_spec(item, environ=merged_env))

        for rk in route_keys:
            rv = get(rk)
            if not rv:
                continue
            rname = rk[len("TSUKI_ROUTE_"):].strip().lower() or rk.lower()
            s.routes.append(parse_route_spec(rv, name=rname, environ=merged_env))

    return s


def parse_dream_at(value: str) -> tuple[int, int] | None:
    """`"HH:MM"` -> (hour, minute); `"off"` -> None."""
    v = (value or "").strip().lower()
    if v in _OFF_WORDS:
        return None
    try:
        hh_s, mm_s = v.split(":", 1)
        hh, mm = int(hh_s), int(mm_s)
    except ValueError:
        raise ValueError(f"TSUKI_DREAM_AT must be HH:MM or off, got {value!r}") from None
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        raise ValueError(f"TSUKI_DREAM_AT must be HH:MM or off, got {value!r}")
    return hh, mm


def tsuki_exe() -> Path:
    name = "tsuki.exe" if os.name == "nt" else "tsuki"
    built = REPO_ROOT / "target" / "release" / name
    if built.is_file():
        return built
    bundled = REPO_ROOT / name
    if bundled.is_file():
        return bundled
    return built


class NightDreamer:
    """Starts `tsuki sleep` once per night when the proxy has been idle long enough.

    `state` is the proxy's `ProxyState`: it supplies `idle_seconds()`, `upstream_url` and
    `log_dir`, and gets `dreaming` / `night` kept up to date for `/tsuki/stats` and for the
    reply a client gets while the model server is away.
    """

    def __init__(
        self,
        settings: Settings,
        state: Any,
        poll_secs: float = 20.0,
        started_at: _dt.datetime | None = None,
    ) -> None:
        self.s = settings
        self.state = state
        self.at = parse_dream_at(settings.dream_at)
        self.poll_secs = poll_secs
        self.started_at = _dt.datetime.now() if started_at is None else started_at
        self.root = REPO_ROOT
        self.state_path = self.root / "data" / "night_state.json"
        self.report_dir = self.root / "reports"
        self.last_night = self._load_last_night()
        self._warned_missing_exe = False
        self._thread: threading.Thread | None = None
        self._publish(dreaming=False)

    # ---- what to run -------------------------------------------------------------------

    @property
    def enabled(self) -> bool:
        return self.at is not None

    def command(self) -> list[str]:
        if self.s.command:
            return list(self.s.command)
        cmd = [
            str(tsuki_exe()), "sleep", "--opsd", "--auto-promote", "--consolidate-skills",
            "--base-url", self.state.upstream_url,
            "--log-dir", str(self.state.log_dir),
        ]
        if self.s.model:
            cmd += ["--model", self.s.model]
        if self.s.model_dir:
            cmd += ["--model-dir", self.s.model_dir]
        return cmd + list(self.s.extra_args)

    def child_env(self) -> dict[str, str]:
        """The proxy's environment plus what `tsuki.env` set (real variables win)."""
        env = dict(os.environ)
        for k, v in self.s.file_vars.items():
            env.setdefault(k, v)
        return env

    def describe(self) -> list[str]:
        src = str(self.s.source) if self.s.source else f"built-in defaults (no {ENV_FILE_NAME})"
        lines = [f"[tsuki-proxy] Settings    -> {src}"]
        if not self.enabled:
            lines.append("[tsuki-proxy] Nightly dream: OFF (TSUKI_DREAM_AT=off)")
            return lines
        hh, mm = self.at  # type: ignore[misc]
        lines.append(
            f"[tsuki-proxy] Nightly dream: after {hh:02d}:{mm:02d}, once no request has arrived for "
            f"{self.s.idle_mins:g} min (gives up {self.s.window_hours:g} h after {hh:02d}:{mm:02d})"
        )
        lines.append(f"[tsuki-proxy]   runs: {subprocess.list2cmdline(self.command())}")
        if self.last_night:
            lines.append(f"[tsuki-proxy]   last started for the night of {self.last_night}")
        return lines

    # ---- when to run -------------------------------------------------------------------

    def window_start(self, now: _dt.datetime) -> _dt.datetime:
        hh, mm = self.at  # type: ignore[misc]
        start = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if start > now:
            start -= _dt.timedelta(days=1)
        return start

    def night_key(self, now: _dt.datetime) -> str | None:
        """The night `now` belongs to, or None outside the dream window."""
        if not self.enabled:
            return None
        start = self.window_start(now)
        if now - start >= _dt.timedelta(hours=self.s.window_hours):
            return None
        return start.strftime("%Y-%m-%dT%H:%M")

    def due(self, now: _dt.datetime) -> str | None:
        key = self.night_key(now)
        if key is None or key == self.last_night:
            return None
        # Never retroactively start a dream whose scheduled time had already passed when the
        # proxy started (use `--dream-now` to force an immediate run). Once a dream has started,
        # `run_once` always waits for it to finish even if it runs past `window_hours`.
        if self.window_start(now) < self.started_at:
            return None
        if self.state.idle_seconds() < self.s.idle_mins * 60.0:
            return None
        return key

    # ---- running -----------------------------------------------------------------------

    def _load_last_night(self) -> str:
        try:
            return str(json.loads(self.state_path.read_text(encoding="utf-8")).get("last_night") or "")
        except (OSError, ValueError):
            return ""

    def _save(self, record: dict[str, Any]) -> None:
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            self.state_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        except OSError as exc:
            print(f"[tsuki-proxy] WARNING: could not write {self.state_path}: {exc}", flush=True)

    def _publish(self, dreaming: bool, **extra: Any) -> None:
        with self.state.lock:
            self.state.dreaming = dreaming
            self.state.night = {
                **getattr(self.state, "night", {}),
                "dream_at": self.s.dream_at if self.enabled else "off",
                "idle_mins": self.s.idle_mins,
                "dreaming": dreaming,
                "last_night": self.last_night,
                **extra,
            }

    def run_once(self, key: str) -> int | None:
        cmd = self.command()
        if not self.s.command and not Path(cmd[0]).is_file():
            if not self._warned_missing_exe:
                print(f"[tsuki-proxy] Nightly dream not started: {cmd[0]} does not exist (build Tsuki first).", flush=True)
                self._warned_missing_exe = True
            return None
        self.report_dir.mkdir(parents=True, exist_ok=True)
        stamp = _dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
        log_path = self.report_dir / f"sleep_{stamp}.log"
        record: dict[str, Any] = {
            "last_night": key,
            "started_at": _dt.datetime.now().isoformat(timespec="seconds"),
            "command": cmd,
            "log": str(log_path),
        }
        # Recorded before the start: a dream that fails is not started again the same night.
        self.last_night = key
        self._save(record)
        print(f"[tsuki-proxy] Nightly dream starting (night of {key}); log -> {log_path}", flush=True)
        kwargs: dict[str, Any] = {}
        if os.name == "nt":
            # Own process group: Ctrl+C in the proxy's console does not cut a dream in half
            # (the dream may have stopped the model server and has to start it again).
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        t0 = time.time()
        code: int | None
        try:
            with log_path.open("wb") as logf:
                proc = subprocess.Popen(
                    cmd, cwd=str(self.root), env=self.child_env(),
                    stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT, **kwargs,
                )
                self._publish(dreaming=True, started_at=record["started_at"], log=str(log_path), pid=proc.pid)
                code = proc.wait()
        except OSError as exc:
            print(f"[tsuki-proxy] Nightly dream could not be started: {exc}", flush=True)
            code = None
        mins = (time.time() - t0) / 60.0
        record["finished_at"] = _dt.datetime.now().isoformat(timespec="seconds")
        record["exit_code"] = code
        self._save(record)
        self._publish(dreaming=False, finished_at=record["finished_at"], exit_code=code, pid=None)
        how = "finished" if code == 0 else f"ended with exit code {code}"
        print(f"[tsuki-proxy] Nightly dream {how} after {mins:.1f} min; log -> {log_path}", flush=True)
        return code

    def _loop(self, dream_now: bool = False) -> None:
        if dream_now:
            # Counts as tonight's dream when it falls inside the dream window.
            now = _dt.datetime.now()
            try:
                self.run_once(self.night_key(now) or now.strftime("%Y-%m-%dT%H:%M (dream-now)"))
            except Exception as exc:
                print(f"[tsuki-proxy] Dream (--dream-now) error: {exc!r}", flush=True)
        if not self.enabled:
            return
        while True:
            try:
                key = self.due(_dt.datetime.now())
                if key is not None:
                    self.run_once(key)
            except Exception as exc:  # the timer must not die with the proxy still serving
                print(f"[tsuki-proxy] Nightly dream timer error: {exc!r}", flush=True)
            time.sleep(self.poll_secs)

    def start(self, dream_now: bool = False) -> None:
        """Starts the timer; `dream_now` first runs one dream right away, whatever the time."""
        if (not self.enabled and not dream_now) or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._loop, args=(dream_now,), name="tsuki-night", daemon=True)
        self._thread.start()


# ---- nightly jobs registered by earlier versions -------------------------------------------


def strip_legacy_cron(crontab_text: str) -> tuple[str, list[str]]:
    """Drop the lines `tsuki schedule install` added; returns (new crontab, removed lines)."""
    kept: list[str] = []
    removed: list[str] = []
    for line in crontab_text.splitlines():
        (removed if LEGACY_CRON_TAG in line else kept).append(line)
    new = "\n".join(kept)
    return (new + "\n" if new.strip() else ""), removed


def remove_legacy_schedule(dry_run: bool = False) -> str | None:
    """Remove the nightly job an earlier Tsuki registered with the OS scheduler.

    Only Tsuki's own entry is touched: the Windows task named `TsukiNightlyDream` whose
    command is `tsuki ... sleep`, or crontab lines carrying Tsuki's tag. Returns a line to
    print, or None when nothing was registered.
    """
    verb = "Would remove" if dry_run else "Removed"
    try:
        if os.name == "nt":
            q = subprocess.run(
                ["schtasks", "/Query", "/TN", LEGACY_TASK, "/FO", "LIST", "/V"],
                capture_output=True, text=True, errors="replace", timeout=30,
            )
            if q.returncode != 0:
                return None
            out = q.stdout.lower()
            if "tsuki" not in out or " sleep" not in out:
                return None
            if not dry_run:
                d = subprocess.run(
                    ["schtasks", "/Delete", "/TN", LEGACY_TASK, "/F"],
                    capture_output=True, text=True, errors="replace", timeout=30,
                )
                if d.returncode != 0:
                    return (
                        f"[tsuki-proxy] WARNING: the old nightly task '{LEGACY_TASK}' is still registered and could not be "
                        f"removed ({(d.stderr or d.stdout).strip()}). Remove it by hand so the dream does not run twice: "
                        f"schtasks /Delete /TN {LEGACY_TASK} /F"
                    )
            return (
                f"[tsuki-proxy] {verb} the old Windows scheduled task '{LEGACY_TASK}': "
                "the proxy starts the nightly dream now."
            )
        q = subprocess.run(["crontab", "-l"], capture_output=True, text=True, errors="replace", timeout=30)
        if q.returncode != 0:
            return None
        new, removed = strip_legacy_cron(q.stdout)
        if not removed:
            return None
        if not dry_run:
            d = subprocess.run(["crontab", "-"], input=new, capture_output=True, text=True, errors="replace", timeout=30)
            if d.returncode != 0:
                return (
                    "[tsuki-proxy] WARNING: the old nightly crontab line is still there and could not be removed "
                    f"({(d.stderr or d.stdout).strip()}). Remove the line tagged '{LEGACY_CRON_TAG}' with `crontab -e` "
                    "so the dream does not run twice."
                )
        return f"[tsuki-proxy] {verb} {len(removed)} old nightly crontab line(s): the proxy starts the nightly dream now."
    except (OSError, subprocess.SubprocessError) as exc:
        return f"[tsuki-proxy] Could not check for an old nightly job ({exc}); the proxy's own timer is on."
