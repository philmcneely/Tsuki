"""Zero-dependency transparent OpenAI-compatible waking-log proxy for Tsuki.

Forwards all HTTP requests to an upstream local LLM server (SmallTide, vLLM, SGLang,
llama-server, Ollama, Strata) with <1 ms streaming latency while recording structured
per-user JSONL trajectories and automatic RLVR / dream signals (retries, client aborts,
hit_max_tokens, tool errors, loop suspects, TTFT, tok/s) to `data/waking_logs/<user>/`.
"""

from __future__ import annotations

import datetime as _dt
import fnmatch
import hashlib
import http.client
import json
import os
import re
import threading
import time
import urllib.parse
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

HOP_BY_HOP_HEADERS = frozenset({
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
})

_ENV_REF_RE = re.compile(r"^(?:\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)|env:([A-Za-z_][A-Za-z0-9_]*))$")


def resolve_env_value(raw: str, environ: dict[str, str] | None = None) -> tuple[str, str | None]:
    """Resolves `$VAR`, `${VAR}`, or `env:VAR` from `environ` (default `os.environ`).

    Returns `(resolved_value, missing_var_name_or_None)`.
    """
    val = (raw or "").strip()
    if not val:
        return "", None
    m = _ENV_REF_RE.match(val)
    if not m:
        return val, None
    var_name = m.group(1) or m.group(2) or m.group(3)
    env = os.environ if environ is None else environ
    found = env.get(var_name)
    if found is None or found.strip() == "":
        return "", var_name
    return found.strip(), None


@dataclass
class UpstreamRoute:
    """Routes matching OpenAI `"model"` names to a separate upstream endpoint, API key & target model."""

    match: str
    upstream_url: str
    model: str = ""
    api_key: str = ""
    name: str = ""
    auth_header: str = "Authorization"
    extra_headers: dict[str, str] = field(default_factory=dict)
    strip_v1: bool | None = None
    missing_env: str | None = None

    def __post_init__(self) -> None:
        self.match = self.match.strip()
        self.upstream_url = self.upstream_url.strip().rstrip("/")
        self.model = self.model.strip()
        self.api_key = self.api_key.strip()
        self.name = (self.name or self.match).strip()
        if not self.match:
            raise ValueError("Route 'match' pattern cannot be empty")
        parsed = urllib.parse.urlparse(self.upstream_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Route {self.name!r}: invalid upstream URL {self.upstream_url!r}")
        self.scheme = parsed.scheme
        self.host = parsed.hostname
        self.port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self.base_path = parsed.path.rstrip("/")

    def matches(self, model_name: str) -> bool:
        if not model_name:
            return False
        if self.match == model_name:
            return True
        return fnmatch.fnmatchcase(model_name, self.match)

    def rewrite_model(self, requested_model: str) -> str:
        if not self.model or self.model == "{model}":
            return requested_model
        if "{suffix}" in self.model:
            prefix = self.match.split("*", 1)[0]
            suffix = requested_model[len(prefix):] if requested_model.startswith(prefix) else requested_model
            return self.model.replace("{suffix}", suffix).replace("{model}", requested_model)
        return self.model.replace("{model}", requested_model)

    def build_path(self, incoming_path: str) -> str:
        """Joins `self.base_path` + `incoming_path`, avoiding duplicate `/v1/v1` or `/openai/v1`."""
        path = incoming_path
        auto_strip = self.base_path.endswith("/v1") or self.base_path.endswith("/openai")
        should_strip = auto_strip if self.strip_v1 is None else bool(self.strip_v1)
        if should_strip and path.startswith("/v1/"):
            path = path[3:]
        elif should_strip and path == "/v1":
            path = ""
        full = f"{self.base_path}{path}"
        return full if full.startswith("/") else "/" + full

    def open_connection(self, timeout: float = 600.0) -> http.client.HTTPConnection:
        if self.scheme == "https":
            return http.client.HTTPSConnection(self.host, self.port, timeout=timeout)
        return http.client.HTTPConnection(self.host, self.port, timeout=timeout)

    def is_literal_alias(self) -> bool:
        return bool(self.match) and not any(ch in self.match for ch in "*?[")

    def public_info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "match": self.match,
            "upstream": self.upstream_url,
            "model": self.model or "{model}",
            "has_api_key": bool(self.api_key),
        }


def parse_route_spec(spec: str, *, name: str = "", environ: dict[str, str] | None = None) -> UpstreamRoute:
    """Parses `match|upstream_url[|target_model[|api_key_or_$ENV]]`."""
    parts = [p.strip() for p in spec.split("|")]
    if len(parts) < 2 or not parts[0] or not parts[1]:
        raise ValueError(
            f"Route spec must be 'match|upstream_url[|target_model[|api_key]]', got {spec!r}"
        )
    match_pat = parts[0]
    upstream_url = parts[1]
    target_model = parts[2] if len(parts) >= 3 else ""
    raw_key = parts[3] if len(parts) >= 4 else ""
    api_key, missing_env = resolve_env_value(raw_key, environ=environ)
    return UpstreamRoute(
        match=match_pat,
        upstream_url=upstream_url,
        model=target_model,
        api_key=api_key,
        name=name or match_pat,
        missing_env=missing_env,
    )


def parse_routes_json(raw: Any, *, environ: dict[str, str] | None = None) -> list[UpstreamRoute]:
    """Parses a JSON list (or `{"routes": [...]}`) of route objects."""
    if isinstance(raw, dict) and isinstance(raw.get("routes"), list):
        items = raw["routes"]
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError("Routes JSON must be a list of route objects (or {\"routes\": [...]})")
    out: list[UpstreamRoute] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"Route #{idx + 1} must be a JSON object")
        match_pat = str(item.get("match") or item.get("pattern") or "").strip()
        upstream_url = str(item.get("upstream") or item.get("url") or item.get("base_url") or "").strip()
        if not match_pat or not upstream_url:
            raise ValueError(f"Route #{idx + 1} requires 'match' and 'upstream'")
        raw_key = str(item.get("api_key") or item.get("key") or "")
        api_key, missing_env = resolve_env_value(raw_key, environ=environ)
        extra_raw = item.get("extra_headers") or item.get("headers") or {}
        extra_headers: dict[str, str] = {}
        if isinstance(extra_raw, dict):
            for hk, hv in extra_raw.items():
                rv, _ = resolve_env_value(str(hv), environ=environ)
                if rv:
                    extra_headers[str(hk)] = rv
        strip_v1 = item.get("strip_v1")
        if strip_v1 is not None:
            strip_v1 = bool(strip_v1)
        out.append(UpstreamRoute(
            match=match_pat,
            upstream_url=upstream_url,
            model=str(item.get("model") or item.get("target_model") or ""),
            api_key=api_key,
            name=str(item.get("name") or match_pat),
            auth_header=str(item.get("auth_header") or "Authorization"),
            extra_headers=extra_headers,
            strip_v1=strip_v1,
            missing_env=missing_env,
        ))
    return out

LOGGED_PATHS = frozenset({
    "/v1/chat/completions",
    "/v1/completions",
    "/chat/completions",
    "/completions",
})

# What a chat client is told while the nightly dream runs (TSUKI_DREAM_REPLY replaces it).
DEFAULT_DREAM_REPLY = (
    "I'm dreaming right now: Tsuki is running its nightly learning, and I can't answer until it "
    "ends. Please try again in a little while."
)

PLACEHOLDER_KEYS = frozenset({
    "",
    "none",
    "null",
    "empty",
    "dummy",
    "local",
    "ollama",
    "smalltide",
    "sk-no-key-required",
    "sk-local",
    "not-needed",
    "no-key",
})

SAFE_USER_RE = re.compile(r"[^a-zA-Z0-9._-]+")

TOOL_ERROR_RE = re.compile(
    r"(traceback \(most recent call last\)|\berror\b[:\s]|\bexception\b[:\s]|"
    r"\bfailed\b|\bexit code [1-9]|\bsyntaxerror\b|\btypeerror\b|\bcommand exited with code [1-9])",
    re.IGNORECASE,
)


def _now_utc_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="milliseconds")


def _today_local() -> str:
    return _dt.datetime.now().strftime("%Y-%m-%d")


def _sanitize_user(raw: str) -> str:
    cleaned = SAFE_USER_RE.sub("_", raw.strip()).strip("._-")
    return (cleaned[:48] or "unknown").lower()


def _detect_loop_suspect(text: str) -> bool:
    """Fast heuristic flag for verbatim or paragraph repetition loops."""
    if len(text) < 240:
        return False
    line_counts: dict[str, int] = {}
    for raw in text.splitlines():
        s = raw.strip()
        if len(s) >= 40:
            c = line_counts.get(s, 0) + 1
            if c >= 4:
                return True
            line_counts[s] = c
    tail = text[-4096:]
    if len(tail) >= 320:
        needle = tail[-100:-20]
        if len(needle.strip()) >= 40 and tail.count(needle) >= 4:
            return True
    return False


def _prompt_fingerprint(req_json: dict[str, Any]) -> str:
    """Hashes the logical prompt (messages/prompt + model) to detect immediate retries."""
    h = hashlib.sha256()
    model = str(req_json.get("model") or "")
    h.update(model.encode("utf-8", errors="ignore"))
    h.update(b"\0")
    if isinstance(req_json.get("messages"), list):
        payload = json.dumps(req_json["messages"], sort_keys=True, ensure_ascii=False)
        h.update(payload.encode("utf-8", errors="ignore"))
    elif "prompt" in req_json:
        h.update(str(req_json["prompt"]).encode("utf-8", errors="ignore"))
    return h.hexdigest()[:24]


def _has_tool_error_in_prompt(req_json: dict[str, Any]) -> bool:
    msgs = req_json.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return False
    for m in msgs[-2:]:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "")
        content = m.get("content")
        text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
        if role == "tool" and TOOL_ERROR_RE.search(text or ""):
            return True
    return False


@dataclass
class ProxyState:
    upstream_url: str
    log_dir: Path
    routes: list[UpstreamRoute] = field(default_factory=list)
    redact_patterns: list[re.Pattern[str]] = field(default_factory=list)
    user_keys: dict[str, str] = field(default_factory=dict)
    log_users: set[str] | None = None
    ignore_users: set[str] = field(default_factory=set)
    retry_window_secs: float = 600.0
    lock: threading.Lock = field(default_factory=threading.Lock)
    # Nightly dream timer (tsuki/night.py): requests in flight, time of the last one, and
    # whether a dream is running right now (the model server may be stopped for it).
    active_requests: int = 0
    last_activity: float = field(default_factory=time.time)
    dreaming: bool = False
    night: dict[str, Any] = field(default_factory=dict)
    dream_reply: str = DEFAULT_DREAM_REPLY
    recent_prompts: dict[tuple[str, str], tuple[float, str]] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=lambda: {
        "started_at": _now_utc_iso(),
        "total_logged": 0,
        "skipped_by_policy": 0,
        "streaming": 0,
        "non_streaming": 0,
        "client_aborts": 0,
        "retries": 0,
        "hit_max_tokens": 0,
        "loop_suspects": 0,
        "tool_turns": 0,
        "tool_error_recoveries": 0,
        "upstream_errors": 0,
        "by_user": {},
        "by_route": {},
    })

    def __post_init__(self) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        parsed = urllib.parse.urlparse(self.upstream_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid upstream URL: {self.upstream_url}")
        self.upstream_scheme = parsed.scheme
        self.upstream_host = parsed.hostname
        self.upstream_port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self.upstream_base_path = parsed.path.rstrip("/")
        # Belt-and-suspenders: redact any configured route API keys from logs even if echoed in errors.
        for r in self.routes:
            if len(r.api_key) >= 8:
                self.redact_patterns.append(re.compile(re.escape(r.api_key)))

    def match_route(self, model_name: str) -> UpstreamRoute | None:
        for r in self.routes:
            if r.matches(model_name):
                return r
        return None

    def open_upstream(self, timeout: float = 600.0) -> http.client.HTTPConnection:
        if self.upstream_scheme == "https":
            return http.client.HTTPSConnection(self.upstream_host, self.upstream_port, timeout=timeout)
        return http.client.HTTPConnection(self.upstream_host, self.upstream_port, timeout=timeout)

    def resolve_user(self, headers: Any, req_json: dict[str, Any] | None, client_ip: str) -> tuple[str, str]:
        """Resolves `(user_id, source)` via API key tag -> Open WebUI/OpenAI user -> client IP."""
        # 1. API Key (`Authorization: Bearer ...` or `x-api-key`)
        raw_auth = (headers.get("Authorization") or "").strip()
        token = ""
        if raw_auth.lower().startswith("bearer "):
            token = raw_auth[7:].strip()
        elif raw_auth:
            token = raw_auth
        if not token:
            token = (headers.get("X-API-Key") or headers.get("x-api-key") or "").strip()

        if token:
            if token in self.user_keys:
                return _sanitize_user(self.user_keys[token]), "api_key_map"
            tl = token.lower()
            if tl.startswith("sk-tsuki-"):
                return _sanitize_user(token[9:]), "api_key_tag"
            if tl.startswith("tsuki-"):
                return _sanitize_user(token[6:]), "api_key_tag"
            if tl not in PLACEHOLDER_KEYS:
                digest = hashlib.sha256(token.encode("utf-8", errors="ignore")).hexdigest()[:8]
                return f"key-{digest}", "api_key_hash"

        # 2. Open WebUI / standard OpenAI user headers & body
        for hdr in ("X-OpenWebUI-User-Name", "X-OpenWebUI-User-Id", "X-Tsuki-User"):
            val = (headers.get(hdr) or "").strip()
            if val:
                return _sanitize_user(val), f"header:{hdr.lower()}"
        if isinstance(req_json, dict):
            u = req_json.get("user")
            if isinstance(u, str) and u.strip():
                return _sanitize_user(u), "body:user"

        # 3. Client IP fallback
        return _sanitize_user(f"ip-{client_ip}"), "client_ip"

    def should_log_user(self, user_id: str) -> bool:
        if user_id in self.ignore_users:
            return False
        if self.log_users is not None:
            return user_id in self.log_users
        return True

    def _redact_obj(self, obj: Any) -> Any:
        if not self.redact_patterns:
            return obj
        if isinstance(obj, str):
            out = obj
            for pat in self.redact_patterns:
                out = pat.sub("[REDACTED]", out)
            return out
        if isinstance(obj, list):
            return [self._redact_obj(x) for x in obj]
        if isinstance(obj, dict):
            return {k: self._redact_obj(v) for k, v in obj.items()}
        return obj

    def check_and_record_prompt(self, user_id: str, fp: str, turn_id: str) -> str | None:
        now = time.time()
        key = (user_id, fp)
        with self.lock:
            cutoff = now - self.retry_window_secs
            stale = [k for k, (t, _) in self.recent_prompts.items() if t < cutoff]
            for k in stale:
                del self.recent_prompts[k]
            prev = self.recent_prompts.get(key)
            self.recent_prompts[key] = (now, turn_id)
            return prev[1] if prev is not None else None

    def note_skipped(self) -> None:
        with self.lock:
            self.stats["skipped_by_policy"] += 1

    def begin_activity(self) -> None:
        with self.lock:
            self.active_requests += 1
            self.last_activity = time.time()

    def end_activity(self) -> None:
        with self.lock:
            self.active_requests = max(0, self.active_requests - 1)
            self.last_activity = time.time()

    def idle_seconds(self) -> float:
        """Seconds since the last request ended; 0 while one is still being answered."""
        with self.lock:
            if self.active_requests > 0:
                return 0.0
            return max(0.0, time.time() - self.last_activity)

    def append_record(self, user_id: str, record: dict[str, Any]) -> Path:
        clean = self._redact_obj(record)
        line = json.dumps(clean, ensure_ascii=False) + "\n"
        sig = record.get("signals") or {}
        with self.lock:
            user_dir = self.log_dir / user_id
            user_dir.mkdir(parents=True, exist_ok=True)
            out_path = user_dir / f"{_today_local()}.jsonl"
            with out_path.open("a", encoding="utf-8") as f:
                f.write(line)
            st = self.stats
            st["total_logged"] += 1
            by_user = st["by_user"]
            by_user[user_id] = int(by_user.get(user_id, 0)) + 1
            route_name = str(record.get("route") or "default")
            by_route = st.setdefault("by_route", {})
            by_route[route_name] = int(by_route.get(route_name, 0)) + 1
            if record.get("stream"):
                st["streaming"] += 1
            else:
                st["non_streaming"] += 1
            if sig.get("client_aborted"):
                st["client_aborts"] += 1
            if sig.get("is_retry"):
                st["retries"] += 1
            if sig.get("hit_max_tokens"):
                st["hit_max_tokens"] += 1
            if sig.get("has_loop_suspect"):
                st["loop_suspects"] += 1
            if sig.get("has_tool_calls"):
                st["tool_turns"] += 1
            if sig.get("tool_error_in_prompt"):
                st["tool_error_recoveries"] += 1
            if int(record.get("http_status") or 0) >= 400:
                st["upstream_errors"] += 1
            return out_path


class _SSEAccumulator:
    """Reconstructs full assistant text, reasoning, tool_calls, usage & finish_reason from OpenAI SSE."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self.content_parts: list[str] = []
        self.reasoning_parts: list[str] = []
        self.tool_calls_by_idx: dict[int, dict[str, Any]] = {}
        self.finish_reason: str | None = None
        self.usage: dict[str, Any] | None = None
        self.model: str | None = None
        self.chunk_count: int = 0

    def feed(self, raw: bytes) -> None:
        self._buf.extend(raw)
        while True:
            nl = self._buf.find(b"\n")
            if nl < 0:
                break
            line = bytes(self._buf[:nl]).decode("utf-8", errors="replace").strip()
            del self._buf[: nl + 1]
            self._parse_line(line)

    def finish(self) -> None:
        if self._buf:
            line = bytes(self._buf).decode("utf-8", errors="replace").strip()
            self._buf.clear()
            self._parse_line(line)

    def _parse_line(self, line: str) -> None:
        if not line.startswith("data:"):
            return
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            return
        try:
            obj = json.loads(payload)
        except Exception:
            return
        self.chunk_count += 1
        if obj.get("model") and not self.model:
            self.model = str(obj["model"])
        if isinstance(obj.get("usage"), dict):
            self.usage = obj["usage"]
        choices = obj.get("choices")
        if not isinstance(choices, list) or not choices:
            return
        c0 = choices[0]
        if not isinstance(c0, dict):
            return
        if c0.get("finish_reason") is not None:
            self.finish_reason = str(c0["finish_reason"])
        delta = c0.get("delta")
        if isinstance(delta, dict):
            if isinstance(delta.get("content"), str):
                self.content_parts.append(delta["content"])
            rc = delta.get("reasoning_content")
            if rc is None:
                rc = delta.get("reasoning")
            if isinstance(rc, str):
                self.reasoning_parts.append(rc)
            tcs = delta.get("tool_calls")
            if isinstance(tcs, list):
                for tc in tcs:
                    if not isinstance(tc, dict):
                        continue
                    idx = int(tc.get("index", len(self.tool_calls_by_idx)))
                    slot = self.tool_calls_by_idx.setdefault(
                        idx,
                        {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                    )
                    if tc.get("id"):
                        slot["id"] = str(tc["id"])
                    if tc.get("type"):
                        slot["type"] = str(tc["type"])
                    fn = tc.get("function")
                    if isinstance(fn, dict):
                        if fn.get("name"):
                            slot["function"]["name"] += str(fn["name"])
                        if fn.get("arguments"):
                            slot["function"]["arguments"] += str(fn["arguments"])
        elif isinstance(c0.get("text"), str):
            self.content_parts.append(c0["text"])

    def to_response_dict(self) -> dict[str, Any]:
        tool_calls = [self.tool_calls_by_idx[k] for k in sorted(self.tool_calls_by_idx)]
        return {
            "model": self.model,
            "content": "".join(self.content_parts),
            "reasoning_content": "".join(self.reasoning_parts),
            "tool_calls": tool_calls,
            "finish_reason": self.finish_reason,
            "usage": self.usage,
            "sse_chunks": self.chunk_count,
        }


def _extract_non_stream_response(raw_body: bytes) -> dict[str, Any]:
    try:
        obj = json.loads(raw_body.decode("utf-8", errors="replace"))
    except Exception:
        return {"raw_error": raw_body[:512].decode("utf-8", errors="replace")}
    if not isinstance(obj, dict):
        return {"raw": obj}
    choices = obj.get("choices")
    content = ""
    reasoning = ""
    tool_calls: list[Any] = []
    finish_reason = None
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        c0 = choices[0]
        finish_reason = c0.get("finish_reason")
        msg = c0.get("message")
        if isinstance(msg, dict):
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            if isinstance(msg.get("tool_calls"), list):
                tool_calls = msg["tool_calls"]
        elif isinstance(c0.get("text"), str):
            content = c0["text"]
    return {
        "model": obj.get("model"),
        "content": content,
        "reasoning_content": reasoning,
        "tool_calls": tool_calls,
        "finish_reason": finish_reason,
        "usage": obj.get("usage"),
    }


def _make_handler(state: ProxyState) -> type[BaseHTTPRequestHandler]:
    class TsukiProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _read_request_body(self) -> bytes:
            cl = self.headers.get("Content-Length")
            if cl is not None:
                try:
                    n = int(cl)
                except ValueError:
                    n = 0
                return self.rfile.read(n) if n > 0 else b""
            te = (self.headers.get("Transfer-Encoding") or "").lower()
            if "chunked" in te:
                out = bytearray()
                while True:
                    sz_line = self.rfile.readline()
                    if not sz_line:
                        break
                    sz = int(sz_line.split(b";", 1)[0].strip(), 16)
                    if sz == 0:
                        self.rfile.readline()
                        break
                    out.extend(self.rfile.read(sz))
                    self.rfile.readline()
                return bytes(out)
            return b""

        def _forward_headers(
            self,
            body_len: int,
            *,
            route: UpstreamRoute | None = None,
            force_identity: bool = False,
        ) -> dict[str, str]:
            hdrs: dict[str, str] = {}
            drop_auth = route is not None and bool(route.api_key)
            custom_auth_lc = route.auth_header.lower() if route is not None else ""
            extra_lc = {k.lower() for k in route.extra_headers} if route is not None else set()
            for k, v in self.headers.items():
                kl = k.lower()
                if kl in HOP_BY_HOP_HEADERS or kl == "content-length":
                    continue
                if force_identity and kl == "accept-encoding":
                    continue
                if drop_auth and kl in ("authorization", "x-api-key", custom_auth_lc):
                    continue
                if kl in extra_lc:
                    continue
                hdrs[k] = v
            if force_identity:
                hdrs["Accept-Encoding"] = "identity"
            if route is not None:
                if route.api_key:
                    if route.auth_header.lower() == "authorization":
                        hdrs["Authorization"] = f"Bearer {route.api_key}"
                    else:
                        hdrs[route.auth_header] = route.api_key
                for hk, hv in route.extra_headers.items():
                    hdrs[hk] = hv
            if body_len > 0 or self.command in ("POST", "PUT", "PATCH"):
                hdrs["Content-Length"] = str(body_len)
            hdrs["Connection"] = "close"
            return hdrs

        def _handle_tsuki_stats(self) -> None:
            with state.lock:
                payload = {
                    **state.stats,
                    "upstream": state.upstream_url,
                    "routes": [r.public_info() for r in state.routes],
                    "log_dir": str(state.log_dir),
                    "log_users_allowlist": sorted(state.log_users) if state.log_users is not None else None,
                    "ignore_users": sorted(state.ignore_users),
                    "night": dict(state.night),
                    "idle_secs": round(max(0.0, time.time() - state.last_activity), 1) if state.active_requests == 0 else 0.0,
                }
            data = json.dumps(payload, indent=2).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)
            self.wfile.flush()

        def _send_dreaming_reply(self, clean_path: str, req_json: dict[str, Any] | None) -> None:
            text = state.dream_reply
            chat = clean_path.endswith("chat/completions")
            model = str((req_json or {}).get("model") or "tsuki")
            base = {
                "id": f"tsuki-dream-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion" if chat else "text_completion",
                "created": int(time.time()),
                "model": model,
            }
            if req_json and req_json.get("stream"):
                first = {"index": 0, "finish_reason": None}
                last = {"index": 0, "finish_reason": "stop"}
                if chat:
                    first["delta"] = {"role": "assistant", "content": text}
                    last["delta"] = {}
                else:
                    first["text"] = text
                    last["text"] = ""
                obj_name = "chat.completion.chunk" if chat else "text_completion"
                events = [{**base, "object": obj_name, "choices": [c]} for c in (first, last)]
                payload = "".join(f"data: {json.dumps(e, ensure_ascii=False)}\n\n" for e in events) + "data: [DONE]\n\n"
                ctype = "text/event-stream; charset=utf-8"
            else:
                choice: dict[str, Any] = {"index": 0, "finish_reason": "stop"}
                if chat:
                    choice["message"] = {"role": "assistant", "content": text}
                else:
                    choice["text"] = text
                usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
                payload = json.dumps({**base, "choices": [choice], "usage": usage}, ensure_ascii=False)
                ctype = "application/json; charset=utf-8"
            data = payload.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Tsuki-Dreaming", "1")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                self.wfile.write(data)
                self.wfile.flush()
            except OSError:
                pass

        def _merge_route_models(self, raw_resp: bytes) -> bytes:
            """Appends literal route aliases to GET /v1/models so OpenAI clients discover them."""
            aliases = [r for r in state.routes if r.is_literal_alias()]
            if not aliases:
                return raw_resp
            try:
                obj = json.loads(raw_resp.decode("utf-8", errors="replace"))
            except Exception:
                return raw_resp
            if not isinstance(obj, dict) or not isinstance(obj.get("data"), list):
                return raw_resp
            existing = {
                str(item.get("id") or "")
                for item in obj["data"]
                if isinstance(item, dict)
            }
            now_ts = int(time.time())
            changed = False
            for r in aliases:
                if r.match not in existing:
                    obj["data"].append({
                        "id": r.match,
                        "object": "model",
                        "created": now_ts,
                        "owned_by": f"tsuki-route:{r.name}",
                    })
                    existing.add(r.match)
                    changed = True
            if not changed:
                return raw_resp
            return json.dumps(obj, ensure_ascii=False).encode("utf-8")

        def _proxy(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            clean_path = parsed.path
            if self.command == "GET" and clean_path == "/tsuki/stats":
                self._handle_tsuki_stats()
                return

            body = self._read_request_body()
            is_chat_path = self.command == "POST" and clean_path in LOGGED_PATHS
            req_json: dict[str, Any] | None = None
            if is_chat_path and body:
                try:
                    parsed_req = json.loads(body.decode("utf-8", errors="replace"))
                    if isinstance(parsed_req, dict):
                        req_json = parsed_req
                except Exception:
                    req_json = None

            requested_model = str(req_json.get("model") or "") if isinstance(req_json, dict) else ""
            route = state.match_route(requested_model) if is_chat_path else None

            if self.command == "POST" and route is None:
                # Any POST to the default local server keeps the nightly dream waiting.
                # External routed calls do not touch the local GPU.
                state.begin_activity()
                self._tsuki_counted = True

            if is_chat_path and state.dreaming and route is None:
                # The local model server is busy with the dream or stopped for it: the client gets a
                # normal answer saying so, at once. It is not logged: the model did not write it.
                self._send_dreaming_reply(clean_path, req_json)
                return

            client_ip = self.client_address[0] if self.client_address else "unknown"
            user_id, user_source = state.resolve_user(self.headers, req_json, client_ip)
            should_log = is_chat_path and state.should_log_user(user_id)
            if is_chat_path and not should_log:
                state.note_skipped()

            fwd_body = body
            routed_model: str | None = None
            if route is not None:
                upstream_url_used = route.upstream_url
                upstream_path = route.build_path(self.path)
                if req_json is not None:
                    target_model = route.rewrite_model(requested_model)
                    routed_model = target_model
                    if target_model and target_model != requested_model:
                        fwd_req = dict(req_json)
                        fwd_req["model"] = target_model
                        fwd_body = json.dumps(fwd_req, ensure_ascii=False).encode("utf-8")
            else:
                upstream_url_used = state.upstream_url
                upstream_path = f"{state.upstream_base_path}{self.path}"
                if not upstream_path.startswith("/"):
                    upstream_path = "/" + upstream_path

            t0 = time.perf_counter()
            turn_id = uuid.uuid4().hex[:16]
            retry_of: str | None = None
            if should_log and req_json is not None:
                fp = _prompt_fingerprint(req_json)
                retry_of = state.check_and_record_prompt(user_id, fp, turn_id)

            is_models_path = self.command == "GET" and clean_path in ("/v1/models", "/models")
            force_identity = is_chat_path or is_models_path

            conn: http.client.HTTPConnection | None = None
            try:
                conn = route.open_connection(timeout=600.0) if route is not None else state.open_upstream(timeout=600.0)
                conn.request(
                    self.command,
                    upstream_path,
                    body=fwd_body,
                    headers=self._forward_headers(len(fwd_body), route=route, force_identity=force_identity),
                )
                up_resp = conn.getresponse()
            except Exception as exc:
                if is_models_path and state.routes:
                    # Even if local server is away/dreaming, expose configured route aliases on /v1/models.
                    fallback = self._merge_route_models(b'{"object":"list","data":[]}')
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(fallback)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    try:
                        self.wfile.write(fallback)
                        self.wfile.flush()
                    except OSError:
                        pass
                    return
                if state.dreaming and route is None:
                    # The nightly dream may have stopped the model server to free the GPU.
                    code = 503
                    err_obj = {
                        "message": "Tsuki is dreaming: the model server is away while the nightly dream runs and comes back when it ends.",
                        "type": "tsuki_dreaming",
                    }
                else:
                    code = 502
                    err_obj = {"message": f"tsuki upstream error: {exc}", "type": "proxy_error"}
                err = json.dumps({"error": err_obj}).encode("utf-8")
                self.send_response(code)
                if code == 503:
                    self.send_header("Retry-After", "60")
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    self.wfile.write(err)
                    self.wfile.flush()
                except OSError:
                    pass
                return

            ctype = (up_resp.getheader("Content-Type") or "").lower()
            is_sse = "text/event-stream" in ctype or bool(req_json and req_json.get("stream"))
            status = up_resp.status

            try:
                if is_sse:
                    self.send_response(status, up_resp.reason)
                    for k, v in up_resp.getheaders():
                        kl = k.lower()
                        if kl in HOP_BY_HOP_HEADERS or kl == "content-length":
                            continue
                        self.send_header(k, v)
                    self.send_header("Connection", "close")
                    self.end_headers()

                    acc = _SSEAccumulator() if should_log else None
                    first_byte_t: float | None = None
                    client_aborted = False
                    while True:
                        chunk = up_resp.read1(4096)
                        if not chunk:
                            break
                        if first_byte_t is None:
                            first_byte_t = time.perf_counter()
                        if acc is not None:
                            acc.feed(chunk)
                        try:
                            self.wfile.write(chunk)
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                            client_aborted = True
                            break

                    total_ms = (time.perf_counter() - t0) * 1000.0
                    ttft_ms = ((first_byte_t - t0) * 1000.0) if first_byte_t is not None else total_ms
                    if should_log and acc is not None:
                        acc.finish()
                        resp_dict = acc.to_response_dict()
                        self._write_log(
                            user_id=user_id,
                            user_source=user_source,
                            client_ip=client_ip,
                            turn_id=turn_id,
                            clean_path=clean_path,
                            req_json=req_json or {},
                            resp_dict=resp_dict,
                            http_status=status,
                            stream=True,
                            ttft_ms=ttft_ms,
                            total_ms=total_ms,
                            client_aborted=client_aborted,
                            retry_of=retry_of,
                            upstream_url=upstream_url_used,
                            route_name=route.name if route is not None else "default",
                            routed_model=routed_model,
                        )
                else:
                    raw_resp = up_resp.read()
                    if is_models_path and status == 200 and state.routes:
                        raw_resp = self._merge_route_models(raw_resp)
                    total_ms = (time.perf_counter() - t0) * 1000.0
                    self.send_response(status, up_resp.reason)
                    for k, v in up_resp.getheaders():
                        kl = k.lower()
                        if kl in HOP_BY_HOP_HEADERS or kl == "content-length":
                            continue
                        self.send_header(k, v)
                    self.send_header("Content-Length", str(len(raw_resp)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    client_aborted = False
                    try:
                        self.wfile.write(raw_resp)
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                        client_aborted = True
                    if should_log:
                        resp_dict = _extract_non_stream_response(raw_resp)
                        self._write_log(
                            user_id=user_id,
                            user_source=user_source,
                            client_ip=client_ip,
                            turn_id=turn_id,
                            clean_path=clean_path,
                            req_json=req_json or {},
                            resp_dict=resp_dict,
                            http_status=status,
                            stream=False,
                            ttft_ms=total_ms,
                            total_ms=total_ms,
                            client_aborted=client_aborted,
                            retry_of=retry_of,
                            upstream_url=upstream_url_used,
                            route_name=route.name if route is not None else "default",
                            routed_model=routed_model,
                        )
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass

        def _write_log(
            self,
            *,
            user_id: str,
            user_source: str,
            client_ip: str,
            turn_id: str,
            clean_path: str,
            req_json: dict[str, Any],
            resp_dict: dict[str, Any],
            http_status: int,
            stream: bool,
            ttft_ms: float,
            total_ms: float,
            client_aborted: bool,
            retry_of: str | None,
            upstream_url: str = "",
            route_name: str = "default",
            routed_model: str | None = None,
        ) -> None:
            content = str(resp_dict.get("content") or "")
            reasoning = str(resp_dict.get("reasoning_content") or "")
            tool_calls = resp_dict.get("tool_calls") or []
            finish_reason = resp_dict.get("finish_reason")
            usage = resp_dict.get("usage") if isinstance(resp_dict.get("usage"), dict) else {}
            comp_toks = int(usage.get("completion_tokens") or 0)
            decode_secs = max((total_ms - ttft_ms) / 1000.0, 1e-6) if stream else max(total_ms / 1000.0, 1e-6)
            tok_s = round(comp_toks / decode_secs, 2) if comp_toks > 0 else None

            loop_suspect = _detect_loop_suspect(reasoning) or _detect_loop_suspect(content)
            tool_err_in_prompt = _has_tool_error_in_prompt(req_json)

            signals = {
                "ttft_ms": round(ttft_ms, 1),
                "total_ms": round(total_ms, 1),
                "tok_per_sec": tok_s,
                "client_aborted": client_aborted,
                "hit_max_tokens": finish_reason == "length",
                "has_tool_calls": len(tool_calls) > 0,
                "tool_call_count": len(tool_calls),
                "is_retry": retry_of is not None,
                "retry_of_id": retry_of,
                "has_loop_suspect": loop_suspect,
                "tool_error_in_prompt": tool_err_in_prompt,
                "routed": route_name != "default",
                "routed_model": routed_model,
            }
            record = {
                "ts": _now_utc_iso(),
                "id": turn_id,
                "user": user_id,
                "user_source": user_source,
                "client_ip": client_ip,
                "path": clean_path,
                "upstream": upstream_url or state.upstream_url,
                "route": route_name,
                "stream": stream,
                "http_status": http_status,
                "request": req_json,
                "response": resp_dict,
                "signals": signals,
            }
            out_path = state.append_record(user_id, record)
            flags = []
            if route_name != "default":
                flags.append(f"ROUTE={route_name}")
            if client_aborted:
                flags.append("ABORT")
            if retry_of:
                flags.append(f"RETRY({retry_of[:6]})")
            if finish_reason == "length":
                flags.append("MAX_TOK")
            if loop_suspect:
                flags.append("LOOP?")
            if tool_calls:
                flags.append(f"TOOLS={len(tool_calls)}")
            if tool_err_in_prompt:
                flags.append("TOOL_ERR_RECOVERY")
            flag_str = f" [{' '.join(flags)}]" if flags else ""
            print(
                f"[tsuki-proxy] user={user_id} {turn_id[:8]} {clean_path} status={http_status} "
                f"stream={stream} tok={comp_toks} ttft={ttft_ms:.0f}ms total={total_ms:.0f}ms"
                f"{flag_str} -> {user_id}/{out_path.name}",
                flush=True,
            )

        def _proxy_counted(self) -> None:
            self._tsuki_counted = False
            try:
                self._proxy()
            finally:
                if self._tsuki_counted:
                    state.end_activity()

        def do_GET(self) -> None:
            self._proxy_counted()

        def do_POST(self) -> None:
            self._proxy_counted()

        def do_PUT(self) -> None:
            self._proxy_counted()

        def do_DELETE(self) -> None:
            self._proxy_counted()

        def do_OPTIONS(self) -> None:
            self._proxy_counted()

    return TsukiProxyHandler


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    # On Windows, SO_REUSEADDR allows two live processes to bind the same port simultaneously;
    # keep it enabled only on POSIX (for TIME_WAIT reuse).
    allow_reuse_address = os.name != "nt"
    daemon_threads = True


def serve_proxy(
    listen: str = "0.0.0.0:8000",
    upstream: str = "http://127.0.0.1:8001",
    log_dir: str | Path = "data/waking_logs",
    redact: list[str] | None = None,
    user_keys: dict[str, str] | None = None,
    log_users: list[str] | None = None,
    ignore_users: list[str] | None = None,
    routes: list[UpstreamRoute] | None = None,
    settings: Any = None,
    dream_now: bool = False,
) -> None:
    """`settings` (a `tsuki.night.Settings`) turns on the nightly dream timer.

    `dream_now` starts one dream as soon as the proxy is up, whatever the time and traffic.
    """
    if ":" in listen:
        host, port_s = listen.rsplit(":", 1)
        port = int(port_s)
    else:
        host, port = listen, 8000

    patterns = [re.compile(p) for p in (redact or []) if p]
    allow_set = {_sanitize_user(u) for u in log_users if u.strip()} if log_users else None
    ignore_set = {_sanitize_user(u) for u in (ignore_users or []) if u.strip()}
    route_list = list(routes or [])
    state = ProxyState(
        upstream_url=upstream,
        log_dir=Path(log_dir).resolve(),
        routes=route_list,
        redact_patterns=patterns,
        user_keys=dict(user_keys or {}),
        log_users=allow_set,
        ignore_users=ignore_set,
    )
    if settings is not None and getattr(settings, "dream_reply", ""):
        state.dream_reply = settings.dream_reply
    dreamer = None
    if settings is not None:
        from .night import NightDreamer, remove_legacy_schedule

        dreamer = NightDreamer(settings, state)  # also checks TSUKI_DREAM_AT before the port is opened
    server = ReusableThreadingHTTPServer((host, port), _make_handler(state))
    print(f"[tsuki-proxy] Listening on http://{host}:{port} -> default upstream {upstream}", flush=True)
    for r in route_list:
        key_state = "key=set" if r.api_key else (f"key=MISSING(${r.missing_env})" if r.missing_env else "key=passthrough")
        tgt = r.model or "{model}"
        print(f"[tsuki-proxy] Route [{r.name}] model='{r.match}' -> {r.upstream_url} (model={tgt}, {key_state})", flush=True)
    print(f"[tsuki-proxy] Waking logs -> {state.log_dir}/<user>/YYYY-MM-DD.jsonl", flush=True)
    print(f"[tsuki-proxy] User tag    -> Authorization: Bearer tsuki-<name> (or Open WebUI header / client IP)", flush=True)
    if allow_set is not None:
        print(f"[tsuki-proxy] Logging ONLY users: {sorted(allow_set)}", flush=True)
    if ignore_set:
        print(f"[tsuki-proxy] Ignoring users: {sorted(ignore_set)}", flush=True)
    print(f"[tsuki-proxy] Live stats  -> http://{host}:{port}/tsuki/stats", flush=True)
    if dreamer is not None:
        for line in dreamer.describe():
            print(line, flush=True)
        if dreamer.enabled:
            # An earlier Tsuki registered the night with the OS scheduler; with both in
            # place the dream would run twice.
            note = remove_legacy_schedule()
            if note:
                print(note, flush=True)
        if dream_now:
            print("[tsuki-proxy] Starting a dream now (--dream-now).", flush=True)
        dreamer.start(dream_now=dream_now)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[tsuki-proxy] Shutting down cleanly.", flush=True)
    finally:
        server.server_close()
