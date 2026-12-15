"""End-to-end tests for Tsuki proxy multi-upstream model routing."""

from __future__ import annotations

import http.client
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from tsuki.night import load_settings
from tsuki.proxy import (
    ProxyState,
    UpstreamRoute,
    _make_handler,
    parse_route_spec,
    parse_routes_json,
    resolve_env_value,
)


class _MockUpstream:
    """Tiny local HTTP server recording incoming requests and returning OpenAI responses."""

    def __init__(self, label: str, echo_key_in_reply: str = "") -> None:
        self.label = label
        self.echo_key_in_reply = echo_key_in_reply
        self.received: list[dict[str, Any]] = []
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path.endswith("/models"):
                    data = json.dumps({
                        "object": "list",
                        "data": [{"id": "inkling-2-mini", "object": "model", "owned_by": parent.label}],
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(n)
                body = json.loads(raw.decode("utf-8"))
                parent.received.append({
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": body,
                })
                model = body.get("model", "")
                reply_text = f"hello from {parent.label} ({model})"
                if parent.echo_key_in_reply:
                    reply_text += f" leaked={parent.echo_key_in_reply}"
                if body.get("stream"):
                    ev1 = {
                        "id": "chatcmpl-1",
                        "object": "chat.completion.chunk",
                        "model": model,
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": reply_text}, "finish_reason": None}],
                    }
                    ev2 = {
                        "id": "chatcmpl-1",
                        "object": "chat.completion.chunk",
                        "model": model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12},
                    }
                    payload = (
                        f"data: {json.dumps(ev1)}\n\n"
                        f"data: {json.dumps(ev2)}\n\n"
                        "data: [DONE]\n\n"
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                else:
                    payload = json.dumps({
                        "id": "chatcmpl-1",
                        "object": "chat.completion",
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": reply_text},
                            "finish_reason": "stop",
                        }],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12},
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class TestProxyRouting(unittest.TestCase):
    def test_route_matching_rewrite_and_path_building(self) -> None:
        r_exact = UpstreamRoute(match="smart", upstream_url="https://openrouter.ai/api/v1", model="anthropic/claude-sonnet-4")
        self.assertTrue(r_exact.matches("smart"))
        self.assertFalse(r_exact.matches("smart-2"))
        self.assertEqual(r_exact.rewrite_model("smart"), "anthropic/claude-sonnet-4")
        self.assertEqual(r_exact.build_path("/v1/chat/completions"), "/api/v1/chat/completions")
        self.assertTrue(r_exact.is_literal_alias())

        r_glob = UpstreamRoute(
            match="gemini/*",
            upstream_url="https://generativelanguage.googleapis.com/v1beta/openai",
            model="{suffix}",
        )
        self.assertTrue(r_glob.matches("gemini/gemini-2.5-pro"))
        self.assertFalse(r_glob.matches("gpt-5"))
        self.assertEqual(r_glob.rewrite_model("gemini/gemini-2.5-pro"), "gemini-2.5-pro")
        self.assertEqual(r_glob.build_path("/v1/chat/completions"), "/v1beta/openai/chat/completions")
        self.assertFalse(r_glob.is_literal_alias())

        r_plain = UpstreamRoute(match="deepseek-*", upstream_url="https://api.deepseek.com")
        self.assertEqual(r_plain.rewrite_model("deepseek-reasoner"), "deepseek-reasoner")
        self.assertEqual(r_plain.build_path("/v1/chat/completions"), "/v1/chat/completions")

        val, miss = resolve_env_value("$MY_KEY", {"MY_KEY": "sk-12345678"})
        self.assertEqual((val, miss), ("sk-12345678", None))
        val2, miss2 = resolve_env_value("env:MISSING_KEY", {})
        self.assertEqual((val2, miss2), ("", "MISSING_KEY"))

    def test_load_settings_parses_env_routes_and_routes_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            routes_file = root / "tsuki.routes.json"
            routes_file.write_text(
                json.dumps([
                    {
                        "name": "file_claude",
                        "match": "claude-alias",
                        "upstream": "https://openrouter.ai/api/v1",
                        "model": "anthropic/claude-sonnet-4",
                        "api_key": "$OR_KEY",
                    }
                ]),
                encoding="utf-8",
            )
            env_file = root / "tsuki.env"
            env_file.write_text(
                "\n".join([
                    "TSUKI_SERVER=http://127.0.0.1:8001",
                    f"TSUKI_ROUTES_FILE={routes_file.name}",
                    "TSUKI_ROUTE_DEEPSEEK=deepseek-*|https://api.deepseek.com||$DS_KEY",
                    "DS_KEY=sk-ds-from-file-9999",
                ]),
                encoding="utf-8",
            )
            st = load_settings(env_file, environ={"OR_KEY": "sk-or-from-env-8888"})
            self.assertEqual(len(st.routes), 2)
            self.assertEqual(st.routes[0].name, "file_claude")
            self.assertEqual(st.routes[0].api_key, "sk-or-from-env-8888")
            self.assertEqual(st.routes[1].name, "deepseek")
            self.assertEqual(st.routes[1].api_key, "sk-ds-from-file-9999")

    def test_end_to_end_multi_upstream_logging_redaction_and_dreaming(self) -> None:
        secret_key = "sk-smart-secret-token-987654321"
        default_up = _MockUpstream("local_smalltide")
        smart_up = _MockUpstream("external_smart", echo_key_in_reply=secret_key)
        with tempfile.TemporaryDirectory() as td:
            log_dir = Path(td) / "logs"
            routes = [
                parse_route_spec(
                    f"smart|{smart_up.url}/api/v1|claude-sonnet-4|{secret_key}",
                    name="smart",
                ),
                parse_route_spec(
                    f"gemini/*|{smart_up.url}/v1beta/openai|{{suffix}}|{secret_key}",
                    name="gemini",
                ),
            ]
            state = ProxyState(upstream_url=default_up.url, log_dir=log_dir, routes=routes)
            proxy_srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
            proxy_port = proxy_srv.server_address[1]
            t = threading.Thread(target=proxy_srv.serve_forever, daemon=True)
            t.start()
            try:
                def post(path: str, payload: dict[str, Any], auth: str = "Bearer tsuki-alice") -> tuple[int, dict[str, str], bytes]:
                    conn = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=10)
                    raw = json.dumps(payload).encode("utf-8")
                    conn.request(
                        "POST",
                        path,
                        body=raw,
                        headers={
                            "Content-Type": "application/json",
                            "Authorization": auth,
                            "Accept-Encoding": "gzip, br",
                        },
                    )
                    resp = conn.getresponse()
                    data = resp.read()
                    hdrs = {k.lower(): v for k, v in resp.getheaders()}
                    conn.close()
                    return resp.status, hdrs, data

                # 1. Default route -> local SmallTide
                code, _, raw = post("/v1/chat/completions", {
                    "model": "inkling-2-mini",
                    "messages": [{"role": "user", "content": "hi local"}],
                })
                self.assertEqual(code, 200)
                self.assertIn("local_smalltide", json.loads(raw)["choices"][0]["message"]["content"])
                self.assertEqual(len(default_up.received), 1)
                self.assertEqual(len(smart_up.received), 0)

                # 2. Alias route -> smart upstream with rewritten model & replaced Authorization
                code, _, raw = post("/v1/chat/completions", {
                    "model": "smart",
                    "messages": [{"role": "user", "content": "solve hard bug"}],
                })
                self.assertEqual(code, 200)
                self.assertEqual(len(smart_up.received), 1)
                req_smart = smart_up.received[0]
                self.assertEqual(req_smart["path"], "/api/v1/chat/completions")
                self.assertEqual(req_smart["body"]["model"], "claude-sonnet-4")
                self.assertEqual(req_smart["headers"]["authorization"], f"Bearer {secret_key}")
                self.assertEqual(req_smart["headers"]["accept-encoding"], "identity")

                # 3. Glob + {suffix} + streaming SSE -> smart upstream
                code, _, raw = post("/v1/chat/completions", {
                    "model": "gemini/gemini-2.5-pro",
                    "stream": True,
                    "messages": [{"role": "user", "content": "stream please"}],
                })
                self.assertEqual(code, 200)
                self.assertIn(b"gemini-2.5-pro", raw)
                self.assertEqual(smart_up.received[1]["path"], "/v1beta/openai/chat/completions")
                self.assertEqual(smart_up.received[1]["body"]["model"], "gemini-2.5-pro")

                # 4. While local GPU is dreaming: default gets dreaming reply, smart route STILL works!
                state.dreaming = True
                code_d, hdrs_d, _ = post("/v1/chat/completions", {
                    "model": "inkling-2-mini",
                    "messages": [{"role": "user", "content": "hello during dream"}],
                })
                self.assertEqual(code_d, 200)
                self.assertEqual(hdrs_d.get("x-tsuki-dreaming"), "1")
                self.assertEqual(len(default_up.received), 1)  # did NOT hit local server

                code_s, hdrs_s, _ = post("/v1/chat/completions", {
                    "model": "smart",
                    "messages": [{"role": "user", "content": "smart during dream"}],
                })
                self.assertEqual(code_s, 200)
                self.assertIsNone(hdrs_s.get("x-tsuki-dreaming"))
                self.assertEqual(len(smart_up.received), 3)

                # 5. GET /v1/models includes literal alias 'smart' (not wildcard 'gemini/*')
                conn = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=10)
                conn.request("GET", "/v1/models")
                m_obj = json.loads(conn.getresponse().read().decode("utf-8"))
                conn.close()
                ids = [m["id"] for m in m_obj["data"]]
                self.assertIn("inkling-2-mini", ids)
                self.assertIn("smart", ids)
                self.assertNotIn("gemini/*", ids)

                # 6. GET /tsuki/stats exposes route info + counts without leaking API key
                conn = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=10)
                conn.request("GET", "/tsuki/stats")
                stats_raw = conn.getresponse().read().decode("utf-8")
                conn.close()
                self.assertNotIn(secret_key, stats_raw)
                stats = json.loads(stats_raw)
                self.assertEqual(stats["by_route"]["default"], 1)
                self.assertEqual(stats["by_route"]["smart"], 2)
                self.assertEqual(stats["by_route"]["gemini"], 1)

                # 7. Waking log captured all 4 real turns and auto-redacted the secret key
                log_files = list((log_dir / "alice").glob("*.jsonl"))
                self.assertEqual(len(log_files), 1)
                log_text = log_files[0].read_text(encoding="utf-8")
                self.assertNotIn(secret_key, log_text)
                self.assertIn("[REDACTED]", log_text)
                records = [json.loads(line) for line in log_text.splitlines() if line.strip()]
                self.assertEqual(len(records), 4)
                self.assertEqual([r["route"] for r in records], ["default", "smart", "gemini", "smart"])
                self.assertEqual(records[1]["signals"]["routed_model"], "claude-sonnet-4")
                self.assertEqual(records[2]["signals"]["routed_model"], "gemini-2.5-pro")
            finally:
                proxy_srv.shutdown()
                proxy_srv.server_close()
                default_up.close()
                smart_up.close()


if __name__ == "__main__":
    unittest.main()
