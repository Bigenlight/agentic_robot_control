"""HTTP front-end (stdlib ThreadingHTTPServer on 127.0.0.1), CONTRACT section 6.1.

    GET  /health                 -> {"ok": true, "task": str, "episode_id": str}
    POST /tool/<name>            body = JSON args -> {"ok", "text", "images": [{"label", "png_b64"}], "data"}
    GET  /admin/status           (header X-ARC-Admin: <token>) privileged episode summary + judge
    POST /admin/reset {"seed"}   (admin) end the episode, reset the sim, start a new episode
    POST /admin/shutdown         (admin) end the episode and stop the server

Agent mistakes come back as 200 with ok=false; 500 only for real server bugs; the server never dies on a
bad request. Keep-alive fix (docs/research/env_check.md): buffered wfile + explicit flush, so headers and
body leave in one segment instead of stalling ~40 ms on delayed ACK.
"""
from __future__ import annotations

import hmac
import json
import logging
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable

from .tools import ToolService

log = logging.getLogger("arc.server")

MAX_BODY_BYTES = 1 << 20


class ArcHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, tools: ToolService, admin_token: str, on_shutdown: Callable[[], None]):
        super().__init__(addr, _Handler)
        self.tools = tools
        self.admin_token = admin_token
        self.on_shutdown = on_shutdown


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    wbufsize = 65536            # keep-alive fix part 1: buffer headers + body ...
    server_version = "ARC/1"
    server: ArcHTTPServer

    def log_message(self, fmt, *args):  # quiet: the trace is the log
        log.debug("%s - %s", self.address_string(), fmt % args)

    # ---------------------------------------------------------------- plumbing
    def _send_json(self, status: int, obj: dict) -> None:
        if status >= 400:   # the request body may be unread: never reuse this connection
            self.close_connection = True
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()      # ... part 2: flush once

    def _read_json(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BODY_BYTES:
            raise ValueError(f"request body too large ({n} bytes)")
        raw = self.rfile.read(n) if n > 0 else b""
        if not raw.strip():
            return {}
        return json.loads(raw.decode("utf-8"))

    def _is_admin(self) -> bool:
        tok = self.headers.get("X-ARC-Admin", "")
        return bool(tok) and hmac.compare_digest(tok.encode(), self.server.admin_token.encode())

    def _dispatch(self, method: str) -> None:
        try:
            self._route(method)
        except Exception as exc:
            log.error("HTTP %s %s failed:\n%s", method, self.path, traceback.format_exc())
            try:
                self._send_json(500, {"ok": False, "text": f"Internal server error ({type(exc).__name__})",
                                      "images": [], "data": {}})
            except Exception:
                pass

    def do_GET(self):
        self._dispatch("GET")

    def do_POST(self):
        self._dispatch("POST")

    # ---------------------------------------------------------------- routes
    def _route(self, method: str) -> None:
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        tools = self.server.tools
        if path == "/health" and method == "GET":
            return self._send_json(200, tools.health())

        if path.startswith("/tool/"):
            if method != "POST":
                return self._send_json(405, {"ok": False, "text": "use POST /tool/<name> with a JSON body",
                                             "images": [], "data": {}})
            name = path[len("/tool/"):]
            try:
                args = self._read_json()
            except (ValueError, UnicodeDecodeError) as e:
                return self._send_json(200, {"ok": False, "text": f"Bad request: the body must be a JSON object "
                                                                  f"of tool arguments ({e}).",
                                             "images": [], "data": {}})
            status, resp = tools.call(name, args)
            return self._send_json(status, resp)

        if path.startswith("/admin/"):
            if not self._is_admin():
                return self._send_json(403, {"ok": False, "text": "admin token missing or wrong"})
            if path == "/admin/status" and method == "GET":
                return self._send_json(200, tools.admin_status())
            if path == "/admin/reset" and method == "POST":
                try:
                    body = self._read_json() or {}
                    seed = body.get("seed") if isinstance(body, dict) else None
                    seed = None if seed is None else int(seed)
                    if seed is not None and seed < 0:
                        raise ValueError("seed must be >= 0")
                except (ValueError, TypeError) as e:
                    return self._send_json(400, {"ok": False, "text": f"bad reset body: {e}"})
                return self._send_json(200, tools.admin_reset(seed))
            if path == "/admin/shutdown" and method == "POST":
                tools.end_for_shutdown()
                self.close_connection = True
                self._send_json(200, {"ok": True, "text": "shutting down"})
                # stop after the response is on the wire (the physics loop exits, then cleanup)
                threading.Thread(target=self.server.on_shutdown, name="arc-shutdown", daemon=True).start()
                return None

        return self._send_json(404, {"ok": False, "text": f"no route {method} {path}", "images": [], "data": {}})


def make_server(host: str, port: int, tools: ToolService, admin_token: str,
                on_shutdown: Callable[[], None]) -> ArcHTTPServer:
    """Bind (raises OSError if the port is taken). Serve with `serve_in_thread`."""
    return ArcHTTPServer((host, int(port)), tools, admin_token, on_shutdown)


def serve_in_thread(server: ArcHTTPServer) -> threading.Thread:
    t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.2}, name="arc-http", daemon=True)
    t.start()
    return t
