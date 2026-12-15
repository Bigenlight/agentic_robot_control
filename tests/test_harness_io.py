"""Agent I/O tests: SimClient, CLI and the MCP stdio server against an in-process FAKE sim server.

Run: .venv/bin/python tests/test_harness_io.py
The fake server speaks the docs/CONTRACT.md 6.1 protocol (text + base64 PNGs) and records every call, so we
can check what the CLI / MCP server actually sent.
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PIL import Image as PILImage  # noqa: E402

from arc.harness.client import (PARAM_DOCS, TOOL_DOCS, UNREACHABLE_MSG, SimClient, SimServerError,  # noqa: E402
                                SimTimeout, SimUnreachable, call_index, save_images)
from arc.perception.overlay import annotate, png_bytes  # noqa: E402

PY = sys.executable
TOOLS = ["get_task_info", "observe", "probe", "move_to", "move_by", "gripper", "go_home", "finish"]
ADMIN_TOKEN = "s3cret"


# ------------------------------------------------------------------------------------------ fake sim server
def _frame(label: str, idx: int) -> str:
    h, w = 120, 160
    base = {"front": (200, 60, 60), "wrist": (60, 60, 200), "top": (60, 180, 60)}.get(label, (128, 128, 128))
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = base
    img[:, : w // 2] //= 2          # left half darker: asymmetric, easy to recognise
    img = annotate(img, grid_step_px=40, caption=f"{label} #{idx}", markers=[(80, 60, "TCP")])
    return base64.b64encode(png_bytes(img)).decode()


class FakeSim:
    def __init__(self):
        self.calls: list[tuple[str, dict]] = []
        self.i = 0
        fake = self

        class H(BaseHTTPRequestHandler):
            wbufsize = 65536

            def log_message(self, *a):
                pass

            def _send(self, code, obj):
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()

            def do_GET(self):
                if self.path == "/health":
                    return self._send(200, {"ok": True, "task": "fake/task", "episode_id": "ep0"})
                if self.path == "/admin/status":
                    if self.headers.get("X-ARC-Admin") != ADMIN_TOKEN:
                        return self._send(403, {"ok": False, "error": "bad admin token"})
                    return self._send(200, {"ok": True, "n_calls": fake.i})
                return self._send(404, {"ok": False, "text": f"unknown path {self.path}"})

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                args = json.loads(self.rfile.read(n) or b"{}")
                if not self.path.startswith("/tool/"):
                    return self._send(404, {"ok": False, "text": "unknown path"})
                tool = self.path[len("/tool/"):]
                return self._send(*fake.handle(tool, args))

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def handle(self, tool, args):
        if tool == "crash":
            return 500, {"ok": False, "text": "Traceback: boom"}
        if tool == "slow":
            time.sleep(1.5)
            return 200, {"ok": True, "text": "slow done", "images": [], "data": {}}
        if tool not in TOOLS:
            return 404, {"ok": False, "text": f"Unknown tool {tool!r}. Tools: {', '.join(TOOLS)}"}
        self.i += 1
        self.calls.append((tool, args))
        i = self.i
        state = ("TCP (base frame): x=0.412 y=-0.103 z=0.152 m, yaw=0.00 rad | gripper: open (0.080 m) | "
                 "tactile: no contact\nBudget: 188/200 actions left, 37 min wall left, finish attempts left: 3")
        if tool == "get_task_info":
            return 200, {"ok": True, "text": f"[get_task_info #{i}] Task: put the red cube on the blue one.",
                         "images": [], "data": {"call": i}}
        if tool == "probe":
            pts = args.get("points") or []
            lines = [f"  ({u:.0f}, {v:.0f}) -> x=0.400 y=0.000 z=0.020 m" for u, v in pts]
            return 200, {"ok": True, "text": f"[probe #{i}] {args.get('camera')}:\n" + "\n".join(lines),
                         "images": [], "data": {"call": i}}
        if tool in ("move_to", "move_by", "gripper", "go_home") and len(args.get("note") or "") < 3:
            return 200, {"ok": False, "text": f"[{tool} #{i}] REJECTED: note is required (one sentence).",
                         "images": [], "data": {"call": i}}
        if tool == "move_to" and float(args.get("x", 0)) > 0.9:
            return 200, {"ok": False, "text": f"[move_to #{i}] REJECTED: target x=0.95 outside workspace "
                                             f"[0.20, 0.80].", "images": [], "data": {"call": i}}
        if tool == "finish":
            return 200, {"ok": True, "text": f"[finish #{i}] Judge: SUCCESS. Episode over.", "images": [],
                         "data": {"call": i}}
        cams = args.get("cameras") or ["front", "wrist"]
        # images; for move_by deliberately NO data.call (index must come from the text header)
        data = {} if tool == "move_by" else {"call": i}
        return 200, {"ok": True, "text": f"[{tool} #{i}] OK: reached target (pos err 0.004 m).\n{state}\n"
                                         f"Images: {', '.join(cams)}  (pixel grid every 40 px, '+' marks the TCP)",
                     "images": [{"label": c, "png_b64": _frame(c, i)} for c in cams], "data": data}

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _is_png(b: bytes) -> bool:
    return b[:8] == b"\x89PNG\r\n\x1a\n" and PILImage.open(io.BytesIO(b)).size == (160, 120)


# --------------------------------------------------------------------------------------------- tests
def test_client(fake: FakeSim):
    c = SimClient(fake.url, admin_token=ADMIN_TOKEN)
    assert c.health()["ok"] is True
    assert c.wait_ready(timeout_s=2)["task"] == "fake/task"
    r = c.call("observe", cameras=["top"])
    assert r["ok"] and r["images"][0]["label"] == "top" and call_index(r) == fake.i
    r = c.call("nonexistent_tool")
    assert r["ok"] is False and "Unknown tool" in r["text"]          # 404 with protocol body -> returned
    try:
        c.call("crash")
        raise AssertionError("expected SimServerError")
    except SimServerError as e:
        assert "HTTP 500" in str(e) and "boom" in str(e)
    assert c.admin("GET", "/admin/status")["ok"] is True
    try:
        SimClient(fake.url).admin("GET", "status")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
    try:
        SimClient(fake.url, admin_token="wrong").admin("GET", "status")
        raise AssertionError("expected SimServerError (403)")
    except SimServerError as e:
        assert "403" in str(e)
    try:
        SimClient(fake.url, timeout=0.3).call("slow")
        raise AssertionError("expected SimTimeout")
    except SimTimeout as e:
        assert "did not answer" in str(e)
    down = SimClient(f"http://127.0.0.1:{_free_port()}")
    try:
        down.call("observe")
        raise AssertionError("expected SimUnreachable")
    except SimUnreachable as e:   # must not invite the agent to look for the simulator
        assert str(e) == UNREACHABLE_MSG, str(e)
        assert "simulat" not in str(e) and "http" not in str(e)
    # frame naming: index from data, from text header, or next free number
    with tempfile.TemporaryDirectory() as td:
        png = base64.b64encode(b"\x89PNG fake").decode()
        s1 = save_images({"text": "[observe #7] OK", "images": [{"label": "front", "png_b64": png}]}, td)
        s2 = save_images({"text": "no header", "images": [{"label": "a/b c", "png_b64": png}]}, td)
        assert s1[0][1].name == "0007_front.png" and s2[0][1].name == "0008_a_b_c.png", (s1, s2)
    print("SimClient OK")


def _cli(args, cwd, url, expect_rc=None):
    env = dict(os.environ, ARC_SIM_URL=url, PYTHONPATH=str(ROOT))
    env.pop("ARC_FRAMES_DIR", None)
    p = subprocess.run([PY, "-m", "arc.harness.cli", *args], cwd=cwd, env=env, capture_output=True, text=True,
                       timeout=60)
    if expect_rc is not None:
        assert p.returncode == expect_rc, (args, p.returncode, p.stdout, p.stderr)
    return p


def test_cli(fake: FakeSim):
    with tempfile.TemporaryDirectory() as td:
        p = _cli(["get_task_info"], td, fake.url, 0)
        assert "Task: put the red cube" in p.stdout and "Saved:" not in p.stdout

        p = _cli(["observe", "--cameras", "front,wrist"], td, fake.url, 0)
        i = fake.i
        assert fake.calls[-1] == ("observe", {"cameras": ["front", "wrist"]}), fake.calls[-1]
        assert f"Saved: frames/{i:04d}_front.png, frames/{i:04d}_wrist.png" in p.stdout, p.stdout
        for lbl in ("front", "wrist"):
            assert _is_png((Path(td) / "frames" / f"{i:04d}_{lbl}.png").read_bytes())

        _cli(["observe"], td, fake.url, 0)
        assert fake.calls[-1] == ("observe", {"cameras": None})

        p = _cli(["probe", "--camera", "top", "--points", "320,240", "400,200", "--plane-z", "0.05"], td,
                 fake.url, 0)
        assert fake.calls[-1] == ("probe", {"camera": "top", "points": [[320.0, 240.0], [400.0, 200.0]],
                                            "plane_z": 0.05}), fake.calls[-1]
        assert "(400, 200) -> x=0.400" in p.stdout
        _cli(["probe", "--camera", "top", "--points", "[[1, 2]]"], td, fake.url, 0)
        assert fake.calls[-1][1]["points"] == [[1.0, 2.0]]

        p = _cli(["move_to", "--x", "0.4", "--y", "-0.1", "--z", "0.2", "--yaw", "0", "--guarded",
                  "--note", "above the red cube"], td, fake.url, 0)
        assert fake.calls[-1] == ("move_to", {"x": 0.4, "y": -0.1, "z": 0.2, "yaw": 0.0, "gripper": None,
                                              "guarded": True, "note": "above the red cube"}), fake.calls[-1]
        assert "OK: reached target" in p.stdout and "Saved: frames/" in p.stdout

        p = _cli(["move_to", "--x", "0.95", "--y", "0", "--z", "0.2", "--note", "too far"], td, fake.url, 1)
        assert "REJECTED" in p.stdout

        p = _cli(["move_by", "--dz", "-0.05", "--gripper", "close", "--note", "descend and grasp"], td, fake.url, 0)
        assert fake.calls[-1] == ("move_by", {"dx": 0.0, "dy": 0.0, "dz": -0.05, "dyaw": 0.0, "gripper": "close",
                                              "guarded": None, "note": "descend and grasp"})
        assert f"frames/{fake.i:04d}_front.png" in p.stdout     # index parsed from the text header

        _cli(["gripper", "close", "--note", "grasp"], td, fake.url, 0)
        assert fake.calls[-1] == ("gripper", {"command": "close", "note": "grasp"})
        _cli(["gripper", "--command", "open", "--note", "release"], td, fake.url, 0)
        assert fake.calls[-1] == ("gripper", {"command": "open", "note": "release"})
        _cli(["go_home", "--note", "clear the view"], td, fake.url, 0)
        p = _cli(["finish", "success", "--note", "done"], td, fake.url, 0)
        assert "Judge: SUCCESS" in p.stdout and fake.calls[-1] == ("finish", {"status": "success", "note": "done"})

        p = _cli(["observe", "--cameras", "top", "--json"], td, fake.url, 0)
        j = json.loads(p.stdout)
        assert j["ok"] and j["images"] == [{"label": "top", "path": f"frames/{fake.i:04d}_top.png"}]

        # usage errors and server down
        n_before = len(fake.calls)
        p = _cli(["move_to", "--x", "0.4", "--y", "0", "--z", "0.2"], td, fake.url, 2)
        assert "--note" in p.stderr
        _cli(["gripper", "--note", "x"], td, fake.url, 2)
        _cli(["fly"], td, fake.url, 2)
        assert len(fake.calls) == n_before
        p = _cli(["observe"], td, f"http://127.0.0.1:{_free_port()}", 3)
        assert UNREACHABLE_MSG in p.stdout, p.stdout
        p = _cli(["--help"], td, fake.url, 0)
        assert all(t in p.stdout for t in TOOLS)
    print("CLI OK")


async def _mcp_session(url: str, frames_dir: str, cwd: str, fn):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    env = dict(os.environ, ARC_SIM_URL=url, ARC_FRAMES_DIR=frames_dir, PYTHONPATH=str(ROOT))
    params = StdioServerParameters(command=PY, args=["-m", "arc.harness.mcp_server"], env=env, cwd=cwd)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            init = await session.initialize()
            return await fn(session, init)


def test_mcp(fake: FakeSim):
    with tempfile.TemporaryDirectory() as td:
        async def run(session, init):
            assert init.server_info.name == "robot", init.server_info
            assert "ROBOT BASE FRAME" in (init.instructions or "")
            tools = {t.name: t for t in (await session.list_tools()).tools}
            assert sorted(tools) == sorted(TOOLS), sorted(tools)
            for name, t in tools.items():
                assert t.description == TOOL_DOCS[name]
                ro = bool(t.annotations and t.annotations.read_only_hint)
                assert ro == (name in ("get_task_info", "observe", "probe")), (name, t.annotations)
            mt = tools["move_to"].input_schema
            assert sorted(mt["required"]) == ["note", "x", "y", "z"], mt["required"]
            assert set(mt["properties"]) == {"x", "y", "z", "yaw", "gripper", "guarded", "note"}
            assert all(p.get("description") for p in mt["properties"].values())
            mb = tools["move_by"].input_schema
            assert mb["required"] == ["note"], mb["required"]                  # dx/dy/dz/dyaw default to 0
            assert all(mb["properties"][k].get("default") == 0.0 for k in ("dx", "dy", "dz", "dyaw")), mb
            for name, t in tools.items():                                       # note >= 3 chars everywhere
                if "note" in t.input_schema.get("properties", {}):
                    assert t.input_schema["properties"]["note"].get("minLength") == 3, (name, t.input_schema)
            assert tools["probe"].input_schema["properties"]["points"]["maxItems"] == 8
            assert sorted(tools["finish"].input_schema["required"]) == ["note", "status"]

            r = await session.call_tool("observe", {"cameras": ["front", "wrist"]})
            i = fake.i
            assert not r.is_error
            assert [c.type for c in r.content] == ["text", "image", "image"], r.content
            assert r.content[0].text.startswith(f"[observe #{i}] OK")
            assert f"Saved: frames/{i:04d}_front.png, frames/{i:04d}_wrist.png" in r.content[0].text, r.content[0].text
            for c, lbl in zip(r.content[1:], ("front", "wrist")):
                assert c.mime_type == "image/png"
                b = base64.b64decode(c.data)
                assert _is_png(b) and b == (Path(td) / "frames" / f"{i:04d}_{lbl}.png").read_bytes()

            r = await session.call_tool("observe", {})
            assert fake.calls[-1] == ("observe", {"cameras": None})
            r = await session.call_tool("observe", {"cameras": "front, wrist"})    # forgiving string input
            assert fake.calls[-1] == ("observe", {"cameras": ["front", "wrist"]}) and not r.is_error

            r = await session.call_tool("move_to", {"x": 0.4, "y": 0.0, "z": 0.2, "note": "above the cube"})
            assert not r.is_error and len(r.content) == 3 and "OK: reached" in r.content[0].text
            assert fake.calls[-1] == ("move_to", {"x": 0.4, "y": 0.0, "z": 0.2, "yaw": None, "gripper": None,
                                                  "guarded": None, "note": "above the cube"}), fake.calls[-1]

            r = await session.call_tool("move_to", {"x": 0.95, "y": 0.0, "z": 0.2, "yaw": 1.57, "gripper": "open",
                                                    "note": "too far"})
            assert "REJECTED" in r.content[0].text and len(r.content) == 1

            r = await session.call_tool("probe", {"camera": "top", "points": [[320, 240]]})
            assert "(320, 240) -> x=0.400" in r.content[0].text
            r = await session.call_tool("probe", {"camera": "top", "points": "[[10, 20], [30, 40]]"})  # JSON string
            assert fake.calls[-1][1]["points"] == [[10.0, 20.0], [30.0, 40.0]], fake.calls[-1]
            r = await session.call_tool("probe", {"camera": "top", "points": "320,240 400,200"})  # u,v string
            assert fake.calls[-1][1]["points"] == [[320.0, 240.0], [400.0, 200.0]], fake.calls[-1]

            n = len(fake.calls)
            r = await session.call_tool("move_to", {"x": 0.4, "y": 0.0, "z": 0.2})          # note missing
            assert r.is_error and "note" in r.content[0].text and len(fake.calls) == n
            r = await session.call_tool("gripper", {"command": "squeeze", "note": "x"})     # bad enum
            assert r.is_error and len(fake.calls) == n

            r = await session.call_tool("gripper", {"command": "close", "note": "grasp the cube"})
            assert fake.calls[-1] == ("gripper", {"command": "close", "note": "grasp the cube"})
            r = await session.call_tool("move_by", {"dx": 0, "dy": 0, "dz": 0.1, "note": "lift"})
            assert fake.calls[-1][1]["dyaw"] == 0.0 and len(r.content) == 3
            r = await session.call_tool("move_by", {"dz": 0.05, "note": "lift only"})   # template example style
            assert not r.is_error and fake.calls[-1] == ("move_by", {"dx": 0.0, "dy": 0.0, "dz": 0.05, "dyaw": 0.0,
                                                                      "gripper": None, "guarded": None,
                                                                      "note": "lift only"}), fake.calls[-1]
            n = len(fake.calls)
            r = await session.call_tool("go_home", {"note": "ok"})                  # 2 chars: refused locally
            assert r.is_error and len(fake.calls) == n
            r = await session.call_tool("go_home", {"note": "clear view"})
            r = await session.call_tool("get_task_info", {})
            assert "Task:" in r.content[0].text
            r = await session.call_tool("finish", {"status": "success", "note": "done"})
            assert "Judge: SUCCESS" in r.content[0].text
            return True

        assert asyncio.run(_mcp_session(fake.url, "frames", td, run))
        saved = sorted(p.name for p in (Path(td) / "frames").iterdir())
        assert len(saved) >= 9, saved

        # absolute ARC_FRAMES_DIR outside cwd -> absolute paths in the text
        with tempfile.TemporaryDirectory() as td2:
            async def run_abs(session, init):
                r = await session.call_tool("observe", {"cameras": ["top"]})
                return r.content[0].text
            txt = asyncio.run(_mcp_session(fake.url, td2, td, run_abs))
            assert f"Saved: {td2}/{fake.i:04d}_top.png" in txt, txt

    # simulation down: readable error, no crash, server keeps working
    async def run_down(session, init):
        r1 = await session.call_tool("observe", {})
        r2 = await session.call_tool("move_to", {"x": 0.4, "y": 0, "z": 0.2, "note": "test"})
        return r1, r2
    with tempfile.TemporaryDirectory() as td:
        r1, r2 = asyncio.run(_mcp_session(f"http://127.0.0.1:{_free_port()}", "frames", td, run_down))
    for r in (r1, r2):
        assert r.is_error and r.content[0].text == UNREACHABLE_MSG, r.content[0].text
    print("MCP server OK (stdio client: list_tools, schemas, annotations, text+image content, frames, errors)")


def test_docs():
    """Agent-facing tool docs state the current semantics (PARTIAL, one motion per turn, gripper after a contact
    stop, plane_z in any mode, translucent markers, no left/right tactile)."""
    mt = TOOL_DOCS["move_to"]
    assert "PARTIAL" in mt and "costs no action" in mt and "One motion per turn" in mt
    assert "also after a guarded contact stop" in mt and "not after a PARTIAL move" in mt
    assert "omitted components are 0" in TOOL_DOCS["move_by"]
    assert "any mode" in TOOL_DOCS["probe"] and "translucent" in TOOL_DOCS["probe"]
    assert "Plane mode only" not in PARAM_DOCS["plane_z"] and "any probe mode" in PARAM_DOCS["plane_z"]
    assert "after all actions are used up" in TOOL_DOCS["finish"]
    tmpl = (ROOT / "harness" / "template" / "AGENTS.md").read_text()
    for needle in ("PARTIAL", "One motion per turn", "costs no action", "one finger touching", "go_home",
                   "released and resting", "plane_z", "invisible to the depth probe"):
        assert needle in tmpl, needle
    assert "left/right" not in tmpl
    print("docs OK")


def main() -> int:
    fake = FakeSim()
    failed = 0
    try:
        for t in (test_client, test_cli, test_mcp, test_docs):
            try:
                t(fake) if t is not test_docs else t()
            except Exception:   # noqa: BLE001
                failed += 1
                import traceback
                print(f"FAIL {t.__name__}")
                traceback.print_exc()
    finally:
        fake.close()
    print(f"{4 - failed}/4 harness I/O tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
