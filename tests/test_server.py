"""Integration tests for the ARC sim server (arc/server). Run: `.venv/bin/python tests/test_server.py`.

Each test starts `python -m arc.server ... --no-viewer --no-realtime --port 0` in a subprocess and drives it
over HTTP. The scripted "solver" is privileged (it reads object positions from /admin/status) but moves the
robot ONLY through the agent tools. Unit tests of pure helpers run in-process (no MuJoCo import).
"""
from __future__ import annotations

import base64
import json
import math
import os
import select
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

RESULTS: dict[str, object] = {}   # numbers printed at the end (latency, probe error, ...)
STEP_M = 0.14                     # scripted solver step (< default max_translation_m 0.15)


# =============================================================================================== helpers
class Server:
    """Headless server subprocess on a free port; use as a context manager."""

    def __init__(self, task: str, *, seed: int = 0, profile: str = "default", timeout_s: float = 90.0):
        self.run_dir = Path(tempfile.mkdtemp(prefix="arc_test_server_"))
        self.stderr_path = self.run_dir.parent / (self.run_dir.name + ".stderr")
        cmd = [sys.executable, "-m", "arc.server", "--task", task, "--seed", str(seed), "--profile", profile,
               "--port", "0", "--run-dir", str(self.run_dir), "--no-viewer", "--no-realtime"]
        self._stderr = open(self.stderr_path, "w")
        self.proc = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=self._stderr, text=True)
        t0 = time.time()
        line = ""
        while time.time() - t0 < timeout_s:
            if self.proc.poll() is not None:
                break
            r, _, _ = select.select([self.proc.stdout], [], [], 0.5)
            if r:
                line = self.proc.stdout.readline()
                break
        if not line.startswith("ARC server ready on http://127.0.0.1:"):
            self.kill()
            raise RuntimeError(f"server did not start (got {line!r}); stderr:\n{self.stderr_path.read_text()[-3000:]}")
        self.startup_s = time.time() - t0
        self.url = line.split()[4]
        assert line.strip().endswith(f"task={task}"), line
        self.token = (self.run_dir / "admin_token").read_text().strip()

    def _req(self, method: str, path: str, body=None, headers=None) -> tuple[int, dict]:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.url + path, data=data, method=method, headers=headers or {})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            return e.code, json.load(e)

    def call(self, tool: str, **args) -> dict:
        status, resp = self._req("POST", f"/tool/{tool}", args)
        assert status == 200, (status, resp)
        assert set(resp) == {"ok", "text", "images", "data"}, resp.keys()
        return resp

    def admin(self, method: str, path: str, body=None) -> dict:
        status, resp = self._req(method, path, body, {"X-ARC-Admin": self.token})
        assert status == 200, (status, resp)
        return resp

    def objects(self) -> dict[str, np.ndarray]:
        return {k: np.asarray(v) for k, v in self.admin("GET", "/admin/status")["objects_base"].items()}

    def trace(self) -> list[dict]:
        return [json.loads(ln) for ln in (self.run_dir / "trace.jsonl").read_text().splitlines()]

    def episode(self) -> dict:
        return json.loads((self.run_dir / "episode.json").read_text())

    def kill(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait(5)
        self._stderr.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.proc.poll() is None:
            try:
                self.admin("POST", "/admin/shutdown")
                assert self.proc.wait(15) == 0, "server exit code != 0"
            except Exception:
                self.kill()
                raise
        self._stderr.close()
        if exc[0] is None:
            shutil.rmtree(self.run_dir, ignore_errors=True)
            self.stderr_path.unlink(missing_ok=True)
        else:
            print(f"  (kept {self.run_dir} and {self.stderr_path} for debugging)")


def tcp_of(resp: dict) -> np.ndarray:
    t = resp["data"]["tcp"]
    return np.array([t["x"], t["y"], t["z"]])


def goto(srv: Server, target, *, yaw=None, note="scripted move", **kw) -> dict:
    """Straight-line move to `target` split into steps <= STEP_M (only move_to calls)."""
    target = np.asarray(target, float)
    cur = tcp_of(srv.call("observe", cameras=["top"]))
    n = max(1, math.ceil(np.linalg.norm(target - cur) / STEP_M))
    resp = None
    for k in range(1, n + 1):
        p = cur + (target - cur) * k / n
        resp = srv.call("move_to", x=p[0], y=p[1], z=p[2], yaw=yaw, note=note, **(kw if k == n else {}))
        assert resp["ok"], resp["text"]
    return resp


def project(cal: dict, p) -> tuple[float, float]:
    """Base-frame point -> pixel with a calibration dict from get_task_info data (OpenCV convention)."""
    R, t = np.asarray(cal["R_base_cam"]), np.asarray(cal["t_base_cam"])
    pc = R.T @ (np.asarray(p, float) - t)
    return cal["fx"] * pc[0] / pc[2] + cal["cx"], cal["fy"] * pc[1] / pc[2] + cal["cy"]


def decode_png_size(b64: str) -> tuple[int, int]:
    raw = base64.b64decode(b64)
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    return int.from_bytes(raw[16:20], "big"), int.from_bytes(raw[20:24], "big")


# =============================================================================================== unit tests
def test_profile_merge():
    from arc.server.profile import deep_merge, load_profile

    d = load_profile("default")
    s = load_profile("strict")
    assert d.name == "default" and s.name == "strict"
    assert s.action.max_translation_m == 0.05 and s.action.max_rotation_rad == 0.35
    assert s.perception.probe == "plane"
    assert s.action.tcp_speed_mps == d.action.tcp_speed_mps          # inherited
    assert d.perception.grid == 80
    assert deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"c": 3}}) == {"a": {"b": 1, "c": 3}}
    try:
        load_profile("no_such_profile")
        raise AssertionError("expected FileNotFoundError")
    except FileNotFoundError:
        pass


def test_parse_args_and_yaw():
    from arc.server.tools import ArgError, normalize_yaw, parse_args

    a = parse_args("move_to", {"x": 0.4, "y": "0.1", "z": 0.2, "note": "go above the cube"})
    assert a.y == 0.1 and a.yaw is None and a.gripper is None and a.guarded is None
    a = parse_args("move_by", {"dz": -0.02, "gripper": "CLOSE", "guarded": "true", "note": "grasp"})
    assert (a.dx, a.dz, a.gripper, a.guarded) == (0.0, -0.02, "close", True)
    assert parse_args("probe", {"camera": "top", "points": [10, 20]}).points == [(10.0, 20.0)]
    assert parse_args("observe", {"cameras": "front, wrist"}).cameras == ["front", "wrist"]
    for tool, bad, msg in [
        ("move_to", {"x": 0.4, "y": 0, "z": 0.2}, "note"),
        ("move_to", {"x": "abc", "y": 0, "z": 0.2, "note": "xyz"}, "must be a number"),
        ("move_to", {"x": True, "y": 0, "z": 0.2, "note": "xyz"}, "must be a number"),
        ("move_to", {"x": float("nan"), "y": 0, "z": 0.2, "note": "xyz"}, "finite"),
        ("move_by", {"dx": 0.1, "speed": 2, "note": "xyz"}, "unknown argument"),
        ("gripper", {"command": "squeeze", "note": "xyz"}, "must be one of"),
        ("probe", {"camera": "top", "points": [[1, 2]] * 9}, "1-8"),
        ("finish", {"status": "done", "note": "xyz"}, "must be one of"),
        ("move_to", [1, 2, 3], "JSON object"),
        ("move_to", {"x": 10 ** 400, "y": 0, "z": 0.2, "note": "xyz"}, "out of range"),
    ]:
        try:
            parse_args(tool, bad)
            raise AssertionError(f"expected ArgError for {tool} {bad}")
        except ArgError as e:
            assert msg in str(e), (msg, str(e))
    # parallel-gripper symmetry: closest equivalent modulo pi
    assert abs(normalize_yaw(math.pi, 0.0)) < 1e-12
    assert abs(normalize_yaw(1.0 + math.pi, 1.0) - 1.0) < 1e-12
    assert abs(normalize_yaw(-1.4, 1.0) - (math.pi - 1.4)) < 1e-12
    for req in np.linspace(-7, 7, 29):
        for cur in (-2.5, 0.0, 0.7, 3.0):
            y = normalize_yaw(req, cur)
            assert abs(y - cur) <= math.pi / 2 + 1e-9 and abs(math.sin(y - req)) < 1e-9


# =============================================================================================== server tests
def test_tabletop_pick_place_finish_trace():
    """Full episode on tabletop/apple_in_bowl: info, observe latency, rejections, probe, failed finish,
    privileged scripted pick-and-place through the agent tools, successful finish, trace + episode.json,
    episode-over replies, admin reset."""
    with Server("tabletop/apple_in_bowl", seed=0) as srv:
        RESULTS["startup_s (tabletop, headless)"] = round(srv.startup_s, 2)
        h = srv._req("GET", "/health")[1]
        assert h["ok"] and h["task"] == "tabletop/apple_in_bowl" and h["episode_id"]
        from arc.harness.client import SimClient                               # W5's client works against us
        client = SimClient(srv.url, admin_token=srv.token)
        assert client.wait_ready(10)["episode_id"] == h["episode_id"]
        assert client.admin("GET", "/admin/status")["episode"]["n_actions"] == 0
        assert srv._req("GET", "/admin/status")[0] == 403                   # admin needs the token
        assert srv.episode()["first_call_at"] is None                         # clock not started yet

        info = srv.call("get_task_info")
        assert info["ok"] and "TASK" in info["text"] and "apple" in info["text"].lower()
        assert info["images"] == []
        cams = info["data"]["cameras"]
        assert {"front", "top", "wrist"} <= set(cams) and cams["wrist"]["moving"] and not cams["top"]["moving"]
        leak = json.dumps(info).lower()
        assert "objects_base" not in leak and "details" not in leak and '"bowl"' not in leak
        assert srv.episode()["first_call_at"] is not None

        # ---- observe: images + state text + latency
        obs = srv.call("observe")
        assert obs["ok"] and [im["label"] for im in obs["images"]] == ["front", "top", "wrist"]
        assert all(decode_png_size(im["png_b64"]) == (640, 480) for im in obs["images"])
        lines = obs["text"].splitlines()
        assert lines[0].startswith("[observe #2]")
        assert lines[1].startswith("TCP (base frame): x=") and "| gripper: open (0.080 m) | tactile: no contact" in lines[1]
        assert lines[2].startswith("Budget: 200/200 actions left,") and "finish attempts left: 3" in lines[2]
        assert lines[3] == "Images: front, top, wrist  (pixel grid every 80 px, '+' marks the TCP)"
        assert "wrist" in obs["data"]["cameras"]                              # current wrist calibration
        lat = []
        for _ in range(10):
            t0 = time.perf_counter()
            srv.call("observe")
            lat.append(time.perf_counter() - t0)
        RESULTS["observe 3 cams 640x480 round trip ms (median/max)"] = (
            round(1000 * statistics.median(lat)), round(1000 * max(lat)))
        assert statistics.median(lat) < 0.3, lat
        lat1 = []
        for _ in range(10):
            t0 = time.perf_counter()
            srv.call("observe", cameras=["top"])
            lat1.append(time.perf_counter() - t0)
        RESULTS["observe 1 cam round trip ms (median)"] = round(1000 * statistics.median(lat1))
        home = tcp_of(obs)

        # ---- rejections: robot must not move, nothing counts as an action
        n_rej = 0
        for args, expect in [
            (dict(x=0.95, y=0.0, z=0.2), "outside the workspace bounds"),
            (dict(x=home[0] + 0.25, y=home[1], z=home[2]), "limit is 0.150 m per call"),
            (dict(x="far", y=0.0, z=0.2), "must be a number"),
            (dict(x=0.4, y=0.0), "`z` is required"),
        ]:
            r = srv.call("move_to", note="testing a rejection", **args)
            assert not r["ok"] and expect in r["text"] and "The robot did not move." in r["text"], r["text"]
            assert np.allclose(tcp_of(r), home, atol=2e-3)
            n_rej += 1
        r = srv.call("move_by", dx=0.01)                                       # note missing
        assert not r["ok"] and "`note` is required" in r["text"]
        n_rej += 1
        r = srv.call("move_by", dx=0.01, velocity=1, note="unknown arg")
        assert not r["ok"] and "unknown argument(s) velocity" in r["text"]
        n_rej += 1
        r = srv.call("gripper", command="squeeze", note="bad command")
        assert not r["ok"] and "must be one of" in r["text"]
        n_rej += 1
        r = srv.call("observe", cameras=["nope"])
        assert not r["ok"] and "unknown camera" in r["text"]
        r = srv.call("probe", camera="top", points=[[0, 0]] * 9)
        assert not r["ok"] and "1-8" in r["text"]
        r = srv.call("no_such_tool")
        assert not r["ok"] and "Unknown tool" in r["text"]
        assert srv.call("observe", cameras=["top"])["data"]["budget"]["actions_left"] == 200

        # ---- finish too early: judge says no, attempts decrease, episode continues
        r = srv.call("finish", status="success", note="claiming too early")
        assert not r["ok"] and r["text"] == "Judge: the task is NOT complete yet. Finish attempts left: 2. Keep working."

        # ---- probe: apple top seen from the top camera (privileged ground truth)
        obj = srv.objects()
        apple, bowl = obj["apple"], obj["bowl"]
        top_obs = srv.call("observe", cameras=["top"])
        u, v = project(cams["top"], apple + [0, 0, apple[2]])                  # ~top of the apple (radius ~ z)
        r = srv.call("probe", camera="top", points=[[u, v], [5, 5]])
        assert r["ok"] and r["data"]["mode"] == "depth" and r["data"]["source_call"] == top_obs["data"]["call"], r
        p = np.asarray(r["data"]["points"][0]["xyz"])
        assert np.linalg.norm(p[:2] - apple[:2]) < 0.01 and apple[2] < p[2] < 2 * apple[2] + 0.01, (p, apple)
        assert r["data"]["points"][1]["status"] == "ok"                       # table corner
        RESULTS["probe apple top (depth, top cam) xy err mm"] = round(1000 * float(np.linalg.norm(p[:2] - apple[:2])), 1)

        # ---- privileged scripted pick and place, ONLY via agent tools
        r_apple = float(apple[2])
        goto(srv, [apple[0], apple[1], 0.15], yaw=0.0, note="above the apple")
        r = srv.call("move_to", x=apple[0], y=apple[1], z=max(r_apple, 0.02), note="descend around the apple")
        assert r["ok"] and "OK: reached target" in r["text"], r["text"]
        r = srv.call("gripper", command="close", note="grasp the apple")
        assert r["ok"] and r["data"]["tactile"]["holding"], r["text"]
        assert "something is held between the fingers" in r["text"]
        assert 0.02 < r["data"]["gripper"]["opening_m"] < 0.075
        assert [im["label"] for im in r["images"]] == ["front", "top", "wrist"]
        r = srv.call("move_by", dz=0.12, note="lift test: is the apple coming with me?")
        assert r["ok"] and r["data"]["tactile"]["holding"], r["text"]
        assert srv.objects()["apple"][2] > apple[2] + 0.08, "apple was not lifted"
        goto(srv, [bowl[0], bowl[1], 0.15], note="carry the apple over the bowl")
        r = srv.call("move_by", dz=-0.05, gripper="open", note="lower and release into the bowl")
        assert r["ok"] and "Then gripper open" in r["text"], r["text"]
        r = srv.call("move_by", dz=0.08, note="retreat")
        assert r["ok"]
        r = srv.call("finish", status="success", note="the apple is in the bowl")
        assert r["ok"] and r["text"] == "Judge: SUCCESS. Episode over.", (r["text"], srv.admin("GET", "/admin/status"))
        RESULTS["pick-place apple_in_bowl (scripted, tools only)"] = "SUCCESS"

        # ---- after the end every tool says stop
        for tool, args in [("observe", {}), ("move_by", {"dz": 0.01, "note": "more"}), ("get_task_info", {})]:
            r = srv.call(tool, **args)
            assert not r["ok"] and r["text"] == "Episode is over (the judge confirmed success). Stop now.", r["text"]

        # ---- trace + frames + episode.json
        rows = srv.trace()
        assert [row["i"] for row in rows] == list(range(1, len(rows) + 1))
        for row in rows:
            assert {"i", "tool", "args", "ok", "text", "images", "t_wall", "t_rel_s", "t_sim", "judge"} <= set(row)
            for path in row["images"]:
                assert (srv.run_dir / path).is_file(), path
        first_obs = next(row for row in rows if row["tool"] == "observe")
        assert first_obs["images"] == [f"frames/{first_obs['i']:04d}_{lbl}.png" for lbl in ("front", "top", "wrist")]
        # frames are byte-identical to what was sent
        sent = base64.b64decode(obs["images"][0]["png_b64"])
        assert (srv.run_dir / f"frames/{obs['data']['call']:04d}_front.png").read_bytes() == sent
        assert rows[-4]["judge"]["success"] is True                           # the finish call
        ep = srv.episode()
        assert ep["success"] is True and ep["end_reason"] == "success" and ep["ended_at"]
        assert ep["n_finish_attempts"] == 2 and ep["n_grasp_attempts"] == 1 and ep["n_rejected"] == n_rej
        assert ep["n_actions"] == sum(ep["n_tool_calls"].get(t, 0) for t in ("move_to", "move_by", "gripper", "go_home")) - n_rej
        assert ep["time_to_success_s"] > 0 and ep["first_judge_success_s"] is not None
        assert ep["first_judge_success_s"] <= ep["time_to_success_s"] + 0.5
        assert ep["judge_final"]["success"] is True and "details" in ep["judge_final"]
        assert "observe" in ep["n_tool_calls"] and ep["n_guarded_stops"] == 0
        RESULTS["apple episode: actions / tool calls / time_to_success_s"] = (
            ep["n_actions"], sum(ep["n_tool_calls"].values()), ep["time_to_success_s"])

        # ---- admin reset starts a fresh episode
        old_id = ep["episode_id"]
        rs = srv.admin("POST", "/admin/reset", {"seed": 1})
        assert rs["ok"] and rs["episode_id"] != old_id and rs["seed"] == 1
        assert srv._req("GET", "/health")[1]["episode_id"] == rs["episode_id"]
        assert (srv.run_dir / "episodes" / f"{old_id}.json").is_file()
        r = srv.call("observe")
        assert r["ok"] and "200/200 actions left" in r["text"]
        assert srv.episode()["episode_id"] == rs["episode_id"]


def test_cube_probe_guarded_yaw():
    """cube_triple: probe accuracy against exact cube top faces (depth + plane), wrist-camera probe with the
    calibration of the image the agent saw, yaw normalisation, guarded stop, gripper-after-move."""
    with Server("cube_triple/task1_single_pnp", seed=0) as srv:
        info = srv.call("get_task_info")
        cams = info["data"]["cameras"]
        cubes = {k: v for k, v in srv.objects().items() if k.startswith("object_")}
        assert len(cubes) == 3
        tops = {k: v + [0, 0, 0.02] for k, v in cubes.items()}               # 4 cm cubes resting flat

        # depth probe on the fixed cameras
        errs = []
        for cam in ("top", "front"):
            srv.call("observe", cameras=[cam])
            pts = [list(project(cams[cam], p)) for p in tops.values()]
            r = srv.call("probe", camera=cam, points=pts)
            assert r["ok"], r["text"]
            for res, p in zip(r["data"]["points"], tops.values()):
                assert res["status"] == "ok", res
                errs.append(float(np.linalg.norm(np.asarray(res["xyz"]) - p)))
        RESULTS["probe depth err on cube top faces mm (mean/max, top+front)"] = (
            round(1000 * float(np.mean(errs)), 2), round(1000 * max(errs), 2))
        assert max(errs) < 0.01, errs

        # translucent goal ghosts are hidden in the depth pass: the empty ghost of the misplaced cube reads as table
        judge = srv.admin("GET", "/admin/status")["judge"]["details"]["cubes"]
        empty_goals = [np.asarray(c["goal"]) for c in judge.values() if not c["at_goal"]]
        assert empty_goals
        r = srv.call("probe", camera="front", points=[list(project(cams["front"], g + [0, 0, 0.02])) for g in empty_goals])
        zs = [res["xyz"][2] for res in r["data"]["points"]]
        assert all(z < 0.005 for z in zs), ("probe hit a ghost", zs, r["text"])

        # plane mode (explicit plane_z) on the same pixels of the front camera
        pts = [list(project(cams["front"], p)) for p in tops.values()]
        r = srv.call("probe", camera="front", points=pts, plane_z=0.04)
        assert r["ok"] and r["data"]["mode"] == "plane"
        perr = [float(np.linalg.norm(np.asarray(res["xyz"]) - p)) for res, p in zip(r["data"]["points"], tops.values())]
        RESULTS["probe plane z=0.04 err on cube top faces mm (max)"] = round(1000 * max(perr), 2)
        assert max(perr) < 0.005, perr

        # wrist camera: probe uses the depth + calibration of the LATEST wrist image the agent received
        # (here the one returned by the move_by action), not an older observe and not the live pose
        cube = next(iter(tops.values()))
        goto(srv, [cube[0], cube[1], 0.20], yaw=0.0, note="look down at a cube")
        w_old = srv.call("observe", cameras=["wrist"])
        w = srv.call("move_by", dx=0.03, dyaw=0.4, note="move and rotate; this reply carries a new wrist image")
        assert "wrist" in [im["label"] for im in w["images"]]
        wcal = w["data"]["cameras"]["wrist"]
        assert not np.allclose(wcal["t_base_cam"], w_old["data"]["cameras"]["wrist"]["t_base_cam"])
        srv.call("observe", cameras=["top"])                                   # other cameras do not matter
        r = srv.call("probe", camera="wrist", points=[list(project(wcal, cube))])
        werr = float(np.linalg.norm(np.asarray(r["data"]["points"][0]["xyz"]) - cube))
        RESULTS["probe depth err wrist cam (calib of the latest wrist image) mm"] = round(1000 * werr, 2)
        assert r["data"]["source_call"] == w["data"]["call"] and werr < 0.01, (werr, r["text"])

        # yaw normalisation: pi is equivalent to 0 -> no rotation; 1.0 + pi -> 1.0
        def yaw_close(a, b, tol=0.02):  # equal modulo pi (the IK may use the pi-flipped equivalent)
            return abs(math.sin(a - b)) < tol

        y0 = srv.call("observe", cameras=["top"])["data"]["tcp"]["yaw"]
        r = srv.call("move_to", x=cube[0], y=cube[1], z=0.2, yaw=y0 + math.pi, note="yaw + pi == same grasp")
        assert r["ok"] and abs(r["data"]["tcp"]["yaw"] - y0) < 0.02, r["text"]        # no rotation at all
        r = srv.call("move_to", x=cube[0], y=cube[1], z=0.2, yaw=1.0 + math.pi, note="rotate")
        assert r["ok"] and yaw_close(r["data"]["tcp"]["yaw"], 1.0), r["text"]
        assert abs(r["data"]["outcome"]["target_yaw"] - r["data"]["tcp"]["yaw"]) < 0.02
        r = srv.call("move_by", dyaw=-1.0, note="rotate back")
        assert r["ok"] and yaw_close(r["data"]["tcp"]["yaw"], 0.0), r["text"]

        # guarded descent with closed fingers onto the cube top -> stops on contact
        r = srv.call("gripper", command="close", note="close to touch the cube top with the fingertips")
        assert r["ok"] and r["data"]["gripper"]["opening_m"] < 0.005 and "gripper: closed" in r["text"]
        r = srv.call("move_to", x=cube[0], y=cube[1], z=0.08, note="approach")
        r = srv.call("move_to", x=cube[0], y=cube[1], z=0.02, guarded=True, gripper="open",
                     note="guarded descent onto the cube")
        assert r["ok"] and "STOPPED (guarded)" in r["text"] and "touched an object" in r["text"], r["text"]
        assert "skipped" in r["text"] and r["data"]["outcome"]["status"] == "contact"
        assert set(r["data"]["outcome"]["contact"]) == {"body", "other"}            # no privileged names
        assert 0.035 < r["data"]["tcp"]["z"] < 0.07, r["data"]["tcp"]
        ep = srv.episode()
        assert ep["n_guarded_stops"] == 1 and ep["n_grasp_attempts"] == 1

        # go_home
        r = srv.call("move_by", dz=0.1, note="back up")
        r = srv.call("go_home", note="return home")
        assert r["ok"] and "home pose" in r["text"], r["text"]


def test_strict_profile_plane_probe():
    """strict profile: tighter limits and RGB-only plane probe (default plane = table)."""
    with Server("cube_triple/task1_single_pnp", seed=0, profile="strict") as srv:
        info = srv.call("get_task_info")
        assert "RGB-only" in info["text"] and "at most 0.050 m" in info["text"]
        r = srv.call("move_by", dx=0.08, note="too big for strict")
        assert not r["ok"] and "limit is 0.050 m per call" in r["text"]
        r = srv.call("move_by", dyaw=0.5, note="rotation too big for strict")
        assert not r["ok"] and "exceeds the limit of 0.35 rad" in r["text"]
        r = srv.call("move_by", dx=0.04, dyaw=0.3, note="small step is fine")
        assert r["ok"], r["text"]
        cal = info["data"]["cameras"]["top"]
        srv.call("observe", cameras=["top"])
        table_pt = np.array([0.55, 0.25, 0.0])
        r = srv.call("probe", camera="top", points=[list(project(cal, table_pt))])
        assert r["ok"] and r["data"]["mode"] == "plane" and abs(r["data"]["plane_z"]) < 1e-9
        err = float(np.linalg.norm(np.asarray(r["data"]["points"][0]["xyz"]) - table_pt))
        RESULTS["probe plane (strict, table) err mm"] = round(1000 * err, 3)
        assert err < 0.002, err
        assert srv.episode()["n_rejected"] == 2


def test_episode_end_conditions():
    """max_actions, finish attempts exhausted, give_up, wall-time budget (tiny custom profile via a .yaml path)."""
    prof = Path(tempfile.mkdtemp(prefix="arc_test_prof_")) / "tiny.yaml"
    prof.write_text("name: tiny\nepisode:\n  max_actions: 3\n  max_finish_attempts: 1\n  max_wall_time_s: 3\n")
    try:
        with Server("cube_triple/task1_single_pnp", seed=0, profile=str(prof)) as srv:
            # A: action budget
            for k in range(3):
                r = srv.call("gripper", command="close" if k % 2 == 0 else "open", note="spend the budget")
                assert r["ok"]
            assert "Episode is over (the action budget is used up). Stop now." in r["text"], r["text"]
            r = srv.call("observe")
            assert not r["ok"] and r["text"] == "Episode is over (the action budget is used up). Stop now."
            assert srv.episode()["end_reason"] == "max_actions" and srv.episode()["n_actions"] == 3
            assert srv.episode()["profile"] == "tiny"

            # B: one finish attempt
            srv.admin("POST", "/admin/reset", {"seed": 0})
            r = srv.call("finish", status="success", note="wrong claim")
            assert not r["ok"] and "Finish attempts left: 0" in r["text"] and "Stop now." in r["text"]
            assert srv.episode()["end_reason"] == "finish_attempts_exhausted"

            # C: give up
            srv.admin("POST", "/admin/reset", {"seed": 0})
            r = srv.call("finish", status="give_up", note="cannot do it")
            assert r["ok"] and srv.episode()["end_reason"] == "give_up" and srv.episode()["success"] is False

            # D: wall-time budget (clock starts at the first call; the judge hook closes the episode)
            srv.admin("POST", "/admin/reset", {"seed": 0})
            assert srv.call("observe", cameras=["top"])["ok"]
            time.sleep(3.6)
            assert srv.episode()["end_reason"] == "max_wall_time"                 # ended without a call
            r = srv.call("observe")
            assert not r["ok"] and "wall-time budget is used up" in r["text"]
            # E: admin reset while agent calls are in flight / queued: nothing leaks into the new episode
            import threading
            srv.admin("POST", "/admin/reset", {"seed": 0})
            replies = []
            movers = [threading.Thread(target=lambda: replies.append(
                srv.call("move_by", dz=-0.02, note="racing the reset"))) for _ in range(3)]
            for t in movers:
                t.start()
            time.sleep(0.05)
            new_id = srv.admin("POST", "/admin/reset", {"seed": 0})["episode_id"]
            for t in movers:
                t.join(30)
            assert len(replies) == 3                                              # all answered with HTTP 200
            ep = srv.episode()
            assert ep["episode_id"] == new_id and ep["n_actions"] == 0 and ep["first_call_at"] is None, ep
            archived = [json.loads(p.read_text()) for p in (srv.run_dir / "episodes").glob("*.json")]
            assert len(archived) == 5, [a["end_reason"] for a in archived]          # episodes A-E
            reasons = {a["end_reason"] for a in archived}                          # a reset keeps earlier reasons
            assert {"max_actions", "finish_attempts_exhausted", "give_up", "max_wall_time"} <= reasons, reasons
    finally:
        shutil.rmtree(prof.parent, ignore_errors=True)


def test_finish_feedback_none():
    """finish_feedback: none -> the first success claim is final and the agent is not told the verdict."""
    prof = Path(tempfile.mkdtemp(prefix="arc_test_prof_")) / "nofb.yaml"
    prof.write_text("name: nofb\nepisode:\n  finish_feedback: none\n")
    try:
        with Server("cube_triple/task1_single_pnp", seed=0, profile=str(prof)) as srv:
            r = srv.call("finish", status="success", note="claim without doing anything")
            assert r["ok"] and r["text"] == "Claim recorded. Episode over. Stop now." and "Judge" not in r["text"]
            ep = srv.episode()
            assert ep["end_reason"] == "finish_claimed" and ep["success"] is False and ep["n_finish_attempts"] == 1
            assert not srv.call("observe")["ok"]
    finally:
        shutil.rmtree(prof.parent, ignore_errors=True)


# =============================================================================================== runner
def main() -> int:
    tests = [test_profile_merge, test_parse_args_and_yaw, test_tabletop_pick_place_finish_trace,
             test_cube_probe_guarded_yaw, test_strict_profile_plane_probe, test_episode_end_conditions,
             test_finish_feedback_none]
    only = sys.argv[1:]
    failed = 0
    for t in tests:
        if only and not any(o in t.__name__ for o in only):
            continue
        t0 = time.time()
        try:
            t()
            print(f"PASS {t.__name__} ({time.time() - t0:.1f} s)", flush=True)
        except Exception:
            failed += 1
            import traceback
            print(f"FAIL {t.__name__} ({time.time() - t0:.1f} s)\n{traceback.format_exc()}", flush=True)
    print("\nnumbers:")
    for k, v in RESULTS.items():
        print(f"  {k}: {v}")
    print(f"\n{'ALL PASSED' if not failed else f'{failed} FAILED'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
