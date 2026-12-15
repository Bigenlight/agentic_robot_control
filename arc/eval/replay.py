"""Replay a finished run's robot actions in a fresh sim and record an MP4 (no model is called, costs nothing).

    .venv/bin/python -m arc.eval.replay runs/<run_id> [--out video.mp4] [--idle-s 0.4] [--viewer]

Reads `result.json` (task, seed, profile, model) and `trace.jsonl` (the agent's tool calls, in order), starts a
headless server with `--record`, and re-sends every motion / gripper / go_home / finish call with the same
arguments (observe / probe / get_task_info change nothing and are skipped). The sim is deterministic, but the
idle time between actions differs from the live run, so a contact-sensitive step can occasionally come out
differently: each reply's outcome word (OK / PARTIAL / STOPPED / BLOCKED / REJECTED...) is compared with the
original and mismatches are reported.

The video's caption shows each call and the agent's note; idle stretches are cut to `--idle-s` seconds, so the
video shows the robot's motion, not the model's thinking time (that is in result.json / the report).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from arc.harness.client import SimClient

REPO_ROOT = Path(__file__).resolve().parents[2]
REPLAYED = ("move_to", "move_by", "gripper", "go_home", "finish")
OUTCOME_RE = re.compile(r"\]\s*([A-Z][A-Z ]+?)[:(.]")


def _outcome(text: str) -> str:
    first = (text or "").splitlines()[0] if text else ""
    m = OUTCOME_RE.search(first)
    if m:
        return m.group(1).strip()
    return "SUCCESS" if "SUCCESS" in first else "NOT COMPLETE" if "NOT complete" in first else first[:30]


def replay(run_dir: Path, out: Path, idle_s: float = 0.4, viewer: bool = False, think_s: float = 0.45) -> dict:
    res = json.loads((run_dir / "result.json").read_text())
    rows = [json.loads(line) for line in (run_dir / "trace.jsonl").read_text().splitlines() if line.strip()]
    calls = [r for r in rows if r.get("tool") in REPLAYED]
    task, seed, profile = res["task"], int(res.get("seed") or 0), res.get("profile") or "default"
    title = f"{res.get('client', '')} {res.get('model_resolved') or res.get('model', '')} ({res.get('effort') or '-'})" \
            f"  |  {task}  seed {seed}  |  replay"
    token = secrets.token_hex(16)
    env = dict(os.environ, ARC_ADMIN_TOKEN=token)
    if not viewer:
        env.setdefault("MUJOCO_GL", "egl")
    tmp_run = Path(os.environ.get("TMPDIR", "/tmp")) / f"arc_replay_{secrets.token_hex(4)}"
    cmd = [sys.executable, "-m", "arc.server", "--task", task, "--seed", str(seed), "--profile", profile,
           "--port", "0", "--run-dir", str(tmp_run), "--record", str(out), "--record-idle-s", str(idle_s),
           "--record-title", title]
    if not viewer:
        cmd += ["--no-viewer", "--no-realtime"]
    proc = subprocess.Popen(cmd, cwd=REPO_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            start_new_session=True)
    url = None
    log_lines = []
    for line in proc.stdout:
        log_lines.append(line)
        m = re.search(r"ready on (http://\S+)", line)
        if m:
            url = m.group(1)
            break
    if url is None:
        raise RuntimeError("server did not start:\n" + "".join(log_lines[-20:]))
    client = SimClient(url)
    mismatches = []
    try:
        for r in calls:
            time.sleep(think_s)                       # one_motion_per_turn: a "turn" between motions
            args = {k: v for k, v in (r.get("args") or {}).items()}
            reply = client.call(r["tool"], **args)
            a, b = _outcome(r.get("text", "")), _outcome(reply.get("text", ""))
            if a != b:
                mismatches.append({"i": r.get("i"), "tool": r["tool"], "original": a, "replay": b})
            print(f"  {r['tool']:8s} {str(args.get('note') or '')[:60]:60s} {b}"
                  + (f"   (original: {a})" if a != b else ""), flush=True)
        time.sleep(1.0)
    finally:
        try:
            req = urllib.request.Request(url + "/admin/shutdown", method="POST", headers={"X-ARC-Admin": token})
            urllib.request.urlopen(req, timeout=10).read()
        except Exception:
            os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=180)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
    return {"video": str(out), "n_replayed": len(calls), "mismatches": mismatches,
            "original": {k: res.get(k) for k in ("success", "time_to_success_s", "wall_time_s", "n_actions",
                                                 "n_agent_tool_calls")}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m arc.eval.replay", description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="default: <run_dir>/replay.mp4")
    ap.add_argument("--idle-s", type=float, default=0.4, help="idle footage kept after each motion (s)")
    ap.add_argument("--viewer", action="store_true", help="also show the MuJoCo viewer while replaying (real time)")
    a = ap.parse_args(argv)
    out = (a.out or a.run_dir / "replay.mp4").resolve()
    summary = replay(a.run_dir.resolve(), out, a.idle_s, a.viewer)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
