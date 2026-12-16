"""ARC simulation server CLI (CONTRACT section 6).

    python -m arc.server --task cube_triple/task2_triple_pnp --seed 0 --profile default \
        --port 8765 --run-dir runs/<id> [--no-viewer] [--no-realtime]

Prints exactly one line "ARC server ready on http://127.0.0.1:<port> task=<task>" to stdout when ready
(logs go to stderr). `--port 0` picks a free port (the ready line shows it). Stop with Ctrl-C, SIGTERM or
POST /admin/shutdown; the process exits via os._exit after cleanup (passive-viewer segfault gotcha).

Admin token: if the environment variable ARC_ADMIN_TOKEN is set (the eval runner generates one) it is used
and NOT written to disk; otherwise (manual runs) a random token is written to <run_dir>/admin_token.
"""
from __future__ import annotations

import argparse
import logging
import os
import re
import secrets
import signal
import sys
import time
from pathlib import Path


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python -m arc.server", description="ARC MuJoCo simulation server")
    ap.add_argument("--task", required=True, help="registry name, e.g. tabletop/apple_in_bowl")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--profile", default="default", help="harness/profiles/<name>.yaml or a .yaml path")
    ap.add_argument("--port", type=int, default=8765, help="0 = pick a free port")
    ap.add_argument("--run-dir", default=None, help="default: runs/<timestamp>_<task>_s<seed>")
    ap.add_argument("--no-viewer", action="store_true", help="headless (EGL rendering, no window)")
    ap.add_argument("--no-realtime", action="store_true",
                    help="run motions as fast as possible (the idle arm is still simulated at real-time pace)")
    ap.add_argument("--record", default=None, metavar="MP4",
                    help="also record an MP4 of the episode (for people; the agent never sees it)")
    ap.add_argument("--record-idle-s", type=float, default=None,
                    help="keep at most this much idle footage after each motion (default: all, i.e. true time)")
    ap.add_argument("--record-title", default="", help="text in the video's top bar")
    ap.add_argument("--log-level", default="INFO")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    # MUJOCO_GL is read when mujoco is imported: glfw shares the display with the viewer, egl is headless.
    os.environ["MUJOCO_GL"] = "egl" if args.no_viewer else "glfw"
    logging.basicConfig(stream=sys.stderr, level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="[arc.server %(asctime)s %(levelname)s] %(message)s", datefmt="%H:%M:%S")
    log = logging.getLogger("arc.server")
    if "mujoco" in sys.modules:
        log.warning("mujoco was imported before arc.server set MUJOCO_GL=%s", os.environ["MUJOCO_GL"])

    try:
        exit_code = _serve(args, log)
    except Exception:
        log.exception("server failed")
        exit_code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)


def _serve(args: argparse.Namespace, log: logging.Logger) -> int:
    # imported here, after MUJOCO_GL is set
    from arc.server.http_api import make_server, serve_in_thread
    from arc.server.profile import load_profile
    from arc.server.runtime import SimRuntime
    from arc.server.tools import ToolService
    from arc.server.trace import TraceWriter

    profile = load_profile(args.profile)
    realtime = bool(profile.episode.realtime) and not args.no_realtime
    run_dir = Path(args.run_dir or Path("runs") / (
        f"{time.strftime('%Y%m%d-%H%M%S')}_{re.sub(r'[^A-Za-z0-9_-]+', '_', args.task)}_s{args.seed}"))
    trace = TraceWriter(run_dir)
    token = os.environ.pop("ARC_ADMIN_TOKEN", "").strip()   # pop: never inherited by anything we start
    # Preferred: ARC_ADMIN_TOKEN_FILE = a file the runner wrote; read it and delete it immediately, so the token is
    # neither on disk nor visible in /proc/<pid>/environ for the rest of the run.
    token_file = os.environ.pop("ARC_ADMIN_TOKEN_FILE", "").strip()
    if token_file and not token:
        try:
            token = Path(token_file).read_text().strip()
        finally:
            Path(token_file).unlink(missing_ok=True)
    token_from_env = bool(token)
    if not token_from_env:
        token = secrets.token_hex(16)
        trace.write_admin_token(token)

    log.info("building task %s (seed %d, profile %s, %s, %s)", args.task, args.seed, profile.name,
             "headless" if args.no_viewer else "viewer", "real-time" if realtime else "fast motions")
    rt = SimRuntime(args.task, seed=args.seed, viewer=not args.no_viewer, realtime=realtime)
    tools = ToolService(rt, profile, trace, task_name=args.task, seed=args.seed)

    try:
        httpd = make_server("127.0.0.1", args.port, tools, token, on_shutdown=rt.request_stop)
    except OSError as e:
        log.error("cannot bind 127.0.0.1:%d: %s", args.port, e)
        rt.close()
        return 2
    port = httpd.server_address[1]

    # warm up the render worker (GL context creation, first-frame cost) before declaring readiness
    snap = rt.snapshot()
    P = profile.perception
    rt.render(snap, [tools.cams[lbl].name for lbl in tools.default_cams], P.image_width, P.image_height)

    # GL contexts strictly one after another: render worker (above), recorder, viewer (see VideoRecorder.wait_ready)
    if args.record:
        rt.start_recording(args.record, idle_hold_s=args.record_idle_s,
                           title=args.record_title or f"{args.task}  seed {args.seed}")
        rt.recorder.wait_ready()
    if not args.no_viewer:
        rt.start_viewer()
    serve_in_thread(httpd)

    def _on_signal(signum, _frame):
        log.info("signal %d: stopping", signum)
        rt.request_stop()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    log.info("run dir: %s (admin token %s)", trace.run_dir,
             "from ARC_ADMIN_TOKEN(_FILE), not kept on disk" if token_from_env else f"in {trace.run_dir / 'admin_token'}")
    print(f"ARC server ready on http://127.0.0.1:{port} task={args.task}", flush=True)
    try:
        rt.run()   # physics loop on the main thread until request_stop()
    finally:
        log.info("shutting down")
        tools.end_for_shutdown()
        httpd.shutdown()
        httpd.server_close()
        rt.close()
        trace.close()
    return 0


if __name__ == "__main__":
    main()
