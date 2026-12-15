"""Video recording (people-only): server --record and the trace replay. Run: MUJOCO_GL=egl .venv/bin/python tests/test_recorder.py"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from arc.server.runtime import SimRuntime  # noqa: E402
from arc.eval import replay  # noqa: E402


def _duration(p: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())


def test_runtime_records_true_time():
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "v.mp4"
        rt = SimRuntime("cube_triple/task1_single_pnp", seed=0, viewer=False, realtime=False)
        rt.start_recording(out, idle_hold_s=None, title="test")
        rt.recorder.set_caption("#1 caption")
        th = threading.Thread(target=rt.run, daemon=True)
        t_start = rt.sim_time                        # reset() already settled the scene for a while
        th.start()
        while rt.sim_time < t_start + 1.0:
            time.sleep(0.05)
        rt.request_stop()
        th.join(10)
        rt.close()
        d = _duration(out)
        assert 0.9 <= d <= 1.5, d                    # idle footage kept: about 1 s of sim time


def test_idle_footage_is_cut():
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "v.mp4"
        rt = SimRuntime("cube_triple/task1_single_pnp", seed=0, viewer=False, realtime=False)
        rt.start_recording(out, idle_hold_s=0.2)
        th = threading.Thread(target=rt.run, daemon=True)
        t_start = rt.sim_time                        # reset() already settled the scene for a while
        th.start()
        while rt.sim_time < t_start + 1.0:
            time.sleep(0.05)
        rt.request_stop()
        th.join(10)
        rt.close()
        assert _duration(out) <= 0.5


def test_replay_outcome_parser():
    assert replay._outcome("[move_to #3] OK: reached target") == "OK"
    assert replay._outcome("[move_to #3] PARTIAL: the target is 0.2 m away") == "PARTIAL"
    assert replay._outcome("[move_by #9] STOPPED (guarded): a finger touched") == "STOPPED"
    assert replay._outcome("Judge: SUCCESS. Episode over.") == "SUCCESS"


def main() -> int:
    if shutil.which("ffmpeg") is None:
        print("SKIP: ffmpeg not installed")
        return 0
    tests = [test_runtime_records_true_time, test_idle_footage_is_cut, test_replay_outcome_parser]
    failed = 0
    for t in tests:
        t0 = time.time()
        try:
            t()
            print(f"PASS {t.__name__} ({time.time() - t0:.1f} s)", flush=True)
        except Exception:
            failed += 1
            import traceback
            print(f"FAIL {t.__name__}\n{traceback.format_exc()}", flush=True)
    print(f"\n{len(tests) - failed}/{len(tests)} recorder tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
