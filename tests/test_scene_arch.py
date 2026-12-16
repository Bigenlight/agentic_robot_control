"""Tests for the arch family (bars -> pillars + beam) and the `tilt` option it enables in move_to.

Run:  MUJOCO_GL=egl .venv/bin/python tests/test_scene_arch.py [n_seeds]
The scripted builder uses only the agent's tools (poses come from the simulator state), so it shows that the tasks
can be solved within the harness limits.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from arc.robots.base import (quat_wxyz_to_mat, tilted_quat, topdown_quat, yaw_of_tcp,  # noqa: E402
                             yaw_tilt_of_tcp)
from arc.scenes import arch  # noqa: E402
from arc.scenes.registry import list_tasks, make_task  # noqa: E402

TASKS = ("arch/task1_standing", "arch/task2_lying")
H, B = arch.PILLAR_LEN, arch.BAR_HALF


def _setup(name, seed=0):
    t = make_task(name)
    m = t.build_model()
    d = mujoco.MjData(m)
    t.reset(m, d, np.random.default_rng(seed))
    mujoco.mj_step(m, d, t.settle_steps())
    return t, m, d


def _put(t, m, d, color, pos, yaw=0.0, standing=False, settle=0):
    a = t._get_ids(m)["bar_qpos_adr"][arch.BARS.index(color)]
    d.qpos[a:a + 3], d.qpos[a + 3:a + 7] = pos, arch._bar_quat(yaw, standing)
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    if settle:
        mujoco.mj_step(m, d, settle)


def test_registry_and_gating():
    assert set(TASKS) <= set(list_tasks())
    for n in list_tasks():
        assert make_task(n).allow_tilt == n.startswith("arch/"), n
    for n in TASKS:
        t = make_task(n)
        assert not any(ch.isdigit() for ch in t.instruction + t.max_finish_hint), "no numbers in the instruction"


def test_orientation_roundtrip():
    spec = make_task(TASKS[0]).robot()
    for yaw in (-2.0, 0.0, 0.7, 3.0):
        assert np.allclose(np.abs(tilted_quat(spec, yaw, 0.0) @ topdown_quat(spec, yaw)), 1.0)
        for tilt in (-1.57, -0.4, 0.0, 0.9, 1.57):
            R = quat_wxyz_to_mat(tilted_quat(spec, yaw, tilt))
            y, t = yaw_tilt_of_tcp(spec, R)
            assert abs(math.remainder(y - yaw, 2 * math.pi)) < 1e-6 and abs(t - tilt) < 1e-6
            if tilt == 0.0:
                assert abs(math.remainder(yaw_of_tcp(spec, R) - yaw, 2 * math.pi)) < 1e-6
            # same grasp: (yaw + pi, -tilt) has the same approach and the same closing line
            R2 = quat_wxyz_to_mat(tilted_quat(spec, yaw + math.pi, -tilt))
            assert np.allclose(R[:, 2], R2[:, 2]) and np.allclose(R[:, 1], -R2[:, 1])
    R = quat_wxyz_to_mat(tilted_quat(spec, 0.0, math.pi / 2))
    assert np.allclose(R[:, 2], [-1, 0, 0], atol=1e-9), "positive tilt at yaw 0: fingertips toward the robot"


def test_reset_many_seeds():
    for n in TASKS:
        t = make_task(n)
        m = t.build_model()
        d = mujoco.MjData(m)
        for seed in range(60):
            t.reset(m, d, np.random.default_rng(seed))
            q0 = d.qpos.copy()
            t.reset(m, d, np.random.default_rng(seed))
            assert np.array_equal(q0, d.qpos), "reset is not deterministic"
            mujoco.mj_step(m, d, t.settle_steps())
            j = t.judge(m, d)
            assert not j.success and j.progress == (2 / 3 if t.pillars_standing else 0.0), (n, seed, j)
            assert all(b["at_rest"] and b["touching"] == ["table"] for b in j.details["bars"].values()), (n, seed, j)


def test_judge():
    t, m, d = _setup("arch/task2_lying")

    def build(gap=0.08, yaw=0.0, dx=0.0, settle=400, beam_yaw=math.pi / 2, beam_dy=0.0):
        y = gap / 2 + B
        _put(t, m, d, "red", [0.4, y, H / 2], yaw, True)
        _put(t, m, d, "blue", [0.4 + dx, -y, H / 2], yaw, True)
        _put(t, m, d, "orange", [0.4, beam_dy, H + B + 0.0005], beam_yaw, settle=settle)
        return t.judge(m, d)

    assert build().success, t.judge(m, d).details
    assert build(gap=0.05, yaw=0.3).success
    assert not build(gap=0.02).success, "pillars almost touching: no opening"
    # beam on one pillar only / on the table / pillars lying / beam standing
    build()
    _put(t, m, d, "blue", [0.5, -0.25, H / 2], 0, True)
    assert not t.judge(m, d).success
    mujoco.mj_step(m, d, 1500)
    assert not t.judge(m, d).success
    build()
    _put(t, m, d, "orange", [0.5, 0.0, B], settle=200)
    j = t.judge(m, d)
    assert not j.success and abs(j.progress - 2 / 3) < 1e-9
    _put(t, m, d, "red", [0.40, 0.06, B], math.pi / 2)
    _put(t, m, d, "blue", [0.40, -0.08, B], math.pi / 2)
    _put(t, m, d, "orange", [0.40, 0.0, 3 * B + 0.0005], math.pi / 2, settle=300)
    assert not t.judge(m, d).success and t.judge(m, d).progress == 0, "a flat pile is not an arch"
    # moving beam
    assert build().success
    d.qvel[t._get_ids(m)["bar_dof_adr"][2]] = 0.2
    assert not t.judge(m, d).success, "still moving"


class Builder:
    """Builds the arch through the agent tools; `state()` reads the bars from the simulator (privileged)."""

    def __init__(self, name, seed):
        from test_server import _inproc
        self.rt, self.call, self.close = _inproc(name, one_motion_per_turn=False)
        self.rt.reset(seed)
        self.ids = self.rt.task._get_ids(self.rt.model)
        self.n = 0

    def bar(self, color):
        s = self.rt.snapshot()
        a = self.ids["bar_qpos_adr"][arch.BARS.index(color)]
        u = quat_wxyz_to_mat(s.qpos[a + 3:a + 7])
        return s.qpos[a:a + 3].copy(), u

    def to(self, x, y, z, strict=True, **kw):
        for _ in range(8):
            r = self.call("move_to", x=float(x), y=float(y), z=float(z), note="scripted step", **kw)
            self.n += 1
            if not r["ok"]:
                raise AssertionError(r["text"].splitlines()[0])
            if not r["data"]["outcome"]["partial"]:
                break
        if strict:
            assert r["data"]["outcome"]["status"] == "done", r["text"].splitlines()[0]
        return r

    def pick(self, color):
        p, R = self.bar(color)
        standing = abs(R[2, 0]) > 0.7
        ax = R[:, 1] if standing else R[:, 0]
        yaw = math.remainder(math.atan2(ax[1], ax[0]), math.pi / 2 if standing else math.pi)
        z = H - 0.025 if standing else B
        self.to(p[0], p[1], 0.20, yaw=yaw)
        self.to(p[0], p[1], z, yaw=yaw)
        r = self.call("gripper", command="close", note="grasp the bar")
        assert r["data"]["tactile"]["holding"], r["text"]
        self.to(p[0], p[1], 0.20 + (z - B))
        return standing

    def pillar(self, color, x, y):
        standing = self.pick(color)
        if standing:
            self.to(x, y, 0.24, yaw=0.0)
            self.to(x, y, H - 0.027, strict=False, guarded=True)
            self.call("gripper", command="open", note="release the pillar")
            self.to(x, y, 0.24)
            return
        self.to(x, y, 0.20, yaw=0.0)
        self.to(x, y, 0.20, yaw=0.0, tilt=math.pi / 2)
        self.to(x, y, H / 2 - 0.004, strict=False, guarded=True)
        self.call("gripper", command="open", note="release the pillar")
        self.to(min(x + 0.10, 0.6), y, H / 2 + 0.01)
        self.to(min(x + 0.10, 0.6), y, 0.25)
        self.call("go_home", note="back to straight down")

    def footprint(self, color):
        """Points along the bar's axis (table plane)."""
        p, R = self.bar(color)
        half = arch.LENGTHS[arch.BARS.index(color)] / 2
        return np.array([p[:2] + k * half * R[:2, 0] for k in np.linspace(-1, 1, 9)])

    def free_site(self):
        """Centre (x, y) of a free spot for an arch along y: best clearance to all bars as they lie now."""
        pts = np.vstack([self.footprint(c) for c in arch.BARS])
        best = None
        for x in np.arange(0.34, 0.425, 0.02):      # farther out a horizontal hand no longer reaches
            for y in np.arange(-0.18, 0.181, 0.02):
                line = np.array([[x, y + k] for k in np.linspace(-0.13, 0.13, 9)])
                c = float(np.min(np.linalg.norm(line[:, None] - pts[None], axis=2)))
                if best is None or c > best[0]:
                    best = (c, float(x), float(y))
        return best

    def build(self):
        clear, x, y = self.free_site()
        if clear < 0.07:                      # no room: put the beam at the edge first, then look again
            self.pick("orange")
            pts = np.vstack([self.footprint(c) for c in ("red", "blue")])
            ey = max((-0.30, 0.30), key=lambda v: np.min(np.linalg.norm(pts - [0.45, v], axis=1)))
            self.to(0.45, ey, 0.20, yaw=0.0)
            self.to(0.45, ey, B + 0.002, strict=False, guarded=True)
            self.call("gripper", command="open", note="park the beam")
            self.to(0.45, ey, 0.20)
            clear, x, y = self.free_site()
        self.site = (round(clear, 3), round(x, 2), round(y, 2))
        self.pillar("red", x, y + 0.06)
        self.pillar("blue", x, y - 0.06)
        self.pick("orange")
        self.to(self.bar("orange")[0][0], self.bar("orange")[0][1], 0.26)
        self.to(x, y, 0.26, yaw=math.pi / 2)
        self.to(x, y, H + B - 0.003, strict=False, guarded=True)
        self.call("gripper", command="open", note="release the beam")
        self.to(x, y, 0.28)
        return self.call("finish", status="success", note="the arch stands")


def test_scripted_build(n_seeds: int = 3):
    fails = []
    for name in TASKS:
        for seed in range(n_seeds):
            b = Builder(name, seed)
            b.site = None
            try:
                r = b.build()
                info = b.rt.judge_now().details
                assert r["ok"], (r["text"], info)
                print(f"    {name} seed {seed}: built with {b.n} moves, gap {info['pillar_gap_m']} m")
            except AssertionError as e:
                fails.append(f"{name} seed {seed} (site {b.site}): {e}")
                print("    FAILED", fails[-1][:600])
            finally:
                b.close()
    assert not fails, f"{len(fails)} of {2 * n_seeds} builds failed"


def test_tilt_rejections_and_other_scenes():
    b = Builder("arch/task2_lying", 0)
    try:
        info = b.call("get_task_info")["text"]
        assert "TILT (only in this scene" in info and "top-down grasps only" not in info
        b.to(0.45, 0.0, 0.20, yaw=0.0)
        r = b.call("move_to", x=0.45, y=0.0, z=0.08, yaw=0.0, tilt=-1.57, note="the arm would hit the table")
        assert not r["ok"] and r["data"].get("rejected") == "ik" and "Rejected" in r["text"], r["text"]
        assert not b.call("move_to", x=0.45, y=0.0, z=0.2, tilt=2.5, note="too much tilt")["ok"]
        r = b.to(0.45, 0.0, 0.20, tilt=1.2)
        assert abs(r["data"]["tcp"]["tilt"] - 1.2) < 0.03 and "tilt=1.2" in r["text"], r["text"]
        r = b.call("move_by", dz=0.03, note="keeps the tilt")
        assert r["ok"] and abs(r["data"]["tcp"]["tilt"] - 1.2) < 0.03, r["text"]
        r = b.call("go_home", note="tilt back to zero")
        assert r["ok"] and abs(r["data"]["tcp"]["tilt"]) < 0.02, r["text"]
    finally:
        b.close()
    from test_server import _inproc
    _, call, close = _inproc("cube_triple/task1_single_pnp", one_motion_per_turn=False)
    try:
        assert "tilt" not in call("get_task_info")["text"].lower()
        r = call("move_to", x=0.4, y=0.0, z=0.2, tilt=0.5, note="no tilt in this scene")
        assert not r["ok"] and "unknown argument" in r["text"], r["text"]
        assert "tilt" not in call("observe")["data"]["tcp"]
    finally:
        close()


def main() -> int:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    tests = [test_registry_and_gating, test_orientation_roundtrip, test_reset_many_seeds, test_judge,
             test_tilt_rejections_and_other_scenes, lambda: test_scripted_build(n)]
    failed = 0
    for t in tests:
        name = getattr(t, "__name__", "") if t.__name__ != "<lambda>" else "test_scripted_build"
        try:
            t()
            print(f"PASS {name}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc()
            print(f"FAIL {name}: {e}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
