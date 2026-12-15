"""Tests for the restored OGBench cube-triple scene (UR5e + Robotiq 2F-85 + three 4 cm cubes).

Run:  MUJOCO_GL=egl .venv/bin/python tests/test_scene_cube_triple.py
Writes docs/images/cube_triple_<task>_<cam>.png (seed 0, 640x480).
If the OGBench conda env exists (~/miniconda3/envs/ogbench-render, override with ARC_OGBENCH_PYTHON), the scene is
also compared number-by-number against the original ogbench 1.2.1 environment.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from arc.robots import ur5e_2f85 as ur  # noqa: E402
from arc.robots.base import quat_wxyz_to_mat, topdown_quat, yaw_of_tcp  # noqa: E402
from arc.scenes import cube_triple as ct  # noqa: E402
from arc.scenes.registry import list_tasks, make_task  # noqa: E402

TASK_NAMES = list(ct.TASKS)
IMAGE_DIR = ROOT / "docs" / "images"
SUBSTEPS = 10            # control_dt 0.02 s / timestep 0.002 s
_MODELS: dict = {}


def _setup(task_name: str, seed: int = 0, settle: bool = True):
    task = make_task(f"cube_triple/{task_name}")
    if task_name not in _MODELS:
        _MODELS[task_name] = task.build_model()
    m = _MODELS[task_name]
    d = mujoco.MjData(m)
    task.reset(m, d, np.random.default_rng(seed))
    if settle:
        mujoco.mj_step(m, d, task.settle_steps())
    return task, m, d


def _cube_pos(task, m, d) -> np.ndarray:
    ids = task._get_ids(m)
    return np.array([d.qpos[a:a + 3].copy() for a in ids["cube_qpos_adr"]])


def _pad_centres(m, d):
    return {s: np.mean([d.geom_xpos[m.geom(n).id] for n in names], axis=0) for s, names in ur.PAD_GEOMS.items()}


# ------------------------------------------------------------------------------------------------------------------
def test_assets_and_licenses():
    a = ur.ASSET_DIR
    for rel in ["LICENSES.md", "LICENSE.ogbench", "floor_wall.xml", "cube.xml",
                "universal_robots_ur5e/ur5e.xml", "universal_robots_ur5e/LICENSE",
                "robotiq_2f85/2f85.xml", "robotiq_2f85/LICENSE"]:
        assert (a / rel).is_file(), rel
    assert len(list((a / "universal_robots_ur5e" / "assets").glob("*.obj"))) == 20
    assert len(list((a / "robotiq_2f85" / "assets").glob("*.stl"))) == 8


def test_registry_and_instructions():
    names = [n for n in list_tasks() if n.startswith("cube_triple/")]
    assert names == [f"cube_triple/{t}" for t in sorted(TASK_NAMES)], names
    for t in TASK_NAMES:
        task = make_task(f"cube_triple/{t}")
        assert task.name == f"cube_triple/{t}"
        assert "ghost" in task.instruction and not any(ch.isdigit() for ch in task.instruction), task.instruction
        assert [c.label for c in task.cameras()] == ["front", "top", "side", "wrist"]
        assert task.default_cameras() == ["front", "top", "wrist"]
        assert task.table_height() == 0.0
        assert task.workspace_bounds() == ([0.25, -0.35, 0.02], [0.6, 0.35, 0.35])


def test_model_structure():
    task, m, d = _setup("task2_triple_pnp", settle=False)
    assert m.opt.timestep == 0.002
    assert m.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    assert m.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC and m.opt.impratio == 10
    assert m.vis.global_.offwidth >= 1280 and m.vis.global_.offheight >= 960
    for c in task.cameras():
        assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, c.name) >= 0, c.name
    # base frame == OGBench world frame
    spec = task.robot()
    bp, bR = spec.base_pose_world(m, d)
    assert np.allclose(bp, 0) and np.allclose(bR, np.eye(3))
    # collision-only geoms are never rendered for the agent (groups 0-2); only floor + cubes collide AND show
    visible_colliders = sorted(m.geom(g).name for g in range(m.ngeom)
                               if m.geom_group[g] <= 2 and (m.geom_contype[g] or m.geom_conaffinity[g]))
    assert visible_colliders == ["floor", "object_0", "object_1", "object_2"], visible_colliders
    for w in range(4):
        assert m.geom_group[m.geom(f"wall_{w}").id] == 3
    # ghosts: non-colliding, the only geoms in GHOST_GEOMGROUP
    in_group = {m.geom(g).name for g in range(m.ngeom) if m.geom_group[g] == ct.GHOST_GEOMGROUP}
    assert all(n.startswith("target_object_") for n in in_group) and len(in_group) == 3 * 13
    for n in in_group:
        g = m.geom(n).id
        assert m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0
    # OGBench PD gains applied
    ids = spec.ids(m)
    assert np.allclose(m.actuator_gainprm[ids["arm_actuator_ids"], 0], ur.OGBENCH_KP)
    assert np.allclose(m.actuator_biasprm[ids["arm_actuator_ids"], 1], -ur.OGBENCH_KP)
    # cube: 4 cm, density 1240
    assert np.allclose(m.geom_size[m.geom("object_0").id], 0.02)
    assert abs(m.body_mass[m.body("object_0").id] - 1240 * 0.04 ** 3) < 1e-9


def test_robot_spec():
    task, m, d = _setup("task2_triple_pnp", settle=False)
    spec = task.robot()
    ids = spec.ids(m)
    assert len(ids["arm_joint_ids"]) == 6 and len(ids["gripper_body_ids"]) == 14
    assert spec.gripper_ctrl_open == 0 and spec.gripper_ctrl_closed == 255
    assert tuple(m.actuator_ctrlrange[ids["gripper_actuator_id"]]) == (0.0, 255.0)

    # home: TCP straight down, yaw 0, at HOME_TCP_POS
    p, R = spec.tcp_pose_base(m, d)
    assert np.allclose(p, ur.HOME_TCP_POS, atol=1e-4), p
    R0 = quat_wxyz_to_mat(topdown_quat(spec, 0.0))
    assert np.allclose(R, R0, atol=1e-4) and abs(yaw_of_tcp(spec, R)) < 1e-4
    print(f"  home TCP {np.round(p, 4)}  R=diag{np.round(np.diag(R), 3)}")

    # gripper opening (pads) vs ctrl; TCP (pinch) sits between the pads; yaw-0 fingers close along base Y
    a_g = ids["gripper_actuator_id"]
    d.ctrl[ids["arm_actuator_ids"]] = spec.home_qpos
    rows = []
    for ctrl in (0, 64, 128, 192, 255):
        d.ctrl[a_g] = ctrl
        mujoco.mj_step(m, d, 1000)
        mujoco.mj_forward(m, d)
        op = spec.gripper_opening(m, d)
        q = d.qpos[ids["finger_qpos_adr"][0]]
        pc = _pad_centres(m, d)
        mid = 0.5 * (pc["left"] + pc["right"])
        p, R = spec.tcp_pose_base(m, d)
        lateral = np.linalg.norm((mid - p)[:2])
        along = float((mid - p) @ R[:, 2])     # + = pad centre beyond the TCP towards the fingertips
        sep = (pc["right"] - pc["left"]) / np.linalg.norm(pc["right"] - pc["left"])
        rows.append((ctrl, q, op, ur.driver_qpos_to_opening(q), lateral, along, abs(sep[1])))
        assert lateral < 1e-3 and -0.016 < along < 0.004, (lateral, along)
        assert abs(sep[1]) > 0.999, sep                     # pads separated along base Y at yaw 0
        assert abs(ur.driver_qpos_to_opening(q) - op) < 1e-3
    for r in rows:
        print("  ctrl %3d driver %.3f rad opening %.4f m (poly %.4f) | pad-mid vs TCP: lateral %.4f along %+.4f"
              " | |sep.y| %.4f" % r)
    assert abs(rows[0][2] - 0.085) < 0.002 and rows[-1][2] < 0.003

    # yaw = +pi/2 -> fingers close along base X
    try:
        from arc.control.ik import IKSolver
        res = IKSolver(m, spec).solve(np.array(spec.home_qpos), np.array(ur.HOME_TCP_POS),
                                      topdown_quat(spec, np.pi / 2))
        q, ok = res.q, res.ok
    except ImportError:
        q, ok = _dls_ik(m, d, spec, spec.home_qpos, np.array(ur.HOME_TCP_POS), topdown_quat(spec, np.pi / 2))
    assert ok
    d.qpos[ids["arm_qpos_adr"]] = q
    mujoco.mj_forward(m, d)
    pc = _pad_centres(m, d)
    sep = (pc["right"] - pc["left"]) / np.linalg.norm(pc["right"] - pc["left"])
    assert abs(sep[0]) > 0.999, sep
    assert abs(yaw_of_tcp(spec, spec.tcp_pose_base(m, d)[1]) - np.pi / 2) < 1e-3


def test_reset_and_settle_all_tasks():
    for t in TASK_NAMES:
        task, m, d = _setup(t, seed=0, settle=False)
        ids = task._get_ids(m)
        for seed in range(5):
            task.reset(m, d, np.random.default_rng(seed))
            pos0 = _cube_pos(task, m, d)
            goals = np.array([d.mocap_pos[i] for i in ids["ghost_mocap_ids"]])
            # one permutation shared by init and goal; +-1 cm xy jitter; z exact
            perm = [int(np.argmin(np.linalg.norm(task.goal_xyzs - g, axis=1)
                                  + 10 * np.any(task.goal_xyzs != g, axis=1))) for g in goals]
            assert sorted(perm) == [0, 1, 2], perm
            assert np.allclose(goals, task.goal_xyzs[perm])
            init = task.init_xyzs[perm]
            assert np.all(np.abs(pos0[:, :2] - init[:, :2]) <= 0.01 + 1e-9) and np.allclose(pos0[:, 2], init[:, 2])
            j = task.judge(m, d)
            assert not j.success
            if t == "task1_single_pnp":
                assert abs(j.progress - 2 / 3) < 1e-9, j
            # deterministic given rng
            d2 = mujoco.MjData(m)
            task.reset(m, d2, np.random.default_rng(seed))
            assert np.array_equal(d.qpos, d2.qpos) and np.array_equal(d.mocap_pos, d2.mocap_pos)
            # settle: nothing explodes or drifts
            p_tcp0 = task.robot().tcp_pose_base(m, d)[0]
            mujoco.mj_step(m, d, task.settle_steps())
            assert np.all(np.isfinite(d.qpos)) and np.abs(d.qvel).max() < 0.05, np.abs(d.qvel).max()
            pos1 = _cube_pos(task, m, d)
            drift = np.linalg.norm(pos1 - pos0, axis=1).max()
            assert drift < 0.003, (t, seed, drift)
            assert np.linalg.norm(task.robot().tcp_pose_base(m, d)[0] - p_tcp0) < 0.003
        print(f"  {t}: 5 seeds reset+settle OK")
    # task3: the initial tower stays a tower (OGBench itself topples it in ~3% of resets; we resample)
    task, m, d = _setup("task3_pnp_from_stack", settle=False)
    worst = 0.0
    for seed in range(60):
        task.reset(m, d, np.random.default_rng(seed))
        z0 = np.sort(_cube_pos(task, m, d)[:, 2])
        mujoco.mj_step(m, d, 1000)
        z1 = np.sort(_cube_pos(task, m, d)[:, 2])
        worst = max(worst, float(np.abs(z1 - z0).max()))
    assert worst < 0.003, worst
    print(f"  task3 tower: 60 seeds x 2 s, max |dz| = {worst * 1000:.2f} mm")


def test_judge_teleport_to_goals():
    for t in TASK_NAMES:
        task, m, d = _setup(t, seed=1)
        ids = task._get_ids(m)
        assert not task.judge(m, d).success
        for i, a in enumerate(ids["cube_qpos_adr"]):        # privileged teleport
            d.qpos[a:a + 3] = d.mocap_pos[ids["ghost_mocap_ids"][i]]
            d.qpos[a + 3:a + 7] = [1, 0, 0, 0]
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        mujoco.mj_step(m, d, 500)
        j = task.judge(m, d)
        assert j.success and j.progress == 1.0, (t, j)
        assert max(c["dist"] for c in j.details["cubes"].values()) < 0.005
        assert j.details["any_cube_in_gripper_contact"] is False
        # nudge the top/last cube 5 cm sideways -> fails, progress 2/3
        a = ids["cube_qpos_adr"][int(np.argmax(_cube_pos(task, m, d)[:, 2]))]
        d.qpos[a + 1] += 0.05
        d.qpos[a + 2] = 0.02
        mujoco.mj_forward(m, d)
        j = task.judge(m, d)
        assert not j.success and abs(j.progress - 2 / 3) < 1e-9, (t, j)
    print("  all 5 tasks: judge True after teleport to goals, False (progress 2/3) after moving one cube 5 cm")


def test_render_cameras_and_save_pngs():
    from PIL import Image
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    geom_t = int(mujoco.mjtObj.mjOBJ_GEOM)
    no_ghost = mujoco.MjvOption()
    no_ghost.geomgroup[ct.GHOST_GEOMGROUP] = 0
    for t in TASK_NAMES:
        task, m, d = _setup(t, seed=0)
        big, small = mujoco.Renderer(m, 960, 1280), mujoco.Renderer(m, 480, 640)
        cube_g = [m.geom(f"object_{i}").id for i in range(3)]
        ghost_g = [m.geom(f"target_object_{i}").id for i in range(3)]
        wall_g = {m.geom(f"wall_{w}").id for w in range(4)}
        finger_bodies = {m.body(ur.GRIPPER_PREFIX + n).id for n in
                         ("left_pad", "right_pad", "left_silicone_pad", "right_silicone_pad", "left_follower",
                          "right_follower")}
        # cubes hidden from above by a cube on top of them (task3 tower) are not expected in the top view
        pos = _cube_pos(task, m, d)
        covered = {i for i in range(3) for k in range(3)
                   if k != i and np.linalg.norm(pos[k, :2] - pos[i, :2]) < 0.02 and pos[k, 2] > pos[i, 2] + 0.03}
        summary = []
        for c in task.cameras():
            small.update_scene(d, camera=c.name)
            rgb = small.render().copy()
            Image.fromarray(rgb).save(IMAGE_DIR / f"cube_triple_{t}_{c.label}.png")
            big.update_scene(d, camera=c.name)
            assert big.render().shape == (960, 1280, 3)
            big.enable_segmentation_rendering()
            big.update_scene(d, camera=c.name, scene_option=no_ghost)
            seg = big.render().copy()
            big.update_scene(d, camera=c.name)
            seg_all = big.render().copy()
            big.disable_segmentation_rendering()
            is_g = seg[..., 1] == geom_t
            is_g_all = seg_all[..., 1] == geom_t
            cube_px = [int((is_g & (seg[..., 0] == g)).sum()) for g in cube_g]
            ghost_px = [int((is_g_all & (seg_all[..., 0] == g)).sum()) for g in ghost_g]
            assert not any(int((is_g_all & (seg_all[..., 0] == g)).sum()) for g in wall_g), "wall visible"
            summary.append(f"{c.label}: cubes {cube_px} ghosts {ghost_px}")
            if c.label in ("front", "top", "side"):
                for i in range(3):
                    if not (c.label == "top" and i in covered):
                        assert cube_px[i] > 300, (t, c.label, i, cube_px)
                    assert ghost_px[i] > 300 or (t == "task5_stack" and c.label == "top"), (t, c.label, ghost_px)
            if c.label == "wrist":
                body_of = m.geom_bodyid[np.clip(seg_all[..., 0], 0, m.ngeom - 1)]
                fingers = is_g_all & np.isin(body_of, list(finger_bodies))
                rows = np.nonzero(fingers.any(axis=1))[0]
                assert fingers.sum() > 2000 and rows.min() > 0.6 * 960, (fingers.sum(), rows.min())
                assert sum(cube_px) + sum(ghost_px) > 1000
        print(f"  {t}: " + " | ".join(summary))
        big.close()
        small.close()
    print(f"  saved {len(TASK_NAMES) * 4} PNGs to {IMAGE_DIR}/cube_triple_<task>_<cam>.png")


# ------------------------------------------------------------------------------------------------------------------
def _dls_ik(m, d_ref, spec, q0, p_t, quat_t, iters=300):
    """Minimal DLS IK fallback (used only if arc.control.ik is unavailable)."""
    d = mujoco.MjData(m)
    d.qpos[:] = d_ref.qpos
    ids = spec.ids(m)
    q = np.array(q0, float)
    R_t = quat_wxyz_to_mat(quat_t)
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for _ in range(iters):
        d.qpos[ids["arm_qpos_adr"]] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        p, R = spec.tcp_pose_base(m, d)
        qe = np.zeros(4)
        mujoco.mju_mat2Quat(qe, (R_t @ R.T).reshape(9))
        er = np.zeros(3)
        mujoco.mju_quat2Vel(er, qe, 1.0)
        e = np.concatenate([p_t - p, er])
        if np.linalg.norm(e[:3]) < 1e-4 and np.linalg.norm(e[3:]) < 1e-3:
            return q, True
        mujoco.mj_jacSite(m, d, jp, jr, ids["tcp_site_id"])
        J = np.vstack([jp, jr])[:, ids["arm_dof_adr"]]
        q = q + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
    return q, False


def _make_ik(m, spec):
    try:
        from arc.control.ik import IKSolver
        solver = IKSolver(m, spec)

        def ik(q0, p, quat, d):
            r = solver.solve(np.asarray(q0), p, quat, restarts=0, data_ref=d)
            return r.q, r.ok
        return ik, "arc.control.ik.IKSolver"
    except ImportError:
        return (lambda q0, p, quat, d: _dls_ik(m, d, spec, q0, p, quat)), "inline DLS"


def test_scripted_pick_and_place():
    """Top-down grasp of the red cube in task2, lift 13 cm, carry it to its ghost, release. Privileged poses are
    used only to script the motion."""
    task, m, d = _setup("task2_triple_pnp", seed=0)
    spec = task.robot()
    ids = task._get_ids(m)
    ik, ik_name = _make_ik(m, spec)
    q_cmd = np.array(spec.home_qpos, float)
    grip = spec.gripper_ctrl_open

    def tick():
        d.ctrl[ids["arm_actuator_ids"]] = q_cmd
        d.ctrl[ids["gripper_actuator_id"]] = grip
        mujoco.mj_step(m, d, SUBSTEPS)

    def move(target, yaw, duration=1.5):
        nonlocal q_cmd
        p0 = spec.tcp_pose_base(m, d)[0]
        quat = topdown_quat(spec, yaw)
        n = int(duration / 0.02)
        for k in range(1, n + 1):
            s = k / n
            s = s * s * (3 - 2 * s)
            q, ok = ik(q_cmd, p0 + s * (np.asarray(target) - p0), quat, d)
            assert ok, "IK failed"
            q_cmd = q
            tick()
        for _ in range(15):
            tick()

    def hold(n):
        for _ in range(n):
            tick()

    red = 0
    cube = _cube_pos(task, m, d)[red]
    a = ids["cube_qpos_adr"][red]
    qw, qz = d.qpos[a + 3], d.qpos[a + 6]
    cube_yaw = 2 * np.arctan2(qz, qw)
    yaw = (cube_yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4      # cube is 90-deg symmetric: closest square yaw
    others0 = np.delete(_cube_pos(task, m, d), red, axis=0)

    move([cube[0], cube[1], 0.10], yaw)
    move([cube[0], cube[1], 0.02], yaw, 1.0)
    grip = spec.gripper_ctrl_closed
    hold(40)
    move([cube[0], cube[1], 0.15], yaw, 1.5)
    hold(25)
    p_tcp = spec.tcp_pose_base(m, d)[0]
    c = _cube_pos(task, m, d)[red]
    opening = spec.gripper_opening(m, d)
    j = task.judge(m, d)
    print(f"  IK: {ik_name}; lifted red cube to z={c[2]:.3f} (TCP z={p_tcp[2]:.3f}), cube-TCP offset "
          f"{np.linalg.norm(c - p_tcp) * 1000:.1f} mm, opening {opening:.4f} m, gripper contact {j.details['gripper_contact']}")
    assert c[2] > 0.12 and np.linalg.norm(c[:2] - p_tcp[:2]) < 0.01
    assert 0.036 < opening < 0.044, opening
    assert j.details["gripper_contact"] == ["red"]
    try:
        from arc.control.contacts import gripper_contacts
        tact = gripper_contacts(m, d, spec)
        print(f"  arc.control.contacts.gripper_contacts: {tact}")
        assert tact["holding"]
    except ImportError:
        pass

    goal = d.mocap_pos[ids["ghost_mocap_ids"][red]].copy()
    move([goal[0], goal[1], 0.15], 0.0, 2.0)
    hold(25)
    assert _cube_pos(task, m, d)[red][2] > 0.12, "cube dropped while carrying"
    move([goal[0], goal[1], 0.025], 0.0, 1.5)
    grip = spec.gripper_ctrl_open
    hold(40)
    move([goal[0], goal[1], 0.15], 0.0, 1.0)
    hold(50)
    j = task.judge(m, d)
    others1 = np.delete(_cube_pos(task, m, d), red, axis=0)
    print(f"  placed: red dist to goal {j.details['cubes']['red']['dist']:.4f} m, at_goal "
          f"{j.details['cubes']['red']['at_goal']}, progress {j.progress:.2f}, "
          f"other cubes moved {np.linalg.norm(others1 - others0, axis=1).max() * 1000:.1f} mm")
    assert j.details["cubes"]["red"]["at_goal"] and j.details["cubes"]["red"]["dist"] < 0.015
    assert abs(j.progress - 1 / 3) < 1e-9 and not j.details["gripper_contact"]
    assert np.linalg.norm(others1 - others0, axis=1).max() < 0.002



class _Scripted:
    """Joint-space servo driver for the judge tests (privileged poses, IK per tick, smoothstep timing)."""

    def __init__(self, task, m, d):
        self.task, self.m, self.d = task, m, d
        self.spec = task.robot()
        self.ids = task._get_ids(m)
        self.ik, _ = _make_ik(m, self.spec)
        self.q_cmd = np.array(self.spec.home_qpos, float)
        self.grip = self.spec.gripper_ctrl_open

    def tick(self):
        self.d.ctrl[self.ids["arm_actuator_ids"]] = self.q_cmd
        self.d.ctrl[self.ids["gripper_actuator_id"]] = self.grip
        mujoco.mj_step(self.m, self.d, SUBSTEPS)

    def hold(self, n):
        for _ in range(n):
            self.tick()

    def move(self, target, yaw, duration=1.5, settle=15):
        p0 = self.spec.tcp_pose_base(self.m, self.d)[0]
        quat = topdown_quat(self.spec, yaw)
        n = int(duration / 0.02)
        for k in range(1, n + 1):
            s = k / n
            s = s * s * (3 - 2 * s)
            q, ok = self.ik(self.q_cmd, p0 + s * (np.asarray(target) - p0), quat, self.d)
            assert ok, "IK failed"
            self.q_cmd = q
            self.tick()
        self.hold(settle)

    def cube_yaw(self, i):
        a = self.ids["cube_qpos_adr"][i]
        yaw = 2 * np.arctan2(self.d.qpos[a + 6], self.d.qpos[a + 3])
        return (yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4


def test_judge_requires_release_and_rest():
    """Regression (review round 1, R1-1): OGBench's distance-only criterion is met while the last cube is still
    held in the gripper 3.5 cm above / inside its ghost; our judge must say False until the cube is released and at
    rest, and True once the gripper has let go and moved away."""
    task, m, d = _setup("task1_single_pnp", seed=0)
    drv = _Scripted(task, m, d)
    j = task.judge(m, d)
    assert not j.success and j.details["n_at_goal"] == 2 and j.details["all_at_rest"]
    i = [k for k, c in enumerate(ct.COLOR_NAMES) if not j.details["cubes"][c]["at_goal"]][0]
    color = ct.COLOR_NAMES[i]
    cube = _cube_pos(task, m, d)[i]
    goal = d.mocap_pos[drv.ids["ghost_mocap_ids"][i]].copy()
    yaw = drv.cube_yaw(i)
    drv.move([cube[0], cube[1], 0.10], yaw)
    drv.move([cube[0], cube[1], 0.02], yaw, 1.0)
    drv.grip = drv.spec.gripper_ctrl_closed
    drv.hold(40)
    drv.move([cube[0], cube[1], 0.10], yaw)
    drv.move([goal[0], goal[1], 0.10], 0.0, 2.0)

    # held 3.5 cm above the goal: OGBench success, ours not (cube touches the gripper)
    drv.move([goal[0], goal[1], 0.055], 0.0, 1.0, settle=25)
    j = task.judge(m, d)
    c = j.details["cubes"][color]
    print(f"  held above goal: dist {c['dist']:.3f} m, ogbench_success {j.details['ogbench_success']}, "
          f"success {j.success}, robot_contact {j.details['robot_contact']}")
    assert j.details["ogbench_success"] and j.progress == 1.0
    assert not j.success and c["touching_robot"] and not c["placed"]
    assert j.details["gripper_contact"] == [color] and j.details["robot_contact"] == [color]

    # held inside the ghost: still not a success
    drv.move([goal[0], goal[1], 0.022], 0.0, 1.0, settle=25)
    j = task.judge(m, d)
    assert j.details["ogbench_success"] and not j.success

    # drop from 3 cm above the ghost: while falling (inside the 4 cm radius) the cube is not at rest
    drv.move([goal[0], goal[1], 0.05], 0.0, 1.0, settle=25)
    drv.grip = drv.spec.gripper_ctrl_open
    seen_falling = False
    for _ in range(40):
        drv.tick()
        j = task.judge(m, d)
        c = j.details["cubes"][color]
        if c["at_goal"] and not c["touching_robot"] and not c["at_rest"]:
            seen_falling = True
            assert not j.success
    assert seen_falling, "never saw the released cube moving inside the goal radius"

    # released, gripper moved away, cube at rest -> success
    drv.move([goal[0], goal[1], 0.15], 0.0, 1.0, settle=50)
    j = task.judge(m, d)
    print(f"  released: dist {j.details['cubes'][color]['dist']:.3f} m, success {j.success}, "
          f"speeds {[c['speed'] for c in j.details['cubes'].values()]}")
    assert j.success and j.progress == 1.0 and j.details["n_placed"] == 3 and j.details["ogbench_success"]

    # pressing the closed gripper on top of a placed cube (contact, no grasp) -> not a success
    drv.grip = drv.spec.gripper_ctrl_closed
    drv.hold(30)
    top = _cube_pos(task, m, d)[i]
    drv.move([top[0], top[1], 0.08], 0.0, 1.0)
    drv.move([top[0], top[1], 0.045], 0.0, 1.0, settle=25)     # closed fingertips ~1.8 cm below the TCP
    j = task.judge(m, d)
    assert j.details["robot_contact"] == [color] and not j.success, j.details
    drv.move([top[0], top[1], 0.15], 0.0, 1.0, settle=50)
    assert task.judge(m, d).success


def test_judge_rest_thresholds():
    """Privileged: a cube at its goal that moves (linear or angular) is not placed; a resting 3-cube tower is."""
    task, m, d = _setup("task5_stack", seed=2)
    ids = task._get_ids(m)
    for i, a in enumerate(ids["cube_qpos_adr"]):
        d.qpos[a:a + 3] = d.mocap_pos[ids["ghost_mocap_ids"][i]]
        d.qpos[a + 3:a + 7] = [1, 0, 0, 0]
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    mujoco.mj_step(m, d, 500)
    j = task.judge(m, d)
    assert j.success and j.details["all_at_rest"], j.details
    worst = max(max(c["speed"], c["angspeed"]) for c in j.details["cubes"].values())
    top = int(np.argmax(_cube_pos(task, m, d)[:, 2]))
    dof = ids["cube_dof_adr"][top]
    for vel, ok in ((np.r_[0.2, 0, 0, 0, 0, 0], False), (np.r_[0, 0, 0, 0, 0, 2.0], False),
                    (np.r_[0.01, 0, 0, 0, 0, 0.1], True)):
        d2 = mujoco.MjData(m)
        d2.qpos[:], d2.qvel[:], d2.mocap_pos[:], d2.act[:] = d.qpos, d.qvel, d.mocap_pos, d.act
        d2.qvel[dof:dof + 6] = vel
        mujoco.mj_forward(m, d2)
        j2 = task.judge(m, d2)
        assert j2.success == ok and j2.details["ogbench_success"], (vel, j2.details)
    print(f"  resting tower: max cube speed {worst:.2e} (m/s or rad/s) -> success; moving top cube -> failure")

# ------------------------------------------------------------------------------------------------------------------
_DUMP_SRC = r'''
import numpy as np, mujoco
ARM = ["ur5e/shoulder_pan_joint", "ur5e/shoulder_lift_joint", "ur5e/elbow_joint", "ur5e/wrist_1_joint",
       "ur5e/wrist_2_joint", "ur5e/wrist_3_joint"]
def _rgba(m, g):
    rgba = m.geom_rgba[g]
    if m.geom_matid[g] >= 0 and np.allclose(rgba, [0.5, 0.5, 0.5, 1]):
        rgba = m.mat_rgba[m.geom_matid[g]]
    return [round(float(v), 6) for v in rgba]
def _geom(m, d, g):
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        # mesh frames (principal axes) are version dependent -> compare the world-space vertex bounding box
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        w = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        pose = [*w.min(0).tolist(), *w.max(0).tolist()]
    else:
        pose = [*m.geom_size[g].tolist(), *d.geom_xpos[g].tolist(), *d.geom_xmat[g].tolist()]
    return [int(m.geom_type[g]), *pose, int(m.geom_contype[g]), int(m.geom_conaffinity[g]), int(m.geom_group[g]),
            *m.geom_friction[g].tolist(), *m.geom_solref[g].tolist(), *m.geom_solimp[g].tolist(),
            int(m.geom_priority[g])]
def dump(m, d, arm_q, cube_xyz):
    d.qpos[:] = m.qpos0
    for n, q in zip(ARM, arm_q):
        d.qpos[m.jnt_qposadr[m.joint(n).id]] = q
    for i in range(3):
        a = m.jnt_qposadr[m.joint(f"object_joint_{i}").id]
        d.qpos[a:a + 3] = cube_xyz[i]
        d.qpos[a + 3:a + 7] = [1, 0, 0, 0]
        mocap = m.body_mocapid[m.body(f"object_target_{i}").id]
        d.mocap_pos[mocap] = [cube_xyz[i][0] + 0.15, cube_xyz[i][1], cube_xyz[i][2]]
        d.mocap_quat[mocap] = [1, 0, 0, 0]
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    o = m.opt
    out = {"opt": [o.timestep, int(o.integrator), int(o.cone), o.impratio, o.iterations, o.tolerance, int(o.solver),
                   *o.gravity.tolist()]}
    out["bodies"] = {}
    for b in range(m.nbody):
        geoms = [_geom(m, d, g) for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b])]
        out["bodies"][m.body(b).name] = dict(xpos=d.xpos[b].tolist(), xmat=d.xmat[b].tolist(),
                                             mass=float(m.body_mass[b]), inertia=m.body_inertia[b].tolist(),
                                             ipos=d.xipos[b].tolist(), geoms=geoms)
    out["joints"] = {m.joint(j).name: [*m.jnt_range[j].tolist(), float(m.dof_damping[m.jnt_dofadr[j]]),
                                       float(m.dof_armature[m.jnt_dofadr[j]]), float(m.jnt_stiffness[j]),
                                       float(m.qpos_spring[m.jnt_qposadr[j]])] for j in range(m.njnt)}
    out["actuators"] = {m.actuator(a).name: [*m.actuator_gainprm[a, :3].tolist(), *m.actuator_biasprm[a, :3].tolist(),
                                             *m.actuator_ctrlrange[a].tolist(), *m.actuator_forcerange[a].tolist()]
                        for a in range(m.nu)}
    out["sites"] = {m.site(s).name: [*d.site_xpos[s].tolist(), *d.site_xmat[s].tolist()] for s in range(m.nsite)}
    out["cams"] = {m.camera(c).name: [*d.cam_xpos[c].tolist(), *d.cam_xmat[c].tolist(), float(m.cam_fovy[c])]
                   for c in range(m.ncam)}
    out["eq"] = [[int(m.eq_type[e]), *m.eq_data[e, :6].tolist(), *m.eq_solref[e].tolist()] for e in range(m.neq)]
    out["nexclude"] = int(m.nexclude)
    out["rgba"] = {m.geom(g).name: _rgba(m, g) for g in range(m.ngeom) if "object_" in m.geom(g).name}
    return out
'''

_OGBENCH_SRC = r'''
import json, sys, warnings
warnings.simplefilter("ignore")
import numpy as np, mujoco, ogbench
args = json.loads(sys.stdin.read())
exec(args["dump_src"])
env = ogbench.make_env_and_datasets("cube-triple-play-singletask-task2-v0", env_only=True)
env.reset(seed=0, options=dict(task_id=2))
u = env.unwrapped
m, d = u._model, u._data
res = {"dump": dump(m, d, args["arm_q"], args["cube_xyz"])}
res["tasks"] = {ti["task_name"]: {"init": ti["init_xyzs"].tolist(), "goal": ti["goal_xyzs"].tolist()}
                for ti in u.task_infos}
succ = []
for cfg in args["configs"]:
    for i in range(3):
        d.joint(f"object_joint_{i}").qpos[:3] = cfg["cubes"][i]
        d.mocap_pos[m.body(f"object_target_{i}").mocapid[0]] = cfg["goals"][i]
    mujoco.mj_forward(m, d)
    succ.append([bool(s) for s in u._compute_successes()])
res["successes"] = succ
print("JSON" + json.dumps(res))
'''


def _ogbench_python() -> str | None:
    p = os.environ.get("ARC_OGBENCH_PYTHON",
                       str(Path.home() / "miniconda3" / "envs" / "ogbench-render" / "bin" / "python"))
    return p if Path(p).is_file() else None


def test_compare_with_original_ogbench():
    py = _ogbench_python()
    if py is None:
        print("  SKIP: OGBench python not found (set ARC_OGBENCH_PYTHON)")
        return
    rng = np.random.default_rng(7)
    configs = []
    for _ in range(40):
        goals = rng.uniform([0.3, -0.3, 0.02], [0.55, 0.3, 0.1], size=(3, 3))
        cubes = goals + rng.normal(0, 0.03, size=(3, 3))
        configs.append({"cubes": cubes.tolist(), "goals": goals.tolist()})
    cube_xyz = [[0.35, -0.2, 0.02], [0.35, 0.0, 0.02], [0.35, 0.2, 0.02]]
    args = {"dump_src": _DUMP_SRC, "arm_q": list(ur.HOME_QPOS), "cube_xyz": cube_xyz, "configs": configs}
    env = dict(os.environ, MUJOCO_GL="egl")
    proc = subprocess.run([py, "-c", _OGBENCH_SRC], input=json.dumps(args), capture_output=True, text=True,
                          timeout=300, env=env)
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("JSON")]
    assert line, proc.stderr[-3000:]
    og = json.loads(line[-1][4:])

    ns: dict = {}
    exec(_DUMP_SRC, ns)
    task, m, d = _setup("task2_triple_pnp", settle=False)
    mine = ns["dump"](m, d, list(ur.HOME_QPOS), cube_xyz)
    ref = og["dump"]

    def close(a, b, tol=1e-6):
        return np.allclose(np.asarray(a, float), np.asarray(b, float), atol=tol, rtol=0)

    assert close(mine["opt"], ref["opt"]), (mine["opt"], ref["opt"])
    common = sorted(set(mine["bodies"]) & set(ref["bodies"]))
    robot_bodies = [b for b in ref["bodies"] if b.startswith("ur5e/") and b not in ("ur5e/", "ur5e/robotiq/")]
    assert set(robot_bodies) <= set(common) and {f"object_{i}" for i in range(3)} <= set(common)
    n_geoms = 0
    for b in common:
        mb, rb = mine["bodies"][b], ref["bodies"][b]
        ghost = b.startswith("object_target_")      # mocap ghosts are restyled on purpose: compare the pose only
        for k in ("xpos", "xmat") if ghost else ("xpos", "xmat", "mass", "inertia", "ipos"):
            assert close(mb[k], rb[k]), (b, k, mb[k], rb[k])
        if ghost:
            continue
        assert len(mb["geoms"]) == len(rb["geoms"]), b
        for gm, gr in zip(mb["geoms"], rb["geoms"]):
            assert close(gm, gr), (b, gm, gr)
            n_geoms += 1
    assert set(mine["joints"]) == set(ref["joints"])
    for k, v in ref["joints"].items():
        assert close(mine["joints"][k], v), (k, mine["joints"][k], v)
    for k, v in ref["actuators"].items():
        assert close(mine["actuators"][k], v), (k, mine["actuators"][k], v)
    assert close(mine["sites"][ur.TCP_SITE], ref["sites"][ur.TCP_SITE])
    assert close(mine["cams"]["front"], ref["cams"]["front"], 1e-5), (mine["cams"]["front"], ref["cams"]["front"])
    assert close(mine["eq"], ref["eq"]) and mine["nexclude"] == ref["nexclude"]
    for i in range(3):
        assert close(mine["rgba"][f"object_{i}"], ref["rgba"][f"object_{i}"]), i
        assert close(mine["rgba"][f"target_object_{i}"][:3], ref["rgba"][f"target_object_{i}"][:3]), i
    assert set(og["tasks"]) == set(ct.TASKS)
    for name, tab in og["tasks"].items():
        assert ct.TASKS[name]["init"] == tab["init"] and ct.TASKS[name]["goal"] == tab["goal"], name
    # success criterion parity on random configurations
    ids = task._get_ids(m)
    n_succ = 0
    for cfg, ref_s in zip(configs, og["successes"]):
        for i in range(3):
            a = ids["cube_qpos_adr"][i]
            d.qpos[a:a + 3] = cfg["cubes"][i]
            d.mocap_pos[ids["ghost_mocap_ids"][i]] = cfg["goals"][i]
        mujoco.mj_forward(m, d)
        j = task.judge(m, d)
        mine_s = [j.details["cubes"][c]["at_goal"] for c in ct.COLOR_NAMES]
        assert mine_s == ref_s, (mine_s, ref_s)
        n_succ += sum(ref_s)
    print(f"  identical to ogbench 1.2.1: options, {len(common)} bodies (world pose/mass/inertia), {n_geoms} geoms, "
          f"{len(ref['joints'])} joints, {len(ref['actuators'])} actuators (post-override gains), pinch site, front "
          f"camera, equalities, cube colours, 5 task tables; success parity on 40 configs ({n_succ}/120 cubes at goal)")


# ------------------------------------------------------------------------------------------------------------------
if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in tests:
        print(f"[RUN ] {fn.__name__}")
        try:
            fn()
            print(f"[ OK ] {fn.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc()
            print(f"[FAIL] {fn.__name__}: {e!r}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
