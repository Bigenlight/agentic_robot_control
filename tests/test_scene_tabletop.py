#!/usr/bin/env python
"""Tests for the tabletop scene family (W2): Panda RobotSpec conventions, scene contract, reset/settling,
cameras (sample PNGs written to docs/images/tabletop_<task>_<cam>.png), privileged judge, scripted
top-down grasps of every graspable object and scripted pick-and-place solving every task.

Run:  MUJOCO_GL=egl .venv/bin/python tests/test_scene_tabletop.py      (pytest-style functions too)

The scripted controller below uses its own minimal damped-least-squares IK (`MiniIK`) so these tests do
not depend on arc.control; `test_workspace_reachable` uses arc.control.ik.IKSolver when it is importable.
"""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from arc.robots import panda as panda_mod  # noqa: E402
from arc.robots.base import quat_wxyz_to_mat, topdown_quat, yaw_of_tcp  # noqa: E402
from arc.scenes import tabletop as tt  # noqa: E402
from arc.scenes.registry import list_tasks, make_task  # noqa: E402

TASKS = ["tabletop/apple_in_bowl", "tabletop/can_on_plate", "tabletop/fruits_in_bowl"]
IMG_DIR = ROOT / "docs" / "images"
CONTROL_DT = 0.02
IMG_W, IMG_H = 640, 480

_CACHE: dict[str, tuple] = {}


def _model(task_name: str):
    """(task, model) built once per task."""
    if task_name not in _CACHE:
        task = make_task(task_name)
        _CACHE[task_name] = (task, task.build_model())
    return _CACHE[task_name]


def _reset(task_name: str, seed: int, settle: bool = True):
    task, m = _model(task_name)
    d = mujoco.MjData(m)
    task.reset(m, d, np.random.default_rng(seed))
    if settle:
        for _ in range(task.settle_steps()):
            mujoco.mj_step(m, d)
    return task, m, d


# ---------------------------------------------------------------------------------------------------
# minimal scripted controller (test-only)
# ---------------------------------------------------------------------------------------------------
class MiniIK:
    """Position + orientation DLS IK on the TCP site with a nullspace pull to home (scratch MjData)."""

    def __init__(self, m, robot):
        self.m, self.robot = m, robot
        self.d = mujoco.MjData(m)
        self.ids = robot.ids(m)
        j = self.ids["arm_joint_ids"]
        self.lo, self.hi = m.jnt_range[j, 0] + 1e-3, m.jnt_range[j, 1] - 1e-3
        self.home = np.array(robot.home_qpos)

    def fk(self, q):
        self.d.qpos[self.ids["arm_qpos_adr"]] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.robot.tcp_pose_base(self.m, self.d)

    def solve(self, p_target, quat_target, q0, iters=200):
        q = np.array(q0, float)
        Rt = quat_wxyz_to_mat(quat_target)
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        ep = er = np.inf
        for _ in range(iters):
            p, R = self.fk(q)
            ep_v = np.asarray(p_target) - p
            qe = np.zeros(4)
            mujoco.mju_mat2Quat(qe, (Rt @ R.T).reshape(9))
            er_v = np.zeros(3)
            mujoco.mju_quat2Vel(er_v, qe, 1.0)
            ep, er = float(np.linalg.norm(ep_v)), float(np.linalg.norm(er_v))
            if ep < 2e-4 and er < 2e-3:
                break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.ids["tcp_site_id"])
            J = np.vstack([jp, jr])[:, self.ids["arm_dof_adr"]]
            e = np.concatenate([ep_v, er_v])
            n = np.linalg.norm(e)
            if n > 0.05:
                e *= 0.05 / n
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
            dq += (np.eye(len(q)) - np.linalg.pinv(J) @ J) @ (0.05 * (self.home - q))
            q = np.clip(q + dq, self.lo, self.hi)
        return q, ep, er


class Driver:
    """Steps the live MjData at 50 Hz control ticks, writing arm + gripper ctrl like the real executor."""

    def __init__(self, task, m, d):
        self.task, self.m, self.d = task, m, d
        self.robot = task.robot()
        self.ids = self.robot.ids(m)
        self.ik = MiniIK(m, self.robot)
        self.n_sub = int(round(CONTROL_DT / m.opt.timestep))
        self.q_cmd = d.qpos[self.ids["arm_qpos_adr"]].copy()
        self.grip = self.robot.gripper_ctrl_open

    def tick(self, n=1):
        for _ in range(n):
            self.d.ctrl[self.ids["arm_actuator_ids"]] = self.q_cmd
            self.d.ctrl[self.ids["gripper_actuator_id"]] = self.grip
            for _ in range(self.n_sub):
                mujoco.mj_step(self.m, self.d)

    def tcp(self):
        return self.robot.tcp_pose_base(self.m, self.d)

    def move_to(self, p, yaw, speed=0.12, settle_ticks=15):
        p0, R0 = self.tcp()
        yaw0 = yaw_of_tcp(self.robot, R0)
        p = np.asarray(p, float)
        n = max(2, int(math.ceil(np.linalg.norm(p - p0) / speed / CONTROL_DT)),
                int(math.ceil(abs(yaw - yaw0) / 1.0 / CONTROL_DT)))
        q = self.q_cmd.copy()
        worst = 0.0
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s)  # smoothstep
            q, ep, _ = self.ik.solve(p0 + (p - p0) * s, topdown_quat(self.robot, yaw0 + (yaw - yaw0) * s), q)
            worst = max(worst, ep)
            self.q_cmd = q
            self.tick()
        self.tick(settle_ticks)
        assert worst < 2e-3, f"MiniIK failed along path to {p} (err {worst:.4f})"

    def gripper(self, command, ticks=40):
        self.grip = self.robot.gripper_ctrl_open if command == "open" else self.robot.gripper_ctrl_closed
        self.tick(ticks)


def _obj(m, d, name):
    b = m.body(f"{name}/object").id
    return d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()


def _grasp_yaw(task, m, d, name):
    """Yaw that closes the fingers across the object's narrower horizontal bbox axis (privileged)."""
    half = tt.object_info(task._key(name))["half"]
    _, R = _obj(m, d, name)
    a = R[:, 0] if half[0] <= half[1] else R[:, 1]
    yaw = math.atan2(-a[0], a[1])          # closing axis at yaw = (-sin yaw, cos yaw, 0)
    return (yaw + math.pi / 2) % math.pi - math.pi / 2


def _grasp_z(task, name):
    half = tt.object_info(task._key(name))["half"]
    if half[2] > 0.045:      # tall object (can): pinch the upper part, palm stays clear of the top
        return tt.TABLE_Z + 2 * half[2] - 0.028
    return tt.TABLE_Z + half[2]


def _pick(drv: Driver, name: str, lift_z=0.18):
    task, m, d = drv.task, drv.m, drv.d
    pos, _ = _obj(m, d, name)
    yaw = _grasp_yaw(task, m, d, name)
    gz = _grasp_z(task, name)
    drv.move_to([pos[0], pos[1], max(gz + 0.12, 0.2)], yaw, speed=0.2)
    drv.move_to([pos[0], pos[1], gz], yaw, speed=0.08)
    drv.gripper("close")
    drv.move_to([pos[0], pos[1], lift_z], yaw, speed=0.12)
    return yaw


def _place_above(drv: Driver, name: str, container: str, release_z: float, offset=(0.0, 0.0)):
    m, d = drv.m, drv.d
    cpos, _ = _obj(m, d, container)
    _, R = drv.tcp()
    yaw = yaw_of_tcp(drv.robot, R)
    tgt = [cpos[0] + offset[0], cpos[1] + offset[1]]
    drv.move_to([*tgt, max(release_z + 0.08, 0.18)], yaw, speed=0.15)
    drv.move_to([*tgt, release_z], yaw, speed=0.06)
    drv.gripper("open", ticks=30)
    p, _ = drv.tcp()
    drv.move_to([p[0], p[1], p[2] + 0.12], yaw, speed=0.12)
    drv.tick(50)


def _touching_robot(task, m, d, name):
    return task._touching_robot(m, d, name)


# ---------------------------------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------------------------------
def test_registry():
    names = list_tasks()
    for t in TASKS:
        assert t in names, (t, names)
        task = make_task(t)
        assert task.name == t and task.instruction
        assert [c.label for c in task.cameras()] == ["front", "top", "wrist", "side"]
        assert task.default_cameras() == ["front", "top", "wrist"]
        assert task.table_height() == 0.0


def test_robot_conventions():
    task, m, d = _reset(TASKS[0], 0, settle=True)
    robot = task.robot()
    ids = robot.ids(m)
    assert robot.base_body == "panda/link0" and robot.tcp_site == "panda/tcp"
    # robot base frame == world frame, table surface at z = 0
    bp, bR = robot.base_pose_world(m, d)
    assert np.allclose(bp, 0, atol=1e-9) and np.allclose(bR, np.eye(3), atol=1e-9)
    # home: TCP above the table, pointing straight down, yaw 0
    p, R = robot.tcp_pose_base(m, d)
    assert np.allclose(p, panda_mod.HOME_TCP_BASE, atol=3e-3), p
    assert 0.25 <= p[2] - task.table_height() <= 0.35
    assert R[:, 2] @ np.array([0, 0, -1.0]) > 0.9995, R
    assert abs(yaw_of_tcp(robot, R)) < 5e-3
    assert np.allclose(quat_wxyz_to_mat(topdown_quat(robot, 0.0)), R, atol=5e-3)
    # gripper fully open after settling
    assert abs(robot.gripper_opening(m, d) - robot.max_opening_m) < 1e-3, robot.gripper_opening(m, d)
    # TCP is the midpoint between the two fingertip pads (pad box geoms of size 0.0085)
    pads = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
            and m.body(m.geom_bodyid[g]).name in ("panda/left_finger", "panda/right_finger")
            and abs(m.geom_size[g][0] - 0.0085) < 1e-6]
    assert len(pads) == 2
    mid = (d.geom_xpos[pads[0]] + d.geom_xpos[pads[1]]) / 2
    assert np.linalg.norm(mid - d.site_xpos[ids["tcp_site_id"]]) < 1e-4
    # the fingers close along TCP y; at yaw 0 that is base Y, at yaw pi/2 base X (numerical check:
    # move the finger joints and look at how the left finger body moves in the base frame)
    ik = MiniIK(m, robot)
    for yaw, axis in ((0.0, np.array([0, 1.0, 0])), (math.pi / 2, np.array([1.0, 0, 0])),
                      (-0.7, np.array([math.sin(0.7), math.cos(0.7), 0]))):
        q, ep, er = ik.solve([0.45, 0.05, 0.2], topdown_quat(robot, yaw), robot.home_qpos)
        assert ep < 1e-3 and er < 1e-2
        dd = mujoco.MjData(m)
        dd.qpos[ids["arm_qpos_adr"]] = q
        lf = m.body("panda/left_finger").id
        moves = []
        for qf in (0.01, 0.03):
            dd.qpos[ids["finger_qpos_adr"]] = qf
            mujoco.mj_kinematics(m, dd)
            moves.append(robot.world_to_base(m, dd, dd.xpos[lf]))
        motion = moves[1] - moves[0]
        cosang = abs(motion @ axis) / np.linalg.norm(motion)
        assert cosang > 0.999, (yaw, motion)
        _, Rq = ik.fk(q)
        assert abs(((yaw_of_tcp(robot, Rq) - yaw + math.pi / 2) % math.pi) - math.pi / 2) < 1e-2
    # close on nothing -> opening ~ 0
    drv = Driver(task, m, d)
    drv.gripper("close", ticks=40)
    assert robot.gripper_opening(m, d) < 2e-3, robot.gripper_opening(m, d)
    drv.gripper("open", ticks=40)
    assert abs(robot.gripper_opening(m, d) - 0.08) < 1e-3


def test_model_contract():
    for name in TASKS:
        task, m = _model(name)
        assert m.vis.global_.offwidth >= 1280 and m.vis.global_.offheight >= 960
        assert abs(m.opt.timestep - 0.002) < 1e-12
        for c in task.cameras():
            assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, c.name) >= 0, c.name
        task.robot().ids(m)  # all names resolve
        static_visual = {"floor", "wall_back", "wall_side", "table_top"} | {f"table_leg{i}" for i in range(4)}
        for g in range(m.ngeom):
            collides = m.geom_contype[g] != 0 or m.geom_conaffinity[g] != 0
            gname = m.geom(g).name
            if collides and gname not in static_visual:
                assert m.geom_group[g] >= 3, (name, gname, m.body(m.geom_bodyid[g]).name, m.geom_group[g])
            if not collides and m.geom_rgba[g][3] > 0 and m.geom_matid[g] >= 0:
                assert m.geom_group[g] <= 2, (name, gname)
        for obj, key in task.objects:
            mass = float(m.body_subtreemass[m.body(obj).id])
            assert abs(mass - tt.CATALOG[key].mass) < 1e-3 * tt.CATALOG[key].mass + 1e-6, (obj, mass)
            if tt.CATALOG[key].graspable and obj != "banana":   # banana: curved, bbox >> its 3.5 cm cross-section
                half = tt.object_info(key)["half"]
                assert 2 * min(half[0], half[1]) < 0.072, (obj, half)   # fits the 8 cm gripper with margin
        lo, hi = task.workspace_bounds()
        assert all(a < b for a, b in zip(lo, hi)) and lo[2] > task.table_height()


def test_reset_and_settle():
    stats = []
    for name in TASKS:
        task, m = _model(name)
        for seed in range(6):
            _, _, d = _reset(name, seed, settle=False)
            # determinism
            _, _, d2 = _reset(name, seed, settle=False)
            assert np.array_equal(d.qpos, d2.qpos)
            # no interpenetration at reset (objects vs objects / robot)
            mujoco.mj_forward(m, d)
            for i in range(d.ncon):
                c = d.contact[i]
                b1, b2 = (m.body(m.geom_bodyid[g]).name for g in c.geom)
                if "table" in (b1, b2) or "world" in (b1, b2):
                    continue
                assert c.dist > -1e-3, (name, seed, b1, b2, c.dist)
            p0 = {o: _obj(m, d, o)[0] for o, _ in task.objects}
            for _ in range(task.settle_steps()):
                mujoco.mj_step(m, d)
            assert np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel))
            worst = 0.0
            for o, key in task.objects:
                p, R = _obj(m, d, o)
                half = tt.object_info(key)["half"]
                dxy = float(np.linalg.norm(p[:2] - p0[o][:2]))
                worst = max(worst, dxy)
                assert dxy < 0.015, (name, seed, o, dxy)
                assert abs(p[2] - (task.table_height() + half[2])) < 0.008, (name, seed, o, p[2], half[2])
                assert R[2, 2] > 0.97, (name, seed, o, R[2, 2])
                dof = task._get_ids(m).obj_dof[o]
                assert np.linalg.norm(d.qvel[dof:dof + 3]) < 0.02, (name, seed, o)
                lo, hi = tt.PLACE_FOOTPRINT_X, tt.PLACE_FOOTPRINT_Y
                assert lo[0] - 0.01 < p[0] < lo[1] + 0.01 and hi[0] - 0.01 < p[1] < hi[1] + 0.01
            tcp, _ = task.robot().tcp_pose_base(m, d)
            assert np.allclose(tcp, panda_mod.HOME_TCP_BASE, atol=3e-3), tcp
            jr = task.judge(m, d)
            assert not jr.success and jr.progress == 0.0, (name, seed, jr)
            stats.append(worst)
    print(f"  settle: max horizontal drift over {len(stats)} resets = {max(stats) * 1000:.2f} mm")


def _project(m, d, cam_id, p_world, w=IMG_W, h=IMG_H):
    f = 0.5 * h / math.tan(math.radians(m.cam_fovy[cam_id]) / 2)
    R = d.cam_xmat[cam_id].reshape(3, 3)
    pc = R.T @ (np.asarray(p_world) - d.cam_xpos[cam_id])
    if pc[2] >= 0:
        return None
    return w / 2 + f * pc[0] / -pc[2], h / 2 - f * pc[1] / -pc[2]


def test_cameras_render():
    from PIL import Image

    IMG_DIR.mkdir(parents=True, exist_ok=True)
    for name in TASKS:
        task, m, d = _reset(name, 0)
        r = mujoco.Renderer(m, IMG_H, IMG_W)
        # segmentation without multisampling (MSAA blends id colours at edges -> spurious ids)
        samples = m.vis.quality.offsamples
        m.vis.quality.offsamples = 0
        seg = mujoco.Renderer(m, IMG_H, IMG_W)
        m.vis.quality.offsamples = samples
        seg.enable_segmentation_rendering()
        robot_geoms = {g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith("panda/")}
        try:
            for cam in task.cameras():
                cid = m.camera(cam.name).id
                r.update_scene(d, camera=cam.name)
                rgb = r.render().copy()
                assert rgb.shape == (IMG_H, IMG_W, 3) and rgb.std() > 10
                short = name.split("/")[1]
                Image.fromarray(rgb).save(IMG_DIR / f"tabletop_{short}_{cam.label}.png")
                r.enable_depth_rendering()
                r.update_scene(d, camera=cam.name)
                depth = r.render().copy()
                r.disable_depth_rendering()
                assert np.isfinite(depth).all() and depth.min() > 0.0
                seg.update_scene(d, camera=cam.name)
                ids = seg.render()[..., 0]
                if cam.label in ("front", "top", "side"):
                    # every object is visible (unoccluded pixels) in the fixed cameras
                    for o, _ in task.objects:
                        b = m.body(f"{o}/object").id
                        gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]
                        npx = int(np.isin(ids, gs).sum())
                        assert npx > (400 if cam.label == "top" else 120), (name, cam.label, o, npx)
                if cam.label == "top":
                    # the arm at home does not cover the placement area
                    corners = [(x, y, 0.0) for x in tt.PLACE_FOOTPRINT_X for y in tt.PLACE_FOOTPRINT_Y]
                    uv = np.array([_project(m, d, cid, c) for c in corners])
                    u0, v0 = np.clip(uv.min(0), 0, None).astype(int)
                    u1, v1 = uv.max(0).astype(int)
                    assert u0 >= 0 and v0 >= 0 and u1 <= IMG_W and v1 <= IMG_H, (u0, v0, u1, v1)
                    region = ids[v0:v1, u0:u1]
                    n_robot = int(np.isin(region, list(robot_geoms)).sum())
                    assert n_robot == 0, (name, "robot occludes the top view placement area", n_robot)
                if cam.label == "wrist":
                    # the fingertips are visible near the bottom edge of the wrist image
                    for fb in ("panda/left_finger", "panda/right_finger"):
                        tip = d.xpos[m.body(fb).id] + d.xmat[m.body(fb).id].reshape(3, 3) @ [0, 0, 0.05]
                        u, v = _project(m, d, cid, tip)
                        assert 0 <= u < IMG_W and 0.75 * IMG_H < v < IMG_H, (fb, u, v)
            # full-size render works (offscreen buffer)
            big = mujoco.Renderer(m, 960, 1280)
            big.update_scene(d, camera=task.cameras()[0].name)
            assert big.render().shape == (960, 1280, 3)
            big.close()
        finally:
            r.close()
            seg.close()
    print(f"  images: {IMG_DIR}/tabletop_<task>_<cam>.png")


def _settle_and_judge(task, m, d, seconds=1.5):
    for _ in range(int(seconds / m.opt.timestep)):
        mujoco.mj_step(m, d)
    return task.judge(m, d)


def test_judge_privileged():
    for name in TASKS:
        for seed in (0, 3):
            task, m, d = _reset(name, seed)
            assert not task.judge(m, d).success
            task.success_pose(m, d)
            jr = _settle_and_judge(task, m, d)
            assert jr.success and jr.progress == 1.0, (name, seed, jr)
    # negatives for apple_in_bowl: hovering above the bowl, resting next to the bowl
    task, m, d = _reset(TASKS[0], 1)
    ids = task._get_ids(m)
    bowl, _ = _obj(m, d, "bowl")
    a = ids.obj_qpos["apple"]
    d.qpos[a:a + 3] = [bowl[0], bowl[1], 0.15]
    mujoco.mj_forward(m, d)
    assert not task.judge(m, d).success
    half_b = tt.object_info("bowl")["half"]
    d.qpos[a:a + 3] = [bowl[0] + half_b[0] + 0.04, bowl[1], 0.04]
    jr = _settle_and_judge(task, m, d, 0.5)
    assert not jr.success, jr
    # can lying on its side on the plate is not a success
    task, m, d = _reset(TASKS[1], 2)
    ids = task._get_ids(m)
    plate, _ = _obj(m, d, "plate")
    a = ids.obj_qpos["can"]
    d.qpos[a:a + 7] = [plate[0], plate[1], 0.05, math.cos(math.pi / 4), math.sin(math.pi / 4), 0, 0]
    jr = _settle_and_judge(task, m, d, 1.0)
    assert not jr.success, jr


def _place_item(task, m, d, item, container, r, ang, height):
    """Privileged: put `item` (upright, at rest) above `container` at radius r / angle ang, `height` above the rim;
    move every other object off the table."""
    ids = task._get_ids(m)
    for o, _ in task.objects:
        if o not in (item, container):
            a = ids.obj_qpos[o]
            d.qpos[a:a + 3] = [2.0, 2.0 + 0.3 * len(o), 0.2]
    co, _ = _obj(m, d, container)
    ch, ih = tt.object_info(task._key(container))["half"], tt.object_info(task._key(item))["half"]
    a = ids.obj_qpos[item]
    d.qpos[a:a + 3] = [co[0] + r * math.cos(ang), co[1] + r * math.sin(ang), co[2] + ch[2] + ih[2] + height]
    d.qpos[a + 3:a + 7] = [1, 0, 0, 0]
    d.qvel[ids.obj_dof[item]:ids.obj_dof[item] + 6] = 0.0
    mujoco.mj_forward(m, d)


def test_bowl_does_not_stay_tipped():
    """Regression (review round 1, R1-7): the RoboCasa bowl (COM 2.8 cm above a 1.8 cm-radius foot) tipped 42 deg
    onto its rim when the apple landed on the inner wall near the rim, and stayed there with the apple inside (judge
    False). With the ballast + wider foot the bowl stays (or comes back) upright."""
    for key in ("bowl", "bowl_large"):
        info = tt.object_info(key)
        assert info["ballast_density"] > 0 and tt.CATALOG[key].foot_frac >= 0.5
    task, m, d0 = _reset(TASKS[0], 3)
    b = m.body("bowl/object").id
    com_h = m.body_ipos[b][2] + tt.object_info("bowl")["half"][2]
    assert abs(m.body_mass[b] - tt.CATALOG["bowl"].mass) < 1e-6 and com_h < 0.017, (m.body_mass[b], com_h)
    worst, n_ok = 0.0, 0
    for r, ang in [(0.04, 0.0), (0.045, 1.0), (0.05, 0.0), (0.05, 2.0), (0.04, 4.0)]:
        task, m, d = _reset(TASKS[0], 3)
        _place_item(task, m, d, "apple", "bowl", r, ang, 0.03)
        jr = _settle_and_judge(task, m, d, 3.0)
        up = float(_obj(m, d, "bowl")[1][2, 2])
        worst = max(worst, math.degrees(math.acos(min(1.0, up))))
        assert up > 0.996, (r, ang, up, jr.details)          # < 5 deg
        assert jr.success, (r, ang, jr.details)
        n_ok += 1
    # forced: bowl tipped 40 deg onto its rim with the apple inside -> rights itself, apple inside
    task, m, d = _reset(TASKS[0], 3)
    _place_item(task, m, d, "apple", "bowl", 0.0, 0.0, -0.02)
    jr = _settle_and_judge(task, m, d, 1.0)
    assert jr.success, jr.details
    ids = task._get_ids(m)
    a = ids.obj_qpos["bowl"]
    tilt = math.radians(40.0)
    d.qpos[a + 2] += 0.03
    d.qpos[a + 3:a + 7] = [math.cos(tilt / 2), 0.0, math.sin(tilt / 2), 0.0]
    a2 = ids.obj_qpos["apple"]
    d.qpos[a2 + 2] += 0.03
    mujoco.mj_forward(m, d)
    jr = _settle_and_judge(task, m, d, 3.0)
    up = float(_obj(m, d, "bowl")[1][2, 2])
    assert up > 0.996, (up, jr.details)
    print(f"  apple dropped onto the bowl's inner wall ({n_ok} cases): max final bowl tilt {worst:.1f} deg, judge True; "
          f"bowl forced to 40 deg with the apple: righted (tilt {math.degrees(math.acos(min(1.0, up))):.1f} deg), "
          f"apple {'inside' if jr.success else 'out'}")


def test_panda_settles_after_moves():
    """Regression (review round 1, R2-M4): after 15 cm Cartesian moves executed by arc.control's MotionExecutor
    (50 Hz, gravity + velocity feed-forward) every Panda arm joint is slower than 0.02 rad/s within 0.5 s of the end
    of the trajectory, and the TCP then stays put (< 1 mm over 1.5 s idle). Objects are moved off the table."""
    from arc.control.ik import IKSolver
    from arc.control.motion import MotionExecutor, plan_cartesian
    task, m, d = _reset(TASKS[0], 0, settle=False)
    spec, ids = task.robot(), task._get_ids(m)
    for k, (o, _) in enumerate(task.objects):
        a = ids.obj_qpos[o]
        d.qpos[a:a + 3] = [0.9, -0.5 + 0.25 * k, 0.1]
    mujoco.mj_forward(m, d)
    mujoco.mj_step(m, d, task.settle_steps())
    rid = spec.ids(m)
    dofs = rid["arm_dof_adr"]
    ex = MotionExecutor(m, spec, CONTROL_DT)
    ex.reset(d)
    ik = IKSolver(m, spec)
    sub = int(round(CONTROL_DT / m.opt.timestep))
    rng = np.random.default_rng(0)
    lo = np.array(tt.WORKSPACE_LO) + [0.03, 0.03, 0.06]
    hi = np.array(tt.WORKSPACE_HI) - [0.03, 0.03, 0.03]
    worst_t, worst_drift, n = 0.0, 0.0, 0
    for trial in range(10):
        p0, R0 = spec.tcp_pose_base(m, d)
        for _ in range(200):
            v = rng.normal(size=3)
            tgt = p0 + 0.15 * v / np.linalg.norm(v)
            if np.all(tgt > lo) and np.all(tgt < hi):
                break
        yaw = yaw_of_tcp(spec, R0) + (0.5 if trial % 2 else 0.0)
        plan, why = plan_cartesian(m, spec, ik, d, tgt, topdown_quat(spec, yaw), speed_mps=0.12,
                                   control_dt=CONTROL_DT, max_duration_s=3.0, settle_ticks=0,
                                   symmetric_gripper=True)
        assert plan is not None, why
        h = ex.submit(plan)
        while not h.done():
            ex.tick(d)
            mujoco.mj_step(m, d, sub)
        t_fast, p_hist = 0.0, []
        for k in range(int(2.0 / CONTROL_DT)):
            ex.tick(d)
            mujoco.mj_step(m, d, sub)
            if np.abs(d.qvel[dofs]).max() >= 0.02:
                t_fast = (k + 1) * CONTROL_DT
            p_hist.append(spec.tcp_pose_base(m, d)[0].copy())
        drift = float(np.linalg.norm(p_hist[-1] - p_hist[int(0.5 / CONTROL_DT) - 1]))
        worst_t, worst_drift, n = max(worst_t, t_fast), max(worst_drift, drift), n + 1
        assert t_fast < 0.5 and drift < 1e-3, (trial, t_fast, drift)
    print(f"  {n} moves of 15 cm: joints < 0.02 rad/s within {worst_t:.2f} s (max), TCP drift over the next "
          f"1.5 s <= {worst_drift * 1000:.2f} mm")


def test_scripted_grasps():
    """Top-down grasp, lift by ~15 cm and carry sideways: each graspable object stays in the hand."""
    results = []
    for name in TASKS:
        task, _m = _model(name)
        for obj, key in task.objects:
            if not tt.CATALOG[key].graspable:
                continue
            for seed in (0, 1):
                task, m, d = _reset(name, seed)
                drv = Driver(task, m, d)
                z0 = _obj(m, d, obj)[0][2]
                yaw = _pick(drv, obj, lift_z=0.2)
                expected = 0.2 - _grasp_z(task, obj)
                p_tcp, _ = drv.tcp()
                rel0 = _obj(m, d, obj)[0] - p_tcp
                lift = _obj(m, d, obj)[0][2] - z0
                assert lift > expected - 0.01, (name, obj, seed, lift, expected)
                opening = drv.robot.gripper_opening(m, d)
                assert opening > 0.02, (name, obj, seed, opening)
                assert _touching_robot(task, m, d, obj)
                drv.move_to([p_tcp[0] - 0.08, p_tcp[1] + 0.1 * (1 if p_tcp[1] < 0 else -1), 0.26], yaw, speed=0.2)
                drv.tick(25)
                p_tcp2, _ = drv.tcp()
                drift = float(np.linalg.norm(_obj(m, d, obj)[0] - p_tcp2 - rel0))
                assert drift < 0.01, (name, obj, seed, drift)
                results.append((name.split("/")[1], obj, seed, lift, opening, drift))
    for r in results:
        print("  grasp %-15s %-7s seed %d: lift %.3f m, opening %.4f m, slip %.4f m" % r)


def test_scripted_pick_place():
    """Scripted solutions with privileged object poses -> the judge reports success."""
    out = []
    for seed in (0, 1, 2):
        # apple_in_bowl
        task, m, d = _reset(TASKS[0], seed)
        drv = Driver(task, m, d)
        _pick(drv, "apple")
        bowl_bottom = _obj(m, d, "bowl")[0][2] - tt.object_info("bowl")["half"][2]
        _place_above(drv, "apple", "bowl", bowl_bottom + 0.012 + tt.object_info("apple")["half"][2] + 0.02)
        jr = task.judge(m, d)
        assert jr.success, (TASKS[0], seed, jr)
        out.append((TASKS[0], seed, jr.details))
        # can_on_plate
        task, m, d = _reset(TASKS[1], seed)
        drv = Driver(task, m, d)
        _pick(drv, "can", lift_z=0.25)
        plate_top = _obj(m, d, "plate")[0][2] + tt.object_info("plate")["half"][2]
        can_h = 2 * tt.object_info("can")["half"][2]
        _place_above(drv, "can", "plate", plate_top + can_h - 0.028 + 0.01)
        jr = task.judge(m, d)
        assert jr.success, (TASKS[1], seed, jr)
        out.append((TASKS[1], seed, jr.details))
        # fruits_in_bowl
        task, m, d = _reset(TASKS[2], seed)
        drv = Driver(task, m, d)
        bowl_bottom = _obj(m, d, "bowl")[0][2] - tt.object_info("bowl_large")["half"][2]
        for fruit, off in (("apple", (-0.03, 0.0)), ("lemon", (0.035, 0.0))):
            _pick(drv, fruit)
            _place_above(drv, fruit, "bowl", bowl_bottom + 0.015 + tt.object_info(fruit)["half"][2] + 0.02, off)
        jr = task.judge(m, d)
        assert jr.success, (TASKS[2], seed, jr)
        out.append((TASKS[2], seed, jr.details))
    for name, seed, det in out:
        print(f"  pick-place {name} seed {seed}: success")


def test_pick_place_with_arc_control():
    """Integration with the shared control layer (W1): plan_cartesian / plan_gripper / MotionExecutor and
    the tactile summary solve apple_in_bowl from the reset state (privileged object poses as targets)."""
    try:
        from arc.control import contacts
        from arc.control.ik import IKSolver
        from arc.control.motion import MotionExecutor, plan_cartesian, plan_gripper
    except Exception as e:  # pragma: no cover - control layer not available
        print(f"  skipped (arc.control not importable: {e!r})")
        return
    for seed in (0, 4):
        task, m, d = _reset(TASKS[0], seed)
        robot = task.robot()
        ik = IKSolver(m, robot)
        ex = MotionExecutor(m, robot, CONTROL_DT)
        ex.reset(d)
        n_sub = int(round(CONTROL_DT / m.opt.timestep))

        def run(plan):
            assert plan is not None
            h = ex.submit(plan)
            for _ in range(2000):
                ex.tick(d)
                for _ in range(n_sub):
                    mujoco.mj_step(m, d)
                if h.done():
                    return h.wait(0.0)
            raise AssertionError("motion did not finish")

        def move(p, yaw):
            plan, why = plan_cartesian(m, robot, ik, d, np.asarray(p), topdown_quat(robot, yaw), speed_mps=0.12,
                                       control_dt=CONTROL_DT, max_duration_s=6.0, settle_ticks=12,
                                       symmetric_gripper=True)
            assert plan is not None, why
            return run(plan)

        def grip(cmd):
            return run(plan_gripper(robot, d, cmd, control_dt=CONTROL_DT, duration_s=1.2, model=m))

        apple, _ = _obj(m, d, "apple")
        yaw = _grasp_yaw(task, m, d, "apple")
        move([apple[0], apple[1], 0.15], yaw)
        move([apple[0], apple[1], _grasp_z(task, "apple")], yaw)
        grip("close")
        move([apple[0], apple[1], 0.18], yaw)
        tact = contacts.gripper_contacts(m, d, robot)
        assert tact["holding"], tact
        bowl, _ = _obj(m, d, "bowl")
        bowl_bottom = bowl[2] - tt.object_info("bowl")["half"][2]
        _, R = robot.tcp_pose_base(m, d)
        yaw = yaw_of_tcp(robot, R)
        move([bowl[0], bowl[1], 0.18], yaw)
        move([bowl[0], bowl[1], bowl_bottom + 0.012 + tt.object_info("apple")["half"][2] + 0.02], yaw)
        grip("open")
        p, _ = robot.tcp_pose_base(m, d)
        move([p[0], p[1], 0.2], yaw)
        jr = _settle_and_judge(task, m, d, 0.5)
        assert jr.success, (seed, jr)
    print("  arc.control pick-place apple_in_bowl: success (seeds 0, 4), tactile 'holding' while carrying")


def test_workspace_reachable():
    """Every point of workspace_bounds() is reachable top-down at every yaw (modulo pi)."""
    task, m = _model(TASKS[0])
    robot = task.robot()
    try:
        from arc.control.ik import IKSolver
        ik = IKSolver(m, robot)

        def solve(p, yaw):
            return ik.solve(np.array(robot.home_qpos), p, topdown_quat(robot, yaw), restarts=3, max_iters=300).ok
        which = "arc.control.ik.IKSolver"
    except Exception:  # pragma: no cover - control layer not available
        mini = MiniIK(m, robot)

        def solve(p, yaw):
            _, ep, er = mini.solve(p, topdown_quat(robot, yaw), robot.home_qpos, iters=400)
            return ep < 1e-3 and er < 1e-2
        which = "MiniIK"
    lo, hi = task.workspace_bounds()
    bad = []
    n = 0
    for x in np.linspace(lo[0], hi[0], 5):
        for y in np.linspace(lo[1], hi[1], 5):
            for z in np.linspace(lo[2], hi[2], 3):
                for yaw in np.linspace(-math.pi / 2, math.pi / 2, 5)[:-1]:
                    n += 1
                    if not (solve([x, y, z], yaw) or solve([x, y, z], yaw + math.pi)):
                        bad.append((round(x, 3), round(y, 3), round(z, 3), round(yaw, 2)))
    assert not bad, bad[:10]
    print(f"  workspace {lo} .. {hi}: {n} poses reachable ({which})")


ALL = [test_registry, test_robot_conventions, test_model_contract, test_reset_and_settle, test_cameras_render,
       test_judge_privileged, test_bowl_does_not_stay_tipped, test_panda_settles_after_moves,
       test_scripted_grasps, test_scripted_pick_place, test_pick_place_with_arc_control,
       test_workspace_reachable]

if __name__ == "__main__":
    failed = 0
    for fn in ALL:
        t0 = time.time()
        try:
            fn()
            print(f"PASS {fn.__name__} ({time.time() - t0:.1f} s)")
        except Exception as e:  # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc()
            print(f"FAIL {fn.__name__}: {e!r}")
    print(f"{len(ALL) - failed}/{len(ALL)} passed")
    sys.exit(1 if failed else 0)
