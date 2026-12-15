"""Tests for arc/control (IK, motion planning/execution, contacts) on two self-built minimal scenes.

Scenes are composed here with mujoco.MjSpec directly from the upstream robot descriptions (read only):
  (a) Franka Panda (mujoco_menagerie) attached with prefix "panda/" on a mount that is OFFSET and ROTATED in
      the world (exercises the base-frame conversion), table top at base z = 0, one free 4 cm cube.
  (b) UR5e + Robotiq 2F-85 (OGBench descriptions, gripper attached at the UR5e attachment_site), OGBench
      layout: base at the world origin, floor plane at z = 0, one free 4 cm cube.

Run: MUJOCO_GL=egl .venv/bin/python tests/test_control.py   (prints measured numbers)
"""
from __future__ import annotations

import os
import sys
import threading
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore", message="Attach conflict")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from arc.control import contacts  # noqa: E402
from arc.control.ik import IKSolver  # noqa: E402
from arc.control.motion import (  # noqa: E402
    MotionExecutor,
    MotionPlan,
    arm_qpos,
    plan_cartesian,
    plan_gripper,
    plan_joint,
    quat_angle,
)
from arc.robots.base import RobotSpec, mat_to_quat_wxyz, topdown_quat, yaw_of_tcp, yaw_quat_wxyz  # noqa: E402

PANDA_XML = Path("~/workspace/mujoco_menagerie/franka_emika_panda/panda.xml").expanduser()
OGB_DESC = Path(
    "~/miniconda3/envs/ogbench-render/lib/python3.11/site-packages/ogbench/manipspace/descriptions"
).expanduser()

TIMESTEP = 0.002
CONTROL_DT = 0.02
N_SUB = int(round(CONTROL_DT / TIMESTEP))
SPEED = 0.12
MAX_DUR = 3.0
SETTLE = int(round(0.25 / CONTROL_DT))
CUBE_HALF = 0.02

# Panda: TCP 0.1034 m along the hand z axis (Franka nominal flange->TCP; finger-pad box centres measured at
# 0.1029, pad contact region 0.0944..0.1114, fingertip 0.1123).
PANDA_TCP_Z = 0.1034
# Panda mount pose in the world for the test (offset + yaw) - the harness must not care.
PANDA_MOUNT_POS = np.array([0.3, -0.2, 0.0])
PANDA_MOUNT_YAW = 0.4

# 2F-85 opening [m between pads] vs right_driver_joint angle q [rad], cubic fit of the measured gap
# (see measure_2f85_opening()).  Filled in from measurement; max fit error is reported by the test.
F85_OPENING_POLY = None  # set lazily by _f85_poly()


# ------------------------------------------------------------------------------------------- robot specs
@dataclass
class PandaTestSpec(RobotSpec):
    def gripper_opening(self, model, data) -> float:
        adr = self.ids(model)["finger_qpos_adr"]
        return float(np.sum(data.qpos[adr]))      # prismatic fingers: gap between pads = q1 + q2


@dataclass
class UR5eTestSpec(RobotSpec):
    def gripper_opening(self, model, data) -> float:
        adr = self.ids(model)["finger_qpos_adr"][0]
        q = float(np.clip(data.qpos[adr], 0.0, 0.8))
        return float(max(0.0, np.polyval(_f85_poly(), q)))


def panda_spec(prefix: str = "panda/") -> PandaTestSpec:
    p = prefix
    return PandaTestSpec(
        name="panda",
        base_body=f"{p}link0",
        arm_joints=[f"{p}joint{i}" for i in range(1, 8)],
        arm_actuators=[f"{p}actuator{i}" for i in range(1, 8)],
        gripper_actuator=f"{p}actuator8",
        gripper_ctrl_open=255.0,
        gripper_ctrl_closed=0.0,
        tcp_site=f"{p}tcp",
        finger_joints=[f"{p}finger_joint1", f"{p}finger_joint2"],
        max_opening_m=0.08,
        # "ready" pose: TCP ~ (0.42, 0, 0.29) in the base frame, pointing down, yaw = 0
        home_qpos=[0.0, -0.3, 0.0, -2.4, 0.0, 2.1, 0.785398],
        gripper_bodies=[f"{p}hand", f"{p}left_finger", f"{p}right_finger"],
        robot_body_prefix=p,
        tcp_down_quat_wxyz=[0.0, 1.0, 0.0, 0.0],
    )


def ur5e_spec() -> UR5eTestSpec:
    p = "ur5e/"
    g = "ur5e/robotiq/"
    return UR5eTestSpec(
        name="ur5e_2f85",
        base_body="ur5e_mount",
        arm_joints=[p + n for n in ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                                    "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")],
        arm_actuators=[p + n for n in ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")],
        gripper_actuator=g + "fingers_actuator",
        gripper_ctrl_open=0.0,
        gripper_ctrl_closed=255.0,
        tcp_site=g + "pinch",
        finger_joints=[g + "right_driver_joint", g + "left_driver_joint"],
        max_opening_m=0.085,
        home_qpos=[-np.pi / 2, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0],
        gripper_bodies=[g + "base_mount"],
        robot_body_prefix="ur5e/",
        tcp_down_quat_wxyz=[0.0, 1.0, 0.0, 0.0],
    )


# ------------------------------------------------------------------------------------------- scenes
def _add_cube(world: mujoco.MjSpec, pos_world) -> None:
    cube = world.worldbody.add_body(name="cube", pos=list(pos_world))
    cube.add_freejoint(name="cube_joint")
    cube.add_geom(name="cube", type=mujoco.mjtGeom.mjGEOM_BOX, size=[CUBE_HALF] * 3, density=1240,
                  rgba=[0.9, 0.2, 0.2, 1])


def build_panda_scene() -> tuple[mujoco.MjModel, PandaTestSpec]:
    panda = mujoco.MjSpec.from_file(str(PANDA_XML))
    for light in list(panda.lights):
        panda.delete(light)
    hand = panda.body("hand")
    hand.add_site(name="tcp", pos=[0, 0, PANDA_TCP_Z], size=[0.005] * 3, group=5)

    world = mujoco.MjSpec()
    world.option.timestep = TIMESTEP
    world.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    world.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    world.option.impratio = 10
    c, s = np.cos(PANDA_MOUNT_YAW), np.sin(PANDA_MOUNT_YAW)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    # table top at base z = 0, centred 0.45 m in front of the robot
    table_center_world = PANDA_MOUNT_POS + R @ np.array([0.45, 0.0, -0.02])
    world.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.5, 0.6, 0.02],
                             pos=list(table_center_world), quat=list(yaw_quat_wxyz(PANDA_MOUNT_YAW)),
                             rgba=[0.6, 0.5, 0.4, 1])
    _add_cube(world, PANDA_MOUNT_POS + R @ np.array([0.5, 0.0, CUBE_HALF]))
    mount = world.worldbody.add_body(name="panda_mount", pos=list(PANDA_MOUNT_POS),
                                     quat=list(yaw_quat_wxyz(PANDA_MOUNT_YAW)))
    world.attach(panda, prefix="panda/", frame=mount.add_frame())
    model = world.compile()
    return model, panda_spec()


def build_ur5e_scene() -> tuple[mujoco.MjModel, UR5eTestSpec]:
    ur = mujoco.MjSpec.from_file(str(OGB_DESC / "universal_robots_ur5e" / "ur5e.xml"))
    gripper = mujoco.MjSpec.from_file(str(OGB_DESC / "robotiq_2f85" / "2f85.xml"))
    for light in list(ur.lights):
        ur.delete(light)
    # attach keeps the PARENT's <option>: give the arm spec the 2F-85's contact options first
    ur.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    ur.option.impratio = 10
    ur.attach(gripper, prefix="robotiq/", site=ur.site("attachment_site"))

    world = mujoco.MjSpec()
    world.option.timestep = TIMESTEP
    # the attach drops the children's <option>: restore UR5e (implicitfast) + 2F-85 (elliptic, impratio 10)
    world.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    world.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    world.option.impratio = 10
    world.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.01])
    _add_cube(world, [0.45, 0.0, CUBE_HALF])
    mount = world.worldbody.add_body(name="ur5e_mount")
    world.attach(ur, prefix="ur5e/", frame=mount.add_frame())
    model = world.compile()
    spec = ur5e_spec()
    # OGBench PD gain override (post_compilation)
    act = spec.ids(model)["arm_actuator_ids"]
    kp = np.array([4500, 4500, 4500, 2000, 2000, 500.0])
    model.actuator_gainprm[act, 0] = kp
    model.actuator_biasprm[act, 1] = -kp
    model.actuator_biasprm[act, 2] = -kp / 10
    return model, spec


def reset_home(model: mujoco.MjModel, robot: RobotSpec, cube_base_xy=None) -> mujoco.MjData:
    data = mujoco.MjData(model)
    ids = robot.ids(model)
    data.qpos[ids["arm_qpos_adr"]] = robot.home_qpos
    data.ctrl[ids["arm_actuator_ids"]] = robot.home_qpos
    data.ctrl[ids["gripper_actuator_id"]] = robot.gripper_ctrl_open
    if robot.name == "panda":
        data.qpos[ids["finger_qpos_adr"]] = 0.04
    mujoco.mj_forward(model, data)
    if cube_base_xy is not None:
        set_cube_base(model, data, robot, [cube_base_xy[0], cube_base_xy[1], CUBE_HALF])
    return data


def set_cube_base(model, data, robot, p_base, yaw=0.0) -> None:
    j = model.joint("cube_joint")
    adr = int(j.qposadr[0])
    _, bR = robot.base_pose_world(model, data)
    data.qpos[adr:adr + 3] = robot.base_to_world(model, data, p_base)
    base_yaw = float(np.arctan2(bR[1, 0], bR[0, 0]))
    data.qpos[adr + 3:adr + 7] = yaw_quat_wxyz(base_yaw + yaw)
    data.qvel[int(j.dofadr[0]):int(j.dofadr[0]) + 6] = 0
    mujoco.mj_forward(model, data)


def cube_pos_base(model, data, robot) -> np.ndarray:
    return robot.world_to_base(model, data, data.xpos[model.body("cube").id])


def scenes():
    return [("panda", *build_panda_scene()), ("ur5e_2f85", *build_ur5e_scene())]


# ------------------------------------------------------------------------------------------- sim helpers
def run_plan(model, data, ex: MotionExecutor, plan: MotionPlan, max_s: float = 10.0):
    h = ex.submit(plan)
    for _ in range(int(max_s / CONTROL_DT)):
        ex.tick(data)
        mujoco.mj_step(model, data, nstep=N_SUB)
        if h.done():
            break
    out = h.outcome
    assert out is not None, "plan did not finish in time"
    return out


def run_idle(model, data, ex: MotionExecutor, seconds: float) -> None:
    for _ in range(int(seconds / CONTROL_DT)):
        ex.tick(data)
        mujoco.mj_step(model, data, nstep=N_SUB)


def move(model, data, robot, ik, ex, pos, yaw=0.0, guarded=False):
    plan, reason = plan_cartesian(model, robot, ik, data, np.asarray(pos, float), topdown_quat(robot, yaw),
                                  speed_mps=SPEED, control_dt=CONTROL_DT, max_duration_s=MAX_DUR,
                                  settle_ticks=SETTLE, guarded=guarded)
    assert plan is not None, reason
    return run_plan(model, data, ex, plan)


def grip(model, data, robot, ex, command: str, duration=1.2):
    plan = plan_gripper(robot, data, command, control_dt=CONTROL_DT, duration_s=duration, model=model)
    return run_plan(model, data, ex, plan)


def tcp_err(model, data, robot, pos, yaw):
    p, R = robot.tcp_pose_base(model, data)
    return float(np.linalg.norm(p - pos)), quat_angle(mat_to_quat_wxyz(R), topdown_quat(robot, yaw))


def closing_axis_base(model, data, robot) -> np.ndarray:
    """Unit vector (base frame) from the right finger to the left finger, measured from body positions."""
    rb = contacts.robot_bodies(model, robot)
    pts = {}
    for side in (contacts.SIDE_LEFT, contacts.SIDE_RIGHT):
        bodies = [b for b in range(model.nbody) if rb.side[b] == side]
        # use the most distal bodies (pads / fingers): those whose subtree has no further side bodies
        leaf = [b for b in bodies if not any(model.body_parentid[c] == b for c in bodies)]
        pts[side] = np.mean([data.xpos[b] for b in leaf], axis=0)
    v = robot.world_to_base(model, data, pts[contacts.SIDE_LEFT]) - robot.world_to_base(
        model, data, pts[contacts.SIDE_RIGHT])
    return v / np.linalg.norm(v)


# ------------------------------------------------------------------------------------------- 2F-85 opening
def measure_2f85_opening() -> list[tuple[float, float, float]]:
    """Sweep the 2F-85 ctrl, return (ctrl, right_driver q, inner pad gap [m]) after settling."""
    model, robot = build_ur5e_scene()
    data = reset_home(model, robot)
    ids = robot.ids(model)
    pads = [model.geom(f"ur5e/robotiq/{s}_pad1").id for s in ("right", "left")]
    rows = []
    for c in np.linspace(0, 255, 18):
        data.ctrl[ids["gripper_actuator_id"]] = c
        mujoco.mj_step(model, data, nstep=600)
        gap = []
        for a, b in ((pads[0], pads[1]), (pads[1], pads[0])):
            R = data.geom_xmat[a].reshape(3, 3)
            loc = R.T @ (data.geom_xpos[b] - data.geom_xpos[a])
            gap.append(abs(loc[1]))
        # centre distance along the pad normal minus the two half thicknesses
        rows.append((float(c), float(data.qpos[ids["finger_qpos_adr"][0]]),
                     float(np.mean(gap) - 2 * model.geom_size[pads[0], 1])))
    return rows


def _f85_poly() -> np.ndarray:
    global F85_OPENING_POLY
    if F85_OPENING_POLY is None:
        F85_OPENING_POLY = np.array([0.0, 0.0, 0.0, 0.0])
        rows = measure_2f85_opening()
        q = np.array([r[1] for r in rows])
        g = np.array([r[2] for r in rows])
        F85_OPENING_POLY = np.polyfit(q, g, 3)
    return F85_OPENING_POLY


# =========================================================================================== tests
RESULTS: dict[str, dict] = {}


def test_contact_classification():
    for name, model, robot in scenes():
        rb = contacts.robot_bodies(model, robot)
        left = sorted(model.body(b).name for b in range(model.nbody) if rb.side[b] == contacts.SIDE_LEFT)
        right = sorted(model.body(b).name for b in range(model.nbody) if rb.side[b] == contacts.SIDE_RIGHT)
        palm = sorted(model.body(b).name for b in range(model.nbody) if rb.side[b] == contacts.SIDE_PALM)
        assert left and right and palm, (name, left, right, palm)
        assert all("left" in n for n in left) and all("right" in n for n in right)
        assert not rb.is_robot[model.body("cube").id] and not rb.is_robot[0]
        assert rb.is_robot[robot.ids(model)["base_body_id"]]
        RESULTS.setdefault(name, {})["sides"] = dict(left=left, right=right, palm=palm)


def test_ik_accuracy():
    rng = np.random.default_rng(0)
    for name, model, robot in scenes():
        data = reset_home(model, robot)
        ik = IKSolver(model, robot)
        ik.sync(data)
        q_home = np.asarray(robot.home_qpos)
        stats = {}
        for box_name, lo, hi in (("core x0.30-0.60", [0.30, -0.25, 0.03], [0.60, 0.25, 0.35]),
                                 ("full x0.30-0.70", [0.30, -0.30, 0.03], [0.70, 0.30, 0.40])):
            n_ok, n_ok_warm, perr, rerr, iters, dt = 0, 0, [], [], [], 0.0
            n = 200
            for _ in range(n):
                p = rng.uniform(lo, hi)
                yaw = rng.uniform(-np.pi / 2, np.pi / 2)
                n_ok_warm += ik.solve(q_home, p, topdown_quat(robot, yaw), restarts=0, max_iters=300).ok
                t0 = time.perf_counter()
                r = ik.solve(q_home, p, topdown_quat(robot, yaw), restarts=3, max_iters=300)
                dt += time.perf_counter() - t0
                if r.ok:
                    n_ok += 1
                    # independent FK check of the returned solution
                    pf, Rf = ik.fk(r.q)
                    assert np.linalg.norm(pf - p) < 1.1e-3
                    assert quat_angle(mat_to_quat_wxyz(Rf), topdown_quat(robot, yaw)) < 1.1e-2
                    assert np.all(r.q >= ik.lower - 1e-9) and np.all(r.q <= ik.upper + 1e-9)
                perr.append(r.pos_err)
                rerr.append(r.rot_err)
                iters.append(r.iters)
            stats[box_name] = dict(success=n_ok / n, success_home_seed_no_restart=n_ok_warm / n,
                                   pos_err_med=float(np.median(perr)),
                                   pos_err_max_ok=float(np.max([e for e in perr if e <= 1e-3] or [0])),
                                   rot_err_med=float(np.median(rerr)), iters_med=float(np.median(iters)),
                                   ms_per_solve=1e3 * dt / n)
        RESULTS.setdefault(name, {})["ik"] = stats
        assert stats["core x0.30-0.60"]["success"] >= 0.97, (name, stats)


def test_topdown_yaw_axes():
    for name, model, robot in scenes():
        data = reset_home(model, robot)
        ik = IKSolver(model, robot)
        ik.sync(data)
        q0 = arm_qpos(model, data, robot)
        out = {}
        for yaw in (0.0, np.pi / 2, -np.pi / 4):
            r = ik.solve(q0, np.array([0.45, 0.05, 0.2]), topdown_quat(robot, yaw))
            assert r.ok, (name, yaw, r)
            d2 = mujoco.MjData(model)
            d2.qpos[:] = data.qpos
            d2.qpos[robot.ids(model)["arm_qpos_adr"]] = r.q
            mujoco.mj_forward(model, d2)
            ax = closing_axis_base(model, d2, robot)
            _, R = robot.tcp_pose_base(model, d2)
            approach = R[:, 2]
            out[f"{yaw:+.2f}"] = dict(closing_axis=np.round(ax, 3).tolist(), approach=np.round(approach, 3).tolist(),
                                      yaw_of_tcp=round(yaw_of_tcp(robot, R), 4))
            expected = np.array([-np.sin(yaw), np.cos(yaw), 0.0])  # yaw=0 -> base Y, yaw=pi/2 -> base X
            assert abs(float(np.dot(ax, expected))) > 0.995, (name, yaw, ax)
            assert approach[2] < -0.995, (name, yaw, approach)       # TCP z axis points down (approach)
            assert abs(np.angle(np.exp(1j * (yaw_of_tcp(robot, R) - yaw)))) < 0.02
        # home pose yaw
        _, Rh = robot.tcp_pose_base(model, data)
        out["home_yaw"] = round(yaw_of_tcp(robot, Rh), 3)
        out["home_tcp"] = np.round(robot.tcp_pose_base(model, data)[0], 3).tolist()
        RESULTS.setdefault(name, {})["yaw_axes"] = out


def test_cartesian_execution():
    for name, model, robot in scenes():
        rows = []
        for gc, vff in ((True, True), (True, False), (False, False)):
            data = reset_home(model, robot, cube_base_xy=(0.3, 0.35))   # cube out of the way
            ik = IKSolver(model, robot)
            ex = MotionExecutor(model, robot, CONTROL_DT, gravity_compensation=gc, velocity_feedforward=vff)
            ex.hold_current(data)
            p_home, _ = robot.tcp_pose_base(model, data)
            targets = [(p_home + [0.10, 0.10, -0.12], 0.0), (p_home + [0.0, -0.12, -0.05], 0.8),
                       (p_home + [-0.08, -0.05, 0.08], -0.6), (p_home + [0.05, 0.12, -0.15], 0.0)]
            for pos, yaw in targets:
                yaw_now = yaw_of_tcp(robot, robot.tcp_pose_base(model, data)[1])
                yaw = yaw_now + np.angle(np.exp(1j * (yaw - yaw_now)))
                t0 = data.time
                track, line = [], []
                p_start = robot.tcp_pose_base(model, data)[0]
                seg = pos - p_start
                plan, reason = plan_cartesian(model, robot, ik, data, pos, topdown_quat(robot, yaw), speed_mps=SPEED,
                                              control_dt=CONTROL_DT, max_duration_s=MAX_DUR, settle_ticks=SETTLE)
                assert plan is not None, (name, reason)
                h = ex.submit(plan)
                k = 0
                while not h.done():
                    ex.tick(data)
                    mujoco.mj_step(model, data, nstep=N_SUB)
                    pm = robot.tcp_pose_base(model, data)[0]
                    if k < plan.n_ticks:   # TCP tracking error vs the planned path
                        pk, _ = ik.fk(plan.arm_q[k])
                        track.append(np.linalg.norm(pm - pk))
                    lam = np.clip(np.dot(pm - p_start, seg) / np.dot(seg, seg), 0, 1)
                    line.append(np.linalg.norm(pm - (p_start + lam * seg)))   # cross-track deviation
                    k += 1
                e_p, e_r = tcp_err(model, data, robot, pos, yaw)
                rows.append(dict(gc=gc, vff=vff, pos_err_mm=1e3 * e_p, rot_err=e_r, dur_s=data.time - t0,
                                 track_max_mm=1e3 * max(track), line_dev_max_mm=1e3 * max(line),
                                 status=h.outcome.status))
                if gc and vff:
                    assert h.outcome.status == "done"
                    assert e_p < 5e-3 and e_r < 0.03, (name, e_p, e_r)
        RESULTS.setdefault(name, {})["cartesian"] = rows


def test_guarded_and_hold():
    for name, model, robot in scenes():
        out = {}
        # (1) closed gripper descends onto the cube top -> stops with other == "object"
        data = reset_home(model, robot, cube_base_xy=(0.45, 0.0))
        ik = IKSolver(model, robot)
        ex = MotionExecutor(model, robot, CONTROL_DT)
        ex.hold_current(data)
        grip(model, data, robot, ex, "close")
        assert move(model, data, robot, ik, ex, [0.45, 0.0, 0.12]).status == "done"
        cube0 = cube_pos_base(model, data, robot)
        o = move(model, data, robot, ik, ex, [0.45, 0.0, 0.0], guarded=True)
        assert o.status == "contact", (name, o)
        assert o.contact["other"] == "object", o.contact
        z_stop = robot.tcp_pose_base(model, data)[0][2]
        run_idle(model, data, ex, 0.5)
        z_after = robot.tcp_pose_base(model, data)[0][2]
        cube1 = cube_pos_base(model, data, robot)
        out["onto_cube"] = dict(contact=o.contact["body"], other=o.contact["other"], tcp_z_stop=round(z_stop, 4),
                                drift_mm=round(1e3 * abs(z_after - z_stop), 2),
                                cube_moved_mm=round(1e3 * float(np.linalg.norm(cube1 - cube0)), 2),
                                t_s=round(o.sim_time_s, 2))
        assert abs(z_after - z_stop) < 3e-3 and np.linalg.norm(cube1 - cube0) < 5e-3
        # (2) descent onto the table / floor away from the cube
        assert move(model, data, robot, ik, ex, [0.40, -0.2, 0.10]).status == "done"
        o = move(model, data, robot, ik, ex, [0.40, -0.2, -0.05], guarded=True)
        assert o.status == "contact" and o.contact["other"] in ("table", "floor"), (name, o)
        out["onto_table"] = dict(other=o.contact["other"], body=o.contact["body"],
                                 tcp_z_stop=round(float(robot.tcp_pose_base(model, data)[0][2]), 4))
        # (3) lifting off the table while touching it must not stop (motion points away from the contact)
        assert move(model, data, robot, ik, ex, [0.40, -0.2, 0.10], guarded=True).status == "done"
        # (4) sideways guarded move at low height into the side of the cube -> stops on the object
        cube_now = cube_pos_base(model, data, robot)
        assert move(model, data, robot, ik, ex, [cube_now[0], cube_now[1] - 0.12, 0.10]).status == "done"
        assert move(model, data, robot, ik, ex, [cube_now[0], cube_now[1] - 0.12, 0.03]).status == "done"
        o = move(model, data, robot, ik, ex, [cube_now[0], cube_now[1] + 0.05, 0.03], guarded=True)
        assert o.status == "contact" and o.contact["other"] == "object", (name, o)
        out["sideways_into_cube"] = dict(body=o.contact["body"], approach=o.contact["approach"],
                                         cube_pushed_mm=round(1e3 * float(np.linalg.norm(
                                             cube_pos_base(model, data, robot) - cube_now)), 2))
        RESULTS.setdefault(name, {})["guarded"] = out


def test_scripted_pick():
    for name, model, robot in scenes():
        cube_xy = (0.47, -0.04)
        data = reset_home(model, robot, cube_base_xy=cube_xy)
        set_cube_base(model, data, robot, [cube_xy[0], cube_xy[1], CUBE_HALF], yaw=0.3)
        ik = IKSolver(model, robot)
        ex = MotionExecutor(model, robot, CONTROL_DT)
        ex.hold_current(data)
        run_idle(model, data, ex, 0.3)
        c0 = cube_pos_base(model, data, robot)
        yaw = 0.3
        log = {}
        assert move(model, data, robot, ik, ex, [c0[0], c0[1], 0.15], yaw).status == "done"
        assert move(model, data, robot, ik, ex, [c0[0], c0[1], c0[2] + 0.005], yaw).status == "done"
        log["pre_grasp_err_mm"] = round(1e3 * tcp_err(model, data, robot, [c0[0], c0[1], c0[2] + 0.005], yaw)[0], 2)
        o = grip(model, data, robot, ex, "close")
        log["close_s"] = round(o.sim_time_s, 2)
        # regression: the held cube already touches the table at plan start -> a guarded lift must not stop
        o = move(model, data, robot, ik, ex, [c0[0], c0[1], c0[2] + 0.03], yaw, guarded=True)
        assert o.status == "done", (name, o)
        tact = contacts.gripper_contacts(model, data, robot)
        log["tactile_after_close"] = tact
        log["opening_mm"] = round(1e3 * robot.gripper_opening(model, data), 1)
        assert tact["holding"], (name, tact)
        o = move(model, data, robot, ik, ex, [c0[0], c0[1], c0[2] + 0.105], yaw)
        assert o.status == "done"
        run_idle(model, data, ex, 0.5)
        c1 = cube_pos_base(model, data, robot)
        log["cube_dz_mm"] = round(1e3 * float(c1[2] - c0[2]), 1)
        log["holding_after_lift"] = contacts.gripper_contacts(model, data, robot)["holding"]
        assert c1[2] - c0[2] > 0.08, (name, c0, c1)
        # guarded place: held cube lands on the table -> contact reported as "held_object"
        o = move(model, data, robot, ik, ex, [c0[0], c0[1] + 0.08, c0[2] - 0.02], yaw, guarded=True)
        log["guarded_place"] = dict(status=o.status, contact=o.contact and {k: o.contact[k] for k in ("body", "other")})
        assert o.status == "contact" and o.contact["body"] == "held_object", o
        grip(model, data, robot, ex, "open")
        assert move(model, data, robot, ik, ex, [c0[0], c0[1] + 0.08, 0.12], yaw).status == "done"
        c2 = cube_pos_base(model, data, robot)
        log["placed_cube_z_mm"] = round(1e3 * float(c2[2]), 1)
        assert abs(c2[2] - CUBE_HALF) < 5e-3
        RESULTS.setdefault(name, {})["pick"] = log


def test_rejections_and_api():
    model, robot = build_panda_scene()
    data = reset_home(model, robot)
    ik = IKSolver(model, robot)
    plan, reason = plan_cartesian(model, robot, ik, data, np.array([1.4, 0.0, 0.2]), topdown_quat(robot, 0.0),
                                  speed_mps=SPEED, control_dt=CONTROL_DT, max_duration_s=MAX_DUR, settle_ticks=0)
    assert plan is None and "reachable" in reason, reason
    RESULTS.setdefault("api", {})["unreachable_reason"] = reason
    # duration cap
    p, _ = robot.tcp_pose_base(model, data)
    plan, _ = plan_cartesian(model, robot, ik, data, p + [0.0, 0.25, 0.0], topdown_quat(robot, 0.0),
                             speed_mps=0.05, control_dt=CONTROL_DT, max_duration_s=1.0, settle_ticks=3)
    assert plan is not None and plan.n_ticks == 50 and plan.settle_ticks == 3
    # joint plan
    q0 = arm_qpos(model, data, robot)
    jp = plan_joint(q0, q0 + 0.5, max_joint_speed=1.0, control_dt=CONTROL_DT, settle_ticks=5)
    assert jp.arm_q.shape == (25, 7) and np.allclose(jp.arm_q[-1], q0 + 0.5) and jp.kind == "home"
    gp = plan_gripper(robot, data, "close", control_dt=CONTROL_DT, duration_s=1.0, model=model)
    assert gp.arm_q.shape == (50, 0) and gp.gripper_ctrl[0] < 255 and gp.gripper_ctrl[-1] == 0.0
    # threaded wait + abort
    ex = MotionExecutor(model, robot, CONTROL_DT)
    ex.hold_current(data)
    h1 = ex.submit(jp)
    h2 = ex.submit(gp)
    got = {}
    th = threading.Thread(target=lambda: got.setdefault("o", h2.wait(5.0)))
    th.start()
    for _ in range(5):
        ex.tick(data)
        mujoco.mj_step(model, data, nstep=N_SUB)
    assert ex.busy() and not h1.done()
    ex.abort_all()
    th.join(2.0)
    assert h1.outcome.status == "aborted" and got["o"].status == "aborted" and not ex.busy()
    q_meas = arm_qpos(model, data, robot)
    ex.tick(data)
    assert np.allclose(ex.targets()[0], q_meas)
    assert h1.wait(0.0) is not None
    h3 = ex.submit(plan_joint(q_meas, q_meas, max_joint_speed=1.0, control_dt=CONTROL_DT, settle_ticks=0))
    assert h3.wait(0.01) is None   # not ticked yet -> timeout returns None


def test_large_yaw_and_symmetric_gripper():
    """Large yaw rotations: never a per-tick joint jump > 0.25 rad; with symmetric_gripper=True the planner
    uses the pi-flipped equivalent when it is much shorter in joint space (avoids Panda joint7 limit)."""
    out = {}
    for name, model, robot in scenes():
        data = reset_home(model, robot)
        ik = IKSolver(model, robot)
        p, _ = robot.tcp_pose_base(model, data)
        q0 = arm_qpos(model, data, robot)
        for yaw in (1.5, -1.5, 3.0, -3.0):
            for sym in (False, True):
                plan, reason = plan_cartesian(model, robot, ik, data, p, topdown_quat(robot, yaw), speed_mps=SPEED,
                                              control_dt=CONTROL_DT, max_duration_s=MAX_DUR, settle_ticks=0,
                                              symmetric_gripper=sym)
                if plan is None:
                    assert reason.startswith("Rejected"), reason
                    continue
                steps = np.abs(np.diff(np.vstack([q0, plan.arm_q]), axis=0))
                assert steps.max() <= 0.25
                out[f"{name} yaw{yaw:+.1f} sym={sym}"] = round(float(steps.sum()), 2)
                if sym and abs(yaw) > 2.5:
                    assert reason.startswith("ok (used the equivalent"), reason
                    assert steps.sum() < 0.5
    RESULTS.setdefault("api", {})["joint_travel_large_yaw"] = out


def _print_results():
    import json
    print(json.dumps(RESULTS, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    t_all = time.perf_counter()
    failed = 0
    for t in tests:
        t0 = time.perf_counter()
        try:
            t()
            print(f"PASS {t.__name__} ({time.perf_counter() - t0:.1f}s)")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc()
            print(f"FAIL {t.__name__}: {exc!r}")
    _print_results()
    rows = measure_2f85_opening()
    print("2F-85 (ctrl, driver q, pad gap m):", [(round(c), round(q, 4), round(g, 4)) for c, q, g in rows])
    print("2F-85 opening cubic (q -> m):", np.round(_f85_poly(), 5).tolist())
    print(f"{len(tests) - failed}/{len(tests)} passed in {time.perf_counter() - t_all:.1f}s")
    sys.exit(1 if failed else 0)
