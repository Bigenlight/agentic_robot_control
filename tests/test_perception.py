"""Perception tests: camera calibration / projection / deprojection against real MuJoCo renders, and overlays.

Run: .venv/bin/python tests/test_perception.py   (headless, MUJOCO_GL=egl)
The scene is built here (no robot model needed): a table, three coloured 4 cm cubes, and cameras placed
relative to a NON-identity robot base pose supplied by a tiny RobotSpec-like stub.
"""
from __future__ import annotations

import math
import os
import sys
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from arc.perception import camera as cam  # noqa: E402
from arc.perception.overlay import annotate, png_bytes  # noqa: E402

W, H = 640, 480
BASE_POS = np.array([-0.45, 0.12, 0.35])
BASE_YAW = math.radians(28.0)
TABLE_TOP_WORLD = 0.40
TABLE_Z_BASE = TABLE_TOP_WORLD - BASE_POS[2]          # 0.05 (base frame is only yawed)
HALF = 0.02
CUBES_BASE = {   # cube centres in the BASE frame + their own yaw
    "red": (np.array([0.45, 0.10, TABLE_Z_BASE + HALF]), 0.3, "1 0.1 0.1 1"),
    "green": (np.array([0.55, -0.12, TABLE_Z_BASE + HALF]), -0.5, "0.1 0.9 0.1 1"),
    "blue": (np.array([0.35, -0.05, TABLE_Z_BASE + HALF]), 0.0, "0.1 0.2 1 1"),
}


def _Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


BASE_R = _Rz(BASE_YAW)


class StubRobot:
    """Only what camera.calibrate needs: base_pose_world(model, data) -> (pos, R)."""

    def base_pose_world(self, model, data):
        return BASE_POS.copy(), BASE_R.copy()

    def world_to_base(self, p):
        return BASE_R.T @ (np.asarray(p, float) - BASE_POS)

    def base_to_world(self, p):
        return BASE_R @ np.asarray(p, float) + BASE_POS


ROBOT = StubRobot()


def _look_at_xyaxes(pos_b, target_b, roll_deg=0.0):
    """MuJoCo xyaxes (world frame) for a camera at pos_b looking at target_b (both base frame)."""
    f = np.asarray(target_b, float) - np.asarray(pos_b, float)
    f /= np.linalg.norm(f)
    right = np.cross(f, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, f)
    r = math.radians(roll_deg)
    right, up = math.cos(r) * right + math.sin(r) * up, -math.sin(r) * right + math.cos(r) * up
    xa, ya = BASE_R @ right, BASE_R @ up
    return " ".join(f"{x:.9f}" for x in (*xa, *ya))


def _w(p_b):
    return " ".join(f"{x:.9f}" for x in ROBOT.base_to_world(p_b))


def scene_xml(offsamples: int = 4) -> str:
    cubes = ""
    for name, (c_b, yaw, rgba) in CUBES_BASE.items():
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, _Rz(BASE_YAW + yaw).reshape(9))
        cubes += (f'<body name="{name}" pos="{_w(c_b)}" quat="{" ".join(map(str, q))}">'
                  f'<geom name="{name}" type="box" size="{HALF} {HALF} {HALF}" rgba="{rgba}"/></body>\n')
    top_x, top_y = BASE_R @ [0, -1, 0], BASE_R @ [1, 0, 0]      # image right = -y_base, image up = +x_base
    wrist_pos = ROBOT.base_to_world([0.45, 0.0, 0.50])
    return f"""
<mujoco model="perception_test">
  <visual><global offwidth="1280" offheight="960"/><quality offsamples="{offsamples}"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.5 0.5 0.5"/></visual>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" diffuse="0.6 0.6 0.6"/>
    <geom name="table" type="box" pos="0 0 {TABLE_TOP_WORLD / 2}" size="0.6 0.5 {TABLE_TOP_WORLD / 2}"
          rgba="0.62 0.5 0.38 1"/>
    {cubes}
    <camera name="top_cam" pos="{_w([0.45, 0.0, 1.10])}"
            xyaxes="{' '.join(f'{x:.9f}' for x in (*top_x, *top_y))}" fovy="50"/>
    <camera name="front_cam" pos="{_w([1.15, 0.0, 0.65])}" xyaxes="{_look_at_xyaxes([1.15, 0, 0.65], [0.45, 0, 0.05])}"
            fovy="45"/>
    <camera name="side_cam" pos="{_w([0.45, 0.85, 0.45])}"
            xyaxes="{_look_at_xyaxes([0.45, 0.85, 0.45], [0.45, 0, 0.05], roll_deg=10)}" fovy="55"/>
    <camera name="sensor_cam" pos="{_w([0.30, -0.60, 0.80])}"
            xyaxes="{_look_at_xyaxes([0.30, -0.60, 0.80], [0.45, 0, 0.05])}"
            focal="0.004 0.0042" sensorsize="0.0064 0.0048" resolution="640 480" principal="0.0002 -0.0001"/>
    <body name="hand" pos="{' '.join(map(str, wrist_pos))}">
      <joint name="slide" type="slide" axis="0 0 1"/>
      <geom type="sphere" size="0.005" rgba="1 1 1 1" group="3"/>
      <camera name="wrist_cam" pos="0 0 0" xyaxes="{' '.join(f'{x:.9f}' for x in (*top_x, *top_y))}" fovy="60"/>
    </body>
  </worldbody>
</mujoco>"""


CAMS = ["top_cam", "front_cam", "side_cam", "sensor_cam", "wrist_cam"]


@lru_cache(maxsize=4)
def rendered(offsamples: int = 4):
    m = mujoco.MjModel.from_xml_string(scene_xml(offsamples))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, H, W)
    out = {}
    for c in CAMS:
        r.update_scene(d, camera=c)
        rgb = r.render().copy()
        r.enable_depth_rendering()
        r.update_scene(d, camera=c)
        dep = r.render().copy()
        r.disable_depth_rendering()
        r.enable_segmentation_rendering()
        r.update_scene(d, camera=c)
        seg = r.render().copy()
        r.disable_segmentation_rendering()
        calib = cam.calibrate(m, d, ROBOT, c, c.replace("_cam", ""), W, H)
        out[c] = (rgb, dep, seg, calib)
    r.close()
    return m, d, out


def _geom_mask(m, seg, name):
    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
    return (seg[..., 0] == gid) & (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))


# ------------------------------------------------------------------------------------------- tests
def test_extrinsics_in_base_frame():
    m, d, out = rendered()
    for c in CAMS:
        calib = out[c][3]
        cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, c)
        assert np.allclose(calib.t_base_cam, ROBOT.world_to_base(d.cam_xpos[cid]), atol=1e-9)
        R = calib.R_base_cam
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-9) and np.linalg.det(R) > 0.999
        # OpenCV axes: camera Z = -MuJoCo z, Y = -MuJoCo y (expressed in base)
        Rmj_b = BASE_R.T @ d.cam_xmat[cid].reshape(3, 3)
        assert np.allclose(R[:, 2], -Rmj_b[:, 2]) and np.allclose(R[:, 1], -Rmj_b[:, 1])
    top = out["top_cam"][3]
    assert np.allclose(top.view_dir, [0, 0, -1], atol=1e-6), top.view_dir
    print("extrinsics OK")


def test_intrinsics_fovy_and_sensor():
    _, _, out = rendered()
    top = out["top_cam"][3]
    f = (H / 2) / math.tan(math.radians(50) / 2)
    assert abs(top.fx - f) < 1e-6 and abs(top.fy - f) < 1e-6
    assert top.cx == (W - 1) / 2 and top.cy == (H - 1) / 2
    s = out["sensor_cam"][3]   # focal 4 mm on a 6.4 x 4.8 mm sensor at 640x480 -> 400 / 420 px
    assert abs(s.fx - 400.0) < 1e-3 and abs(s.fy - 420.0) < 1e-3, (s.fx, s.fy)
    assert abs(s.cx - 299.5) < 1e-3 and abs(s.cy - 249.5) < 1e-3, (s.cx, s.cy)
    print("intrinsics OK (fovy + sensor-size camera)")


def test_project_lands_on_cubes():
    m, _, out = rendered()
    for c in CAMS:
        rgb, dep, seg, calib = out[c]
        for name, (c_b, _, _) in CUBES_BASE.items():
            mask = _geom_mask(m, seg, name)
            if mask.sum() < 20:
                continue   # cube not visible from this camera (out of view / occluded)
            u, v, front = cam.project(calib, c_b)
            assert front
            assert mask[int(round(v)), int(round(u))], f"{c}: {name} centre projects to ({u:.1f},{v:.1f}) off-cube"
            vs, us = np.nonzero(mask)
            assert math.hypot(us.mean() - u, vs.mean() - v) < 6, (c, name, us.mean(), vs.mean(), u, v)
    # behind the camera
    u, v, front = cam.project(out["top_cam"][3], [0.45, 0.0, 2.0])
    assert not front and math.isnan(u)
    print("project OK")


def _check_top_surface(offsamples, tol_m):
    m, _, out = rendered(offsamples)
    worst = 0.0
    n = 0
    for c in CAMS:
        rgb, dep, seg, calib = out[c]
        for name, (c_b, _, _) in CUBES_BASE.items():
            top_pt = c_b + np.array([0.0, 0.0, HALF])
            u, v, front = cam.project(calib, top_pt)
            if not front or not calib.in_image(u, v):
                continue
            iu, iv = int(round(u)), int(round(v))
            if not _geom_mask(m, seg, name)[iv, iu]:
                continue   # top face not visible here
            # both at the exact projection and at the nearest integer pixel (what an agent would send)
            for (pu, pv), ref in (((u, v), top_pt), ((iu, iv), None)):
                p = cam.deproject(calib, pu, pv, dep)
                assert p is not None
                if ref is None:   # integer pixel: the surface point on that pixel's ray, on the top face
                    ref = cam.intersect_plane(calib, pu, pv, top_pt[2])
                err = float(np.linalg.norm(p - ref))
                worst = max(worst, err)
                n += 1
                assert err < tol_m, f"{c} {name}: deproject error {err * 1000:.2f} mm (offsamples={offsamples})"
    assert n >= 8, n
    return worst, n


def test_deproject_cube_tops():
    w4, n4 = _check_top_surface(4, 0.005)
    w0, n0 = _check_top_surface(0, 0.005)
    print(f"deproject cube tops OK: worst {w4 * 1000:.3f} mm (MSAA 4x, {n4} pts), "
          f"{w0 * 1000:.3f} mm (no MSAA, {n0} pts)")
    assert w4 < 0.001 and w0 < 0.001


def test_intersect_plane_matches_depth_on_table():
    m, _, out = rendered()
    rng = np.random.default_rng(0)
    errs, errs_naive = [], []
    for c in CAMS:
        rgb, dep, seg, calib = out[c]
        mask = _geom_mask(m, seg, "table")
        # stay off the table edges (depth discontinuities)
        inner = mask.copy()
        for sh in ((0, 2), (0, -2), (2, 0), (-2, 0)):
            inner &= np.roll(mask, sh, axis=(0, 1))
        vs, us = np.nonzero(inner)
        if len(us) == 0:
            continue
        picked = 0
        for k in rng.permutation(len(us)):
            if picked >= 60:
                break
            u, v = float(us[k]), float(vs[k])
            p_plane = cam.intersect_plane(calib, u, v, TABLE_Z_BASE)
            assert p_plane is not None
            pw = ROBOT.base_to_world(p_plane)
            if abs(pw[0]) > 0.59 or abs(pw[1]) > 0.49:
                continue   # the ray hits a vertical side face of the table, not its top
            picked += 1
            p_depth = cam.deproject(calib, u, v, dep)
            assert p_depth is not None
            errs.append(np.linalg.norm(p_plane - p_depth))
            # what you get ignoring the MSAA depth-sample offset (documented pitfall)
            z = dep[int(v), int(u)]
            p_naive = calib.R_base_cam @ (np.array([(u - calib.cx) / calib.fx, (v - calib.cy) / calib.fy, 1]) * z) \
                + calib.t_base_cam
            errs_naive.append(np.linalg.norm(p_plane - p_naive))
            assert abs(p_depth[2] - TABLE_Z_BASE) < 0.002
    errs = np.array(errs)
    print(f"intersect_plane vs depth on table OK: {len(errs)} px, max {errs.max() * 1000:.3f} mm, "
          f"mean {errs.mean() * 1000:.3f} mm (without MSAA offset correction: max "
          f"{max(errs_naive) * 1000:.2f} mm)")
    assert errs.max() < 0.002


def test_background_is_none():
    m, _, out = rendered()
    n = 0
    for c in CAMS:
        rgb, dep, seg, calib = out[c]
        bg = (seg[..., 0] < 0)
        # strictly inside the background (no geometry within 2 px)
        inner = bg.copy()
        for sh in ((0, 2), (0, -2), (2, 0), (-2, 0)):
            inner &= np.roll(bg, sh, axis=(0, 1))
        vs, us = np.nonzero(inner)
        for k in range(0, len(us), max(1, len(us) // 20)):
            assert cam.deproject(calib, float(us[k]), float(vs[k]), dep) is None
            n += 1
    assert n > 10
    assert cam.deproject(out["top_cam"][3], -5, 10, out["top_cam"][1]) is None   # outside the image
    print(f"background -> None OK ({n} px)")


def test_pixel_ray_roundtrip_and_plane():
    _, _, out = rendered()
    calib = out["side_cam"][3]
    for (u, v) in [(0, 0), (639, 479), (100.25, 333.75), (319.5, 239.5)]:
        o, dr = cam.pixel_ray(calib, u, v)
        assert abs(np.linalg.norm(dr) - 1) < 1e-12
        u2, v2, front = cam.project(calib, o + 0.7 * dr)
        assert front and abs(u2 - u) < 1e-9 and abs(v2 - v) < 1e-9
    # a ray pointing upward never hits a plane below... and the plane behind is rejected
    top = out["top_cam"][3]
    assert cam.intersect_plane(top, 320, 240, 5.0) is None
    p = cam.intersect_plane(top, 319.5, 239.5, TABLE_Z_BASE)
    assert np.allclose(p, [0.45, 0.0, TABLE_Z_BASE], atol=1e-9)
    print("pixel_ray / intersect_plane OK")


def test_moving_flag_and_text():
    _, _, out = rendered()
    assert out["wrist_cam"][3].moving and not any(out[c][3].moving for c in CAMS if c != "wrist_cam")
    t_front = cam.calib_text(out["front_cam"][3])
    t_top = cam.calib_text(out["top_cam"][3])
    t_wrist = cam.calib_text(out["wrist_cam"][3])
    print(t_front, t_top, t_wrist, sep="\n")
    # front camera looks back at the robot: image right = robot's left (+y), image down = toward camera (+x)
    assert "right (+u) ~ +y (robot's left)" in t_front and "down (+v) ~ +x (forward" in t_front
    # top camera: robot at the bottom of the image, robot's right on the image right
    assert "right (+u) ~ -y (robot's right)" in t_top and "down (+v) ~ -x (back" in t_top
    assert "fx=" in t_top and "looking along (+0.000, +0.000, -1.000)" in t_top
    assert "moves with the hand" in t_wrist
    side = cam.calib_text(out["side_cam"][3])
    assert "side:" in side
    print("calib_text OK")


def test_msaa_offset_measurement():
    meas4 = cam.measure_depth_sample_offset(4, 320, 240)
    meas0 = cam.measure_depth_sample_offset(0, 320, 240)
    print(f"measured depth-sample offset: 4x {meas4}, none {meas0} (table 4x {cam._MSAA_DEPTH_OFFSET[4]})")
    assert meas0 == (0.0, 0.0)
    if meas4 != cam._MSAA_DEPTH_OFFSET[4]:   # different GPU/driver: not an error of ours, but report loudly
        print("WARNING: this GL driver samples MSAA depth elsewhere; pass depth_offset_px=measure_... to calibrate")


def test_overlay_sample():
    m, d, out = rendered()
    rgb, dep, seg, calib = out["front_cam"]
    markers = []
    for name, (c_b, _, _) in CUBES_BASE.items():
        u, v, _ = cam.project(calib, c_b + [0, 0, HALF])
        markers.append((u, v, name))
    u, v, _ = cam.project(calib, [0.45, 0.0, 0.30])
    markers.append((u, v, "TCP"))
    markers += [(float("nan"), 3.0, "nan"), (-50.0, 100.0, "off"), (700.0, 100.0, "off")]
    img = annotate(rgb, grid_step_px=80, caption="front #12", markers=markers)
    assert img.shape == rgb.shape and img.dtype == np.uint8
    diff = np.abs(img.astype(int) - rgb.astype(int)).sum(-1)
    changed = (diff > 0).mean()
    assert 0.01 < changed < 0.25, changed           # visible, but does not cover the scene
    # grid line pixels are changed, a pixel between lines is untouched
    assert diff[300, 160] > 0 and diff[300, 200] == 0
    out_dir = ROOT / "docs" / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "overlay_sample.png").write_bytes(png_bytes(img))
    # top camera + larger image as well
    big = annotate(np.ascontiguousarray(np.repeat(np.repeat(out["top_cam"][0], 2, 0), 2, 1)),
                   grid_step_px=160, caption="top #3", markers=[(640, 480, "TCP")])
    assert big.shape == (960, 1280, 3) and (big != np.repeat(np.repeat(out["top_cam"][0], 2, 0), 2, 1)).any()
    plain = annotate(rgb, grid_step_px=None, caption="", markers=[])
    assert np.array_equal(plain, rgb)
    from PIL import Image
    import io
    back = np.asarray(Image.open(io.BytesIO(png_bytes(img))))
    assert np.array_equal(back, img)
    print(f"overlay OK ({changed * 100:.1f}% of pixels touched) -> docs/images/overlay_sample.png")


TESTS = [test_extrinsics_in_base_frame, test_intrinsics_fovy_and_sensor, test_project_lands_on_cubes,
         test_deproject_cube_tops, test_intersect_plane_matches_depth_on_table, test_background_is_none,
         test_pixel_ray_roundtrip_and_plane, test_moving_flag_and_text, test_msaa_offset_measurement,
         test_overlay_sample]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
        except Exception:   # noqa: BLE001
            failed += 1
            import traceback
            print(f"FAIL {t.__name__}")
            traceback.print_exc()
    print(f"{len(TESTS) - failed}/{len(TESTS)} perception tests passed")
    sys.exit(1 if failed else 0)
