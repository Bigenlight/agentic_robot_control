"""Camera calibration, projection and pixel -> 3D helpers (all geometry in the ROBOT BASE FRAME).

Conventions (docs/CONTRACT.md sections 3 and 7):
- Pixel (u, v) = (column, row), origin top-left, pixel CENTRES at integer coordinates (OpenCV).
- Camera frame = OpenCV: X right, Y down, Z forward. MuJoCo cameras look along -z with y up, so
  R_cv = R_mj @ diag(1, -1, -1).
- `R_base_cam` columns are the camera X, Y, Z axes expressed in the base frame; `t_base_cam` is the
  camera centre in the base frame. A point p_base maps to p_cam = R_base_cam.T @ (p_base - t_base_cam).
- MuJoCo `Renderer` depth is metric z-depth (distance along the optical axis, NOT along the ray);
  background pixels read the far clip distance.

Verified numerically against mujoco 4.1 renders (tests/test_perception.py):
- cx = (W - 1) / 2, cy = (H - 1) / 2 and fx = fy = (H / 2) / tan(fovy / 2) for `fovy` cameras (the
  principal point sits between the two middle pixels for even sizes). Cameras declared with
  `sensorsize`/`focal`/`principal` are handled too (intrinsics read from the GL frustum MuJoCo uses).
- With multisampling (`<visual><quality offsamples>`; MuJoCo default 4) the depth image is NOT sampled at
  the pixel centre but at MSAA sample 0 (colour is the average of all samples, i.e. centred). For 4x this
  is (du, dv) = (-0.125, +0.375) px on NVIDIA (EGL and GLX alike); ignoring it costs ~1 mm rms and up to
  ~1 cm at grazing angles. `CameraCalib.depth_offset_px` stores the offset; `deproject` compensates.
  `measure_depth_sample_offset()` re-measures it on the current GL backend if you do not trust the table.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

# Depth-sample offset (du, dv) in pixels for MuJoCo offscreen MSAA levels, measured on NVIDIA (RTX 3060,
# driver 595, EGL + GLX identical). These are the standard (D3D10.1+/GL) sample-0 positions.
_MSAA_DEPTH_OFFSET = {
    0: (0.0, 0.0),
    1: (0.0, 0.0),
    2: (-0.25, 0.25),
    4: (-0.125, 0.375),
    8: (-0.1875, 0.3125),
    16: (-0.1875, 0.0625),
}

_BG_FRACTION = 0.98   # depth >= this fraction of the far clip distance counts as background


@dataclass
class CameraCalib:
    label: str                   # agent-facing label ("front", "top", "wrist", ...)
    name: str                    # MJCF camera name
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    R_base_cam: np.ndarray       # (3, 3) columns = camera X (right), Y (down), Z (forward) in base frame
    t_base_cam: np.ndarray       # (3,) camera centre in base frame [m]
    fovy_deg: float              # vertical field of view [deg]
    # --- additions beyond the contract (all defaulted, backwards compatible) ---
    moving: bool = False         # camera is carried by a jointed body (e.g. wrist): pose valid only now
    far_m: float = math.inf      # far clip distance of the depth renderer [m] (background threshold)
    depth_offset_px: tuple[float, float] = (0.0, 0.0)  # where the depth image is sampled vs pixel centre

    # ------------------------------------------------------------------ helpers
    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    @property
    def view_dir(self) -> np.ndarray:
        """Unit optical axis (camera +Z) in the base frame."""
        return np.asarray(self.R_base_cam)[:, 2].copy()

    def in_image(self, u: float, v: float) -> bool:
        return -0.5 <= u <= self.width - 0.5 and -0.5 <= v <= self.height - 0.5


# ---------------------------------------------------------------------------- calibration
def _chain_has_joint(model: mujoco.MjModel, body_id: int) -> bool:
    b = int(body_id)
    while b > 0:
        if model.body_jntnum[b] > 0 or model.body_mocapid[b] >= 0:
            return True
        b = int(model.body_parentid[b])
    return False


def _is_moving_camera(model: mujoco.MjModel, cam_id: int) -> bool:
    if _chain_has_joint(model, model.cam_bodyid[cam_id]):
        return True
    mode = int(model.cam_mode[cam_id])
    tracking = (int(mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY), int(mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODYCOM))
    if mode in tracking and model.cam_targetbodyid[cam_id] >= 0:
        return _chain_has_joint(model, model.cam_targetbodyid[cam_id])
    return False


def _gl_frustum(model: mujoco.MjModel, data: mujoco.MjData, cam_id: int):
    """(center, halfwidth, bottom, top, near) of the GL frustum MuJoCo renders this camera with.
    halfwidth == 0 means "derive from the viewport aspect ratio" (fovy cameras)."""
    scn = mujoco.MjvScene(model, maxgeom=1)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
    cam.fixedcamid = cam_id
    mujoco.mjv_updateCamera(model, data, cam, scn)
    g = scn.camera[0]
    return float(g.frustum_center), float(g.frustum_width), float(g.frustum_bottom), float(g.frustum_top), \
        float(g.frustum_near), float(g.frustum_far)


def msaa_depth_offset(model: mujoco.MjModel) -> tuple[float, float]:
    """Table lookup of the depth-sample offset for the model's offscreen MSAA level."""
    n = int(model.vis.quality.offsamples)
    if n in _MSAA_DEPTH_OFFSET:
        return _MSAA_DEPTH_OFFSET[n]
    # unknown level: closest known one (error stays < 0.5 px either way)
    k = min(_MSAA_DEPTH_OFFSET, key=lambda s: abs(s - n))
    return _MSAA_DEPTH_OFFSET[k]


def calibrate(model: mujoco.MjModel, data: mujoco.MjData, robot, cam_name: str, label: str,
              width: int, height: int, *, depth_offset_px: tuple[float, float] | None = None) -> CameraCalib:
    """Calibration of MJCF camera `cam_name` for images of `width` x `height`, from the CURRENT `data`
    (mj_forward/mj_step must have run so cam_xpos/cam_xmat are valid). Extrinsics are expressed in the
    robot base frame (`robot.base_pose_world(model, data)`; robot=None means base frame = world frame).
    `depth_offset_px` overrides the MSAA depth-sample offset (default: table by offsamples)."""
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    if cid < 0:
        raise KeyError(f"camera {cam_name!r} not in model")
    proj = int(model.cam_projection[cid]) if hasattr(model, "cam_projection") else 0
    if proj != int(mujoco.mjtProjection.mjPROJ_PERSPECTIVE):
        raise ValueError(f"camera {cam_name!r}: only perspective cameras are supported (projection={proj})")
    W, H = int(width), int(height)

    center, halfw, bottom, top, near, far = _gl_frustum(model, data, cid)
    if halfw <= 0.0:
        # fovy camera: symmetric frustum, horizontal extent follows the viewport aspect ratio.
        # Computed in float64 from cam_fovy (the GL frustum is float32).
        fovy_deg = float(model.cam_fovy[cid])
        fx = fy = (H / 2.0) / math.tan(math.radians(fovy_deg) / 2.0)
        cx, cy = (W - 1) / 2.0, (H - 1) / 2.0
    else:
        # sensor-size / focal-length camera: near-plane window [left, right] x [bottom, top] maps onto the
        # full viewport (pixel EDGES); pixel centres are at integer coordinates -> subtract 0.5.
        # Image rows go down, GL y goes up.
        left, right = center - halfw, center + halfw
        fx = W * near / (right - left)
        fy = H * near / (top - bottom)
        cx = W * (-left) / (right - left) - 0.5
        cy = H * top / (top - bottom) - 0.5
        fovy_deg = math.degrees(math.atan2(top, near) - math.atan2(bottom, near))

    R_mj_world = data.cam_xmat[cid].reshape(3, 3)
    R_cv_world = R_mj_world @ np.diag([1.0, -1.0, -1.0])
    p_world = data.cam_xpos[cid].copy()
    if robot is not None:
        bp, bR = robot.base_pose_world(model, data)
        bp, bR = np.asarray(bp, float), np.asarray(bR, float).reshape(3, 3)
    else:
        bp, bR = np.zeros(3), np.eye(3)
    R_base_cam = bR.T @ R_cv_world
    t_base_cam = bR.T @ (p_world - bp)

    if depth_offset_px is None:
        depth_offset_px = msaa_depth_offset(model)
    return CameraCalib(label=label, name=cam_name, width=W, height=H, fx=float(fx), fy=float(fy),
                       cx=float(cx), cy=float(cy), R_base_cam=R_base_cam, t_base_cam=t_base_cam,
                       fovy_deg=float(fovy_deg), moving=_is_moving_camera(model, cid), far_m=float(far),
                       depth_offset_px=(float(depth_offset_px[0]), float(depth_offset_px[1])))


# ---------------------------------------------------------------------------- geometry
def project(calib: CameraCalib, p_base) -> tuple[float, float, bool]:
    """Base-frame point -> (u, v, in_front). Behind the camera: (nan, nan, False).
    (u, v) may lie outside the image; check `calib.in_image(u, v)`."""
    p = np.asarray(calib.R_base_cam).T @ (np.asarray(p_base, float) - np.asarray(calib.t_base_cam))
    if p[2] <= 1e-9:
        return float("nan"), float("nan"), False
    return float(calib.fx * p[0] / p[2] + calib.cx), float(calib.fy * p[1] / p[2] + calib.cy), True


def _cam_dir(calib: CameraCalib, u: float, v: float) -> np.ndarray:
    """Un-normalised camera-frame direction with z = 1 through pixel (u, v)."""
    return np.array([(u - calib.cx) / calib.fx, (v - calib.cy) / calib.fy, 1.0])


def pixel_ray(calib: CameraCalib, u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
    """(origin, unit direction) in the base frame of the viewing ray through pixel (u, v)."""
    d = np.asarray(calib.R_base_cam) @ _cam_dir(calib, u, v)
    return np.asarray(calib.t_base_cam, float).copy(), d / np.linalg.norm(d)


def _valid_depth(calib: CameraCalib, z: float) -> bool:
    return bool(np.isfinite(z)) and z > 1e-6 and z < _BG_FRACTION * calib.far_m


def deproject(calib: CameraCalib, u: float, v: float, depth: np.ndarray, *,
              max_rel_spread: float = 0.03) -> np.ndarray | None:
    """Pixel (u, v) + metric z-depth image (H x W, as rendered for `calib`) -> base-frame 3D point of the
    visible surface, or None for background / far plane / outside the image.

    On smooth surfaces 1/z is interpolated bilinearly between the four nearest depth samples (exact for
    planes); across depth discontinuities (relative spread > max_rel_spread) the nearest valid sample is
    used and its own ray, so the result is always a real surface point (never a mid-air blend)."""
    depth = np.asarray(depth)
    H, W = depth.shape[:2]
    if not (-0.5 <= u <= W - 0.5 and -0.5 <= v <= H - 0.5):
        return None
    du, dv = calib.depth_offset_px
    gu, gv = u - du, v - dv          # position in "depth sample index" space
    i0 = int(min(max(math.floor(gu), 0), W - 2))
    j0 = int(min(max(math.floor(gv), 0), H - 2))
    a = min(max(gu - i0, 0.0), 1.0)
    b = min(max(gv - j0, 0.0), 1.0)
    zs = np.array([depth[j0, i0], depth[j0, i0 + 1], depth[j0 + 1, i0], depth[j0 + 1, i0 + 1]], float)
    ok = [_valid_depth(calib, z) for z in zs]
    R, t = np.asarray(calib.R_base_cam), np.asarray(calib.t_base_cam, float)
    if all(ok) and (zs.max() - zs.min()) <= max_rel_spread * zs.min():
        inv = 1.0 / zs
        inv_z = (1 - a) * (1 - b) * inv[0] + a * (1 - b) * inv[1] + (1 - a) * b * inv[2] + a * b * inv[3]
        return R @ (_cam_dir(calib, u, v) / inv_z) + t
    # discontinuity / partial background: the nearest sample decides (background -> None), and its
    # point is taken on its own (offset) ray
    cand = [(i0, j0, zs[0], ok[0]), (i0 + 1, j0, zs[1], ok[1]), (i0, j0 + 1, zs[2], ok[2]),
            (i0 + 1, j0 + 1, zs[3], ok[3])]
    i, j, z, good = min(cand, key=lambda c: (c[0] - gu) ** 2 + (c[1] - gv) ** 2)
    if not good:
        return None
    return R @ (_cam_dir(calib, i + du, j + dv) * z) + t


def intersect_plane(calib: CameraCalib, u: float, v: float, z: float) -> np.ndarray | None:
    """Intersection of the pixel's viewing ray with the horizontal base-frame plane {z = z}, or None if the
    ray is parallel to it or the plane is behind the camera."""
    o, d = pixel_ray(calib, u, v)
    if abs(d[2]) < 1e-9:
        return None
    s = (float(z) - o[2]) / d[2]
    if s <= 1e-6:
        return None
    return o + s * d


# ---------------------------------------------------------------------------- text for the agent
_AXIS_LONG = {
    (0, 1): "+x (forward, away from the robot)", (0, -1): "-x (back, toward the robot)",
    (1, 1): "+y (robot's left)", (1, -1): "-y (robot's right)",
    (2, 1): "+z (up)", (2, -1): "-z (down)",
}
_AXIS_SHORT = {(0, 1): "forward", (0, -1): "back", (1, 1): "robot's left", (1, -1): "robot's right",
               (2, 1): "up", (2, -1): "down"}


def _describe_dir(d: np.ndarray) -> str:
    d = np.asarray(d, float)
    d = d / (np.linalg.norm(d) + 1e-12)
    order = np.argsort(-np.abs(d))
    k1, k2 = int(order[0]), int(order[1])
    s1, s2 = int(np.sign(d[k1])), int(np.sign(d[k2]))
    if abs(d[k2]) > 0.38:                      # > ~22 deg off the main axis: say it is diagonal
        ax = "xyz"
        return (f"{'+' if s1 > 0 else '-'}{ax[k1]}/{'+' if s2 > 0 else '-'}{ax[k2]} diagonal "
                f"({_AXIS_SHORT[(k1, s1)]} and {_AXIS_SHORT[(k2, s2)]})")
    return _AXIS_LONG[(k1, s1)]


def image_directions(calib: CameraCalib) -> tuple[str, str]:
    """Plain-English base-frame directions of image right (+u) and image down (+v) for points on a
    horizontal surface seen near the image centre."""
    X, Y = np.asarray(calib.R_base_cam)[:, 0], np.asarray(calib.R_base_cam)[:, 1]
    zhat = np.array([0.0, 0.0, 1.0])
    # +u keeps v = cy: plane spanned by X, Z (normal Y) cut by a horizontal plane -> Y x z
    du = np.cross(Y, zhat)
    if np.linalg.norm(du) < 0.2:               # camera looks (almost) horizontally: use X's footprint
        du = np.array([X[0], X[1], 0.0])
    if np.dot(du, X) < 0:
        du = -du
    right = _describe_dir(du) if np.linalg.norm(du) > 1e-6 else _describe_dir(X)
    dv = np.cross(X, zhat)
    if np.linalg.norm(dv) < 1e-6 or abs(np.dot(dv / np.linalg.norm(dv), Y)) < 0.2:
        down = _describe_dir(Y)                # looking horizontally: down in the image is mostly -z
    else:
        if np.dot(dv, Y) < 0:
            dv = -dv
        down = _describe_dir(dv)
    return right, down


def calib_text(calib: CameraCalib) -> str:
    """Compact calibration block for get_task_info (LLM-friendly, base frame, metres)."""
    R = np.asarray(calib.R_base_cam)
    t = np.asarray(calib.t_base_cam)
    z = R[:, 2]
    kind = "moves with the hand (pose below is the CURRENT one)" if calib.moving else "fixed"
    rows = "; ".join("[" + ", ".join(f"{x:+.3f}" for x in R[i]) + "]" for i in range(3))
    right, down = image_directions(calib)
    where = "currently, on a horizontal surface" if calib.moving else "on the table"
    return (
        f"{calib.label}: {kind} camera, {calib.width}x{calib.height} px, vertical FOV {calib.fovy_deg:.1f} deg\n"
        f"  intrinsics: fx={calib.fx:.1f} fy={calib.fy:.1f} cx={calib.cx:.1f} cy={calib.cy:.1f} px "
        f"(u = fx*X/Z + cx, v = fy*Y/Z + cy; camera X right, Y down, Z forward)\n"
        f"  position (base frame): x={t[0]:.3f} y={t[1]:.3f} z={t[2]:.3f} m; "
        f"looking along ({z[0]:+.3f}, {z[1]:+.3f}, {z[2]:+.3f})\n"
        f"  R_base_cam (columns = camera X, Y, Z in base frame): {rows}\n"
        f"  image directions ({where}): right (+u) ~ {right}; down (+v) ~ {down}"
    )


# ---------------------------------------------------------------------------- optional self-check
def measure_depth_sample_offset(offsamples: int = 4, width: int = 640, height: int = 480) -> tuple[float, float]:
    """Measure where the depth image is sampled relative to the pixel centre on the CURRENT GL backend
    (renders two tilted views of a plane with a private Renderer in the calling thread; ~0.1 s).
    Use it to override the built-in table, e.g. `calibrate(..., depth_offset_px=measured)`."""
    xml = f"""<mujoco><visual><global offwidth="{width}" offheight="{height}"/>
      <quality offsamples="{int(offsamples)}"/></visual><worldbody>
      <geom type="plane" size="5 5 .1"/>
      <camera name="a" pos="0 0 1" euler="35 0 0" fovy="60"/>
      <camera name="b" pos="0 0 1" euler="0 35 0" fovy="60"/></worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, height, width)
    try:
        r.enable_depth_rendering()
        vv, uu = np.mgrid[0:height, 0:width].astype(float)
        sets = []
        for cam in ("a", "b"):
            r.update_scene(d, camera=cam)
            dep = np.asarray(r.render(), float).copy()
            c = calibrate(m, d, None, cam, cam, width, height, depth_offset_px=(0.0, 0.0))
            R, tz = np.asarray(c.R_base_cam), float(c.t_base_cam[2])

            def zmodel(du, dv, R=R, tz=tz, c=c):
                dirs = np.stack([(uu + du - c.cx) / c.fx, (vv + dv - c.cy) / c.fy, np.ones_like(uu)], -1)
                return -tz / (dirs @ R.T)[..., 2]
            sets.append((dep, zmodel, dep < 0.9 * c.far_m))
        x = np.zeros(2)
        for _ in range(4):   # Gauss-Newton on the 2 offsets
            Js, es = [], []
            for dep, zmodel, mask in sets:
                z0 = zmodel(*x)
                es.append((dep - z0)[mask])
                Js.append(np.stack([((zmodel(x[0] + 1e-3, x[1]) - z0) / 1e-3)[mask],
                                    ((zmodel(x[0], x[1] + 1e-3) - z0) / 1e-3)[mask]], 1))
            x = x + np.linalg.lstsq(np.concatenate(Js), np.concatenate(es), rcond=None)[0]
        return float(round(x[0] * 16) / 16), float(round(x[1] * 16) / 16)   # sample grids are 1/16 px
    finally:
        r.close()
