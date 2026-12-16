"""Tiny stdlib HTTP client for the simulation server (docs/CONTRACT.md 6.1 / 7), plus the shared agent-facing
tool documentation and frame-saving helpers used by both the MCP server and the CLI.

    c = SimClient()                       # url from $ARC_SIM_URL or http://127.0.0.1:8765
    r = c.call("observe", cameras=["front", "wrist"])   # -> {"ok", "text", "images": [...], "data": {...}}
    c.health(); SimClient(url, admin_token=tok).admin("POST", "/admin/reset", {"seed": 1})

Errors: `call`/`health`/`admin` raise `SimUnreachable` (server down), `SimTimeout`, or `SimServerError`
(HTTP 5xx / malformed reply). Their str() is a readable one-liner meant to be shown to the agent as is.
An HTTP error whose body is still a protocol reply ({"ok": false, "text": ...}) is returned, not raised.
"""
from __future__ import annotations

import base64
import http.client
import json
import os
import re
import socket
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_URL = "http://127.0.0.1:8765"
DEFAULT_TIMEOUT_S = 120.0          # motions block until finished; finish() waits for the arm to be idle

# ----------------------------------------------------------------------------------------------------------
# Agent-facing tool documentation (single source for MCP descriptions and CLI help; same facts as 6.2).
# ----------------------------------------------------------------------------------------------------------
SERVER_INSTRUCTIONS = (
    "Tools for a simulated robot arm with a parallel gripper above a table. Units: metres and radians. "
    "All coordinates are in the ROBOT BASE FRAME: +x forward (away from the robot), +y robot's left, +z up. "
    "TCP = tool centre point, the midpoint between the finger pads. Grasps are top-down; only the yaw about +z "
    "is free. Start with get_task_info, then observe. Every action blocks until the motion is done and returns "
    "the MEASURED result plus fresh camera images; each image is also saved as a PNG (paths listed in the "
    "reply) so you can re-open it later. Send ONE motion at a time and look at its result before the next one: "
    "a motion sent in the same batch as another is refused. The host enforces all limits and explains "
    "rejections (the robot does not move then and no action is used). Success is decided by an external judge "
    "when you call finish."
)

TOOL_DOCS = {
    "get_task_info": (
        "Task briefing: the instruction, robot and gripper description, frame conventions, cameras with "
        "calibration (intrinsics; extrinsics in the robot base frame), table height, workspace bounds, per-call "
        "motion limits, probe mode and the remaining budget. Call it first. Read-only, free (no action budget)."
    ),
    "observe": (
        "Look: render the cameras NOW and return their images plus the robot state (TCP x, y, z, yaw; gripper "
        "opening; tactile contact; budget). Overlay on every image: pixel grid with coordinates written at the "
        "top and left borders (u = column, grows to the right; v = row, grows downward; origin top-left), a "
        "'+' at the projected TCP, and a caption '<camera> #<call>'. Read-only, free (no action budget)."
    ),
    "probe": (
        "Pixels -> 3D points in the robot base frame [m]. Give pixel coordinates (u, v) on the LATEST image you "
        "received from `camera` (read them off the grid). Returns x, y, z for each point, or 'no surface "
        "(background)'. Depth mode (default) returns the visible surface point, e.g. the z of an object's top "
        "face; translucent goal markers are invisible to it (it returns the surface behind them). If plane_z is "
        "given (any mode), the pixel's viewing ray is intersected with the horizontal plane z = plane_z instead - "
        "use it for markers (plane_z = the marker's centre height) and in plane mode (RGB-only setups, see "
        "get_task_info), where null means the table height. Typical use: probe the centre of an object's top "
        "face to get a grasp target. Read-only, free (no action budget)."
    ),
    "move_to": (
        "Move the TCP in a straight line to the absolute target (x, y, z) [m] in the robot base frame, gripper "
        "pointing straight down and rotated by yaw. Blocks until the motion ends and the arm has settled, then "
        "returns the MEASURED result (reached pose, error, contacts) and fresh images. The host validates every "
        "request (workspace bounds, max yaw change per call, reachability; values in get_task_info): a rejected "
        "request moves nothing, costs no action, and the reply says why. A target farther than the per-call "
        "distance limit is approached by exactly that limit along the line and the reply starts with PARTIAL "
        "and gives the remaining distance (call again) - in strict setups it is rejected instead (see "
        "get_task_info). If `gripper` is given it runs after the motion, also after a guarded contact stop (but 'close' only if the stop is within 1 cm of the target), "
        "not after a PARTIAL move. One motion per turn: a motion sent before you saw the previous action's "
        "result (e.g. several motions as parallel calls) is refused. Costs 1 action."
    ),
    "move_by": (
        "Relative move: target = MEASURED current TCP + (dx, dy, dz) [m] in the robot base frame, yaw = current "
        "yaw + dyaw [rad]; omitted components are 0. Otherwise identical to move_to (same validation, limits, "
        "result, images; a PARTIAL reply gives the remaining dx, dy, dz; one motion per turn; costs 1 action)."
    ),
    "gripper": (
        "Open or close the gripper and wait until it settles; the arm does not move. 'close' squeezes until "
        "the fingers stop (a grasp attempt). The reply gives the finger opening [m] and tactile contact "
        "('something is held between the fingers' = both fingers touch the same object). Costs 1 action."
    ),
    "go_home": (
        "Move the arm back to its home pose (joint-space motion; the gripper is unchanged). Use it to clear the "
        "camera views or to recover from an awkward pose (e.g. when a move is refused because a joint, often the "
        "wrist, is at its limit). Costs 1 action."
    ),
    "finish": (
        "End the task. status='success' submits your claim that the task is complete; an external judge checks "
        "the scene and the reply tells you whether to keep working (finish attempts are limited). "
        "status='give_up' ends the episode immediately as a failure. Does not use the action budget and is still "
        "possible after all actions are used up."
    ),
}

PARAM_DOCS = {
    "cameras": "Camera labels to render, e.g. [\"front\", \"wrist\"] (see get_task_info). Omit/null = default set.",
    "camera": "Label of the camera whose latest image the pixels refer to, e.g. \"top\".",
    "points": "1-8 pixel coordinates [[u, v], ...] (u = column from the left, v = row from the top).",
    "plane_z": "Optional height z [m, base frame]. If given (any probe mode), the pixel ray is intersected with "
               "the horizontal plane z = plane_z instead of using depth, e.g. a marker's centre height or an "
               "object's estimated top. Null = depth (depth mode) or the table height (plane mode).",
    "x": "Target TCP x [m], base frame (+x = forward, away from the robot).",
    "y": "Target TCP y [m], base frame (+y = robot's left).",
    "z": "Target TCP z [m], base frame (+z = up).",
    "yaw": "Gripper rotation about +z [rad]: 0 = fingers close along the base y axis, +pi/2 = along x "
           "(equivalent modulo pi; the host may use the equivalent +-pi and says so). Null = keep the current yaw.",
    "dx": "Change of TCP x [m] (+ = forward, away from the robot). Default 0.",
    "dy": "Change of TCP y [m] (+ = robot's left). Default 0.",
    "dz": "Change of TCP z [m] (+ = up). Default 0.",
    "dyaw": "Change of yaw [rad] (+ = counter-clockwise seen from above). Default 0.",
    "gripper": "'open' or 'close' after the motion (close = squeeze, a grasp attempt); also runs after a guarded "
               "contact stop ('close' only if that stop is within 1 cm of the target), not after a PARTIAL move. "
               "Null = leave as is.",
    "guarded": "true = stop the motion at the first unexpected contact (e.g. when descending onto objects or "
               "the table). Null = harness default.",
    "command": "'open' or 'close'.",
    "status": "'success' (claim the task is complete; the judge decides) or 'give_up' (stop for good).",
    "note": "Required (>= 3 characters): one short sentence on what you see and why you do this (logged).",
}

# Scenes whose task allows tilting the hand (server /health lists the feature "tilt"): `move_to` gets one more
# parameter there. Every other scene shows exactly the texts above.
TILT_PARAM_DOC = (
    "Hand tilt [rad] about the fingers' closing axis: 0 = gripper straight down, +-pi/2 = gripper horizontal. At yaw = 0 "
    "a positive tilt swings the fingertips toward the robot (-x) with the wrist on the far side (+x); this direction "
    "turns with yaw. (yaw + pi, -tilt) is the same grasp; the host may use it and says so. Null = keep the current tilt.")
TILT_MOVE_TO_DOC = TOOL_DOCS["move_to"].replace(
    "gripper pointing straight down and rotated by yaw.",
    "gripper rotated by yaw and, in this scene, optionally tilted away from straight down by `tilt` (a held object turns "
    "with the hand).")
TILT_SERVER_INSTRUCTIONS = SERVER_INSTRUCTIONS.replace(
    "Grasps are top-down; only the yaw about +z is free.",
    "The gripper points straight down by default; yaw about +z is free and, in this scene, move_to can also tilt the hand.")

NOTE_MIN_LENGTH = 3     # the server rejects shorter notes
# shown to the agent when the sim server is down: must not invite looking for the simulator
UNREACHABLE_MSG = "The robot is temporarily unreachable; wait a few seconds and retry; if it persists, stop."


# ----------------------------------------------------------------------------------------------------------
class SimClientError(Exception):
    """Base class; str(e) is a readable one-liner for the agent."""


class SimUnreachable(SimClientError, ConnectionError):
    pass


class SimTimeout(SimClientError, TimeoutError):
    pass


class SimServerError(SimClientError, RuntimeError):
    pass


def _normalise(reply) -> dict:
    if not isinstance(reply, dict):
        raise SimServerError(f"Robot server sent an unexpected reply: {str(reply)[:300]}")
    reply.setdefault("ok", False)
    reply.setdefault("text", "")
    if not isinstance(reply.get("images"), list):
        reply["images"] = []
    if not isinstance(reply.get("data"), dict):
        reply["data"] = {}
    return reply


class SimClient:
    def __init__(self, url: str | None = None, admin_token: str | None = None, *,
                 timeout: float = DEFAULT_TIMEOUT_S):
        self.url = (url or os.environ.get("ARC_SIM_URL") or DEFAULT_URL).rstrip("/")
        self.admin_token = admin_token
        self.timeout = float(timeout)
        # never route localhost traffic through an http(s)_proxy from the environment
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    # ------------------------------------------------------------------ low level
    def _request(self, method: str, path: str, body=None, *, headers=None, timeout=None, what: str = ""):
        timeout = self.timeout if timeout is None else float(timeout)
        data = None if body is None else json.dumps(body).encode()
        hdrs = {"Accept": "application/json"}
        if data is not None:
            hdrs["Content-Type"] = "application/json"
        hdrs.update(headers or {})
        req = urllib.request.Request(self.url + path, data=data, headers=hdrs, method=method)
        what = what or path
        try:
            with self._opener.open(req, timeout=timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as e:
            raw = e.read() or b""
            try:
                reply = json.loads(raw.decode("utf-8", "replace"))
            except ValueError:
                reply = None
            if isinstance(reply, dict) and "text" in reply and e.code < 500:
                reply["ok"] = False
                return reply
            detail = reply.get("text") or reply.get("error") if isinstance(reply, dict) else None
            detail = detail or raw.decode("utf-8", "replace").strip()[:500] or e.reason
            raise SimServerError(f"Robot server error (HTTP {e.code}) on {what}: {detail}") from None
        except urllib.error.URLError as e:
            if isinstance(e.reason, (TimeoutError, socket.timeout)):
                raise SimTimeout(self._timeout_msg(what, timeout)) from None
            raise SimUnreachable(UNREACHABLE_MSG) from None
        except (TimeoutError, socket.timeout):
            raise SimTimeout(self._timeout_msg(what, timeout)) from None
        except (http.client.RemoteDisconnected, ConnectionError):
            raise SimUnreachable(UNREACHABLE_MSG) from None
        try:
            return json.loads(raw.decode("utf-8"))
        except ValueError:
            raise SimServerError(f"Robot server sent a non-JSON reply on {what}: "
                                 f"{raw[:200].decode('utf-8', 'replace')}") from None

    def _timeout_msg(self, what, timeout):
        return (f"The robot did not answer within {timeout:.0f} s ({what}). It may still be moving; call observe "
                "to check the current state.")

    # ------------------------------------------------------------------ API
    def call(self, tool: str, **args) -> dict:
        """POST /tool/<tool> with JSON args -> {"ok", "text", "images": [{"label", "png_b64"}], "data"}."""
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", tool or ""):
            raise ValueError(f"bad tool name {tool!r}")
        return _normalise(self._request("POST", f"/tool/{tool}", args, what=tool))

    def health(self, timeout: float = 5.0) -> dict:
        return self._request("GET", "/health", timeout=timeout, what="health")

    def wait_ready(self, timeout_s: float = 60.0, poll_s: float = 0.25) -> dict:
        """Poll /health until it answers ok (raises the last error after timeout_s)."""
        t_end = time.monotonic() + timeout_s
        while True:
            try:
                h = self.health(timeout=min(5.0, max(0.5, timeout_s)))
                if h.get("ok"):
                    return h
            except SimClientError:
                if time.monotonic() >= t_end:
                    raise
            if time.monotonic() >= t_end:
                raise SimUnreachable(f"Robot server at {self.url} not healthy after {timeout_s:.0f} s")  # operator-facing
            time.sleep(poll_s)

    def admin(self, method: str, path: str, body=None) -> dict:
        """Admin endpoint, e.g. admin("GET", "/admin/status") or admin("POST", "reset", {"seed": 1})."""
        if not self.admin_token:
            raise ValueError("admin_token is required for admin endpoints")
        if not path.startswith("/"):
            path = "/admin/" + path
        return self._request(method.upper(), path, body, headers={"X-ARC-Admin": self.admin_token},
                             what=f"admin {path}")


# ----------------------------------------------------------------------------------------------------------
# Frames: save the PNGs of a reply as <frames_dir>/<call:04d>_<label>.png (same names as the server's run dir)
# ----------------------------------------------------------------------------------------------------------
_IDX_RE = re.compile(r"\[\s*[A-Za-z_]+\s*#\s*(\d+)\s*\]")


def call_index(reply: dict) -> int | None:
    """Tool-call index of a reply: data["call"|"call_index"|"i"|"index"], else the '[tool #N]' text header."""
    data = reply.get("data") or {}
    for k in ("call", "call_index", "i", "index"):
        v = data.get(k)
        if isinstance(v, int) and not isinstance(v, bool):
            return v
    m = _IDX_RE.search(reply.get("text") or "")
    return int(m.group(1)) if m else None


def _next_free_index(frames_dir: Path) -> int:
    best = 0
    if frames_dir.is_dir():
        for p in frames_dir.glob("*_*.png"):
            head = p.name.split("_", 1)[0]
            if head.isdigit():
                best = max(best, int(head))
    return best + 1


def display_path(p: Path) -> str:
    """Path as shown to the agent: relative to the cwd when inside it, else absolute."""
    p = Path(p).absolute()
    try:
        return str(p.relative_to(Path.cwd()))
    except ValueError:
        return str(p)


def save_images(reply: dict, frames_dir: str | os.PathLike) -> list[tuple[str, Path, bytes]]:
    """Decode reply["images"] and write them to frames_dir. Returns [(label, path, png_bytes)]."""
    images = reply.get("images") or []
    if not images:
        return []
    frames_dir = Path(frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)
    idx = call_index(reply)
    if idx is None:
        idx = _next_free_index(frames_dir)
    out = []
    for k, im in enumerate(images):
        label = str(im.get("label") or f"img{k}")
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", label).strip("._") or f"img{k}"
        try:
            png = base64.b64decode(im.get("png_b64") or "", validate=False)
        except (ValueError, TypeError):
            continue
        if not png:
            continue
        path = frames_dir / f"{idx:04d}_{safe}.png"
        path.write_bytes(png)
        out.append((label, path, png))
    return out


def reply_text(reply: dict, saved: list[tuple[str, Path, bytes]]) -> str:
    """Server text + 'Saved: frames/0012_front.png, ...' line."""
    text = (reply.get("text") or "").rstrip()
    if not text:
        text = "OK." if reply.get("ok") else "Failed (no message from the robot server)."
    if saved:
        text += "\nSaved: " + ", ".join(display_path(p) for _, p, _ in saved)
    return text
