"""MCP stdio server "robot": one MCP tool per agent tool (docs/CONTRACT.md 6.2 / 7).

    python -m arc.harness.mcp_server
    env: ARC_SIM_URL    (default http://127.0.0.1:8765)  simulation server
         ARC_FRAMES_DIR (default ./frames)              where returned PNGs are saved as <call:04d>_<label>.png

Every tool forwards to POST /tool/<name> and returns [text, Image, Image, ...]; the text ends with
"Saved: frames/0012_front.png, ..." so the agent can re-open old frames with its file/image viewer.
If the simulation is down the tool returns a readable error text instead of crashing.
stdout is the MCP channel: never print to it (logging goes to stderr).
"""
from __future__ import annotations

import logging
import os
import sys
import time
from typing import Annotated, Literal

from mcp.server.mcpserver import Image, MCPServer
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import BeforeValidator, Field

from arc.harness.client import (NOTE_MIN_LENGTH, PARAM_DOCS, SERVER_INSTRUCTIONS, TILT_MOVE_TO_DOC, TILT_PARAM_DOC,
                                TILT_SERVER_INSTRUCTIONS, TOOL_DOCS, SimClient, SimClientError, reply_text,
                                save_images)

log = logging.getLogger("arc.mcp")

READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=False,
                            open_world_hint=False)
ACTION = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False,
                         open_world_hint=False)
FINISH = ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=False,
                         open_world_hint=False)

_client: SimClient | None = None


def _sim() -> SimClient:
    global _client
    if _client is None:
        _client = SimClient(os.environ.get("ARC_SIM_URL") or None)
    return _client


def _frames_dir() -> str:
    return os.environ.get("ARC_FRAMES_DIR") or "frames"


def _forward(tool: str, args: dict):
    """Call the sim server and turn the reply into MCP content (text first, then images)."""
    t0 = time.monotonic()
    try:
        reply = _sim().call(tool, **args)
    except SimClientError as e:
        log.warning("%s failed: %s", tool, e)
        return CallToolResult(content=[TextContent(type="text", text=str(e))], is_error=True)
    try:
        saved = save_images(reply, _frames_dir())
    except OSError as e:   # disk problems must not hide the robot's answer
        log.warning("could not save frames: %s", e)
        saved = []
        reply = dict(reply, text=(reply.get("text") or "") + f"\n(Could not save frames: {e})")
    log.info("%s ok=%s images=%d %.0f ms", tool, reply.get("ok"), len(saved), 1000 * (time.monotonic() - t0))
    return [reply_text(reply, saved)] + [Image(data=png, format="png") for _, _, png in saved]


_LOG_LEVEL = os.environ.get("ARC_MCP_LOG", "WARNING").upper()
mcp = MCPServer("robot", instructions=SERVER_INSTRUCTIONS, log_level=_LOG_LEVEL)

Note = Annotated[str, Field(description=PARAM_DOCS["note"], min_length=NOTE_MIN_LENGTH)]
GripperCmd = Literal["open", "close"]


def _split_cameras(v):
    """Forgiving input: "front,wrist" / "front wrist" -> ["front", "wrist"] (schema still says array)."""
    if isinstance(v, str):
        return [c for c in v.replace(",", " ").split() if c] or None
    return v


def _parse_points(v):
    """Forgiving input: "320,240 400,200" or "320,240; 400,200" -> [[320, 240], [400, 200]]."""
    if isinstance(v, str):
        pts = []
        for tok in v.replace(";", " ").split():
            parts = [p for p in tok.strip("()[]").split(",") if p]
            pts.append([float(p) for p in parts])
        return pts
    return v


@mcp.tool(description=TOOL_DOCS["get_task_info"], annotations=READ_ONLY, structured_output=False)
def get_task_info():
    return _forward("get_task_info", {})


@mcp.tool(description=TOOL_DOCS["observe"], annotations=READ_ONLY, structured_output=False)
def observe(
    cameras: Annotated[list[str] | None, BeforeValidator(_split_cameras),
                       Field(description=PARAM_DOCS["cameras"])] = None,
):
    return _forward("observe", {"cameras": cameras})


@mcp.tool(description=TOOL_DOCS["probe"], annotations=READ_ONLY, structured_output=False)
def probe(
    camera: Annotated[str, Field(description=PARAM_DOCS["camera"])],
    points: Annotated[list[Annotated[list[float], Field(min_length=2, max_length=2)]], BeforeValidator(_parse_points),
                      Field(description=PARAM_DOCS["points"], min_length=1, max_length=8)],
    plane_z: Annotated[float | None, Field(description=PARAM_DOCS["plane_z"])] = None,
):
    return _forward("probe", {"camera": camera, "points": points, "plane_z": plane_z})


@mcp.tool(description=TOOL_DOCS["move_to"], annotations=ACTION, structured_output=False)
def move_to(
    x: Annotated[float, Field(description=PARAM_DOCS["x"])],
    y: Annotated[float, Field(description=PARAM_DOCS["y"])],
    z: Annotated[float, Field(description=PARAM_DOCS["z"])],
    yaw: Annotated[float | None, Field(description=PARAM_DOCS["yaw"])] = None,
    gripper: Annotated[GripperCmd | None, Field(description=PARAM_DOCS["gripper"])] = None,
    guarded: Annotated[bool | None, Field(description=PARAM_DOCS["guarded"])] = None,
    *,
    note: Note,
):
    return _forward("move_to", {"x": x, "y": y, "z": z, "yaw": yaw, "gripper": gripper, "guarded": guarded,
                                "note": note})


@mcp.tool(description=TOOL_DOCS["move_by"], annotations=ACTION, structured_output=False)
def move_by(
    dx: Annotated[float, Field(description=PARAM_DOCS["dx"])] = 0.0,
    dy: Annotated[float, Field(description=PARAM_DOCS["dy"])] = 0.0,
    dz: Annotated[float, Field(description=PARAM_DOCS["dz"])] = 0.0,
    dyaw: Annotated[float, Field(description=PARAM_DOCS["dyaw"])] = 0.0,
    gripper: Annotated[GripperCmd | None, Field(description=PARAM_DOCS["gripper"])] = None,
    guarded: Annotated[bool | None, Field(description=PARAM_DOCS["guarded"])] = None,
    *,
    note: Note,
):
    return _forward("move_by", {"dx": dx, "dy": dy, "dz": dz, "dyaw": dyaw, "gripper": gripper,
                                "guarded": guarded, "note": note})


@mcp.tool(description=TOOL_DOCS["gripper"], annotations=ACTION, structured_output=False)
def gripper(
    command: Annotated[GripperCmd, Field(description=PARAM_DOCS["command"])],
    note: Note,
):
    return _forward("gripper", {"command": command, "note": note})


@mcp.tool(description=TOOL_DOCS["go_home"], annotations=ACTION, structured_output=False)
def go_home(note: Note):
    return _forward("go_home", {"note": note})


@mcp.tool(description=TOOL_DOCS["finish"], annotations=FINISH, structured_output=False)
def finish(
    status: Annotated[Literal["success", "give_up"], Field(description=PARAM_DOCS["status"])],
    note: Note,
):
    return _forward("finish", {"status": status, "note": note})


def _move_to_tilt(
    x: Annotated[float, Field(description=PARAM_DOCS["x"])],
    y: Annotated[float, Field(description=PARAM_DOCS["y"])],
    z: Annotated[float, Field(description=PARAM_DOCS["z"])],
    yaw: Annotated[float | None, Field(description=PARAM_DOCS["yaw"])] = None,
    tilt: Annotated[float | None, Field(description=TILT_PARAM_DOC)] = None,
    gripper: Annotated[GripperCmd | None, Field(description=PARAM_DOCS["gripper"])] = None,
    guarded: Annotated[bool | None, Field(description=PARAM_DOCS["guarded"])] = None,
    *,
    note: Note,
):
    return _forward("move_to", {"x": x, "y": y, "z": z, "yaw": yaw, "tilt": tilt, "gripper": gripper,
                                "guarded": guarded, "note": note})


def enable_tilt() -> None:
    """Replace move_to by the variant with `tilt` (only for scenes that allow it)."""
    mcp.remove_tool("move_to")
    mcp.add_tool(_move_to_tilt, name="move_to", description=TILT_MOVE_TO_DOC, annotations=ACTION,
                 structured_output=False)
    mcp._lowlevel_server.instructions = TILT_SERVER_INSTRUCTIONS


def _scene_features() -> list[str]:
    try:
        return list(_sim().health(timeout=5.0).get("features") or [])
    except (SimClientError, ValueError) as e:
        log.warning("could not read the scene features: %s", e)
        return []


def main() -> None:
    logging.basicConfig(stream=sys.stderr, level=_LOG_LEVEL,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if "tilt" in _scene_features():
        enable_tilt()
    mcp.run()   # stdio transport


if __name__ == "__main__":
    main()
