"""Shell mirror of the robot tools (same names and arguments as the MCP tools, docs/CONTRACT.md 6.2 / 7).

    python -m arc.harness.cli get_task_info
    python -m arc.harness.cli observe --cameras front,wrist
    python -m arc.harness.cli probe --camera top --points 320,240 400,200 [--plane-z 0.0]
    python -m arc.harness.cli move_to --x 0.4 --y 0 --z 0.2 --yaw 0 --note "above the red cube"
    python -m arc.harness.cli move_by --dz -0.05 --guarded --note "descend onto the cube"
    python -m arc.harness.cli gripper close --note "grasp"         (or --command close)
    python -m arc.harness.cli go_home --note "clear the view"
    python -m arc.harness.cli finish success --note "all cubes on their ghosts"   (or --status success)

Prints the reply text, saves images to ./frames/<call:04d>_<label>.png (override with --frames-dir or
$ARC_FRAMES_DIR) and prints their paths. --json prints the reply as JSON instead (images replaced by their
saved paths). Server URL: --url or $ARC_SIM_URL (default http://127.0.0.1:8765).
Exit status: 0 = ok, 1 = the robot server answered ok=false (e.g. rejected move), 2 = usage error,
3 = robot server unreachable / failed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from arc.harness.client import (PARAM_DOCS, TOOL_DOCS, SimClient, SimClientError, display_path, reply_text,
                                save_images)

TOOLS = ["get_task_info", "observe", "probe", "move_to", "move_by", "gripper", "go_home", "finish"]


class _Parser(argparse.ArgumentParser):
    def error(self, message):   # concise usage errors (agents read them)
        self.print_usage(sys.stderr)
        self.exit(2, f"{self.prog}: error: {message}\n(see: {self.prog} --help)\n")


def _point(s: str) -> list[float]:
    parts = s.replace(";", ",").split(",")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"point {s!r} must be 'u,v' (e.g. 320,240)")
    try:
        return [float(parts[0]), float(parts[1])]
    except ValueError:
        raise argparse.ArgumentTypeError(f"point {s!r} must be two numbers 'u,v'") from None


def _parse_points(values: list[str]) -> list[list[float]]:
    joined = " ".join(values).strip()
    if joined.startswith("["):   # JSON form: '[[320,240],[400,200]]'
        try:
            pts = json.loads(joined)
            return [[float(p[0]), float(p[1])] for p in pts]
        except (ValueError, TypeError, IndexError):
            raise argparse.ArgumentTypeError(f"cannot parse points JSON {joined!r}") from None
    return [_point(v) for v in values]


def _common(p: argparse.ArgumentParser, top_level: bool) -> None:
    d = (lambda v: v) if top_level else (lambda v: argparse.SUPPRESS)
    p.add_argument("--url", default=d(None), help="robot server URL (default $ARC_SIM_URL or http://127.0.0.1:8765)")
    p.add_argument("--frames-dir", "--frames_dir", dest="frames_dir", default=d(None),
                   help="where to save images (default $ARC_FRAMES_DIR or ./frames)")
    p.add_argument("--json", action="store_true", default=d(False),
                   help="print the reply as JSON (images replaced by their saved paths)")
    p.add_argument("--timeout", type=float, default=d(None), help="HTTP timeout in s (default 120)")


def build_parser() -> argparse.ArgumentParser:
    ap = _Parser(prog="python -m arc.harness.cli", description=__doc__.split("\n\n")[0],
                 formatter_class=argparse.RawDescriptionHelpFormatter,
                 epilog="Tools:\n" + "\n".join(f"  {t:14s} {TOOL_DOCS[t].split('. ')[0]}." for t in TOOLS))
    _common(ap, True)
    sub = ap.add_subparsers(dest="tool", metavar="<tool>", parser_class=_Parser)
    sub.required = True

    def add(name):
        sp = sub.add_parser(name, help=TOOL_DOCS[name].split(". ")[0], description=TOOL_DOCS[name])
        _common(sp, False)
        return sp

    add("get_task_info")

    sp = add("observe")
    sp.add_argument("--cameras", nargs="+", default=None, metavar="LABEL",
                    help=PARAM_DOCS["cameras"] + " Comma or space separated: --cameras front,wrist")

    sp = add("probe")
    sp.add_argument("--camera", required=True, help=PARAM_DOCS["camera"])
    sp.add_argument("--points", nargs="+", required=True, metavar="U,V",
                    help="1-8 pixels as u,v (column,row), e.g. --points 320,240 400,200")
    sp.add_argument("--plane-z", "--plane_z", dest="plane_z", type=float, default=None, help=PARAM_DOCS["plane_z"])

    def motion_extras(sp):
        sp.add_argument("--gripper", choices=["open", "close"], default=None, help=PARAM_DOCS["gripper"])
        sp.add_argument("--guarded", action=argparse.BooleanOptionalAction, default=None,
                        help=PARAM_DOCS["guarded"])
        sp.add_argument("--note", required=True, help=PARAM_DOCS["note"])

    sp = add("move_to")
    for k in ("x", "y", "z"):
        sp.add_argument(f"--{k}", type=float, required=True, help=PARAM_DOCS[k])
    sp.add_argument("--yaw", type=float, default=None, help=PARAM_DOCS["yaw"])
    sp.add_argument("--tilt", type=float, default=None, help=argparse.SUPPRESS)    # see get_task_info where allowed
    motion_extras(sp)

    sp = add("move_by")
    for k in ("dx", "dy", "dz"):
        sp.add_argument(f"--{k}", type=float, default=0.0, help=PARAM_DOCS[k])
    sp.add_argument("--dyaw", type=float, default=0.0, help=PARAM_DOCS["dyaw"])
    motion_extras(sp)

    sp = add("gripper")
    sp.add_argument("command_pos", nargs="?", choices=["open", "close"], metavar="{open,close}",
                    help="same as --command")
    sp.add_argument("--command", choices=["open", "close"], default=None, help=PARAM_DOCS["command"])
    sp.add_argument("--note", required=True, help=PARAM_DOCS["note"])

    sp = add("go_home")
    sp.add_argument("--note", required=True, help=PARAM_DOCS["note"])

    sp = add("finish")
    sp.add_argument("status_pos", nargs="?", choices=["success", "give_up"], metavar="{success,give_up}",
                    help="same as --status")
    sp.add_argument("--status", choices=["success", "give_up"], default=None, help=PARAM_DOCS["status"])
    sp.add_argument("--note", required=True, help=PARAM_DOCS["note"])
    return ap


def tool_args(ns: argparse.Namespace, ap: argparse.ArgumentParser) -> dict:
    t = ns.tool
    if t == "get_task_info":
        return {}
    if t == "observe":
        if ns.cameras is None:
            return {"cameras": None}
        cams = [c.strip() for v in ns.cameras for c in v.split(",") if c.strip()]
        return {"cameras": cams or None}
    if t == "probe":
        try:
            pts = _parse_points(ns.points)
        except argparse.ArgumentTypeError as e:
            ap.error(str(e))
        return {"camera": ns.camera, "points": pts, "plane_z": ns.plane_z}
    if t == "move_to":
        return {"x": ns.x, "y": ns.y, "z": ns.z, "yaw": ns.yaw, "gripper": ns.gripper, "guarded": ns.guarded,
                "note": ns.note, **({} if ns.tilt is None else {"tilt": ns.tilt})}
    if t == "move_by":
        return {"dx": ns.dx, "dy": ns.dy, "dz": ns.dz, "dyaw": ns.dyaw, "gripper": ns.gripper,
                "guarded": ns.guarded, "note": ns.note}
    if t == "gripper":
        cmd = ns.command or ns.command_pos
        if cmd is None:
            ap.error("gripper needs a command: open or close")
        return {"command": cmd, "note": ns.note}
    if t == "go_home":
        return {"note": ns.note}
    if t == "finish":
        st = ns.status or ns.status_pos
        if st is None:
            ap.error("finish needs a status: success or give_up")
        return {"status": st, "note": ns.note}
    raise AssertionError(t)


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    ns = ap.parse_args(argv)
    args = tool_args(ns, ap)
    kw = {} if ns.timeout is None else {"timeout": ns.timeout}
    client = SimClient(ns.url, **kw)
    frames_dir = ns.frames_dir or os.environ.get("ARC_FRAMES_DIR") or "frames"
    try:
        reply = client.call(ns.tool, **args)
    except SimClientError as e:
        if ns.json:
            print(json.dumps({"ok": False, "text": str(e), "images": [], "data": {}}, indent=1))
        else:
            print(str(e))
        return 3
    try:
        saved = save_images(reply, frames_dir)
    except OSError as e:
        saved = []
        reply["text"] = (reply.get("text") or "") + f"\n(Could not save frames: {e})"
    if ns.json:
        out = dict(reply)
        out["images"] = [{"label": lbl, "path": display_path(p)} for lbl, p, _ in saved]
        print(json.dumps(out, indent=1, default=str))
    else:
        print(reply_text(reply, saved))
    sys.stdout.flush()
    return 0 if reply.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
