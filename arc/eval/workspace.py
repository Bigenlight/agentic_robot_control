"""Agent workspace (outside the repo), MCP wiring and the initial prompt.

Workspace layout (docs/CONTRACT.md section 8):  <root>/<opaque id>/{AGENTS.md, CLAUDE.md, frames/, notes.md, .git/}
The directory name is a random id (`new_workspace_name`): the agent sees its cwd, so it must not reveal the task,
model or run id. The id -> run mapping exists only in the run dir (result.json `workspace`, agent_cmd.json `cwd`).
The workspace is `git init`-ed so Codex treats it as the project root (ancestor AGENTS.md files stay unread).
"""
from __future__ import annotations

import json
import os
import secrets
import subprocess
from pathlib import Path

from arc.eval.isolation import REPO_ROOT

TEMPLATE_DIR = REPO_ROOT / "harness" / "template"
TASK_HINTS_DIR = REPO_ROOT / "harness" / "tasks"
DEFAULT_WORKSPACES_ROOT = Path(os.environ.get(
    "ARC_WORKSPACES_DIR", Path.home() / ".cache" / "agentic_robot_control" / "workspaces"))
MCP_SERVER_NAME = "robot"
PROMPT_FINAL_LINE = "Use the robot tools; follow AGENTS.md/CLAUDE.md."


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def new_workspace_name() -> str:
    """Opaque, random workspace directory name (16 hex chars)."""
    return secrets.token_hex(8)


def create_workspace(name: str | None = None, root: Path | None = None, template_dir: Path | None = None) -> Path:
    """Create a fresh, git-initialised agent workspace and copy the harness file in as AGENTS.md and CLAUDE.md.
    `name` defaults to a new opaque id."""
    root = Path(root or DEFAULT_WORKSPACES_ROOT).expanduser()
    ws = root / (name or new_workspace_name())
    if _is_within(ws, REPO_ROOT):
        raise ValueError(f"workspace {ws} must live OUTSIDE the repo {REPO_ROOT}")
    if ws.exists() and any(ws.iterdir()):
        raise FileExistsError(f"workspace {ws} already exists and is not empty")
    template = Path(template_dir or TEMPLATE_DIR) / "AGENTS.md"
    text = template.read_text()
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "AGENTS.md").write_text(text)
    (ws / "CLAUDE.md").write_text(text)
    (ws / "frames").mkdir(exist_ok=True)
    (ws / "notes.md").write_text("")
    subprocess.run(["git", "init", "-q", str(ws)], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return ws


# ---------------------------------------------------------------------------------------------- MCP wiring
def mcp_server_spec(sim_url: str, workspace: Path, python: str | None = None) -> dict:
    """Command + env for the stdio MCP server (W5: `python -m arc.harness.mcp_server`). PYTHONPATH points at the
    repo because the agent's cwd is the workspace and the package is not installed in the venv."""
    return {
        "command": python or str(REPO_ROOT / ".venv" / "bin" / "python"),
        "args": ["-m", "arc.harness.mcp_server"],
        "env": {
            "ARC_SIM_URL": sim_url,
            "ARC_FRAMES_DIR": str(Path(workspace) / "frames"),
            "PYTHONPATH": str(REPO_ROOT),
            "PYTHONUNBUFFERED": "1",
        },
    }


def write_claude_mcp_config(path: Path, spec: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"mcpServers": {MCP_SERVER_NAME: {"type": "stdio", **spec}}}, indent=2))
    return path


def _toml_str(s: str) -> str:
    return json.dumps(s)  # JSON string escaping is valid TOML basic-string escaping for our inputs


def codex_mcp_overrides(spec: dict, *, startup_timeout_s: int = 30, tool_timeout_s: int = 300) -> list[str]:
    """`-c key=value` overrides that register the MCP server in Codex (verified recipe incl. approval mode)."""
    n = f"mcp_servers.{MCP_SERVER_NAME}"
    env_items = ", ".join(f"{k} = {_toml_str(v)}" for k, v in spec["env"].items())
    args = "[" + ", ".join(_toml_str(a) for a in spec["args"]) + "]"
    return [
        f"{n}.command={_toml_str(spec['command'])}",
        f"{n}.args={args}",
        f"{n}.env={{ {env_items} }}",
        f'{n}.default_tools_approval_mode="approve"',
        f"{n}.startup_timeout_sec={int(startup_timeout_s)}",
        f"{n}.tool_timeout_sec={int(tool_timeout_s)}",
    ]


# ---------------------------------------------------------------------------------------------- prompt
def task_family(task: str) -> str:
    return task.split("/", 1)[0]


def family_hints(task: str, hints_dir: Path | None = None) -> str:
    p = Path(hints_dir or TASK_HINTS_DIR) / f"{task_family(task)}.md"
    return p.read_text().strip() if p.is_file() else ""


def task_instruction(task: str) -> tuple[str, str]:
    """(instruction, max_finish_hint) from the registry. Does NOT touch the server: calling the get_task_info
    tool from the runner would start the episode clock and pollute the trace."""
    from arc.scenes.registry import make_task
    t = make_task(task)
    return str(getattr(t, "instruction", "") or ""), str(getattr(t, "max_finish_hint", "") or "")


def build_prompt(instruction: str, hints: str = "", finish_hint: str = "") -> str:
    parts = []
    if instruction:
        parts.append(f"Task: {instruction.strip()}")
    else:
        parts.append("Task: call get_task_info to read the task instruction.")
    if finish_hint:
        parts.append(f"Done looks like: {finish_hint.strip()}")
    if hints:
        parts.append("Hints for this family of scenes:\n" + hints.strip())
    parts.append(PROMPT_FINAL_LINE)
    return "\n\n".join(parts)
