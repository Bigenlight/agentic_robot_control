"""Clean, isolated homes for the benchmarked coding agents (see docs/research/agent_cli_isolation.md).

Claude Code: CLAUDE_CONFIG_DIR=<repo>/.bench/claude_home (copied credentials or CLAUDE_CODE_OAUTH_TOKEN),
             trust seeded per workspace, --strict-mcp-config, env toggles that remove memory/skills/cron.
Codex CLI:   CODEX_HOME=<repo>/.bench/codex_home (copied auth.json + minimal config.toml), binary
             /usr/lib/chatgpt/resources/codex (snap 0.114 is too old), overridable by ARC_CODEX_BIN.

Nothing here ever touches ~/.claude or ~/.codex; the bench homes are created by scripts/setup_bench_homes.sh.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = REPO_ROOT / ".bench"
DEFAULT_CODEX_BIN = "/usr/lib/chatgpt/resources/codex"

# Env toggles verified in agent_cli_isolation.md section 1.1 (CLAUDE_CODE_DISABLE_CLAUDE_MDS must NOT be set:
# it would also remove the harness file).
CLAUDE_ENV_TOGGLES = {
    "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
    "CLAUDE_CODE_DISABLE_BUNDLED_SKILLS": "1",
    "CLAUDE_CODE_DISABLE_CRON": "1",
}
# Variables a parent Claude Code / Agent SDK session exports; a nested benchmark agent must not inherit them.
_PARENT_SESSION_PREFIXES = ("CLAUDE_CODE_", "CLAUDE_AGENT_SDK", "CLAUDECODE", "CLAUDE_CONFIG_DIR")


class IsolationError(RuntimeError):
    pass


def claude_home(bench_dir: Path | None = None) -> Path:
    return Path(bench_dir or BENCH_DIR) / "claude_home"


def codex_home(bench_dir: Path | None = None) -> Path:
    return Path(bench_dir or BENCH_DIR) / "codex_home"


def claude_oauth_token(bench_dir: Path | None = None) -> str | None:
    p = Path(bench_dir or BENCH_DIR) / "claude_oauth_token"
    if p.is_file():
        tok = p.read_text().strip()
        return tok or None
    return None


def claude_bin() -> str:
    b = os.environ.get("ARC_CLAUDE_BIN") or shutil.which("claude")
    if not b:
        raise IsolationError("`claude` not found on PATH (set ARC_CLAUDE_BIN)")
    return b


def codex_bin() -> str:
    b = os.environ.get("ARC_CODEX_BIN")
    if b:
        return b
    if os.path.exists(DEFAULT_CODEX_BIN):
        return DEFAULT_CODEX_BIN
    w = shutil.which("codex")
    if w:
        return w  # may be the too-old snap build; the runner warns in result.json via agent stderr
    raise IsolationError(f"Codex binary not found ({DEFAULT_CODEX_BIN}); set ARC_CODEX_BIN")


def check_claude_home(bench_dir: Path | None = None) -> Path:
    h = claude_home(bench_dir)
    if not (h / ".credentials.json").is_file() and not claude_oauth_token(bench_dir):
        raise IsolationError(f"{h} has no .credentials.json and .bench/claude_oauth_token is missing: "
                             "run scripts/setup_bench_homes.sh first")
    return h


def check_codex_home(bench_dir: Path | None = None) -> Path:
    h = codex_home(bench_dir)
    if not (h / "auth.json").is_file():
        raise IsolationError(f"{h}/auth.json missing: run scripts/setup_bench_homes.sh first")
    return h


def _clean_parent_env(env: dict) -> dict:
    return {k: v for k, v in env.items() if not k.startswith(_PARENT_SESSION_PREFIXES)}


def claude_env(effort: str | None, bench_dir: Path | None = None, base: dict | None = None) -> dict:
    """Environment for a benchmarked Claude Code process."""
    env = _clean_parent_env(dict(os.environ if base is None else base))
    env["CLAUDE_CONFIG_DIR"] = str(claude_home(bench_dir))
    env.update(CLAUDE_ENV_TOGGLES)
    if effort:
        env["CLAUDE_CODE_EFFORT_LEVEL"] = effort
    tok = claude_oauth_token(bench_dir)
    if tok:
        env["CLAUDE_CODE_OAUTH_TOKEN"] = tok
    return env


def codex_env(bench_dir: Path | None = None, base: dict | None = None) -> dict:
    env = _clean_parent_env(dict(os.environ if base is None else base))
    env["CODEX_HOME"] = str(codex_home(bench_dir))
    return env


def seed_claude_trust(workspace: Path, bench_dir: Path | None = None) -> Path:
    """Mark the workspace trusted in the clean home's .claude.json (verified necessary for project settings in
    -p mode, and avoids the trust dialog in the TUI). Also pre-accepts onboarding / bypass-mode dialogs."""
    h = claude_home(bench_dir)
    h.mkdir(parents=True, exist_ok=True)
    p = h / ".claude.json"
    data: dict = {}
    if p.is_file():
        try:
            data = json.loads(p.read_text() or "{}")
        except json.JSONDecodeError:
            data = {}
    data["hasCompletedOnboarding"] = True
    data["bypassPermissionsModeAccepted"] = True
    projects = data.setdefault("projects", {})
    entry = projects.setdefault(str(Path(workspace).resolve()), {})
    entry["hasTrustDialogAccepted"] = True
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, p)
    settings = h / "settings.json"
    s: dict = {}
    if settings.is_file():
        try:
            s = json.loads(settings.read_text() or "{}")
        except json.JSONDecodeError:
            s = {}
    if not s.get("skipDangerousModePermissionPrompt"):
        s["skipDangerousModePermissionPrompt"] = True
        settings.write_text(json.dumps(s, indent=2))
    return p


def seed_codex_trust(workspace: Path, bench_dir: Path | None = None) -> Path:
    """Append a trusted-project entry to the CLEAN codex home config (interactive TUI only asks otherwise)."""
    p = codex_home(bench_dir) / "config.toml"
    ws = str(Path(workspace).resolve())
    key = f'[projects."{ws}"]'
    text = p.read_text() if p.is_file() else ""
    if key not in text:
        with p.open("a") as f:
            f.write(f'\n{key}\ntrust_level = "trusted"\n')
    return p
