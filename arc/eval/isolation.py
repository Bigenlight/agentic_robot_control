"""Clean, isolated homes for the benchmarked coding agents (see docs/research/agent_cli_isolation.md).

Claude Code: CLAUDE_CONFIG_DIR=<repo>/.bench/claude_home (copied credentials or CLAUDE_CODE_OAUTH_TOKEN),
             trust seeded per workspace, --strict-mcp-config, env toggles that remove memory/skills/cron.
Codex CLI:   CODEX_HOME=<repo>/.bench/codex_home (copied auth.json + minimal config.toml) AND
             HOME=~/.cache/agentic_robot_control/codex_user_home (empty): with the real HOME, Codex loads the user's personal skills
             from ~/.agents/skills. Further isolation flags (verified with `codex debug prompt-input`, 0.169):
               --disable apps            ChatGPT-account connectors (Gmail, Calendar, GitHub, Slack, ...) were exposed
                                         as deferred MCP namespaces `mcp__codex_apps__*` even in the clean home
               --disable plugins         plugin recommendations
               --disable image_generation   parity (no visible effect in prompt-input)
               -c agents.enabled=false   sub-agent tools (spawn_agent, followup_task, wait_agent, ...). Models whose
                                         catalog entry says multi_agent_version=v2 (gpt-6-luna, gpt-5.6-terra) get
                                         them otherwise; `--disable multi_agent(_v2)` does NOT remove them.
               -c skills.bundled.enabled=false   bundled system skills (imagegen, skill-installer, ...)
               -c web_search="disabled"          parity with Claude (no WebSearch)
             A preflight (`codex_preflight`) renders the model-visible prompt before every run and refuses to start
             if user skills, connectors, sub-agent tools or foreign AGENTS.md files are visible.
             Binary /usr/lib/chatgpt/resources/codex (snap 0.114 is too old), overridable by ARC_CODEX_BIN.

Nothing here ever touches ~/.claude or ~/.codex; the bench homes are created by scripts/setup_bench_homes.sh.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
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
# Inherited variables that must never reach a benchmarked agent: everything a parent Claude Code session exports
# (CLAUDECODE, CLAUDE_PID, CLAUDE_EFFORT=xhigh, CLAUDE_CODE_*, CLAUDE_CONFIG_DIR, ...), every ARC_* variable
# (ARC_ADMIN_TOKEN!) and a parent CODEX_HOME. The runner then sets its own values.
_AGENT_ENV_DROP_PREFIXES = ("CLAUDE", "ARC_", "CODEX_", "ANTHROPIC_DEFAULT_")
# Variables that silently change which model answers ("sonnet" -> something else).
_AGENT_ENV_DROP_KEYS = {"ANTHROPIC_MODEL", "ANTHROPIC_SMALL_FAST_MODEL"}

# Codex isolation (see module docstring). Feature names must exist in the binary (unknown names are an error).
CODEX_DISABLED_FEATURES = ("apps", "plugins", "image_generation")
CODEX_CONFIG_OVERRIDES = ("agents.enabled=false", "skills.bundled.enabled=false", 'web_search="disabled"')
# Codex sandbox for the agent's shell commands. "bypass" = --dangerously-bypass-approvals-and-sandbox (default:
# the bubblewrap sandbox cannot start on this machine, kernel.apparmor_restrict_unprivileged_userns=1, so every
# shell command would fail). "workspace-write" = -s workspace-write -c approval_policy="never" (writes only in the
# workspace and /tmp, no network for shell commands; the robot MCP server is not sandboxed and keeps working).
CODEX_SANDBOX_MODES = ("bypass", "workspace-write")
# Tools of the Codex `collaboration` namespace (multi-agent v2) and of the older v1 multi-agent feature.
# (`functions.wait` is NOT one of them: it resumes a running code-mode `exec` cell.)
CODEX_SUBAGENT_TOOLS = {"spawn_agent", "followup_task", "send_message", "wait_agent", "interrupt_agent",
                        "list_agents", "send_input", "close_agent", "resume_agent"}


class IsolationError(RuntimeError):
    pass


def claude_home(bench_dir: Path | None = None) -> Path:
    return Path(bench_dir or BENCH_DIR) / "claude_home"


def codex_home(bench_dir: Path | None = None) -> Path:
    return Path(bench_dir or BENCH_DIR) / "codex_home"


CODEX_USER_HOME_DEFAULT = Path.home() / ".cache" / "agentic_robot_control" / "codex_user_home"


def codex_user_home(bench_dir: Path | None = None) -> Path:
    """Empty directory used as HOME for Codex (hides ~/.agents/skills and any other ~/ state).
    Default: OUTSIDE the repo (~/.cache/agentic_robot_control/codex_user_home), so `~/..` from the agent's shell does
    not lead into the repo or .bench/ (credentials, tokens). Tests pass an explicit bench_dir."""
    if bench_dir is not None:
        return Path(bench_dir) / "codex_user_home"
    return Path(os.environ.get("ARC_CODEX_USER_HOME", CODEX_USER_HOME_DEFAULT))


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


def resolve_bin(client: str) -> str:
    """Binary that would be launched, or a readable placeholder (for --dry-run)."""
    try:
        return claude_bin() if client == "claude" else codex_bin()
    except IsolationError as e:
        return f"<not found: {e}>"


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
    uh = codex_user_home(bench_dir)
    uh.mkdir(parents=True, exist_ok=True, mode=0o700)
    if uh.resolve() == Path.home().resolve():
        raise IsolationError(f"Codex HOME {uh} must not be the real home directory")
    return h


def _within(child: Path, parent: Path) -> bool:
    try:
        Path(child).resolve().relative_to(Path(parent).resolve())
        return True
    except ValueError:
        return False


# ---------------------------------------------------------------------------------------------- environments
def clean_agent_env(env: dict) -> dict:
    return {k: v for k, v in env.items()
            if not k.startswith(_AGENT_ENV_DROP_PREFIXES) and k not in _AGENT_ENV_DROP_KEYS}


def claude_env(effort: str | None, bench_dir: Path | None = None, base: dict | None = None) -> dict:
    """Environment for a benchmarked Claude Code process."""
    env = clean_agent_env(dict(os.environ if base is None else base))
    env["CLAUDE_CONFIG_DIR"] = str(claude_home(bench_dir))
    env.update(CLAUDE_ENV_TOGGLES)
    if effort:
        env["CLAUDE_CODE_EFFORT_LEVEL"] = effort
    tok = claude_oauth_token(bench_dir)
    if tok:
        env["CLAUDE_CODE_OAUTH_TOKEN"] = tok
    return env


def codex_env(bench_dir: Path | None = None, base: dict | None = None) -> dict:
    """Environment for a benchmarked Codex process: clean CODEX_HOME and a clean, empty HOME (XDG dirs inside it)."""
    env = clean_agent_env(dict(os.environ if base is None else base))
    home = codex_user_home(bench_dir)
    env["CODEX_HOME"] = str(codex_home(bench_dir))
    env["HOME"] = str(home)
    env["XDG_CONFIG_HOME"] = str(home / ".config")
    env["XDG_DATA_HOME"] = str(home / ".local" / "share")
    env["XDG_CACHE_HOME"] = str(home / ".cache")
    env["XDG_STATE_HOME"] = str(home / ".local" / "state")
    return env


def codex_isolation_args() -> list[str]:
    """Flags shared by `codex exec`, the TUI and `codex debug prompt-input` (see module docstring)."""
    args: list[str] = []
    for f in CODEX_DISABLED_FEATURES:
        args += ["--disable", f]
    for o in CODEX_CONFIG_OVERRIDES:
        args += ["-c", o]
    return args


def codex_model_slugs(binary: str, env: dict, timeout_s: float = 60.0) -> list[str]:
    """Model slugs this login can use (`codex debug models`, the account-served catalog; no API call)."""
    stderr = ""
    try:
        r = subprocess.run([binary, "debug", "models"], env=env, cwd=env.get("HOME") or None,
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout_s)
        stderr = r.stderr[-500:]
        data = json.loads(r.stdout)
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as e:
        raise IsolationError(f"`codex debug models` failed ({type(e).__name__}: {e}). stderr: {stderr}") from e
    models = data.get("models") if isinstance(data, dict) else None
    if not isinstance(models, list) or not models:
        raise IsolationError("`codex debug models` returned no models (not logged in? run scripts/setup_bench_homes.sh)")
    return [str(m.get("slug")) for m in models if isinstance(m, dict) and m.get("slug")]


# ---------------------------------------------------------------------------------------------- Codex preflight
def _walk_tools(tools: list, prefix: str, out: list[str]) -> None:
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "namespace":
            _walk_tools(t.get("tools") or [], prefix + str(t.get("name", "")) + ".", out)
        else:
            out.append(prefix + str(t.get("name")))


def audit_codex_prompt_input(items: list) -> dict:
    """Summarise the JSON of `codex debug prompt-input` (what the model sees before the first turn)."""
    tools: list[str] = []
    nested: list[str] = []
    texts: list[str] = []
    kinds: list[str] = []
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict):
            continue
        if it.get("type") == "additional_tools":
            _walk_tools(it.get("tools") or [], "", tools)
            for ns in it.get("tools") or []:
                for x in (ns.get("tools") or []) if isinstance(ns, dict) and ns.get("type") == "namespace" else [ns]:
                    if isinstance(x, dict) and x.get("name") == "exec":
                        nested += re.findall(r"^### `([^`]+)`", x.get("description") or "", flags=re.M)
        md = it.get("internal_chat_message_metadata_passthrough") or {}
        kinds += [str(k) for k in md.get("content_item_kinds") or []]
        for c in it.get("content") or []:
            if isinstance(c, dict) and isinstance(c.get("text"), str):
                texts.append(c["text"])
    text = "\n".join(texts)
    skills_block = ""
    if "<skills_instructions>" in text:
        skills_block = text.split("<skills_instructions>", 1)[1].split("</skills_instructions>", 1)[0]
    deferred = ""
    m = re.search(r"Deferred tool namespaces:\n(.*?)(?:</tools>|\Z)", text, flags=re.S)
    if m:
        deferred = m.group(1)
    blob = json.dumps(items)
    return {
        "tools": tools,
        "nested_tools": nested,
        "skill_roots": [p for _, p in re.findall(r"`(r\d+)` = `([^`]+)`", skills_block)],
        "skills": re.findall(r"^- ([A-Za-z0-9_.:-]+): ", skills_block, flags=re.M),
        "deferred_namespaces": re.findall(r"^- (\S+?):", deferred, flags=re.M),
        # A connector is exposed if one of its tools/namespaces (mcp__codex_apps__gmail...) or a concrete app link is
        # visible. The server-sent instructions of newer models explain apps in general ("the `codex_apps` MCP",
        # "app://{{connector_id}}") even when none is available: that text alone is only a mention.
        "codex_apps": bool(re.search(r"mcp__codex_apps|app://(?![{<])", blob)
                           or any("codex_apps" in t for t in tools + nested)),
        "codex_apps_mentioned": "codex_apps" in blob,
        "subagent_tools": sorted({t.split(".")[-1] for t in tools + nested
                                  if t.startswith("collaboration.") or t.split(".")[-1] in CODEX_SUBAGENT_TOOLS}),
        "multi_agent_instructions": "<multi_agent_role>" in text or "multi_agent.role_instructions" in kinds,
        "agents_md": re.findall(r"# AGENTS\.md instructions for ([^\n]+)", text),
        "content_kinds": kinds,
        "n_chars": len(text),
    }


def codex_audit_problems(audit: dict, codex_home_dir: Path, workspace: Path) -> tuple[list[str], list[str]]:
    """(problems that must stop the run, warnings) for an `audit_codex_prompt_input` result."""
    problems, warnings = [], []
    outside = [r for r in audit.get("skill_roots") or [] if not _within(Path(r), codex_home_dir)]
    if outside:
        problems.append(f"skills from outside CODEX_HOME are visible: {outside}")
    elif audit.get("skills"):
        warnings.append(f"bundled Codex skills visible (parity with Claude lost): {audit['skills']}")
    if audit.get("codex_apps") or audit.get("deferred_namespaces"):
        problems.append(f"ChatGPT connectors / deferred tool namespaces visible: {audit.get('deferred_namespaces')}")
    if audit.get("subagent_tools") or audit.get("multi_agent_instructions"):
        problems.append(f"sub-agent tools visible: {audit.get('subagent_tools')}")
    ws = os.path.normpath(str(workspace))
    foreign = [p for p in audit.get("agents_md") or [] if os.path.normpath(p.strip()) != ws]
    if foreign:
        problems.append(f"AGENTS.md from outside the workspace is loaded: {foreign}")
    if not audit.get("agents_md"):
        warnings.append("the workspace AGENTS.md did not appear in the prompt")
    return problems, warnings


def codex_preflight(binary: str, workspace: Path, model: str, env: dict, isolation_args: list[str],
                    bench_dir: Path | None = None, timeout_s: float = 60.0) -> dict:
    """Render the model-visible prompt with the run's isolation flags (`codex debug prompt-input`, no API call)
    and audit it. Returns the audit with `problems` / `warnings`; the caller refuses to run if problems."""
    cmd = [binary, "debug", "prompt-input", "-c", f"model={json.dumps(model)}", *isolation_args, "ping"]
    stderr = ""
    try:
        r = subprocess.run(cmd, env=env, cwd=str(workspace), stdin=subprocess.DEVNULL, capture_output=True,
                           text=True, timeout=timeout_s)
        stderr = r.stderr[-800:]
        items = json.loads(r.stdout)
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as e:
        return {"ok": False, "problems": [f"`codex debug prompt-input` failed: {type(e).__name__}: {e} {stderr}"],
                "warnings": [], "cmd": cmd}
    audit = audit_codex_prompt_input(items)
    problems, warnings = codex_audit_problems(audit, codex_home(bench_dir), workspace)
    audit.update(ok=not problems, problems=problems, warnings=warnings, cmd=cmd)
    return audit


def codex_sandbox_works(binary: str, workspace: Path, env: dict, timeout_s: float = 30.0) -> tuple[bool, str]:
    """Can Codex's Linux sandbox (bubblewrap) run a command in workspace-write mode on this machine?"""
    try:
        r = subprocess.run([binary, "sandbox", "-c", 'sandbox_mode="workspace-write"', "--", "true"], env=env,
                           cwd=str(workspace), stdin=subprocess.DEVNULL, capture_output=True, text=True,
                           timeout=timeout_s)
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, f"{type(e).__name__}: {e}"
    return r.returncode == 0, (r.stderr or r.stdout).strip()[-400:]


# ---------------------------------------------------------------------------------------------- trust seeding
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
