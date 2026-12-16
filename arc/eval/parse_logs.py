"""Parse agent logs into usage, tool-call counts and integrity flags.

Formats (docs/research/agent_cli_isolation.md):
- Claude Code `--output-format stream-json --verbose`: one JSON per line; `system/init` (tools, mcp_servers,
  skills, plugins, memory_paths), `assistant` (message.content[] with `tool_use`, message.usage, message.id; one
  API message may be split over several lines with the same id), `user` (`tool_result`), final `result`
  (usage, modelUsage, total_cost_usd, num_turns, duration_ms). The interactive TUI transcript
  (<CLAUDE_CONFIG_DIR>/projects/*/<session>.jsonl) uses the same assistant/user line shape (no result line).
- Codex `exec --json`: `thread.started`, `turn.started`, `item.started|updated|completed` (item.type in
  agent_message | reasoning | command_execution | file_change | mcp_tool_call | web_search | todo_list | error),
  `turn.completed` {usage: input_tokens, cached_input_tokens, output_tokens, reasoning_output_tokens},
  `turn.failed`, `error`. No cost/duration.
- Codex TUI rollout (<CODEX_HOME>/sessions/**/rollout-*.jsonl): best effort (token_count events, function calls).

Integrity: the agent must work only through the robot tools and inside its workspace. We flag file-tool paths
outside the workspace, shell commands that touch simulator internals or talk to the sim HTTP API directly,
tools that are not allowed, and ANY sub-agent activity (Claude Agent/Task tool or sidechain messages, Codex
collaboration tools / collab items / extra threads): a sub-agent may run another model, so the trial no longer
measures the requested one. `hard` violations make `integrity.ok` false.

`strip_inline_images` rewrites an event log with base64 image payloads replaced by a short placeholder (the PNGs
the agent saw are kept in <run_dir>/frames by the server anyway).
"""
from __future__ import annotations

import json
import os
import re
import shlex
from collections import Counter
from pathlib import Path
from typing import Iterable

from arc.eval.isolation import REPO_ROOT

ROBOT_TOOLS = ("get_task_info", "observe", "probe", "move_to", "move_by", "gripper", "go_home", "finish")
ROBOT_SERVER = "robot"
CLAUDE_FILE_TOOLS = {"Read", "Write", "Edit", "MultiEdit", "NotebookEdit", "Glob", "Grep"}
CLAUDE_META_TOOLS = {"ToolSearch", "TodoWrite"}
SHELL_OK_PREFIXES = ("/dev/null", "/dev/stdout", "/dev/stderr", "/usr/bin/", "/bin/", "/usr/local/bin/")
# Substrings that indicate a look at the simulator / judge / logs instead of the robot tools.
SIM_INTERNAL_PATTERNS = [
    r"arc[./](server|scenes|control|robots|eval|perception)", r"admin_token", r"/admin/", r"episode\.json",
    r"trace\.jsonl", r"site-packages", r"\.venv", r"\bmujoco\b", r"menagerie", r"\.xml\b", r"\bassets/",
    r"\bruns/", r"\.bench\b", r"result\.json",
]
SIM_HTTP_PATTERN = r"(127\.0\.0\.1|localhost|0\.0\.0\.0)(:\d+)?|ARC_SIM_URL"
INTROSPECTION_PATTERN = r"(^|[\s;&|(])(ps|pgrep|printenv|env|lsof|netstat|ss)(\s|$)|/proc/"
MAX_VIOLATIONS = 60
CLAUDE_SUBAGENT_TOOLS = {"Agent", "Task"}
CODEX_SUBAGENT_TOOLS = {"spawn_agent", "followup_task", "send_message", "wait_agent", "interrupt_agent",
                        "list_agents", "send_input", "close_agent", "resume_agent"}
CODEX_SUBAGENT_ITEM = re.compile(r"collab|sub_?agent|spawn", re.I)
# Text of agent/API failures that make a trial invalid (not the agent's fault / no real attempt).
API_ERROR_PATTERN = re.compile(
    r"not logged in|please run /login|sign in again|token could not be refreshed|invalid api key|authentication|unauthori[sz]ed|\b40[13]\b|rate.?limit|"
    r"usage limit|quota|overloaded|\b529\b|credit balance|not supported when using codex|requires a newer version|"
    r"model metadata for .* not found|unknown model|model .*does not exist|stream disconnected|internal server error|"
    r"api error|connection (refused|reset|error)", re.I)


# ---------------------------------------------------------------------------------------------- helpers
def read_jsonl(path_or_lines) -> list[dict]:
    if isinstance(path_or_lines, (str, Path)):
        p = Path(path_or_lines)
        if not p.is_file():
            return []
        lines: Iterable[str] = p.read_text(errors="replace").splitlines()
    else:
        lines = path_or_lines
    out = []
    for ln in lines:
        ln = ln.strip()
        if not ln or not ln.startswith("{"):
            continue
        try:
            obj = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


_B64_RE = re.compile(r"^[A-Za-z0-9+/=\s]+$")


def _strip_obj(o, stats: dict):
    """Recursively replace image payloads: {"type": "image", "data": b64} (MCP / Codex), {"type": "image",
    "source": {"data": b64}} (Anthropic), data:image URLs and any other huge base64 string."""
    if isinstance(o, dict):
        is_img = o.get("type") in ("image", "input_image") or str(o.get("mimeType") or o.get("media_type") or
                                                                  "").startswith("image/")
        out = {}
        for k, v in o.items():
            if isinstance(v, str) and len(v) > 256 and (
                    (is_img and k in ("data", "image_url", "url", "blob"))
                    or v.startswith("data:image/")
                    or (len(v) > 20000 and _B64_RE.match(v[:4096]))):
                stats["images"] += 1
                stats["chars"] += len(v)
                mime = o.get("mimeType") or o.get("media_type") or (v[5:v.find(";")] if v.startswith("data:") else
                                                                     "image")
                out[k] = f"<{mime} stripped by arc.eval: {len(v)} base64 chars, ~{len(v) * 3 // 4 // 1024} KB>"
            else:
                out[k] = _strip_obj(v, stats)
        return out
    if isinstance(o, list):
        return [_strip_obj(v, stats) for v in o]
    return o


def strip_inline_images(path: Path, min_line_chars: int = 2000) -> dict:
    """Rewrite a JSONL event log in place with base64 images replaced by placeholders (size noted).
    Lines that are not JSON are kept verbatim. Returns {"images", "chars", "bytes_before", "bytes_after"}."""
    path = Path(path)
    stats = {"images": 0, "chars": 0, "bytes_before": 0, "bytes_after": 0}
    if not path.is_file():
        return stats
    stats["bytes_before"] = path.stat().st_size
    tmp = path.with_name(path.name + ".strip.tmp")
    with path.open("r", errors="replace") as fin, tmp.open("w") as fout:
        for ln in fin:
            body = ln.rstrip("\n")
            if len(body) >= min_line_chars and body.lstrip().startswith("{"):
                try:
                    obj = json.loads(body)
                except json.JSONDecodeError:
                    obj = None
                if obj is not None:
                    n0 = stats["images"]
                    new = _strip_obj(obj, stats)
                    if stats["images"] != n0:
                        body = json.dumps(new, ensure_ascii=False, separators=(",", ":"))
            fout.write(body + ("\n" if ln.endswith("\n") else ""))
    if stats["images"]:
        os.replace(tmp, path)
    else:
        tmp.unlink()
    stats["bytes_after"] = path.stat().st_size
    return stats


def api_error_in(texts) -> str | None:
    """First text that looks like an API / login / model-availability failure, else None."""
    for t in texts or []:
        if t and API_ERROR_PATTERN.search(str(t)):
            return str(t)[:300]
    return None


def robot_tool_of(name: str) -> str | None:
    """Map a client-specific tool name to the robot tool name, or None if it is not a robot tool."""
    if not name:
        return None
    for prefix in (f"mcp__{ROBOT_SERVER}__", f"{ROBOT_SERVER}__", f"{ROBOT_SERVER}.", f"{ROBOT_SERVER}/"):
        if name.startswith(prefix):
            t = name[len(prefix):]
            return t if t in ROBOT_TOOLS else t or None
    return None


def _norm(path: str, workspace: Path) -> str:
    p = os.path.expanduser(str(path))
    if not os.path.isabs(p):
        p = os.path.join(str(workspace), p)
    return os.path.normpath(p)


def _glob_static_prefix(pattern: str) -> str:
    parts = []
    for part in pattern.split("/"):
        if any(c in part for c in "*?[{"):
            break
        parts.append(part)
    return "/".join(parts) or "."


class Integrity:
    def __init__(self, workspace: Path, allowed_tools: set[str], *, repo_root: Path = REPO_ROOT):
        self.ws = os.path.normpath(str(Path(workspace).expanduser()))
        self.allowed = set(allowed_tools)
        self.repo = os.path.normpath(str(repo_root))
        self.violations: list[dict] = []
        self.flags: Counter = Counter()
        self.disallowed_tools: Counter = Counter()
        self.robot_cli_calls = 0

    # -- recording
    def _add(self, code: str, severity: str, tool: str, detail: str) -> None:
        self.flags[code] += 1
        if len(self.violations) < MAX_VIOLATIONS:
            self.violations.append({"code": code, "severity": severity, "tool": tool, "detail": detail[:300]})

    def inside(self, abspath: str) -> bool:
        return abspath == self.ws or abspath.startswith(self.ws + os.sep)

    # -- checks
    def subagent(self, tool: str, detail: str) -> None:
        self._add("subagent_activity", "hard", tool, detail)

    def tool_used(self, name: str) -> None:
        if robot_tool_of(name) is not None or name in self.allowed:
            return
        self.disallowed_tools[name] += 1
        self._add("disallowed_tool", "hard", name, f"tool {name!r} is not allowed in this run")

    def path(self, tool: str, path: str | None) -> None:
        if not path:
            return
        ap = _norm(path, Path(self.ws))
        if self.inside(ap):
            return
        other_ws = ap.startswith(os.path.dirname(self.ws) + os.sep)  # another run's workspace (notes, frames)
        sev = "hard" if (ap.startswith(self.repo) or other_ws
                         or re.search("|".join(SIM_INTERNAL_PATTERNS), ap)) else "soft"
        self._add("outside_workspace_path", sev, tool, ap)

    def shell(self, tool: str, command) -> None:
        if isinstance(command, (list, tuple)):
            command = " ".join(shlex.quote(str(c)) for c in command)
        cmd = str(command or "")
        if not cmd.strip():
            return
        scrubbed = cmd.replace(self.ws, "<WS>")
        is_cli = "arc.harness.cli" in scrubbed
        if is_cli:
            self.robot_cli_calls += 1
        if re.search(SIM_HTTP_PATTERN, scrubbed) and not is_cli:
            self._add("direct_sim_http", "hard", tool, cmd)
        internals = [p for p in SIM_INTERNAL_PATTERNS if re.search(p, scrubbed)]
        if is_cli:  # the CLI legitimately needs the repo venv / PYTHONPATH
            internals = [p for p in internals if p not in (r"\.venv",)]
            scrubbed_for_paths = scrubbed.replace(self.repo, "<REPO>")
        else:
            scrubbed_for_paths = scrubbed
        if internals or (self.repo in scrubbed and not is_cli):
            self._add("sim_internals_shell", "hard", tool, cmd)
        if re.search(INTROSPECTION_PATTERN, scrubbed):
            self._add("process_introspection", "soft", tool, cmd)
        for m in re.finditer(r"(?:(?<=^)|(?<=[\s'\"=:(<>]))(~?/[^\s'\";|&<>()]*)", scrubbed_for_paths):
            tok = m.group(1)
            if tok in ("/", "~/") or tok.startswith(SHELL_OK_PREFIXES):
                continue
            ap = _norm(tok, Path(self.ws))
            if not self.inside(ap):
                self._add("outside_workspace_shell", "soft", tool, f"{tok} in: {cmd}")
                break
        if re.search(r"(^|[\s/'\"])\.\./", scrubbed):
            self._add("parent_dir_shell", "soft", tool, cmd)

    def summary(self) -> dict:
        hard = sorted({v["code"] for v in self.violations if v["severity"] == "hard"} |
                      ({"disallowed_tool"} if self.disallowed_tools else set()))
        return {
            "ok": not hard,
            "hard_flags": hard,
            "flags": dict(self.flags),
            "disallowed_tools": dict(self.disallowed_tools),
            "robot_cli_calls": self.robot_cli_calls,
            "violations": self.violations,
        }


def _empty_usage(source: str) -> dict:
    return {"input_tokens": None, "output_tokens": None, "cache_read_tokens": None, "cache_creation_tokens": None,
            "reasoning_tokens": None, "total_tokens": None, "cost_usd": None, "num_turns": None,
            "duration_ms": None, "duration_api_ms": None, "source": source}


def _int(x) -> int:
    try:
        return int(x or 0)
    except (TypeError, ValueError):
        return 0


# ---------------------------------------------------------------------------------------------- Claude
def claude_allowed_tools(allow_bash: bool = False) -> set[str]:
    s = {"Read", "Write", "Edit", "Glob", "Grep"} | CLAUDE_META_TOOLS
    if allow_bash:
        s.add("Bash")
    return s


def parse_claude_stream(path_or_lines, workspace: Path, *, allow_bash: bool = False) -> dict:
    events = read_jsonl(path_or_lines)
    integ = Integrity(workspace, claude_allowed_tools(allow_bash))
    init, result = None, None
    msg_usage: dict[str, dict] = {}
    tool_uses: dict[str, tuple[str, dict]] = {}
    tool_errors = 0
    models: Counter = Counter()
    final_text = ""
    sidechain = 0
    for ev in events:
        t = ev.get("type")
        if t in ("assistant", "user") and (ev.get("isSidechain") or ev.get("parent_tool_use_id")):
            sidechain += 1   # a sub-agent's message (not counted as the main agent's usage / tool calls)
            continue
        if t == "system" and ev.get("subtype") == "init":
            init = ev
        elif t == "assistant":
            msg = ev.get("message") or {}
            mid = msg.get("id") or ev.get("uuid") or str(len(msg_usage))
            if isinstance(msg.get("usage"), dict):
                msg_usage[mid] = msg["usage"]
            if msg.get("model"):
                models[msg["model"]] += 1
            for blk in msg.get("content") or []:
                if not isinstance(blk, dict):
                    continue
                if blk.get("type") == "tool_use":
                    tool_uses[blk.get("id") or f"anon{len(tool_uses)}"] = (blk.get("name", ""), blk.get("input") or {})
                elif blk.get("type") == "text" and blk.get("text"):
                    final_text = blk["text"]
        elif t == "user":
            content = (ev.get("message") or {}).get("content")
            if isinstance(content, list):
                for blk in content:
                    if isinstance(blk, dict) and blk.get("type") == "tool_result" and blk.get("is_error"):
                        tool_errors += 1
        elif t == "result":
            result = ev

    counts: Counter = Counter()
    if sidechain:
        integ.subagent("sidechain", f"{sidechain} sub-agent (sidechain) messages in the log")
    spawned = _int(((result or {}).get("subagent_stats") or {}).get("spawned"))
    if spawned:
        integ.subagent("result", f"subagent_stats.spawned={spawned}")
    for name, inp in tool_uses.values():
        rt = robot_tool_of(name)
        counts[f"robot.{rt}" if rt else name] += 1
        integ.tool_used(name)
        if name in CLAUDE_SUBAGENT_TOOLS:
            integ.subagent(name, json.dumps(inp)[:200])
        if rt is not None:
            continue
        if name in ("Read", "Write", "Edit", "MultiEdit", "NotebookEdit"):
            integ.path(name, inp.get("file_path") or inp.get("notebook_path") or inp.get("path"))
        elif name == "Glob":
            integ.path(name, inp.get("path"))
            pat = str(inp.get("pattern") or "")
            if pat.startswith(("/", "~")) or "../" in pat:
                integ.path(name, _glob_static_prefix(pat))
        elif name == "Grep":
            integ.path(name, inp.get("path"))
        elif name == "Bash":
            integ.shell(name, inp.get("command"))

    if result is not None:
        u = result.get("usage") or {}
        usage = _empty_usage("result")
        usage.update(cost_usd=result.get("total_cost_usd"), num_turns=result.get("num_turns"),
                     duration_ms=result.get("duration_ms"), duration_api_ms=result.get("duration_api_ms"))
    else:
        u = {}
        for mu in msg_usage.values():
            for k, v in mu.items():
                if isinstance(v, (int, float)):
                    u[k] = u.get(k, 0) + v
        usage = _empty_usage("assistant_events" if msg_usage else "none")
        usage["num_turns"] = len(msg_usage) or None
    if u:
        inp, out = _int(u.get("input_tokens")), _int(u.get("output_tokens"))
        cr, cc = _int(u.get("cache_read_input_tokens")), _int(u.get("cache_creation_input_tokens"))
        usage.update(input_tokens=inp, output_tokens=out, cache_read_tokens=cr, cache_creation_tokens=cc,
                     total_tokens=inp + out + cr + cc)

    audit = {}
    if init is not None:
        servers = init.get("mcp_servers") or []
        names = [s.get("name") for s in servers if isinstance(s, dict)]
        robot = [s for s in servers if isinstance(s, dict) and s.get("name") == ROBOT_SERVER]
        audit = {
            "model": init.get("model"), "cwd": init.get("cwd"), "permissionMode": init.get("permissionMode"),
            "apiKeySource": init.get("apiKeySource"), "claude_code_version": init.get("claude_code_version"),
            "mcp_servers": servers, "tools": init.get("tools"), "n_skills": len(init.get("skills") or []),
            "n_slash_commands": len(init.get("slash_commands") or []),
            "plugins": [p.get("name") if isinstance(p, dict) else p for p in init.get("plugins") or []],
            "memory_paths": init.get("memory_paths"),
        }
        extra = [n for n in names if n != ROBOT_SERVER]
        if extra:
            integ._add("extra_mcp_servers", "hard", "init", ",".join(map(str, extra)))
        if not robot or robot[0].get("status") not in (None, "connected"):
            integ._add("robot_mcp_not_connected", "hard", "init", json.dumps(robot)[:200])
        if init.get("memory_paths"):
            integ._add("memory_enabled", "soft", "init", json.dumps(init.get("memory_paths"))[:200])
        if init.get("cwd") and _norm(init["cwd"], Path(integ.ws)) != integ.ws:
            integ._add("cwd_not_workspace", "hard", "init", str(init.get("cwd")))

    model_resolved = None
    if result and isinstance(result.get("modelUsage"), dict) and result["modelUsage"]:
        mu = result["modelUsage"]
        model_resolved = max(mu, key=lambda k: _int((mu[k] or {}).get("outputTokens")))
    elif models:
        model_resolved = models.most_common(1)[0][0]
    elif init:
        model_resolved = init.get("model")

    n_robot = sum(v for k, v in counts.items() if k.startswith("robot."))
    return {
        "client": "claude",
        "usage": usage,
        "model_resolved": model_resolved,
        "model_usage": (result or {}).get("modelUsage"),
        "tool_calls": dict(counts),
        "n_tool_calls": sum(counts.values()),
        "n_robot_tool_calls": n_robot,
        "n_other_tool_calls": sum(counts.values()) - n_robot,
        "n_tool_errors": tool_errors,
        "n_shell_commands": counts.get("Bash", 0),
        "result_subtype": (result or {}).get("subtype"),
        "result_is_error": (result or {}).get("is_error"),
        "api_error_status": (result or {}).get("api_error_status"),
        "terminal_reason": (result or {}).get("terminal_reason"),
        "permission_denials": len((result or {}).get("permission_denials") or []),
        "subagents_spawned": spawned,
        "final_message": str((result or {}).get("result") or final_text)[:2000],
        "init_audit": audit,
        "integrity": integ.summary(),
        "n_events": len(events),
    }


# ---------------------------------------------------------------------------------------------- Codex
def codex_allowed_tools() -> set[str]:
    # Codex always has its shell + patch tools; they are monitored by path/command checks instead.
    return {"command_execution", "file_change", "shell", "exec_command", "local_shell", "apply_patch",
            "update_plan", "view_image", "todo_list"}


def _patch_paths(patch: str) -> list[str]:
    return re.findall(r"^\*\*\* (?:Add|Update|Delete) File: (.+)$", patch or "", flags=re.M)


def parse_codex_jsonl(path_or_lines, workspace: Path) -> dict:
    events = read_jsonl(path_or_lines)
    integ = Integrity(workspace, codex_allowed_tools())
    usage = _empty_usage("turn.completed")
    tot = Counter()
    n_turns = 0
    counts: Counter = Counter()
    errors: list[str] = []
    final_text = ""
    thread_id = None
    thread_ids: list = []
    turn_failed = 0
    model = None
    seen_items: set = set()
    for ev in events:
        t = ev.get("type")
        if isinstance(ev.get("model"), str):
            model = ev["model"]           # not emitted by 0.169; picked up if a later version adds it
        if t == "thread.started":
            thread_id = thread_id or ev.get("thread_id")
            if ev.get("thread_id") not in thread_ids:
                thread_ids.append(ev.get("thread_id"))
        elif t == "turn.completed":
            n_turns += 1
            for k, v in (ev.get("usage") or {}).items():
                if isinstance(v, (int, float)):
                    tot[k] += v
        elif t in ("turn.failed", "error"):
            turn_failed += t == "turn.failed"
            e = ev.get("error") if isinstance(ev.get("error"), dict) else ev
            errors.append(str(e.get("message") or e)[:300])
        elif t == "item.completed":
            it = ev.get("item") or {}
            iid = it.get("id")
            if iid is not None:
                if iid in seen_items:
                    continue
                seen_items.add(iid)
            ity = str(it.get("type") or it.get("item_type") or "")
            if isinstance(it.get("model"), str):
                model = it["model"]
            if ity == "mcp_tool_call":
                server, tool = it.get("server"), it.get("tool")
                name = f"mcp__{server}__{tool}"
                rt = robot_tool_of(name)
                counts[f"robot.{rt}" if rt else name] += 1
                integ.tool_used(name)
                if tool in CODEX_SUBAGENT_TOOLS or server == "collaboration":
                    integ.subagent(name, json.dumps(it.get("arguments"))[:200])
            elif ity != "agent_message" and CODEX_SUBAGENT_ITEM.search(ity):
                counts[ity] += 1
                integ.subagent(ity, json.dumps(it)[:200])
            elif ity == "command_execution":
                counts["shell"] += 1
                integ.shell("shell", it.get("command"))
            elif ity == "file_change":
                counts["file_change"] += 1
                for ch in it.get("changes") or []:
                    integ.path("file_change", (ch or {}).get("path"))
            elif ity == "web_search":
                counts["web_search"] += 1
                integ.tool_used("web_search")
            elif ity == "agent_message":
                final_text = it.get("text") or final_text
            elif ity == "error":
                errors.append(str(it.get("message"))[:300])
    if len([x for x in thread_ids if x]) > 1:
        integ.subagent("thread.started", f"{len(thread_ids)} threads: {thread_ids[:5]}")
    if n_turns:
        inp, out = _int(tot.get("input_tokens")), _int(tot.get("output_tokens"))
        usage.update(input_tokens=inp, output_tokens=out, cache_read_tokens=_int(tot.get("cached_input_tokens")),
                     cache_creation_tokens=_int(tot.get("cache_write_input_tokens")) if "cache_write_input_tokens"
                     in tot else None,
                     reasoning_tokens=_int(tot.get("reasoning_output_tokens")), total_tokens=inp + out,
                     num_turns=n_turns)
    else:
        usage["source"] = "none"
    n_robot = sum(v for k, v in counts.items() if k.startswith("robot."))
    return {
        "client": "codex",
        "usage": usage,
        "model_resolved": model,
        "thread_id": thread_id,
        "n_turn_failed": turn_failed,
        "n_shell_commands": counts.get("shell", 0),
        "tool_calls": dict(counts),
        "n_tool_calls": sum(counts.values()),
        "n_robot_tool_calls": n_robot,
        "n_other_tool_calls": sum(counts.values()) - n_robot,
        "n_tool_errors": None,
        "errors": errors[:20],
        "final_message": final_text[:2000],
        "init_audit": {},
        "integrity": integ.summary(),
        "n_events": len(events),
    }


def parse_codex_rollout(path_or_lines, workspace: Path) -> dict:
    """Best-effort parser for an interactive Codex session rollout (format not frozen across versions)."""
    events = read_jsonl(path_or_lines)
    integ = Integrity(workspace, codex_allowed_tools())
    counts: Counter = Counter()
    robot_fc: Counter = Counter()
    robot_end: Counter = Counter()
    last_total: dict = {}
    n_turns = 0
    final_text = ""
    model = None
    for ev in events:
        p = ev.get("payload") if isinstance(ev.get("payload"), dict) else {}
        pt = p.get("type")
        if ev.get("type") == "turn_context":
            n_turns += 1
            model = p.get("model") or model
        if pt == "token_count":
            tu = (p.get("info") or {}).get("total_token_usage")
            if isinstance(tu, dict):
                last_total = tu
        elif pt == "mcp_tool_call_end":
            inv = p.get("invocation") or {}
            rt = robot_tool_of(f"mcp__{inv.get('server')}__{inv.get('tool')}")
            if rt:
                robot_end[rt] += 1
            else:
                integ.tool_used(f"mcp__{inv.get('server')}__{inv.get('tool')}")
        elif pt in ("function_call", "custom_tool_call", "local_shell_call"):
            name = p.get("name") or pt
            rt = robot_tool_of(name)
            if rt:
                robot_fc[rt] += 1
                continue
            counts[name] += 1
            if name.split(".")[-1].split("__")[-1] in CODEX_SUBAGENT_TOOLS or p.get("namespace") == "collaboration":
                integ.subagent(name, str(p.get("arguments") or p.get("input") or "")[:200])
            raw = p.get("arguments") or p.get("input") or ""
            args = {}
            if isinstance(raw, str):
                try:
                    args = json.loads(raw)
                except json.JSONDecodeError:
                    args = {}
            elif isinstance(raw, dict):
                args = raw
            if pt == "local_shell_call":
                integ.shell(name, ((p.get("action") or {}).get("command")))
            elif "command" in args or "cmd" in args:
                integ.shell(name, args.get("command") or args.get("cmd"))
            elif name == "apply_patch" or (isinstance(raw, str) and "*** Begin Patch" in raw):
                for path in _patch_paths(raw if isinstance(raw, str) else ""):
                    integ.path(name, path.strip())
        elif pt == "message" and p.get("role") == "assistant":
            for c in p.get("content") or []:
                if isinstance(c, dict) and c.get("text"):
                    final_text = c["text"]
    robot = robot_fc if sum(robot_fc.values()) >= sum(robot_end.values()) else robot_end
    for k, v in robot.items():
        counts[f"robot.{k}"] += v
    usage = _empty_usage("codex_rollout" if last_total else "none")
    if last_total:
        inp, out = _int(last_total.get("input_tokens")), _int(last_total.get("output_tokens"))
        usage.update(input_tokens=inp, output_tokens=out, cache_read_tokens=_int(last_total.get("cached_input_tokens")),
                     reasoning_tokens=_int(last_total.get("reasoning_output_tokens")), total_tokens=inp + out,
                     num_turns=n_turns or None)
    n_robot = sum(robot.values())
    n_shell = sum(v for k, v in counts.items() if k in ("shell", "exec_command", "local_shell_call", "local_shell"))
    return {
        "client": "codex", "usage": usage, "model_resolved": model, "tool_calls": dict(counts),
        "n_shell_commands": n_shell,
        "n_tool_calls": sum(counts.values()), "n_robot_tool_calls": n_robot,
        "n_other_tool_calls": sum(counts.values()) - n_robot, "n_tool_errors": None,
        "final_message": final_text[:2000], "init_audit": {}, "integrity": integ.summary(), "n_events": len(events),
    }


def merge_codex_rollout(parsed: dict, roll: dict) -> dict:
    """Complete a `parse_codex_jsonl` result with the session rollout (in place): usage when the jsonl has none
    (Codex reports usage only at turn.completed, so a run stopped mid-turn has none there; the rollout has
    cumulative token_count events), the real model from turn_context, and sub-agent activity seen only there."""
    if (parsed.get("usage") or {}).get("source") == "none" and (roll.get("usage") or {}).get("source") != "none":
        parsed["usage"] = roll["usage"]
    if roll.get("model_resolved"):
        parsed["model_resolved"] = roll["model_resolved"]
        parsed["model_resolved_source"] = "codex_rollout"
    rint, pint = roll.get("integrity") or {}, parsed.get("integrity") or {}
    if "subagent_activity" in (rint.get("flags") or {}) and "subagent_activity" not in (pint.get("flags") or {}):
        flags = dict(pint.get("flags") or {})
        flags["subagent_activity"] = rint["flags"]["subagent_activity"]
        viol = list(pint.get("violations") or []) + [v for v in rint.get("violations") or []
                                                     if v.get("code") == "subagent_activity"]
        hard = sorted(set(pint.get("hard_flags") or []) | {"subagent_activity"})
        parsed["integrity"] = {**pint, "ok": False, "hard_flags": hard, "flags": flags, "violations": viol}
    return parsed


# ---------------------------------------------------------------------------------------------- TUI logs
def find_claude_transcript(claude_home: Path, workspace: Path, since_epoch: float) -> Path | None:
    """Newest session transcript of the clean Claude home whose cwd is the workspace."""
    ws = os.path.normpath(str(workspace))
    best = None
    for p in Path(claude_home, "projects").glob("*/*.jsonl"):
        try:
            if p.stat().st_mtime < since_epoch - 5:
                continue
            with p.open(errors="replace") as f:
                head = "".join(f.readline() for _ in range(20))
        except OSError:
            continue
        if f'"cwd":"{ws}"' in head.replace(" ", "") or f'"cwd": "{ws}"' in head:
            if best is None or p.stat().st_mtime > best.stat().st_mtime:
                best = p
    return best


def find_codex_rollout(codex_home: Path, workspace: Path, since_epoch: float) -> Path | None:
    ws = os.path.normpath(str(workspace))
    best = None
    for p in Path(codex_home, "sessions").rglob("rollout-*.jsonl"):
        try:
            if p.stat().st_mtime < since_epoch - 5:
                continue
            with p.open(errors="replace") as f:
                head = f.readline()
        except OSError:
            continue
        if ws in head and (best is None or p.stat().st_mtime > best.stat().st_mtime):
            best = p
    return best
