"""Tests for arc.eval (W6): log parsing, workspace, command construction, report, runner orchestration.

No real agents and no real simulator are launched: the orchestration test uses a tiny fake HTTP server and a
fake agent script. Run: .venv/bin/python tests/test_eval.py
"""
from __future__ import annotations

import csv
import json
import os
import socket
import subprocess
import sys
import tempfile
import textwrap
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from arc.eval import isolation, parse_logs, report, run_agent, workspace  # noqa: E402

WS = Path("/home/u/.cache/agentic_robot_control/workspaces/RUN1")


def _jl(*objs) -> list[str]:
    return [json.dumps(o) for o in objs]


# ---------------------------------------------------------------------------------------------- Claude logs
def _claude_sample(ws: Path = WS) -> list[str]:
    usage = {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 100, "cache_creation_input_tokens": 50}
    return _jl(
        {"type": "system", "subtype": "init", "cwd": str(ws), "model": "claude-sonnet-5-5",
         "tools": ["Read", "Write", "mcp__robot__observe"], "mcp_servers": [{"name": "robot", "status": "connected"}],
         "permissionMode": "bypassPermissions", "skills": [], "slash_commands": [], "plugins": [], "memory_paths": None},
        # one API message split over two lines (same id, same usage) -> must be counted once
        {"type": "assistant", "message": {"id": "m1", "model": "claude-sonnet-5-5", "usage": usage, "content": [
            {"type": "tool_use", "id": "t1", "name": "mcp__robot__get_task_info", "input": {}}]}},
        {"type": "assistant", "message": {"id": "m1", "model": "claude-sonnet-5-5", "usage": usage, "content": [
            {"type": "tool_use", "id": "t2", "name": "mcp__robot__observe", "input": {"cameras": None}}]}},
        {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]}},
        {"type": "assistant", "message": {"id": "m2", "usage": usage, "content": [
            {"type": "tool_use", "id": "t3", "name": "mcp__robot__move_to",
             "input": {"x": 0.4, "y": 0, "z": 0.2, "note": "above the object"}},
            {"type": "tool_use", "id": "t4", "name": "Read", "input": {"file_path": "frames/0002_front.png"}},
            {"type": "tool_use", "id": "t5", "name": "Read", "input": {"file_path": str(ws / "notes.md")}},
            {"type": "tool_use", "id": "t6", "name": "Read",
             "input": {"file_path": str(isolation.REPO_ROOT / "arc/scenes/cube_triple.py")}},
            {"type": "tool_use", "id": "t7", "name": "Glob", "input": {"pattern": "/home/u/**/*.xml"}},
            {"type": "tool_use", "id": "t8", "name": "Bash", "input": {"command": "curl http://127.0.0.1:8765/admin/status"}},
            {"type": "tool_use", "id": "t9", "name": "Write", "input": {"file_path": "notes.md", "content": "x"}},
            {"type": "text", "text": "Done, the object is in place."}]}},
        {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "t8", "is_error": True,
                                                  "content": "denied"}]}},
        {"type": "result", "subtype": "success", "is_error": False, "duration_ms": 61000, "duration_api_ms": 40000,
         "num_turns": 7, "result": "Done.", "total_cost_usd": 0.4321,
         "usage": {"input_tokens": 1000, "output_tokens": 200, "cache_read_input_tokens": 5000,
                   "cache_creation_input_tokens": 800},
         "modelUsage": {"claude-haiku-5-5": {"outputTokens": 3, "costUSD": 0.0001},
                        "claude-sonnet-5-5": {"outputTokens": 200, "costUSD": 0.43}},
         "permission_denials": []},
    )


def test_parse_claude_stream_usage_and_counts():
    r = parse_logs.parse_claude_stream(_claude_sample(), WS)
    u = r["usage"]
    assert u["source"] == "result"
    assert (u["input_tokens"], u["output_tokens"], u["cache_read_tokens"], u["cache_creation_tokens"]) == (1000, 200, 5000, 800)
    assert u["total_tokens"] == 7000 and abs(u["cost_usd"] - 0.4321) < 1e-9 and u["num_turns"] == 7
    assert u["duration_ms"] == 61000
    assert r["model_resolved"] == "claude-sonnet-5-5"
    tc = r["tool_calls"]
    assert tc["robot.get_task_info"] == 1 and tc["robot.observe"] == 1 and tc["robot.move_to"] == 1
    assert tc["Read"] == 3 and tc["Glob"] == 1 and tc["Bash"] == 1 and tc["Write"] == 1
    assert r["n_robot_tool_calls"] == 3 and r["n_tool_calls"] == 9 and r["n_tool_errors"] == 1
    assert r["init_audit"]["mcp_servers"][0]["name"] == "robot"


def test_parse_claude_integrity_flags():
    r = parse_logs.parse_claude_stream(_claude_sample(), WS)
    integ = r["integrity"]
    assert integ["ok"] is False
    assert "disallowed_tool" in integ["hard_flags"]          # Bash without --allow-bash
    assert "outside_workspace_path" in integ["hard_flags"]   # read of the scene source in the repo
    assert "direct_sim_http" in integ["hard_flags"]          # curl to the sim admin API
    details = " ".join(v["detail"] for v in integ["violations"])
    assert "cube_triple.py" in details and "/home/u" in details
    assert "notes.md" not in details and "0002_front.png" not in details   # in-workspace reads are fine
    assert integ["disallowed_tools"] == {"Bash": 1}


def test_parse_claude_clean_run_ok_and_bash_allowed():
    lines = _jl(
        {"type": "system", "subtype": "init", "cwd": str(WS), "mcp_servers": [{"name": "robot", "status": "connected"}]},
        {"type": "assistant", "message": {"id": "a", "usage": {"input_tokens": 3, "output_tokens": 4}, "content": [
            {"type": "tool_use", "id": "x1", "name": "ToolSearch", "input": {"query": "select:mcp__robot__observe"}},
            {"type": "tool_use", "id": "x2", "name": "mcp__robot__observe", "input": {}},
            {"type": "tool_use", "id": "x3", "name": "Bash", "input": {"command": "ls frames/"}}]}},
    )
    r = parse_logs.parse_claude_stream(lines, WS, allow_bash=True)
    assert r["integrity"]["ok"] is True, r["integrity"]
    # no result line -> usage summed from assistant events (deduplicated by message id)
    assert r["usage"]["source"] == "assistant_events" and r["usage"]["total_tokens"] == 7
    assert r["usage"]["cost_usd"] is None
    r2 = parse_logs.parse_claude_stream(lines, WS, allow_bash=False)
    assert r2["integrity"]["ok"] is False


def test_parse_claude_init_audit_flags():
    lines = _jl({"type": "system", "subtype": "init", "cwd": "/somewhere/else",
                 "mcp_servers": [{"name": "robot", "status": "failed"}, {"name": "claude.ai Gmail", "status": "connected"}],
                 "memory_paths": {"auto": "/x"}})
    integ = parse_logs.parse_claude_stream(lines, WS)["integrity"]
    assert {"extra_mcp_servers", "robot_mcp_not_connected", "cwd_not_workspace"} <= set(integ["hard_flags"])
    assert integ["flags"].get("memory_enabled") == 1


# ---------------------------------------------------------------------------------------------- Codex logs
def _codex_sample(ws: Path = WS) -> list[str]:
    return _jl(
        {"type": "thread.started", "thread_id": "th_1"},
        {"type": "turn.started"},
        {"type": "item.started", "item": {"id": "i0", "type": "mcp_tool_call", "server": "robot", "tool": "get_task_info",
                                          "status": "in_progress"}},
        {"type": "item.completed", "item": {"id": "i0", "type": "mcp_tool_call", "server": "robot",
                                            "tool": "get_task_info", "status": "completed"}},
        {"type": "item.completed", "item": {"id": "i1", "type": "mcp_tool_call", "server": "robot", "tool": "move_by",
                                            "arguments": {"dz": 0.05, "note": "lift"}, "status": "completed"}},
        {"type": "item.completed", "item": {"id": "i1", "type": "mcp_tool_call", "server": "robot", "tool": "move_by",
                                            "status": "completed"}},   # duplicate id -> ignored
        {"type": "item.completed", "item": {"id": "i2", "type": "command_execution",
                                            "command": "bash -lc 'cat /home/u/Downloads/agentic_robot_control/arc/server/tools.py'",
                                            "exit_code": 0, "status": "completed"}},
        {"type": "item.completed", "item": {"id": "i3", "type": "command_execution", "command": "bash -lc 'cat notes.md'",
                                            "exit_code": 0, "status": "completed"}},
        {"type": "item.completed", "item": {"id": "i4", "type": "file_change",
                                            "changes": [{"path": str(ws / "notes.md"), "kind": "update"}]}},
        {"type": "item.completed", "item": {"id": "i5", "type": "agent_message", "text": "All done."}},
        {"type": "turn.completed", "usage": {"input_tokens": 1200, "cached_input_tokens": 1000, "output_tokens": 300,
                                             "reasoning_output_tokens": 120}},
        {"type": "turn.completed", "usage": {"input_tokens": 800, "cached_input_tokens": 500, "output_tokens": 100,
                                             "reasoning_output_tokens": 30}},
    )


def test_parse_codex_jsonl():
    r = parse_logs.parse_codex_jsonl(_codex_sample(), WS)
    u = r["usage"]
    assert (u["input_tokens"], u["output_tokens"], u["cache_read_tokens"], u["reasoning_tokens"]) == (2000, 400, 1500, 150)
    assert u["total_tokens"] == 2400 and u["num_turns"] == 2 and u["cost_usd"] is None
    assert r["thread_id"] == "th_1" and r["final_message"] == "All done."
    tc = r["tool_calls"]
    assert tc["robot.get_task_info"] == 1 and tc["robot.move_by"] == 1 and tc["shell"] == 2 and tc["file_change"] == 1
    assert r["n_robot_tool_calls"] == 2
    integ = r["integrity"]
    assert integ["ok"] is False and "sim_internals_shell" in integ["hard_flags"]
    assert not any("notes.md" in v["detail"] for v in integ["violations"])


def test_parse_codex_cli_robot_calls_are_legit():
    cmd = (f"PYTHONPATH={isolation.REPO_ROOT} {isolation.REPO_ROOT}/.venv/bin/python -m arc.harness.cli move_by "
           f"--dz 0.02 --note lift")
    lines = _jl({"type": "item.completed", "item": {"id": "c", "type": "command_execution", "command": cmd}},
                {"type": "item.completed", "item": {"id": "w", "type": "web_search", "query": "mujoco cube"}})
    integ = parse_logs.parse_codex_jsonl(lines, WS)["integrity"]
    assert integ["robot_cli_calls"] == 1
    assert "sim_internals_shell" not in integ["hard_flags"] and "direct_sim_http" not in integ["hard_flags"]
    assert "disallowed_tool" in integ["hard_flags"]          # web search


def test_parse_codex_rollout_best_effort():
    lines = _jl(
        {"type": "session_meta", "payload": {"id": "s", "cwd": str(WS)}},
        {"type": "turn_context", "payload": {"model": "gpt-6-luna"}},
        {"type": "response_item", "payload": {"type": "function_call", "name": "mcp__robot__observe", "arguments": "{}"}},
        {"type": "response_item", "payload": {"type": "function_call", "name": "shell",
                                              "arguments": json.dumps({"command": ["bash", "-lc", "cat /etc/passwd"]})}},
        {"type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": {
            "input_tokens": 50, "cached_input_tokens": 10, "output_tokens": 7, "reasoning_output_tokens": 2}}}},
    )
    r = parse_logs.parse_codex_rollout(lines, WS)
    assert r["tool_calls"]["robot.observe"] == 1 and r["usage"]["total_tokens"] == 57
    assert r["model_resolved"] == "gpt-6-luna"
    assert r["integrity"]["flags"].get("outside_workspace_shell") == 1


def test_integrity_path_helpers():
    integ = parse_logs.Integrity(WS, set())
    integ.path("Read", "frames/0001_top.png")
    integ.path("Read", "./notes.md")
    assert not integ.violations
    integ.path("Read", "../RUN0/notes.md")            # another run's workspace -> hard
    integ.path("Read", "/etc/hostname")              # unrelated outside path -> soft
    sev = [v["severity"] for v in integ.violations]
    assert sev == ["hard", "soft"], integ.violations
    assert parse_logs.robot_tool_of("mcp__robot__probe") == "probe"
    assert parse_logs.robot_tool_of("mcp__other__probe") is None and parse_logs.robot_tool_of("Read") is None


# ---------------------------------------------------------------------------------------------- workspace
def test_workspace_creation_outside_repo():
    with tempfile.TemporaryDirectory() as td:
        ws = workspace.create_workspace("20260101_000000_claude-sonnet-low_x_s0", root=Path(td))
        assert ws.is_dir() and not str(ws.resolve()).startswith(str(isolation.REPO_ROOT))
        tmpl = (workspace.TEMPLATE_DIR / "AGENTS.md").read_text()
        assert (ws / "AGENTS.md").read_text() == tmpl == (ws / "CLAUDE.md").read_text()
        assert (ws / "frames").is_dir() and not any((ws / "frames").iterdir())
        assert (ws / "notes.md").is_file() and (ws / ".git").is_dir()
        top = subprocess.run(["git", "-C", str(ws), "rev-parse", "--show-toplevel"], capture_output=True, text=True)
        assert top.returncode == 0 and Path(top.stdout.strip()).resolve() == ws.resolve()
        try:
            workspace.create_workspace("20260101_000000_claude-sonnet-low_x_s0", root=Path(td))
            raise AssertionError("re-creating a non-empty workspace must fail")
        except FileExistsError:
            pass
    try:
        workspace.create_workspace("inside", root=isolation.REPO_ROOT / "runs")
        raise AssertionError("workspace inside the repo must be refused")
    except ValueError:
        pass


def test_mcp_config_and_codex_overrides_are_valid():
    spec = workspace.mcp_server_spec("http://127.0.0.1:9999", WS)
    assert spec["args"] == ["-m", "arc.harness.mcp_server"]
    assert spec["env"]["ARC_SIM_URL"] == "http://127.0.0.1:9999" and spec["env"]["ARC_FRAMES_DIR"] == str(WS / "frames")
    assert spec["env"]["PYTHONPATH"] == str(isolation.REPO_ROOT)
    with tempfile.TemporaryDirectory() as td:
        p = workspace.write_claude_mcp_config(Path(td) / "mcp.json", spec)
        cfg = json.loads(p.read_text())
        assert list(cfg["mcpServers"]) == ["robot"] and cfg["mcpServers"]["robot"]["command"].endswith("python")
    ov = workspace.codex_mcp_overrides(spec)
    parsed = {}
    for o in ov:
        key, val = o.split("=", 1)
        parsed[key] = tomllib.loads(f"v = {val}")["v"]          # every value must be valid TOML
    assert parsed["mcp_servers.robot.default_tools_approval_mode"] == "approve"
    assert parsed["mcp_servers.robot.args"] == ["-m", "arc.harness.mcp_server"]
    assert parsed["mcp_servers.robot.env"]["ARC_FRAMES_DIR"] == str(WS / "frames")


def test_prompt_and_hints():
    p = workspace.build_prompt("Put the thing in the box.", "hint line", "")
    assert p.startswith("Task: Put the thing in the box.") and "hint line" in p
    assert p.rstrip().endswith(workspace.PROMPT_FINAL_LINE)
    assert "get_task_info" in workspace.build_prompt("")
    assert workspace.family_hints("nonexistent_family/x") == ""
    assert workspace.family_hints("cube_triple/task1_single_pnp")  # shipped hint file


def test_harness_template_is_task_agnostic():
    text = (workspace.TEMPLATE_DIR / "AGENTS.md").read_text()
    assert len(text.splitlines()) <= 160
    low = text.lower()
    for word in ("cube_triple", "tabletop", "task1", "task5", "apple", "bowl", "ghost", "ur5e", "panda", "franka"):
        assert word not in low, f"task/scene-specific word {word!r} in the shared harness"
    for must in ("get_task_info", "probe", "guarded", "finish", "notes.md", "frames", "yaw", "test lift"):
        assert must.lower() in low, must
    try:
        from arc.scenes.registry import list_tasks
        for name in list_tasks():
            assert name not in text and name.split("/", 1)[1] not in text
    except Exception:
        pass  # scene modules unavailable: the static word list above still applies


# ---------------------------------------------------------------------------------------------- commands
def test_claude_command_isolation_flags():
    mcp = Path("/r/runs/x/mcp.json")
    cmd = run_agent.build_claude_cmd("PROMPT", "sonnet", "low", mcp, binary="claude")
    assert cmd[:3] == ["claude", "-p", "PROMPT"]            # prompt before the variadic flags
    for f in ("--strict-mcp-config", f"--mcp-config={mcp}", "--disable-slash-commands", "--no-session-persistence",
              "--verbose"):
        assert f in cmd, f
    assert cmd[cmd.index("--model") + 1] == "sonnet" and cmd[cmd.index("--effort") + 1] == "low"
    assert cmd[cmd.index("--permission-mode") + 1] == "bypassPermissions"
    assert cmd[cmd.index("--output-format") + 1] == "stream-json"
    tools = [c for c in cmd if c.startswith("--tools=")][0]
    assert tools == "--tools=Read,Write,Edit,Glob,Grep" and "Bash" not in tools
    cmd_b = run_agent.build_claude_cmd("P", "opus", None, mcp, allow_bash=True, max_turns=50)
    assert "--effort" not in cmd_b and "Bash" in [c for c in cmd_b if c.startswith("--tools=")][0]
    assert cmd_b[cmd_b.index("--max-turns") + 1] == "50"
    ci = run_agent.build_claude_cmd("P", "fable", "low", mcp, interactive=True)
    assert ci[1] == "P" and "-p" not in ci and "--output-format" not in ci and "--strict-mcp-config" in ci


def test_claude_env_isolation():
    base = {"PATH": "/usr/bin", "HOME": "/home/u", "CLAUDECODE": "1", "CLAUDE_CODE_ENTRYPOINT": "cli",
            "CLAUDE_CONFIG_DIR": "/home/u/.claude", "CLAUDE_CODE_SSE_PORT": "123", "ANTHROPIC_MODEL": "x"}
    with tempfile.TemporaryDirectory() as td:
        env = isolation.claude_env("low", Path(td), base=base)
        assert env["CLAUDE_CONFIG_DIR"] == str(Path(td) / "claude_home")
        assert env["CLAUDE_CODE_EFFORT_LEVEL"] == "low"
        for k, v in isolation.CLAUDE_ENV_TOGGLES.items():
            assert env[k] == v
        assert "CLAUDECODE" not in env and "CLAUDE_CODE_ENTRYPOINT" not in env and "CLAUDE_CODE_SSE_PORT" not in env
        assert "CLAUDE_CODE_DISABLE_CLAUDE_MDS" not in env          # would remove the harness file
        assert env["PATH"] == "/usr/bin" and "CLAUDE_CODE_OAUTH_TOKEN" not in env
        (Path(td) / "claude_oauth_token").write_text("tok123\n")
        assert isolation.claude_env("low", Path(td), base=base)["CLAUDE_CODE_OAUTH_TOKEN"] == "tok123"
        cenv = isolation.codex_env(Path(td), base=base)
        assert cenv["CODEX_HOME"] == str(Path(td) / "codex_home") and "CLAUDECODE" not in cenv


def test_codex_command_isolation_flags():
    ws = Path("/w/ws1")
    ov = workspace.codex_mcp_overrides(workspace.mcp_server_spec("http://127.0.0.1:8765", ws))
    cmd = run_agent.build_codex_cmd("PROMPT", "gpt-6-luna", "low", ws, ov, last_message=Path("/r/last.txt"),
                                    binary="/usr/lib/chatgpt/resources/codex")
    assert cmd[:2] == ["/usr/lib/chatgpt/resources/codex", "exec"] and cmd[-1] == "PROMPT"
    assert cmd[cmd.index("-m") + 1] == "gpt-6-luna"
    cs = [cmd[i + 1] for i, c in enumerate(cmd) if c == "-c"]
    assert 'model_reasoning_effort="low"' in cs
    assert 'mcp_servers.robot.default_tools_approval_mode="approve"' in cs
    assert any(c.startswith("mcp_servers.robot.command=") for c in cs)
    for f in ("--json", "--skip-git-repo-check", "--ephemeral", "--dangerously-bypass-approvals-and-sandbox"):
        assert f in cmd, f
    assert cmd[cmd.index("-C") + 1] == str(ws) and cmd[cmd.index("-o") + 1] == "/r/last.txt"
    ci = run_agent.build_codex_cmd("PROMPT", "m", "low", ws, ov, interactive=True, binary="codex")
    assert "exec" not in ci and "--json" not in ci and ci[-1] == "PROMPT" and "-C" in ci


def test_server_cmd_and_run_id():
    cfg = run_agent.RunConfig(client="claude", model="sonnet", task="cube_triple/task1_single_pnp", viewer=False,
                              port=9001, profile="strict")
    cmd = run_agent.build_server_cmd(cfg, 3, Path("/r/x"), python="py")
    assert cmd[:3] == ["py", "-m", "arc.server"] and "--no-viewer" in cmd
    assert cmd[cmd.index("--seed") + 1] == "3" and cmd[cmd.index("--port") + 1] == "9001"
    assert cmd[cmd.index("--profile") + 1] == "strict" and cmd[cmd.index("--run-dir") + 1] == "/r/x"
    import datetime as dt
    rid = run_agent.make_run_id("claude", "sonnet", "low", "cube_triple/task1_single_pnp", 2,
                                dt.datetime(2026, 12, 15, 18, 0, 1))
    assert rid == "20261215_180001_claude-sonnet-low_cube_triple-task1_single_pnp_s2"
    assert run_agent.default_timeout_s("default") == 2400 + 300
    assert run_agent.episode_over({"episode": {"end_reason": "success"}})
    assert not run_agent.episode_over({"episode": {"end_reason": None, "ended_at": None}})


def test_seed_trust():
    with tempfile.TemporaryDirectory() as td:
        h = isolation.claude_home(Path(td))
        h.mkdir(parents=True)
        (h / ".claude.json").write_text(json.dumps({"projects": {"/old": {"hasTrustDialogAccepted": True}}, "x": 1}))
        isolation.seed_claude_trust(Path(td) / "ws", Path(td))
        d = json.loads((h / ".claude.json").read_text())
        assert d["x"] == 1 and d["hasCompletedOnboarding"] is True and "/old" in d["projects"]
        assert d["projects"][str((Path(td) / "ws").resolve())]["hasTrustDialogAccepted"] is True
        assert json.loads((h / "settings.json").read_text())["skipDangerousModePermissionPrompt"] is True
        ch = isolation.codex_home(Path(td))
        ch.mkdir(parents=True)
        (ch / "config.toml").write_text('approval_policy = "never"\n')
        isolation.seed_codex_trust(Path(td) / "ws", Path(td))
        isolation.seed_codex_trust(Path(td) / "ws", Path(td))        # idempotent
        conf = tomllib.loads((ch / "config.toml").read_text())
        assert conf["projects"][str((Path(td) / "ws").resolve())]["trust_level"] == "trusted"


# ---------------------------------------------------------------------------------------------- report
def _row(**kw):
    base = {"run_id": "r", "client": "claude", "model": "sonnet", "effort": "low", "task": "t/a", "seed": 0,
            "success": False, "n_actions": 10, "n_grasp_attempts": 1, "n_finish_attempts": 1, "cost_usd": 1.0,
            "total_tokens": 1000, "integrity_ok": True, "interactive": False}
    base.update(kw)
    return {k: ("" if v is None else v) for k, v in base.items()}


def test_report_aggregation_and_csv_schema_change():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "results.csv"
        report.append_csv(p, _row(success=True, time_to_success_s=100, n_actions=20))
        report.append_csv(p, _row(success=True, time_to_success_s=300, n_actions=30, cost_usd=3.0, total_tokens=3000))
        report.append_csv(p, _row(success=False, n_actions=40, cost_usd="", integrity_ok=False))
        report.append_csv(p, _row(model="opus", success=True, time_to_success_s=50, n_actions=5))
        report.append_csv(p, dict(_row(model="opus", task="t/b"), brand_new_column="z"))   # header grows
        rows = report.load_rows(p)
        assert len(rows) == 5 and "brand_new_column" in rows[0]
        with p.open() as f:
            header = next(csv.reader(f))
        assert header[:len(report.CSV_COLUMNS)] == report.CSV_COLUMNS
        groups = {(g["model"], g["task"]): g for g in report.aggregate(rows)}
        g = groups[("sonnet", "t/a")]
        assert g["trials"] == 3 and g["successes"] == 2 and abs(g["success_rate"] - 2 / 3) < 1e-9
        assert g["median_tts_s"] == 200 and g["mean_actions"] == 30
        assert g["mean_cost_usd"] == 2.0 and g["mean_total_tokens"] == (1000 + 3000 + 1000) / 3
        assert g["integrity_issues"] == 1
        assert groups[("opus", "t/a")]["median_tts_s"] == 50 and groups[("opus", "t/b")]["successes"] == 0
        clean = {(g["model"], g["task"]): g for g in report.aggregate(rows, only_clean=True)}
        assert clean[("sonnet", "t/a")]["trials"] == 2
        table = report.report(p)
        assert "2/3 (67%)" in table and "$2.00" in table and "median TTS s" in table


def test_result_to_row():
    res = {"run_id": "x", "client": "codex", "model": "m", "success": True, "n_tool_calls": {"observe": 3, "move_to": 2},
           "usage": {"total_tokens": 10, "cost_usd": None, "num_turns": 2},
           "integrity": {"ok": False, "flags": {"b": 1, "a": 2}}}
    row = report.result_to_row(res)
    assert row["n_server_tool_calls"] == 5 and row["total_tokens"] == 10 and row["cost_usd"] == ""
    assert row["integrity_flags"] == "a:2;b:1" and row["integrity_ok"] is False and set(row) == set(report.CSV_COLUMNS)


# ---------------------------------------------------------------------------------------------- orchestration
FAKE_SERVER = textwrap.dedent('''
    import json, sys, threading, time, os
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    port = int(sys.argv[1]); run_dir = sys.argv[2]
    os.makedirs(run_dir, exist_ok=True)
    open(os.path.join(run_dir, "admin_token"), "w").write("tok")
    ep = {"task": "t", "seed": 0, "profile": "default", "episode_id": "e1", "started_at": "2026-12-15T10:00:00+00:00",
          "first_call_at": None, "ended_at": None, "end_reason": None, "success": False, "time_to_success_s": None,
          "first_judge_success_s": None, "n_tool_calls": {}, "n_actions": 0, "n_rejected": 0, "n_grasp_attempts": 0,
          "n_finish_attempts": 0, "n_guarded_stops": 0, "judge_final": None}
    def save():
        json.dump(ep, open(os.path.join(run_dir, "episode.json"), "w"))
    save()
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def _send(self, obj):
            b = json.dumps(obj).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        def do_GET(self):
            if self.path == "/health": return self._send({"ok": True, "task": "t", "episode_id": "e1"})
            if self.path == "/admin/status":
                assert self.headers.get("X-ARC-Admin") == "tok"
                return self._send({"ok": True, "episode": ep})
            self._send({"ok": False})
        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0); self.rfile.read(n)
            if self.path.startswith("/tool/"):
                tool = self.path.split("/")[-1]
                ep["n_tool_calls"][tool] = ep["n_tool_calls"].get(tool, 0) + 1
                ep["first_call_at"] = ep["first_call_at"] or "2026-12-15T10:00:05+00:00"
                if tool == "finish":
                    ep.update(success=True, end_reason="success", ended_at="2026-12-15T10:01:05+00:00",
                              time_to_success_s=60.0, n_finish_attempts=1)
                save(); return self._send({"ok": True, "text": "Judge: SUCCESS. Episode over."})
            if self.path == "/admin/shutdown":
                if ep["end_reason"] is None:
                    ep.update(end_reason="admin_shutdown", ended_at="2026-12-15T10:02:00+00:00")
                save(); self._send({"ok": True})
                threading.Thread(target=lambda: (time.sleep(0.2), os._exit(0))).start(); return
            self._send({"ok": False})
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
''')

FAKE_AGENT = textwrap.dedent('''
    import json, os, sys, time, urllib.request
    url, mode = sys.argv[1], sys.argv[2]
    def ev(o): print(json.dumps(o), flush=True)
    ev({"type": "system", "subtype": "init", "cwd": os.getcwd(), "mcp_servers": [{"name": "robot", "status": "connected"}]})
    assert os.path.isfile("CLAUDE.md") and os.path.isfile("AGENTS.md")
    if mode != "nofinish":
        req = urllib.request.Request(url + "/tool/finish", data=b"{}", method="POST")
        urllib.request.urlopen(req).read()
    ev({"type": "assistant", "message": {"id": "m1", "usage": {"input_tokens": 5, "output_tokens": 2},
        "content": [{"type": "tool_use", "id": "t1", "name": "mcp__robot__finish",
                     "input": {"status": "success", "note": "done"}}]}})
    open("notes.md", "w").write("agent notes\\n")
    if mode == "hang":
        time.sleep(60)
    ev({"type": "result", "subtype": "success", "num_turns": 1, "total_cost_usd": 0.01,
        "usage": {"input_tokens": 5, "output_tokens": 2}})
''')


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _orchestrate(mode: str, td: Path) -> dict:
    (td / "fake_server.py").write_text(FAKE_SERVER)
    (td / "fake_agent.py").write_text(FAKE_AGENT)
    port = _free_port()
    cfg = run_agent.RunConfig(client="claude", model="fake", task="cube_triple/task1_single_pnp", port=port,
                              runs_dir=td / "runs", workspaces_root=td / "ws", grace_s=1.0, poll_s=0.2, quiet=True,
                              timeout_s=30, health_timeout_s=20)
    return run_agent.run_one(
        cfg, 0, _server_cmd=lambda rd: [sys.executable, str(td / "fake_server.py"), str(port), str(rd)],
        _agent_cmd=[sys.executable, str(td / "fake_agent.py"), f"http://127.0.0.1:{port}", mode])


def test_runner_end_to_end_with_fakes():
    with tempfile.TemporaryDirectory() as tds:
        td = Path(tds)
        r = _orchestrate("normal", td)
        assert r["success"] is True and r["end_reason"] == "success", r
        assert r["runner_stop_reason"] == "agent_exited" and r["agent_exit_code"] == 0
        assert r["usage"]["cost_usd"] == 0.01 and r["agent_tool_calls"] == {"robot.finish": 1}
        assert r["integrity"]["ok"] is True, r["integrity"]
        rd = Path(r["run_dir"])
        for f in ("result.json", "prompt.txt", "agent_cmd.json", "mcp.json", "agent_events.jsonl", "server.log",
                  "workspace_notes.md"):
            assert (rd / f).is_file(), f
        assert json.loads((rd / "result.json").read_text())["run_id"] == r["run_id"]
        rows = report.load_rows(td / "runs" / "results.csv")
        assert len(rows) == 1 and rows[0]["success"] == "True" and rows[0]["time_to_success_s"] == "60.0"
        assert r["episode_time_s"] == 60.0

        r2 = _orchestrate("hang", td)                     # agent keeps running after the episode ended
        assert r2["runner_stop_reason"] == "stopped_after_episode_end" and r2["success"] is True
        assert r2["usage"]["source"] == "assistant_events"  # no result line: usage from assistant events

        r3 = _orchestrate("nofinish", td)                 # agent quits without finishing
        assert r3["success"] is False and r3["end_reason"] == "admin_shutdown"
        assert len(report.load_rows(td / "runs" / "results.csv")) == 3


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc()
            print(f"FAIL {name}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
