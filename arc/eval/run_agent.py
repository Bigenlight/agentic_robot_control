"""Benchmark runner: sim server + isolated agent (Claude Code or Codex CLI) + monitoring + result files.

    python -m arc.eval run --client claude --model sonnet --effort low --task cube_triple/task1_single_pnp

Per trial: start `python -m arc.server` (viewer on by default) -> wait GET /health -> fresh workspace outside the
repo -> launch the agent with the isolation recipe (docs/research/agent_cli_isolation.md) -> poll
GET /admin/status -> stop the agent shortly after the episode ends (SIGINT, then SIGTERM/SIGKILL) or on timeout ->
write <run_dir>/result.json, append runs/results.csv -> shut the server down.
"""
from __future__ import annotations

import copy
import datetime as _dt
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

from arc.eval import isolation, parse_logs, workspace as wsmod
from arc.eval.isolation import REPO_ROOT
from arc.eval.report import append_csv, result_to_row

PROFILES_DIR = REPO_ROOT / "harness" / "profiles"
DEFAULT_RUNS_DIR = REPO_ROOT / "runs"
CLAUDE_TOOLS = ["Read", "Write", "Edit", "Glob", "Grep"]


@dataclass
class RunConfig:
    client: str
    model: str
    task: str
    effort: str | None = "low"
    seed: int = 0
    profile: str = "default"
    trials: int = 1
    viewer: bool = True
    realtime: bool = True
    interactive: bool = False
    timeout_s: float | None = None        # None -> profile episode.max_wall_time_s + 300
    port: int = 8765
    allow_bash: bool = False
    keep_server: bool = False
    grace_s: float = 90.0                 # after the episode ends, let the agent exit on its own this long
    max_turns: int | None = None          # Claude only
    runs_dir: Path = DEFAULT_RUNS_DIR
    workspaces_root: Path | None = None
    bench_dir: Path | None = None
    health_timeout_s: float = 180.0
    poll_s: float = 1.0
    quiet: bool = False
    dry_run: bool = False
    extra_server_args: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------------------------- small utils
def _now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(s)).strip("-") or "x"


def make_run_id(client: str, model: str, effort: str | None, task: str, seed: int, when: _dt.datetime | None = None) -> str:
    ts = (when or _dt.datetime.now()).strftime("%Y%m%d_%H%M%S")
    return f"{ts}_{slug(client)}-{slug(model)}-{slug(effort or 'default')}_{slug(task.replace('/', '-'))}_s{seed}"


def _deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_profile(name_or_path: str) -> dict:
    import yaml
    base = yaml.safe_load((PROFILES_DIR / "default.yaml").read_text()) or {}
    if name_or_path in ("", "default"):
        return base
    p = Path(name_or_path)
    if p.suffix not in (".yaml", ".yml"):
        p = PROFILES_DIR / f"{name_or_path}.yaml"
    return _deep_merge(base, yaml.safe_load(p.read_text()) or {})


def default_timeout_s(profile: str) -> float:
    try:
        wall = float(load_profile(profile).get("episode", {}).get("max_wall_time_s", 2400))
    except Exception:
        wall = 2400.0
    return wall + 300.0


def harness_sha(task: str) -> str:
    h = hashlib.sha256((wsmod.TEMPLATE_DIR / "AGENTS.md").read_bytes())
    h.update(wsmod.family_hints(task).encode())
    return h.hexdigest()[:12]


def _log(cfg: RunConfig, msg: str) -> None:
    if not cfg.quiet:
        print(f"[arc.eval {time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------------------------- commands
def build_server_cmd(cfg: RunConfig, seed: int, run_dir: Path, python: str | None = None) -> list[str]:
    profile = cfg.profile
    if Path(profile).suffix in (".yaml", ".yml"):   # the server runs with cwd = run_dir: make paths absolute
        profile = str(Path(profile).expanduser().resolve())
    cmd = [python or str(REPO_ROOT / ".venv" / "bin" / "python"), "-m", "arc.server",
           "--task", cfg.task, "--seed", str(seed), "--profile", profile,
           "--port", str(cfg.port), "--run-dir", str(run_dir)]
    if not cfg.viewer:
        cmd.append("--no-viewer")
    if not cfg.realtime:
        cmd.append("--no-realtime")
    return cmd + list(cfg.extra_server_args)


def build_claude_cmd(prompt: str, model: str, effort: str | None, mcp_config: Path, *, allow_bash: bool = False,
                     interactive: bool = False, max_turns: int | None = None, binary: str = "claude") -> list[str]:
    tools = CLAUDE_TOOLS + (["Bash"] if allow_bash else [])
    # The prompt goes FIRST: --tools/--mcp-config are variadic and would swallow a trailing prompt.
    cmd = [binary] + (["-p", prompt] if not interactive else [prompt])
    cmd += ["--model", model]
    if effort:
        cmd += ["--effort", effort]
    cmd += ["--strict-mcp-config", f"--mcp-config={mcp_config}", f"--tools={','.join(tools)}",
            "--disable-slash-commands", "--permission-mode", "bypassPermissions"]
    if not interactive:
        cmd += ["--no-session-persistence", "--output-format", "stream-json", "--verbose"]
    if max_turns:
        cmd += ["--max-turns", str(int(max_turns))]
    return cmd


def build_codex_cmd(prompt: str, model: str, effort: str | None, workspace: Path, mcp_overrides: list[str], *,
                    interactive: bool = False, last_message: Path | None = None, binary: str = "codex") -> list[str]:
    cmd = [binary] + ([] if interactive else ["exec"]) + ["-m", model]
    if effort:
        cmd += ["-c", f'model_reasoning_effort="{effort}"']
    for o in mcp_overrides:
        cmd += ["-c", o]
    cmd += ["--dangerously-bypass-approvals-and-sandbox"]
    if not interactive:
        cmd += ["--skip-git-repo-check", "--ephemeral", "--json"]
        if last_message:
            cmd += ["-o", str(last_message)]
    cmd += ["-C", str(workspace), prompt]
    return cmd


# ---------------------------------------------------------------------------------------------- server
class SimServer:
    def __init__(self, cmd: list[str], run_dir: Path, port: int, env: dict | None = None):
        self.cmd, self.run_dir, self.port = cmd, Path(run_dir), port
        self.url = f"http://127.0.0.1:{port}"
        self.env = env
        self.proc: subprocess.Popen | None = None
        self.token: str | None = None
        self._log_f = None

    @staticmethod
    def port_free(port: int) -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", port))
                return True
            except OSError:
                return False

    def _req(self, method: str, path: str, body: dict | None = None, admin: bool = False, timeout: float = 5.0) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url + path, data=data, method=method)
        req.add_header("Content-Type", "application/json")
        if admin and self.token:
            req.add_header("X-ARC-Admin", self.token)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode() or "{}")

    def start(self, health_timeout_s: float = 180.0) -> dict:
        if not self.port_free(self.port):
            raise RuntimeError(f"port {self.port} is already in use (another sim server?). Use --port.")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._log_f = open(self.run_dir / "server.log", "ab")
        env = dict(os.environ if self.env is None else self.env)
        env["PYTHONPATH"] = os.pathsep.join(x for x in (str(REPO_ROOT), env.get("PYTHONPATH", "")) if x)
        # cwd = run_dir so MuJoCo's MUJOCO_LOG.TXT (warnings) lands next to the run, not in the repo root
        self.proc = subprocess.Popen(self.cmd, cwd=str(self.run_dir), env=env, stdin=subprocess.DEVNULL,
                                     stdout=self._log_f, stderr=subprocess.STDOUT, start_new_session=True)
        t0 = time.time()
        while time.time() - t0 < health_timeout_s:
            if self.proc.poll() is not None:
                raise RuntimeError(f"sim server exited with code {self.proc.returncode} before /health; "
                                   f"see {self.run_dir / 'server.log'}:\n{self.log_tail()}")
            try:
                h = self._req("GET", "/health", timeout=2.0)
                if h.get("ok"):
                    self._read_token()
                    return h
            except (urllib.error.URLError, ConnectionError, OSError, json.JSONDecodeError):
                pass
            time.sleep(0.5)
        self.stop()
        raise RuntimeError(f"sim server did not answer /health within {health_timeout_s:.0f} s; "
                           f"see {self.run_dir / 'server.log'}")

    def _read_token(self, wait_s: float = 10.0) -> None:
        p = self.run_dir / "admin_token"
        t0 = time.time()
        while time.time() - t0 < wait_s:
            if p.is_file() and p.read_text().strip():
                self.token = p.read_text().strip()
                return
            time.sleep(0.2)

    def log_tail(self, n: int = 25) -> str:
        try:
            return "\n".join((self.run_dir / "server.log").read_text(errors="replace").splitlines()[-n:])
        except OSError:
            return ""

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def status(self) -> dict | None:
        if not self.token:
            self._read_token(0.0)
        try:
            return self._req("GET", "/admin/status", admin=True, timeout=3.0)
        except (urllib.error.URLError, ConnectionError, OSError, json.JSONDecodeError, ValueError):
            return None

    def stop(self, timeout_s: float = 20.0) -> None:
        if self.proc is None:
            return
        if self.proc.poll() is None:
            try:
                if not self.token:
                    self._read_token(0.0)
                self._req("POST", "/admin/shutdown", body={}, admin=True, timeout=5.0)
            except Exception:
                pass
            try:
                self.proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                _signal_group(self.proc, signal.SIGTERM)
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    _signal_group(self.proc, signal.SIGKILL)
                    self.proc.wait(timeout=5)
        if self._log_f:
            self._log_f.close()
            self._log_f = None


def episode_over(status: dict | None) -> bool:
    if not isinstance(status, dict):
        return False
    for d in (status, status.get("episode") if isinstance(status.get("episode"), dict) else {}):
        if d.get("ended_at") or d.get("end_reason") or d.get("over") is True or d.get("episode_over") is True \
                or d.get("done") is True or d.get("ended") is True:
            return True
    return False


# ---------------------------------------------------------------------------------------------- agent process
def _signal_group(proc: subprocess.Popen, sig: int) -> None:
    try:
        os.killpg(os.getpgid(proc.pid), sig)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.send_signal(sig)
        except (ProcessLookupError, OSError):
            pass


def stop_agent(proc: subprocess.Popen, own_group: bool = True) -> int | None:
    """SIGINT, then SIGTERM, then SIGKILL (whole process group, so the MCP server child dies too)."""
    for sig, wait in ((signal.SIGINT, 10.0), (signal.SIGTERM, 5.0), (signal.SIGKILL, 5.0)):
        if proc.poll() is not None:
            break
        if own_group:
            _signal_group(proc, sig)
        else:
            proc.send_signal(sig)
        try:
            proc.wait(timeout=wait)
        except subprocess.TimeoutExpired:
            continue
    return proc.poll()


class _Tailer:
    """Prints the agent's robot tool calls (with their `note`) as they appear in the event log."""

    def __init__(self, path: Path, client: str, enabled: bool):
        self.path, self.client, self.enabled, self.pos, self.buf = Path(path), client, enabled, 0, ""
        self.seen: set = set()

    def poll(self, t0: float) -> None:
        if not self.enabled or not self.path.is_file():
            return
        with self.path.open("r", errors="replace") as f:
            f.seek(self.pos)
            chunk = f.read()
            self.pos = f.tell()
        self.buf += chunk
        *lines, self.buf = self.buf.split("\n")
        for ln in lines:
            for name, args in self._calls(ln):
                note = str(args.get("note", ""))[:140]
                rest = {k: v for k, v in args.items() if k != "note"}
                print(f"  [{time.time() - t0:7.1f}s] {name} {json.dumps(rest)[:120]}" + (f"  # {note}" if note else ""),
                      file=sys.stderr, flush=True)

    def _calls(self, ln: str):
        try:
            ev = json.loads(ln)
        except json.JSONDecodeError:
            return []
        out = []
        if self.client == "claude" and ev.get("type") == "assistant":
            for b in (ev.get("message") or {}).get("content") or []:
                if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("id") not in self.seen:
                    self.seen.add(b.get("id"))
                    rt = parse_logs.robot_tool_of(b.get("name", ""))
                    out.append((rt or b.get("name"), b.get("input") or {}))
        elif self.client == "codex" and ev.get("type") == "item.started":
            it = ev.get("item") or {}
            ity = it.get("type") or it.get("item_type")
            if ity == "mcp_tool_call":
                a = it.get("arguments")
                out.append((it.get("tool"), a if isinstance(a, dict) else {}))
            elif ity == "command_execution":
                out.append(("shell", {"command": it.get("command")}))
        return out


# ---------------------------------------------------------------------------------------------- one trial
def _read_json(p: Path) -> dict:
    try:
        return json.loads(Path(p).read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def _to_epoch(v) -> float | None:
    if v is None or v == "":
        return None
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return _dt.datetime.fromisoformat(str(v).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def run_one(cfg: RunConfig, seed: int, *, _server_cmd=None, _agent_cmd: list[str] | None = None,
            _keep_this_server: bool | None = None) -> dict:
    """Run one episode. Test hooks: `_server_cmd(run_dir) -> argv` and `_agent_cmd` replace the real commands
    (and skip the bench-home checks)."""
    if cfg.client not in ("claude", "codex"):
        raise ValueError("--client must be claude or codex")
    run_id = make_run_id(cfg.client, cfg.model, cfg.effort, cfg.task, seed)
    run_dir = Path(cfg.runs_dir) / run_id
    timeout_s = cfg.timeout_s or default_timeout_s(cfg.profile)
    hints = wsmod.family_hints(cfg.task)
    try:
        instruction, finish_hint = wsmod.task_instruction(cfg.task)
    except Exception as e:  # scene module missing/broken: the agent reads it via get_task_info instead
        _log(cfg, f"warning: could not read the task instruction from the registry ({e}); prompt will point to get_task_info")
        instruction, finish_hint = "", ""
    prompt = wsmod.build_prompt(instruction, hints, finish_hint)

    if cfg.dry_run:
        ws = Path(cfg.workspaces_root or wsmod.DEFAULT_WORKSPACES_ROOT) / run_id
        spec = wsmod.mcp_server_spec(f"http://127.0.0.1:{cfg.port}", ws)
        agent_cmd = (build_claude_cmd(prompt, cfg.model, cfg.effort, run_dir / "mcp.json", allow_bash=cfg.allow_bash,
                                      interactive=cfg.interactive, max_turns=cfg.max_turns)
                     if cfg.client == "claude" else
                     build_codex_cmd(prompt, cfg.model, cfg.effort, ws, wsmod.codex_mcp_overrides(spec),
                                     interactive=cfg.interactive, last_message=run_dir / "last_message.txt"))
        out = {"run_id": run_id, "run_dir": str(run_dir), "workspace": str(ws), "prompt": prompt,
               "server_cmd": build_server_cmd(cfg, seed, run_dir), "agent_cmd": agent_cmd, "mcp_server": spec,
               "timeout_s": timeout_s}
        print(json.dumps(out, indent=2))
        return out

    # --- prerequisites
    if _agent_cmd is None:
        if cfg.client == "claude":
            isolation.check_claude_home(cfg.bench_dir)
            binary = isolation.claude_bin()
        else:
            isolation.check_codex_home(cfg.bench_dir)
            binary = isolation.codex_bin()
    else:
        binary = _agent_cmd[0]

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "prompt.txt").write_text(prompt + "\n")
    server_env = dict(os.environ)
    if not cfg.viewer:
        server_env.setdefault("MUJOCO_GL", "egl")
    server_cmd = _server_cmd(run_dir) if _server_cmd else build_server_cmd(cfg, seed, run_dir)
    server = SimServer(server_cmd, run_dir, cfg.port, env=server_env)
    keep = cfg.keep_server if _keep_this_server is None else _keep_this_server
    result: dict = {}
    proc = None
    try:
        _log(cfg, f"run {run_id}: starting sim server on port {cfg.port} ({'viewer' if cfg.viewer else 'headless'})")
        health = server.start(cfg.health_timeout_s)
        ws = wsmod.create_workspace(run_id, cfg.workspaces_root)
        spec = wsmod.mcp_server_spec(server.url, ws)
        if cfg.client == "claude":
            mcp_path = wsmod.write_claude_mcp_config(run_dir / "mcp.json", spec)
            if _agent_cmd is None:
                isolation.seed_claude_trust(ws, cfg.bench_dir)
            env = isolation.claude_env(cfg.effort, cfg.bench_dir)
            cmd = _agent_cmd or build_claude_cmd(prompt, cfg.model, cfg.effort, mcp_path, allow_bash=cfg.allow_bash,
                                                 interactive=cfg.interactive, max_turns=cfg.max_turns, binary=binary)
        else:
            if cfg.interactive and _agent_cmd is None:
                isolation.seed_codex_trust(ws, cfg.bench_dir)
            env = isolation.codex_env(cfg.bench_dir)
            cmd = _agent_cmd or build_codex_cmd(prompt, cfg.model, cfg.effort, ws, wsmod.codex_mcp_overrides(spec),
                                                interactive=cfg.interactive,
                                                last_message=run_dir / "last_message.txt", binary=binary)
        (run_dir / "agent_cmd.json").write_text(json.dumps(
            {"cmd": [("<prompt>" if c == prompt else c) for c in cmd], "cwd": str(ws),
             "env_set": {k: ("<secret>" if "TOKEN" in k else env[k]) for k in sorted(env)
                         if k.startswith(("CLAUDE", "CODEX", "ARC_"))}}, indent=2))

        events_path = run_dir / "agent_events.jsonl"
        stop_reason, episode_end_t = None, None
        t0 = time.time()
        started_at = _now_iso()
        _log(cfg, f"workspace {ws}\n  run_dir {run_dir}\n  launching {cfg.client} ({cfg.model}, effort={cfg.effort}) "
                  f"{'INTERACTIVE' if cfg.interactive else 'headless'}; timeout {timeout_s:.0f} s")
        if cfg.interactive:
            print(f"\n=== ARC interactive run {run_id}\n    task {cfg.task} seed {seed}; viewer shows the robot."
                  f"\n    Exit the TUI (Ctrl-C twice / Ctrl-D / /exit) after the episode ends to record results.\n",
                  file=sys.stderr, flush=True)
            proc = subprocess.Popen(cmd, cwd=str(ws), env=env)
            old_int = signal.signal(signal.SIGINT, signal.SIG_IGN)
        else:
            out_f = open(events_path, "wb")
            err_f = open(run_dir / "agent_stderr.txt", "wb")
            proc = subprocess.Popen(cmd, cwd=str(ws), env=env, stdin=subprocess.DEVNULL, stdout=out_f, stderr=err_f,
                                    start_new_session=True)
            old_int = None
        tail = _Tailer(events_path, cfg.client, enabled=not cfg.interactive and not cfg.quiet)
        last_poll, last_status = 0.0, None
        try:
            while True:
                if proc.poll() is not None:
                    stop_reason = stop_reason or "agent_exited"
                    break
                now = time.time()
                tail.poll(t0)
                if not server.alive():
                    stop_reason = "server_died"
                    _log(cfg, "sim server died; stopping the agent\n" + server.log_tail())
                    stop_agent(proc, own_group=not cfg.interactive)
                    break
                if now - last_poll >= cfg.poll_s:
                    last_poll = now
                    st = server.status()
                    if st is not None:
                        last_status = st
                    if episode_end_t is None and episode_over(st):
                        episode_end_t = now
                        if not cfg.interactive:  # never print over the agent's TUI
                            _log(cfg, f"episode over after {now - t0:.0f} s wall ({_short_status(st)}); "
                                      f"agent gets {cfg.grace_s:.0f} s to exit")
                if episode_end_t is not None and not cfg.interactive and now - episode_end_t > cfg.grace_s:
                    stop_reason = "stopped_after_episode_end"
                    stop_agent(proc)
                    break
                if now - t0 > timeout_s:
                    stop_reason = "timeout"
                    _log(cfg, f"timeout after {timeout_s:.0f} s: stopping the agent")
                    stop_agent(proc, own_group=not cfg.interactive)
                    break
                time.sleep(0.25)
        except KeyboardInterrupt:
            stop_reason = "interrupted"
            stop_agent(proc, own_group=not cfg.interactive)
            raise
        finally:
            t_end = time.time()
            if old_int is not None:
                signal.signal(signal.SIGINT, old_int)
            if not cfg.interactive:
                out_f.close()
                err_f.close()
                tail.poll(t0)
            if proc.poll() is None:
                stop_agent(proc, own_group=not cfg.interactive)
            agent_rc = proc.returncode
            # Shut down (or keep) the server, then build result.json from the final episode.json.
            if not keep:
                server.stop()
            result = _finalize(cfg, seed, run_id, run_dir, ws, prompt, cmd, events_path, t0, t_end, started_at,
                               episode_end_t, stop_reason, agent_rc, health, last_status)
            _log(cfg, f"result: success={result.get('success')} end_reason={result.get('end_reason')} "
                      f"actions={result.get('n_actions')} wall={result.get('wall_time_s')} s "
                      f"cost={result.get('usage', {}).get('cost_usd')} integrity_ok={result.get('integrity', {}).get('ok')}"
                      f"\n  -> {run_dir / 'result.json'}")
            if keep:
                _log(cfg, f"server kept running at {server.url} (admin token in {run_dir / 'admin_token'})")
    finally:
        if proc is None and not keep:
            server.stop()
    return result


def _short_status(st: dict | None) -> str:
    if not isinstance(st, dict):
        return "?"
    d = st.get("episode") if isinstance(st.get("episode"), dict) else st
    return f"end_reason={d.get('end_reason')} success={d.get('success')}"


def _finalize(cfg: RunConfig, seed: int, run_id: str, run_dir: Path, ws: Path, prompt: str, cmd: list[str],
              events_path: Path, t0: float, t_end: float, started_at: str, episode_end_t: float | None,
              stop_reason: str | None, agent_rc: int | None, health: dict, last_status: dict | None) -> dict:
    episode = _read_json(run_dir / "episode.json")
    if not episode and isinstance(last_status, dict):
        episode = dict(last_status.get("episode") if isinstance(last_status.get("episode"), dict) else last_status)
        episode["_source"] = "admin_status"
    # agent log
    if cfg.client == "claude":
        log_path = events_path
        if cfg.interactive:
            log_path = parse_logs.find_claude_transcript(isolation.claude_home(cfg.bench_dir), ws, t0) or events_path
        parsed = parse_logs.parse_claude_stream(log_path, ws, allow_bash=cfg.allow_bash)
    else:
        log_path = events_path
        if cfg.interactive:
            rollout = parse_logs.find_codex_rollout(isolation.codex_home(cfg.bench_dir), ws, t0)
            parsed = parse_logs.parse_codex_rollout(rollout, ws) if rollout else parse_logs.parse_codex_jsonl([], ws)
            log_path = rollout or events_path
        else:
            parsed = parse_logs.parse_codex_jsonl(events_path, ws)
    # keep the agent's notes with the run (useful for harness tuning)
    try:
        notes = (ws / "notes.md").read_text()
        if notes.strip():
            (run_dir / "workspace_notes.md").write_text(notes)
    except OSError:
        pass
    ep_time = None
    a, b = _to_epoch(episode.get("first_call_at")), _to_epoch(episode.get("ended_at"))
    if a is not None and b is not None:
        ep_time = round(b - a, 2)
    result = dict(episode)
    result.update({
        "run_id": run_id, "run_dir": str(run_dir), "workspace": str(ws),
        "client": cfg.client, "model": cfg.model, "model_resolved": parsed.get("model_resolved"),
        "effort": cfg.effort, "task": cfg.task, "seed": seed, "profile": cfg.profile,
        "interactive": cfg.interactive, "allow_bash": cfg.allow_bash, "viewer": cfg.viewer,
        "harness_sha": harness_sha(cfg.task), "prompt": prompt,
        "agent_cmd": [("<prompt>" if c == prompt else c) for c in cmd],
        "agent_started_at": started_at, "agent_ended_at": _now_iso(),
        "wall_time_s": round(t_end - t0, 2),
        "episode_time_s": ep_time,
        "episode_end_detected_s": round(episode_end_t - t0, 2) if episode_end_t else None,
        "agent_exit_lag_s": round(t_end - episode_end_t, 2) if episode_end_t else None,
        "runner_stop_reason": stop_reason, "agent_exit_code": agent_rc,
        "agent_log": str(log_path) if log_path else None,
        "usage": parsed.get("usage"), "model_usage": parsed.get("model_usage"),
        "agent_tool_calls": parsed.get("tool_calls"), "n_agent_tool_calls": parsed.get("n_tool_calls"),
        "n_robot_tool_calls": parsed.get("n_robot_tool_calls"), "n_other_tool_calls": parsed.get("n_other_tool_calls"),
        "n_tool_errors": parsed.get("n_tool_errors"), "agent_final_message": parsed.get("final_message"),
        "agent_errors": parsed.get("errors"), "init_audit": parsed.get("init_audit"),
        "integrity": parsed.get("integrity"), "server_health": health,
        "result_written_at": _now_iso(),
    })
    if "success" not in result:
        result["success"] = False
    (run_dir / "result.json").write_text(json.dumps(result, indent=2, default=str))
    append_csv(Path(cfg.runs_dir) / "results.csv", result_to_row(result))
    return result


# ---------------------------------------------------------------------------------------------- trials
def run(cfg: RunConfig) -> list[dict]:
    results = []
    for i in range(max(1, cfg.trials)):
        seed = cfg.seed + i
        last = i == max(1, cfg.trials) - 1
        if cfg.trials > 1:
            _log(cfg, f"=== trial {i + 1}/{cfg.trials} (seed {seed})")
        results.append(run_one(cfg, seed, _keep_this_server=cfg.keep_server and last))
        if cfg.dry_run:
            continue
        if not last:
            time.sleep(2.0)  # let the port / viewer window go away
    if len(results) > 1 and not cfg.dry_run:
        ok = sum(1 for r in results if r.get("success") is True)
        _log(cfg, f"{ok}/{len(results)} successful trials")
    return results


def config_to_dict(cfg: RunConfig) -> dict:
    d = asdict(cfg)
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in d.items()}
