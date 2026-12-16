"""Benchmark runner: sim server + isolated agent (Claude Code or Codex CLI) + monitoring + result files.

    python -m arc.eval run --client claude --model sonnet --effort low --task cube_triple/task1_single_pnp

Per trial: fresh workspace outside the repo (opaque random name) -> [Codex: model catalog + prompt preflight] ->
start `python -m arc.server` (viewer on by default; admin token generated here, handed over through a 0600 file
named by ARC_ADMIN_TOKEN_FILE which the server reads and deletes at startup) ->
wait GET /health -> launch the agent with the isolation recipe (docs/research/agent_cli_isolation.md, isolation.py)
-> poll GET /admin/status -> stop the agent shortly after the episode ends (SIGINT, then SIGTERM/SIGKILL) or on
timeout -> strip base64 images from the agent log -> write <run_dir>/result.json, append runs/results.csv -> shut
the server down.

Process hygiene: SIGTERM/SIGHUP are handled like Ctrl-C (partial result written, exit code 130); the server and the
agent get PR_SET_PDEATHSIG so they die if the runner is killed.
"""
from __future__ import annotations

import copy
import datetime as _dt
import hashlib
import json
import os
import re
import secrets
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
# Files whose text reaches the agent (tool descriptions, replies, get_task_info, CLI help): part of harness_sha.
HARNESS_SOURCE_FILES = ["arc/harness/client.py", "arc/harness/mcp_server.py", "arc/harness/cli.py",
                        "arc/server/tools.py", "arc/control/motion.py", "arc/perception/camera.py"]
INVALID_STOP_REASONS = ("server_died", "interrupted")
# Server-side end reasons: once one of these is recorded the judged outcome stands, whatever the agent does next.
EPISODE_END_REASONS = ("success", "give_up", "finish_claimed", "max_actions", "finish_attempts_exhausted",
                       "max_wall_time")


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
    allow_bash: bool = False              # Claude: add the Bash tool (parity runs with Codex' shell)
    codex_sandbox: str = "bypass"         # Codex: "bypass" | "workspace-write" (see isolation.CODEX_SANDBOX_MODES)
    allow_unknown_model: bool = False     # Codex: run even if the slug is not in this login's model catalog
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
    record: bool = False                 # server records <run_dir>/video.mp4 (true time, for people)


class RunnerInterrupted(KeyboardInterrupt):
    """SIGTERM / SIGHUP turned into the same path as Ctrl-C (partial result written, exit code 130)."""

    def __init__(self, signum: int):
        super().__init__(f"signal {signum}")
        self.signum = signum


def install_signal_handlers() -> dict:
    """Make SIGTERM and SIGHUP behave like Ctrl-C. The first signal raises RunnerInterrupted; repeats are ignored
    so that the cleanup (stop agent, stop server, write result) can finish. Returns the previous handlers."""
    state = {"fired": False}

    def _handler(signum, _frame):
        if state["fired"]:
            return
        state["fired"] = True
        raise RunnerInterrupted(signum)

    old = {}
    for s in (signal.SIGTERM, signal.SIGHUP):
        try:
            old[s] = signal.signal(s, _handler)
        except (ValueError, OSError):   # not the main thread / unsupported platform
            pass
    return old


def restore_signal_handlers(old: dict) -> None:
    for s, h in old.items():
        try:
            signal.signal(s, h)
        except (ValueError, OSError, TypeError):
            pass


def _die_with_parent_preexec():
    """preexec_fn: PR_SET_PDEATHSIG(SIGTERM) so a child dies with the runner (Linux; no-op elsewhere). Also resets
    SIGINT to the default action: when the runner is a background job of a script (bench_*.sh), SIGINT is ignored
    and that would be inherited, so stop_agent's SIGINT would be ignored by the agent."""
    parent = os.getpid()

    def _fn():
        try:
            signal.signal(signal.SIGINT, signal.SIG_DFL)
        except Exception:
            pass
        try:
            import ctypes
            libc = ctypes.CDLL(None, use_errno=True)
            libc.prctl(1, int(signal.SIGTERM), 0, 0, 0)   # 1 = PR_SET_PDEATHSIG
            if os.getppid() != parent:                     # parent already gone before prctl took effect
                os.kill(os.getpid(), signal.SIGTERM)
        except Exception:
            pass
    return _fn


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


def capabilities_of(client: str, allow_bash: bool = False) -> str:
    """What the agent can do besides the robot tools: "files" (Claude default: Read/Write/Edit/Glob/Grep) or
    "files+shell" (Claude --allow-bash; Codex always has its shell, apply_patch and view_image)."""
    if client == "codex":
        return "files+shell"
    return "files+shell" if allow_bash else "files"


def sandbox_of(client: str, codex_sandbox: str = "bypass") -> str:
    """OS sandbox around the agent's own commands: Claude runs with bypassPermissions and no sandbox."""
    if client == "codex" and codex_sandbox == "workspace-write":
        return "workspace-write"
    return "none"


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _scene_text(task: str) -> str:
    """Agent-visible scene text (instruction, done hint, robot and camera descriptions, bounds) as canonical JSON.
    Falls back to the scene module source if the task cannot be instantiated."""
    try:
        from arc.scenes.registry import make_task
        t = make_task(task)
        r = t.robot()
        cams = [{"label": c.label, "description": getattr(c, "description", "")} for c in t.cameras()]
        return json.dumps({"instruction": t.instruction, "max_finish_hint": getattr(t, "max_finish_hint", ""),
                           "robot": [getattr(r, "name", ""), getattr(r, "description", "")], "cameras": cams,
                           "bounds": t.workspace_bounds(), "table_height": t.table_height(),
                           **({"tilt": True} if t.allow_tilt else {})},
                          sort_keys=True, default=str)
    except Exception as e:  # noqa: BLE001
        p = REPO_ROOT / "arc" / "scenes" / f"{wsmod.task_family(task)}.py"
        return f"<scene unavailable: {type(e).__name__}>" + (p.read_text() if p.is_file() else "")


def harness_parts(task: str, profile: str = "default", prompt: str | None = None) -> dict:
    """Short hashes of every agent-visible component: shared harness file, family hints, prompt, tool docs /
    MCP schema / CLI help / server replies (source files), scene text, resolved profile."""
    parts = {
        "template": _sha((wsmod.TEMPLATE_DIR / "AGENTS.md").read_bytes()),
        "hints": _sha(wsmod.family_hints(task).encode()),
        "scene": _sha(_scene_text(task).encode()),
    }
    if prompt is not None:
        parts["prompt"] = _sha(prompt.encode())
    for rel in HARNESS_SOURCE_FILES:
        p = REPO_ROOT / rel
        parts[rel] = _sha(p.read_bytes() if p.is_file() else b"<missing>")
    try:
        prof = json.dumps(load_profile(profile), sort_keys=True, default=str)
    except Exception as e:  # noqa: BLE001
        prof = f"<profile {profile!r} unreadable: {e}>"
    parts["profile"] = _sha(prof.encode())
    return {k: v[:12] for k, v in parts.items()}


def harness_sha(task: str, profile: str = "default", prompt: str | None = None) -> str:
    parts = harness_parts(task, profile, prompt)
    return _sha(json.dumps(parts, sort_keys=True).encode())[:12]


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
    if cfg.record:
        cmd += ["--record", str(run_dir / "video.mp4"),
                "--record-title", f"{cfg.client} {cfg.model} ({cfg.effort or '-'})  |  {cfg.task}  seed {seed}"]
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
                    interactive: bool = False, last_message: Path | None = None, binary: str = "codex",
                    sandbox: str = "bypass", isolation_args: list[str] | None = None) -> list[str]:
    """Headless: `codex exec --json` (NOT --ephemeral: the session rollout is kept so that usage and the real model
    can be read even when the runner stops Codex mid-turn; the runner moves it into the run dir afterwards)."""
    if sandbox not in isolation.CODEX_SANDBOX_MODES:
        raise ValueError(f"codex sandbox must be one of {isolation.CODEX_SANDBOX_MODES}, not {sandbox!r}")
    cmd = [binary] + ([] if interactive else ["exec"]) + ["-m", model]
    if effort:
        cmd += ["-c", f'model_reasoning_effort="{effort}"']
    cmd += list(isolation_args if isolation_args is not None else isolation.codex_isolation_args())
    for o in mcp_overrides:
        cmd += ["-c", o]
    if sandbox == "workspace-write":
        cmd += ["-s", "workspace-write", "-c", 'approval_policy="never"']
    else:
        cmd += ["--dangerously-bypass-approvals-and-sandbox"]
    if not interactive:
        cmd += ["--skip-git-repo-check", "--json"]
        if last_message:
            cmd += ["-o", str(last_message)]
    cmd += ["-C", str(workspace), prompt]
    return cmd


# ---------------------------------------------------------------------------------------------- server
class SimServer:
    """The sim server process. Admin token: generated by the runner and kept in memory; handed to the server through
    a 0600 file in a private dir (<bench>/tokens/<random>) named by env ARC_ADMIN_TOKEN_FILE. The server reads and
    deletes it at startup, so the token is neither on disk during the run nor in /proc/<pid>/environ (an env var
    would be readable there by same-user processes, e.g. the agent's shell). If the server wrote
    <run_dir>/admin_token anyway (older server that ignores the variable), that file wins."""

    def __init__(self, cmd: list[str], run_dir: Path, port: int, env: dict | None = None, token: str | None = None,
                 token_dir: Path | None = None):
        self.cmd, self.run_dir, self.port = cmd, Path(run_dir), port
        self.url = f"http://127.0.0.1:{port}"
        self.env = env
        self.proc: subprocess.Popen | None = None
        self.token: str | None = token
        self.token_source: str | None = "token_file" if token else None
        self.token_dir = Path(token_dir) if token_dir else isolation.BENCH_DIR / "tokens"
        self._token_file: Path | None = None
        self._log_f = None
        # never route localhost traffic through an http(s)_proxy from the environment (same as SimClient)
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _write_handover_file(self) -> Path:
        self.token_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.token_dir, 0o700)
        path = self.token_dir / secrets.token_hex(8)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as fh:
            fh.write(self.token or "")
        self._token_file = path
        return path

    def _remove_handover_file(self) -> bool:
        """Delete the hand-over file if the server did not consume it. Returns True if it was still there."""
        p, self._token_file = self._token_file, None
        if p is not None and p.exists():
            p.unlink(missing_ok=True)
            return True
        return False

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
        with self._opener.open(req, timeout=timeout) as r:
            return json.loads(r.read().decode() or "{}")

    def start(self, health_timeout_s: float = 180.0) -> dict:
        if not self.port_free(self.port):
            raise RuntimeError(f"port {self.port} is already in use (another sim server?). Use --port.")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._log_f = open(self.run_dir / "server.log", "ab")
        env = dict(os.environ if self.env is None else self.env)
        env["PYTHONPATH"] = os.pathsep.join(x for x in (str(REPO_ROOT), env.get("PYTHONPATH", "")) if x)
        env.pop("ARC_ADMIN_TOKEN", None)
        env.pop("ARC_ADMIN_TOKEN_FILE", None)
        if self.token:
            env["ARC_ADMIN_TOKEN_FILE"] = str(self._write_handover_file())
        # cwd = run_dir so MuJoCo's MUJOCO_LOG.TXT (warnings) lands next to the run, not in the repo root
        try:
            self.proc = subprocess.Popen(self.cmd, cwd=str(self.run_dir), env=env, stdin=subprocess.DEVNULL,
                                         stdout=self._log_f, stderr=subprocess.STDOUT, start_new_session=True,
                                         preexec_fn=_die_with_parent_preexec())
        except OSError:
            self._remove_handover_file()
            raise
        t0 = time.time()
        while time.time() - t0 < health_timeout_s:
            if self.proc.poll() is not None:
                self._remove_handover_file()
                raise RuntimeError(f"sim server exited with code {self.proc.returncode} before /health; "
                                   f"see {self.run_dir / 'server.log'}:\n{self.log_tail()}")
            try:
                h = self._req("GET", "/health", timeout=2.0)
                if h.get("ok"):
                    if self._remove_handover_file():   # not consumed: the server does not know the variable
                        self.token_source = None
                    self.adopt_file_token()
                    return h
            except (urllib.error.URLError, ConnectionError, OSError, json.JSONDecodeError):
                pass
            time.sleep(0.5)
        self._remove_handover_file()
        self.stop()
        raise RuntimeError(f"sim server did not answer /health within {health_timeout_s:.0f} s; "
                           f"see {self.run_dir / 'server.log'}")

    def adopt_file_token(self) -> bool:
        """Use <run_dir>/admin_token if the server wrote one (servers that ignore ARC_ADMIN_TOKEN_FILE)."""
        p = self.run_dir / "admin_token"
        try:
            tok = p.read_text().strip() if p.is_file() else ""
        except OSError:
            tok = ""
        if tok:
            self.token, self.token_source = tok, "file"
            return True
        return False

    def write_token_file(self) -> Path:
        """For --keep-server after the episode: make the admin token available to the user (0600)."""
        p = self.run_dir / "admin_token"
        if self.token and not p.is_file():
            fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w") as fh:
                fh.write(self.token)
        return p

    def log_tail(self, n: int = 25) -> str:
        try:
            return "\n".join((self.run_dir / "server.log").read_text(errors="replace").splitlines()[-n:])
        except OSError:
            return ""

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def status(self) -> dict | None:
        for attempt in range(2):
            try:
                return self._req("GET", "/admin/status", admin=True, timeout=3.0)
            except urllib.error.HTTPError as e:
                if e.code in (401, 403) and attempt == 0 and self.adopt_file_token():
                    continue
                return None
            except (urllib.error.URLError, ConnectionError, OSError, json.JSONDecodeError, ValueError):
                return None
        return None

    def stop(self, timeout_s: float = 20.0) -> None:
        if self.proc is None:
            return
        if self.proc.poll() is None:
            try:
                if self.token_source != "file":
                    self.adopt_file_token()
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


def _env_record(env: dict) -> dict:
    """The isolation-relevant part of the agent env for agent_cmd.json (secrets masked)."""
    keep = ("CLAUDE", "CODEX", "ARC_", "ANTHROPIC_")
    return {k: ("<secret>" if "TOKEN" in k or "KEY" in k else env[k]) for k in sorted(env)
            if k.startswith(keep) or k == "HOME" or (k.startswith("XDG_") and k.endswith("_HOME"))}


def _prepare_codex(cfg: RunConfig, binary: str, env: dict) -> tuple[list[str], dict]:
    """Slug check against this login's model catalog + the isolation flags. Returns (isolation_args, info)."""
    slugs = isolation.codex_model_slugs(binary, env)
    info = {"available_models": slugs, "model_in_catalog": cfg.model in slugs}
    if cfg.model not in slugs and not cfg.allow_unknown_model:
        raise isolation.IsolationError(
            f"Codex model {cfg.model!r} is not in this login's model catalog {slugs}; a run would fail ("
            f"'not supported when using Codex with a ChatGPT account') or use fallback metadata. "
            f"Use one of those slugs (or --allow-unknown-model).")
    return isolation.codex_isolation_args(), info


def _codex_checks(cfg: RunConfig, binary: str, env: dict, ws: Path, iso_args: list[str], run_dir: Path) -> dict:
    """Preflight: model-visible prompt audit (+ sandbox self-test for workspace-write). Raises on problems."""
    audit = isolation.codex_preflight(binary, ws, cfg.model, env, iso_args, cfg.bench_dir)
    if cfg.codex_sandbox == "workspace-write":
        ok, detail = isolation.codex_sandbox_works(binary, ws, env)
        audit["sandbox_selftest"] = {"ok": ok, "detail": detail}
        if not ok:
            audit.setdefault("problems", []).append(
                f"Codex workspace-write sandbox cannot run commands here ({detail}); every agent shell command would "
                f"fail. Use --codex-sandbox bypass (default) or allow unprivileged user namespaces for bubblewrap.")
            audit["ok"] = False
    (run_dir / "codex_preflight.json").write_text(json.dumps(audit, indent=2))
    if not audit.get("ok"):
        raise isolation.IsolationError("Codex isolation preflight failed (nothing launched): "
                                       + "; ".join(audit.get("problems") or []) + f"  [{run_dir / 'codex_preflight.json'}]")
    for w in audit.get("warnings") or []:
        _log(cfg, f"codex preflight warning: {w}")
    return audit


def run_one(cfg: RunConfig, seed: int, *, _server_cmd=None, _agent_cmd: list[str] | None = None,
            _keep_this_server: bool | None = None) -> dict:
    """Run one episode. Test hooks: `_server_cmd(run_dir) -> argv` and `_agent_cmd` replace the real commands
    (and skip the bench-home checks and the Codex preflight)."""
    if cfg.client not in ("claude", "codex"):
        raise ValueError("--client must be claude or codex")
    if cfg.codex_sandbox not in isolation.CODEX_SANDBOX_MODES:
        raise ValueError(f"--codex-sandbox must be one of {isolation.CODEX_SANDBOX_MODES}")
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
    ws_name = wsmod.new_workspace_name()
    ws_root = Path(cfg.workspaces_root or wsmod.DEFAULT_WORKSPACES_ROOT).expanduser()

    if cfg.dry_run:
        ws = ws_root / ws_name
        io_dir = Path(cfg.bench_dir or isolation.BENCH_DIR) / "agent_io" / ws_name     # not created in a dry run
        spec = wsmod.mcp_server_spec(f"http://127.0.0.1:{cfg.port}", ws)
        binary = isolation.resolve_bin(cfg.client)
        if cfg.client == "claude":
            agent_cmd = build_claude_cmd(prompt, cfg.model, cfg.effort, io_dir / "mcp.json", allow_bash=cfg.allow_bash,
                                         interactive=cfg.interactive, max_turns=cfg.max_turns, binary=binary)
            env = isolation.claude_env(cfg.effort, cfg.bench_dir)
        else:
            agent_cmd = build_codex_cmd(prompt, cfg.model, cfg.effort, ws, wsmod.codex_mcp_overrides(spec),
                                        interactive=cfg.interactive, last_message=io_dir / "last_message.txt",
                                        binary=binary, sandbox=cfg.codex_sandbox)
            env = isolation.codex_env(cfg.bench_dir)
        out = {"run_id": run_id, "run_dir": str(run_dir), "workspace": str(ws), "prompt": prompt,
               "server_cmd": build_server_cmd(cfg, seed, run_dir), "agent_binary": binary, "agent_cmd": agent_cmd,
               "agent_env_set": _env_record(env), "mcp_server": spec, "timeout_s": timeout_s,
               "capabilities": capabilities_of(cfg.client, cfg.allow_bash),
               "sandbox": sandbox_of(cfg.client, cfg.codex_sandbox),
               "note": ("codex: before launch the runner checks the slug against `codex debug models` and runs the "
                        "`codex debug prompt-input` preflight" if cfg.client == "codex" else
                        "claude: isolation audited from the stream-json init event")}
        print(json.dumps(out, indent=2))
        return out

    # --- prerequisites (homes, binary, Codex catalog) before anything is started
    codex_info: dict = {}
    iso_args: list[str] = []
    if cfg.client == "claude":
        env = isolation.claude_env(cfg.effort, cfg.bench_dir)
    else:
        env = isolation.codex_env(cfg.bench_dir)
    if _agent_cmd is None:
        if cfg.client == "claude":
            isolation.check_claude_home(cfg.bench_dir)
            binary = isolation.claude_bin()
        else:
            isolation.check_codex_home(cfg.bench_dir)
            binary = isolation.codex_bin()
            iso_args, codex_info = _prepare_codex(cfg, binary, env)
    else:
        binary = _agent_cmd[0]

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "prompt.txt").write_text(prompt + "\n")
    ws = wsmod.create_workspace(ws_name, ws_root)
    # Files whose paths appear in the agent's process arguments (MCP config, Codex last message) live in a private dir
    # named by the same opaque id, so `ps` inside the agent does not reveal the run id (task, seed); run_dir gets links.
    io_dir = Path(cfg.bench_dir or isolation.BENCH_DIR) / "agent_io" / ws_name
    io_dir.mkdir(parents=True, exist_ok=True)
    for _n in ("mcp.json", "last_message.txt"):
        try:
            (run_dir / _n).symlink_to(io_dir / _n)
        except OSError:
            pass
    preflight: dict = {}
    if cfg.client == "codex" and _agent_cmd is None:
        preflight = _codex_checks(cfg, binary, env, ws, iso_args, run_dir)

    server_env = {k: v for k, v in os.environ.items() if k not in ("ARC_ADMIN_TOKEN", "ARC_ADMIN_TOKEN_FILE")}
    if not cfg.viewer:
        server_env.setdefault("MUJOCO_GL", "egl")
    server_cmd = _server_cmd(run_dir) if _server_cmd else build_server_cmd(cfg, seed, run_dir)
    server = SimServer(server_cmd, run_dir, cfg.port, env=server_env, token=secrets.token_hex(16),
                       token_dir=Path(cfg.bench_dir or isolation.BENCH_DIR) / "tokens")
    keep = cfg.keep_server if _keep_this_server is None else _keep_this_server
    result: dict = {}
    proc = None
    interrupted = False
    try:
        _log(cfg, f"run {run_id}: starting sim server on port {cfg.port} ({'viewer' if cfg.viewer else 'headless'})")
        health = server.start(cfg.health_timeout_s)
        spec = wsmod.mcp_server_spec(server.url, ws)
        if cfg.client == "claude":
            mcp_path = wsmod.write_claude_mcp_config(io_dir / "mcp.json", spec)
            if _agent_cmd is None:
                isolation.seed_claude_trust(ws, cfg.bench_dir)
            cmd = _agent_cmd or build_claude_cmd(prompt, cfg.model, cfg.effort, mcp_path, allow_bash=cfg.allow_bash,
                                                 interactive=cfg.interactive, max_turns=cfg.max_turns, binary=binary)
        else:
            if cfg.interactive and _agent_cmd is None:
                isolation.seed_codex_trust(ws, cfg.bench_dir)
            cmd = _agent_cmd or build_codex_cmd(prompt, cfg.model, cfg.effort, ws, wsmod.codex_mcp_overrides(spec),
                                                interactive=cfg.interactive,
                                                last_message=io_dir / "last_message.txt", binary=binary,
                                                sandbox=cfg.codex_sandbox, isolation_args=iso_args)
        (run_dir / "agent_cmd.json").write_text(json.dumps(
            {"cmd": [("<prompt>" if c == prompt else c) for c in cmd], "cwd": str(ws), "env_set": _env_record(env),
             "capabilities": capabilities_of(cfg.client, cfg.allow_bash),
             "sandbox": sandbox_of(cfg.client, cfg.codex_sandbox), "admin_token_via": server.token_source},
            indent=2))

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
            proc = subprocess.Popen(cmd, cwd=str(ws), env=env, preexec_fn=_die_with_parent_preexec())
            old_int = signal.signal(signal.SIGINT, signal.SIG_IGN)
        else:
            out_f = open(events_path, "wb")
            err_f = open(run_dir / "agent_stderr.txt", "wb")
            proc = subprocess.Popen(cmd, cwd=str(ws), env=env, stdin=subprocess.DEVNULL, stdout=out_f, stderr=err_f,
                                    start_new_session=True, preexec_fn=_die_with_parent_preexec())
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
        except KeyboardInterrupt as e:   # Ctrl-C, or SIGTERM/SIGHUP via RunnerInterrupted
            stop_reason = "interrupted"
            interrupted = True
            _log(cfg, f"interrupted ({_signal_name(getattr(e, 'signum', signal.SIGINT))}): stopping the agent and "
                      f"the server, writing a partial result")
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
            img_stats = parse_logs.strip_inline_images(events_path) if not cfg.interactive else {}
            if cfg.client == "codex":
                _harvest_codex_rollout(cfg, ws, t0, run_dir)
            # Shut down (or keep) the server, then build result.json from the final episode.json.
            if not keep or interrupted:
                server.stop()
            result = _finalize(cfg, seed, run_id, run_dir, ws, prompt, cmd, events_path, t0, t_end, started_at,
                               episode_end_t, stop_reason, agent_rc, health, last_status,
                               extra={"agent_events_images_stripped": img_stats.get("images"),
                                      "codex_preflight": _preflight_summary(preflight) if preflight else None,
                                      "codex_model_catalog": codex_info or None,
                                      "admin_token_via": server.token_source})
            _log(cfg, f"result: success={result.get('success')} valid={result.get('valid')} "
                      f"end_reason={result.get('end_reason')} actions={result.get('n_actions')} "
                      f"wall={result.get('wall_time_s')} s cost={result.get('usage', {}).get('cost_usd')} "
                      f"integrity_ok={result.get('integrity', {}).get('ok')}\n  -> {run_dir / 'result.json'}")
            if keep and not interrupted:
                tok = server.write_token_file()
                _log(cfg, f"server kept running at {server.url} (admin token in {tok})")
    finally:
        if proc is None:
            server.stop()   # the agent never started (error / interrupt): never leave a server behind
    return result


def _harvest_codex_rollout(cfg: RunConfig, ws: Path, t0: float, run_dir: Path) -> Path | None:
    """Move this run's session rollout out of the shared CODEX_HOME into <run_dir>/codex_rollout.jsonl (so later
    agents cannot read it there) and strip its images."""
    rollout = parse_logs.find_codex_rollout(isolation.codex_home(cfg.bench_dir), ws, t0)
    if rollout is None:
        return None
    dest = run_dir / "codex_rollout.jsonl"
    try:
        shutil.move(str(rollout), dest)
        parse_logs.strip_inline_images(dest)
    except OSError:
        return None
    return dest


def _signal_name(signum) -> str:
    try:
        return signal.Signals(signum).name
    except (ValueError, TypeError):
        return str(signum)


def _preflight_summary(p: dict) -> dict:
    keys = ("ok", "problems", "warnings", "tools", "nested_tools", "skills", "skill_roots", "deferred_namespaces",
            "subagent_tools", "agents_md", "sandbox_selftest")
    return {k: p.get(k) for k in keys if k in p}


def _short_status(st: dict | None) -> str:
    if not isinstance(st, dict):
        return "?"
    d = st.get("episode") if isinstance(st.get("episode"), dict) else st
    return f"end_reason={d.get('end_reason')} success={d.get('success')}"


def episode_progress(episode: dict):
    """Judge progress in [0, 1] (episode.json `progress` or judge_final.progress), else None."""
    if not isinstance(episode, dict):
        return None
    v = episode.get("progress")
    if v is None and isinstance(episode.get("judge_final"), dict):
        v = episode["judge_final"].get("progress")
    try:
        return None if v is None else round(float(v), 4)
    except (TypeError, ValueError):
        return None


def assess_validity(r: dict) -> tuple[bool, list[str]]:
    """Is this trial a real attempt by the requested model? Invalid: runner interrupted, sim server died, the
    agent made no tool call at all, or an API / login / model-availability failure (unless the episode was already
    judged a success). Integrity violations do NOT make a trial invalid (they are reported separately)."""
    reasons = []
    if r.get("runner_stop_reason") in INVALID_STOP_REASONS:
        reasons.append(str(r["runner_stop_reason"]))
    ntc = r.get("n_tool_calls")
    n_server = sum(v for v in ntc.values() if isinstance(v, (int, float))) if isinstance(ntc, dict) else (ntc or 0)
    if not (r.get("n_agent_tool_calls") or 0) and not n_server:
        reasons.append("no_tool_calls")
    # An API/login/model-availability failure makes the trial invalid only if (a) the error text really looks like
    # one (API_ERROR_PATTERN) and (b) the episode had not already ended on the server side: a failure after the
    # episode ended (runner stop, context exhaustion after a judged result) does not change the judged outcome, and
    # a generic turn failure (e.g. context window full) is a real model failure, not an infrastructure problem.
    episode_ended = r.get("end_reason") in EPISODE_END_REASONS
    texts = list(r.get("agent_errors") or [])
    if r.get("agent_final_message"):
        texts.append(r["agent_final_message"])
    api = bool(r.get("api_error_status")) or parse_logs.api_error_in(texts) is not None
    if api and not episode_ended and r.get("success") is not True:
        reasons.append("api_error")
    return (not reasons), reasons


def _finalize(cfg: RunConfig, seed: int, run_id: str, run_dir: Path, ws: Path, prompt: str, cmd: list[str],
              events_path: Path, t0: float, t_end: float, started_at: str, episode_end_t: float | None,
              stop_reason: str | None, agent_rc: int | None, health: dict, last_status: dict | None,
              extra: dict | None = None) -> dict:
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
        rollout = run_dir / "codex_rollout.jsonl"
        if cfg.interactive:
            parsed = parse_logs.parse_codex_rollout(rollout, ws) if rollout.is_file() else \
                parse_logs.parse_codex_jsonl([], ws)
            log_path = rollout if rollout.is_file() else events_path
            if parsed.get("model_resolved"):
                parsed["model_resolved_source"] = "codex_rollout"
        else:
            parsed = parse_logs.parse_codex_jsonl(events_path, ws)
            if rollout.is_file():
                parse_logs.merge_codex_rollout(parsed, parse_logs.parse_codex_rollout(rollout, ws))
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
    model_resolved = parsed.get("model_resolved")
    model_resolved_source = parsed.get("model_resolved_source") or "agent_log"
    catalog = (extra or {}).get("codex_model_catalog") or {}
    if not model_resolved and cfg.client == "codex" and catalog.get("model_in_catalog"):
        # codex exec --json reports no model; Codex sends the slug verbatim (no aliases), verified in the catalog
        model_resolved, model_resolved_source = cfg.model, "codex_catalog"
    result = dict(episode)
    result.update({
        "run_id": run_id, "run_dir": str(run_dir), "workspace": str(ws),
        "client": cfg.client, "model": cfg.model, "model_resolved": model_resolved,
        "model_resolved_source": model_resolved_source if model_resolved else None,
        "effort": cfg.effort, "task": cfg.task, "seed": seed, "profile": cfg.profile,
        "interactive": cfg.interactive, "allow_bash": cfg.allow_bash, "viewer": cfg.viewer,
        "capabilities": capabilities_of(cfg.client, cfg.allow_bash),
        "sandbox": sandbox_of(cfg.client, cfg.codex_sandbox),
        "harness_sha": harness_sha(cfg.task, cfg.profile, prompt),
        "harness_parts": harness_parts(cfg.task, cfg.profile, prompt), "prompt": prompt,
        "agent_cmd": [("<prompt>" if c == prompt else c) for c in cmd],
        "agent_started_at": started_at, "agent_ended_at": _now_iso(),
        "wall_time_s": round(t_end - t0, 2),
        "episode_time_s": ep_time,
        "episode_end_detected_s": round(episode_end_t - t0, 2) if episode_end_t else None,
        "agent_exit_lag_s": round(t_end - episode_end_t, 2) if episode_end_t else None,
        "runner_stop_reason": stop_reason, "agent_exit_code": agent_rc,
        "agent_log": str(log_path) if log_path else None,
        "progress": episode_progress(episode),
        "usage": parsed.get("usage"), "model_usage": parsed.get("model_usage"),
        "agent_tool_calls": parsed.get("tool_calls"), "n_agent_tool_calls": parsed.get("n_tool_calls"),
        "n_robot_tool_calls": parsed.get("n_robot_tool_calls"), "n_other_tool_calls": parsed.get("n_other_tool_calls"),
        "n_shell_commands": parsed.get("n_shell_commands"),
        "n_tool_errors": parsed.get("n_tool_errors"), "agent_final_message": parsed.get("final_message"),
        "agent_errors": parsed.get("errors"),
        "result_subtype": parsed.get("result_subtype"), "result_is_error": parsed.get("result_is_error"),
        "api_error_status": parsed.get("api_error_status"), "terminal_reason": parsed.get("terminal_reason"),
        "permission_denials": parsed.get("permission_denials"), "n_turn_failed": parsed.get("n_turn_failed"),
        "init_audit": parsed.get("init_audit"),
        "integrity": parsed.get("integrity"), "server_health": health,
        "result_written_at": _now_iso(),
    })
    result.update(extra or {})
    if "success" not in result:
        result["success"] = False
    result["valid"], result["invalid_reasons"] = assess_validity(result)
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
