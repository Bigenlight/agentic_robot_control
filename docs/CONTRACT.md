# ARC (Agentic Robot Control) — interface contract v1.1 (after review round 1, see docs/review/round1.md)

This file is the single source of truth for how the pieces fit. Builders own disjoint files (section 2);
anything shared is defined here or in the lead-owned files `arc/robots/base.py`, `arc/scenes/base.py`,
`arc/scenes/registry.py`, `harness/profiles/*.yaml`. If you need a contract change, do NOT silently
diverge: implement the closest compliant thing and report the requested change in your final message.

Research backing every decision is in `docs/research/*.md` (read the ones named in your brief).

## 1. Goal and principles

A fresh coding agent (Claude Code: sonnet/opus/fable; Codex CLI: GPT models) whose ONLY context is the
harness (`AGENTS.md`/`CLAUDE.md` + robot tools) controls a MuJoCo arm in real time while a human watches
the MuJoCo viewer, and must solve manipulation tasks from RGB images.

Principles (from DexHarness / Astranomy / VIA, see docs/research):
- Agentic direct control: the model proposes end-effector (TCP) targets; the HOST validates, runs IK,
  executes a short blocking motion visible in the viewer, and returns the MEASURED result + fresh images.
- Safety and limits live in the host (per-call translation/rotation caps, workspace bounds), and rejected
  actions are returned as text in the same conversation; the robot does not move on rejection.
- RGB-first perception: images from fixed cameras + wrist camera, pixel-grid overlay, camera calibration as
  text, and a `probe` helper that turns pixels into base-frame 3D points (depth-backed by default; profile
  `probe: plane` = RGB-only ray/plane intersection). NO ground-truth object poses ever reach the agent.
- Success is decided by a privileged JUDGE in the server, never by the agent. `finish` only submits a claim.
- Everything is logged per call (trace.jsonl + the exact PNGs the agent saw) for metrics and harness tuning.

## 2. Layout and ownership

| WP | Owner | Files (create/modify ONLY these) |
|---|---|---|
| lead | lead | `docs/CONTRACT.md`, `arc/robots/base.py`, `arc/scenes/base.py`, `arc/scenes/registry.py`, `harness/profiles/*.yaml`, `pyproject.toml`, `uv.lock`, `.gitignore` |
| W1 control | Opus | `arc/control/ik.py`, `arc/control/motion.py`, `arc/control/contacts.py`, `tests/test_control.py` |
| W2 tabletop | Opus | `assets/tabletop/**`, `arc/robots/panda.py`, `arc/scenes/tabletop.py`, `tests/test_scene_tabletop.py` |
| W3 cube_triple | Opus | `assets/cube_triple/**`, `arc/robots/ur5e_2f85.py`, `arc/scenes/cube_triple.py`, `tests/test_scene_cube_triple.py` |
| W4 server | Opus | `arc/server/*.py` (`__main__.py`, `runtime.py`, `tools.py`, `http_api.py`, `trace.py`, `profile.py`), `tests/test_server.py` |
| W5 agent I/O | Opus | `arc/perception/camera.py`, `arc/perception/overlay.py`, `arc/harness/client.py`, `arc/harness/mcp_server.py`, `arc/harness/cli.py`, `tests/test_perception.py`, `tests/test_harness_io.py` |
| W6 eval+docs | Opus | `arc/eval/*.py`, `scripts/*`, `harness/template/**`, `harness/tasks/**`, `README.md`, `CLAUDE.md`, `AGENTS.md` (repo root, developer-facing), `tests/test_eval.py` |

Python: use the repo venv: `.venv/bin/python` (or `uv run python`). Installed: mujoco 4.1.0, numpy 2.x,
pillow, mcp 2.3.0 (NEW API: `from mcp.server.mcpserver import MCPServer, Image` — `fastmcp` no longer
exists), pyyaml. Do not add dependencies; if you truly need one, ask in your final report. Tests: plain
`pytest`-style functions are fine but pytest is not installed — make every test file runnable as
`.venv/bin/python tests/test_x.py` (a `if __name__ == "__main__":` that calls the tests). Headless tests:
`MUJOCO_GL=egl` (set before importing mujoco). Never leave GUI windows open in tests.

## 3. Conventions

- Robot base frame (`RobotSpec.base_body`): +x forward (away from the robot), +y robot's left, +z up.
  Metres, radians. EVERYTHING the agent sees/sends is in this frame (TCP pose, probe results, camera
  extrinsics, workspace bounds).
- TCP = midpoint between the finger pads (`RobotSpec.tcp_site`). Not the flange.
- Orientation exposed to the agent: top-down grasps only (default profile), parameterised by `yaw` (rad)
  about +z. `yaw = 0` means the fingers close along the base Y axis; `yaw = +pi/2` → fingers close along X.
  `arc.robots.base.topdown_quat(spec, yaw)` / `yaw_of_tcp(spec, R)` implement it; robot modules must set
  `tcp_down_quat_wxyz` so that this holds. Yaw is equivalent modulo pi for a parallel gripper; the host
  normalises requested yaw to the equivalent closest to the current yaw.
- Gripper opening reported in metres between pads. "open"/"close" commands only (close = squeeze).
- Images: uint8 RGB HxWx3, pixel (u, v) = (column, row), origin top-left. Camera calibration in OpenCV
  convention (x right, y down, z forward): `fx, fy, cx, cy`, and `R_base_cam` (3x3, columns are camera
  axes in the base frame) + `t_base_cam` (camera centre in base frame). MuJoCo cameras look along -z with
  y up: `R_cv = R_mj @ diag(1, -1, -1)`. MuJoCo depth from `Renderer` is metric z-depth.
- Physics: scenes set `model.opt.timestep` (≈0.002). Control rate 50 Hz: `control_dt = 0.02`.

## 4. Robot & scene contracts

See `arc/robots/base.py` (`RobotSpec` + quaternion helpers) and `arc/scenes/base.py` (`Task`,
`CameraInfo`, `JudgeResult`). Tasks register in `arc/scenes/registry.py` via `register(name, factory)`
at import time of their module. Task names:
- `tabletop/<task>` (Franka Panda from mujoco_menagerie + RoboCasa objaverse objects), W2 decides 2–3
  tasks, the first being a simple pick-and-place (e.g. `tabletop/apple_in_bowl`).
- `cube_triple/task1_single_pnp` … `cube_triple/task5_stack` (OGBench cube-triple restored, UR5e + 2F-85,
  three 4 cm cubes red/blue/orange, translucent same-colour goal ghosts visible in images; judge = OGBench
  criterion (every cube within 0.04 m of its own goal) PLUS released (no robot contact) and at rest
  (|v| < 0.05 m/s, |w| < 0.5 rad/s); the raw OGBench verdict is kept in `details["ogbench_success"]`;
  ghosts are hidden from the depth probe via `Task.depth_hidden_geomgroups()`). Instruction phrased visually (e.g. "Move each
  coloured cube onto the translucent ghost cube of the same colour.").
Each scene provides cameras with labels `front`, `top`, `side` (optional), `wrist`; images up to 1280x960
must render (`offwidth/offheight`). Collision-only geoms must not be visible to the agent cameras.

## 5. Control layer (W1) — `arc/control`

```python
# ik.py
@dataclass
class IKResult: q: np.ndarray; ok: bool; pos_err: float; rot_err: float; iters: int
class IKSolver:
    def __init__(self, model: mujoco.MjModel, robot: RobotSpec): ...   # owns a private scratch MjData
    def solve(self, q_init, target_pos_base, target_quat_base_wxyz, *, pos_tol=1e-3, rot_tol=1e-2,
              max_iters=200) -> IKResult   # damped least squares + joint limits + nullspace posture bias
# motion.py
@dataclass
class MotionPlan:
    arm_q: np.ndarray            # (N, n_arm) joint position targets, one per control tick
    gripper_ctrl: np.ndarray | None   # (N,) actuator ctrl per tick, or None = keep current
    guarded: bool = False        # stop at first NEW contact between gripper bodies and non-robot geoms
    kind: str = "move"           # "move" | "gripper" | "home"
    settle_ticks: int = 0        # hold the last target this many ticks at the end
@dataclass
class MotionOutcome:
    status: str                  # "done" | "contact" | "aborted"
    ticks: int; sim_time_s: float
    contact: dict | None         # for guarded stops: {"body": robot body name, "other": "table"|"object"|...}
def plan_cartesian(model, robot, ik, data_snapshot, target_pos_base, target_quat_base, *, speed_mps,
                   control_dt, max_duration_s, settle_ticks) -> tuple[MotionPlan | None, str]
    # straight-line TCP interpolation (pos lerp + quat slerp), IK per waypoint warm-started; returns (None, reason)
    # if IK fails anywhere (reason readable by an LLM, e.g. "target outside reachable workspace").
def plan_joint(q_now, q_target, *, max_joint_speed, control_dt, settle_ticks) -> MotionPlan
def plan_gripper(robot, data_snapshot, command: str, *, control_dt, duration_s) -> MotionPlan  # "open"|"close"
class MotionExecutor:            # lives in the physics thread; all calls happen under the sim lock
    def __init__(self, model, robot, control_dt): ...
    def submit(self, plan: MotionPlan) -> "MotionHandle"   # .wait(timeout) -> MotionOutcome (thread-safe wait)
    def tick(self, data) -> None # call once per control tick BEFORE stepping; writes arm + gripper ctrl; when
                                 # idle it keeps holding the last targets
    def busy(self) -> bool
    def abort_all(self) -> None
# contacts.py
def gripper_contacts(model, data, robot) -> dict  # {"left_finger": bool, "right_finger": bool, "palm": bool,
                                                  #  "holding": bool}  holding = both fingers touch the same
                                                  #  non-robot body and opening > ~2 mm (tactile, no identity)
def new_unexpected_contacts(model, data, robot, baseline: set) -> list[dict]
```

## 6. Server (W4) — `python -m arc.server`

```
python -m arc.server --task cube_triple/task2_triple_pnp --seed 0 --profile default \
    --port 8765 --run-dir runs/<id> [--no-viewer] [--no-realtime] [--record out.mp4 [--record-idle-s S]]
```
- `--record`: people-only MP4 (arc/server/recorder.py): free camera framed on the workspace, caption = current
  tool call + note, judge verdict at the end; idle footage kept in full (true time) or cut to `--record-idle-s`.
  `python -m arc.eval run --record` writes `<run_dir>/video.mp4`; `python -m arc.eval.replay <run_dir>` re-sends a
  finished run's motions to a fresh headless server and writes `<run_dir>/replay.mp4` (outcome mismatches are
  reported: replays of long contact-rich episodes can diverge).
- Threads: main thread = physics loop (+ `mujoco.viewer.launch_passive` unless `--no-viewer`); HTTP server
  (`ThreadingHTTPServer`, 127.0.0.1) in a daemon thread; ONE render worker that owns `mujoco.Renderer`
  (use docs/research/env_check.md pattern; glfw backend when the viewer is on, egl when headless).
  Lock = `viewer.lock()` when a viewer exists, else a `threading.Lock`. Every `mj_step`, ctrl write and
  `update_scene` happens under the lock. Exit with `os._exit(0)` after cleanup (viewer segfault gotcha).
- The physics loop runs continuously in (paced) real time; `MotionExecutor.tick` is called every
  control tick; the judge is polled every 0.2 s sim to record `first_judge_success` (wall time).
- HTTP keep-alive fix from env_check.md (`wbufsize`, flush).

### 6.1 HTTP protocol
- `GET /health` → `{"ok": true, "task": str, "episode_id": str}` (+ `"features": ["tilt"]` in scenes with `Task.allow_tilt`)
- `POST /tool/<name>` body = JSON args → `{"ok": bool, "text": str, "images": [{"label": str,
  "png_b64": str}], "data": {...}}`. Agent mistakes (bad args, rejected motion, episode over) return
  200 with `ok=false` and a helpful `text`; HTTP 500 only for real server bugs.
- Admin endpoints (header `X-ARC-Admin: <token>`, token written to `<run_dir>/admin_token`, never exposed via
  tools): `GET /admin/status` (episode summary incl. judge), `POST /admin/reset {"seed": int}`,
  `POST /admin/shutdown`.

### 6.2 Agent tools (the harness surface; names identical in HTTP, MCP and CLI)

| tool | args | does | counts as action |
|---|---|---|---|
| `get_task_info` | – | instruction, robot description, frame conventions, camera list + calibration (intrinsics, extrinsics in base frame; wrist calibration is "moves with the hand, current pose given at each observe"), table height, workspace bounds, action limits, budget | no |
| `observe` | `cameras: list[str] \| null` | images (default cameras if null) + state text | no |
| `probe` | `camera: str, points: [[u,v],...] (1–8), plane_z: float \| null` | pixel → base-frame xyz using the depth of the most recent image the agent got from that camera (render fresh if none); in `plane` mode intersect the pixel ray with z = plane_z (default table height). Returns per point xyz or "no surface (background)" | no |
| `move_to` | `x, y, z, yaw: float\|null (keep current), gripper: "open"\|"close"\|null, guarded: bool\|null, note: str` | validate → plan Cartesian → execute → (then gripper command if given) → measured result + images | yes |
| `move_by` | `dx, dy, dz, dyaw=0, gripper, guarded, note` | same, relative to the MEASURED TCP | yes |
| `gripper` | `command: "open"\|"close", note` | run gripper until settled/timeout; report opening + tactile | yes (close = grasp attempt) |
| `go_home` | `note` | joint-space move to home pose, gripper unchanged | yes |
| `finish` | `status: "success"\|"give_up", note` | submit claim; judge decides (section 6.4) | no |

`move_to` also takes `tilt: float|null` (rad, turn of the hand about the closing axis; null = keep) in scenes with
`Task.allow_tilt` (family `arch`). Orientation = Rz(yaw) Ry(tilt) R_down; (yaw + pi, -tilt) is the same grasp. Plans on which
the tilted arm or hand would hit the table are rejected. Other scenes neither accept nor mention it.

Validation for motion tools, in order, each rejection explained in one line and ending "The robot did not
move. No action was used.": episode over → one motion per turn (a motion/gripper/go_home/finish arriving
< `min_think_s` after the previous such reply, or while it still runs, is refused; observe/probe/get_task_info
are never limited) → action budget → arguments → target inside `workspace_bounds()` → distance: with
`too_far: clamp` (default) a target farther than `max_translation_m` is NOT rejected: the TCP moves exactly
`max_translation_m` along the line and the reply says `PARTIAL: ... R m remain` (a gripper command given with it
is skipped); with `too_far: reject` (strict) it is rejected → yaw: candidates = requested yaw mod pi within
`max_rotation_rad`, the host keeps the one whose wrist joint ends nearest its home angle (reported if it differs
from the request) → IK feasible along the path (rejections always suggest `go_home` / the other rotation
direction). `note` is required (≥ 3 chars) on every action and on finish.
After a motion the host waits until arm joint speeds < `settle_joint_speed` (cap `settle_max_s`) before
measuring. A `gripper` argument runs after the arm motion, also after a guarded contact stop or a BLOCKED stop
(arm held where it is); it is skipped only after PARTIAL/aborted moves. Tactile text never says left/right:
`one finger touching` / `both fingers touching` / `palm touching` / `something is held between the fingers`.

State text (returned by observe and every action; same format everywhere):
```
[move_to #12] OK: reached target (pos err 0.004 m) in 1.30 s sim.
TCP (base frame): x=0.412 y=-0.103 z=0.152 m, yaw=0.00 rad | gripper: open (0.080 m) | tactile: no contact
Budget: 188/200 actions left, 37 min wall left, finish attempts left: 3
Images: front, top, wrist  (pixel grid every 80 px, '+' marks the TCP)
```

### 6.3 Images
Each returned image: rendered at the profile size, then overlay (W5 `overlay.py`): pixel grid with
coordinate labels at the borders, a `+` at the projected TCP (if `mark_tcp`), and a small top-left caption
`<label> #<call index>`. The server keeps the latest depth per camera label for `probe`. Saved to
`<run_dir>/frames/<call:04d>_<label>.png` exactly as sent.

### 6.4 Episode, judge, finish, metrics
- Episode clock starts at the FIRST agent tool call. Ends on: successful finish, `give_up`, finish attempts
  exhausted, `max_wall_time_s`, a failed finish after the action budget is used up (`max_actions`; the last
  action does NOT end the episode — observe/probe/finish stay available), or admin reset/shutdown. Afterwards
  every tool returns `ok=false` "Episode is over (<reason>). Stop now." so agents terminate.
- `finish(status="success")`: wait until the arm is idle, run the judge. `finish_feedback=binary`: on
  failure reply "Judge: the task is NOT complete yet. Finish attempts left: N. Keep working." (no
  details); on success "Judge: SUCCESS. Episode over. Stop now." `give_up` ends the episode as failure.
- NO judge-derived data reaches disk while the episode runs (the agent might find files): judge snapshots stay in
  memory and are written to `<run_dir>/judge_trace.jsonl` at episode end; `episode.json` keeps
  `first_judge_success_s` and `judge_final` null until the end. `/admin/status` (token) shows them live.
- `<run_dir>/trace.jsonl`: one row per tool call `{i, tool, args, ok, text, images:[paths], t_wall,
  t_rel_s, t_sim}`.
- `<run_dir>/episode.json` (rewritten after every call): `{task, seed, profile, episode_id, started_at,
  first_call_at, ended_at, end_reason, success, time_to_success_s, first_judge_success_s, n_tool_calls:
  {tool: n}, n_actions, n_rejected, n_batched_rejected, n_partial_moves, n_grasp_attempts, n_finish_attempts,
  n_guarded_stops, judge_final}`.
- Admin token: the eval runner writes it to a private file and passes `ARC_ADMIN_TOKEN_FILE` (the server reads and
  deletes it); `ARC_ADMIN_TOKEN` env also works; manual runs without either write `<run_dir>/admin_token`.

## 7. Agent I/O (W5)

```python
# arc/perception/camera.py
@dataclass
class CameraCalib: label: str; name: str; width: int; height: int; fx: float; fy: float; cx: float;
                   cy: float; R_base_cam: np.ndarray; t_base_cam: np.ndarray; fovy_deg: float
def calibrate(model, data, robot, cam_name, label, width, height) -> CameraCalib   # from current data
def project(calib, p_base) -> tuple[float, float, bool]          # (u, v, in_front)
def pixel_ray(calib, u, v) -> tuple[np.ndarray, np.ndarray]      # (origin, unit dir) in base frame
def deproject(calib, u, v, depth: np.ndarray) -> np.ndarray | None   # None if background/far plane
def intersect_plane(calib, u, v, z) -> np.ndarray | None
def calib_text(calib) -> str                                      # compact text block for get_task_info
# arc/perception/overlay.py
def annotate(rgb, *, grid_step_px: int | None, caption: str, markers: list[tuple[float, float, str]]) -> np.ndarray
def png_bytes(rgb) -> bytes
# arc/harness/client.py   — tiny stdlib HTTP client used by MCP server, CLI, tests, eval
class SimClient:
    def __init__(self, url="http://127.0.0.1:8765", admin_token: str | None = None): ...
    def call(self, tool: str, **args) -> dict      # POST /tool/<tool>
    def health(self) -> dict; def admin(self, method, path, body=None) -> dict
```
- `python -m arc.harness.mcp_server` (stdio, MCP server name `robot`; env `ARC_SIM_URL`, `ARC_FRAMES_DIR`
  default `./frames`): one MCP tool per agent tool with accurate docstrings (these docstrings ARE harness
  text the model reads — keep them precise, same facts as section 6.2). Returns `[text, Image, Image…]`
  and also writes each PNG to `ARC_FRAMES_DIR/<call>_<label>.png`, appending the paths to the text so the
  agent can re-open old frames with its file/image viewer. Read-only tools carry `readOnlyHint`.
- `python -m arc.harness.cli <tool> [--arg value ...]` mirrors every tool for shell use; prints the text,
  saves images to `./frames/`, prints their paths.

## 8. Evaluation & harness docs (W6)

- `harness/template/AGENTS.md` = THE harness instructions (copied as both `AGENTS.md` and `CLAUDE.md`
  into each agent workspace). Task-agnostic (DexHarness pre-training rule: no task names, no scene-specific
  numbers). Optional per-family hints in `harness/tasks/<family>.md` (appended to the prompt, may be empty).
- Agent workspaces live OUTSIDE the repo (default `~/.cache/agentic_robot_control/workspaces/<run_id>/`,
  `git init`-ed so Codex treats it as the project root): `AGENTS.md`, `CLAUDE.md`, `frames/`, `notes.md`.
- `python -m arc.eval run --client claude|codex --model M --effort low --task T --seed S --profile P
  [--trials N] [--no-viewer] [--interactive]`: start server (viewer on by default) → wait `/health` →
  create workspace → launch the agent with isolation (docs/research/agent_cli_isolation.md: clean
  `CLAUDE_CONFIG_DIR` / `CODEX_HOME` under `.bench/`, `--strict-mcp-config`, Codex binary
  `/usr/lib/chatgpt/resources/codex` overridable by `ARC_CODEX_BIN`) → stop the agent when the episode
  ends or on timeout → write `<run_dir>/result.json` (episode.json + client/model/effort, wall time, turns,
  tokens, cost if available, exit code, integrity flags such as reads outside the workspace) → append a row
  to `runs/results.csv`. `python -m arc.eval report` prints a per-(client, model, task) table.
- `scripts/setup_bench_homes.sh` prepares `.bench/claude_home` and `.bench/codex_home`.

### 8.1 Changes after review round 1
- Workspace names are opaque random hex (`~/.cache/agentic_robot_control/workspaces/<hex>/`); the mapping to the
  run lives only in `<run_dir>`.
- Admin token: generated by the runner, kept in memory, handed over via `ARC_ADMIN_TOKEN_FILE` (0600 file in
  `.bench/tokens/`, deleted by the server on read).
- Sharing: `python -m arc.eval export --label HOST --out results/<name>` copies rows (`host` column, no `run_dir`), traces and
  videos; `report --csv A B ...` merges machines (a run_id counts once) and warns when a task has several `harness_sha`.
- Codex isolation: `CODEX_HOME=.bench/codex_home` (own login, never a copy of a ChatGPT login) AND an empty `HOME=~/.cache/agentic_robot_control/codex_user_home` (outside the repo, so `~/..` does not reach `.bench/`; override with `ARC_CODEX_USER_HOME`); flags
  `--disable apps --disable plugins --disable image_generation -c agents.enabled=false
  -c skills.bundled.enabled=false -c web_search="disabled"`; a preflight (`codex debug prompt-input`, no API call)
  refuses to launch if user skills, connectors, sub-agent tools or outside AGENTS.md are visible
  (`python -m arc.eval preflight --model <slug>`). `--codex-sandbox bypass|workspace-write` (bwrap sandbox does not
  work on this host: AppArmor restricts unprivileged user namespaces → default bypass).
- Claude env: inherited `CLAUDE*`/`ARC_*`/`CODEX_*`/`ANTHROPIC_MODEL*` stripped. `--allow-bash` gives Claude a shell
  for parity with Codex; `capabilities` column = `files` | `files+shell`; `n_shell_commands` counted.
- Integrity: any sub-agent activity (Claude Agent/Task, Codex collab tools / extra threads) is a hard violation.
- Validity: `valid` + `invalid_reasons` (interrupted, server_died, api_error, no_tool_calls); the report hides invalid
  rows by default (`--include-invalid`). Report groups by client, model, model_resolved, effort, capabilities,
  profile, harness_sha, task. `harness_sha` hashes everything agent-visible (`harness_parts` breakdown).
- Process hygiene: SIGTERM/SIGHUP = Ctrl-C (exit 130, partial result marked interrupted); children get
  `PR_SET_PDEATHSIG`; bench scripts stop on 130. Base64 images are stripped from `agent_events.jsonl`.
