# Agentic Robot Control (ARC): guide for agents opened in this repo

**First decide which role you have:**

| You were asked to... | You are the... | Do this |
|---|---|---|
| test / benchmark / compare models or agents (Codex, Claude, ...) | **experimenter** | Follow "Running experiments" below. |
| change code, scenes, tools or the harness | **developer** | Follow "Developing" below. |
| control the robot yourself, from this folder | neither | Don't. This repo contains the simulator source, judges and past solutions, so such a run is not a valid test. Start a fresh agent with `arc.eval run`; it gets its own folder with only the harness. |

The harness the robot-controlling agent receives is described in `harness/README.md`.

## Running experiments

1. New machine: `scripts/setup.sh` (needs `uv` and `git`; calls no model). It prints how to log in the benchmark's own
   Codex home. Never copy a ChatGPT login between homes: refresh tokens are single-use and one copy gets logged out.
2. Check Codex: `.venv/bin/python -m arc.eval preflight --model <slug>` (no API call) must say `isolation_ok: true`; it
   also lists `available_models`. Use exact slugs.
3. Smoke test with ONE episode before a batch, and look at its `result.json` (`valid`, `success`, `integrity`):
   `.venv/bin/python -m arc.eval run --client codex --model <slug> --effort low --task cube_triple/task1_single_pnp --seed 0`
   (`--no-viewer` without a display, `--record` for a video).
4. Batch: `MODELS="<slug> ..." TASKS="<task> ..." TRIALS=3 SEED=0 scripts/bench_codex.sh` (or `bench_claude.sh`).
   Episodes use the model quota of the logged-in account: run only what the user asked for.
5. Share: `.venv/bin/python -m arc.eval export --label <machine> --out results/<date>_<client>_<machine>`, then compare with
   `.venv/bin/python -m arc.eval report --csv results/*/results.csv`. Commit / push only if the user asks.

Comparing fairly:
- Same task, seed, effort, profile, and the same `harness` value in the report (it hashes everything the agent sees; the
  report warns when it differs). Do not edit harness files between the runs you want to compare.
- Codex always has a shell (`caps = files+shell`). For the same conditions run Claude with `EXTRA="--allow-bash"`.
- One trial says little: use 3 or more, and report failures, invalid trials and integrity flags too.

## Developing

This file is NOT the harness of the benchmarked robot-control agents. Their instructions are `harness/template/AGENTS.md` (copied as AGENTS.md + CLAUDE.md
into each agent workspace outside the repo), plus the tool docs in `arc/harness/client.py` and the
`get_task_info` text in `arc/server/tools.py`.

- Single source of truth for interfaces: `docs/CONTRACT.md` (read it first). Research and design rationale:
  `docs/research/*.md`. User-facing overview and quickstart: `README.md` (Korean).
- Layout: `arc/server` (sim server, tools, trace), `arc/control` (IK, motion, contacts), `arc/scenes` + `assets/`
  (tasks + privileged judges; registry in `arc/scenes/registry.py`), `arc/robots`, `arc/perception`
  (calibration, overlay), `arc/harness` (HTTP client, MCP server `robot`, CLI), `arc/eval` (benchmark runner,
  log parsing, report, export, replay), `results/` (exported, committed results), `harness/` (template, per-family hints in `tasks/`, `profiles/`), `scripts/`.
- Python: `.venv/bin/python` only; no new dependencies. Headless rendering: `MUJOCO_GL=egl`.
- Tests: every `tests/test_*.py` runs standalone (pytest is not installed):
  `for f in tests/test_*.py; do MUJOCO_GL=egl .venv/bin/python "$f" || break; done`
- Manual run: `scripts/run_sim.sh <task> <seed>` + `.venv/bin/python -m arc.harness.cli <tool> ...`.
  Benchmark: `.venv/bin/python -m arc.eval run --client claude --model sonnet --task <task>`, then
  `python -m arc.eval report`. Add `--dry-run` to see the exact commands without launching anything.
- Rules:
  - Keep `harness/template/AGENTS.md` task-agnostic: no task names, no scene-specific numbers. Put per-family
    hints in `harness/tasks/<family>.md`. `tests/test_eval.py` checks this.
  - Never expose privileged state (judge, object poses, admin endpoints) through agent tools.
  - Never modify `~/.claude` or `~/.codex`. Benchmarked agents use the clean homes in `.bench/`
    (`scripts/setup_bench_homes.sh`; holds credentials, gitignored, never commit). Codex also gets an empty
    `HOME=~/.cache/agentic_robot_control/codex_user_home` (outside the repo) plus the flags in
    `arc/eval/isolation.py` (no connectors, skills, sub-agents, web search); `python -m arc.eval preflight --model <slug>` shows what a Codex agent would see (no API call).
    Re-run it after every Codex update: the runner refuses to launch if the preflight finds a leak.
  - Benchmark hygiene (`arc/eval`): the admin token never reaches agents (0600 hand-over file, never env/argv);
    workspaces have opaque names; any sub-agent activity is a hard integrity violation; results carry `valid`,
    `capabilities` and `harness_sha` (hash of everything agent-visible: extend `HARNESS_SOURCE_FILES` in
    `arc/eval/run_agent.py` when a new file starts producing agent-visible text).
  - Tests must not launch paid agent sessions. `runs/` is gitignored.
