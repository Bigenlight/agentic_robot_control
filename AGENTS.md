# Developer guide: agentic_robot_control (ARC)

This file is for people and coding agents DEVELOPING this repo. It is NOT the harness of the benchmarked
robot-control agents. Their instructions are `harness/template/AGENTS.md` (copied as AGENTS.md + CLAUDE.md
into each agent workspace outside the repo), plus the tool docs in `arc/harness/client.py` and the
`get_task_info` text in `arc/server/tools.py`.

- Single source of truth for interfaces: `docs/CONTRACT.md` (read it first). Research and design rationale:
  `docs/research/*.md`. User-facing overview and quickstart: `README.md` (Korean).
- Layout: `arc/server` (sim server, tools, trace), `arc/control` (IK, motion, contacts), `arc/scenes` + `assets/`
  (tasks + privileged judges; registry in `arc/scenes/registry.py`), `arc/robots`, `arc/perception`
  (calibration, overlay), `arc/harness` (HTTP client, MCP server `robot`, CLI), `arc/eval` (benchmark runner,
  log parsing, report), `harness/` (template, per-family hints in `tasks/`, `profiles/`), `scripts/`.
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
    `HOME=~/.cache/agentic_robot_control/codex_user_home` (outside the repo) plus the flags in `arc/eval/isolation.py` (no connectors, skills, sub-agents,
    web search); `python -m arc.eval preflight --model <slug>` shows what a Codex agent would see (no API call).
    Re-run it after every Codex update: the runner refuses to launch if the preflight finds a leak.
  - Benchmark hygiene (`arc/eval`): the admin token never reaches agents (0600 hand-over file, never env/argv);
    workspaces have opaque names; any sub-agent activity is a hard integrity violation; results carry `valid`,
    `capabilities` and `harness_sha` (hash of everything agent-visible: extend `HARNESS_SOURCE_FILES` in
    `arc/eval/run_agent.py` when a new file starts producing agent-visible text).
  - Tests must not launch paid agent sessions. `runs/` is gitignored.
