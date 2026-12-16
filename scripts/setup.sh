#!/usr/bin/env bash
# One-time setup on a new machine (Linux x86_64 with a GPU or EGL-capable driver; tested on Ubuntu 24.04).
#   scripts/setup.sh            install the Python environment, check simulation + rendering, prepare agent homes
#   scripts/setup.sh --full     also run every test file (a few minutes)
# Needs: git, uv (https://docs.astral.sh/uv/), and a logged-in Codex CLI and/or Claude Code. ffmpeg only for videos.
# Calls no model: it costs nothing.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
command -v uv >/dev/null || { echo "uv is missing: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2; exit 1; }
command -v ffmpeg >/dev/null || echo "NOTE: ffmpeg not found: --record / replay videos will not work"

echo "== 1/3 Python environment (.venv, exact versions from uv.lock)"
uv sync --frozen

echo "== 2/3 simulation check (headless)"
tests="tests/test_harness_io.py tests/test_server.py"
[ "${1:-}" = "--full" ] && tests="$(ls tests/test_*.py)"
for t in $tests; do
  log="$(mktemp)"
  if MUJOCO_GL=egl .venv/bin/python "$t" >"$log" 2>&1; then echo "   OK   $t"; rm -f "$log"
  else echo "   FAIL $t (log: $log)" >&2; tail -20 "$log" >&2; exit 1; fi
done

echo "== 3/3 isolated agent homes (.bench/, gitignored)"
scripts/setup_bench_homes.sh
echo
echo "Next: .venv/bin/python -m arc.eval run --client codex --model <slug> --effort low --task cube_triple/task1_single_pnp"
