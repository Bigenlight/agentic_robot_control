#!/usr/bin/env bash
# Start only the simulation server with the MuJoCo viewer (manual play / debugging).
#   scripts/run_sim.sh [TASK] [SEED] [extra server args, e.g. --no-viewer]
#   env: PROFILE (default), PORT (8765)
# Then drive the robot from another terminal, e.g.
#   .venv/bin/python -m arc.harness.cli get_task_info
#   .venv/bin/python -m arc.harness.cli move_by --dz 0.05 --note "lift a little"
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TASK="${1:-cube_triple/task1_single_pnp}"
SEED="${2:-0}"
shift $(( $# > 2 ? 2 : $# ))
PORT="${PORT:-8765}"
RUN="$REPO/runs/manual_$(date +%Y%m%d_%H%M%S)_${TASK//\//-}_s${SEED}"
cd "$REPO"
echo "task $TASK seed $SEED profile ${PROFILE:-default} -> http://127.0.0.1:$PORT  (run dir $RUN)"
exec .venv/bin/python -m arc.server --task "$TASK" --seed "$SEED" --profile "${PROFILE:-default}" \
  --port "$PORT" --run-dir "$RUN" "$@"
