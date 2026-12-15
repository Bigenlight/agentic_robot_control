#!/usr/bin/env bash
# Claude Code benchmark loop: tasks x models x trials (isolated agents, one sim server per episode).
#   env: MODELS ("sonnet opus fable"), TASKS (default: all registered tasks), TRIALS (3), SEED (0),
#        EFFORT (low), PROFILE (default), PORT (8765), VIEWER (1 = show the MuJoCo window, 0 = headless),
#        EXTRA (more `arc.eval run` args, e.g. "--allow-bash")
#   scripts/bench_claude.sh
#   MODELS="sonnet" TASKS="cube_triple/task1_single_pnp" TRIALS=5 VIEWER=0 scripts/bench_claude.sh
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
CLIENT="${CLIENT:-claude}"
MODELS="${MODELS:-sonnet opus fable}"
TASKS="${TASKS:-$(.venv/bin/python -m arc.eval list-tasks)}"
TRIALS="${TRIALS:-3}"
VIEWER_FLAG=""
[ "${VIEWER:-1}" = "0" ] && VIEWER_FLAG="--no-viewer"
for task in $TASKS; do
  for model in $MODELS; do
    echo "=== $CLIENT $model ${EFFORT:-low} | $task | seeds ${SEED:-0}..$(( ${SEED:-0} + TRIALS - 1 ))"
    # shellcheck disable=SC2086
    .venv/bin/python -m arc.eval run --client "$CLIENT" --model "$model" --effort "${EFFORT:-low}" \
      --task "$task" --seed "${SEED:-0}" --trials "$TRIALS" --profile "${PROFILE:-default}" \
      --port "${PORT:-8765}" $VIEWER_FLAG ${EXTRA:-}
    rc=$?
    [ $rc -ge 2 ] && echo "   (run returned $rc: setup/infra error, see above)"
  done
done
.venv/bin/python -m arc.eval report
