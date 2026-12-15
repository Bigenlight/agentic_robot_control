#!/usr/bin/env bash
# Claude Code benchmark loop: tasks x models x trials (isolated agents, one sim server per episode).
#   env: MODELS ("sonnet opus fable"), TASKS (default: all registered tasks), TRIALS (3), SEED (0),
#        EFFORT (low), PROFILE (default), PORT (8765), VIEWER (1 = show the MuJoCo window, 0 = headless),
#        EXTRA (more `arc.eval run` args, e.g. "--allow-bash" for shell parity with Codex)
#   scripts/bench_claude.sh
#   MODELS="sonnet" TASKS="cube_triple/task1_single_pnp" TRIALS=5 VIEWER=0 scripts/bench_claude.sh
# Ctrl-C / SIGTERM / SIGHUP stop the WHOLE loop: the current run is stopped cleanly (partial result marked
# invalid) and the script exits 130. A run that returns 130 also ends the loop.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
CLIENT="${CLIENT:-claude}"
MODELS="${MODELS:-sonnet opus fable}"
TASKS="${TASKS:-$(.venv/bin/python -m arc.eval list-tasks)}"
TRIALS="${TRIALS:-3}"
VIEWER_FLAG=""
[ "${VIEWER:-1}" = "0" ] && VIEWER_FLAG="--no-viewer"

child=""
on_signal() {
  trap '' INT TERM HUP
  echo "=== bench: signal received, stopping the current run and the loop" >&2
  if [ -n "$child" ]; then
    kill -TERM "$child" 2>/dev/null   # the runner handles SIGTERM like Ctrl-C (cleanup + partial result)
    wait "$child" 2>/dev/null
  fi
  exit 130
}
trap on_signal INT TERM HUP

for task in $TASKS; do
  for model in $MODELS; do
    echo "=== $CLIENT $model ${EFFORT:-low} | $task | seeds ${SEED:-0}..$(( ${SEED:-0} + TRIALS - 1 ))"
    # Run in the background and `wait` so that signals reach the trap immediately (a foreground child would
    # delay the trap until the whole run is over). The runner, not bash, receives SIGTERM from the trap.
    # shellcheck disable=SC2086
    .venv/bin/python -m arc.eval run --client "$CLIENT" --model "$model" --effort "${EFFORT:-low}" \
      --task "$task" --seed "${SEED:-0}" --trials "$TRIALS" --profile "${PROFILE:-default}" \
      --port "${PORT:-8765}" $VIEWER_FLAG ${EXTRA:-} &
    child=$!
    wait "$child"
    rc=$?
    child=""
    if [ $rc -eq 130 ]; then
      echo "=== bench: run interrupted (exit 130): stopping the loop" >&2
      exit 130
    fi
    [ $rc -ge 2 ] && echo "   (run returned $rc: setup/infra/isolation error, see above)"
  done
done
.venv/bin/python -m arc.eval report
