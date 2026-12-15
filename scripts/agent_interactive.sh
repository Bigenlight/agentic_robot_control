#!/usr/bin/env bash
# Watch one agent work: sim server + viewer, and the agent's TUI in this terminal (same isolation as benchmarks).
#   scripts/agent_interactive.sh [TASK] [MODEL] [CLIENT] [extra arc.eval run args]
#   env: EFFORT (low), SEED (0), PROFILE (default), PORT (8765)
# Exit the TUI after the episode ends (Ctrl-C twice / Ctrl-D / /exit) so result.json gets written.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TASK="${1:-cube_triple/task1_single_pnp}"
MODEL="${2:-sonnet}"
CLIENT="${3:-claude}"
shift $(( $# > 3 ? 3 : $# ))
cd "$REPO"
exec .venv/bin/python -m arc.eval run --interactive --client "$CLIENT" --model "$MODEL" \
  --effort "${EFFORT:-low}" --task "$TASK" --seed "${SEED:-0}" --profile "${PROFILE:-default}" \
  --port "${PORT:-8765}" "$@"
