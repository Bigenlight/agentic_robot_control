#!/usr/bin/env bash
# Codex CLI benchmark loop (same env as bench_claude.sh; Ctrl-C / SIGTERM stop the whole loop with exit 130).
#   MODELS="gpt-6-luna" scripts/bench_codex.sh
#
# Model slugs must be exact AND in this login's model catalog (the runner refuses others before starting).
# The catalog depends on the account and changes over time; list it with:
#     .venv/bin/python -m arc.eval preflight --model gpt-6-luna      (prints available_models)
# Codex always has a shell (capabilities files+shell); compare with Claude runs using EXTRA="--allow-bash".
# Sandbox: --codex-sandbox bypass (default). workspace-write is refused by a self-test where bubblewrap
# cannot create user namespaces, e.g. on Ubuntu 24.04 (kernel.apparmor_restrict_unprivileged_userns=1).
set -uo pipefail
: "${MODELS:?set MODELS to exact Codex model slugs, e.g. MODELS=\"gpt-6-luna\"}"
CLIENT=codex exec "$(dirname "${BASH_SOURCE[0]}")/bench_claude.sh"
