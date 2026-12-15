#!/usr/bin/env bash
# Codex CLI benchmark loop (same env as bench_claude.sh; Ctrl-C / SIGTERM stop the whole loop with exit 130).
#   MODELS="gpt-6-luna" scripts/bench_codex.sh
#
# Model slugs must be exact AND in this login's model catalog (the runner refuses others before starting):
#   accepted for the current ChatGPT login (2026-12-15, codex 0.169): gpt-6-luna, gpt-5.6-luna (listed),
#   gpt-5.6-terra, gpt-reserve, codex-auto-review (hidden). See them with:
#     .venv/bin/python -m arc.eval preflight --model gpt-6-luna      (prints available_models)
#   REJECTED ("not supported when using Codex with a ChatGPT account", checked with one call each):
#   gpt-6.1-sol, gpt-6-sol, gpt-6-astra (known to the 0.169 binary, but not served to this login).
# Codex always has a shell (capabilities files+shell); compare with Claude runs using EXTRA="--allow-bash".
# Sandbox: --codex-sandbox bypass (default). workspace-write is refused by a self-test on this machine because
# bubblewrap cannot create user namespaces (kernel.apparmor_restrict_unprivileged_userns=1).
set -uo pipefail
: "${MODELS:?set MODELS to exact Codex model slugs, e.g. MODELS=\"gpt-6-luna\"}"
CLIENT=codex exec "$(dirname "${BASH_SOURCE[0]}")/bench_claude.sh"
