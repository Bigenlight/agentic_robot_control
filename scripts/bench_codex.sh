#!/usr/bin/env bash
# Codex CLI benchmark loop. Model slugs must be exact (see README: "sol"/"astra" are not valid slugs for the
# current ChatGPT login; check `codex` /model or ~/.codex/models_cache.json).
#   MODELS="gpt-6-luna" scripts/bench_codex.sh      (other env as in bench_claude.sh)
set -uo pipefail
: "${MODELS:?set MODELS to exact Codex model slugs, e.g. MODELS=\"gpt-6-luna\"}"
CLIENT=codex exec "$(dirname "${BASH_SOURCE[0]}")/bench_claude.sh"
