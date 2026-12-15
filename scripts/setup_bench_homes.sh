#!/usr/bin/env bash
# Prepare the clean, isolated agent homes used by `python -m arc.eval run`
# (recipe: docs/research/agent_cli_isolation.md). Never modifies ~/.claude or ~/.codex (only reads/copies).
#
#   .bench/claude_home : CLAUDE_CONFIG_DIR for benchmarked Claude Code (copied .credentials.json,
#                        .claude.json with onboarding done; the runner adds per-workspace trust entries)
#   .bench/codex_home  : CODEX_HOME for benchmarked Codex CLI (copied auth.json + minimal config.toml)
#
# Alternative to copying Claude credentials: run `claude setup-token` once and save the printed long-lived token
# to .bench/claude_oauth_token (chmod 600); the runner then exports CLAUDE_CODE_OAUTH_TOKEN instead.
# Re-run this script whenever a benchmarked agent reports "Not logged in".
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BENCH="$REPO/.bench"
CC="$BENCH/claude_home"
CH="$BENCH/codex_home"
mkdir -p "$CC" "$CH"
chmod 700 "$BENCH" "$CC" "$CH"

echo "== Claude Code home: $CC"
if [ -s "$BENCH/claude_oauth_token" ]; then
  chmod 600 "$BENCH/claude_oauth_token"
  echo "   using .bench/claude_oauth_token (CLAUDE_CODE_OAUTH_TOKEN); credentials are NOT copied"
elif [ -f "$HOME/.claude/.credentials.json" ]; then
  cp "$HOME/.claude/.credentials.json" "$CC/.credentials.json"
  chmod 600 "$CC/.credentials.json"
  echo "   copied ~/.claude/.credentials.json"
  echo "   CAVEAT: the copy shares the refresh token with your main login. If the CLI rotates it, one side may"
  echo "   get logged out (re-run this script, or re-login). Safer: 'claude setup-token' -> .bench/claude_oauth_token"
else
  echo "   WARNING: no ~/.claude/.credentials.json and no .bench/claude_oauth_token: Claude runs will fail" >&2
fi
python3 - "$CC" <<'PY'
import json, os, sys
home = sys.argv[1]
p = os.path.join(home, ".claude.json")
d = {}
if os.path.exists(p):
    try:
        d = json.load(open(p))
    except Exception:
        d = {}
d["hasCompletedOnboarding"] = True
d["bypassPermissionsModeAccepted"] = True
d.setdefault("projects", {})
json.dump(d, open(p, "w"), indent=2)
s = os.path.join(home, "settings.json")
sd = {}
if os.path.exists(s):
    try:
        sd = json.load(open(s))
    except Exception:
        sd = {}
sd["skipDangerousModePermissionPrompt"] = True
json.dump(sd, open(s, "w"), indent=2)
print("   wrote .claude.json (onboarding done) and settings.json")
PY

echo "== Codex home: $CH"
if [ -f "$HOME/.codex/auth.json" ]; then
  cp "$HOME/.codex/auth.json" "$CH/auth.json"
  chmod 600 "$CH/auth.json"
  echo "   copied ~/.codex/auth.json (same refresh-token caveat as above)"
else
  echo "   WARNING: no ~/.codex/auth.json: Codex runs will fail (log in with codex first)" >&2
fi
cat > "$CH/config.toml" <<'T'
# Minimal clean config for benchmarked Codex runs (the global ~/.codex config, AGENTS.md, hooks, memories and
# MCP servers must NOT leak into the benchmark). The runner passes model, effort and the robot MCP server via -c.
approval_policy = "never"
sandbox_mode = "danger-full-access"
T
echo "   wrote minimal config.toml"
CODEX_BIN="${ARC_CODEX_BIN:-/usr/lib/chatgpt/resources/codex}"
if [ -x "$CODEX_BIN" ]; then
  echo "   codex binary: $CODEX_BIN ($("$CODEX_BIN" --version 2>/dev/null || echo '?'))"
else
  echo "   NOTE: $CODEX_BIN not found; set ARC_CODEX_BIN (the snap build 0.114 is too old for current models)"
fi
echo "done. .bench/ is gitignored; it holds credentials - do not share it."
