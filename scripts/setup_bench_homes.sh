#!/usr/bin/env bash
# Prepare the clean, isolated agent homes used by `python -m arc.eval run`
# (recipe: docs/research/agent_cli_isolation.md). Never modifies ~/.claude or ~/.codex (only reads/copies).
#
#   .bench/claude_home : CLAUDE_CONFIG_DIR for benchmarked Claude Code (copied .credentials.json,
#                        .claude.json with onboarding done; the runner adds per-workspace trust entries)
#   .bench/codex_home  : CODEX_HOME for benchmarked Codex CLI (its OWN login + minimal config.toml)
#   ~/.cache/agentic_robot_control/codex_user_home : empty HOME for Codex (outside the repo;
#                        with the real HOME, Codex loads ~/.agents/skills)
#
# Alternative to copying Claude credentials: run `claude setup-token` once and save the printed long-lived token
# to .bench/claude_oauth_token (chmod 600); the runner then exports CLAUDE_CODE_OAUTH_TOKEN instead.
# Re-run this script whenever a benchmarked agent reports "Not logged in". Existing benchmark logins are kept.
#
# Why Codex logs in separately: Codex refresh tokens are single-use. Two copies of one login invalidate each other
# as soon as one of them refreshes (it happened here: the main login had to be renewed). COPY_CODEX_LOGIN=1 copies
# ~/.codex/auth.json anyway; safe only for API-key logins.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BENCH="$REPO/.bench"
CC="$BENCH/claude_home"
CH="$BENCH/codex_home"
CUH="${ARC_CODEX_USER_HOME:-$HOME/.cache/agentic_robot_control/codex_user_home}"
mkdir -p "$CC" "$CH" "$CUH"
chmod 700 "$BENCH" "$CC" "$CH" "$CUH"

echo "== Claude Code home: $CC"
if [ -s "$BENCH/claude_oauth_token" ]; then
  chmod 600 "$BENCH/claude_oauth_token"
  echo "   using .bench/claude_oauth_token (CLAUDE_CODE_OAUTH_TOKEN); credentials are NOT copied"
elif [ -f "$CC/.credentials.json" ] && python3 - "$CC/.credentials.json" "$HOME/.claude/.credentials.json" <<'PY0'
import json, sys
def expires(p):
    try:
        return json.load(open(p))["claudeAiOauth"]["expiresAt"]
    except Exception:
        return 0
sys.exit(0 if expires(sys.argv[1]) > expires(sys.argv[2]) else 1)   # the benchmark copy was refreshed later: keep it
PY0
then
  echo "   kept the existing benchmark credentials (newer than ~/.claude)"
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
if [ -f "$CH/auth.json" ]; then
  echo "   kept the existing benchmark login"
elif [ "${COPY_CODEX_LOGIN:-0}" = "1" ] && [ -f "$HOME/.codex/auth.json" ]; then
  cp "$HOME/.codex/auth.json" "$CH/auth.json"
  chmod 600 "$CH/auth.json"
  echo "   copied ~/.codex/auth.json (CAUTION: with a ChatGPT login, one of the two copies will get logged out)"
fi
cat > "$CH/config.toml" <<'T'
# Minimal clean config for benchmarked Codex runs (the global ~/.codex config, AGENTS.md, hooks, memories,
# skills, connectors and MCP servers must NOT leak into the benchmark). The runner passes the same isolation
# settings again on the command line (arc/eval/isolation.py), plus model, effort, sandbox and the robot MCP server.
approval_policy = "never"
sandbox_mode = "danger-full-access"
web_search = "disabled"

[features]
apps = false               # ChatGPT connectors (Gmail, Calendar, GitHub, Slack, ...) as mcp__codex_apps__* tools
plugins = false
image_generation = false

[agents]
enabled = false            # sub-agent tools (spawn_agent, ...); `features.multi_agent` does not remove them

[skills.bundled]
enabled = false            # imagegen, openai-docs, skill-creator, skill-installer
T
echo "   wrote minimal config.toml"
echo "== Codex HOME: $CUH (kept empty; hides ~/.agents/skills)"
# Same lookup as the runner: ARC_CODEX_BIN, the ChatGPT desktop bundle, then `codex` on PATH.
CODEX_BIN="$("$REPO/.venv/bin/python" -c 'from arc.eval import isolation; print(isolation.codex_bin())' 2>/dev/null || true)"
if [ -z "$CODEX_BIN" ]; then
  echo "   NOTE: no codex binary found; install Codex (npm i -g @openai/codex) or set ARC_CODEX_BIN"
elif [ ! -f "$CH/auth.json" ]; then
  echo "   codex binary: $CODEX_BIN"
  echo "   NOT LOGGED IN. Run this once, then run this script again:"
  echo "     CODEX_HOME=\"$CH\" \"$CODEX_BIN\" login"
  echo "   (API key instead: printenv OPENAI_API_KEY | CODEX_HOME=\"$CH\" \"$CODEX_BIN\" login --with-api-key)"
else
  echo "   codex binary: $CODEX_BIN ($("$CODEX_BIN" --version 2>/dev/null || echo '?'))"
  echo "   isolation preflight (no API call):"
  "$REPO/.venv/bin/python" -m arc.eval preflight --model "${CODEX_PREFLIGHT_MODEL:-gpt-6-luna}" \
      > "$BENCH/last_codex_preflight.json" 2>&1 || true
  python3 - "$BENCH/last_codex_preflight.json" <<'PY2'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except ValueError:
    print("   PROBLEM: preflight did not finish, see", sys.argv[1]); sys.exit(0)
print("   isolation:", "OK" if d.get("isolation_ok") else f"PROBLEM {d.get('problems')}")
print("   models this login can use:", ", ".join(d.get("available_models") or []) or "none")
PY2
fi
echo "done. .bench/ is gitignored; it holds credentials - do not share it."
