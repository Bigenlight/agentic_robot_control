# Agent CLI isolation and launch recipes (Claude Code, Codex CLI)

Goal: a fresh agent sees ONLY the harness (instructions file + tools) and no leakage from the
user's global `~/.claude/CLAUDE.md`, `~/AGENTS.md`, `~/.codex/AGENTS.md`, memories, hooks, skills.
Legend: [V] verified empirically on this machine (2026-12-15), [D] read in `--help`/binary strings, not run.

## 0. TL;DR

| Topic | Result |
|---|---|
| Claude `--setting-sources project` | [V] does NOT stop `~/.claude/CLAUDE.md` leaking (user CLAUDE.md still seen). Do not rely on it. |
| Claude `--bare` | [V] unusable: needs `ANTHROPIC_API_KEY`; with claude.ai OAuth login it says "Not logged in". |
| Claude `--safe-mode` | [V] kills user + project CLAUDE.md AND all MCP (even `--mcp-config`). Unusable for the harness. |
| **Claude clean method** | [V] `CLAUDE_CONFIG_DIR=<clean dir>` + copied `.credentials.json` + `--strict-mcp-config`. No user CLAUDE.md, project CLAUDE.md still loaded. |
| Claude reads AGENTS.md? | [V] No. Harness file for Claude must be `CLAUDE.md` (a symlink/`@AGENTS.md` import is fine). `~/AGENTS.md` is not read. |
| Claude images | [V] `Read` on a .png shows the image; MCP tool results with `image` content blocks are shown to the model (haiku read red/blue halves correctly both ways). |
| **Codex binary** | [V] `/snap/bin/codex` 0.114.0 is TOO OLD (`gpt-5.6-luna` -> "requires a newer version"; also fails to decode models list with effort `max`). Use `/usr/lib/chatgpt/resources/codex` (0.169.0-alpha.11.1, works) or `npm i -g @openai/codex` (npm shows 0.177.4; not installed by me). |
| Codex default home leaks | [V] With default `CODEX_HOME`, the model quoted the global "멀티에이전트 위임 규칙" headings. |
| **Codex clean method** | [V] `CODEX_HOME=<clean dir>` with only `auth.json` + minimal `config.toml`: global rules gone, project `AGENTS.md` (cwd) still read. |
| Codex images | [V] built-in `view_image` works (prompt "view ./x.png"); MCP `image` content works IF tool approval is granted. [V] `-i/--image` attaches but the model reported left/right colors SWAPPED 3/3 times (red|blue seen as blue|red) - do not use `-i` for benchmarking. |
| "sol" / "astra" | [V] Not in `~/.codex/models_cache.json`; `-m gpt-6-sol`, `gpt-5.6-sol`, `gpt-6-astra` -> "not supported when using Codex with a ChatGPT account". Available: see section 4. Ask the user for the real slugs. |

## 1. Claude Code (v2.1.347)

### 1.1 Flags (from `claude --help` [D] unless noted)
- `-p/--print` headless. Add `</dev/null` to avoid a 3 s "no stdin" warning [V].
- `--model sonnet|opus|fable|haiku` [V]: resolve to `claude-sonnet-5-5`, `claude-opus-5-5`, `claude-fable-5-2`, `claude-haiku-5-5` (read from `modelUsage` in the result JSON).
- Effort: `--effort low` [V accepted on all 4 models]; env `CLAUDE_CODE_EFFORT_LEVEL=low` exists in the binary [D]. Levels: low, medium, high, xhigh, max.
- Logging: `--output-format stream-json --verbose` [V] (stream-json requires `--verbose`). Events: `system/init` (tools, mcp_servers, skills, plugins, memory_paths: use it to audit leakage), `assistant`/`user` (tool_use / tool_result incl. image blocks), final `result` with `usage`, `modelUsage`, `total_cost_usd`, `num_turns`, `duration_ms`, `permission_denials`. `--output-format json` gives only the final result object [V].
- `--max-turns N` [V]: works (prints `Error: Reached max turns (N)`), though it is not listed in `--help`. Also `--max-budget-usd`.
- Permissions: `--permission-mode bypassPermissions` or `--dangerously-skip-permissions` [V bypass works]; or `--allowedTools` [V]. CAUTION `--allowedTools`/`--tools`/`--mcp-config` are variadic: they swallow the prompt if it comes after them. Put the prompt first or use `--allowedTools=...` [V].
- `--tools "Read,Bash,Edit,Write,Glob,Grep"` [V] whitelists built-ins (removes Agent/Task, WebSearch, etc.; MCP tools stay).
- `--mcp-config f.json` + `--strict-mcp-config` [V]. WITHOUT strict, the clean-config run still attached ~25 claude.ai account connectors (Gmail, Slack, Drive, Notion...) [V]. Always pass strict.
- `--disable-slash-commands` [V] (skills list empty together with `CLAUDE_CODE_DISABLE_BUNDLED_SKILLS=1`).
- `--no-session-persistence` [V], `--append-system-prompt`, `--system-prompt`, `--settings <file|json>` [V json works], `--add-dir`.
- Env toggles present in binary: `CLAUDE_CODE_DISABLE_AUTO_MEMORY=1` [V: `memory_paths` became null], `CLAUDE_CODE_DISABLE_BUNDLED_SKILLS`, `CLAUDE_CODE_DISABLE_CLAUDE_MDS` (would also kill the harness file, don't), `CLAUDE_CODE_DISABLE_CRON`, `ENABLE_CLAUDEAI_MCP_SERVERS` [D, not tested], `CLAUDE_CODE_OAUTH_TOKEN` [D].

### 1.2 Leak test (haiku, test dir under $HOME with project CLAUDE.md holding a marker; question: "list headings about multi-agent delegation")
| Invocation | User `~/.claude/CLAUDE.md` leaked? | Project CLAUDE.md seen? |
|---|---|---|
| default | YES | yes |
| `--setting-sources project` | YES | yes |
| `--safe-mode` | no | NO (and MCP off) |
| `--bare` | n/a, "Not logged in" | n/a |
| `CLAUDE_CONFIG_DIR=clean` (creds copied) | no | yes |
| clean + project `AGENTS.md` only | no, and AGENTS.md not read at all | - |

Residual in clean mode: built-in plugins (`cc-plugin-*`, harmless), anthropic-skills/bundled slash commands (removable via env/flags above), parent-directory `CLAUDE.md` files ARE still walked upward from cwd (a `CLAUDE.md` in `~/Downloads` would leak; none exists now).

### 1.3 Clean config dir setup (do once; keep OUTSIDE /tmp, gitignored)
```bash
REPO=/home/theo_lab/Downloads/agentic_robot_control
CC=$REPO/.bench/claude_home
mkdir -p "$CC"
cp ~/.claude/.credentials.json "$CC/" && chmod 600 "$CC/.credentials.json"
python3 - <<PY
import json,os
p="$CC/.claude.json"
json.dump({"hasCompletedOnboarding": True,
           "projects": {"$REPO": {"hasTrustDialogAccepted": True}}}, open(p,"w"))
PY
```
- [V] The trust seeding matters: in a fresh config dir, project `.claude/settings.json` `permissions.allow` was IGNORED in `-p` until the project was marked trusted (project `.mcp.json` + `enableAllProjectMcpServers` were still honored). After seeding trust, the allowlist worked. `hasCompletedOnboarding` is for interactive mode only [D, untested].
- Auth caveat [unverified]: the copied credentials hold the same refresh token as your main login; if the CLI rotates refresh tokens, one side may get logged out. Safer alternative: `claude setup-token` (long-lived token) and `CLAUDE_CODE_OAUTH_TOKEN=...` [D]. If your main session ever shows "Not logged in", re-copy or re-login.

### 1.4 (a) Clean benchmark run, per model at low effort
```bash
REPO=/home/theo_lab/Downloads/agentic_robot_control
cd "$REPO"
MODEL=sonnet   # opus | fable
RUN=$REPO/runs/claude_${MODEL}_$(date +%Y%m%d_%H%M%S); mkdir -p "$RUN"
export CLAUDE_CONFIG_DIR=$REPO/.bench/claude_home
export CLAUDE_CODE_EFFORT_LEVEL=low CLAUDE_CODE_DISABLE_AUTO_MEMORY=1 \
       CLAUDE_CODE_DISABLE_BUNDLED_SKILLS=1 CLAUDE_CODE_DISABLE_CRON=1
/usr/bin/time -v timeout 1800 claude -p "$(cat TASK.txt)" \
  --model "$MODEL" --effort low \
  --strict-mcp-config --mcp-config "$REPO/.mcp.json" \
  --tools "Read,Bash,Edit,Write,Glob,Grep" --disable-slash-commands \
  --permission-mode bypassPermissions --max-turns 100 \
  --no-session-persistence \
  --output-format stream-json --verbose \
  </dev/null > "$RUN/events.jsonl" 2> "$RUN/stderr.txt"
```
Notes: the harness instructions live in `$REPO/CLAUDE.md` (project file, auto-loaded; `TASK.txt` should contain only the task, nothing else). Put the MCP server definition in `.mcp.json` (`{"mcpServers": {"sim": {"command": ..., "args": [...]}}}` [V format]). For a tighter allowlist instead of bypass, drop `--permission-mode` and use `--allowedTools="Read" "Bash(uv run *)" "mcp__sim__*"` or the project `.claude/settings.json` (works once trust is seeded). Parse metrics: last line of `events.jsonl` (`type=="result"`): `duration_ms`, `num_turns`, `total_cost_usd`, `usage`, `modelUsage`; count `tool_use` blocks for attempts. After a run, check line 1 (`system/init`) shows `mcp_servers` = only yours, `memory_paths` null, `skills` empty.

### 1.5 (c) Interactive, user watching [D, TUI not run]
```bash
cd /home/theo_lab/Downloads/agentic_robot_control
CLAUDE_CONFIG_DIR=$PWD/.bench/claude_home CLAUDE_CODE_DISABLE_AUTO_MEMORY=1 \
CLAUDE_CODE_DISABLE_BUNDLED_SKILLS=1 \
claude --model sonnet --effort low --strict-mcp-config --mcp-config .mcp.json \
  --tools "Read,Bash,Edit,Write,Glob,Grep" --permission-mode bypassPermissions
```
Same isolation, just no `-p`. Use the same flags as the benchmark so the watched run equals the measured one. Verify with `/context` or `/memory` inside the TUI that no user CLAUDE.md is listed.

## 2. Claude: how images reach the model [V]
- `Read ./frame.png`: tool result carries the image; haiku correctly reported left red / right blue on a 64x64 test PNG.
- MCP tool returning `{"content":[{"type":"text",...},{"type":"image","data":<b64>,"mimeType":"image/png"}]}`: forwarded as an `image` block (`tool_result.content[].type=="image"`), model described it correctly.
- With a few MCP tools Claude Code may load the tool lazily via `ToolSearch` (costs one extra turn, seen in the log).
So both paths work: simplest harness = sim writes PNGs to disk and the agent uses `Read`, or an MCP `snapshot` tool returns image content directly (fewer steps).

## 3. Codex CLI

### 3.1 Flags (`codex exec --help` of 0.169, [D] unless noted)
- `-m MODEL`, `-c key=value` (TOML), `-c model_reasoning_effort=low` [V accepted; levels low..max per models cache], `-s read-only|workspace-write|danger-full-access`, `--dangerously-bypass-approvals-and-sandbox`, `--full-auto`, `--json` [V], `-o FILE` (last message), `--ephemeral` [V], `--skip-git-repo-check` [V], `-C DIR`, `--add-dir`, `-i FILE` (see warning), `--ignore-user-config` (skips `$CODEX_HOME/config.toml`, auth still from CODEX_HOME), `--ignore-rules`, `-p PROFILE` (layers `$CODEX_HOME/<name>.config.toml`).
- No `--max-turns`; bound runs with `timeout`. `--json` events [V]: `thread.started`, `turn.started`, `item.completed` with `item.type` in `agent_message | mcp_tool_call | error | (command items)`, `turn.completed` with `usage` {input_tokens, cached_input_tokens, output_tokens, reasoning_output_tokens}. No cost or duration field: measure wall-clock externally.
- MCP: `-c 'mcp_servers.sim.command="uv"' -c 'mcp_servers.sim.args=["run","python","-m","sim_mcp"]'` [V] or `[mcp_servers.sim]` in the clean `$CODEX_HOME/config.toml` (project `.codex/config.toml` not tested [D, may need trust]).
- MCP tool approval [V]: with `approval_policy=never`, an MCP tool lacking a read-only annotation FAILS with "MCP tool call requires approval, but approval policy is never". Fix: `-c 'mcp_servers.sim.default_tools_approval_mode="approve"'` [V works] (or run with the bypass flag).
- AGENTS.md discovery [D + V]: `$CODEX_HOME/AGENTS.md` (global) + AGENTS.md files from project root down to cwd. [V] In a non-git dir under `$HOME` with `~/AGENTS.md` present, clean-home run read the cwd AGENTS.md and NOT `~/AGENTS.md`. [V] With the default home the global rules leaked (source could be `~/.codex/AGENTS.md`; `~/.codex` also has hooks.json, memories/, plugins, an `mcp_servers.node_repl`, so a clean home is mandatory anyway). If you `git init` the repo, `~/AGENTS.md` is above the git root and should stay unread [D, untested].
- Auth: `auth.json` in CODEX_HOME. Copying it works [V] (ChatGPT-account login). Same refresh-token-sharing caveat as above.

### 3.2 Clean CODEX_HOME setup (keep OUTSIDE /tmp: codex refuses to create helper binaries under /tmp and warns [V])
```bash
REPO=/home/theo_lab/Downloads/agentic_robot_control
CH=$REPO/.bench/codex_home
mkdir -p "$CH" && cp ~/.codex/auth.json "$CH/" && chmod 600 "$CH/auth.json"
cat > "$CH/config.toml" <<'T'
approval_policy = "never"
sandbox_mode = "danger-full-access"   # simplest for MuJoCo/EGL GPU access; sandboxing untested with rendering
T
```
Do NOT edit `~/.codex/config.toml`. Note the user's global config sets `service_tier="priority"` and model `gpt-6-luna`; the clean home avoids inheriting these (the default-home run printed a service-tier warning).

### 3.3 (b) Clean Codex benchmark run
```bash
REPO=/home/theo_lab/Downloads/agentic_robot_control
CX=/usr/lib/chatgpt/resources/codex        # 0.169.0-alpha; snap 0.114.0 is too old [V]
cd "$REPO"; MODEL=gpt-6-luna               # replace with the real "sol"/"astra" slug once known
RUN=$REPO/runs/codex_${MODEL}_$(date +%Y%m%d_%H%M%S); mkdir -p "$RUN"
CODEX_HOME=$REPO/.bench/codex_home /usr/bin/time -v timeout 1800 "$CX" exec \
  -m "$MODEL" -c model_reasoning_effort=low \
  -c 'mcp_servers.sim.command="uv"' \
  -c 'mcp_servers.sim.args=["run","python","-m","sim_mcp"]' \
  -c 'mcp_servers.sim.default_tools_approval_mode="approve"' \
  --dangerously-bypass-approvals-and-sandbox \
  --skip-git-repo-check --ephemeral --json -o "$RUN/last_message.txt" \
  "$(cat TASK.txt)" </dev/null > "$RUN/events.jsonl" 2> "$RUN/stderr.txt"
```
(Verified pieces: clean CODEX_HOME, `-m`, effort override, `--json`, `--ephemeral`, MCP with approve mode, project AGENTS.md pickup. The exact combined command was not run end to end.) The harness for Codex is `$REPO/AGENTS.md`; for Claude `$REPO/CLAUDE.md`. Keep them identical (e.g. `ln -s AGENTS.md CLAUDE.md`, or CLAUDE.md containing `@AGENTS.md`).

### 3.4 Interactive (user watching) [D, TUI not run]
```bash
cd /home/theo_lab/Downloads/agentic_robot_control
CODEX_HOME=$PWD/.bench/codex_home /usr/lib/chatgpt/resources/codex \
  -m gpt-6-luna -c model_reasoning_effort=low \
  -c 'mcp_servers.sim.command="uv"' -c 'mcp_servers.sim.args=["run","python","-m","sim_mcp"]' \
  -c 'mcp_servers.sim.default_tools_approval_mode="approve"' \
  --dangerously-bypass-approvals-and-sandbox
```

## 4. Codex models and images
- Account-served list (`~/.codex/models_cache.json`, read only): `gpt-6-luna` (listed), `gpt-5.6-luna` (listed), `gpt-5.6-terra` (hidden, but runs: [V] replied "ok" with 0.169), `gpt-reserve` (hidden), `codex-auto-review` (hidden). All accept text+image input and effort low..max (terra also `ultra`).
- No "sol" or "astra" anywhere [V grep + direct `-m` attempts rejected for a ChatGPT-account login]. They may be nicknames, API-key-only, or released after this cache; get exact slugs from the user.
- Note [V]: `gpt-5.6-luna` and `gpt-6-luna` through the old snap binary fail ("requires a newer version"); through 0.169 `gpt-5.6-luna` worked.
- Images [V]: (1) built-in `view_image` - ask the agent to view `./frame.png`; correct answer. (2) MCP image content - correct once approval granted. (3) `-i frame.png` - answers had left/right swapped in 3/3 runs on an asymmetric red|blue PNG; treat as unreliable (suspect channel/ordering bug or prompt/image association problem; unexplained).
- Harness implication: tell the Codex agent in AGENTS.md to inspect frames with its image viewer on the saved PNG path (or return images via MCP), and tell the Claude agent to `Read` the PNG.

## 5. Cleanup / reproducibility notes
- Test artifacts live under the session scratchpad and `~/Downloads/_iso_test` (removed). No changes were made to `~/.claude/*` or `~/.codex/*` (only read; `~/.claude/.credentials.json` and `~/.codex/auth.json` were COPIED to scratch/clean dirs: delete the scratchpad copies).
- Add `.bench/` and `runs/` to `.gitignore` (credentials copies live in `.bench/`).
- Haiku-based leak tests are model-dependent but marker-based (secret words), so the verdicts are robust.
