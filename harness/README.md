# The harness: everything the robot-controlling agent gets

The harness is model-independent. The same files go to Claude Code, Codex, or any other agent that can use MCP tools
(Model Context Protocol) or a shell.

| Part | File | How the agent receives it |
|---|---|---|
| Shared instructions (no task names, no scene numbers) | `template/AGENTS.md` | copied into an empty workspace as `AGENTS.md` (read by Codex) and `CLAUDE.md` (read by Claude Code) |
| Hints per task family | `tasks/<family>.md` | appended to the prompt |
| Limits, perception mode, budget | `profiles/*.yaml` | reported by the `get_task_info` tool |
| Robot tools | `../arc/harness/mcp_server.py` (text in `client.py`) | MCP server named `robot`; the same tools as a CLI: `python -m arc.harness.cli` |

The eight tools: `get_task_info`, `observe`, `probe`, `move_to`, `move_by`, `gripper`, `go_home`, `finish`.

Scenes that set `allow_tilt` (the `arch` family) add one parameter, `move_to(..., tilt=)`, so the hand can turn from
pointing down to horizontal. The MCP server reads this from `/health` when it starts; in all other scenes the parameter
does not exist and nothing about it is shown.

## What the agent sees
- RGB images of the default cameras after every action (others with `observe`), camera calibration, and the robot's own
  state (gripper position, opening, touch). Never object positions or the judge's result before `finish`.
- `probe` turns a pixel the agent picked into a 3D point. In the `default` profile it uses the simulated depth image, so
  the setup is "RGB + depth at chosen pixels". In the `strict` profile it uses only camera geometry (no depth), with
  smaller steps (5 cm per call).

## Running it
Normal way, which also isolates the agent and records the result: `python -m arc.eval run --client codex|claude ...`
(see `../AGENTS.md`). `--dry-run` prints the exact prompt, command and MCP settings without starting anything.

Another agent (not Codex or Claude Code), by hand:
1. Start the simulator: `scripts/run_sim.sh cube_triple/task1_single_pnp 0`
2. Make an empty folder OUTSIDE this repo, with `template/AGENTS.md` and an empty `frames/` in it. Start the agent there.
3. Register this stdio MCP server in the agent (replace the two paths):
   ```json
   {"mcpServers": {"robot": {
     "command": "/path/to/repo/.venv/bin/python",
     "args": ["-m", "arc.harness.mcp_server"],
     "env": {"PYTHONPATH": "/path/to/repo", "ARC_SIM_URL": "http://127.0.0.1:8765", "ARC_FRAMES_DIR": "/path/to/folder/frames"}
   }}}
   ```
4. Prompt: the task instruction (`python -m arc.eval list-tasks -v`), then the text of `tasks/<family>.md`, then
   "Use the robot tools; follow AGENTS.md."

The outcome is in `runs/manual_*/episode.json`. Manual runs have no isolation or integrity checks and are not added to
`runs/results.csv`.

## Changing it
Any edit to these files changes `harness_sha`, and results with different values should not be compared directly.
