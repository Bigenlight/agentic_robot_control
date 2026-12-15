# Related work: LLM/agent harnesses for robot control (survey as of 2026-12-15)

Method note: findings come from WebSearch snippets and WebFetch summaries produced by a small summarizer model, not from reading full PDFs. Numbers are quoted as reported by those fetches. Items marked **(uncertain)** were not confirmed against a primary source. DexHarness (KRAFTON) is deliberately not covered here (see `dexharness.md`).

## 0. What "GPT Skydive" is (resolved)

**Skydive is NOT a robotics release.** It is OpenAI's real-time computer-use interface in ChatGPT.

- Date: 2026-12-14 (launch coverage and an appendix added to the GPT-6.1 Terra safety addendum the same day).
- Sources: https://the-decoder.com/openai-launches-skydive-to-let-chatgpt-control-computers-via-live-video/ ; https://siliconangle.com/2026/12/14/openai-launches-skydive-a-faster-real-time-way-for-chatgpt-to-operate-a-mac/ ; https://www.fastcompany.com/91658001/openai-skydive-ai-model-release ; https://deploymentsafety.openai.com/gpt-6-1-terra
- What it is: ChatGPT sees the screen, moves the pointer, clicks, types, switches apps, by voice or text. Rebuilt "from the ground up": instead of a screenshot loop, it **streams live video of the desktop** to the model, and speech goes in as audio tokens. Reported >10x faster than the previous ChatGPT computer use (17x in reaction time vs GPT-6.1 Terra standard mode); an OSWorld 2.1 task took about 2 min instead of 11. macOS app only at launch; Pro/Business Premium.
- Powered by GPT-6.1 Terra (per the safety addendum). Safety: synchronous two-tier real-time checks that can block actions; pauses before sensitive actions.
- The safety addendum calls it a "harness" and compares it with the Codex harness (alignment evals, e.g. 0% prohibited-action completion on both). Nothing about robots, MuJoCo, or a tool/action schema for physical control.
- Likely source of the user's confusion: the same week's robotics news (GPT-6 Astra driving robots, section 1.2) and the word "harness". Takeaway for us: Skydive's idea (continuous video instead of discrete screenshots) is not available through Codex CLI or the API as far as I found, so our design should assume discrete images per tool call.

## 1. Per-item entries

### 1.1 VIA: Visual Interface Agent for Robot Control (Stanford, Jul 2026) - closest match to our project
- Source: https://www.alphaxiv.org/abs/2607.11119 (arXiv 2607.11119).
- What: off-the-shelf **Claude Code and Codex** drive a manipulator through a browser-based 3D "virtual workspace". The agent perceives only by screenshots; no privileged state. Sim and real (Stretch 4).
- Interface: agent first stages a *virtual target gripper* in the workspace, verifies it visually, then calls `execute_waypoint`. Sim tools (as reported): screenshot, hover, pose readouts; teleport via click, drag, translate, rotate, advance/retreat, toggle, reset; camera orbit/pan/zoom; `execute_waypoint`, `end_episode`. Real robot: observe, hover, `show_approach_axis`, EE teleport/translate/rotate, `gripper_set`, `reset_target`, base navigation, `execute_waypoint`. Exact-angle inputs; tools kept minimal and human-legible.
- Observation: main sim view is a **3D point cloud from RGB-D** plus fixed third-person and wrist feeds. Real robot: 2D head/wrist views (sparse depth); paper says trust the image over the numeric depth readout.
- Image delivery: most action tools return an updated screenshot showing the staged target. Overlays: coloured target gripper, hover crosshair + **3D coordinate readout of the pixel under the cursor**, rotation gizmo, approach-axis line, drag start/end markers, top-down nav map with range rings.
- Verification: virtual "mini-loop" refines each waypoint before execution; after execution the agent observes and replans, keeping trial-and-error off the real robot.
- Metrics (sim, 10 seeds/task): Claude Code Sonnet 5 43.3%, Opus 4.8 65.0%, Fable 5 85.0%; Codex Terra 5.6 38.3%, Sol 5.6 73.3%, Astra 6 100%. Naive baseline without the interface is far lower for mid tiers (reported 6.7%/23.3%/93.3% - mapping to tiers is unclear, **uncertain**). Real: 24/25 episodes with Codex Astra 6. Hardest: T-block (stack two cubes tall). Episode cap 1 h. Avg tool calls per successful episode ~51 (Astra 6) to ~146 (Sonnet 5). API cost per success ~$2.4-3.2 (Codex), ~$5.3-16.3 (Claude Code). Detailed text prompts raised success modestly (Claude Code 62->76%, Codex 68->74%).

### 1.2 ROBOTIS AI Worker + Codex App Server + "GPT-6 Astra" (Nov-Dec 2026)
- Sources: https://discourse.openrobotics.org/t/gpt-6-astra-meets-the-real-world/59268 ; https://docs.robotis.com/technical-story/ai-worker-codex
- What: a harness letting Codex (default model `gpt-6-astra`, effort `low`, tested with Codex 0.163.0) drive a humanoid-ish AI Worker in Gazebo and real, via ROS 2.
- Tools (names as documented): `robot_start`, `robot_observe`, `robot_move(arm,x,y,z,roll,pitch,yaw)`, `robot_gripper(arm,value 0..1)`, `robot_head`, `robot_lift(position_m)`, `robot_base(vx,vy,wz,duration_s)`, `robot_execute_plan(steps<=5)`, `task_complete(reason)`. Action tools also require `request_id` (from latest response) and a `reason` field (observed evidence + purpose). Absolute EE pose in `base_link` frame.
- Observation: RGB from 3 cameras + robot state. Depth/LiDAR existed but were deliberately unused; no object positions or table height provided. Images delivered as part of each tool response (saved observation).
- Safety/verification: harness rejects actions if observation is stale or state drifted (forces fresh `robot_observe`); per-move cap `limits.max_step_m` default 0.1 m; `episode.max_actions`, `episode.max_seconds`; after each command harness compares actual vs target state and returns images + result.
- Findings: smaller max step -> more tokens/time but higher success (more observe-correct cycles); cross-height tasks failed more (height from RGB alone); same instruction gave varied sequences; no feedback during a motion; reasoning effort high vs low: no clear difference. No numeric success rates reported.
- Related: Fortune (2026-11-13) reports an Nvidia study where an Astra-powered agent got 74.8% on a simulated manipulation benchmark vs 51.0% for the best specialized robot model on that leaderboard; interface = camera images + robot info + control interface (benchmark name not given, **uncertain**). https://fortune.com/2026/11/13/openai-disbands-robotics-team-as-its-general-models-start-running-robots/

### 1.3 Anthropic "How Claude performs on robotics tasks" (2026-07-09)
- Source: https://anthropic.com/research/claude-plays-robotics (Frontier Red Team).
- Four control interfaces in MuJoCo: (1) direct (7-D EE motion for Panda), (2) programmatic (`controller(obs) -> action` Python), (3) policy control (commands to a pretrained policy; manipulation uses MolmoAct VLA proposals the model accepts/edits/replaces), (4) RL supervision (model writes reward + trains PPO).
- Observation (manipulation): scene images + gripper force; **no object coordinates**. Optional aids: depth overlay, segmentation, **cursor tool**, crosshair, third-person camera, compass, Gemini text scene description.
- Metrics: LIBERO (40 kitchen tasks, Panda) direct control best 5.5% (Claude Mythos Preview), many 0%. Cursor tool lifted Mythos manipulation on a 10-task subset from 6% to 32%. Third-person camera +10.7 for Mythos, -3.6 for Opus 4.6. Every tested model scored below MolmoAct alone in the VLA-scaffold setup. Direct control needs ~83 Hz vs 0.2-0.4 Hz inference.
- Findings: interface matters as much as model; higher abstraction beats direct control; orientation aids (cursor/compass) helped most, other visual aids ~neutral; extra reasoning little effect.

### 1.4 CaP-X / CaP-Gym / CaP-Bench (ICML 2026)
- Sources: https://arxiv.org/html/2603.22435 ; https://github.com/capgym/cap-x ; project page capgym.github.io.
- What: benchmark for coding agents writing robot programs; varies abstraction, interaction mode, visual grounding. Repo says 39 tasks (Robosuite, LIBERO-PRO, BEHAVIOR); paper says 187 (counts disagree, **uncertain**).
- Interface: Python API with primitives such as `solve_ik()`, `sam3_text_prompt()`, human macros like `stack_objs_in_order()`; motion planning/IK via PyRoki. Perception: SAM3 segmentation, Molmo 2 pointing, OpenCV/Open3D.
- Tiers: S1 privileged state; S2 perception on RGB-D; S3/S4 low-level API (with/without examples); M1 text stdout/stderr feedback; M2 raw RGB feedback; M3 Visual Differencing Module (VLM describes scene change + completion); M4 VDM + examples.
- Findings: success rises with abstraction; no model matched human experts (88.5% single-turn) zero-shot; **raw-image feedback (M2) was worse than text-only (M1), while VLM-generated text diffs (M3) helped.** CaP-Agent0 (training-free: VDM + auto-synthesized skill library of 9 primitives + parallel reasoning) matches/exceeds human code on 4/7 tasks; zero-shot real Franka Panda and AgiBot G1. CaP-RL (GRPO on Qwen2.5-Coder-7B): real Franka cube stack 12% -> 76% (human 84%), cube lift 24% -> 84%.

### 1.5 "Toward Agentic Robotics: harness design for robot-use agents" (arXiv 2611.34778, Nov-Dec 2026)
- Source: https://arxiv.org/abs/2611.34778 (arXiv ID looked odd in search; the abstract page did resolve).
- 470k+ rollouts, 8 sim benchmarks, 6 VLMs, 15 VLA/WAM checkpoints. Most directly "harness engineering" guidance found.
- Findings (from fetched summary): VLMs predict 3D gripper poses poorly even with long reasoning; marking a **2D target point** and delegating to a VLA helps (RoboMME 17.3 -> 51.9%). Missing context/perception looks like reasoning failure; vision-tool outputs computed *before* coding help; accurate depth gives +16.4 points for primitives-only code. In-loop VLM calls stall the robot; run pre-written closed-loop code at control rate and call the VLM on failure guards (semi-online). Templates help weak coders, free-form Python suits strong ones (templates -5.9 Sonnet, -3.0 Opus). X-Harness: evolve closed-loop policy code on 5-40 training episodes, up to +42.8 points. Caveat: VLA-centric; our setting has no VLA.

### 1.6 FAEA: Demonstration-Free Robotic Control via LLM Agents (Jan 2026)
- Source: https://arxiv.org/html/2601.20334
- Unmodified Claude Agent SDK (Opus 4.5) with tools Bash/Write/Read/WebFetch; drives Gymnasium-style `step/reset/check_success/get_obs` with absolute EE Cartesian targets. **Privileged state, not RGB.** LIBERO 84.9% (88.2% coached), ManiSkill3 85.7%, MetaWorld 96%. Retry loop: write script, run, read success signal. Post-hoc trace audit by Claude Code to detect hard-coded coordinates/grid search (useful anti-cheating idea).

### 1.7 Gemini Robotics-ER 1.6 / ER 2 (Apr 2026 / later)
- Sources: https://deepmind.google/blog/gemini-robotics-er-1-6 ; https://aistudio.google.com/docs/robotics-overview
- Model IDs: `gemini-robotics-er-1.6-preview` (deprecated 2026-08-31 per docs), `gemini-robotics-er-2-preview`, `gemini-robotics-er-2-streaming-preview` (Live API).
- Interface: **pointing** as JSON `[y, x]` normalized 0-1000 with labels; bounding boxes, tracking, trajectories; function calling and code execution against your own robot API; success detection from multi-view (overhead + wrist); "agentic vision" (zoom + code) lifted instrument reading 86 -> 93%. Docs give no robot function signatures. Useful as a *perception helper* (2D point from RGB) for a Claude/Codex agent; note the y,x order and 0-1000 scale.

### 1.8 Classic interfaces (background knowledge, not re-fetched; dates approximate)
- **Code as Policies** (Liang et al., 2022): LLM writes Python calling perception APIs and primitives; few-shot prompted; hierarchical code generation.
- **VoxPoser** (Huang et al., 2023): LLM+VLM write code producing 3D affordance/constraint value maps, used by an MPC planner; zero-shot.
- **ReKep** (Huang et al., 2024): VLM proposes keypoint relational constraints as Python functions, solved via optimization; keypoints from DINOv2 + SAM.
- **MOKA** (Liu et al., 2024): mark-based visual prompting; VLM picks among labeled keypoints overlaid on the image, then affordance-to-motion.
- Common lesson: image-space markers or numbered candidates convert hard metric estimation into discrete choice; geometry (depth, IK, planners) is done by code.

### 1.9 MCP servers for robots
- **robotmcp/ros-mcp-server** (https://github.com/robotmcp/ros-mcp-server): MCP over rosbridge WebSocket (topics, services, actions, params, sensor reads); README lists Claude Code and Codex CLI as supported. Tool names, image return path, and versions not confirmed (a listing showed v3.1.0 2026-06-17, **uncertain**). A separate repo `lpigeon/ros-mcp-server` has the same name (confusing).
- **Rongxuan-Zhou/mujoco-mcp-server** (https://glama.ai/mcp/servers/Rongxuan-Zhou/mujoco-mcp-server): 65 tools; includes `sim_load/step/reset`, `render_snapshot`, `render_depth`, `solve_ik` (damped least squares), `scene_map`, `body_aabb`, `compute_placement`, controllers, optional `analyze_scene` (Gemini vision). Developer-oriented sim toolbox rather than an agentic-manipulation harness; Panda not explicitly confirmed. Exposes privileged state (`sim_get_state`, `scene_map`) which we must not offer.
- Others seen in search (unverified): `robotlearning123/mujoco-mcp`, `kevinave/mujoco-arm-mcp` (2-joint, FK only), `ratsbane/panda-mcp` (name only, **uncertain**).
- Hobbyist: Claude Code + skills on myPalletizer 260 M5 (Hackster); blog Claude Code -> ros-mcp-server -> MuJoCo 3-DOF arm (personal experiment).

### 1.10 Other
- Anthropic alignment "Helpful, Honest, and Harmless Robots" (https://alignment.anthropic.com/2026/hhh-robots/): simulated robot with high-level (`pick(knife)`) and low-level harnesses, camera frames; relevant only as another example of tool surface + 100-run repetition protocol.
- RoboHarness-RL (arXiv 2611.32016): agentic RL for VLM manipulation with a "LiteHarness"; PDF unreadable via fetch, details unknown.
- VLMgineer / RobotSmith: VLM tool design; not relevant to our interface.
- Digital-twin scene-construction preprint (Sep 2026, Claude Code + Opus 5): argues unmodified code agents need no embodiment-specific harness (**uncertain**, only seen in a search summary).

## 2. Comparison table

| System | Action granularity | Perception helpers | Observation | Feedback / retry |
|---|---|---|---|---|
| VIA | EE pose waypoints, staged virtually then executed | pixel-under-cursor -> 3D readout, point cloud, approach-axis overlay | RGB-D point cloud + 3rd-person + wrist screenshots | virtual mini-loop, then observe/replan |
| ROBOTIS+Codex | Absolute EE pose (max 0.1 m step), small plans (<=5) | none (depth unused) | 3x RGB + state | stale-state rejection, post-move state check, `reason` field |
| Anthropic robotics | direct 7-D EE / Python controller / VLA / RL | cursor, crosshair, depth overlay, segmentation, 3rd-person cam | RGB (+force); no object coords | in-context retries |
| CaP-X | code (low vs high-level macros) | SAM3, Molmo 2 pointing, Open3D, IK/planner | RGB-D or privileged | stdout, raw RGB, or VLM diff text |
| Harness-design study | code + VLA sub-goals, 2D point targets | depth/vision tools pre-computed | video history | guard-triggered VLM rescue |
| FAEA | code over EE Cartesian targets | none | privileged state | script + success signal |
| Gemini ER | function calls / code over user API | 2D points, boxes, trajectories, success detection | RGB, video | multi-view success detection |
| MuJoCo MCP (Zhou) | sim control, IK, controllers | depth render, scene_map (privileged) | images + state | tool-level |
| Code-as-Policies / VoxPoser / ReKep / MOKA | code / value-map MPC / keypoint constraints / marked keypoints | detectors, SAM, DINO keypoints, overlays | RGB-D | mostly open-loop or re-plan |

## 3. Design recommendations (MuJoCo Panda + parallel gripper, RGB-first, Claude Code and Codex CLI)

1. **Expose one MCP server (stdio) and mirror every tool as a CLI script.** Claude Code and Codex CLI both speak MCP; the CLI mirror (`robot observe`, `robot move ...`) covers environments where MCP is awkward and enables Bash-driven code-style approaches. Keep tool names/schemas identical across both. Caution (**uncertain**): confirm in practice that each client renders MCP image content blocks to the model; if one does not, have the tool also write a PNG path and instruct the agent to open it with its file/image reader. Test this first, since all spatial grounding depends on it.
2. **Action interface: EE-pose primitives with server-side IK, not joints, not raw torques.** Evidence: Anthropic (direct control ~5% best), harness-design study (VLMs bad at raw 3D poses), VIA/ROBOTIS (absolute EE pose works). Suggested tools: `observe(views=[...])`, `move_to(x,y,z,yaw)` (top-down grasp: only yaw free, pitch/roll fixed, keeps the space small), `set_gripper(width|open|close)`, `move_to_pixel(view,u,v,z_offset)`, `pick(view,u,v,yaw)` and `place(view,u,v)` as optional compound macros built from the primitives, `finish(reason)`. Provide both low-level and macro tools; CaP-X shows high-level macros raise success, VIA/ROBOTIS show primitives suffice for strong models. Cap step size and clamp the workspace (ROBOTIS used 0.1 m default; their finding was that smaller steps trade time for success).
3. **Spatial grounding from RGB (most important).**
   - Render a **fixed overhead/oblique camera plus a wrist camera**; always return both in one response. A third-person view helped one model and hurt another in Anthropic's study, so make views selectable and measure.
   - Overlay a **labelled pixel grid** (every 50-100 px, tick labels at the edges) and, optionally, a **projected world-coordinate grid** on the table plane (x/y tick labels in meters). This lets the model read approximate coordinates directly, MOKA/Anthropic-cursor style. Anthropic's cursor/crosshair tool was the single largest reported gain (6% -> 32% on a subset).
   - Provide a **`probe(view,u,v)` tool** (VIA's hover) returning world xyz from depth (deprojection with the known camera intrinsics/extrinsics), plus a marker drawn on the next image. Pixel -> world on the table plane needs only the plane height; with depth also gives object top height (needed for stacking, since ROBOTIS saw height errors from RGB alone). Depth should be server-side only; the model never sees ground-truth poses. Per VIA, add a note to trust the image when depth looks noisy (not needed in sim, but handy).
   - **Draw the commanded target before executing** (VIA's virtual gripper): `preview_move` renders the intended gripper footprint/approach axis on the image; the agent confirms, then calls move. Cheap in MuJoCo (render a ghost geom or 2D overlay) and keeps errors off the sim state.
   - Optional segmentation/detection helper (SAM or a VLM pointing model such as Gemini ER/Molmo) returning numbered candidate masks/centroids as overlays; a discrete "choose marker 3" is easier than free metric estimates (MOKA). Mark this as optional since a purely agent-side estimate must also work.
   - Cube-stacking-specific: ask for a pre-grasp wrist view and a side view to judge alignment and height.
4. **Closed loop per action.** Each action tool returns: new images (with overlays), end-effector pose, gripper opening/width, a boolean `reached` and contact/force flag, and wall-clock/step counters. Reject actions based on stale observations (ROBOTIS) and require a short `reason` string (cheap audit trail). CaP-X suggests text summaries of changes help more than raw images alone; consider returning a short auto-generated *text* delta (gripper holding something? width after close, EE height) alongside images, computed from proprioception rather than privileged object poses.
5. **Success without privileged poses for the *agent*, privileged for the *judge*.** The environment judge may read true cube poses to score (stack of 3, within tolerance, stable for N steps), but must never be exposed through tools. The agent calls `finish(reason)`; success is computed by the judge, not self-reported. Also log whether the agent's self-claim matches the judge (false-finish rate). FAEA's trace audit for hard-coded coordinates is worth copying if Bash/code is allowed: forbid importing sim internals and sandbox the filesystem so agents cannot read the MJCF or state directly (a code-capable agent will otherwise find it).
6. **Metrics to log per episode:** success (judge), wall-clock time (separate model-thinking time from sim time), number of tool calls, number of motion attempts, number of re-grasps, number of observation calls, tokens and cost, collisions/drops, reasons for failure (taxonomy: perception, planning, grasp, stack alignment, timeout). Follow VIA: report average tool calls and cost only over successes, and also report counts for failures; use a wall-clock cap (VIA 1 h) plus an action cap (ROBOTIS `max_actions`). Use >=10 seeds per task with randomized cube positions/colors/yaw (VIA: 10 seeds), and report per-model-and-client results. Repeat runs since ROBOTIS saw high run-to-run variance.
7. **Prompting.** VIA reports detailed task prompts help modestly (Claude Code 62 -> 76%). Give a short system prompt describing camera frames, grid conventions, axis directions, units, gripper semantics, and a stacking recipe (grasp from above, approach-hover-descend, release slightly above target, verify from side view). Keep Claude Code and Codex prompts identical aside from tool-discovery differences (e.g. `CLAUDE.md` vs `AGENTS.md`).
8. **Things to avoid:** forcing continuous/real-time control (inference is 0.2-0.4 Hz per Anthropic); returning only raw images without any coordinate aid; exposing `scene_map`/state tools like the general MuJoCo MCP does; relying on reasoning-effort knobs for gains (both Anthropic and ROBOTIS saw little effect, **suggests** low effort is a fine default for speed).
9. **Ablation plan** (cheap, high value): (a) no overlay vs pixel grid vs world grid; (b) with/without `probe` depth deprojection; (c) one view vs two vs three; (d) primitives-only vs with `pick/place` macros; (e) preview-before-move on/off; (f) Claude Code vs Codex. Single-factor changes, same seeds.

## 4. Open questions / uncertainty
- Exact image-return behaviour of MCP tools in Codex CLI vs Claude Code: verify empirically.
- Whether Skydive-style live video becomes available as an API; no evidence found.
- Numbers for models named in VIA/Anthropic/ROBOTIS (Sonnet 5, Astra 6, Mythos, etc.) come from fetched summaries and were not cross-checked against PDFs.
- ROBOTIS/ros-mcp-server tool names for the ROS server were not found.
