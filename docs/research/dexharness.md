# DexHarness (KRAFTON AI) and the Astranomy / Robocurve lineage: research report

Date of research: 2026-12-15. Legend: **[C]** = confirmed from a fetched source, **[I]** = my inference or recommendation.

## 0. Read this first: what the sources do and do not give us

- Blog: https://www.krafton.ai/blog/dexharness/ (Dec 12, 2026; Jeon, Kim, Lee; KRAFTON AI / Yonsei / KAIST / Ludo Robotics). It carries the banner **"Full paper coming soon"**. [C] There is no arXiv paper, GitHub repo, or released tool source for DexHarness itself. [C] (The page's outbound links are only references, DexBench leaderboard, and author homepages.)
- The page is a ~145 KB HTML file dominated by base64 images. WebFetch returned nothing useful, so I downloaded it with curl and stripped the images and tags. The text below is from that. [C]
- **DexHarness is NOT a Claude Code / Codex CLI harness for a Panda arm.** It controls a *dexterous, two-five-finger-hand* simulated robot with **GPT-6.2 Astra** as the acting model. The coding agent (Claude Opus 5.5) is used *offline* to optimize the harness (prompts and tools), not to run the robot. [C]
- The tool interface, observation format and agent loop that the blog calls the "Base harness" are inherited from **Astranomy** (NVIDIA; the "agentic policy" in the NVlabs/RoboLab repo) and the **Robocurve** public run. These give the implementation detail DexHarness lacks. Section 3 and 4 therefore combine them. Where the DexBench-specific `execute_goal` signature is not public, I say so.
- The dexbench.ai site returned HTTP 403, so DexBench internals (simulator, robot model, exact task list) are unverified. [C]

## 1. What DexHarness is, the problem, the thesis

- Question posed: "Can agentic direct control outperform robot foundation models on dexterous manipulation?" Answered by training the *harness*, not the model weights. [C]
- **Agentic direct control** (their term): a frontier model controls robot end effectors (EEF = end-effector) through tool calls, with no learned grasp/pick-and-place policy. [C]
- Prior evidence they cite: on RoboLab-120, Astra as an agentic policy gets 74.8% vs 36.8% (Cosmos3-Nano-Policy, a world-action model) and 28.0% (pi0.5, a vision-language-action model). But for dexterous hands, other work reports poor results (Galbot: 16.6/100 mean score; HandsOn: 5.2% success with a minimal palm-and-finger interface). Their hypothesis: the failure is the *harness/interface*, not the model. [C]
- Definition: **Agent = Model + Harness + External tools.** Harness = instructions, observation and action interfaces, execution logic, and tools developed inside the harness. [C]
- **Harness training** mirrors weight training: roll out, measure score and traces, a coding agent proposes a revision of programs/prompts, repeat. Named "Meta-Harness" (Lee et al., arXiv 2603.28052: proposer agent reads source, scores and execution traces of all prior candidates through a filesystem). [C]
- Two stages [C]:
  1. **Pre-training** -> `DexHarness`: shared prompts, new reusable tools, extensions to the action interface and execution feedback, learned across DexBench training tasks. Instructions must stay meaningful unchanged on a new task (no task names, object-specific strategies, fixed motion sequences, scene-specific numbers). Some pre-training revisions were made manually from trace analysis.
  2. **Post-training** -> `DexHarness-<Task>`: freeze structure, tools and shared instructions; the coding agent (Claude Opus 5.5) tunes only a task-specific prompt appended to the task description. It may name objects, grasp strategies, action sequences, recovery behaviors, but not scene-specific numbers or demonstrations. 50/50 train/validation split of the training initial states; freeze once the validation success criterion is met; then evaluate on 20 unseen starts.
- Demonstrations from DexBench are used only during harness training (alongside agent traces; the coding agent can compare the agent's behavior with the human strategy). None at test time. [C]
- Concurrent work: Robota-RSI (arXiv 2612.13193) pre-trains, consolidates and post-trains harnesses; reported Opus 5.5 9.1% -> 49.4% on 34 RoboDojo configs. [C, abstract only]

## 2. Architecture and agent-to-robot connection

DexHarness / Base harness [C]:
- "Built on Astranomy's released code: each episode is one conversation, the model makes one action call per turn, it can recall earlier observations and its own notes, and a rejected action is sent back into the same conversation." No planning instructions, task strategies or manipulation tools in the Base harness.
- Loop (Figure 2): Observation (4 cameras + robot state + task, calibration, previous goal, measured feedback) -> frontier model -> `execute_goal` -> inverse kinematics (IK) -> up to 30 control steps -> new observation. "IK handles kinematics, not manipulation strategy."
- Connection mechanism (MCP / CLI / Python) for DexHarness is **not stated**. [C: absent]

Astranomy agentic policy (source for the Base harness) [C, from research.nvidia.com/labs/srl/projects/astranomy/ and NVlabs/RoboLab `policies/ai_native`]:
- The model is driven through a **persistent Codex session** (`@openai/codex` 0.149.1, separate `ASTRA_CODEX_HOME`, `codex app-server` transport in `app_server.py`). Codex manages the model session and proposes actions; **RoboLab validates and executes them and decides termination**.
- Each turn must end with exactly one non-memory "policy-output tool"; it "only proposes an action; the host validates and executes it after the turn."
- Code layout: `run.py`, `client.py` (policy loop), `session.py`/`app_server.py` (model inputs, tools, Codex transport), `prompts.py`, `specs.py`, `droid_joint_target.py`, `coding_workspace.py`, `history_channels.py`. DESIGN.md holds the action contracts.
- Traces: `agent_memory/<policy>/episode_000000/env_000/attempt_000/` with observations, action proposals, host results, JSON-RPC records, usage events; `system_prompt.txt`, `prompt_variant.json`, `options.json`.
- Built-in shell, filesystem, web, MCP, image-view, delegation and code-execution tools are disabled in the benchmark config.

Robocurve run (Inspect Robots 0.58.0 harness; bimanual I2RT YAM arms) [C]: models `gpt-6-astra`, `claude-fable-5`, `claude-fable-5-1`; 20 LLM calls per trial; speed cap 25%; default safety guardrails on; artifacts per run: HTML transcript, mp4, rerun `.rrd`.

## 3. Tool / action interface

### 3a. DexHarness `execute_goal` (DexBench) [C, prose only]
- "specify a wrist pose and five fingertip targets for each hand, together with joint targets for the torso and head when needed."
- Each command runs "up to one second (30 simulation control steps)"; IK maps targets to joint configs; the simulator waits for the model's next response (paused during inference).
- Pre-training added **`expect_touch`**: model specifies expected contacts and the motion **stops when unexpected contact is detected**. Also "visual tools to estimate occluded fingertip positions, anticipate contact, and assess grasp stability" (no signatures given).
- Exact argument names, units, frames: **not published**. Counterpart is Robocurve `move_to`.

### 3b. Robocurve `move_to` (from the transcript system prompt) [C]
```json
{"targets": {"left_x": 0.35, "left_y": -0.08, "left_z": 0.16}, "note": "..."}
```
- Per-arm keys `left_`/`right_` + `x,y,z,yaw,pitch,roll,gripper`; absolute Cartesian EEF targets in each arm's base frame. +x forward, +y left, +z up, metres; yaw/pitch/roll in radians relative to start orientation; gripper 0 (closed) to 1 (open).
- Mandatory `note` (1-2 sentences: what is observed and why this motion). Also `done` and `give_up` tools (both ask "what do you wish you had known from the start").
- System prompt rules: small deliberate motions, re-check observation after each; "Respond with exactly one tool call per turn"; operator feedback lines are trusted; 20-call budget.
- Tool response: "executing move_to over N steps (X.Xs)".

### 3c. Astranomy `execute_eef_target` (RoboLab, Robotiq gripper on DROID Franka-type arm) [C]
- "one COMPLETE absolute target" + 1 to 5 control steps; same target held for each step; **no host interpolation**.
- Safety clamps: translation within **0.05 m** and rotation within **0.35 rad** of the latest measured EEF pose (target rejected otherwise and fed back).
- Units: metres; unit quaternion **wxyz**; gripper explicit boolean. Frame: DROID robot-root, +x forward, +y left, +z up. `ee_pos/ee_quat` describe `base_link` at the flange, **not the fingertip**; the prompt supplies pad-midpoint offset `t_pad=[d,0,0]` interpolated by closure `g`.
- Host IK: local damped least squares per step; position error cap 0.02 m, rotation 0.1 rad, joint increment 0.05 rad/joint; motion "may be smaller"; gripper command applies each step regardless.
- Control 15 Hz (0.0667 s/step), sim paused during inference; per-call completion cap 8,192 tokens.
- `memory_*` tools: retrieve observations, action history, notes from a durable archive; never move the robot. Optional ablation tools: shell, `crop()`, `calculate()`, image inspection.
- Termination only by the environment: "there is no model-controlled done action." Prompt warns: "A gripper command or valid IK result is not proof of grasp or task success."

## 4. Observation interface [C]
- DexHarness: **four RGB camera views** (including left/right **palm cameras**) + calibration, proprioceptive state, previous commanded goal and its **measured result**, remaining task time. **No** ground-truth object positions, depth, segmentation masks, or success signal. No segmentation model or grasp planner. Feedback: the model reported that thin paper gave no force at the finger pads, so visual contact checks were added via the prompt.
- Robocurve: 3 cams (`top_cam`, `left_cam`, `right_cam`, labeled with step number), `state[joint_pos]` (14), `state[eef_state]` (named xyz/gripper), `state[joint_eff]` (14 torques, N*m, may lag one tick), `Instruction:`.
- Astranomy: 3 RGB views (left shoulder, right shoulder, wrist) resized 384x216 in the paper's setup; the repo default is 640 px, JPEG quality 85. Camera intrinsics+extrinsics and gripper geometry in the prompt. Measured state `ee_pos, ee_quat, gripper_pos`; motion feedback (tracking error after each action). Excluded in the agentic repo: subtask progress, score, remaining steps, success metadata.
- Pixel->3D helpers: none supplied in Base; the model estimates positions from images + calibration and corrects after each move (Robocurve narrative: "corrects its estimate of the red block's position").

## 5. Context, prompts, memory, feedback loops
- Task spec = natural-language goal; post-training prompt is **appended to the task description**. [C]
- One conversation per episode; model can recall earlier observations and notes; rejected actions are returned in the same conversation. [C]
- Astranomy history findings (RoboLab 23-task subset): full history (messages, plans, actions, reasoning records, decision-time images) = 100% default; **text-only history 87.0%; visual-only history 56.5%**. Repo notes: native compaction is rejected; exceeding the context window is logged as "incomplete", not failure. [C]
- Developer prompt: "break the task into a short sequence of subgoals", "revise the plan using observed outcomes", "Use shorter segments near contact." [C]
- Verification: after each short segment, fresh views + measured state; DexHarness-Invoice uses a **visual test-lift** (barcode rises with thumb) as grasp evidence when force is absent. [C]
- Pre-training general instructions (physics knowledge): objects can be moved by friction without grasping; two opposing contacts may need a third to prevent rotation; choose grasp by geometry, find accessible grasp regions, reconcile vision with force feedback. [C]
- Post-trained prompt examples: Drink - grasp near top front-to-back, use `expect_touch` to limit pushing neighbors, support from below with other hand; Invoice - slide sheet over bench edge to expose it, check contact visually, pinch with thumb above/fingers below. [C]
- Recovery strategies: no explicit retry machinery is documented beyond re-observing and the model correcting itself. [C: absent]

## 6. Models, metrics, results
Model: GPT-6.2 Astra, medium reasoning effort, frozen. Coding agent for harness optimization: Claude Opus 5.5. [C]
Baselines: FastWAM, RLDX (fine-tuned by RLWRLD on demos from all 15 tasks; numbers from DexBench leaderboard). [C]

| Result | DexHarness side | FastWAM | RLDX |
|---|---|---|---|
| 15 tasks, 300 unseen episodes (Base harness) | 17% (52/300) | 20% | 16% |
| 5 selected tasks avg | 42% | 19.2% | 15.6% |
| Kit-box loading (Base) | 50% | 7% | 6% |
| Utensil (Base) | 15% | 8% | 5% |
| Drawer (Base) | 15% | 0% | 2% |
| Drink retrieval (post-trained) | 70% (14/20; Base 10%) | 39% | 37% |
| Invoice packing (post-trained) | 60% (12/20; Base 0%) | 42% | 28% |

(Figure 1 text lists rows in the order Avg, Kit-box, Utensil, Drawer, Drink, Invoice with values 50/15/15/70/60 for DexHarness; I mapped them to tasks as above, so the exact per-task row assignment is [I] from the text flattening, while the headline 42% avg, 10->70% and 0->60% are stated in prose [C].)
Not reported: time, tokens, cost for DexHarness (full paper pending). From Astranomy [C]: Agentic Policy RoboLab-120 74.8% SR, score 83.6, 13.37 s latency/call, 30.9M tokens (~$36.40) per episode; Direct API EEF 18.56 s/call; inference = 94.9-97.8% of episode time; xhigh effort 74.5% vs medium 72.7% at 2.6x latency, 2.2x cost. Robocurve pricing $10/$50 per M tokens in/out; scoring 0-4 stage rubric by a human.
Caveat from authors: shared pre-training vs post-training contribution not isolated; only 2 tasks post-trained; evaluation is 20 starts/task. [C]

## 7. Tasks, simulators, robots
- DexBench v1.0: 15 tasks, two five-finger hands, wrist + 5 fingertip targets per hand, torso and head joints (humanoid upper body). [C] Simulator name not stated on the blog. [C: absent]
- Named tasks: kit-box loading, utensil, drawer, drink retrieval, invoice packing, parcel handling (qualitative only; quantitative results in the full paper). [C]
- Related: RoboLab-120 (DROID Franka + Robotiq), Robocurve (bimanual YAM, parallel-jaw).

## 8. Failure modes and lessons
- Base harness: drink retrieval - 12 of 18 failures knocked over a neighboring drink; invoice - 20/20 failures (11 timeouts, 9 dropped sheet). [C]
- Astranomy: grasping is the main failure (64.4% of intervention blocks), then wrong target/plan 20.2%; latency dominates. Tools, explicit planning, motion feedback each gave small/no gain; "not clear that Astra benefited from tool use". [C]
- Design principles they push: keep the base interface minimal; learn shared instructions/tools from traces; put task knowledge in a separate prompt; no scene-specific numbers or demos in prompts; check change adoption before measuring success; add contact-safe primitives (`expect_touch`); make observations include measured feedback of the previous command.

## 9. Visualization / human monitoring
- DexHarness page: videos show the four camera views on the left and the model's interpretation + `execute_goal` command on the right, with jump-to-key-decision buttons. No live UI described. [C]
- Robocurve: per-run HTML transcript, mp4, and Rerun `.rrd` recording; a human operator scores runs and can inject "operator feedback" lines. [C]

## 10. Implications for our MuJoCo harness (Panda + parallel gripper, RGB) [I]
1. **Our setting is the easier, better-evidenced one.** Parallel gripper + RGB is exactly Astranomy/Robocurve territory. Use their `execute_eef_target`/`move_to` shape as the template.
2. **Tool surface (minimal, one action per turn):** `move_to(x,y,z, quat_wxyz or yaw/pitch/roll, gripper 0..1, steps 1..N, note)`; plus read-only `get_observation()`/`get_camera(name)`; `memory_*`/notes optional (a plain notes file may suffice for Claude Code). Add `done`/`give_up` only as a *claim*; keep success judged by the sim (Astranomy has no model-controlled done; Robocurve does).
3. **Frames/units in the tool docstring:** metres, robot base frame, +x forward, +y left, +z up, wxyz quaternion; state whether pose is flange or TCP (Astranomy's flange-vs-fingertip confusion is a known trap -> give TCP directly).
4. **Safety in the host, not the model:** per-call clamp (e.g. 0.05 m / 0.35 rad from measured pose), reject with a message returned to the same conversation, workspace bounds, table-collision floor, damped-least-squares IK with per-step caps; short segments near contact. Optional `expect_touch`-style guarded move: stop if contact force/geom contact appears (easy in MuJoCo via `data.contact`).
5. **Blocking, step-limited execution** (sim paused while the agent thinks; 1 s / ~15-30 control steps per call). Return measured final pose, tracking error, gripper opening, contact flag, remaining budget with every call.
6. **Perception:** 2-3 fixed cameras (top/side) + wrist camera, ~384-640 px, with intrinsics/extrinsics given as text; no ground-truth poses. Optional helper tools (crop, pixel->ray/3D using depth or table-plane intersection) are cheap in MuJoCo but Astranomy found little gain; add as ablation. Show the image back after *every* action.
7. **Context:** keep full text + image history if budget allows (text-only history cost ~13 points, image-only ~43). Provide CLAUDE.md/AGENTS.md with embodiment notes, frames, grasp advice (approach above, pre-grasp height, verify by lift test), "a valid IK result is not proof of grasp", and a task file. Keep shared instructions task-agnostic and put per-task hints in a separate appended section (DexHarness' pre/post split).
8. **Verification loop:** after close, do a small test lift and look at the wrist camera; after place, open and retreat, re-image before declaring done.
9. **Logging for harness improvement:** save every observation, action proposal, host result, token usage per episode (Astranomy layout). This enables the Meta-Harness loop: let a *different* coding agent read traces and revise prompts/tools, evaluated on train/val/test initial-state splits.
10. **Metrics:** success rate over N randomized starts (20 per task as in DexBench), calls/episode, wall time, tokens, cost; report incomplete/infra errors separately.
11. **Monitoring:** write an mp4 + per-step HTML transcript (or Rerun) with camera frames, the model's note, and the command; mimics Robocurve/DexHarness videos.
12. **Latency budget:** expect 10-20 s per call; cap calls (20-150) and use medium reasoning effort (xhigh is costly for ~2 pts).

## Sources
- https://www.krafton.ai/blog/dexharness/
- https://openai.robocurve.org/gpt-6-astra/ and transcript https://openai.robocurve.org/gpt-6-astra/runs/transcripts/rig-1_6b47f3c6 (first ~100k chars read)
- https://research.nvidia.com/labs/srl/projects/astranomy/
- https://github.com/NVlabs/RoboLab/tree/main/policies/ai_native (README.md, agentic/README.md, DESIGN.md via raw)
- https://arxiv.org/abs/2603.28052 (Meta-Harness, abstract), https://arxiv.org/abs/2612.13193 (Robota-RSI, abstract)
- Not retrievable: https://dexbench.ai (403); arXiv 2610.26765, 2609.38537, 2609.24170 not read.
Note: WebFetch output is model-summarized, so numbers quoted from non-blog sources should be double-checked against the originals.
