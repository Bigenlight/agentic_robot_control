# Review round 1 — consolidated findings (lead)

Sources: two independent Opus reviewers (R1: control/scenes/judges; R2: harness surface, leakage, eval) and
four live E2E runs (Claude sonnet, effort low; all 4 succeeded: cube_triple task1/task2, tabletop apple_in_bowl /
fruits_in_bowl; traces under runs/). Reviewer experiment scripts: /tmp/claude-1002/s/812225302641/scratchpad/review1/
and review2/ (may be reused to verify fixes).

Lead decisions are marked **DECISION**.

## A. Control (arc/control) — owner: fixer A
- R1-2 [major] After a blocked (non-guarded) move the executor keeps holding the plan's final target: arm presses an
  object with hundreds of N while the agent thinks (UR5e: 364 N, cube sunk 8.3 mm, displaced 1.5 cm on lift). Next
  plan's first-tick velocity feed-forward is computed from the stale held target → 10 mm jolt.
  Fix: when a plan ends with TCP error > ~5 mm (blocked), hold the MEASURED arm qpos (like guarded stop does);
  velocity FF at plan start from the plan's own q_start, not the held target. Report "blocked" in MotionOutcome.
- R1-3 [major, part] Panda redundant joints drift (joint1 ≈ 1.9–2.05, joint3 ≈ −1.6 after many cycles) because the
  nullspace posture gain is weak (ik.py nullspace_gain=0.05) → later in-bounds targets rejected as unreachable /
  "sudden reconfiguration". Fix: stronger posture term / posture-only iterations after convergence, so repeated
  pick cycles stay near the home posture. Verify with ≥30 random agent-like pick/place cycles on both robots.
- R2-M4 [major] Panda: replies report the TCP before the arm settled (6–14 mm differences 1.5 s later in 6/23 moves;
  idle drift in the redundant direction after motions). Find the root cause (servo gains of joints 5–7?
  feed-forward residue? nullspace?) and fix in control; the server will also wait for joint speeds to drop
  (profile settle_joint_speed) before measuring.
- R1-4 [minor] contacts: "holding" true when both fingers touch a FIXED surface (table) → table enters the guarded
  baseline and table contacts are ignored. Require a movable body (body_weldid != 0 / free-joint descendant).
- R1-5 [minor] "left finger" is base −y on the Panda but +y on the 2F-85. **DECISION**: the agent text will not use
  left/right (server prints "one finger" / "both fingers"); contacts may keep the keys but add a count.
- R1-6 [minor] Each move stops ~1 mm short (final IK tolerance 1 mm). Tighten final-waypoint tolerance (~0.2 mm).

## B. Server + agent-facing text (arc/server, arc/harness, harness/template, harness/tasks) — owner: fixer B
- E2E: too-far rejections waste many turns (7/20 and 14/32 motion calls in tabletop runs). **DECISION**: profile
  `action.too_far: clamp` (default): move exactly max_translation_m along the straight line toward the target,
  reply "PARTIAL: target is 0.198 m away; moved 0.150 m toward it (per-call limit); 0.048 m remain — call again"
  (gripper command skipped in that case). `reject` keeps the old behaviour (strict profile).
- E2E: guarded stop on placing skipped `gripper open` although TCP was 1 mm from target. **DECISION**: run the
  gripper command after a guarded contact stop too (say so in the reply); skip it only for clamp-partial moves.
- E2E: Claude issued several motions in one batch (parallel tool calls) without looking at results.
  **DECISION**: profile `action.one_motion_per_turn: true`: a motion tool or finish that arrives less than
  `min_think_s` (0.4 s) after the previous ACTION reply was sent is rejected ("issued before you could see the
  previous result; motions are executed one at a time: look at the last result, then send the next motion"). Does
  not cost an action; observe/probe are never limited. Count `n_batched_rejected` in episode.json.
- R1-3 [major, part] yaw choice: normalize_yaw always picks the equivalent closest to the current yaw, so the wrist
  winds up to its limit. Pick the equivalent (mod pi) that keeps the wrist joint well inside its range (prefer
  near the home wrist angle; still respect max_rotation_rad; if only the other direction is feasible say so with a
  concrete dyaw). Joint-limit/IK rejections should mention `go_home` as a recovery.
- R2-M4: after a motion, wait until arm joint speeds < settle_joint_speed (cap settle_max_s) before measuring; if
  error remains without contact say "still settling" rather than "something may be blocking".
- R2-M3 [major] probe never sees ghost cubes (depth hides them) but hints claim it might. Fix text in
  harness/tasks/cube_triple.md and AGENTS.md: "probe ignores translucent goal markers (returns the surface
  behind); locate a marker with plane_z set to its centre height, or from the top camera". get_task_info may state
  generically that translucent markers are invisible to probe depth.
- R2-M2 [major, part] Judge leakage via files during a run: episode.json rewritten with judge-derived fields
  (first_judge_success_s) as soon as polling sees success; trace.jsonl stores judge success/progress per call.
  **DECISION**: during the episode write NO judge-derived data to disk: keep judge snapshots in memory, write them
  (judge_trace.jsonl + final episode.json fields) only when the episode ends. Admin token: if env ARC_ADMIN_TOKEN
  is set use it and do NOT write admin_token; otherwise (manual runs) keep writing the file.
- R2-m1: get_task_info appends the done-hint unlabeled → label it "Done looks like:".
- R2-m2: rounding: print bounds with 3 decimals; compare distance limits with a 1e-6 tolerance and print 3 decimals.
- R2-m3: MCP move_by dx/dy/dz must default to 0 (template example uses move_by(dz=...)); note min_length must be 3
  everywhere (server requires 3).
- R2-m4: plane_z doc says "plane mode only" but server intersects whenever plane_z is given → fix doc.
- R2-m5: "host used the equivalent yaw ... (= requested + pi)" printed when the agent requested exactly that
  yaw → compare against the requested value.
- R2-m8: episode ends right after the 200th action so finish is impossible → allow finish after the action budget is
  used up (only further actions are refused).
- R2-m13: "Judge: SUCCESS. Episode over. Stop now."; unreachable-server text must not invite searching for the
  simulator ("The robot is temporarily unreachable; wait a few seconds and retry; if it persists, stop.").
- Tactile text: no left/right (see A).
- Keep docs/CONTRACT.md semantics in sync: list every behaviour change in your final report (lead updates the
  contract).

## C. Scenes (arc/scenes, arc/robots/panda.py|ur5e_2f85.py) — owner: fixer C
- R1-1 [CRITICAL] cube_triple judge: success with the cube still in the gripper (hover 3.5 cm over the ghost, call
  finish → SUCCESS), and polling records first_judge_success while carrying. **DECISION**: success = every cube
  within 0.04 m of its goal AND no cube in contact with the gripper AND all cubes at rest (speed < 0.05 m/s,
  angular small). Keep the raw OGBench criterion in details["ogbench_success"] and progress.
- R1-7 [minor] bowl tips (42°) and stays tilted when the apple lands on the rim (COM 2.8 cm above a ~2 cm foot) →
  judge fails though apple is in the bowl. Lower the bowl COM / widen its effective support so it does not stay
  tilted; re-verify judges.
- R2-M2 (part): cube_triple goals are verbatim OGBench tables with no goal jitter (memorisable). Keep the OGBench
  tables (faithful restore) — no change; the eval will use opaque workspace names. (No action.)

## D. Eval (arc/eval, scripts, README.md, root CLAUDE.md/AGENTS.md) — owner: fixer D
- R2-C1 [CRITICAL] Codex isolation: HOME stays the user's home → 23 personal skills from ~/.agents/skills reach
  every Codex session; sub-agent tools (spawn_agent: can pick other models) present; parse_codex_jsonl ignores
  sub-agent events; model_resolved empty. Fix: set HOME to a clean dir (inside .bench/, not /tmp) in codex_env (verify
  with `codex debug prompt-input` that no user skills remain), flag any sub-agent activity as a hard integrity
  violation, try to disable multi-agent features (report what works), add a preflight check that fails the run if
  skills outside CODEX_HOME appear. Record model_resolved for Codex if available in events.
- R2-M1 [major] capability mismatch: Claude gets file tools only; Codex gets a shell (+ python with numpy/PIL), JS
  exec, sub-agents, no sandbox. **DECISION**: keep defaults but make it explicit and comparable: add a
  `capabilities` column (e.g. "files" vs "files+shell"), `--allow-bash` for Claude parity runs, count shell
  commands for Codex; try `-s workspace-write` for Codex instead of full bypass (verify the robot MCP server still
  works with ONE cheap Codex call; if it breaks, keep bypass and document).
- R2-M2 [major, part] opaque workspace names (random id; mapping only in run_dir), pass the admin token to the server
  via env ARC_ADMIN_TOKEN generated by the runner (server change by fixer B), keep polling /admin/status with it.
- R2-M5 [major] results: add `valid` column (false for server_died / interrupted / API or login errors / zero tool
  calls), copy result_subtype / result_is_error / permission_denials into result.json, add profile + harness_sha +
  model_resolved to report grouping, add judge progress column; report filters invalid rows by default.
- R2-M6 [major] process hygiene: handle SIGTERM/SIGHUP like SIGINT, children die with the parent
  (prctl PR_SET_PDEATHSIG via preexec or a watchdog), bench scripts stop on exit code 130.
- R2-m9: strip all inherited CLAUDE_* env vars (CLAUDE_PID, CLAUDE_EFFORT=xhigh) from the agent env (then set ours);
  SimServer._req must bypass proxies like SimClient.
- R2-m10: harness_sha must cover everything the agent sees: template, task hints, arc/harness/client.py tool docs,
  arc/server/tools.py, scene instruction/description text, and the profile.
- R2-m11: agent_events.jsonl stores base64 images (~1.6 MB/call) → strip image data (replace with a placeholder
  noting size/label) while writing or right after the run.
- R2-m12: --dry-run should show the actual Codex binary; update README/bench_codex.sh: the 0.169 catalogue lists
  gpt-6.1-sol, gpt-6-astra, gpt-6-sol (verify with a cheap call which slugs are accepted for this login).
