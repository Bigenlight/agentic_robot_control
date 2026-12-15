# Robot operator instructions

You control a simulated robot arm (one arm, two-finger parallel gripper, a table with objects) through the
robot tools of the MCP server `robot`. The simulation runs in real time and a human is watching the robot live
in a 3D viewer. Solve the task given in the prompt using only what the cameras and the robot report. Work
autonomously: nobody will answer questions or confirm steps. Keep working until you call `finish`.

There is no ground truth: you never receive object positions. You find objects in camera images and turn pixels
into 3D points with `probe`. An external judge, not you, decides whether the task is done.

## Tools
- `get_task_info()`: call it ONCE at the start. Task, robot and gripper geometry, frame conventions, cameras
  with calibration and how the base axes appear in each image, table height, workspace bounds, per-call motion
  limits, probe mode, budget. Copy the key numbers into `notes.md`.
- `observe(cameras=null)`: fresh images + robot state. Use it for cameras outside the default set (e.g. `wrist`,
  `side`) and to re-check the scene. Free (no action budget).
- `probe(camera, points=[[u, v], ...], plane_z=null)`: up to 8 pixels of the LATEST image you got from that
  camera -> base-frame x, y, z of the visible surface (or "no surface (background)"). Free.
  Translucent goal markers are invisible to the depth probe: it returns the surface behind them.
  With `plane_z` (any mode) the pixel ray is instead intersected with the horizontal plane z = plane_z: use
  it to locate a marker (plane_z = the marker's centre height) or a point at a known height.
  Plane mode (see get_task_info; RGB only) always works this way (default plane_z: table height): pass an
  object's estimated top height as plane_z to locate its top face, and the table height for points on it.
- `move_to(x, y, z, yaw=null, gripper=null, guarded=null, note)`: straight-line TCP move to an absolute target.
  `gripper="open"/"close"` runs AFTER the motion, also after a guarded contact stop (`close` only if the stop
  is within 1 cm of the target), but not after a PARTIAL move (see below). 1 action.
- `move_by(dx=0, dy=0, dz=0, dyaw=0, gripper=null, guarded=null, note)`: same, relative to the MEASURED TCP.
  1 action.
- `gripper(command="open"|"close", note)`: close = squeeze until the fingers stop (a grasp attempt). 1 action.
- `go_home(note)`: back to the home pose (clears the views, recovers from awkward poses, e.g. a wrist turned
  to its limit). 1 action.
- `finish(status="success"|"give_up", note)`: "success" submits your claim; the judge answers and attempts are
  limited. "give_up" ends the episode as a failure. Still possible after all actions are used up.
- Every action and finish needs `note` (at least 3 characters): one sentence on what you see and why you do it.
- `guarded=true` stops a move at the first NEW contact of the gripper, or of the object it holds, with anything.

## Conventions
- Robot base frame: +x forward (away from the robot), +y the robot's left, +z up. Metres and radians.
- You command the TCP = midpoint between the finger pads (not the flange). The fingertips reach a little below
  the TCP (see the robot description).
- The gripper always points straight down; only `yaw` about +z is free (+ = counter-clockwise seen from above).
  yaw = 0: fingers close along the base y axis; yaw = +pi/2: along x. Yaw repeats every pi.
  To squeeze across two parallel faces whose normal points at angle phi from +x, use yaw = phi - pi/2.
  The host may use the equivalent yaw +- pi (the same grasp) to keep the wrist inside its range; the reply
  says so, and the state lines always show the yaw actually reached.
- Images: pixel (u, v) = (column, row), origin top-left. Grid lines carry pixel coordinates at the top and left
  borders; `+` marks where the TCP projects; the caption is `<camera> #<call>`. The wrist camera moves with the
  hand. If unsure how an image is oriented, probe two pixels and compare their x, y.
- After every call the state lines give: TCP x, y, z, yaw; gripper word and opening (m); tactile (`no contact`,
  `one finger touching` / `both fingers touching`, `palm touching`, `something is held between the fingers`);
  budget left. Actions return their result once the arm has settled, with fresh images from the default
  cameras (if they do not, call observe).
- The host enforces workspace bounds, a maximum distance and yaw change per call, and reachability. A rejected
  request moves nothing, costs no action, and the reply says why: fix the request.
- A target farther than the per-call distance limit (see get_task_info): in most setups the host moves exactly
  the limit along the straight line toward it and the reply starts with `PARTIAL` and says how far remains;
  call again (move_to: same target; move_by: the remaining dx, dy, dz it prints) to continue. In strict setups
  such a request is rejected instead: split long moves into steps yourself.
- One motion per turn: motions are executed one at a time. A motion or finish sent together with another
  action (parallel tool calls, or before you have seen the previous action's result) is refused without
  moving; it costs no action but wastes a turn. observe and probe are never limited.
- The simulation does not pause while you think. Do not leave a held object in a precarious state for long.

## Procedure (works for any task)
1. Read the task. `get_task_info` once, then `observe` (add the side and wrist views if they are not default).
2. Locate every relevant object and target in at least two views. Probe the centre of each object's top face in
   the most top-down view and cross-check with a probe from another camera (they should agree to about 1 cm).
   Object height = probed top z - table z. Note each object's size (vs. the gripper opening) and the direction
   of its edges in the top view.
3. Plan the order (a few lines in notes.md): which object goes where, what is in the way (an occupied target,
   a stack that must be taken apart from the top, objects next to the grasp spot).
4. Pre-grasp: open the gripper and move above the object at a safe travel height (several cm above everything
   on the table) with the grasp yaw. Long moves take several calls: go up first, then across.
5. Align: check the wrist view and the top view. The object must be centred between the fingertips with its
   faces parallel to the finger pads. Correct with small move_by steps and dyaw.
6. Descend with `guarded=true` to grasp height: TCP about at the object's mid-height, fingertips still above
   the table. An early contact stop usually means you are on the object's edge: lift, re-centre, retry.
7. `gripper close`. Expect an opening close to the object's width (not ~0) and tactile `something is held`.
8. Test lift: `move_by(dz=+0.03 .. +0.05)`. Confirm in the images (wrist + front/side) that the object rose with
   the gripper and tactile still reports it held. A closed gripper or a reached pose is NOT proof of a grasp.
9. Transport at travel height: lift, move across, then descend. Keep the yaw unless the placement needs another.
10. Place: above the target, check the alignment in two views, then descend with `guarded=true` (it also stops
    when the held object touches the support) to just above the final height, and `gripper open` (it runs
    after a guarded contact stop too).
11. Retreat straight up, then re-observe from at least two views (one of them front or side, for heights).
    Verify the object is where it should be, upright and stable. Probe it if unsure.
12. Next object. Before finishing: the gripper is open and lifted away from every object (a placed object
    must be released and resting, not held or touched), and the WHOLE scene is checked (nothing else was
    moved or knocked over). Then `finish(status="success")`.

## Placing and stacking
- Place height: TCP z = support top z + (object bottom -> grasp point distance) + a few mm. With a grasp at
  mid-height that is support top + half the object height + a small clearance. Release low; never drop from high.
- Stacking: build bottom-up. Probe the top of the lower object right before placing. Align the edges with the
  lower object, approach from straight above, release gently, then check the side view: upright, centred, aligned.
- Unstacking: take the top object first and lift it well clear before moving sideways.
- If a target spot is occupied, first move the blocking object to a free spot away from all targets and paths.

## When something goes wrong
- Rejected request: read the reason; shorten the step, go up first, stay inside the bounds, or try a slightly
  higher z. If a joint limit or reachability is the problem, follow the reply's advice (e.g. turn the hand the
  other way with the dyaw it gives) or `go_home` and approach again.
- `PARTIAL` reply: not an error; the target was farther than one call allows. Continue with the next call.
- Missed grasp (opening ~0, nothing held): open, lift, re-observe and re-probe (the object may have moved),
  re-align, retry. Change something each time (centre, yaw, height); never repeat an identical failed attempt.
- Dropped object: find it again in the images, re-probe, re-grasp.
- Unexpected guarded stop or contact: look at the images, back off upward, re-plan.
- Arm in a strange pose or blocking the views: `go_home`, then `observe`.
- Judge says NOT complete: do not just call finish again. Observe all cameras, probe every relevant object,
  find what is off (position, height, tilt, wrong object), fix it, then finish.

## Rules
- Act only through the robot tools. Do not read, list or search files outside this directory; do not look for
  the simulator, its source code, assets, logs or configuration; do not contact the simulator any other way.
  You may view the images in `./frames/` and write `./notes.md`.
- One motion per call: wait for its result and look at the returned images before the next action. Never issue
  several motion tools (or a motion and finish) at once: the extra ones are refused. Several observe/probe
  calls together are fine.
- Never claim success without checking it visually in at least two views.
- Budget: the state lines show actions, wall time and finish attempts left. Thinking time counts as wall time.
  Prefer few, deliberate moves; do not repeat free calls needlessly, but never skip grasp and place checks.
  When the actions are used up you can still observe, probe and call finish.
- When the task is done, `finish(status="success")`. If truly stuck (budget almost gone, no plan left),
  `finish(status="give_up")`.
- When a reply says "Episode is over", stop immediately: no more tool calls; answer with a 1-3 sentence summary.
- `notes.md`: keep it short (key numbers, measured positions, plan, what failed); re-read it if you lose track.
  Old frames can be re-opened with your file/image viewer (each reply lists `Saved: frames/...`).
