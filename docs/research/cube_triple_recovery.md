# Cube-triple recovery report (investigation, 2026-12-15)

## TL;DR
- "Cube triple" = **OGBench `cube-triple`** (UR5e arm + Robotiq 2F-85 gripper, 3 coloured 4 cm cubes, MuJoCo), from the
  `ogbench` 1.2.1 package (`ogbench/manipspace/`: `envs/cube_env.py`, `envs/manipspace_env.py`, `descriptions/`).
- Restoring = copy the `manipspace` description XMLs + meshes (~37 MB) and re-implement ~150 lines (task table, IK
  controller, success check). Pure-`mujoco` standalone is feasible; the only non-trivial dependency is the
  differential-IK controller (`manipspace/controllers/diff_ik.py`) plus the `lie` helper.
- This public version leaves out the survey of local folders; the technical content is unchanged.

## 2. Does it run?  YES
```
MUJOCO_GL=egl python - <<'E'
import ogbench
env = ogbench.make_env_and_datasets('cube-triple-play-singletask-task2-v0', env_only=True)
ob, info = env.reset(seed=0, options=dict(task_id=2))
u = env.unwrapped          # CubeEnv
print(ob.shape)            # (46,)  state obs
img = env.render()         # (200,200,3) uint8, camera 'front'
ob, r, term, trunc, info = env.step(env.action_space.sample())   # r=-3.0 initially, info['success']=False
E
```
Result: reset/step/render OK; model nq=35, nv=32, nu=7, 30 bodies, 28 meshes, timestep 0.002, 25 physics substeps per control step (control 20 Hz), cameras `front`, `front_pixels`. Only noise: a harmless EGL `Renderer.__del__` error at interpreter exit. Rendered frame looked right (UR5e, red/blue/orange cubes; no walls shown since group 3 hidden). (If using the plain `ogbench.make_env_and_datasets` import path, it needs no dataset download with `env_only=True`.)

## 3. Task definition (from `cube_env.py`)
- Observation (states, 46-d): arm joint pos(6)+vel(6), effector xyz scaled `(p-[.425,0,0])*10`, cos/sin yaw, gripper opening*3, gripper contact, then per cube: pos scaled(3), quat(4), cos/sin yaw(2). For an LLM agent, use `info['privileged/block_i_pos']` etc. (raw metres) or render RGB.
- Action: 5-D in [-1,1], relative end-effector control; unnormalised ranges `[0.05,0.05,0.05 m, 0.3 rad yaw, 1.0 gripper-opening delta]` (`action_range = [.05,.05,.05,.3,1.]`). IK (DiffIK) converts target EE pose to 6 joint targets; Robotiq gripper ctrl = 255*opening. Workspace clip: xyz in `[[0.25,-0.35,0.02],[0.6,0.35,0.35]]`.
- Cubes: box half-size 0.02 (4 cm), density 1240, `solref="0.004 1"`, colors i=0 red, 1 blue, 2 orange. Initial cube y-spacing in the XML is `-0.1,0,+0.1` but overwritten at reset by the task init.
- **Success = all three cubes within 0.04 m (3-D Euclidean) of their own goal position** (`_compute_successes`: `np.linalg.norm(obj_pos - mocap_target_pos) <= 0.04`; orientation ignored). Cube i must go to goal i (identity matters; goals are drawn as translucent mocap ghost cubes of same color). Episode terminates on success (`terminate_at_goal=True`), time limit `max_episode_steps=1000` (= 50 s of sim). `success` reported in `info['success']` (post-step). Reward (singletask) = `sum(successes) - 3`.
- `permute_blocks=True` (default) randomly permutes the cube<->(init,goal) assignment each reset (jointly, so the mapping stays consistent); each cube gets +-1 cm xy jitter and random yaw.

### The 5 evaluation tasks (cube-triple, z=0.02 on table, 0.06/0.10 = stack levels)
Coordinates are (x, y, z) in robot-base world frame, metres.
1. `task1_single_pnp` - init [(.35,-.1),(.35,.1),(.50,-.1)] -> goal [(.35,-.1),(.35,.1),(.50,**.1**)]  (move only cube 3, y -.1 -> .1)
2. `task2_triple_pnp` (**default / singletask task2**) - init [(.35,-.2),(.35,0),(.35,.2)] -> goal [(.50,0),(.50,.2),(.50,-.2)]
3. `task3_pnp_from_stack` - init stack at (.425,.2) z=.02/.06/.10 -> goal [(.35,-.1,.02),(.50,-.2,.02),(.50,0,.02)]
4. `task4_cycle` - init [(.35,0),(.50,-.1),(.50,.1)] -> goal [(.50,-.1),(.50,.1),(.35,0)] (rotate positions)
5. `task5_stack` - init [(.35,-.1),(.50,-.2),(.50,0)] -> goal stack at (.425,.2): z=.02,.06,.10 (cube0 bottom, cube1 middle, cube2 top)

Exact code:
```python
elif self._env_type == 'triple':
  self.task_infos = [
   dict(task_name='task1_single_pnp',
        init_xyzs=np.array([[0.35,-0.1,0.02],[0.35,0.1,0.02],[0.50,-0.1,0.02]]),
        goal_xyzs=np.array([[0.35,-0.1,0.02],[0.35,0.1,0.02],[0.50, 0.1,0.02]])),
   dict(task_name='task2_triple_pnp',
        init_xyzs=np.array([[0.35,-0.2,0.02],[0.35,0.0,0.02],[0.35,0.2,0.02]]),
        goal_xyzs=np.array([[0.50, 0.0,0.02],[0.50,0.2,0.02],[0.50,-0.2,0.02]])),
   dict(task_name='task3_pnp_from_stack',
        init_xyzs=np.array([[0.425,0.2,0.02],[0.425,0.2,0.06],[0.425,0.2,0.10]]),
        goal_xyzs=np.array([[0.35,-0.1,0.02],[0.50,-0.2,0.02],[0.50,0.0,0.02]])),
   dict(task_name='task4_cycle',
        init_xyzs=np.array([[0.35,0.0,0.02],[0.50,-0.1,0.02],[0.50,0.1,0.02]]),
        goal_xyzs=np.array([[0.50,-0.1,0.02],[0.50,0.1,0.02],[0.35,0.0,0.02]])),
   dict(task_name='task5_stack',
        init_xyzs=np.array([[0.35,-0.1,0.02],[0.50,-0.2,0.02],[0.50,0.0,0.02]]),
        goal_xyzs=np.array([[0.425,0.2,0.02],[0.425,0.2,0.06],[0.425,0.2,0.10]])),
  ]
```
Note: task1 init cubes 0,1 already at goal; only one pick-and-place needed (easiest). Task 5 (stack) and 3 (unstack) are hardest. Success check ignores yaw, so a stacked cube only needs to be within 4 cm 3-D of the target centre.

## 4. How the scene is built (`manipspace_env.build_mjcf_model`)
Uses `dm_control.mjcf`: `floor_wall.xml` (checker floor, skybox, lights, 4 invisible wall geoms group 3) + `universal_robots_ur5e/ur5e.xml` with `robotiq_2f85/2f85.xml` attached at `attachment_site` + `cube_outer.xml` (defines default class "cube") + 3x `cube_inner.xml` (bodies `object_i` with freejoint `object_joint_i`, mocap body `object_target_i` with non-colliding ghost geom, y offsets `-0.1,0,0.1`) + cameras:
```
front        pos=(1.287,0,0.509)    xyaxes=(0,1,0,-0.342,0,0.940)
front_pixels pos=(1.053,-0.014,0.639) xyaxes=(0,1,0,-0.628,0.001,0.778)
```
Scene statistic center (0.3,0,0.15), extent 0.7, viz global elevation -20 azimuth 180, znear 0.1. Home qpos `[-pi/2,-pi/2,pi/2,-pi/2,-pi/2,0]`. After compile, PD gains are overridden: `gainprm[:,0]=[4500,4500,4500,2000,2000,500]`, `gainprm[:,2]=[-450,-450,-450,-200,-200,-50]`, `biasprm[:,1]=-[4500,4500,4500,2000,2000,500]`. Effector "pinch" site = `ur5e/robotiq/pinch`; gripper opening joint `ur5e/robotiq/right_driver_joint` (opening = qpos/0.8 clipped 0..1). Effector-down rotation quaternion wxyz `[0,1,0,0]`.
Pixel mode (`ob_type='pixels'`, `visual-*` envs) makes the arm 90% transparent and recolors gripper purple; for an LLM vision agent use `ob_type='states'` rendering (camera `front`, opaque arm) or add a camera and keep the arm opaque (`pixel_transparent_arm=False`).

Reset in task mode: first teleports cubes to goal to record goal obs, then resets to init (home arm through `initialize_arm()` which samples a random EE pose above table via IK, z in 0.20-0.35, random yaw), sets mocap ghost cubes at goals.

## 5. Files to copy for a standalone (no ogbench/gym) restore
Source dir: `<site-packages>/ogbench/manipspace/`
Copy into e.g. `agentic_robot_control/assets/cube_triple/` (license: ogbench Apache-2.0; UR5e/2F85 from MuJoCo Menagerie, see their LICENSE files):
- `descriptions/universal_robots_ur5e/` (ur5e.xml, assets/*.obj - 20 meshes, 32 MB, `meshdir="assets"`; LICENSE)
- `descriptions/robotiq_2f85/` (2f85.xml, assets/*.stl, 4.2 MB; the scene.xml/png/README not needed)
- `descriptions/floor_wall.xml`, `cube_outer.xml`, `cube_inner.xml`
- Code to port: `controllers/diff_ik.py` (DiffIKController, depends on mujoco + numpy), `lie/` (SO3/SE3 helpers; or replace with scipy Rotation), `mjcf_utils.py` (attach/get_assets), `envs/cube_env.py` (task table, `initialize_episode`, `_compute_successes`, `post_step` colouring), `envs/manipspace_env.py` (`set_control`, `compute_ob_info`, `post_compilation` gain override, `initialize_arm`), `oracles/markov/cube_markov.py` (+ `markov_oracle.py`) as a scripted reference solver to prove solvability.
Two routes:
1. **Fast & lowest risk**: keep `dm_control.mjcf` composition. `pip install dm_control mujoco numpy scipy` , copy the files above, vendor the code. No gymnasium needed (CustomMuJoCoEnv in `env.py` is the only gym part; `reset`/`step` logic is ~60 lines you can inline).
2. **Pure XML**: generate one flattened MJCF once with ogbench (`mujoco.mj_saveLastXML('scene.xml', env.unwrapped._model)` after `env.reset()`), yielding a 26 KB XML referencing 28 `.obj`/`.stl` meshes (mesh files must sit in the `meshdir`, `mj_saveLastXML` only writes the xml). With that you still need to re-apply the PD gains, mocap goals, cube free-joint setting, and the IK/relative-EE control layer above (or control joints directly with the position actuators, ctrl = joint targets, gripper ctrl 0..255).
Suggested mujoco viewer: `mujoco.viewer.launch_passive(model, data)`; ogbench has `viewer_utils.py` too.

## 6. Useful existing helpers
- Oracle (privileged) solver: `from ogbench.manipspace.oracles.markov.cube_markov import CubeMarkovOracle` - phases:
  above block -> descend -> grasp -> lift to z~0.36 -> above target -> lower -> release -> retreat.
- Gotchas: `terminate_at_goal` ends the episode at success; `max_episode_steps` is a gymnasium TimeLimit (1000); render
  size default 200x200 (pass `width/height` to `gymnasium.make`). Numpy 2.x warnings about Box dtypes are harmless.
