# RoboCasa asset reuse for agentic_robot_control (research notes)

Date 2026-12-15. All paths absolute. `RC` = `/home/theo_lab/robocasa/robocasa/models/assets`.
Env used for tests: `~/miniconda3/envs/robocasa/bin/python` (mujoco 3.3.1), `MUJOCO_GL=egl`.

## 1. Object assets

Source: NVIDIA HF dataset `PhysicalAI-Robotics-Manipulation-Objects-Kitchen-MJCF` (see `RC/objects/README.md`). Fully downloaded locally, nothing to fetch.

| dir | size | categories | notes |
|---|---|---|---|
| `RC/objects/objaverse` | 6.2 GB | 81 | real-scan/Objaverse meshes, 4-23 variants each |
| `RC/objects/aigen_objs` | 13 GB | 153 | AI-generated (text-to-3D), 4-18 variants each |
| `RC/objects/lightwheel` | 1.5 GB | 69 | `FruitBowl001`-style names, tray, pot, pitcher, basket, ... |

Layout (identical for all three): `<src>/<category>/<category>_<N>/{model.xml, visual/, collision/}`
- `visual/model_normalized_0.obj` (+ `_1.obj` for 2-material objects), `visual/image0.png` (and a `material_0.png/jpeg` + `.mtl`, unused by MuJoCo).
- `collision/*.obj`: pre-computed convex pieces (V-HACD style). The model.xml references only a subset; the folder also contains unreferenced duplicates (e.g. apple_0 has 42 files but 16 are used). Do not glob the folder.
- `model.xml` is a standalone `<mujoco>` file: `<asset>` (meshes with `scale`, a `refquat`, texture, material), `<default class="region">`, and `<worldbody><body><body name="object">` holding 1 visual geom (group 1, contype=conaffinity=0), N collision mesh geoms (group 0), and an invisible `reg_bbox` box geom (class region, half-extents = object bbox, useful for size lookup). No joint, no sites, no inertial.
- Meshes are already normalized; real size comes from `scale` in the XML. Origin ~ bbox center, z-up, so a free body at z = surface + half-height rests properly.
- Collision geoms: `friction="0.95 0.3 0.1"` (aigen/most) , `solimp="0.998 0.998 0.001" solref="0.001 1"`, `density=100` on both visual and collision geoms.
- Two collision styles: objaverse apple/banana (class `collision`, rgba `0.5 0 0 0.5`, visible in group 0!) vs aigen/others (rgba alpha 0).

Convex-piece counts: 1-16 for most small items (apple 10-16, banana 4-10, can 1-16, mug/bowl 16, cup 16), plate 32.

### aigen_objs pitfall
All 72 aigen variants I scanned (apple, banana, can, mug, bowl, plate, cup, boxed_food) reference a texture by the absolute path `/home/abhiram03/Desktop/mimicgen/.../ceramic.png`, which does not exist here; `MjModel.from_xml_path` on aigen apple_0 fails with `Error opening file ...ceramic.png` (verified). Prefer **objaverse** objects, whose textures are relative and always present. Not verified which aigen variants are clean; check `texture file=` starts with `visual/`.

### Recommended candidates (all objaverse, relative textures, load OK, convex collision, <4 MB)

Bbox = full extents in metres (from `reg_bbox`); `N col` = number of collision meshes. Directory prefix `RC/objects/objaverse/`.

| object | dir | N col | bbox (m) | size on disk | mesh `scale` | comment |
|---|---|---|---|---|---|---|
| apple (red) | `apple/apple_22` | 10 | .069x.066x.070 | 3.7 MB | 0.07 | verified render, good |
| apple | `apple/apple_18`, `apple_13` | 10/11 | ~.07 | ~1-3 MB | | alternates |
| banana | `banana/banana_6` | 7 | .077x.178x.033 | 3.0 MB | 0.18 | verified render, nice yellow |
| banana | `banana/banana_3` (4 col), `banana_8`, `banana_15` | | .06-.1x.18 | <3 MB | | alternates; avoid banana_19/20 (odd texture look in contact sheet) |
| soda can | `can/can_4` (4 col), `can/can_15` (2 col, Coca-Cola) | 2-4 | .060x.060x.111 / .056x.056x.10 | 1 MB / ~0.1 MB | 0.11 | can_15 is the lightest, nice texture |
| mug | `mug/mug_9` | 16 | .087x.120x.090 | 0.7 MB | 0.12 | verified (cream/grey); `mug_5` (red), `mug_13`, `mug_1` alternates |
| bowl | `bowl/bowl_2` (dark/red, 2 visual meshes), `bowl/bowl_14` (white+red), `bowl/bowl_12` | 16 | .115-.12 dia x .05-.06 | 0.1-1.5 MB | 0.115 | |
| plate | `plate/plate_20` | 32 | .172x.172x.009 | 0.4 MB | 0.175 | white, thin; `plate_13` also fine |
| small box | `boxed_food/boxed_food_4` (cereal-like box, 32 col), `boxed_food_2` | 32 | .034x.065x.13 | 3.9 MB | 0.13 | has non-trivial `refquat` on the meshes |
| cup | `cup/cup_2..5` (objaverse has only 4) | 16 | .074x.074x.115 | 0.1 MB | | |

Fastest per-category survey: the scripts in the scratchpad (`survey2.py`) parse `model.xml` and print N col / bbox / MB. Contact sheet of the candidates rendered standalone: `/tmp/claude-1002/s/812225302641/scratchpad/sheet.png` (may be cleaned on reboot).

### Collision/mass pitfalls
- Collision meshes are *convex hulls* automatically in MuJoCo (mesh collision always uses the hull), so each piece is convex; bowls/mugs get their concavity from the 16 pieces. Fine for gripping, pieces stay slightly fat.
- **Mass is double counted**: both the visual geom (contype 0) and the collision geoms have `density=100`, and MuJoCo includes all geoms in mass/inertia. Test: apple 0.49 kg, mug 1.47 kg (way too heavy for a Panda finger grasp of 2x20 N). Fix: set `<body ... >` mass override at attach time via python (`m.body_mass`, `m.body_inertia` scaling) or tune density. A clean alternative: `<default><geom density="..."/>` does not override explicit density; edit after compile instead.
- `reg_bbox` geom has contype 0 so it is harmless.
- Group 0 collision meshes with red alpha-0.5 rgba (objaverse `class="collision"`) will show as red blotches on the object if you render group 0. See render pitfall below.

## 2. Surfaces, textures, fixtures

All local, under `RC` (no download):

- Tileable textures `RC/textures/` (521 MB): `wood/` (20: `light_wood_planks.png` 1036px, `warm_wood_grain.png`, `dark_wood_planks.png`, `bamboo.png`, parquets, ...), `marble/` (10, 2048-4096px: `marble_2.png`, `granite_2.png`, `granite.png` is 4096), `tiles/` (17: `white_tiles.png` 2048, `checkers.png`, `marble_tiles.png`), `flat/` (15 flat colours, 600px), `metals/`, `bricks/`, `others/concrete.png`, `prev/*` older ones, plus top-level `ceramic.png`, `cream-plaster.png`, `steel-brushed.png`, `wood-tiles.png`, `red-wood.png`. `window_bkgs/` for backgrounds. Some 16-bit PNG/RGBA - check if a texture looks wrong; the 8-bit RGB ones worked.
- Generative textures `RC/generative_textures/{counter,cabinet,floor,wall}` (1.2 GB, 201 PNGs in counter; names are UUIDs), several 1000-2000px, good for variety/domain randomization.
- Fixtures `RC/fixtures/` (1.4 GB): `counters/counter/model.xml` (box counter with `visuals/marble.png`, `<default class="counter">`), `counters/counter_with_opening`, `cabinets`, `sinks`, `stoves`, `microwaves`, `fridges`, ..., `fixture_registry`. Fixtures are written for robocasa's Python composer (named regions, parameter substitution); not drop-in MJCF. For a clean tabletop, building the table from a box + one of the textures above (as in the test scene) is simpler and renders well.
- `RC/arenas/empty_kitchen_arena.xml` (skybox gradient only); `RC/scenes/` (layout/style yaml, 1.2 MB) are robocasa-specific, not needed.
- robosuite's own textures (28 PNGs, e.g. `light-wood.png`, `ceramic.png`) are in `~/miniconda3/envs/robocasa/lib/python3.11/site-packages/robosuite/models/assets/textures/` as an alternate.

Suggested defaults: table top `RC/textures/wood/light_wood_planks.png` (texrepeat 2 2, used in test) or `marble/marble_2.png` for a countertop; floor `RC/textures/tiles/white_tiles.png`.

## 3. Robot: robosuite Panda vs mujoco_menagerie Panda

| | robosuite 1.5.2 (`.../robosuite/models/assets/robots/panda/robot.xml` + `grippers/panda_gripper.xml`) | menagerie `/home/theo_lab/workspace/mujoco_menagerie/franka_emika_panda/panda.xml` |
|---|---|---|
| arm actuators | 7 raw torque `<motor>`, ctrlrange +-80 (j6/j7 +-12); needs an external controller (OSC / joint impedance) | 7 `<general>` **position servos** (kp 4500/4500/3500/3500/2000x3, kv implied by biasprm), ctrl = joint angle in rad, ctrlrange = joint limits, forcerange 87 (12 for j5-7). Directly driveable, ideal for IK + position targets |
| gripper | separate file; 2 `<position>` actuators (kp 1000, force +-20), finger1 ctrl 0..0.04, finger2 ctrl -0.04..0; damping 100, armature 1, frictionloss 1 | single `actuator8` on a fixed **tendon `split`** (mean of both finger slides), ctrlrange 0..255 -> 0..0.04 m per finger (gain 0.01568 = 100*0.04/255... i.e. 255 = open, 0 = closed), forcerange +-100, plus an equality constraint tying the fingers (symmetric motion). One scalar open/close command |
| joint limits | j1,3,5,7 +-2.8973; j2 +-1.7628; j4 -3.0718..-0.0698; j6 -0.0175..3.7525 (same in both) | same |
| home | `init_qpos` in robosuite python (not in XML) | keyframe `home`: qpos `0 0 0 -1.57079 0 1.57079 -0.7853 0.04 0.04`, ctrl `0 0 0 -1.57079 0 1.57079 -0.7853 255` |
| visuals/collision | OBJ/STL under `meshes/`, `obj_meshes/`, collision groups robosuite style (group 0 collision / 1 visual) | OBJ visual group 2 + STL collision group 3, fingertip box pads, nicely colored materials; Apache-2.0 |
| integrator | | `implicitfast`; relies on armature 0.1 and damping 1 |
| dependency | robosuite loader conventions (`robot.xml` is a fragment, needs mount/mesh path rewrites) | self-contained, pure-mujoco, `scene.xml` shows includes |

**Recommendation: menagerie `franka_emika_panda/panda.xml`.** It is standalone, position-controlled (matches an agent that outputs target joints or Cartesian targets via IK), and the gripper is a single 0-255 scalar. Caveats: `ctrl[7]=255` means open (inverse of what many assume; 0 = closed); with `ctrl=255` finger qpos sits at 0.04 each (8 cm opening); the `hand` body is rotated -45 deg about z (`quat="0.9238795 0 0 -0.3826834"`), so the fingers open along the hand's y axis; the tool point is ~0.1034 m below `hand` origin (finger body z=0.0584 + pad ~0.045). The default grip force is 100 N max; the full-body mass of objects with the density quirk above can slip, so fix masses. Keep `timestep` <= 0.002 (used 0.002 in the test).

Also available: `franka_fr3`, `franka_fr3_v2`, `robotiq_2f85` / `robotiq_2f85_v4` (for a Panda/FR3 + Robotiq swap) in `/home/theo_lab/workspace/mujoco_menagerie/`.

## 4. Tested pure-mujoco scene (works)

Files (in this repo):
- `/home/theo_lab/Downloads/agentic_robot_control/docs/research/robocasa_assets_test_scene.xml`
- `/home/theo_lab/Downloads/agentic_robot_control/docs/research/robocasa_assets_test_run.py`
- render: `/home/theo_lab/Downloads/agentic_robot_control/docs/research/robocasa_assets_test_render.png`

Result: loads with mujoco 3.3.1 (19 bodies, 128 geoms, 103 meshes, nu=8); 500 steps stable (apple z 0.434, banana z 0.415 settle on the table; home pose holds, qpos matches keyframe). EGL offscreen 960x720 render shows wood table, textured apple/banana/mug and the Panda.

### The pattern that worked: `<model>` + `<attach>` with prefix

```xml
<asset>
  <!-- each sub-model resolves ITS OWN relative paths (meshdir, visual/..., collision/...) from its own file location -->
  <model name="panda_model" file="/home/theo_lab/workspace/mujoco_menagerie/franka_emika_panda/panda.xml"/>
  <model name="apple_model" file="/home/theo_lab/robocasa/robocasa/models/assets/objects/objaverse/apple/apple_22/model.xml"/>
  <model name="banana_model" file=".../objaverse/banana/banana_6/model.xml"/>
  <model name="mug_model"   file=".../objaverse/mug/mug_9/model.xml"/>
</asset>
<worldbody>
  <frame pos="0 0 0.40"><attach model="panda_model" body="link0" prefix="panda/"/></frame>
  <body name="apple" pos="0.45 0.15 0.45">
    <freejoint name="apple_free"/>
    <attach model="apple_model" body="object" prefix="apple/"/>
  </body>
  ...
</worldbody>
```

- Prefix makes all names unique: bodies `apple/object`, joints `panda/joint1`, actuators `panda/actuator1..8`, tendon `panda/split`, meshes/textures/materials get the prefix too. So no manual renaming of `model_normalized_0_vis`, `image0`, `reg_bbox` etc. even when 3 objects share those names. Panda actuators, tendon, equality and keyframe-less defaults carry over (keyframes do NOT; set home qpos/ctrl yourself).
- Panda `compiler meshdir="assets"` stays local to the panda model file: no problem. Do NOT `<include>` it; include would make `meshdir` relative to the main file and break. The main file's own `<compiler>` has no meshdir; textures for table/floor use absolute paths (or `texturedir`).
- Free joint: the robocasa `object` body has no joint, so wrap it as above (freejoint on the parent body, attach the `object` body inside it). The attached `object` body is placed at the parent origin (its own pos is empty).
- Mesh `scale` is baked in each model.xml (attach keeps it). `refquat` baked in too. No scale handling needed; to resize objects, edit a copy of the XML.
- Object defaults (`class="region"/"collision"`) work through attach; no conflict between different objects' default classes.
- Use absolute paths in generated XML (the repo at `~/robocasa` is outside the project). For portability, derive them from the `robocasa` package (`robocasa.models.assets_root`) or an env var, or copy the 2-3 object folders into the project (apple_22 3.7 MB, banana_6 3.0 MB, mug_9 0.7 MB) - copy only the referenced collision/visual files.

### Render pitfalls (important)
1. **Hide geom group 0 when rendering** unless you want to see collision shapes: objaverse apple/banana have collision geoms with rgba `0.5 0 0 0.5` in group 0, which paints red patches on the objects (it looked like broken textures at first). The test uses `opt = mujoco.MjvOption(); opt.geomgroup[:] = [0,1,1,0,0,0]` passed as `scene_option=opt` -> shows object visuals (group 1) and Panda visuals (group 2), hides Panda collision (group 3). Consequence: put your own table/floor geoms in group 1 or 2 (done with `group="1"`), else they disappear. For agent cameras in a pure-mujoco setup it is simpler to assign all your scene geoms to group 1/2 and always pass this option.
2. Mass double counting (visual geom + collision geoms both density 100): scale `m.body_mass` / inertia after compile or exclude visuals from mass via... (no per-geom mass exclusion in mjcf; use `<geom ... density="0">` on visual geoms in a modified copy of model.xml, or rescale).
3. aigen models with absolute `/home/abhiram03/...ceramic.png`: avoid or fix texture path.
4. Teardown of `mujoco.Renderer` with EGL printed a harmless `EGLError` on interpreter exit; call `r.close()` explicitly before exit.
5. Menagerie panda: tendon actuator `ctrl=255` = open.
6. Floor tile looked white-ish at distance (texrepeat 6 6 on a 3x3 plane with a bright tile); pick `flat/` or a darker tile if you want contrast.

## 5. Licensing
- `/home/theo_lab/robocasa/README.md` (section License): code MIT, "Assets and Datasets: CC BY 4.0" (https://creativecommons.org/licenses/by/4.0/). `/home/theo_lab/robocasa/LICENSE`: MIT, (c) 2026 the RoboCasa Team; also notes it includes partial MuJoCo implementation (Apache-2.0).
- `RC/objects/README.md` only points to the NVIDIA HuggingFace dataset page (`nvidia/PhysicalAI-Robotics-Manipulation-Objects-Kitchen-MJCF`); there is no per-object license file or per-object author attribution locally (only `genai_final.mp4` in aigen_objs). The objaverse subset is derived from Objaverse (individual scans carry their own CC-BY-family licences on the Objaverse side; the local repo does not list them). Treat all objects as CC BY 4.0: credit RoboCasa/NVIDIA dataset (and Objaverse) in the project README if redistributed; if you only reference them in place (no copying into a published repo), the practical obligation is lower. Verify on the HF dataset card before publishing anything that bundles these assets.
- mujoco_menagerie `franka_emika_panda`: Apache-2.0 (its `LICENSE`, README line 62). Original Franka meshes are (c) Franka Emika/Franka Robotics under that licence.
- robosuite assets: MIT (robosuite repo).
