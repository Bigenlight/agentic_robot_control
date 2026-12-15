# Third-party assets in `assets/tabletop/`

Everything in this folder was copied (not symlinked) from local checkouts on 2026-12-15. Files are
unmodified copies; all adaptations (scaling, masses, render groups, contact parameters, the added TCP
site / wrist camera / gripper tuning) are applied in code by `arc/robots/panda.py` and
`arc/scenes/tabletop.py`.

## `panda/` — Franka Emika Panda (MuJoCo Menagerie)

- Source: `mujoco_menagerie/franka_emika_panda/` (https://github.com/google-deepmind/mujoco_menagerie):
  `panda.xml`, `assets/*` (all 67 meshes referenced by `panda.xml`), `README.md`, `LICENSE`.
- License: **Apache License 2.0** (see `panda/LICENSE`). Original meshes (c) Franka Emika / Franka Robotics,
  converted and packaged by the MuJoCo Menagerie authors.

## `objects/` — RoboCasa kitchen objects (Objaverse subset)

- Source: RoboCasa (https://github.com/robocasa/robocasa), `robocasa/models/assets/objects/objaverse/`,
  which redistributes the NVIDIA dataset
  `nvidia/PhysicalAI-Robotics-Manipulation-Objects-Kitchen-MJCF`
  (https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Manipulation-Objects-Kitchen-MJCF), meshes
  derived from Objaverse (https://objaverse.allenai.org/).
- License: **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/) — RoboCasa README, section
  "License": "Assets and Datasets: CC BY 4.0" (RoboCasa code itself is MIT). Attribution: RoboCasa team,
  NVIDIA, and the Objaverse creators of the individual scans. Check the dataset card before
  redistributing outside this project.
- Only the files referenced by each `model.xml` were copied (`model.xml`, `visual/*.obj`,
  `visual/image0.png`, `collision/*.obj`); each folder has a `SOURCE.txt`.

| folder | RoboCasa source |
|---|---|
| `objects/apple` | `objaverse/apple/apple_4` |
| `objects/lemon` | `objaverse/lemon/lemon_12` |
| `objects/orange` | `objaverse/orange/orange_5` |
| `objects/banana` | `objaverse/banana/banana_6` |
| `objects/can` | `objaverse/can/can_6` |
| `objects/bowl` | `objaverse/bowl/bowl_3` |
| `objects/plate` | `objaverse/plate/plate_15` |
| `objects/mug` | `objaverse/mug/mug_1` |
| `objects/cereal_box` | `objaverse/boxed_food/boxed_food_4` |

## `textures/` — RoboCasa tileable textures

- Source: `robocasa/models/assets/textures/`; license as RoboCasa assets (**CC BY 4.0**).

| file | RoboCasa source |
|---|---|
| `textures/table_wood.png` | `textures/wood/wood_grain_2.png` |
| `textures/floor_tiles.png` | `textures/tiles/black_square_tiles.png` |
| `textures/wall_plaster.png` | `textures/cream-plaster.png` |
