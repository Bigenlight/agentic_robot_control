# assets/cube_triple — provenance and licenses

Everything here is copied **unmodified** from the `ogbench` 1.2.1 Python package
(`ogbench/manipspace/descriptions/`, https://github.com/seohongpark/ogbench), which in turn ships
MuJoCo-Menagerie-derived robot descriptions. The scene itself is composed in Python
(`arc/scenes/cube_triple.py`, `arc/robots/ur5e_2f85.py`) with `mujoco.MjSpec`; no file here is edited.

| path | origin | license |
|---|---|---|
| `floor_wall.xml` | OGBench `descriptions/floor_wall.xml` (checker floor, skybox, lights, 4 invisible cube-only walls) | MIT, `LICENSE.ogbench` |
| `cube.xml` | OGBench `descriptions/cube.xml` (= `cube_outer.xml` + `cube_inner.xml`; we read its `cube` default class: 4 cm box, density 1240, solref 0.004) | MIT, `LICENSE.ogbench` |
| `universal_robots_ur5e/ur5e.xml`, `assets/*.obj` (20 meshes), `README.md` | OGBench copy of MuJoCo Menagerie `universal_robots_ur5e` (derived from ROS-Industrial `ur_e_description`) | BSD-3-Clause, `universal_robots_ur5e/LICENSE` |
| `robotiq_2f85/2f85.xml`, `assets/*.stl` (8 meshes), `README.md` | OGBench copy of MuJoCo Menagerie `robotiq_2f85` (derived from ROS-Industrial `robotiq_2f_85_gripper_visualization`) | BSD-2-Clause, `robotiq_2f85/LICENSE` |
| `LICENSE.ogbench` | `ogbench-1.2.1.dist-info/LICENSE` ("Copyright (c) 2024 OGBench Authors") | MIT |

Not copied: the menagerie `scene.xml` files and README preview images (`ur5e.png`, `2f85.png`), which the
READMEs reference but nothing loads.

Task tables, success criterion, PD-gain overrides, camera `front` and arena statistics are re-implemented from
OGBench's `manipspace/envs/cube_env.py` and `manipspace/envs/manipspace_env.py` (MIT, same license file).
