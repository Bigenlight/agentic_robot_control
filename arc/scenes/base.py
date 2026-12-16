"""Scene / task contract (owned by the lead; do not change signatures without updating docs/CONTRACT.md).

A Task = a scene (robot + table + objects + cameras + lights) + a randomised reset + a privileged judge.
The judge and anything in JudgeResult.details are NEVER shown to the agent; only the server and the
evaluation runner read them.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import mujoco
import numpy as np

from arc.robots.base import RobotSpec


@dataclass
class CameraInfo:
    name: str              # MJCF camera name in the compiled model (full name)
    label: str             # short label shown to the agent, e.g. "front", "top", "side", "wrist"
    description: str       # one sentence for the agent: where it is and what it looks at
    moving: bool = False   # True for cameras attached to the robot (wrist)


@dataclass
class JudgeResult:
    success: bool                 # task criterion satisfied right now
    progress: float               # 0..1 partial progress (e.g. fraction of objects at goal)
    details: dict = field(default_factory=dict)   # privileged diagnostics (positions, distances, ...)


class Task(ABC):
    """Concrete tasks live in arc/scenes/<family>.py and are registered in arc/scenes/registry.py."""

    name: str                 # registry key, e.g. "tabletop/apple_in_bowl", "cube_triple/task5_stack"
    instruction: str          # natural-language task given to the agent (no coordinates, no privileged info)
    max_finish_hint: str = "" # optional: what "done" looks like, phrased visually (no numbers)
    allow_tilt: bool = False  # True: move_to also takes `tilt` (hand no longer limited to top-down) in this scene

    @abstractmethod
    def build_model(self) -> mujoco.MjModel:
        """Compile and return the full scene model. Must set <visual><global offwidth offheight> >= 1280x960,
        define all agent cameras (see cameras()), and keep collision-only geoms out of the rendered groups
        (render groups 0,1,2 are shown to the agent; put collision-only geoms in group 3)."""

    @abstractmethod
    def robot(self) -> RobotSpec:
        """RobotSpec with full (prefixed) names valid for the model returned by build_model()."""

    @abstractmethod
    def cameras(self) -> list[CameraInfo]:
        """Agent-visible cameras, in display order."""

    def default_cameras(self) -> list[str]:
        """Labels of cameras returned by observe() when the agent does not choose."""
        return [c.label for c in self.cameras()][:3]

    @abstractmethod
    def reset(self, model: mujoco.MjModel, data: mujoco.MjData, rng: np.random.Generator) -> None:
        """Put robot at home (qpos + ctrl targets + gripper open), place objects (randomised with rng),
        set any goal markers, zero velocities, then call mujoco.mj_forward. Must be deterministic given rng."""

    @abstractmethod
    def judge(self, model: mujoco.MjModel, data: mujoco.MjData) -> JudgeResult:
        """Privileged success check. Cheap (called a few times per second by the physics loop)."""

    @abstractmethod
    def workspace_bounds(self) -> tuple[list[float], list[float]]:
        """(lo[3], hi[3]) allowed TCP positions in the ROBOT BASE FRAME. Moves outside are rejected."""

    @abstractmethod
    def table_height(self) -> float:
        """z of the table / work surface in the ROBOT BASE FRAME (used by plane-probe mode and floor guards)."""

    def depth_hidden_geomgroups(self) -> list[int]:
        """Geom groups to HIDE in the depth pass used by `probe` (e.g. translucent goal ghosts, which
        are visible in RGB but must not be hit by the depth probe). Default: none."""
        return []

    def settle_steps(self) -> int:
        """Physics steps to run after reset so objects come to rest before the episode starts."""
        return 300
