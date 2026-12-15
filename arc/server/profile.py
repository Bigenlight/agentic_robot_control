"""Harness profiles: `harness/profiles/default.yaml` with a named profile deep-merged on top.

A profile decides what the agent may do (per-call motion limits, speeds) and what it sees (image size,
overlays, probe mode, tactile), plus the episode budget. The server reads it once at start-up.

    prof = load_profile("strict")          # default.yaml <- strict.yaml
    prof.action.max_translation_m          # 0.05
    prof.perception.probe                  # "plane"
"""
from __future__ import annotations

import copy
import sys
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml

PROFILES_DIR = Path(__file__).resolve().parents[2] / "harness" / "profiles"

_ENUMS = {
    ("action", "too_far"): {"clamp", "reject"},
    ("perception", "overlay"): {"none", "pixel_grid"},
    ("perception", "probe"): {"depth", "plane", "off"},
    ("episode", "finish_feedback"): {"binary", "none"},
}


def deep_merge(base: dict, override: dict) -> dict:
    """Return a new dict: `override` merged into `base` recursively (dicts merge, everything else replaces)."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


@dataclass(frozen=True)
class ActionCfg:
    max_translation_m: float
    max_rotation_rad: float
    tcp_speed_mps: float
    max_duration_s: float
    settle_s: float
    gripper_timeout_s: float
    guarded_default: bool
    allow_full_orientation: bool
    too_far: str                 # "clamp": move max_translation_m toward a too-far target (PARTIAL); "reject"
    one_motion_per_turn: bool    # refuse a motion/finish issued < min_think_s after the previous action reply
    min_think_s: float
    settle_max_s: float          # after a motion wait (at most this long) until the arm joints are slow ...
    settle_joint_speed: float    # ... i.e. every arm joint speed < this [rad/s], then measure


@dataclass(frozen=True)
class PerceptionCfg:
    image_width: int
    image_height: int
    overlay: str
    grid_step_px: int
    mark_tcp: bool
    probe: str
    images_after_action: bool
    tactile: bool

    @property
    def grid(self) -> int | None:
        """Grid spacing to draw, or None when the overlay is disabled."""
        return int(self.grid_step_px) if self.overlay == "pixel_grid" and self.grid_step_px > 0 else None


@dataclass(frozen=True)
class EpisodeCfg:
    max_actions: int
    max_wall_time_s: float
    max_finish_attempts: int
    finish_feedback: str
    realtime: bool


@dataclass(frozen=True)
class Profile:
    name: str
    action: ActionCfg
    perception: PerceptionCfg
    episode: EpisodeCfg
    raw: dict  # the merged YAML (for logging / episode.json)


def _resolve(name_or_path: str) -> Path:
    p = Path(name_or_path)
    if p.suffix in (".yaml", ".yml") and p.exists():
        return p
    cand = PROFILES_DIR / f"{name_or_path}.yaml"
    if cand.exists():
        return cand
    known = sorted(x.stem for x in PROFILES_DIR.glob("*.yaml"))
    raise FileNotFoundError(f"unknown profile {name_or_path!r}; known: {known} (or pass a .yaml path)")


def _section(cls, raw: dict, section: str):
    data = raw.get(section) or {}
    names = {f.name for f in fields(cls)}
    unknown = sorted(set(data) - names)
    if unknown:  # tolerate keys added later to the YAML, but make typos visible
        print(f"[arc.server] warning: profile section {section!r} has unknown keys {unknown}", file=sys.stderr)
    missing = sorted(names - set(data))
    if missing:
        raise ValueError(f"profile section {section!r} is missing keys {missing}")
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        v = data[f.name]
        allowed = _ENUMS.get((section, f.name))
        if allowed is not None and v not in allowed:
            raise ValueError(f"profile {section}.{f.name}={v!r} must be one of {sorted(allowed)}")
        if f.type in ("float",):
            v = float(v)
        elif f.type in ("int",):
            v = int(v)
        elif f.type in ("bool",):
            if not isinstance(v, bool):
                raise ValueError(f"profile {section}.{f.name} must be true/false, got {v!r}")
        kwargs[f.name] = v
    return cls(**kwargs)


def load_profile(name_or_path: str = "default") -> Profile:
    """Load default.yaml and deep-merge the named profile (a name in harness/profiles/ or a .yaml path)."""
    with open(PROFILES_DIR / "default.yaml") as fh:
        raw = yaml.safe_load(fh) or {}
    path = _resolve(name_or_path)
    if path.resolve() != (PROFILES_DIR / "default.yaml").resolve():
        with open(path) as fh:
            override = yaml.safe_load(fh) or {}
        raw = deep_merge(raw, override)
        raw["name"] = override.get("name", path.stem)   # never inherit "default" as the name
    prof = Profile(
        name=str(raw["name"]),
        action=_section(ActionCfg, raw, "action"),
        perception=_section(PerceptionCfg, raw, "perception"),
        episode=_section(EpisodeCfg, raw, "episode"),
        raw=raw,
    )
    if prof.action.max_translation_m <= 0 or prof.action.tcp_speed_mps <= 0:
        raise ValueError("profile action.max_translation_m and action.tcp_speed_mps must be > 0")
    if prof.action.min_think_s < 0 or prof.action.settle_max_s < 0 or prof.action.settle_joint_speed <= 0:
        raise ValueError("profile action.min_think_s / settle_max_s must be >= 0 and settle_joint_speed > 0")
    return prof
