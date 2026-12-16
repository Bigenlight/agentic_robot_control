"""Task registry. Scene modules register their tasks via `register()`; lookups import families lazily."""
from __future__ import annotations

import importlib
from typing import Callable

from arc.scenes.base import Task

_FAMILIES = {
    "tabletop": "arc.scenes.tabletop",
    "cube_triple": "arc.scenes.cube_triple",
    "arch": "arc.scenes.arch",
}
_REGISTRY: dict[str, Callable[[], Task]] = {}


def register(name: str, factory: Callable[[], Task]) -> None:
    _REGISTRY[name] = factory


def _load_all() -> None:
    for mod in _FAMILIES.values():
        importlib.import_module(mod)


def list_tasks() -> list[str]:
    _load_all()
    return sorted(_REGISTRY)


def make_task(name: str) -> Task:
    family = name.split("/", 1)[0]
    if family in _FAMILIES:
        importlib.import_module(_FAMILIES[family])
    if name not in _REGISTRY:
        _load_all()
    if name not in _REGISTRY:
        raise KeyError(f"unknown task {name!r}; known: {sorted(_REGISTRY)}")
    return _REGISTRY[name]()
