"""Per-run logging: trace.jsonl, the exact PNG frames the agent saw, episode.json, judge_trace.jsonl, admin_token.

Layout of `<run_dir>`:
    trace.jsonl                 one JSON row per tool call (NO judge data: it is written while the episode runs)
    judge_trace.jsonl           privileged judge snapshots (one per tool call + polled success flips), written
                                only when the episode has ended (nothing judge-derived is on disk mid-episode)
    frames/<call:04d>_<label>.png   every image returned to the agent, byte-identical to what was sent
    episode.json                current episode summary, rewritten (atomically) after every call; the
                                judge-derived fields are filled in only when the episode ends
    episodes/<episode_id>.json  archived summaries of episodes ended by an admin reset
    admin_token                 secret for the /admin/* endpoints (mode 0600); NOT written when the token
                                comes from the environment (ARC_ADMIN_TOKEN)
"""
from __future__ import annotations

import json
import math
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np


def to_jsonable(obj: Any) -> Any:
    """Recursively convert numpy scalars/arrays, tuples, sets and Paths into JSON-serialisable values.
    Non-finite floats become None so that the files stay strict JSON."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return to_jsonable(obj.item())
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    if obj is None or isinstance(obj, (str, int, bool)):
        return obj
    return repr(obj)


def dumps(obj: Any, **kw) -> str:
    return json.dumps(to_jsonable(obj), **kw)


class TraceWriter:
    """Thread-safe writer for everything under `run_dir`."""

    def __init__(self, run_dir: str | os.PathLike):
        self.run_dir = Path(run_dir).resolve()
        self.frames_dir = self.run_dir / "frames"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._trace = open(self.run_dir / "trace.jsonl", "a", buffering=1, encoding="utf-8")

    def write_admin_token(self, token: str) -> Path:
        path = self.run_dir / "admin_token"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as fh:
            fh.write(token)
        return path

    def save_frame(self, call_index: int, label: str, png: bytes) -> str:
        """Write one PNG and return its path relative to run_dir (what goes into the trace row)."""
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)
        rel = f"frames/{call_index:04d}_{safe}.png"
        (self.run_dir / rel).write_bytes(png)
        return rel

    def append(self, row: dict) -> None:
        line = dumps(row, ensure_ascii=False)
        with self._lock:
            self._trace.write(line + "\n")

    def append_judge_rows(self, rows: list[dict]) -> None:
        """Append privileged judge rows to judge_trace.jsonl (call only after the episode ended)."""
        if not rows:
            return
        text = "".join(dumps(r, ensure_ascii=False) + "\n" for r in rows)
        with self._lock:
            with open(self.run_dir / "judge_trace.jsonl", "a", encoding="utf-8") as fh:
                fh.write(text)

    def _write_json_atomic(self, path: Path, obj: dict) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)

    def write_episode(self, episode: dict) -> None:
        with self._lock:
            self._write_json_atomic(self.run_dir / "episode.json", episode)

    def archive_episode(self, episode: dict) -> None:
        with self._lock:
            d = self.run_dir / "episodes"
            d.mkdir(exist_ok=True)
            self._write_json_atomic(d / f"{episode['episode_id']}.json", episode)

    def close(self) -> None:
        with self._lock:
            try:
                self._trace.close()
            except Exception:
                pass
