"""Copy finished runs into a small, shareable folder that can be committed (runs/ itself is gitignored).

    .venv/bin/python -m arc.eval export --label labpc --out results/2026-12-20_codex_labpc [--runs ID ...]

Writes into --out:
  results.csv        one row per episode (same columns as runs/results.csv, run_dir removed, `host` = --label)
  summary.md         the `report` table of these rows
  env.json           machine / package / CLI versions and the git commit at export time
  traces/<run_id>.jsonl   every tool call with arguments and reply text (no images)
  videos/<run_id>.mp4     the run's video.mp4 / replay.mp4 / stopmotion.mp4, if there is one
Agent event logs, prompts, server logs, frames and credentials are NOT copied; the home directory path is
replaced by "~". Compare machines with `python -m arc.eval report --csv results/*/results.csv`.
"""
from __future__ import annotations

import csv
import json
import platform
import shutil
import subprocess
from pathlib import Path

from arc.eval import isolation
from arc.eval.isolation import REPO_ROOT
from arc.eval.report import CSV_COLUMNS, load_rows, report

VIDEO_NAMES = ("video.mp4", "replay.mp4", "stopmotion.mp4")


def _scrub(text: str) -> str:
    return text.replace(str(Path.home()), "~")


def _out(cmd: list[str]) -> str | None:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=20, cwd=REPO_ROOT)
        return p.stdout.strip() or None if p.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def environment() -> dict:
    import mujoco
    env = {"os": platform.platform(), "python": platform.python_version(), "mujoco": mujoco.__version__,
           "git_commit": _out(["git", "rev-parse", "--short", "HEAD"]),
           "git_dirty": bool(_out(["git", "status", "--porcelain"]))}
    for client in ("claude", "codex"):
        b = isolation.resolve_bin(client)
        env[f"{client}_cli"] = None if b.startswith("<") else _out([b, "--version"])
    return env


def export(runs_dir: Path, out: Path, label: str, run_ids: list[str] | None = None, videos: bool = True) -> dict:
    rows = load_rows(runs_dir / "results.csv")
    if run_ids:
        known = {r["run_id"] for r in rows}
        missing = [i for i in run_ids if i not in known]
        if missing:
            raise ValueError(f"run id(s) not in {runs_dir / 'results.csv'}: {', '.join(missing)}")
        rows = [r for r in rows if r["run_id"] in set(run_ids)]
    if not rows:
        raise ValueError(f"no runs to export in {runs_dir / 'results.csv'}")
    (out / "traces").mkdir(parents=True, exist_ok=True)
    n_videos = 0
    for r in rows:
        src = runs_dir / r["run_id"]
        if (src / "trace.jsonl").is_file():
            (out / "traces" / f"{r['run_id']}.jsonl").write_text(_scrub((src / "trace.jsonl").read_text()))
        vid = next((src / n for n in VIDEO_NAMES if (src / n).is_file()), None) if videos else None
        if vid is not None:
            (out / "videos").mkdir(exist_ok=True)
            shutil.copyfile(vid, out / "videos" / f"{r['run_id']}.mp4")
            n_videos += 1
    cols = ["host"] + [c for c in CSV_COLUMNS if c != "run_dir"]
    with (out / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({**{k: _scrub(str(v or "")) for k, v in r.items()}, "host": label})
    (out / "summary.md").write_text(f"# {label}\n\n" + report(out / "results.csv") + "\n")
    (out / "env.json").write_text(json.dumps(environment(), indent=2) + "\n")
    return {"out": str(out), "rows": len(rows), "videos": n_videos}
