"""runs/results.csv (one row per episode) and the per-(client, model, effort, task) summary table.

Token definitions: Claude total = input + output + cache_read + cache_creation (Anthropic reports them disjoint);
Codex total = input + output (cached_input is a subset of input, reasoning a subset of output).
"""
from __future__ import annotations

import csv
import math
import statistics
from collections import OrderedDict
from pathlib import Path

CSV_COLUMNS = [
    "run_id", "agent_started_at", "client", "model", "model_resolved", "effort", "task", "seed", "profile",
    "interactive", "allow_bash", "harness_sha",
    "success", "end_reason", "runner_stop_reason", "time_to_success_s", "first_judge_success_s", "episode_time_s",
    "wall_time_s", "n_actions", "n_rejected", "n_grasp_attempts", "n_finish_attempts", "n_guarded_stops",
    "n_server_tool_calls", "n_agent_tool_calls", "n_robot_tool_calls", "n_other_tool_calls",
    "num_turns", "input_tokens", "output_tokens", "cache_read_tokens", "cache_creation_tokens", "reasoning_tokens",
    "total_tokens", "cost_usd", "agent_exit_code", "integrity_ok", "integrity_flags", "run_dir",
]


def result_to_row(r: dict) -> dict:
    u = r.get("usage") or {}
    integ = r.get("integrity") or {}
    ntc = r.get("n_tool_calls")
    row = {k: r.get(k) for k in CSV_COLUMNS}
    row.update({
        "n_server_tool_calls": sum(ntc.values()) if isinstance(ntc, dict) else ntc,
        "num_turns": u.get("num_turns"), "input_tokens": u.get("input_tokens"), "output_tokens": u.get("output_tokens"),
        "cache_read_tokens": u.get("cache_read_tokens"), "cache_creation_tokens": u.get("cache_creation_tokens"),
        "reasoning_tokens": u.get("reasoning_tokens"), "total_tokens": u.get("total_tokens"),
        "cost_usd": u.get("cost_usd"),
        "integrity_ok": integ.get("ok"),
        "integrity_flags": ";".join(f"{k}:{v}" for k, v in sorted((integ.get("flags") or {}).items())),
    })
    return {k: ("" if v is None else v) for k, v in row.items()}


def append_csv(path: Path, row: dict) -> Path:
    """Append one row; if the existing header differs (schema change), rewrite the file with the column union."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file() or path.stat().st_size == 0:
        cols = list(CSV_COLUMNS) + [k for k in row if k not in CSV_COLUMNS]
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerow(row)
        return path
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        header = list(reader.fieldnames or [])
        old_rows = list(reader) if any(k not in header for k in row) else None
    if old_rows is None:
        with path.open("a", newline="") as f:
            csv.DictWriter(f, fieldnames=header, extrasaction="ignore").writerow(row)
        return path
    cols = header + [k for k in row if k not in header]
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in old_rows:
            w.writerow(r)
        w.writerow(row)
    tmp.replace(path)
    return path


def load_rows(path: Path) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _b(v) -> bool:
    return str(v).strip().lower() in ("true", "1", "yes")


def _f(v) -> float | None:
    try:
        x = float(v)
        return None if math.isnan(x) else x
    except (TypeError, ValueError):
        return None


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def aggregate(rows: list[dict], *, only_clean: bool = False, exclude_interactive: bool = False) -> list[dict]:
    groups: "OrderedDict[tuple, list[dict]]" = OrderedDict()
    for r in rows:
        if exclude_interactive and _b(r.get("interactive")):
            continue
        if only_clean and str(r.get("integrity_ok", "")).strip() != "" and not _b(r.get("integrity_ok")):
            continue
        key = (r.get("client", ""), r.get("model", ""), r.get("effort", ""), r.get("task", ""))
        groups.setdefault(key, []).append(r)
    out = []
    for (client, model, effort, task), rs in sorted(groups.items()):
        succ = [r for r in rs if _b(r.get("success"))]
        tts = [x for x in (_f(r.get("time_to_success_s")) for r in succ) if x is not None]
        out.append({
            "client": client, "model": model, "effort": effort, "task": task,
            "trials": len(rs), "successes": len(succ), "success_rate": len(succ) / len(rs) if rs else 0.0,
            "median_tts_s": statistics.median(tts) if tts else None,
            "mean_actions": _mean(_f(r.get("n_actions")) for r in rs),
            "mean_grasp_attempts": _mean(_f(r.get("n_grasp_attempts")) for r in rs),
            "mean_finish_attempts": _mean(_f(r.get("n_finish_attempts")) for r in rs),
            "mean_tool_calls": _mean(_f(r.get("n_agent_tool_calls")) or _f(r.get("n_server_tool_calls")) for r in rs),
            "mean_wall_s": _mean(_f(r.get("wall_time_s")) for r in rs),
            "mean_cost_usd": _mean(_f(r.get("cost_usd")) for r in rs),
            "mean_total_tokens": _mean(_f(r.get("total_tokens")) for r in rs),
            "mean_output_tokens": _mean(_f(r.get("output_tokens")) for r in rs),
            "integrity_issues": sum(1 for r in rs if str(r.get("integrity_ok", "")).strip() != ""
                                    and not _b(r.get("integrity_ok"))),
        })
    return out


def _fmt(v, kind: str = "f1") -> str:
    if v is None:
        return "-"
    if kind == "int":
        return f"{v:.0f}"
    if kind == "k":
        return f"{v / 1000:.1f}k"
    if kind == "usd":
        return f"${v:.2f}"
    return f"{v:.1f}"


def format_table(groups: list[dict]) -> str:
    headers = ["client", "model", "effort", "task", "trials", "success", "median TTS s", "mean actions",
               "mean grasps", "mean finish", "mean tool calls", "mean wall s", "mean cost", "mean tokens", "integrity!"]
    rows = []
    for g in groups:
        rows.append([g["client"], g["model"], g["effort"], g["task"], str(g["trials"]),
                     f"{g['successes']}/{g['trials']} ({100 * g['success_rate']:.0f}%)",
                     _fmt(g["median_tts_s"]), _fmt(g["mean_actions"]), _fmt(g["mean_grasp_attempts"]),
                     _fmt(g["mean_finish_attempts"]), _fmt(g["mean_tool_calls"]), _fmt(g["mean_wall_s"], "int"),
                     _fmt(g["mean_cost_usd"], "usd"), _fmt(g["mean_total_tokens"], "k"), str(g["integrity_issues"])])
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)]
    line = lambda cells: "| " + " | ".join(c.ljust(w) for c, w in zip(cells, widths)) + " |"
    sep = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    return "\n".join([line(headers), sep] + [line(r) for r in rows])


def report(csv_path: Path, *, only_clean: bool = False, exclude_interactive: bool = False) -> str:
    rows = load_rows(csv_path)
    if not rows:
        return f"no rows in {csv_path}"
    groups = aggregate(rows, only_clean=only_clean, exclude_interactive=exclude_interactive)
    notes = ("TTS = time to success (first agent tool call -> judged success), median over successful trials. "
             "Tokens: Claude in+out+cache, Codex in+out. integrity! = trials with hard integrity flags.")
    return format_table(groups) + "\n\n" + notes
