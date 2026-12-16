"""runs/results.csv (one row per episode) and the summary table.

Groups: (client, model, model_resolved, effort, capabilities, profile, harness_sha, task), so runs with a different
harness version, profile, tool set (files vs files+shell) or resolved model are never averaged together.
Invalid trials (valid=False: interrupted, sim server died, API/login/model error, no tool call at all) are left out
unless include_invalid=True; rows written before the `valid` column existed are judged from runner_stop_reason.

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
    "interactive", "allow_bash", "capabilities", "sandbox", "harness_sha", "valid", "invalid_reasons",
    "success", "progress", "end_reason", "runner_stop_reason", "time_to_success_s", "first_judge_success_s",
    "episode_time_s", "wall_time_s", "n_actions", "n_rejected", "n_batched_rejected", "n_partial_moves",
    "n_grasp_attempts", "n_finish_attempts", "n_guarded_stops",
    "n_server_tool_calls", "n_agent_tool_calls", "n_robot_tool_calls", "n_other_tool_calls", "n_shell_commands",
    "num_turns", "input_tokens", "output_tokens", "cache_read_tokens", "cache_creation_tokens", "reasoning_tokens",
    "total_tokens", "cost_usd", "agent_exit_code", "result_subtype", "result_is_error", "permission_denials",
    "integrity_ok", "integrity_flags", "run_dir",
]
INVALID_STOP_REASONS = ("server_died", "interrupted")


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
        "invalid_reasons": ";".join(r.get("invalid_reasons") or []),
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


def load_many(paths) -> list[dict]:
    """Rows of several CSVs (e.g. this machine's runs/results.csv + exported results/*/results.csv). A run that
    appears in more than one file (local + its export) is counted once, from the first file."""
    rows: list[dict] = []
    seen: set[str] = set()
    for p in paths:
        new = [r for r in load_rows(Path(p)) if not r.get("run_id") or r["run_id"] not in seen]
        rows += new
        seen |= {r["run_id"] for r in new if r.get("run_id")}
    return rows


def harness_mismatches(groups: list[dict]) -> list[str]:
    """Tasks whose groups were measured with different harness versions (not directly comparable)."""
    shas: dict[str, set] = {}
    for g in groups:
        shas.setdefault(f"{g['task']} [{g.get('profile') or '-'}]", set()).add(g.get("harness_sha") or "-")
    return sorted(t for t, s in shas.items() if len(s) > 1)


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


def row_valid(r: dict) -> bool:
    """`valid` column if present; older rows: invalid if the runner was interrupted / the server died."""
    v = str(r.get("valid", "")).strip()
    if v:
        return _b(v)
    return str(r.get("runner_stop_reason", "")).strip() not in INVALID_STOP_REASONS


GROUP_KEYS = ("client", "model", "model_resolved", "effort", "capabilities", "profile", "harness_sha", "task", "host")


def _group_value(r: dict, k: str) -> str:
    v = str(r.get(k) or "")
    if k == "capabilities" and not v:   # rows written before the column existed
        v = "files+shell" if r.get("client") == "codex" or _b(r.get("allow_bash")) else "files"
    return v


def aggregate(rows: list[dict], *, only_clean: bool = False, exclude_interactive: bool = False,
              include_invalid: bool = False) -> list[dict]:
    groups: "OrderedDict[tuple, list[dict]]" = OrderedDict()
    for r in rows:
        if exclude_interactive and _b(r.get("interactive")):
            continue
        if only_clean and str(r.get("integrity_ok", "")).strip() != "" and not _b(r.get("integrity_ok")):
            continue
        if not include_invalid and not row_valid(r):
            continue
        key = tuple(_group_value(r, k) for k in GROUP_KEYS)
        groups.setdefault(key, []).append(r)
    out = []
    for key, rs in sorted(groups.items()):
        succ = [r for r in rs if _b(r.get("success"))]
        tts = [x for x in (_f(r.get("time_to_success_s")) for r in succ) if x is not None]
        out.append({
            **dict(zip(GROUP_KEYS, key)),
            "trials": len(rs), "successes": len(succ), "success_rate": len(succ) / len(rs) if rs else 0.0,
            "invalid": sum(1 for r in rs if not row_valid(r)),
            "mean_progress": _mean(_f(r.get("progress")) for r in rs),
            "median_tts_s": statistics.median(tts) if tts else None,
            "mean_actions": _mean(_f(r.get("n_actions")) for r in rs),
            "mean_grasp_attempts": _mean(_f(r.get("n_grasp_attempts")) for r in rs),
            "mean_finish_attempts": _mean(_f(r.get("n_finish_attempts")) for r in rs),
            "mean_tool_calls": _mean(_f(r.get("n_agent_tool_calls")) or _f(r.get("n_server_tool_calls")) for r in rs),
            "mean_wall_s": _mean(_f(r.get("wall_time_s")) for r in rs),
            "mean_cost_usd": _mean(_f(r.get("cost_usd")) for r in rs),
            "mean_total_tokens": _mean(_f(r.get("total_tokens")) for r in rs),
            "mean_output_tokens": _mean(_f(r.get("output_tokens")) for r in rs),
            "mean_shell_commands": _mean(_f(r.get("n_shell_commands")) for r in rs),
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
    if kind == "f2":
        return f"{v:.2f}"
    return f"{v:.1f}"


def _model_cell(g: dict) -> str:
    m, mr = g.get("model") or "", g.get("model_resolved") or ""
    return m if not mr or mr == m else f"{m} ({mr})"


def format_table(groups: list[dict]) -> str:
    headers = ["client", "model (resolved)", "effort", "caps", "profile", "harness", "task", "trials", "success",
               "progress", "median TTS s", "mean actions", "mean grasps", "mean finish", "mean tool calls",
               "mean shell", "mean wall s", "mean cost", "mean tokens", "integrity!"]
    rows = []
    for g in groups:
        rows.append([g["client"], _model_cell(g), g["effort"], g.get("capabilities") or "-", g.get("profile") or "-",
                     g.get("harness_sha") or "-", g["task"], str(g["trials"]),
                     f"{g['successes']}/{g['trials']} ({100 * g['success_rate']:.0f}%)",
                     _fmt(g["mean_progress"], "f2"),
                     _fmt(g["median_tts_s"]), _fmt(g["mean_actions"]), _fmt(g["mean_grasp_attempts"]),
                     _fmt(g["mean_finish_attempts"]), _fmt(g["mean_tool_calls"]), _fmt(g["mean_shell_commands"]),
                     _fmt(g["mean_wall_s"], "int"),
                     _fmt(g["mean_cost_usd"], "usd"), _fmt(g["mean_total_tokens"], "k"), str(g["integrity_issues"])])
    if any(g.get("host") for g in groups):      # exported results of several machines
        headers.insert(0, "host")
        for r, g in zip(rows, groups):
            r.insert(0, g.get("host") or "(local)")
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)]
    line = lambda cells: "| " + " | ".join(c.ljust(w) for c, w in zip(cells, widths)) + " |"
    sep = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    return "\n".join([line(headers), sep] + [line(r) for r in rows])


def report(csv_path: Path | list[Path], *, only_clean: bool = False, exclude_interactive: bool = False,
           include_invalid: bool = False) -> str:
    paths = list(csv_path) if isinstance(csv_path, (list, tuple)) else [csv_path]
    rows = load_many(paths)
    if not rows:
        return f"no rows in {', '.join(map(str, paths))}"
    groups = aggregate(rows, only_clean=only_clean, exclude_interactive=exclude_interactive,
                       include_invalid=include_invalid)
    n_invalid = sum(1 for r in rows if not row_valid(r))
    notes = ("TTS = time to success (first agent tool call -> judged success), median over successful trials. "
             "progress = mean judge progress (0..1). caps = agent capabilities besides the robot tools (files | "
             "files+shell). harness = harness_sha (template, hints, prompt, tool docs, server text, scene text, "
             "profile). Tokens: Claude in+out+cache, Codex in+out. integrity! = trials with hard integrity flags.")
    if n_invalid:
        notes += (f"\n{n_invalid} invalid trial(s) (interrupted / server died / API or login error / no tool call) "
                  + ("INCLUDED (--include-invalid)." if include_invalid else "left out; --include-invalid shows them."))
    mixed = harness_mismatches(groups)
    if mixed:
        notes += ("\nWARNING: different harness versions (harness column) were used for: " + ", ".join(mixed)
                  + ". Compare models only between rows with the same harness value.")
    if not groups:
        return "no valid rows (use --include-invalid)\n\n" + notes
    return format_table(groups) + "\n\n" + notes
