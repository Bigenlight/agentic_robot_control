"""CLI: python -m arc.eval {run, report, export, list-tasks, preflight}. See README.md and docs/CONTRACT.md section 8."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

from arc.eval.isolation import REPO_ROOT, IsolationError


def _cmd_run(a: argparse.Namespace) -> int:
    from arc.eval.run_agent import RunConfig, install_signal_handlers, restore_signal_handlers, run
    cfg = RunConfig(
        client=a.client, model=a.model, task=a.task, effort=(None if a.effort in ("", "none", "default") else a.effort),
        seed=a.seed, profile=a.profile, trials=a.trials, viewer=not a.no_viewer, realtime=not a.no_realtime,
        interactive=a.interactive, timeout_s=a.timeout_s, port=a.port, allow_bash=a.allow_bash,
        codex_sandbox=a.codex_sandbox, allow_unknown_model=a.allow_unknown_model,
        keep_server=a.keep_server, grace_s=a.grace_s, max_turns=a.max_turns,
        runs_dir=Path(a.runs_dir), workspaces_root=Path(a.workspaces_root).expanduser() if a.workspaces_root else None,
        quiet=a.quiet, dry_run=a.dry_run, record=a.record,
    )
    old = install_signal_handlers()   # SIGTERM / SIGHUP behave like Ctrl-C
    try:
        results = run(cfg)
    except (IsolationError, RuntimeError, FileExistsError, ValueError) as e:
        print(f"arc.eval: error: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("arc.eval: interrupted (partial result written if the agent had started); exit 130", file=sys.stderr)
        return 130
    finally:
        restore_signal_handlers(old)
    if cfg.dry_run:
        return 0
    return 0 if results and all(r.get("success") is True for r in results) else 1


def _cmd_report(a: argparse.Namespace) -> int:
    from arc.eval.report import report
    print(report([Path(p) for p in a.csv], only_clean=a.only_clean, exclude_interactive=a.exclude_interactive,
                 include_invalid=a.include_invalid))
    return 0


def _cmd_export(a: argparse.Namespace) -> int:
    from arc.eval.export import export
    try:
        res = export(Path(a.runs_dir), Path(a.out), a.label, a.runs, videos=not a.no_videos)
    except ValueError as e:
        print(f"arc.eval export: {e}", file=sys.stderr)
        return 2
    print(json.dumps(res, indent=2))
    return 0


def _cmd_preflight(a: argparse.Namespace) -> int:
    """Codex isolation check without any API call: catalog + `codex debug prompt-input` audit in a throwaway
    workspace (and the workspace-write sandbox self-test)."""
    from arc.eval import isolation, workspace as wsmod
    try:
        isolation.check_codex_home()
        binary = isolation.codex_bin()
        env = isolation.codex_env()
        slugs = isolation.codex_model_slugs(binary, env)
    except IsolationError as e:
        print(f"arc.eval: error: {e}", file=sys.stderr)
        return 2
    root = Path(tempfile.mkdtemp(prefix="arc_preflight_", dir=str(wsmod.DEFAULT_WORKSPACES_ROOT.parent)
                                 if wsmod.DEFAULT_WORKSPACES_ROOT.parent.is_dir() else None))
    try:
        ws = wsmod.create_workspace(None, root)
        audit = isolation.codex_preflight(binary, ws, a.model, env, isolation.codex_isolation_args())
        ok_sbx, detail = isolation.codex_sandbox_works(binary, ws, env)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    out = {"binary": binary, "model": a.model, "model_in_catalog": a.model in slugs, "available_models": slugs,
           "isolation_ok": audit.get("ok"), "problems": audit.get("problems"), "warnings": audit.get("warnings"),
           "tools": audit.get("tools"), "nested_tools": audit.get("nested_tools"), "skills": audit.get("skills"),
           "skill_roots": audit.get("skill_roots"), "deferred_namespaces": audit.get("deferred_namespaces"),
           "subagent_tools": audit.get("subagent_tools"), "agents_md": audit.get("agents_md"),
           "workspace_write_sandbox_works": ok_sbx, "sandbox_detail": detail}
    print(json.dumps(out, indent=2))
    return 0 if audit.get("ok") and a.model in slugs else 1


def _cmd_list_tasks(a: argparse.Namespace) -> int:
    try:
        from arc.scenes.registry import list_tasks, make_task
        names = list_tasks()
    except Exception as e:  # a scene module may not exist yet / fail to import
        print(f"could not load the task registry: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    hints_dir = REPO_ROOT / "harness" / "tasks"
    for n in names:
        line = n
        if a.verbose:
            try:
                line += f"\n    {make_task(n).instruction}"
            except Exception as e:
                line += f"\n    (instruction unavailable: {e})"
            fam = n.split("/", 1)[0]
            line += f"\n    family hints: {'harness/tasks/' + fam + '.md' if (hints_dir / (fam + '.md')).is_file() else '-'}"
        print(line)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m arc.eval", description="ARC agent benchmark runner")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run agent episode(s) against the sim server")
    r.add_argument("--client", required=True, choices=["claude", "codex"])
    r.add_argument("--model", required=True, help="claude: sonnet|opus|fable|haiku|<id>; codex: exact model slug")
    r.add_argument("--effort", default="low", help="reasoning effort (low|medium|high|xhigh|max; 'none' = client default)")
    r.add_argument("--task", required=True, help="registry task name, e.g. cube_triple/task1_single_pnp")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--profile", default="default", help="harness/profiles/<name>.yaml")
    r.add_argument("--trials", type=int, default=1, help="N episodes with seeds S..S+N-1, sequentially")
    r.add_argument("--no-viewer", action="store_true", help="headless sim (no MuJoCo window)")
    r.add_argument("--record", action="store_true",
                   help="record <run_dir>/video.mp4 of the episode in true time (people only; replays of past runs: python -m arc.eval.replay <run_dir>)")
    r.add_argument("--no-realtime", action="store_true", help="do not pace physics at real time")
    r.add_argument("--interactive", action="store_true", help="run the agent TUI in this terminal (watch it think)")
    r.add_argument("--timeout-s", type=float, default=None,
                   help="hard cap on agent wall time (default: profile max_wall_time_s + 300)")
    r.add_argument("--port", type=int, default=8765)
    r.add_argument("--allow-bash", action="store_true",
                   help="Claude: also give the Bash tool (capabilities files+shell, parity with Codex' shell)")
    r.add_argument("--codex-sandbox", choices=["bypass", "workspace-write"], default="bypass",
                   help="Codex shell sandbox (default bypass: bubblewrap cannot start on this machine; "
                        "workspace-write is checked by a self-test before launch)")
    r.add_argument("--allow-unknown-model", action="store_true",
                   help="Codex: launch even if the slug is not in this login's model catalog")
    r.add_argument("--keep-server", action="store_true", help="leave the sim server running after the (last) episode")
    r.add_argument("--grace-s", type=float, default=90.0, help="seconds the agent may keep running after the episode ends")
    r.add_argument("--max-turns", type=int, default=None, help="Claude --max-turns (default: unlimited)")
    r.add_argument("--runs-dir", default=str(REPO_ROOT / "runs"))
    r.add_argument("--workspaces-root", default=None, help="default ~/.cache/agentic_robot_control/workspaces")
    r.add_argument("--quiet", action="store_true")
    r.add_argument("--dry-run", action="store_true", help="print server/agent commands and the prompt, launch nothing")
    r.set_defaults(func=_cmd_run)

    rp = sub.add_parser("report", help="summary table from runs/results.csv")
    rp.add_argument("--csv", nargs="+", default=[str(REPO_ROOT / "runs" / "results.csv")],
                    help="one or more CSVs, e.g. runs/results.csv results/*/results.csv")
    rp.add_argument("--only-clean", action="store_true", help="skip trials with hard integrity flags")
    rp.add_argument("--exclude-interactive", action="store_true")
    rp.add_argument("--include-invalid", action="store_true",
                    help="also count invalid trials (interrupted, server died, API/login error, no tool call)")
    rp.set_defaults(func=_cmd_report)

    ex = sub.add_parser("export", help="copy finished runs (CSV, traces, videos) into a folder that can be committed")
    ex.add_argument("--label", required=True, help="name of this machine / setup (the `host` column)")
    ex.add_argument("--out", required=True, help="e.g. results/2026-12-20_codex_labpc")
    ex.add_argument("--runs", nargs="+", default=None, metavar="RUN_ID", help="default: every run in results.csv")
    ex.add_argument("--no-videos", action="store_true")
    ex.add_argument("--runs-dir", default=str(REPO_ROOT / "runs"))
    ex.set_defaults(func=_cmd_export)

    pf = sub.add_parser("preflight", help="Codex isolation check (no API call): visible tools/skills/sub-agents")
    pf.add_argument("--model", default="gpt-6-luna", help="Codex model slug")
    pf.set_defaults(func=_cmd_preflight)

    lt = sub.add_parser("list-tasks", help="list registered tasks")
    lt.add_argument("-v", "--verbose", action="store_true", help="also print instructions")
    lt.set_defaults(func=_cmd_list_tasks)

    a = p.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
