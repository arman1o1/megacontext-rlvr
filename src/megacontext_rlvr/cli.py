"""CLI entry point for megacontext-rlvr."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import defaultdict
from pathlib import Path

from ._utils import finite_float, safe_is_file
from .builder import build_datasets, pass_at_k
from .miner import load_tasks_jsonl, mine_repo_tasks, save_tasks_jsonl
from .report import generate_html_report
from .runner import run_rollouts


def cmd_mine(args: argparse.Namespace) -> None:
    repos_json_path = Path(args.repos_json)
    if not safe_is_file(repos_json_path):
        print(f"[error] repos-json file not found: {args.repos_json}", file=sys.stderr)
        raise SystemExit(1)
    specs = json.loads(repos_json_path.read_text(encoding="utf-8-sig"))
    repos_root = Path(args.repos_dir)
    out_path = Path(args.output)
    existing = load_tasks_jsonl(out_path)
    seen_ids = {t.task_id for t in existing}
    all_tasks = list(existing)
    failed_repos = 0

    for spec in specs:
        name = spec["repo"]
        url = spec["url"]
        max_tasks = int(spec.get("max_tasks", args.max_tasks_per_repo))
        depth = int(spec.get("depth", args.depth))
        extra_pp = spec.get("extra_pythonpath", [])
        already = sum(1 for t in all_tasks if t.repo == name)
        if already >= max_tasks:
            print(f"[skip] {name}: already have {already} tasks", flush=True)
            continue
        print(f"[mine] {name} (target={max_tasks}, depth={depth})...", flush=True)
        try:
            mined = mine_repo_tasks(
                name,
                url,
                repos_root,
                depth=depth,
                max_tasks=max_tasks,
                extra_pythonpath=extra_pp,
            )
        except Exception as exc:
            failed_repos += 1
            print(f"[warn] {name} failed: {exc}", flush=True)
            continue
        added = 0
        for t in mined:
            if t.task_id not in seen_ids:
                all_tasks.append(t)
                seen_ids.add(t.task_id)
                added += 1
        save_tasks_jsonl(all_tasks, out_path)
        print(
            f"[done] {name}: +{added} verified tasks (total={len(all_tasks)})",
            flush=True,
        )
    if specs and failed_repos == len(specs):
        print("[error] All repository mining attempts failed.", file=sys.stderr)
        raise SystemExit(1)


def cmd_run(args: argparse.Namespace) -> None:
    tasks_path = Path(args.tasks)
    if not safe_is_file(tasks_path):
        print(f"[error] tasks file not found: {args.tasks}", file=sys.stderr)
        raise SystemExit(1)
    tasks = load_tasks_jsonl(tasks_path)
    if args.limit is not None:
        tasks = tasks[: max(0, args.limit)]
    efforts = [e.strip() for e in args.efforts.split(",") if e.strip()]
    extra_pp = {}
    if args.repos_json:
        repos_json_path = Path(args.repos_json)
        if not safe_is_file(repos_json_path):
            print(f"[error] repos-json file not found: {args.repos_json}", file=sys.stderr)
            raise SystemExit(1)
        for spec in json.loads(repos_json_path.read_text(encoding="utf-8-sig")):
            if spec.get("extra_pythonpath"):
                extra_pp[spec["repo"]] = spec["extra_pythonpath"]

    stats = asyncio.run(
        run_rollouts(
            tasks,
            Path(args.repos_dir),
            Path(args.rollouts),
            effort_schedule=efforts,
            concurrency=args.concurrency,
            max_tokens=args.max_tokens,
            pytest_timeout_s=args.pytest_timeout,
            target_total_tokens=args.target_tokens,
            max_duration_s=args.duration_s,
            breadth_first=args.breadth_first,
            extra_pythonpaths=extra_pp,
        )
    )
    print(json.dumps(stats, indent=2, allow_nan=False))


def cmd_build(args: argparse.Namespace) -> None:
    tasks_path = Path(args.tasks)
    rollouts_path = Path(args.rollouts)
    if not safe_is_file(tasks_path):
        print(f"[error] tasks file not found: {args.tasks}", file=sys.stderr)
        raise SystemExit(1)
    if not safe_is_file(rollouts_path):
        print(f"[error] rollouts file not found: {args.rollouts}", file=sys.stderr)
        raise SystemExit(1)
    summary = build_datasets(
        tasks_path,
        rollouts_path,
        Path(args.output_dir),
    )
    if args.report:
        generate_html_report(summary, Path(args.report))
    print(json.dumps(summary, indent=2, allow_nan=False))


def cmd_status(args: argparse.Namespace) -> None:
    """Print live checkpoint progress, token burn rate, and ETA to target tokens."""
    tasks_path = Path(args.tasks)
    rollouts_path = Path(args.rollouts)
    target = int(args.target_tokens)

    total_tasks = len(load_tasks_jsonl(tasks_path)) if safe_is_file(tasks_path) else 0
    unique: dict[str, dict] = {}
    if safe_is_file(rollouts_path):
        with rollouts_path.open("r", encoding="utf-8-sig") as fh:
            for ln in fh:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    rec = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                if (
                    isinstance(rec, dict)
                    and rec.get("http_status") == 200
                    and rec.get("rollout_id")
                ):
                    unique[str(rec["rollout_id"])] = rec

    recs = list(unique.values())
    by_task: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        tid = str(r.get("task_id") or "")
        if tid:
            by_task[tid].append(r)

    tot_tok = sum(int(r.get("total_tokens") or 0) for r in recs)
    prompt_tok = sum(int(r.get("prompt_tokens") or 0) for r in recs)
    cached_tok = sum(int(r.get("cached_tokens") or 0) for r in recs)
    passed = sum(1 for r in recs if r.get("verified_passed"))
    dpo_pairs = sum(
        sum(1 for r in grp if r.get("verified_passed"))
        * sum(1 for r in grp if not r.get("verified_passed"))
        for grp in by_task.values()
    )
    p1 = (
        sum(
            pass_at_k(len(g), sum(1 for r in g if r.get("verified_passed")), 1)
            for g in by_task.values()
        )
        / len(by_task)
        if by_task
        else 0.0
    )
    p4 = (
        sum(
            pass_at_k(len(g), sum(1 for r in g if r.get("verified_passed")), 4)
            for g in by_task.values()
        )
        / len(by_task)
        if by_task
        else 0.0
    )

    # Estimate burn rate from recent window (last 20 rollouts with timestamps)
    ts_recs = sorted(
        [r for r in recs if finite_float(r.get("timestamp_unix")) > 0],
        key=lambda x: finite_float(x.get("timestamp_unix")),
    )
    rate_str = "n/a"
    eta_str = "n/a"
    if len(ts_recs) >= 2:
        window = ts_recs[-min(20, len(ts_recs)) :]
        dt_h = (
            finite_float(window[-1].get("timestamp_unix"))
            - finite_float(window[0].get("timestamp_unix"))
        ) / 3600.0
        win_tok = sum(int(r.get("total_tokens") or 0) for r in window[1:])
        if dt_h > 0.01 and win_tok > 0:
            tok_per_h = win_tok / dt_h
            rate_str = f"{tok_per_h / 1e6:.1f}M tok/hr"
            rem = max(0, target - tot_tok)
            eta_str = f"{rem / tok_per_h:.2f}h" if rem > 0 else "DONE"

    pct = min(100.0, 100.0 * tot_tok / max(1, target))
    bar_w = 24
    filled = round(bar_w * pct / 100.0)
    bar = "#" * filled + "-" * (bar_w - filled)
    cache_pct = 100.0 * cached_tok / max(1, prompt_tok)

    print(f"Progress : [{bar}] {pct:5.1f}% ({tot_tok / 1e6:.2f}M / {target / 1e6:.0f}M tokens)")
    print(
        f"Coverage : {len(by_task)}/{total_tasks} tasks evaluated | {len(recs)} unique rollouts | {passed} SFT | {dpo_pairs} DPO pairs"
    )
    print(
        f"Quality  : pass@1={p1 * 100:.1f}% | pass@4={p4 * 100:.1f}% | cache_hit={cache_pct:.1f}%"
    )
    print(f"Pace/ETA : {rate_str} | ETA to {target / 1e9:.2f}B: {eta_str}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="megacontext-rlvr",
        description="Whole-repository long-context RLVR & DPO dataset generator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_mine = sub.add_parser("mine", help="Mine verified FAIL_TO_PASS tasks from git history.")
    p_mine.add_argument("--repos-json", required=True)
    p_mine.add_argument("--repos-dir", required=True)
    p_mine.add_argument("--output", required=True)
    p_mine.add_argument("--max-tasks-per-repo", type=int, default=25)
    p_mine.add_argument("--depth", type=int, default=220)
    p_mine.set_defaults(func=cmd_mine)

    p_run = sub.add_parser(
        "run", help="Run async SubQ Savant 1.4 rollouts with pytest verification."
    )
    p_run.add_argument("--tasks", required=True)
    p_run.add_argument("--repos-dir", required=True)
    p_run.add_argument("--rollouts", required=True)
    p_run.add_argument("--repos-json", default="")
    p_run.add_argument("--efforts", default="low,low,high,high")
    p_run.add_argument("--concurrency", type=int, default=6)
    p_run.add_argument("--max-tokens", type=int, default=24000)
    p_run.add_argument("--pytest-timeout", type=int, default=60)
    p_run.add_argument("--target-tokens", type=int, default=None)
    p_run.add_argument("--duration-s", type=int, default=None)
    p_run.add_argument(
        "--breadth-first",
        action="store_true",
        help="Prioritize tasks with fewest completed rollouts first.",
    )
    p_run.add_argument("--limit", type=int, default=None)
    p_run.set_defaults(func=cmd_run)

    p_build = sub.add_parser("build", help="Export HF Parquet/JSONL splits and empirical report.")
    p_build.add_argument("--tasks", required=True)
    p_build.add_argument("--rollouts", required=True)
    p_build.add_argument("--output-dir", required=True)
    p_build.add_argument("--report", default="")
    p_build.set_defaults(func=cmd_build)

    p_status = sub.add_parser(
        "status", help="Show live progress, pass@k, and ETA to target tokens."
    )
    p_status.add_argument("--tasks", required=True)
    p_status.add_argument("--rollouts", required=True)
    p_status.add_argument("--target-tokens", type=int, default=1_050_000_000)
    p_status.set_defaults(func=cmd_status)

    return parser


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
