"""Dataset builder: converts verified rollouts into HF-ready RLVR, SFT, and DPO Parquet/JSONL splits."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from ._utils import finite_float, safe_is_file

CONTEXT_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("0-250K", 0, 250_000),
    ("250K-500K", 250_000, 500_000),
    ("500K-1M", 500_000, 1_000_000),
    ("1M-2M", 1_000_000, 2_000_000),
    ("2M-4M", 2_000_000, 4_500_000),
)


def context_bucket_label(tokens: int) -> str:
    """Assign a prompt token count to a standard context-length bucket."""
    for label, lo, hi in CONTEXT_BUCKETS:
        if lo <= tokens < hi:
            return label
    return "4M+"


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator for pass@k (Chen et al., 2021)."""
    if n <= 0 or k <= 0:
        return 0.0
    k_eff = min(k, n)
    if n - c < k_eff:
        return 1.0
    return 1.0 - math.comb(n - c, k_eff) / math.comb(n, k_eff)


def _write_jsonl_and_parquet(records: list[dict[str, Any]], out_dir: Path, stem: str) -> None:
    """Write records to both JSONL and Parquet (removing stale Parquet if empty)."""
    jsonl_path = out_dir / f"{stem}.jsonl"
    parquet_path = out_dir / f"{stem}.parquet"
    with jsonl_path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")

    if records:
        table = pa.Table.from_pylist(records)
        pq.write_table(table, parquet_path, compression="zstd")
    elif safe_is_file(parquet_path):
        parquet_path.unlink()


def _load_jsonl_dicts(path: Path) -> list[dict[str, Any]]:
    """Read JSONL objects safely with UTF-8 BOM tolerance, skipping corrupt or non-dict lines."""
    items: list[dict[str, Any]] = []
    if not safe_is_file(path):
        return items
    with path.open("r", encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                items.append(obj)
    return items


def build_datasets(
    tasks_path: Path,
    rollouts_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Build RLVR, SFT, and DPO Parquet/JSONL splits and compute empirical summary metrics."""
    output_dir.mkdir(parents=True, exist_ok=True)

    tasks_by_id: dict[str, dict[str, Any]] = {}
    for t in _load_jsonl_dicts(tasks_path):
        tid = t.get("task_id")
        if tid:
            tasks_by_id[str(tid)] = t

    rollouts_by_id: dict[str, dict[str, Any]] = {}
    for r in _load_jsonl_dicts(rollouts_path):
        rid = r.get("rollout_id")
        if r.get("http_status") == 200 and rid:
            rollouts_by_id[str(rid)] = r

    rollouts = list(rollouts_by_id.values())
    tasks = list(tasks_by_id.values())

    # Group rollouts by task_id
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rollouts:
        tid = str(r.get("task_id") or "")
        if tid:
            by_task[tid].append(r)

    # 1. Verified SFT / Reasoning trajectories
    sft_records: list[dict[str, Any]] = []
    for r in rollouts:
        if not r.get("verified_passed"):
            continue
        tid = str(r.get("task_id") or "")
        t = tasks_by_id.get(tid, {})
        reasoning = str(r.get("reasoning") or "")
        content = str(r.get("response_content") or "")
        assistant_full = f"<think>\n{reasoning}\n</think>\n\n{content}" if reasoning else content
        sft_records.append(
            {
                "rollout_id": str(r["rollout_id"]),
                "task_id": tid,
                "repo": str(r.get("repo") or t.get("repo") or ""),
                "base_commit": str(r.get("base_commit") or t.get("base_commit") or ""),
                "fix_commit": str(r.get("fix_commit") or t.get("fix_commit") or ""),
                "commit_subject": str(t.get("commit_subject") or ""),
                "reasoning_effort": str(r.get("reasoning_effort") or "unknown"),
                "prompt_tokens": int(r.get("prompt_tokens") or 0),
                "completion_tokens": int(r.get("completion_tokens") or 0),
                "reasoning_tokens": int(r.get("reasoning_tokens") or 0),
                "reasoning": reasoning,
                "patch_response": content,
                "assistant_full": assistant_full,
                "files_modified": list(r.get("files_modified") or []),
                "reward": 1.0,
            }
        )

    # 2. Exact DPO / GRPO preference pairs (chosen passed vs rejected failed on same task)
    # Prefer informative rejections (test_failed > apply_error > timeout > parse_error)
    status_priority = {"test_failed": 0, "apply_error": 1, "timeout": 2, "parse_error": 3}
    dpo_records: list[dict[str, Any]] = []
    for tid, group in sorted(by_task.items()):
        passed = [r for r in group if r.get("verified_passed")]
        failed = [r for r in group if not r.get("verified_passed")]
        if not passed or not failed:
            continue
        t = tasks_by_id.get(tid, {})
        failed.sort(key=lambda x: status_priority.get(str(x.get("verify_status") or ""), 9))
        pair_idx = 0
        for ch in passed:
            ch_reason = str(ch.get("reasoning") or "")
            ch_content = str(ch.get("response_content") or "")
            ch_full = f"<think>\n{ch_reason}\n</think>\n\n{ch_content}" if ch_reason else ch_content
            for rj in failed:
                rj_reason = str(rj.get("reasoning") or "")
                rj_content = str(rj.get("response_content") or "")
                rj_full = (
                    f"<think>\n{rj_reason}\n</think>\n\n{rj_content}" if rj_reason else rj_content
                )
                dpo_records.append(
                    {
                        "pair_id": f"{tid}__p{pair_idx}",
                        "task_id": tid,
                        "repo": str(ch.get("repo") or t.get("repo") or ""),
                        "base_commit": str(ch.get("base_commit") or t.get("base_commit") or ""),
                        "commit_subject": str(t.get("commit_subject") or ""),
                        "prompt_tokens": int(ch.get("prompt_tokens") or 0),
                        "chosen_rollout_id": str(ch["rollout_id"]),
                        "rejected_rollout_id": str(rj["rollout_id"]),
                        "chosen_effort": str(ch.get("reasoning_effort") or "unknown"),
                        "rejected_effort": str(rj.get("reasoning_effort") or "unknown"),
                        "chosen": ch_full,
                        "rejected": rj_full,
                        "chosen_patch": ch_content,
                        "rejected_patch": rj_content,
                        "rejected_status": str(rj.get("verify_status") or ""),
                        "rejected_error": str(rj.get("verify_error") or ""),
                        "reward_margin": 1.0,
                    }
                )
                pair_idx += 1

    # 3. Compute aggregate empirical statistics
    total_prompt = sum(int(r.get("prompt_tokens") or 0) for r in rollouts)
    total_cached = sum(int(r.get("cached_tokens") or 0) for r in rollouts)
    total_comp = sum(int(r.get("completion_tokens") or 0) for r in rollouts)
    total_reason = sum(int(r.get("reasoning_tokens") or 0) for r in rollouts)
    total_tokens = sum(int(r.get("total_tokens") or 0) for r in rollouts)

    evaluated_tasks = [tid for tid, grp in by_task.items() if grp]
    p_at_1 = (
        sum(
            pass_at_k(
                len(by_task[tid]),
                sum(1 for r in by_task[tid] if r.get("verified_passed")),
                1,
            )
            for tid in evaluated_tasks
        )
        / len(evaluated_tasks)
        if evaluated_tasks
        else 0.0
    )
    p_at_2 = (
        sum(
            pass_at_k(
                len(by_task[tid]),
                sum(1 for r in by_task[tid] if r.get("verified_passed")),
                2,
            )
            for tid in evaluated_tasks
        )
        / len(evaluated_tasks)
        if evaluated_tasks
        else 0.0
    )
    p_at_4 = (
        sum(
            pass_at_k(
                len(by_task[tid]),
                sum(1 for r in by_task[tid] if r.get("verified_passed")),
                4,
            )
            for tid in evaluated_tasks
        )
        / len(evaluated_tasks)
        if evaluated_tasks
        else 0.0
    )

    # Effort breakdown
    by_effort: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rollouts:
        by_effort[str(r.get("reasoning_effort") or "unknown")].append(r)
    effort_stats = {}
    for eff, grp in sorted(by_effort.items()):
        n = len(grp)
        p = sum(1 for r in grp if r.get("verified_passed"))
        effort_stats[eff] = {
            "rollouts": n,
            "passed": p,
            "pass_rate": round(p / n, 4) if n else 0.0,
            "mean_reasoning_tokens": round(
                sum(int(r.get("reasoning_tokens") or 0) for r in grp) / n, 1
            )
            if n
            else 0.0,
            "mean_completion_tokens": round(
                sum(int(r.get("completion_tokens") or 0) for r in grp) / n, 1
            )
            if n
            else 0.0,
            "mean_latency_s": round(sum(finite_float(r.get("api_latency_s")) for r in grp) / n, 2)
            if n
            else 0.0,
        }

    # Context bucket breakdown
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rollouts:
        by_bucket[context_bucket_label(int(r.get("prompt_tokens") or 0))].append(r)
    bucket_stats = []
    for label in [*[lbl for lbl, _, _ in CONTEXT_BUCKETS], "4M+"]:
        grp = by_bucket.get(label, [])
        if not grp:
            continue
        tids = {str(r.get("task_id") or "") for r in grp if r.get("task_id")}
        n = len(grp)
        p = sum(1 for r in grp if r.get("verified_passed"))
        b_p4 = (
            sum(
                pass_at_k(
                    len(by_task[tid]),
                    sum(1 for r in by_task[tid] if r.get("verified_passed")),
                    4,
                )
                for tid in tids
            )
            / len(tids)
            if tids
            else 0.0
        )
        bucket_stats.append(
            {
                "bucket": label,
                "tasks": len(tids),
                "rollouts": n,
                "passed": p,
                "pass_at_1": round(p / n, 4),
                "pass_at_4": round(b_p4, 4),
                "mean_prompt_tokens": int(sum(int(r.get("prompt_tokens") or 0) for r in grp) / n),
                "total_tokens": sum(int(r.get("total_tokens") or 0) for r in grp),
            }
        )

    # Per-repo breakdown
    by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rollouts:
        repo_name = str(
            r.get("repo")
            or tasks_by_id.get(str(r.get("task_id") or ""), {}).get("repo")
            or "unknown"
        )
        by_repo[repo_name].append(r)
    repo_stats = []
    for repo, grp in sorted(by_repo.items()):
        tids = {str(r.get("task_id") or "") for r in grp if r.get("task_id")}
        n = len(grp)
        p = sum(1 for r in grp if r.get("verified_passed"))
        r_p4 = (
            sum(
                pass_at_k(
                    len(by_task[tid]),
                    sum(1 for r in by_task[tid] if r.get("verified_passed")),
                    4,
                )
                for tid in tids
            )
            / len(tids)
            if tids
            else 0.0
        )
        repo_stats.append(
            {
                "repo": repo,
                "tasks": len(tids),
                "rollouts": n,
                "passed": p,
                "pass_at_1": round(p / n, 4),
                "pass_at_4": round(r_p4, 4),
                "mean_prompt_tokens": int(sum(int(r.get("prompt_tokens") or 0) for r in grp) / n),
                "total_tokens": sum(int(r.get("total_tokens") or 0) for r in grp),
                "cached_tokens": sum(int(r.get("cached_tokens") or 0) for r in grp),
            }
        )

    status_counts = dict(Counter(str(r.get("verify_status") or "unknown") for r in rollouts))

    summary: dict[str, Any] = {
        "model": str(rollouts[0].get("model") or "subq-savant-1.4")
        if rollouts
        else "subq-savant-1.4",
        "repos_count": len(by_repo),
        "tasks_mined": len(tasks),
        "tasks_evaluated": len(evaluated_tasks),
        "rollouts_total": len(rollouts),
        "sft_verified_count": len(sft_records),
        "dpo_pairs_count": len(dpo_records),
        "pass_at_1": round(p_at_1, 4),
        "pass_at_2": round(p_at_2, 4),
        "pass_at_4": round(p_at_4, 4),
        "tokens": {
            "total": total_tokens,
            "prompt": total_prompt,
            "cached": total_cached,
            "cache_hit_rate": round(total_cached / total_prompt, 4) if total_prompt else 0.0,
            "completion": total_comp,
            "reasoning": total_reason,
        },
        "verify_status_counts": status_counts,
        "effort_ablation": effort_stats,
        "context_buckets": bucket_stats,
        "per_repo": repo_stats,
    }

    _write_jsonl_and_parquet(tasks, output_dir, "tasks")
    _write_jsonl_and_parquet(rollouts, output_dir, "rollouts")
    _write_jsonl_and_parquet(sft_records, output_dir, "sft_verified")
    _write_jsonl_and_parquet(dpo_records, output_dir, "dpo_pairs")
    (output_dir / "summary.json").write_bytes(
        (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode("utf-8")
    )
    return summary
