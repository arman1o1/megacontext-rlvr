"""Resumable async rollout engine with continuous work-stealing token-budget scheduling."""

from __future__ import annotations

import asyncio
import functools
import json
import subprocess
import tempfile
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from ._utils import finite_float, rmtree_force, safe_is_file
from .client import SubQClient
from .miner import MinedTask
from .packer import pack_repository
from .patcher import verify_patch_in_worktree

SYSTEM_PROMPT = """You are an expert open-source Python software engineer solving a real bug in a full repository provided in context.

Instructions:
1. Analyze the full repository carefully to locate the root cause across all relevant modules.
2. Output ONLY minimal, surgical code edits to source files (NEVER edit test files).
3. Format every edit using exact SEARCH/REPLACE blocks:

<<<<<<< SEARCH path=relative/path/to/file.py
exact lines from the existing file
=======
replacement lines
>>>>>>> REPLACE

4. You may include multiple SEARCH/REPLACE blocks if multiple files or locations need changes.
5. Every SEARCH block must match verbatim text from the repository provided above."""


class SlidingWindowTPMLimiter:
    """Async 60-second sliding-window tokens-per-minute pacer."""

    def __init__(self, max_tpm: int = 5_000_000, window_s: float = 62.0) -> None:
        self.max_tpm = max_tpm
        self.window_s = window_s
        self._events: list[tuple[float, int]] = []
        self._lock = asyncio.Lock()

    async def acquire(self, est_tokens: int) -> None:
        cost = min(est_tokens, self.max_tpm)
        while True:
            async with self._lock:
                now = time.monotonic()
                self._events = [(ts, tok) for ts, tok in self._events if now - ts < self.window_s]
                used = sum(tok for _, tok in self._events)
                if used + cost <= self.max_tpm or not self._events:
                    self._events.append((now, cost))
                    return
                oldest_ts = self._events[0][0]
                wait_s = max(0.5, self.window_s - (now - oldest_ts) + 0.25)
            await asyncio.sleep(min(wait_s, 10.0))


class InFlightTokenLimiter:
    """Async concurrency governor enforcing a maximum concurrent in-flight input token budget."""

    def __init__(
        self,
        max_inflight_tokens: int = 4_850_000,
        max_tpm: int = 4_900_000,
        max_requests: int = 12,
    ) -> None:
        del max_tpm  # TPM governance is handled by SlidingWindowTPMLimiter
        self.max_inflight_tokens = max(1, max_inflight_tokens)
        self.max_requests = max(1, max_requests)
        self._inflight_tokens = 0
        self._inflight_requests = 0
        self._cond = asyncio.Condition()

    async def acquire(self, est_tokens: int) -> None:
        cost = min(est_tokens, self.max_inflight_tokens)
        async with self._cond:
            while self._inflight_requests >= self.max_requests or (
                self._inflight_requests > 0
                and self._inflight_tokens + cost > self.max_inflight_tokens
            ):
                await self._cond.wait()
            self._inflight_tokens += cost
            self._inflight_requests += 1

    async def release(self, est_tokens: int) -> None:
        cost = min(est_tokens, self.max_inflight_tokens)
        async with self._cond:
            self._inflight_tokens = max(0, self._inflight_tokens - cost)
            self._inflight_requests = max(0, self._inflight_requests - 1)
            self._cond.notify_all()


@dataclass
class RolloutRecord:
    """Complete verified rollout record with full reasoning trace and token telemetry."""

    rollout_id: str
    task_id: str
    repo: str
    base_commit: str
    fix_commit: str
    rollout_index: int
    reasoning_effort: str
    model: str
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    total_tokens: int
    api_latency_s: float
    finish_reason: str
    http_status: int
    api_error: str
    reasoning: str
    response_content: str
    verified_passed: bool
    reward: float
    verify_status: str
    files_modified: list[str]
    verify_duration_s: float
    verify_error: str
    verify_stdout_tail: str
    timestamp_unix: float


def build_task_prompt(packed_repo_text: str, task: MinedTask) -> str:
    """Construct the full whole-repository user prompt for a mined RLVR task."""
    body_block = f"\nDetails:\n{task.commit_body}\n" if task.commit_body else ""
    return (
        f'<repository name="{task.repo}" commit="{task.base_commit}">\n'
        f"{packed_repo_text}\n"
        f"</repository>\n\n"
        f"## Bug Report\n"
        f"Summary: {task.commit_subject}\n"
        f"{body_block}\n"
        f"## Failing Test Suite Output (on held-out regression tests)\n"
        f"```\n{task.baseline_failure_tail}\n```\n\n"
        f"Fix the bug in the repository source files so the failing tests pass without breaking existing behavior. "
        f"Do NOT modify test files. Emit exact `<<<<<<< SEARCH path=...` / `=======` / `>>>>>>> REPLACE` blocks."
    )


def pack_repo_at_commit(repo_dir: Path, commit: str, max_total_chars: int = 12_500_000) -> str:
    """Materialize commit in a fast --shared temp clone and return packed repo text."""
    tmpdir = Path(tempfile.mkdtemp(prefix="mc_pack_"))
    try:
        subprocess.run(
            [
                "git",
                "clone",
                "-c",
                "core.longpaths=true",
                "--shared",
                "--no-checkout",
                str(repo_dir),
                str(tmpdir),
            ],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        subprocess.run(
            ["git", "checkout", "-f", "-q", commit],
            cwd=tmpdir,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        return pack_repository(tmpdir, max_total_chars=max_total_chars).text
    finally:
        rmtree_force(tmpdir)


def _load_completed_records(rollouts_path: Path) -> dict[str, dict]:
    """Load unique HTTP 200 rollout records keyed by rollout_id."""
    records: dict[str, dict] = {}
    if not safe_is_file(rollouts_path):
        return records
    with rollouts_path.open("r", encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict) and rec.get("http_status") == 200 and rec.get("rollout_id"):
                records[str(rec["rollout_id"])] = rec
    return records


def load_completed_rollout_ids(rollouts_path: Path) -> set[str]:
    """Load already-completed rollout IDs from an existing JSONL checkpoint."""
    return set(_load_completed_records(rollouts_path))


async def run_rollouts(
    tasks: Sequence[MinedTask],
    repos_root: Path,
    rollouts_path: Path,
    *,
    effort_schedule: Sequence[str] = ("low", "low", "low", "high"),
    concurrency: int = 12,
    max_inflight_tokens: int = 4_850_000,
    max_tpm: int = 4_900_000,
    max_tokens: int = 8192,
    pytest_timeout_s: int = 60,
    target_total_tokens: int | None = None,
    max_duration_s: int | None = None,
    breadth_first: bool = False,
    extra_pythonpaths: dict[str, list[str]] | None = None,
) -> dict[str, int]:
    """Execute resumable async rollouts + deterministic pytest verification with continuous work-stealing."""
    rollouts_path.parent.mkdir(parents=True, exist_ok=True)
    prior_records = _load_completed_records(rollouts_path)
    completed = set(prior_records)
    extra_pp = extra_pythonpaths or {}
    t_start = time.monotonic()

    stats = {
        "total_rollouts": 0,
        "passed": 0,
        "failed": 0,
        "errors": 0,
        "total_tokens": 0,
        "prompt_tokens": 0,
        "cached_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
    }
    for rec in prior_records.values():
        stats["total_rollouts"] += 1
        stats["total_tokens"] += int(rec.get("total_tokens") or 0)
        stats["prompt_tokens"] += int(rec.get("prompt_tokens") or 0)
        stats["cached_tokens"] += int(rec.get("cached_tokens") or 0)
        stats["completion_tokens"] += int(rec.get("completion_tokens") or 0)
        stats["reasoning_tokens"] += int(rec.get("reasoning_tokens") or 0)
        if rec.get("verified_passed"):
            stats["passed"] += 1
        else:
            stats["failed"] += 1

    write_lock = asyncio.Lock()
    repo_ratios: dict[str, float] = {
        "tobymao/sqlglot": 1.05,
        "networkx/networkx": 1.04,
        "Textualize/rich": 1.42,
        "marshmallow-code/marshmallow": 1.05,
        "more-itertools/more-itertools": 1.08,
    }
    limiter = InFlightTokenLimiter(
        max_inflight_tokens=max_inflight_tokens, max_requests=concurrency
    )
    tpm_limiter = SlidingWindowTPMLimiter(max_tpm=max_tpm)
    loop = asyncio.get_running_loop()

    def should_stop() -> bool:
        if target_total_tokens and stats["total_tokens"] >= target_total_tokens:
            return True
        if max_duration_s and (time.monotonic() - t_start) >= max_duration_s:
            return True
        return False

    queue: asyncio.Queue[MinedTask] = asyncio.Queue()
    pending_tasks = [
        t
        for t in tasks
        if any(
            f"{t.task_id}__r{idx}_{eff}" not in completed for idx, eff in enumerate(effort_schedule)
        )
    ]
    if breadth_first:
        # Sort by fewest completed rollouts across all prior runs so all unique bugs are covered first
        completed_counts: dict[str, int] = {}
        for rid in completed:
            tid = rid.rsplit("__r", 1)[0]
            completed_counts[tid] = completed_counts.get(tid, 0) + 1
        pending_tasks.sort(key=lambda t: completed_counts.get(t.task_id, 0))
    for t in pending_tasks:
        queue.put_nowait(t)

    async with SubQClient(timeout_s=360.0) as client:
        with ProcessPoolExecutor(max_workers=2) as pool:

            async def execute_one(
                task: MinedTask, user_prompt: str, r_idx: int, effort: str
            ) -> None:
                rollout_id = f"{task.task_id}__r{r_idx}_{effort}"
                if rollout_id in completed or should_stop():
                    return

                slug = task.repo.replace("/", "__")
                repo_dir = repos_root / slug
                ratio = repo_ratios.get(task.repo, 1.45)
                est_budget = int(task.est_context_tokens * ratio)

                await limiter.acquire(est_budget)
                try:
                    if should_stop():
                        return
                    await tpm_limiter.acquire(est_budget)
                    if should_stop():
                        return
                    res = await client.complete(
                        system_prompt=SYSTEM_PROMPT,
                        user_prompt=user_prompt,
                        reasoning_effort=effort,
                        max_tokens=max_tokens,
                        metadata={"task_id": task.task_id, "rollout": str(r_idx), "effort": effort},
                    )
                finally:
                    await limiter.release(est_budget)

                if res.http_status == 200:
                    verify_fn = functools.partial(
                        verify_patch_in_worktree,
                        repo_dir,
                        task.base_commit,
                        task.fix_commit,
                        task.test_files,
                        res.content,
                        timeout_s=pytest_timeout_s,
                        extra_pythonpath=extra_pp.get(task.repo, []),
                    )
                    ver = await loop.run_in_executor(pool, verify_fn)
                else:
                    ver = None

                record = RolloutRecord(
                    rollout_id=rollout_id,
                    task_id=task.task_id,
                    repo=task.repo,
                    base_commit=task.base_commit,
                    fix_commit=task.fix_commit,
                    rollout_index=r_idx,
                    reasoning_effort=effort,
                    model=client.model,
                    prompt_tokens=res.prompt_tokens,
                    cached_tokens=res.cached_tokens,
                    completion_tokens=res.completion_tokens,
                    reasoning_tokens=res.reasoning_tokens,
                    total_tokens=res.total_tokens,
                    api_latency_s=round(finite_float(res.latency_s), 3),
                    finish_reason=res.finish_reason,
                    http_status=res.http_status,
                    api_error=res.error,
                    reasoning=res.reasoning,
                    response_content=res.content,
                    verified_passed=bool(ver and ver.passed),
                    reward=finite_float(ver.reward) if ver else 0.0,
                    verify_status=ver.status if ver else "api_error",
                    files_modified=ver.files_modified if ver else [],
                    verify_duration_s=round(finite_float(ver.duration_s), 3) if ver else 0.0,
                    verify_error=ver.error if ver else res.error,
                    verify_stdout_tail=ver.stdout_tail if ver else "",
                    timestamp_unix=time.time(),
                )

                async with write_lock:
                    with rollouts_path.open("a", encoding="utf-8", newline="\n") as fh:
                        fh.write(
                            json.dumps(asdict(record), ensure_ascii=False, allow_nan=False) + "\n"
                        )
                    if res.http_status == 200:
                        if task.est_context_tokens > 0 and res.prompt_tokens > 0:
                            repo_ratios[task.repo] = max(
                                1.05, (res.prompt_tokens / task.est_context_tokens) * 1.05
                            )
                        completed.add(rollout_id)
                        stats["total_rollouts"] += 1
                        stats["total_tokens"] += res.total_tokens
                        stats["prompt_tokens"] += res.prompt_tokens
                        stats["cached_tokens"] += res.cached_tokens
                        stats["completion_tokens"] += res.completion_tokens
                        stats["reasoning_tokens"] += res.reasoning_tokens
                        if record.verified_passed:
                            stats["passed"] += 1
                        else:
                            stats["failed"] += 1
                    else:
                        stats["errors"] += 1

                    elapsed_m = max(0.01, (time.monotonic() - t_start) / 60.0)
                    print(
                        f"[{stats['total_rollouts']}] {rollout_id} | "
                        f"status={record.verify_status} | "
                        f"tok={res.total_tokens:,} (cached={res.cached_tokens:,}, rsn={res.reasoning_tokens:,}) | "
                        f"dt={res.latency_s:.1f}s | "
                        f"cum={stats['total_tokens'] / 1e6:.2f}M | "
                        f"pass={stats['passed']}/{stats['total_rollouts']} | t={elapsed_m:.1f}m",
                        flush=True,
                    )

            async def worker() -> None:
                while not should_stop():
                    try:
                        task = queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                    try:
                        pending = [
                            (idx, eff)
                            for idx, eff in enumerate(effort_schedule)
                            if f"{task.task_id}__r{idx}_{eff}" not in completed
                        ]
                        if not pending:
                            continue
                        slug = task.repo.replace("/", "__")
                        repo_dir = repos_root / slug
                        try:
                            packed_text = await loop.run_in_executor(
                                pool, pack_repo_at_commit, repo_dir, task.base_commit
                            )
                        except (subprocess.SubprocessError, OSError) as exc:
                            print(f"[warn] failed packing {task.task_id}: {exc}", flush=True)
                            continue
                        user_prompt = build_task_prompt(packed_text, task)

                        # Prime prefix cache with first pending rollout, then fan out the rest
                        first_idx, first_eff = pending[0]
                        await execute_one(task, user_prompt, first_idx, first_eff)
                        if len(pending) > 1 and not should_stop():
                            await asyncio.gather(
                                *(
                                    execute_one(task, user_prompt, idx, eff)
                                    for idx, eff in pending[1:]
                                )
                            )
                    finally:
                        queue.task_done()

            num_workers = max(1, min(concurrency, len(pending_tasks))) if pending_tasks else 0
            if num_workers:
                await asyncio.gather(*(worker() for _ in range(num_workers)))

    return stats
