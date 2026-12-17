"""Automated real-world git-history FAIL_TO_PASS task miner for whole-repo RLVR."""

from __future__ import annotations

import json
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from ._utils import is_test_file, normalize_rel_path, rmtree_force, safe_is_file
from .packer import pack_repository
from .patcher import run_pytest


@dataclass
class MinedTask:
    """A deterministically verified whole-repository FAIL_TO_PASS RLVR task."""

    task_id: str
    repo: str
    repo_url: str
    base_commit: str
    fix_commit: str
    commit_subject: str
    commit_body: str
    source_files: list[str]
    test_files: list[str]
    gold_patch: str
    baseline_failure_tail: str
    packed_files: int
    packed_chars: int
    est_context_tokens: int
    repo_sha256: str
    truncated: bool


def is_source_file(path: str) -> bool:
    """Return True if relative path is a non-test Python source file."""
    norm = normalize_rel_path(path)
    if not norm.endswith(".py"):
        return False
    if is_test_file(norm):
        return False
    if norm.startswith(("docs/", "doc/", "examples/", "scripts/", "benchmarks/", "setup.py")):
        return False
    return True


def clone_or_open_repo(repo_url: str, dest: Path, depth: int = 250) -> Path:
    """Shallow-clone repo_url into dest if it does not already exist."""
    if (dest / ".git").exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "-c", "core.longpaths=true", "--depth", str(depth), repo_url, str(dest)],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return dest


def list_candidate_commits(
    repo_dir: Path,
    *,
    max_commits: int = 200,
    max_source_files: int = 5,
    max_test_files: int = 3,
    max_diff_lines: int = 260,
) -> list[dict]:
    """Scan git log for non-merge commits touching both source .py and test .py files."""
    log_proc = subprocess.run(
        [
            "git",
            "log",
            "--no-merges",
            f"-n{max_commits}",
            "--format=%H%x1f%P%x1f%s%x1f%b%x1e",
        ],
        cwd=repo_dir,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    candidates: list[dict] = []
    for raw in log_proc.stdout.split("\x1e"):
        raw = raw.strip()
        if not raw:
            continue
        parts = raw.split("\x1f")
        if len(parts) < 4:
            continue
        commit_hash, parents_str, subject, body = parts[0], parts[1], parts[2], parts[3]
        parents = parents_str.strip().split()
        if len(parents) != 1:
            continue
        base_commit = parents[0]

        # Skip obvious non-bug/chore commits
        subj_low = subject.lower()
        if any(
            skip in subj_low
            for skip in (
                "bump version",
                "release ",
                "chore:",
                "docs:",
                "typing:",
                "ci:",
                "ruff",
                "black",
                "pre-commit",
            )
        ):
            continue

        numstat = subprocess.run(
            [
                "git",
                "-c",
                "core.quotepath=false",
                "diff",
                "--numstat",
                "--no-renames",
                base_commit,
                commit_hash,
            ],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if numstat.returncode != 0:
            continue

        src_files: list[str] = []
        tst_files: list[str] = []
        total_lines = 0
        valid = True
        for line in numstat.stdout.splitlines():
            cols = line.split("\t")
            if len(cols) != 3:
                continue
            add_s, del_s, fpath = cols
            if add_s == "-" or del_s == "-":
                valid = False
                break
            total_lines += int(add_s) + int(del_s)
            if is_source_file(fpath):
                src_files.append(fpath)
            elif is_test_file(fpath):
                tst_files.append(fpath)

        if not valid:
            continue
        if not (1 <= len(src_files) <= max_source_files):
            continue
        if not (1 <= len(tst_files) <= max_test_files):
            continue
        if total_lines > max_diff_lines or total_lines < 2:
            continue

        candidates.append(
            {
                "fix_commit": commit_hash,
                "base_commit": base_commit,
                "subject": subject.strip(),
                "body": body.strip(),
                "source_files": sorted(src_files),
                "test_files": sorted(tst_files),
                "diff_lines": total_lines,
            }
        )
    return candidates


def mine_repo_tasks(
    repo_name: str,
    repo_url: str,
    repos_root: Path,
    *,
    depth: int = 250,
    max_tasks: int = 25,
    max_candidates: int = 120,
    timeout_s: int = 45,
    extra_pythonpath: Sequence[str] = (),
    max_total_chars: int = 12_500_000,
) -> list[MinedTask]:
    """Clone repo_url and mine up to max_tasks deterministically verified FAIL_TO_PASS tasks."""
    slug = repo_name.replace("/", "__")
    repo_dir = clone_or_open_repo(repo_url, repos_root / slug, depth=depth)
    candidates = list_candidate_commits(repo_dir, max_commits=depth)[:max_candidates]
    if not candidates:
        return []

    verified: list[MinedTask] = []
    tmpdir = Path(tempfile.mkdtemp(prefix=f"mc_mine_{slug}_"))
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

        for cand in candidates:
            if len(verified) >= max_tasks:
                break
            fix_c = cand["fix_commit"]
            base_c = cand["base_commit"]
            test_files = cand["test_files"]
            src_files = cand["source_files"]

            # 1. Verify tests PASS at fix_commit
            co_fix = subprocess.run(
                ["git", "checkout", "-f", "-q", fix_c],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if co_fix.returncode != 0:
                continue
            # Ensure all test files exist at fix_commit
            if not all((tmpdir / tf).is_file() for tf in test_files):
                continue

            rc_fix, _, _, _ = run_pytest(
                tmpdir, test_files, timeout_s=timeout_s, extra_pythonpath=extra_pythonpath
            )
            if rc_fix != 0:
                continue

            # 2. Checkout base_commit, overlay fix_commit's test_files, verify tests FAIL (rc == 1)
            co_base = subprocess.run(
                ["git", "checkout", "-f", "-q", base_c],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if co_base.returncode != 0:
                continue
            ov = subprocess.run(
                ["git", "checkout", "-q", fix_c, "--", *test_files],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if ov.returncode != 0:
                continue

            rc_base, out_base, err_base, _ = run_pytest(
                tmpdir, test_files, timeout_s=timeout_s, extra_pythonpath=extra_pythonpath
            )
            # pytest rc == 1 strictly means tests were collected and failed cleanly
            if rc_base != 1:
                continue

            # 3. Restore clean base_commit (no held-out test changes or pytest artifacts) and pack full repo
            subprocess.run(
                ["git", "checkout", "-f", "-q", base_c],
                cwd=tmpdir,
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            subprocess.run(
                ["git", "clean", "-fdx", "-q"],
                cwd=tmpdir,
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            packed = pack_repository(tmpdir, max_total_chars=max_total_chars)
            if packed.est_tokens < 40_000:
                continue

            # 4. Extract gold source-only patch
            gold_proc = subprocess.run(
                ["git", "diff", base_c, fix_c, "--", *src_files],
                cwd=repo_dir,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if gold_proc.returncode != 0:
                continue
            gold_patch = gold_proc.stdout

            task_id = f"{slug}__{fix_c[:10]}"
            failure_tail = (out_base or err_base)[-2000:].strip()
            verified.append(
                MinedTask(
                    task_id=task_id,
                    repo=repo_name,
                    repo_url=repo_url,
                    base_commit=base_c,
                    fix_commit=fix_c,
                    commit_subject=cand["subject"],
                    commit_body=cand["body"][:1500],
                    source_files=src_files,
                    test_files=test_files,
                    gold_patch=gold_patch,
                    baseline_failure_tail=failure_tail,
                    packed_files=packed.file_count,
                    packed_chars=packed.char_count,
                    est_context_tokens=packed.est_tokens,
                    repo_sha256=packed.sha256,
                    truncated=packed.truncated,
                )
            )
    finally:
        rmtree_force(tmpdir)

    return verified


def save_tasks_jsonl(tasks: Sequence[MinedTask], path: Path) -> None:
    """Write mined tasks to JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for task in tasks:
            fh.write(json.dumps(asdict(task), ensure_ascii=False, allow_nan=False) + "\n")


def load_tasks_jsonl(path: Path) -> list[MinedTask]:
    """Load mined tasks from JSONL."""
    tasks: list[MinedTask] = []
    if not safe_is_file(path):
        return tasks
    with path.open("r", encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(raw, dict):
                tasks.append(MinedTask(**raw))
    return tasks
