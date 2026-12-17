"""Search-and-replace / unified-diff patch extraction, application, and pytest verification."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath

from ._utils import has_windows_reserved_name, is_test_file, normalize_rel_path, rmtree_force

SEARCH_REPLACE_RE = re.compile(
    r"<<<<<<< SEARCH\s+path=([^\r\n]+)\r?\n(.*?)\r?\n=======\r?\n(.*?)\r?\n>>>>>>> REPLACE",
    re.DOTALL,
)

ALT_SEARCH_REPLACE_RE = re.compile(
    r"(?:File:\s*`?([^\r\n`]+)`?\s*\r?\n+)```[^\r\n]*\r?\n<<<<<<< SEARCH\r?\n(.*?)\r?\n=======\r?\n(.*?)\r?\n>>>>>>> REPLACE\r?\n```",
    re.DOTALL,
)

DIFF_FENCE_RE = re.compile(r"```(?:diff|patch)\r?\n(.*?)```", re.DOTALL)

UNIFIED_HEADER_RE = re.compile(r"(?:^|\r?\n)(--- a/[^\r\n]+\r?\n\+\+\+ b/[^\r\n]+)")
SYMLINK_MODE_RE = re.compile(
    r"(?m)^(?:new file mode|old mode|new mode|deleted file mode)\s+120000\b|^index\s+\S+\s+120000\b"
)

_PROTECTED_CONFIG_NAMES = frozenset(
    {"conftest.py", "sitecustomize.py", "usercustomize.py", "pytest.ini", "tox.ini"}
)
_SAFE_PYTEST_ENV_KEYS = (
    "PATH",
    "PATHEXT",
    "SYSTEMROOT",
    "COMSPEC",
    "WINDIR",
    "TEMP",
    "TMP",
    "TMPDIR",
    "HOME",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "LANG",
    "LC_ALL",
    "TERM",
)


@dataclass(frozen=True)
class EditBlock:
    """Single deterministic search-and-replace edit against a relative file path."""

    path: str
    search: str
    replace: str


@dataclass
class VerificationResult:
    """Outcome of applying a model patch and executing deterministic pytest verification."""

    passed: bool
    reward: float
    status: str  # passed | parse_error | apply_error | test_failed | timeout | infra_error
    files_modified: list[str] = field(default_factory=list)
    exit_code: int = -1
    duration_s: float = 0.0
    stdout_tail: str = ""
    stderr_tail: str = ""
    error: str = ""


def parse_edit_blocks(response_text: str) -> list[EditBlock]:
    """Extract structured SEARCH/REPLACE edit blocks from model output."""
    blocks: list[EditBlock] = []
    for match in SEARCH_REPLACE_RE.finditer(response_text):
        path = match.group(1).strip().strip("`\"'")
        blocks.append(EditBlock(path=path, search=match.group(2), replace=match.group(3)))
    if blocks:
        return blocks

    for match in ALT_SEARCH_REPLACE_RE.finditer(response_text):
        path = match.group(1).strip().strip("`\"'")
        blocks.append(EditBlock(path=path, search=match.group(2), replace=match.group(3)))
    return blocks


def extract_unified_diff(response_text: str) -> str | None:
    """Extract a unified diff block if the model emitted a diff instead of SEARCH/REPLACE."""
    matches = DIFF_FENCE_RE.findall(response_text)
    if matches:
        cleaned = "\n".join(m.strip() for m in matches if m.strip())
        return f"{cleaned}\n" if cleaned else None
    header_match = UNIFIED_HEADER_RE.search(response_text)
    if header_match:
        return response_text[header_match.start(1) :].strip() + "\n"
    return None


def _resolve_repo_target(repo_root: Path, raw_path: str) -> tuple[Path, str] | None:
    """Validate and resolve a repo-relative path strictly inside repo_root."""
    if not raw_path or "\x00" in raw_path:
        return None
    rel = normalize_rel_path(raw_path.strip())
    if (
        not rel
        or rel.startswith("/")
        or PureWindowsPath(raw_path.strip()).drive
        or Path(rel).is_absolute()
    ):
        return None
    if has_windows_reserved_name(rel):
        return None
    try:
        target = (repo_root / rel).resolve()
        rel_canonical = target.relative_to(repo_root).as_posix()
    except (OSError, ValueError):
        return None
    if not rel_canonical or has_windows_reserved_name(rel_canonical):
        return None
    return target, rel_canonical


def apply_edit_blocks(repo_dir: Path, blocks: Sequence[EditBlock]) -> tuple[bool, list[str], str]:
    """Apply SEARCH/REPLACE edit blocks to repo_dir. Returns (ok, modified_files, error)."""
    if not blocks:
        return False, [], "No edit blocks found"

    repo_root = repo_dir.resolve()
    modified: list[str] = []
    for idx, blk in enumerate(blocks):
        if not blk.search:
            return False, modified, f"Block {idx}: empty search snippet"
        resolved = _resolve_repo_target(repo_root, blk.path)
        if resolved is None:
            return False, modified, f"Block {idx}: path escapes repo root: {blk.path}"
        target, rel_canonical = resolved
        try:
            is_regular = target.is_file() and not target.is_symlink()
        except OSError:
            is_regular = False
        if not is_regular:
            return False, modified, f"Block {idx}: file not found: {rel_canonical}"

        try:
            raw = target.read_bytes().decode("utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            return False, modified, f"Block {idx}: unable to read {rel_canonical}: {exc}"

        had_crlf = "\r\n" in raw
        original = raw.replace("\r\n", "\n")
        search_norm = blk.search.replace("\r\n", "\n")
        replace_norm = blk.replace.replace("\r\n", "\n")

        count = original.count(search_norm)
        if count == 0:
            # Fallback: strip trailing whitespace per line for resilient matching
            norm_orig_lines = [ln.rstrip() for ln in original.splitlines()]
            norm_search_lines = [ln.rstrip() for ln in search_norm.splitlines()]
            found_idx = -1
            n_s = len(norm_search_lines)
            if n_s > 0:
                for i in range(len(norm_orig_lines) - n_s + 1):
                    if norm_orig_lines[i : i + n_s] == norm_search_lines:
                        found_idx = i
                        break
            if found_idx == -1:
                return False, modified, f"Block {idx}: search snippet not found in {rel_canonical}"
            orig_lines = original.splitlines(keepends=True)
            rep_text = replace_norm
            if rep_text and not rep_text.endswith("\n"):
                rep_text += "\n"
            new_content = (
                "".join(orig_lines[:found_idx]) + rep_text + "".join(orig_lines[found_idx + n_s :])
            )
        else:
            new_content = original.replace(search_norm, replace_norm, 1)

        out_text = new_content.replace("\n", "\r\n") if had_crlf else new_content
        try:
            target.write_bytes(out_text.encode("utf-8"))
        except OSError as exc:
            return False, modified, f"Block {idx}: unable to write {rel_canonical}: {exc}"
        if rel_canonical not in modified:
            modified.append(rel_canonical)

    return True, modified, ""


def apply_response_patch(repo_dir: Path, response_text: str) -> tuple[bool, list[str], str]:
    """Apply either SEARCH/REPLACE blocks or unified diff from response_text."""
    blocks = parse_edit_blocks(response_text)
    if blocks:
        return apply_edit_blocks(repo_dir, blocks)

    diff_text = extract_unified_diff(response_text)
    if diff_text:
        if SYMLINK_MODE_RE.search(diff_text):
            return False, [], "Unified diff contains forbidden symlink mode 120000"
        proc = subprocess.run(
            ["git", "apply", "--whitespace=nowarn", "-"],
            input=diff_text,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=repo_dir,
            capture_output=True,
        )
        if proc.returncode == 0:
            st = subprocess.run(
                ["git", "-c", "core.quotepath=false", "diff", "--name-only", "--no-renames"],
                cwd=repo_dir,
                text=True,
                encoding="utf-8",
                errors="replace",
                capture_output=True,
            )
            untracked = subprocess.run(
                [
                    "git",
                    "-c",
                    "core.quotepath=false",
                    "ls-files",
                    "--others",
                    "--exclude-standard",
                ],
                cwd=repo_dir,
                text=True,
                encoding="utf-8",
                errors="replace",
                capture_output=True,
            )
            seen: set[str] = set()
            files: list[str] = []
            for ln in st.stdout.splitlines() + untracked.stdout.splitlines():
                norm = normalize_rel_path(ln.strip())
                if norm and norm not in seen:
                    seen.add(norm)
                    files.append(norm)
            return True, files, ""
        return False, [], f"git apply failed: {proc.stderr.strip()[:400]}"

    return False, [], "No valid SEARCH/REPLACE blocks or unified diff found in output"


def build_pythonpath(repo_dir: Path, extra_paths: Sequence[str] = ()) -> str:
    """Build PYTHONPATH prioritizing repo src/ and root."""
    paths: list[str] = []
    for candidate in (repo_dir / "src", repo_dir):
        if candidate.is_dir():
            paths.append(str(candidate))
    for ep in extra_paths:
        p = repo_dir / ep
        if p.is_dir():
            paths.append(str(p))
    existing = os.environ.get("PYTHONPATH", "")
    if existing:
        paths.append(existing)
    return os.pathsep.join(paths)


def run_pytest(
    repo_dir: Path,
    test_targets: Sequence[str],
    *,
    timeout_s: int = 60,
    extra_pythonpath: Sequence[str] = (),
    pytest_args: Sequence[str] = ("-q", "--tb=short", "--no-header"),
) -> tuple[int, str, str, float]:
    """Run pytest on test_targets in repo_dir and return (exit_code, stdout, stderr, duration)."""
    env = {key: os.environ[key] for key in _SAFE_PYTEST_ENV_KEYS if key in os.environ}
    env["PYTHONPATH"] = build_pythonpath(repo_dir, extra_pythonpath)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    cmd = [sys.executable, "-m", "pytest", *pytest_args, *test_targets]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=repo_dir,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
        return proc.returncode, proc.stdout, proc.stderr, time.perf_counter() - t0
    except subprocess.TimeoutExpired as exc:
        out = (
            exc.stdout.decode("utf-8", "replace")
            if isinstance(exc.stdout, bytes)
            else (exc.stdout or "")
        )
        err = (
            exc.stderr.decode("utf-8", "replace")
            if isinstance(exc.stderr, bytes)
            else (exc.stderr or "")
        )
        return 124, out, err, time.perf_counter() - t0


def _is_protected_modification(repo_root: Path, rel_path: str, resolved_test_set: set[str]) -> bool:
    """Return True if rel_path modifies a held-out test, test module, or pytest hook/config."""
    norm = normalize_rel_path(rel_path)
    if is_test_file(norm.lower()):
        return True
    if Path(norm).name.lower() in _PROTECTED_CONFIG_NAMES:
        return True
    try:
        candidate = (repo_root / norm).resolve()
        candidate.relative_to(repo_root)
    except (OSError, ValueError):
        return True
    if candidate.is_symlink():
        return True
    return os.path.normcase(str(candidate)) in resolved_test_set


def verify_patch_in_worktree(
    source_repo_dir: Path,
    base_commit: str,
    fix_commit: str,
    test_files: Sequence[str],
    response_text: str,
    *,
    timeout_s: int = 60,
    extra_pythonpath: Sequence[str] = (),
) -> VerificationResult:
    """Create an isolated temp repo at base_commit with fix_commit's test_files, apply patch, run pytest."""
    if not response_text or not response_text.strip():
        return VerificationResult(
            passed=False, reward=0.0, status="parse_error", error="Empty model output"
        )
    if not test_files:
        return VerificationResult(
            passed=False,
            reward=0.0,
            status="infra_error",
            error="No held-out test_files provided",
        )

    blocks = parse_edit_blocks(response_text)
    diff_text = None if blocks else extract_unified_diff(response_text)
    if not blocks and not diff_text:
        return VerificationResult(
            passed=False,
            reward=0.0,
            status="parse_error",
            error="No SEARCH/REPLACE block or unified diff found",
        )

    tmpdir = Path(tempfile.mkdtemp(prefix="mc_verify_"))
    try:
        # Fast local clone using --shared so no objects are duplicated on disk
        subprocess.run(
            [
                "git",
                "clone",
                "-c",
                "core.longpaths=true",
                "--shared",
                "--no-checkout",
                str(source_repo_dir),
                str(tmpdir),
            ],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        subprocess.run(
            ["git", "checkout", "-q", base_commit],
            cwd=tmpdir,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        # Overlay the ground-truth test files from fix_commit
        subprocess.run(
            ["git", "checkout", "-q", fix_commit, "--", *test_files],
            cwd=tmpdir,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

        ok, modified, err = apply_response_patch(tmpdir, response_text)
        if not ok:
            return VerificationResult(
                passed=False,
                reward=0.0,
                status="apply_error",
                files_modified=modified,
                error=err,
            )

        # Ensure the model did not cheat by modifying held-out tests or pytest hooks
        repo_root = tmpdir.resolve()
        resolved_test_set = {
            os.path.normcase(str((repo_root / normalize_rel_path(tf)).resolve()))
            for tf in test_files
        }
        cheated = [
            f for f in modified if _is_protected_modification(repo_root, f, resolved_test_set)
        ]
        if cheated:
            return VerificationResult(
                passed=False,
                reward=0.0,
                status="apply_error",
                files_modified=modified,
                error=f"Patch modified held-out test files: {cheated}",
            )

        rc, out, err_out, dt = run_pytest(
            tmpdir, test_files, timeout_s=timeout_s, extra_pythonpath=extra_pythonpath
        )
        if rc == 124:
            return VerificationResult(
                passed=False,
                reward=0.0,
                status="timeout",
                files_modified=modified,
                exit_code=rc,
                duration_s=dt,
                stdout_tail=out[-1500:],
                stderr_tail=err_out[-1000:],
                error=f"pytest timed out after {timeout_s}s",
            )
        if rc == 0:
            return VerificationResult(
                passed=True,
                reward=1.0,
                status="passed",
                files_modified=modified,
                exit_code=rc,
                duration_s=dt,
                stdout_tail=out[-1500:],
                stderr_tail=err_out[-1000:],
            )
        return VerificationResult(
            passed=False,
            reward=0.0,
            status="test_failed",
            files_modified=modified,
            exit_code=rc,
            duration_s=dt,
            stdout_tail=out[-1500:],
            stderr_tail=err_out[-1000:],
            error=f"pytest exited with code {rc}",
        )
    except Exception as exc:
        return VerificationResult(
            passed=False, reward=0.0, status="infra_error", error=str(exc)[:400]
        )
    finally:
        rmtree_force(tmpdir)
