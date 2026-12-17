"""Deterministic, lossless repository packer for whole-repo long-context prompts."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from ._utils import normalize_rel_path

DEFAULT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".pyi",
        ".toml",
        ".cfg",
        ".ini",
        ".yml",
        ".yaml",
        ".json",
        ".md",
        ".rst",
        ".txt",
    }
)

SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".tox",
        ".nox",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "__pycache__",
        "node_modules",
        "dist",
        "build",
        ".eggs",
        "htmlcov",
        ".venv",
        "venv",
    }
)


@dataclass(frozen=True)
class PackedRepo:
    """Result of deterministically packing a repository directory."""

    text: str
    file_count: int
    char_count: int
    est_tokens: int
    sha256: str
    included_files: tuple[str, ...]
    truncated: bool = False


def estimate_tokens(text: str) -> int:
    """Conservative character-based token estimate (~3.6 chars/token for code)."""
    return max(1, int(len(text) / 3.6))


def pack_repository(
    repo_dir: Path,
    *,
    extensions: Iterable[str] = DEFAULT_EXTENSIONS,
    max_file_bytes: int = 300_000,
    max_total_chars: int = 12_000_000,
    exclude_paths: Iterable[str] = (),
    include_docs: bool = True,
) -> PackedRepo:
    """Pack a repository deterministically in sorted relative-path order.

    Sorted path ordering guarantees zero positional leakage of which file
    contains a bug while preserving identical prefixes across rollouts.
    """
    ext_set = {e.lower() for e in extensions}
    if not include_docs:
        ext_set -= {".md", ".rst", ".txt"}
    excluded = {normalize_rel_path(p) for p in exclude_paths}

    candidates: list[tuple[str, Path]] = []
    for path in repo_dir.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(repo_dir).parts
        if any(part in SKIP_DIRS or part.endswith(".egg-info") for part in rel_parts):
            continue
        rel_posix = path.relative_to(repo_dir).as_posix()
        if rel_posix in excluded:
            continue
        if path.suffix.lower() not in ext_set:
            continue
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if size == 0 or size > max_file_bytes:
            continue
        candidates.append((rel_posix, path))

    candidates.sort(key=lambda item: item[0])

    parts: list[str] = []
    included: list[str] = []
    total_chars = 0
    truncated = False

    for rel_posix, path in candidates:
        try:
            content = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        block = f'<file path="{rel_posix}">\n{content}\n</file>'
        if total_chars + len(block) + 1 > max_total_chars:
            truncated = True
            break
        parts.append(block)
        included.append(rel_posix)
        total_chars += len(block) + 1

    packed_text = "\n".join(parts)
    digest = hashlib.sha256(packed_text.encode("utf-8")).hexdigest()
    return PackedRepo(
        text=packed_text,
        file_count=len(included),
        char_count=len(packed_text),
        est_tokens=estimate_tokens(packed_text),
        sha256=digest,
        included_files=tuple(included),
        truncated=truncated,
    )
