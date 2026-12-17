"""Shared filesystem, path, and sanitization utilities."""

from __future__ import annotations

import math
import os
import re
import shutil
import stat
import sys
import time
from pathlib import Path
from typing import Any

TEST_PATH_RE = re.compile(r"(^|/)tests?/|(^|/)test_[^/]+\.py$|_test\.py$")

_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


def normalize_rel_path(path: str) -> str:
    """Normalize path separators to POSIX forward slashes and strip leading './'."""
    norm = path.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    return norm


def has_windows_reserved_name(rel_path: str) -> bool:
    """Return True if any path segment matches a reserved Windows DOS device name."""
    for part in normalize_rel_path(rel_path).split("/"):
        stem = part.split(".", 1)[0].upper()
        if stem in _WINDOWS_RESERVED_NAMES:
            return True
    return False


def is_test_file(path: str) -> bool:
    """Return True if relative path looks like a Python test file."""
    norm = normalize_rel_path(path)
    return norm.endswith(".py") and bool(TEST_PATH_RE.search(norm))


def safe_is_file(path: Path) -> bool:
    """Return True if path is a regular file, guarding malformed paths on Windows."""
    try:
        return path.is_file()
    except (OSError, ValueError):
        return False


def finite_float(value: Any, default: float = 0.0) -> float:
    """Convert value to a finite float or return default."""
    if value is None:
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    return num if math.isfinite(num) else default


def _on_rm_error(func: Any, target: str, _exc_info: Any) -> None:
    try:
        os.chmod(target, stat.S_IWRITE)
    except OSError:
        pass
    try:
        func(target)
    except OSError:
        pass


def rmtree_force(path: Path, retries: int = 3) -> None:
    """Remove a directory tree reliably on Windows even with read-only .git files."""
    if not path.exists():
        return
    for attempt in range(retries):
        if sys.version_info >= (3, 12):
            shutil.rmtree(path, onexc=_on_rm_error)
        else:
            shutil.rmtree(path, onerror=_on_rm_error)
        if not path.exists():
            return
        if attempt + 1 < retries:
            time.sleep(0.05 * (attempt + 1))
