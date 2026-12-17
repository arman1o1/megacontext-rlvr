"""Offline CPU-runnable unit tests for megacontext-rlvr."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
from pathlib import Path

import httpx
import pyarrow.parquet as pq
import pytest

from megacontext_rlvr.builder import build_datasets, context_bucket_label, pass_at_k
from megacontext_rlvr.client import SubQClient
from megacontext_rlvr.miner import is_source_file, is_test_file
from megacontext_rlvr.packer import estimate_tokens, pack_repository
from megacontext_rlvr.patcher import (
    EditBlock,
    _is_protected_modification,
    apply_edit_blocks,
    apply_response_patch,
    extract_unified_diff,
    parse_edit_blocks,
    run_pytest,
    verify_patch_in_worktree,
)
from megacontext_rlvr.report import generate_html_report
from megacontext_rlvr.runner import InFlightTokenLimiter, SlidingWindowTPMLimiter


def test_pack_repository_deterministic_order(tmp_path: Path) -> None:
    (tmp_path / "b.py").write_text("x = 2\n", encoding="utf-8")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("ignored\n", encoding="utf-8")

    p1 = pack_repository(tmp_path)
    p2 = pack_repository(tmp_path)

    assert p1.sha256 == p2.sha256
    assert p1.included_files == ("a.py", "b.py")
    assert p1.file_count == 2
    assert p1.text.index('path="a.py"') < p1.text.index('path="b.py"')
    assert estimate_tokens(p1.text) >= 1


def test_parse_and_apply_search_replace(tmp_path: Path) -> None:
    src = tmp_path / "pkg" / "math_ops.py"
    src.parent.mkdir(parents=True)
    src.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")

    model_output = """Here is the fix:
<<<<<<< SEARCH path=pkg/math_ops.py
def add(a, b):
    return a - b
=======
def add(a, b):
    return a + b
>>>>>>> REPLACE
"""
    blocks = parse_edit_blocks(model_output)
    assert len(blocks) == 1
    assert blocks[0].path == "pkg/math_ops.py"

    ok, modified, err = apply_edit_blocks(tmp_path, blocks)
    assert ok, err
    assert modified == ["pkg/math_ops.py"]
    assert "return a + b" in src.read_text(encoding="utf-8")


def test_apply_rejects_path_traversal(tmp_path: Path) -> None:
    blk = EditBlock(path="../escape.py", search="a", replace="b")
    ok, _, err = apply_edit_blocks(tmp_path, [blk])
    assert not ok
    assert "escapes repo root" in err


def test_extract_unified_diff() -> None:
    text = "```diff\n--- a/foo.py\n+++ b/foo.py\n@@ -1 +1 @@\n-old\n+new\n```"
    diff = extract_unified_diff(text)
    assert diff is not None
    assert "--- a/foo.py" in diff


def test_file_classification() -> None:
    assert is_source_file("src/pkg/core.py")
    assert not is_source_file("tests/test_core.py")
    assert not is_source_file("docs/conf.py")
    assert is_test_file("tests/test_core.py")
    assert is_test_file("pkg/foo_test.py")


def test_pass_at_k_and_buckets() -> None:
    assert pass_at_k(4, 0, 1) == 0.0
    assert pass_at_k(4, 4, 1) == 1.0
    assert pytest.approx(pass_at_k(4, 2, 1)) == 0.5
    assert pytest.approx(pass_at_k(4, 1, 4)) == 1.0
    assert context_bucket_label(180_000) == "0-250K"
    assert context_bucket_label(1_350_000) == "1M-2M"
    assert context_bucket_label(2_200_000) == "2M-4M"


def test_build_datasets_and_report(tmp_path: Path) -> None:
    tasks_path = tmp_path / "tasks.jsonl"
    rollouts_path = tmp_path / "rollouts.jsonl"
    out_dir = tmp_path / "data"
    report_path = tmp_path / "report.html"

    task = {
        "task_id": "demo__abc1234567",
        "repo": "org/demo",
        "repo_url": "https://github.com/org/demo.git",
        "base_commit": "0000000",
        "fix_commit": "1111111",
        "commit_subject": "Fix edge case",
        "commit_body": "",
        "source_files": ["demo.py"],
        "test_files": ["tests/test_demo.py"],
        "gold_patch": "",
        "baseline_failure_tail": "AssertionError",
        "packed_files": 10,
        "packed_chars": 400000,
        "est_context_tokens": 111111,
        "repo_sha256": "deadbeef",
        "truncated": False,
    }
    tasks_path.write_text(json.dumps(task) + "\n", encoding="utf-8")

    r_pass = {
        "rollout_id": "demo__abc1234567__r0_low",
        "task_id": "demo__abc1234567",
        "repo": "org/demo",
        "base_commit": "0000000",
        "fix_commit": "1111111",
        "rollout_index": 0,
        "reasoning_effort": "low",
        "model": "subq-savant-1.4",
        "prompt_tokens": 1_200_000,
        "cached_tokens": 0,
        "completion_tokens": 500,
        "reasoning_tokens": 300,
        "total_tokens": 1_200_500,
        "api_latency_s": 12.5,
        "finish_reason": "stop",
        "http_status": 200,
        "api_error": "",
        "reasoning": "Locate bug in demo.py",
        "response_content": "<<<<<<< SEARCH path=demo.py\na\n=======\nb\n>>>>>>> REPLACE",
        "verified_passed": True,
        "reward": 1.0,
        "verify_status": "passed",
        "files_modified": ["demo.py"],
        "verify_duration_s": 1.2,
        "verify_error": "",
        "verify_stdout_tail": "1 passed",
        "timestamp_unix": 1700000000.0,
    }
    r_fail = dict(r_pass)
    r_fail.update(
        {
            "rollout_id": "demo__abc1234567__r1_high",
            "rollout_index": 1,
            "reasoning_effort": "high",
            "cached_tokens": 1_190_000,
            "verified_passed": False,
            "reward": 0.0,
            "verify_status": "test_failed",
            "verify_error": "pytest exited with code 1",
        }
    )
    rollouts_path.write_text(
        json.dumps(r_pass) + "\n" + json.dumps(r_fail) + "\n", encoding="utf-8"
    )

    summary = build_datasets(tasks_path, rollouts_path, out_dir)
    assert summary["rollouts_total"] == 2
    assert summary["sft_verified_count"] == 1
    assert summary["dpo_pairs_count"] == 1
    assert summary["tokens"]["total"] == 2_401_000

    # Verify Parquet files are readable
    assert pq.read_table(out_dir / "sft_verified.parquet").num_rows == 1
    assert pq.read_table(out_dir / "dpo_pairs.parquet").num_rows == 1

    generate_html_report(summary, report_path)
    html_text = report_path.read_text(encoding="utf-8")
    assert "megacontext-rlvr" in html_text
    assert "<svg" in html_text


def test_async_limiters() -> None:
    async def run() -> None:
        inflight = InFlightTokenLimiter(max_inflight_tokens=1_000_000, max_requests=2)
        tpm = SlidingWindowTPMLimiter(max_tpm=2_000_000, window_s=1.0)
        await tpm.acquire(500_000)
        await inflight.acquire(600_000)
        await inflight.release(600_000)

    asyncio.run(run())


def test_cli_status_and_breadth_first(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from megacontext_rlvr.cli import build_parser, main

    parser = build_parser()
    args = parser.parse_args(
        [
            "run",
            "--tasks",
            "t.jsonl",
            "--repos-dir",
            "r",
            "--rollouts",
            "o.jsonl",
            "--breadth-first",
        ]
    )
    assert args.breadth_first is True

    tasks_path = tmp_path / "tasks.jsonl"
    rollouts_path = tmp_path / "rollouts.jsonl"
    tasks_path.write_text(
        json.dumps(
            {
                "task_id": "demo__1",
                "repo": "org/demo",
                "repo_url": "https://example.com/demo.git",
                "base_commit": "0",
                "fix_commit": "1",
                "commit_subject": "s",
                "commit_body": "",
                "source_files": ["a.py"],
                "test_files": ["tests/test_a.py"],
                "gold_patch": "",
                "baseline_failure_tail": "",
                "packed_files": 1,
                "packed_chars": 100,
                "est_context_tokens": 25,
                "repo_sha256": "abc",
                "truncated": False,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    rollouts_path.write_text(
        json.dumps(
            {
                "rollout_id": "demo__1__r0_low",
                "task_id": "demo__1",
                "http_status": 200,
                "total_tokens": 1_000_000,
                "prompt_tokens": 990_000,
                "cached_tokens": 500_000,
                "verified_passed": True,
                "timestamp_unix": 1700000000.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    main(
        [
            "status",
            "--tasks",
            str(tasks_path),
            "--rollouts",
            str(rollouts_path),
            "--target-tokens",
            "10000000",
        ]
    )
    out = capsys.readouterr().out
    assert "10.0%" in out
    assert "1/1 tasks evaluated" in out


def test_patch_security_and_edge_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    src_file = tmp_path / "src" / "app.py"
    src_file.write_bytes(b"def f():\n    return 1\n")
    test_file = tmp_path / "tests" / "test_app.py"
    test_file.write_bytes(b"def test_f():\n    assert True\n")

    # Reject empty search, drive colons, NUL bytes, and reserved DOS names
    for bad in (
        EditBlock(path="src/app.py", search="", replace="x"),
        EditBlock(path="D:src/app.py", search="1", replace="2"),
        EditBlock(path="src/app.py\x00.py", search="1", replace="2"),
        EditBlock(path="src/CON.py", search="1", replace="2"),
    ):
        ok, _, _ = apply_edit_blocks(tmp_path, [bad])
        assert not ok

    # Normalize inner ../ traversal so tamper protection catches held-out test edits
    ok, modified, err = apply_edit_blocks(
        tmp_path,
        [EditBlock(path="src/../tests/test_app.py", search="assert True", replace="assert True")],
    )
    assert ok, err
    assert modified == ["tests/test_app.py"]
    resolved_tests = {os.path.normcase(str(test_file.resolve()))}
    assert _is_protected_modification(tmp_path.resolve(), modified[0], resolved_tests)
    assert _is_protected_modification(tmp_path.resolve(), "TESTS/TEST_APP.PY", resolved_tests)
    assert _is_protected_modification(tmp_path.resolve(), "tests/conftest.py", resolved_tests)

    # Preserve LF endings on Windows after edit
    ok, _, err = apply_edit_blocks(
        tmp_path,
        [EditBlock(path=".\\src\\app.py", search="return 1", replace="return 2")],
    )
    assert ok, err
    assert b"\r\n" not in src_file.read_bytes()

    # Empty diff fence returns None; diff at index 0 works; symlink 120000 is rejected
    assert extract_unified_diff("```diff\n\n```") is None
    diff0 = "--- a/src/app.py\n+++ b/src/app.py\n@@ -1 +1 @@\n-a\n+b"
    assert extract_unified_diff(diff0) is not None
    symlink_diff = (
        "```diff\n"
        "diff --git a/evil b/evil\n"
        "new file mode 120000\n"
        "index 0000000..1111111\n"
        "--- /dev/null\n"
        "+++ b/evil\n"
        "@@ -0,0 +1 @@\n"
        "+/etc/passwd\n"
        "```"
    )
    ok_sym, _, err_sym = apply_response_patch(tmp_path, symlink_diff)
    assert not ok_sym
    assert "120000" in err_sym

    # Untracked file creation via git apply is reported in modified files
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    new_test_diff = (
        "```diff\n"
        "diff --git a/tests/conftest.py b/tests/conftest.py\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/tests/conftest.py\n"
        "@@ -0,0 +1 @@\n"
        "+# hook\n"
        "```"
    )
    ok_new, mods_new, err_new = apply_response_patch(tmp_path, new_test_diff)
    assert ok_new, err_new
    assert "tests/conftest.py" in mods_new

    # Empty test_files rejected before cloning
    res_empty_tests = verify_patch_in_worktree(tmp_path, "HEAD", "HEAD", [], diff0)
    assert res_empty_tests.status == "infra_error"

    # Secrets in parent env are stripped from pytest subprocess
    monkeypatch.setenv("SUBQ_API_KEY", "secret-should-not-leak")
    probe = tmp_path / "tests" / "test_env.py"
    probe.write_text(
        "import os\ndef test_no_secret():\n    assert 'SUBQ_API_KEY' not in os.environ\n",
        encoding="utf-8",
    )
    rc, out, err_out, _ = run_pytest(tmp_path, ["tests/test_env.py"])
    assert rc == 0, out + err_out


def test_bom_null_fields_4m_bucket_and_stale_parquet(tmp_path: Path) -> None:
    tasks_path = tmp_path / "tasks.jsonl"
    rollouts_path = tmp_path / "rollouts.jsonl"
    out_dir = tmp_path / "data"

    task = {"task_id": "t__1", "repo": "org/repo", "commit_subject": "Fix"}
    tasks_path.write_bytes(("\ufeff" + json.dumps(task) + "\nnull\n{bad\n").encode("utf-8"))

    r_pass = {
        "rollout_id": "t__1__r0_low",
        "task_id": "t__1",
        "repo": "org/repo",
        "http_status": 200,
        "prompt_tokens": 4_600_000,
        "total_tokens": 4_600_100,
        "verified_passed": True,
        "reasoning": None,
        "response_content": "patch",
    }
    r_fail = {
        "rollout_id": "t__1__r1_high",
        "task_id": "t__1",
        "repo": "org/repo",
        "http_status": 200,
        "prompt_tokens": 4_600_000,
        "total_tokens": 4_600_100,
        "verified_passed": False,
        "reasoning": "thought",
        "response_content": None,
        "verify_status": "test_failed",
    }
    rollouts_path.write_bytes(
        ("\ufeff" + json.dumps(r_pass) + "\n" + json.dumps(r_fail) + "\n").encode("utf-8")
    )

    summary = build_datasets(tasks_path, rollouts_path, out_dir)
    assert summary["context_buckets"][0]["bucket"] == "4M+"
    dpo_rows = pq.read_table(out_dir / "dpo_pairs.parquet").to_pylist()
    assert dpo_rows[0]["rejected_patch"] == ""
    assert "None" not in dpo_rows[0]["rejected"]

    # Empty rebuild removes stale parquet splits
    rollouts_path.write_text("", encoding="utf-8")
    build_datasets(tasks_path, rollouts_path, out_dir)
    assert not (out_dir / "rollouts.parquet").exists()
    assert not (out_dir / "dpo_pairs.parquet").exists()


def test_report_escaping_and_no_em_dash(tmp_path: Path) -> None:
    summary = {
        "model": "<script>alert(1)</script>",
        "tasks_evaluated": None,
        "rollouts_total": None,
        "pass_at_1": None,
        "pass_at_4": None,
        "tokens": {"total": None, "cached": None, "reasoning": None, "cache_hit_rate": None},
        "per_repo": [
            {
                "repo": "org/<bad>",
                "tasks": 1,
                "rollouts": 2,
                "mean_prompt_tokens": 1000,
                "total_tokens": 2000,
                "pass_at_1": 0.5,
                "pass_at_4": 1.0,
            }
        ],
    }
    out_html = generate_html_report(summary, tmp_path / "report.html")
    content = out_html.read_text(encoding="utf-8")
    assert "\u2014" not in content
    assert "<script>alert(1)</script>" not in content
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in content
    assert "org/&lt;bad&gt;" in content


def test_windows_backslashes_and_cli_errors(tmp_path: Path) -> None:
    assert is_source_file(r"src\pkg\core.py")
    assert not is_source_file(r"docs\conf.py")
    assert is_test_file(r"tests\test_core.py")

    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "skip.py").write_text("y = 2\n", encoding="utf-8")
    packed = pack_repository(tmp_path, exclude_paths=[r"sub\skip.py"])
    assert packed.included_files == ("a.py",)

    from megacontext_rlvr.cli import main

    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                "build",
                "--tasks",
                str(tmp_path / "missing.jsonl"),
                "--rollouts",
                "r.jsonl",
                "--output-dir",
                "out",
            ]
        )
    assert exc_info.value.code != 0


def test_client_retries_malformed_200_and_no_final_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = 0
    sleep_calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(200, content=b"{not-json")
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": "ok", "reasoning": "r"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            },
        )

    async def fake_sleep(_delay: float) -> None:
        nonlocal sleep_calls
        sleep_calls += 1

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    async def run_ok() -> None:
        async with SubQClient(api_key="test-key", max_retries=2) as client:
            client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            res = await client.complete(system_prompt="s", user_prompt="u")
            assert res.http_status == 200
            assert res.content == "ok"

    asyncio.run(run_ok())
    assert attempts == 2
    assert sleep_calls == 1

    sleep_calls = 0

    def always_bad(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": []})

    async def run_fail() -> None:
        async with SubQClient(api_key="test-key", max_retries=2) as client:
            client._client = httpx.AsyncClient(transport=httpx.MockTransport(always_bad))
            res = await client.complete(system_prompt="s", user_prompt="u")
            assert res.http_status == 0
            assert "Exhausted retries" in res.error

    asyncio.run(run_fail())
    assert sleep_calls == 1
