# megacontext-rlvr

[![CI](https://github.com/arman1o1/megacontext-rlvr/actions/workflows/ci.yml/badge.svg)](https://github.com/arman1o1/megacontext-rlvr/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Live Report](https://img.shields.io/badge/Interactive-Report-0ea5e9.svg)](https://arman1o1.github.io/megacontext-rlvr/)

**Whole-Repository Long-Context (180K–2.2M+ Token) RLVR, SFT, and DPO Dataset Generator & Benchmark Harness**

`megacontext-rlvr` mines real historical `FAIL_TO_PASS` bug-fix commits directly from open-source Python repositories, packs the **entire unmodified repository** into a single deterministic long-context prompt (no RAG, no BM25, no truncation), executes multi-rollout reasoning sweeps against **SubQ Savant 1.4 (4M context)** with dual in-flight + TPM rate governance, verifies every candidate patch inside an isolated `--shared` git clone with `pytest`, and exports Hugging Face-ready **Parquet/JSONL** splits (`tasks`, `rollouts`, `sft_verified`, and exact `dpo_pairs`).

## Empirical Benchmark Snapshot (`subq-savant-1.4`)

Bundled in `data/` (103.90M unique verified tokens across 110 unique rollouts, 21 evaluated tasks, and all 5 repositories; interactive dashboard at [`docs/index.html`](docs/index.html)):

| Metric | Value |
| :--- | :--- |
| Mined & Verified Real Git-History Tasks | **110** across 5 OSS repos (`networkx`, `sqlglot`, `rich`, `marshmallow`, `more-itertools`) |
| Evaluated Tasks / Unique Rollouts | **21 tasks** / **110 unique rollouts** (`103,896,274` unique verified tokens, **62.0%** prefix cache hit rate) |
| Overall Pass Rates | **pass@1: 64.9%** · **pass@2: 68.7%** · **pass@4: 70.9%** |
| Verified SFT Reasoning Traces (`reward == 1.0`) | **78** (native `<think>` traces + exact verified surgical patches) |
| Exact DPO Preference Pairs (`chosen` vs `rejected`) | **83** (same task, deterministically verified reward margin `1.0`) |

### Context-Length Scaling

| Context Bucket | Mean Prompt Tokens | Tasks | Rollouts | pass@1 | pass@4 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `0-250K` (`more-itertools`, `marshmallow`) | 198,841 | 8 | 57 | 84.2% | 87.5% |
| `1M-2M` (`Textualize/rich`, `tobymao/sqlglot`) | 1,410,656 | 7 | 31 | 51.6% | 41.5% |
| `2M-4M` (`networkx/networkx`) | 2,186,804 | 6 | 22 | 63.6% | **83.2%** |

### 3-Tier Reasoning Effort Ablation (`low` vs `high` vs `max`)

| `reasoning_effort` | Rollouts | Pass Rate | Mean Reasoning Tokens | Mean Latency |
| :--- | ---: | ---: | ---: | ---: |
| `low` | 63 | 66.7% | 5,489 | 91.8s |
| `high` | 25 | 72.0% | 5,749 | 84.0s |
| `max` | 22 | **81.8%** | 8,695 | 125.9s |

## Architecture

- **`packer.py`**: Deterministic alphabetical-path repository packer (`<file path="...">`) with SHA-256 content digests and zero positional bug leakage.
- **`miner.py`**: Automated real git-history `FAIL_TO_PASS` commit miner (verifies `PASS` at `fix_commit` and strict `pytest` exit code `1` at `base_commit` + held-out tests).
- **`patcher.py`**: Structured `SEARCH/REPLACE` and unified-diff applier with path-traversal guards, held-out test-file tamper protection, and isolated `--shared` git clone `pytest` verification.
- **`runner.py`**: Resumable JSONL-checkpointed async rollout engine with prefix-cache priming, `--breadth-first` task scheduling, `InFlightTokenLimiter` (4.85M cap + pre-calibrated per-repo tokenizer ratios), and `SlidingWindowTPMLimiter` (4.9M TPM cap).
- **`builder.py` & `report.py`**: Exports Hugging Face-ready Zstd-compressed Parquet/JSONL splits (`tasks`, `rollouts`, `sft_verified`, `dpo_pairs`), `summary.json`, and a self-contained HTML/SVG dashboard.
- **`cli.py`**: Unified CLI (`megacontext-rlvr mine | run | build | status`).

## Quickstart

```bash
pip install -e ".[dev]"
pytest -v

# Inspect bundled 103.90M-token checkpoint
megacontext-rlvr status --tasks data/tasks.jsonl --rollouts data/rollouts.jsonl
```

### Run Your Own Rollouts

```bash
export SUBQ_API_KEY="your-key"

megacontext-rlvr mine --repos-json repos.json --repos-dir ./repos --output data/tasks.jsonl
megacontext-rlvr run \
  --tasks data/tasks.jsonl \
  --repos-dir ./repos \
  --rollouts data/rollouts.jsonl \
  --efforts low,low,high,max \
  --breadth-first \
  --concurrency 4 \
  --max-tokens 24000
megacontext-rlvr build --tasks data/tasks.jsonl --rollouts data/rollouts.jsonl --output-dir data --report docs/index.html
```

## License

MIT
