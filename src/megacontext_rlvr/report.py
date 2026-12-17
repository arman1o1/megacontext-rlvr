"""Self-contained HTML/SVG empirical report generator for megacontext-rlvr."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def _svg_bar_chart(
    rows: list[tuple[str, float, float, str]],
    *,
    title: str,
    width: int = 860,
) -> str:
    """Render a clean grouped SVG bar chart for pass@1 vs pass@4."""
    row_h = 44
    pad_l = 220
    pad_r = 185
    pad_t = 44
    pad_b = 24
    chart_w = width - pad_l - pad_r
    height = pad_t + max(1, len(rows)) * row_h + pad_b

    parts = [
        (
            f'<svg viewBox="0 0 {width} {height}" width="100%" xmlns="http://www.w3.org/2000/svg" '
            f'style="background:#0f172a;border-radius:12px;font-family:system-ui,-apple-system,sans-serif">'
        ),
        f'<text x="16" y="26" fill="#f8fafc" font-size="14" font-weight="600">{html.escape(title)}</text>',
        f'<rect x="{width - 240}" y="14" width="12" height="12" rx="2" fill="#38bdf8"/>',
        f'<text x="{width - 222}" y="24" fill="#cbd5e1" font-size="12">pass@1</text>',
        f'<rect x="{width - 155}" y="14" width="12" height="12" rx="2" fill="#34d399"/>',
        f'<text x="{width - 137}" y="24" fill="#cbd5e1" font-size="12">pass@4</text>',
    ]

    for idx, (label, p1, p4, note) in enumerate(rows):
        y = pad_t + idx * row_h
        w1 = max(2, int(chart_w * min(1.0, max(0.0, p1))))
        w4 = max(2, int(chart_w * min(1.0, max(0.0, p4))))
        parts.append(
            f'<text x="{pad_l - 10}" y="{y + 20}" text-anchor="end" fill="#e2e8f0" font-size="12">{html.escape(label)}</text>'
        )
        parts.append(
            f'<rect x="{pad_l}" y="{y + 4}" width="{chart_w}" height="12" rx="3" fill="#1e293b"/>'
        )
        parts.append(
            f'<rect x="{pad_l}" y="{y + 4}" width="{w1}" height="12" rx="3" fill="#38bdf8"/>'
        )
        parts.append(
            f'<rect x="{pad_l}" y="{y + 20}" width="{chart_w}" height="12" rx="3" fill="#1e293b"/>'
        )
        parts.append(
            f'<rect x="{pad_l}" y="{y + 20}" width="{w4}" height="12" rx="3" fill="#34d399"/>'
        )
        parts.append(
            f'<text x="{pad_l + chart_w + 10}" y="{y + 21}" fill="#94a3b8" font-size="11">'
            f"{p1 * 100:.1f}% / {p4 * 100:.1f}% ({html.escape(note)})</text>"
        )

    parts.append("</svg>")
    return "\n".join(parts)


def generate_html_report(summary: dict[str, Any], out_path: Path) -> Path:
    """Write a standalone HTML/SVG empirical dashboard from summary.json."""
    tok = summary.get("tokens") or {}
    total_tok = int(tok.get("total") or 0)
    cached_tok = int(tok.get("cached") or 0)
    reason_tok = int(tok.get("reasoning") or 0)
    cache_hit = float(tok.get("cache_hit_rate") or 0.0)
    p1_overall = float(summary.get("pass_at_1") or 0.0)
    p4_overall = float(summary.get("pass_at_4") or 0.0)

    bucket_rows = [
        (
            str(b.get("bucket") or ""),
            float(b.get("pass_at_1") or 0.0),
            float(b.get("pass_at_4") or 0.0),
            f"{int(b.get('tasks') or 0)} tasks",
        )
        for b in (summary.get("context_buckets") or [])
    ]
    repo_rows = [
        (
            str(r.get("repo") or ""),
            float(r.get("pass_at_1") or 0.0),
            float(r.get("pass_at_4") or 0.0),
            f"{round(int(r.get('mean_prompt_tokens') or 0) / 1000)}K tok",
        )
        for r in sorted(
            summary.get("per_repo") or [],
            key=lambda x: int(x.get("mean_prompt_tokens") or 0),
        )
    ]

    bucket_svg = _svg_bar_chart(
        bucket_rows, title="Verification Pass Rate by Whole-Repo Context Length"
    )
    repo_svg = _svg_bar_chart(
        repo_rows, title="Verification Pass Rate by Repository (Sorted by Context Size)"
    )

    effort_html_rows = ""
    for eff, st in (summary.get("effort_ablation") or {}).items():
        effort_html_rows += (
            f"<tr><td><strong>{html.escape(str(eff))}</strong></td>"
            f"<td>{int(st.get('rollouts') or 0):,}</td>"
            f"<td>{int(st.get('passed') or 0):,}</td>"
            f"<td>{float(st.get('pass_rate') or 0.0) * 100:.1f}%</td>"
            f"<td>{float(st.get('mean_reasoning_tokens') or 0.0):,.0f}</td>"
            f"<td>{float(st.get('mean_latency_s') or 0.0):.1f}s</td></tr>"
        )

    repo_html_rows = ""
    for r in sorted(
        summary.get("per_repo") or [],
        key=lambda x: int(x.get("total_tokens") or 0),
        reverse=True,
    ):
        repo_html_rows += (
            f"<tr><td><code>{html.escape(str(r.get('repo') or ''))}</code></td>"
            f"<td>{int(r.get('tasks') or 0):,}</td>"
            f"<td>{int(r.get('rollouts') or 0):,}</td>"
            f"<td>{int(r.get('mean_prompt_tokens') or 0):,}</td>"
            f"<td>{int(r.get('total_tokens') or 0) / 1e6:.2f}M</td>"
            f"<td>{float(r.get('pass_at_1') or 0.0) * 100:.1f}%</td>"
            f"<td>{float(r.get('pass_at_4') or 0.0) * 100:.1f}%</td></tr>"
        )

    status_badges = " ".join(
        f'<span class="badge">{html.escape(str(k))}: <strong>{int(v or 0):,}</strong></span>'
        for k, v in sorted((summary.get("verify_status_counts") or {}).items())
    )

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>megacontext-rlvr Empirical Report ({total_tok / 1e9:.3f}B Tokens)</title>
<style>
  body {{ margin:0; padding:32px; background:#020617; color:#e2e8f0; font-family:system-ui,-apple-system,sans-serif; line-height:1.5; }}
  .wrap {{ max-width:980px; margin:0 auto; }}
  h1 {{ font-size:28px; margin:0 0 8px; color:#f8fafc; }}
  h2 {{ font-size:18px; margin:32px 0 12px; color:#38bdf8; }}
  .sub {{ color:#94a3b8; margin-bottom:24px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(175px,1fr)); gap:12px; margin-bottom:24px; }}
  .card {{ background:#0f172a; border:1px solid #1e293b; border-radius:10px; padding:16px; }}
  .k {{ font-size:12px; color:#94a3b8; text-transform:uppercase; letter-spacing:.04em; }}
  .v {{ font-size:24px; font-weight:700; color:#f8fafc; margin-top:4px; }}
  table {{ width:100%; border-collapse:collapse; background:#0f172a; border-radius:10px; overflow:hidden; margin-bottom:20px; }}
  th, td {{ text-align:left; padding:10px 12px; border-bottom:1px solid #1e293b; font-size:13px; }}
  th {{ color:#94a3b8; font-weight:600; background:#0b1220; }}
  .badge {{ display:inline-block; background:#1e293b; padding:5px 10px; border-radius:999px; font-size:12px; margin:4px 6px 4px 0; }}
  code {{ color:#7dd3fc; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>megacontext-rlvr \u2013 Whole-Repo Long-Context RLVR &amp; DPO Corpus</h1>
  <div class="sub">Model: <code>{html.escape(str(summary.get("model") or "subq-savant-1.4"))}</code> \u00b7 Deterministically verified via isolated <code>--shared</code> git clone <code>pytest</code> execution</div>

  <div class="grid">
    <div class="card"><div class="k">Total Tokens</div><div class="v">{total_tok / 1e9:.3f}B</div></div>
    <div class="card"><div class="k">Verified Tasks</div><div class="v">{int(summary.get("tasks_evaluated") or 0):,}</div></div>
    <div class="card"><div class="k">Total Rollouts</div><div class="v">{int(summary.get("rollouts_total") or 0):,}</div></div>
    <div class="card"><div class="k">pass@1 / pass@4</div><div class="v">{p1_overall * 100:.1f}% / {p4_overall * 100:.1f}%</div></div>
    <div class="card"><div class="k">Verified SFT Traces</div><div class="v">{int(summary.get("sft_verified_count") or 0):,}</div></div>
    <div class="card"><div class="k">Exact DPO Pairs</div><div class="v">{int(summary.get("dpo_pairs_count") or 0):,}</div></div>
    <div class="card"><div class="k">Cached Input Tokens</div><div class="v">{cached_tok / 1e6:.1f}M ({cache_hit * 100:.1f}%)</div></div>
    <div class="card"><div class="k">Reasoning Tokens</div><div class="v">{reason_tok / 1e6:.2f}M</div></div>
  </div>

  <h2>Context-Length Scaling</h2>
  {bucket_svg}

  <h2>Reasoning Effort Ablation</h2>
  <table>
    <thead><tr><th>Effort</th><th>Rollouts</th><th>Passed</th><th>Pass Rate</th><th>Mean Reasoning Tokens</th><th>Mean Latency</th></tr></thead>
    <tbody>{effort_html_rows}</tbody>
  </table>

  <h2>Repository Breakdown</h2>
  {repo_svg}
  <table style="margin-top:16px">
    <thead><tr><th>Repository</th><th>Tasks</th><th>Rollouts</th><th>Mean Context</th><th>Total Tokens</th><th>pass@1</th><th>pass@4</th></tr></thead>
    <tbody>{repo_html_rows}</tbody>
  </table>

  <h2>Verification Outcome Taxonomy</h2>
  <div>{status_badges}</div>
</div>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(page.encode("utf-8"))
    return out_path


def generate_report_from_file(summary_path: Path, out_path: Path) -> Path:
    """Load summary.json and render report.html."""
    summary = json.loads(summary_path.read_text(encoding="utf-8-sig"))
    return generate_html_report(summary, out_path)
