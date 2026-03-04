"""Generate a simple static HTML report from eval results."""

from __future__ import annotations

import json
from pathlib import Path


def generate_html_report(
    results: list[dict],
    metrics: dict,
    model: str,
    output_path: str | Path,
) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    rows_html = ""
    for r in results:
        status = "✓" if r.get("correct") else "✗"
        color = "#2d7d2d" if r.get("correct") else "#c0392b"
        rows_html += f"""
        <tr>
            <td>{r.get('idx', '')}</td>
            <td>{', '.join(r.get('problem_type', []))}</td>
            <td><code>{r.get('model_answer', '')}</code></td>
            <td><code>{r.get('ground_truth', '')}</code></td>
            <td style="color:{color};font-weight:bold">{status}</td>
            <td>{r.get('tokens', '')}</td>
            <td>{r.get('time_s', '')}s</td>
        </tr>"""

    cats_html = ""
    for cat, stats in metrics.get("by_category", {}).items():
        pct = stats["accuracy"] * 100
        cats_html += f"<li><b>{cat}</b>: {stats['correct']}/{stats['n']} ({pct:.0f}%)</li>"

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Eval Report — {model}</title>
<style>
body {{ font-family: system-ui; max-width: 1000px; margin: 2em auto; padding: 0 1em; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ border: 1px solid #ddd; padding: 6px 10px; text-align: left; }}
th {{ background: #f5f5f5; }}
code {{ background: #f0f0f0; padding: 2px 4px; border-radius: 3px; }}
</style></head><body>
<h1>Eval Report</h1>
<p><b>Model:</b> {model}</p>
<p><b>Accuracy:</b> {metrics['correct']}/{metrics['n']} = {metrics['accuracy']:.1%}</p>
<p><b>Avg tokens:</b> {metrics['avg_tokens']:.0f} | <b>Avg latency:</b> {metrics['avg_latency_s']:.1f}s</p>
<h2>By Category</h2><ul>{cats_html}</ul>
<h2>Results</h2>
<table>
<tr><th>#</th><th>Type</th><th>Predicted</th><th>Ground Truth</th><th></th><th>Tokens</th><th>Time</th></tr>
{rows_html}
</table>
</body></html>"""

    with open(path, "w") as f:
        f.write(html)
