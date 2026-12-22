"""Print the agent runs saved in data/runs/ as a Markdown table (for docs/RESULTS.md).

    python tools/summarize_runs.py                 # all runs
    python tools/summarize_runs.py --backend triton
Set KGA_DATA_DIR to read runs from another folder (same variable the app uses).
"""
import argparse
import json
import os
from pathlib import Path


def fmt(v, spec="{:.4f}"):
    return spec.format(v) if isinstance(v, (int, float)) else "n/a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="")
    a = ap.parse_args()
    root = Path(os.environ.get("KGA_DATA_DIR", Path(__file__).resolve().parent.parent / "data")) / "runs"
    rows = []
    for p in sorted(root.glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        c, s = r["config"], r["summary"]
        if a.backend and c["backend"] != a.backend:
            continue
        best = next((x for x in r["attempts"] if x["id"] == r.get("best_id")), {})
        rows.append(f"| {r['run_id']} | {c['op_key']} | {c['backend']} | {c['size']:,} | {s['n_generated']} | {s['n_correct']} | {s['n_accepted']} | "
                    f"{fmt(s.get('baseline_ms'))} | {fmt(s.get('best_ms'))} | {fmt(s.get('speedup_x'), '{:.2f}x')} | {fmt(s.get('torch_ms'))} | "
                    f"{fmt(s.get('speedup_vs_torch_x'), '{:.2f}x')} | {best.get('strategy', '')} |")
    if not rows:
        print(f"No runs found in {root}")
        return
    print("| Run | Operation | Backend | Size | Generated | Correct | Accepted | Baseline (ms) | Best (ms) | vs baseline | PyTorch (ms) | vs PyTorch | Best strategy |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
