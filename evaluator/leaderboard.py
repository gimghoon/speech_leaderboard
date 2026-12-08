"""Collect report JSON files into leaderboard.json and a Markdown table.

    python -m evaluator.leaderboard reports/*.json --primary ext_test --out site/leaderboard.json

Each report must have "name" and "dataset". Rows are models; the table is
sorted by Lat@5% on the primary dataset (lower is better, missing last).
Model groups (R/G/K) are read from the name suffix, e.g. "Smart Turn (G1)".
The primary column also shows the 95% CI and the Fixed policy (chosen on the
dev split); synthetic sets are marked and never used for ranking.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

KEYS = ["lat@5%", "lat@10%", "fcr@300ms", "fcr@600ms"]
SYNTHETIC = {"synth_diag"}
ORDER = {"ext_test": 0, "ext_dev": 1, "synth_diag": 2}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reports", nargs="+", type=Path)
    ap.add_argument("--primary", default="ext_test")
    ap.add_argument("--out", type=Path, default=Path("site/leaderboard.json"))
    args = ap.parse_args()

    rows: dict[str, dict] = defaultdict(lambda: {"results": {}})
    for p in args.reports:
        rep = json.loads(p.read_text(encoding="utf-8"))
        row = rows[rep["name"]]
        m = re.search(r"\(([RGK]\d*)\)\s*$", rep["name"])
        row["name"], row["group"] = rep["name"], (m.group(1)[0] if m else None)
        row["results"][rep["dataset"]] = {
            "metrics": rep["metrics"], "ci95": rep.get("ci95"), "fixed": rep.get("fixed"),
            "pareto": rep.get("pareto"), "analysis": rep.get("analysis"),
            "n_turns": rep.get("n_turns"), "n_hold_spans": rep.get("n_hold_spans"),
            "rtf": (rep.get("run") or {}).get("rtf"),
            "policies": rep.get("policies"),
            "p_better": {k[len("p_better_than_"):]: v for k, v in rep.items() if k.startswith("p_better_than_")},
        }

    def sort_key(r):
        v = r["results"].get(args.primary, {}).get("metrics", {}).get("lat@5%")
        return (v is None, v if v is not None else 0)

    ordered = sorted(rows.values(), key=sort_key)
    datasets = sorted({d for r in ordered for d in r["results"]}, key=lambda d: (d != args.primary, ORDER.get(d, 9), d))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    from datetime import datetime
    args.out.write_text(json.dumps({"primary": args.primary, "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
                                    "datasets": datasets,
                                    "synthetic": sorted(SYNTHETIC & set(datasets)), "rows": ordered},
                                   ensure_ascii=False, indent=2), encoding="utf-8")

    def cell(r, d, k):
        v = r["results"].get(d, {}).get("metrics", {}).get(k)
        if v is None:
            return "–"
        return f"{v*1000:.0f}" if k.startswith("lat") else f"{v*100:.1f}"

    def extra(r):
        res = r["results"].get(args.primary, {})
        ci = (res.get("ci95") or {}).get("lat@5%")
        fx = res.get("fixed")
        ci_s = f"{ci[0]*1000:.0f}–{ci[1]*1000:.0f}" if ci and None not in ci else "–"
        fx_s = (f"{fx['mean_latency']*1000:.0f} ms / {fx['cutoff_rate']*100:.1f}%"
                if fx and fx.get("cutoff_rate") is not None else "–")
        return f"{ci_s} | {fx_s}"

    label = lambda d: f"{d} (합성)" if d in SYNTHETIC else d
    others = [d for d in datasets if d != args.primary]
    header = (f"| # | 모델 | {args.primary} Lat@5% (ms) | 95% CI | Fixed 지연 / FCR | {args.primary} FCR@600ms (%) | "
              + " | ".join(f"{label(d)} Lat@5% (ms) | {label(d)} FCR@600ms (%)" for d in others) + " |")
    lines = [header, "|" + "---|" * (6 + 2 * len(others))]
    for i, r in enumerate(ordered, 1):
        lines.append(f"| {i} | {r['name']} | {cell(r, args.primary, 'lat@5%')} | {extra(r)} | "
                     f"{cell(r, args.primary, 'fcr@600ms')} | " +
                     " | ".join(f"{cell(r, d, 'lat@5%')} | {cell(r, d, 'fcr@600ms')}" for d in others) + " |")
    md = "\n".join(lines)
    args.out.with_suffix(".md").write_text(md + "\n", encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
