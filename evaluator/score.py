"""Score saved detector outputs and write a report.

    python -m evaluator.score --annotations release/val/annotations.jsonl \
        --scores scores/smart_turn/think_val.jsonl --name "Smart Turn v3.2" \
        --dataset think_val --out reports/smart_turn__think_val.json

    # analytic silence-duration rule (no detector run needed)
    python -m evaluator.score --annotations ... --vad-rule --dataset think_val --out reports/vad_rule__think_val.json

    # apply a policy chosen on Think-Val to Think-Test
    python -m evaluator.score ... --fixed 0.62,0.3,2.5

    # paired comparison against another model on the same data
    python -m evaluator.score ... --compare scores/vad_silence/think_test.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .data import load_turns
from .metrics import SpanSet, evaluate, headline, outcomes, vad_rule


def load_scores(path: Path) -> dict:
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[(r["turn_id"], r["span_index"])] = r
    return out


def paired_compare(ss_a: SpanSet, ss_b: SpanSet, n_boot=1000, seed=0) -> dict:
    """P(A better than B) per headline metric under the same speaker resamples."""
    rng = np.random.default_rng(seed)
    G = len(ss_a.groups)
    W = rng.multinomial(G, np.full(G, 1.0 / G), size=n_boot).T.astype(float)
    res = {}
    vals = []
    for ss in (ss_a, ss_b):
        cut, lat, _ = outcomes(ss)
        wh, we = W[ss.hold_group], W[ss.eot_group]
        with np.errstate(all="ignore"):
            vals.append(headline((cut.astype(float) @ wh) / wh.sum(0), (lat @ we) / we.sum(0)))
    for k in vals[0]:
        a, b = vals[0][k], vals[1][k]
        ok = np.isfinite(a) & np.isfinite(b)
        res[k] = None if not ok.any() else round(float(np.mean(a[ok] < b[ok])), 4)  # lower is better
    return res


def fmt(v, kind):
    if v is None:
        return "–"
    return f"{v*1000:.0f} ms" if kind == "lat" else f"{v*100:.1f}%"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations", type=Path, required=True)
    ap.add_argument("--scores", type=Path)
    ap.add_argument("--vad-rule", action="store_true", help="score the silence-duration rule instead of a model")
    ap.add_argument("--name", default=None)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--fixed", help="threshold,action_delay,timeout chosen on validation (with --vad-rule: the delay only)")
    ap.add_argument("--compare", type=Path, help="scores of another model for a paired bootstrap")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if not args.scores and not args.vad_rule:
        ap.error("give --scores or --vad-rule")

    turns = load_turns(args.annotations)
    dataset = args.dataset or args.annotations.parent.name
    if args.vad_rule:
        ss = SpanSet.build(turns, None)
        rep = vad_rule(ss, float(args.fixed.split(",")[0]) if args.fixed else None, n_boot=args.bootstrap)
        rep.update(n_turns=len(turns), n_hold_spans=int(len(ss.hold_dur)), n_eot_spans=int(ss.eot_fire.shape[1]))
        name = args.name or "VAD silence rule"
    else:
        ss = SpanSet.build(turns, load_scores(args.scores))
        fixed = tuple(float(x) for x in args.fixed.split(",")) if args.fixed else None
        rep = evaluate(ss, n_boot=args.bootstrap, fixed=fixed)
        meta_path = args.scores.with_suffix(".meta.json")
        if meta_path.exists():
            rep["run"] = json.loads(meta_path.read_text())
        name = args.name or (rep.get("run", {}).get("detector") or args.scores.stem)
        if args.compare:
            rep["p_better_than_" + args.compare.parent.name] = paired_compare(
                ss, SpanSet.build(turns, load_scores(args.compare)), args.bootstrap)
    rep = {"name": name, "dataset": dataset, **rep}

    m = rep["metrics"]
    print(f"\n{name} on {dataset}: {rep['n_turns']} turns, {rep['n_hold_spans']} hold / {rep['n_eot_spans']} eot spans")
    print(f"  Lat@5%    {fmt(m['lat@5%'], 'lat'):>8}   Lat@10%   {fmt(m['lat@10%'], 'lat'):>8}")
    print(f"  FCR@300ms {fmt(m['fcr@300ms'], 'fcr'):>8}   FCR@600ms {fmt(m['fcr@600ms'], 'fcr'):>8}")
    if "ci95" in rep:
        for k, (lo, hi, inf) in rep["ci95"].items():
            kind = "lat" if k.startswith("lat") else "fcr"
            print(f"  95% CI {k:<10} [{fmt(lo, kind)}, {fmt(hi, kind)}]" + (f"  (infeasible {inf:.0%})" if inf else ""))
    if "fixed" in rep:
        fx = rep["fixed"]
        print(f"  fixed policy -> cutoff {fmt(fx['cutoff_rate'], 'fcr')}, mean latency {fmt(fx['mean_latency'], 'lat')}")
    if "analysis" in rep:
        a = rep["analysis"]
        print(f"  at Lat@5% policy: turn-level cutoff {fmt(a['turn_cutoff_rate'], 'fcr')}; pause survival " +
              ", ".join(f"{b['bin']} {fmt(b['survival'], 'fcr')} (n={b['n']})" for b in a["pause_survival"]))
    for k, v in rep.items():
        if k.startswith("p_better_than_"):
            print(f"  {k}: {v}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  report -> {args.out}")


if __name__ == "__main__":
    main()
