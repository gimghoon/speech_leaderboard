#!/usr/bin/env python3
"""Draw a random listening-check sample from a generated set (Synth-Diag, Train-auto).

    python tools/listen_sample.py data/synth_diag/diag.jsonl --per-kind 10 --out work/listen_diag
    python tools/listen_sample.py data/train_auto/train.jsonl --per-kind 5 --out work/listen_train

Writes, under --out:
  checklist.csv          one row per sampled turn, check columns left blank for the listener
  labels/<turn_id>.txt   Audacity label track (File > Import > Labels) marking every silence span
Then, after the listener fills in checklist.csv:
  python tools/listen_sample.py --summary work/listen_diag/checklist.csv
See docs/annotation_guideline.md, part A.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

CHECKS = ["no_cut_word", "no_seam", "hold_silent", "tail_silent", "label_right"]


def sample(args: argparse.Namespace) -> None:
    ann = Path(args.annotations)
    rows = [json.loads(l) for l in open(ann, encoding="utf-8") if l.strip()]
    by_kind: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_kind[r.get("kind", "all")].append(r)
    rng = random.Random(args.seed)
    out = Path(args.out)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    picked = []
    for kind in sorted(by_kind):
        pool = by_kind[kind]
        picked += rng.sample(pool, min(args.per_kind, len(pool)))
    with open(out / "checklist.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "kind", "audio", "tags", "spans"] + CHECKS + ["note"])
        for r in picked:
            spans = r["silence_spans"]
            desc = " ".join(f"{s.get('label', '?')}:{s['start']:.2f}-{s['end']:.2f}" for s in spans)
            w.writerow([r["turn_id"], r.get("kind", ""), str((ann.parent / r["audio_path"]).resolve()),
                        "|".join(r.get("tags") or []), desc] + [""] * (len(CHECKS) + 1))
            with open(out / "labels" / f"{r['turn_id']}.txt", "w", encoding="utf-8") as lf:
                for i, s in enumerate(spans):
                    lab = s.get("label") or ("eot" if i == len(spans) - 1 else "hold")
                    lf.write(f"{s['start']:.3f}\t{s['end']:.3f}\t{lab.upper()}\n")
    print(f"{len(picked)} turns ({', '.join(f'{k}: {min(args.per_kind, len(v))}' for k, v in sorted(by_kind.items()))})"
          f" -> {out / 'checklist.csv'}")


def summary(path: str) -> None:
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    by_kind: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_kind[r["kind"]].append(r)
    print(f"{'kind':8s} {'n':>3s} " + " ".join(f"{c:>12s}" for c in CHECKS) + f" {'all_pass':>9s}")
    for kind, rs in sorted(by_kind.items()):
        done = [r for r in rs if all(r[c].strip() for c in CHECKS)]
        ok = lambda r, c: r[c].strip().lower() in ("1", "y", "yes", "o", "ok", "pass", "true")
        cells = [f"{sum(ok(r, c) for r in done)}/{len(done)}" for c in CHECKS]
        allp = sum(all(ok(r, c) for c in CHECKS) for r in done)
        rate = allp / len(done) if done else 0.0
        flag = "" if rate >= 0.9 else "  <- below 90%: fix the generator"
        print(f"{kind:8s} {len(rs):3d} " + " ".join(f"{x:>12s}" for x in cells) + f" {rate:8.0%}{flag}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("annotations", nargs="?")
    ap.add_argument("--per-kind", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="work/listen")
    ap.add_argument("--summary", metavar="CHECKLIST_CSV")
    args = ap.parse_args()
    if args.summary:
        summary(args.summary)
    elif args.annotations:
        sample(args)
    else:
        ap.error("give an annotations file or --summary")


if __name__ == "__main__":
    main()
