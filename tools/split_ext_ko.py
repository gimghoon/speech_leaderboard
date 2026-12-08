#!/usr/bin/env python3
"""Split Ext-ko (eot-bench ko) into fixed Ext-dev / Ext-test halves.

    python tools/split_ext_ko.py data/ext_ko

The split is by turn, deterministic and stratified: turns are ordered by their
number of scored hold spans (0.2-5 s), ties broken by SHA-1 of the turn id, and
assigned alternately, so both halves get about the same number of holds. Ext-dev: model / checkpoint / policy selection. Ext-test: the
primary leaderboard set. Neither half may be used for training.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


def n_holds(r: dict) -> int:
    spans = r["silence_spans"]
    return sum(1 for i, s in enumerate(spans)
               if (s.get("label") or ("eot" if i == len(spans) - 1 else "hold")) == "hold"
               and 0.2 - 1e-9 <= s["end"] - s["start"] <= 5.0 + 1e-9)


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/ext_ko")
    rows = [json.loads(l) for l in open(root / "annotations.jsonl", encoding="utf-8") if l.strip()]
    out = {"dev": [], "test": []}
    ordered = sorted(rows, key=lambda r: (n_holds(r), hashlib.sha1(r["turn_id"].encode()).hexdigest()))
    for i, r in enumerate(ordered):
        out["dev" if i % 2 == 0 else "test"].append(r)
    for name, rs in out.items():
        with open(root / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        holds = sum(n_holds(r) for r in rs)
        print(f"ext_{name}: {len(rs)} turns, {holds} hold spans -> {root / (name + '.jsonl')}")


if __name__ == "__main__":
    main()
