"""Run a Detector causally over every silence span and save its probabilities.

    python -m evaluator.run --detector baselines/vad_silence.py:VadSilence \
        --annotations release/val/annotations.jsonl --audio-dir work/audio16k \
        --out scores/vad_silence/think_val.jsonl

Query points follow eot-bench: start + i*0.1 s inside each silence span of at
least 0.1 s, plus the span end. Points later than 3.5 s into a span are skipped
because no policy (timeout <= 3.5 s) can use them.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

from .api import SAMPLE_RATE, Detector
from .data import Span, load_audio_16k, load_turns

STEP = 0.1
MIN_SILENCE = 0.1
MAX_QUERY_S = 3.5  # = largest timeout in the policy grid


def query_times(span: Span) -> list[float]:
    """Seconds since span start at which the detector is queried."""
    dur = span.duration
    if dur < MIN_SILENCE - 1e-9:
        return []
    horizon = min(dur, MAX_QUERY_S)
    n = int(np.floor(horizon / STEP + 1e-9))
    ts = [round(i * STEP, 6) for i in range(n + 1)]
    if dur <= MAX_QUERY_S + 1e-9 and abs(ts[-1] - dur) > 1e-6:
        ts.append(round(dur, 6))
    return ts


def load_detector(spec: str, kwargs: dict) -> Detector:
    target, _, cls_name = spec.rpartition(":")
    if target.endswith(".py"):
        path = Path(target).resolve()
        sys.path.insert(0, str(path.parent))
        mod_spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(target)
    return getattr(module, cls_name)(**kwargs)


def run(detector: Detector, turns, out_path: Path, limit: int | None = None) -> dict:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    audio_total = compute_total = 0.0
    n_queries = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for k, turn in enumerate(turns[:limit] if limit else turns):
            audio = load_audio_16k(turn.audio_path)
            audio.setflags(write=False)
            audio_total += len(audio) / SAMPLE_RATE
            detector.reset()
            for span in turn.spans:
                ts = query_times(span)
                if not ts:
                    continue
                probs = []
                for rel in ts:
                    t = span.start + rel
                    end = min(len(audio), int(np.floor(t * SAMPLE_RATE + 1e-6)))
                    begin = 0
                    if detector.max_audio_sec:
                        begin = max(0, end - int(detector.max_audio_sec * SAMPLE_RATE))
                    t0 = time.perf_counter()
                    p = float(detector.predict(audio[begin:end], t, rel))
                    compute_total += time.perf_counter() - t0
                    n_queries += 1
                    if not np.isfinite(p):
                        raise ValueError(f"{turn.turn_id}: detector returned {p}")
                    probs.append(min(1.0, max(0.0, p)))
                f.write(json.dumps({"turn_id": turn.turn_id, "span_index": span.index, "label": span.label,
                                    "start": span.start, "end": span.end, "ts": ts,
                                    "p": [round(x, 5) for x in probs]}) + "\n")
            if (k + 1) % 25 == 0:
                print(f"  {k + 1}/{len(turns)} turns", flush=True)
    meta = {"detector": detector.name, "n_turns": len(turns[:limit] if limit else turns),
            "n_queries": n_queries, "audio_s": round(audio_total, 2), "compute_s": round(compute_total, 2),
            "rtf": round(compute_total / audio_total, 4) if audio_total else None,
            "ms_per_query": round(1000 * compute_total / n_queries, 2) if n_queries else None}
    out_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detector", required=True, help="file.py:Class or package.module:Class")
    ap.add_argument("--kwargs", default="{}", help="JSON kwargs for the detector constructor")
    ap.add_argument("--annotations", type=Path, required=True)
    ap.add_argument("--audio-dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, help="only the first N turns (smoke test)")
    args = ap.parse_args()
    detector = load_detector(args.detector, json.loads(args.kwargs))
    turns = load_turns(args.annotations, args.audio_dir)
    print(f"{detector.name}: {len(turns)} turns")
    meta = run(detector, turns, args.out, args.limit)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
