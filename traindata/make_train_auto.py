#!/usr/bin/env python3
"""Build Train-auto: synthetic and pseudo-labelled turns with known HOLD/EOT silences.

    # 1) unpack a Zeroth-Korean parquet shard (CC BY 4.0) into wav + metadata
    python -m traindata.make_train_auto extract-zeroth data/sources/zeroth train-00000.parquet
    # 2) (optional, Colab GPU) word timestamps for exact cut points
    python -m traindata.align_words data/sources/zeroth
    # 3) build the turns
    python -m traindata.make_train_auto build --zeroth data/sources/zeroth \
        --minds ../minds-ko-korean-only-v1 --out data/train_auto --n-t2 2000 --n-t3 2000

Kinds
  t1  MINDS-14 ko real pauses with pseudo labels (eot_timing auto_consistent only)
  t2  one Zeroth sentence with 1-2 pauses inserted at word boundaries   -> mid-sentence HOLD
  t3  2-3 sentences of one speaker joined by pauses                     -> HOLD after a complete sentence
Every turn ends with 4-5 s of room tone labelled EOT. Output uses the evaluator's
canonical form (silence_spans), so `python -m evaluator.run` works on it directly.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .synth import (FRAME, SR, TurnBuilder, active_runs, augment_level, frame_db, quietest_point, sample_pause,
                    speech_bounds)

TAIL_S = (4.0, 5.0)
# build-time options (set in build()): how pauses are drawn and how many go into one t2 sentence
CFG = {"pause_fn": sample_pause, "max_pauses": 2}
POST_NOISE_P = 0.15
DEV_SHARE = 0.1


def load16k(path: Path) -> np.ndarray:
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        g = gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


# ------------------------------------------------------------------ sources
def extract_zeroth(out: Path, parquets: list[str]) -> None:
    import pyarrow.parquet as pq

    (out / "audio").mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out / "meta.jsonl", "a", encoding="utf-8") as f:
        for p in parquets:
            table = pq.read_table(p)
            for r in table.to_pylist():
                import io
                x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=True)
                path = out / "audio" / f"{r['id']}.wav"
                sf.write(str(path), x.mean(axis=1), sr, subtype="PCM_16")
                f.write(json.dumps({"id": r["id"], "speaker_id": str(r["speaker_id"]), "text": r["text"],
                                    "path": f"audio/{r['id']}.wav"}, ensure_ascii=False) + "\n")
                n += 1
    print(f"{n} utterances -> {out}")


def syllables(word: str) -> int:
    hangul = len(re.findall(r"[가-힣]", word))
    other = len(re.findall(r"[0-9A-Za-z]", word))
    return max(1, hangul + (other + 1) // 2)


def word_boundaries(x: np.ndarray, text: str, words_ts: list[dict] | None) -> list[float]:
    """Cut times between consecutive words (seconds, in x's time base).

    With Whisper word timestamps: the quietest point between word i end and word i+1 start.
    Without: positions estimated from syllable counts, then moved to the centre of the
    nearest low-energy gap (>= 30 ms, >= 12 dB below the speech level) within +-250 ms.
    No such gap -> None, so we never cut through a word."""
    if words_ts:
        cuts = []
        for a, b in zip(words_ts, words_ts[1:]):
            lo, hi = min(a["end"], b["start"]) - 0.03, max(a["end"], b["start"]) + 0.03
            cuts.append(quietest_point(x, lo, hi))
        return cuts
    words = text.split()
    sb = speech_bounds(x)
    if sb is None or len(words) < 2:
        return []
    s0, s1 = sb
    w = np.array([syllables(t) for t in words], float)
    est = s0 + np.cumsum(w)[:-1] / w.sum() * (s1 - s0)
    db = frame_db(x)
    speech_level = np.percentile(db[int(s0 / FRAME):int(s1 / FRAME)], 70)
    gaps = active_runs(db < speech_level - 12.0, min_frames=3)
    centres = np.array([(a + b) / 2 * FRAME for a, b in gaps]) if gaps else np.zeros(0)
    cuts = []
    for t in est:
        if centres.size == 0:
            cuts.append(None)
            continue
        j = int(np.argmin(np.abs(centres - t)))
        ok = abs(centres[j] - t) <= 0.25 and s0 + 0.2 < centres[j] < s1 - 0.2
        cuts.append(float(centres[j]) if ok else None)
    # two estimates snapping to the same gap would create an empty piece
    seen = set()
    for i, c in enumerate(cuts):
        if c is not None and c in seen:
            cuts[i] = None
        seen.add(c)
    return cuts


def silence_threshold(source: np.ndarray) -> float:
    return max(float(np.percentile(frame_db(source), 10)) + 15.0, -60.0)


def internal_silences(x: np.ndarray, thr: float, min_s: float = 0.25) -> list[tuple[float, float]]:
    """Natural pauses already inside a speech piece (so they get a HOLD label too).
    thr comes from the whole source recording: a short piece has no reliable noise floor."""
    runs = active_runs(frame_db(x) > thr)   # speech runs >= 80 ms; blips inside a gap are ignored
    return [(a[1] * FRAME, b[0] * FRAME) for a, b in zip(runs, runs[1:]) if (b[0] - a[1]) * FRAME >= min_s]


def crop_speech(x: np.ndarray, pad: float = 0.04) -> tuple[np.ndarray, float] | None:
    sb = speech_bounds(x)
    if sb is None:
        return None
    a, b = max(0.0, sb[0] - pad), min(len(x) / SR, sb[1] + pad)
    return x[int(a * SR):int(b * SR)], a


# ------------------------------------------------------------------ builders
def add_piece(tb: TurnBuilder, piece: np.ndarray, thr: float) -> None:
    offset = tb.t
    for a, b in internal_silences(piece, thr):
        tb.spans.append({"start": round(offset + a, 3), "end": round(offset + b, 3), "label": "hold",
                         "origin": "natural"})
    tb.speech(piece)


def finish(tb: TurnBuilder, rng) -> tuple[np.ndarray, list[dict], bool]:
    noisy = rng.random() < POST_NOISE_P
    audio, spans = tb.finish(rng.uniform(*TAIL_S), post_noise=noisy)
    spans = sorted(spans, key=lambda s: s["start"])
    return augment_level(audio, rng), spans, noisy


def build_t2(utt, x, words_ts, rng):
    cr = crop_speech(x)
    if cr is None:
        return None
    y, off = cr
    thr = silence_threshold(x)
    cuts = word_boundaries(y, utt["text"], [dict(w, start=w["start"] - off, end=w["end"] - off) for w in words_ts]
                           if words_ts else None)
    n = len(words_ts) if words_ts else len(utt["text"].split())
    lo, hi = max(2, int(np.ceil(0.15 * n))), int(np.floor(0.85 * n))   # cut after word index i (1-based)
    cand = [i for i in range(lo, hi) if i - 1 < len(cuts) and cuts[i - 1] is not None]
    if not cand:
        return None
    k = min(len(cand), 1 if (CFG["max_pauses"] == 1 or rng.random() < 0.6) else 2)
    chosen = sorted(rng.choice(cand, size=k, replace=False))
    times = [cuts[i - 1] for i in chosen]
    tb = TurnBuilder(rng, [x])
    tb.lead(rng.uniform(0.3, 0.8))
    prev = 0.0
    for t in times:
        add_piece(tb, y[int(prev * SR):int(t * SR)], thr)
        tb.silence(CFG["pause_fn"](rng), "hold")
        prev = t
    add_piece(tb, y[int(prev * SR):], thr)
    return finish(tb, rng), ["mid_pause"]


def build_t3(utts, xs, rng):
    pieces = [crop_speech(x) for x in xs]
    if any(p is None for p in pieces):
        return None
    tb = TurnBuilder(rng, xs)
    tb.lead(rng.uniform(0.3, 0.8))
    for j, ((y, _), x) in enumerate(zip(pieces, xs)):
        add_piece(tb, y, silence_threshold(x))
        if j < len(pieces) - 1:
            tb.silence(CFG["pause_fn"](rng), "hold")
    return finish(tb, rng), ["post_addition"]


def build_t1(rec, minds_dir: Path, rng):
    x = load16k(minds_dir / rec["audio_path"])
    sil = sorted(rec["silences"], key=lambda s: s["start"])
    if sil and sil[-1]["label"] == "EOT":
        eot_start = sil[-1]["start"]
    elif rec.get("speech_intervals"):
        eot_start = rec["speech_intervals"][-1]["end"]
    else:
        return None
    holds = [{"start": round(s["start"], 3), "end": round(s["end"], 3), "label": "hold", "origin": "pseudo"}
             for s in sil if s["label"] == "HOLD" and s["end"] <= eot_start + 1e-6]
    db, thr = frame_db(x), silence_threshold(x)
    for h in holds:  # pseudo labels are unverified: drop the record if a HOLD span is not actually quiet
        seg = db[int(h["start"] / FRAME):max(int(h["start"] / FRAME) + 1, int(h["end"] / FRAME))]
        if np.percentile(seg, 90) > thr + 5:
            return None
    tb = TurnBuilder(rng, [x])
    tb.audio = x[: int(eot_start * SR)].copy()
    tb.spans = holds
    tags = ["real_pause"] + (["mid_pause"] if holds else [])
    return finish(tb, rng), tags


# ------------------------------------------------------------------ main build
def build(args) -> None:
    rng = np.random.default_rng(args.seed)
    if args.pause_bins:  # diagnostic mode: cycle through fixed pause-length bins, one pause per turn
        bins = [tuple(float(v) for v in b.split("-")) for b in args.pause_bins.split(",")]
        counter = {"i": 0}

        def binned(r):
            lo, hi = bins[counter["i"] % len(bins)]
            counter["i"] += 1
            return float(r.uniform(lo, hi))
        CFG.update(pause_fn=binned, max_pauses=1)
    out = args.out
    (out / "audio").mkdir(parents=True, exist_ok=True)
    rows = []

    def emit(kind, idx, result, tags, speaker, sources):
        (audio, spans, noisy), tags = result
        tid = f"{kind}_{idx:05d}"
        sf.write(str(out / "audio" / f"{tid}.wav"), audio, SR, subtype="PCM_16")
        holds = [s for s in spans if s["label"] == "hold"]
        tags = list(tags) + (["long_pause"] if any(s["end"] - s["start"] >= 1.5 for s in holds) else []) \
            + (["post_end_noise"] if noisy else [])
        rows.append({"turn_id": tid, "speaker_id": speaker, "audio_path": f"audio/{tid}.wav",
                     "duration_s": round(len(audio) / SR, 3), "kind": kind, "sources": sources,
                     "tags": sorted(set(tags)), "status": "ok", "silence_spans": spans})

    # t1: MINDS real pauses
    if args.minds:
        recs = [json.loads(l) for l in open(args.minds / "annotations.jsonl", encoding="utf-8")]
        keep = [r for r in recs if r["uncertainty"]["eot_timing"]["status"] == "auto_consistent"
                and r["uncertainty"]["hold_intervals"]["status"] != "uncertain"]
        for i, r in enumerate(keep):
            res = build_t1(r, args.minds, rng)
            if res:
                emit("t1", i, res, None, f"minds:{r['id']}", [r["id"]])
        print(f"t1: {sum(1 for r in rows if r['kind'] == 't1')} turns from {len(keep)} MINDS records")

    # t2/t3: Zeroth
    if args.zeroth:
        meta = [json.loads(l) for l in open(args.zeroth / "meta.jsonl", encoding="utf-8")]
        words = {}
        wpath = args.zeroth / "words.jsonl"
        if wpath.exists():
            for l in open(wpath, encoding="utf-8"):
                r = json.loads(l)
                words[r["id"]] = r["words"]
        print(f"zeroth: {len(meta)} utterances, word timestamps for {len(words)}"
              + ("" if words else " (falling back to syllable-based cut estimates)"))
        by_spk = defaultdict(list)
        for u in meta:
            by_spk[u["speaker_id"]].append(u)
        cache: dict[str, np.ndarray] = {}

        def audio(u):
            if u["id"] not in cache:
                if len(cache) > 3000:
                    cache.clear()
                cache[u["id"]] = load16k(args.zeroth / u["path"])
            return cache[u["id"]]

        order = rng.permutation(len(meta))
        made = tries = 0
        for j in order:
            if made >= args.n_t2:
                break
            u = meta[j]
            tries += 1
            res = build_t2(u, audio(u), words.get(u["id"]), rng)
            if res:
                emit("t2", made, res, None, f"zeroth:{u['speaker_id']}", [u["id"]])
                made += 1
        print(f"t2: {made} turns ({tries} utterances tried)")

        spks = [s for s, us in by_spk.items() if len(us) >= 3]
        made = 0
        while made < args.n_t3 and spks:
            s = spks[rng.integers(len(spks))]
            k = 2 if (args.pause_bins or rng.random() < 0.7) else 3
            us = [by_spk[s][i] for i in rng.choice(len(by_spk[s]), size=k, replace=False)]
            xs = [audio(u) for u in us]
            if sum(len(x) for x in xs) / SR > 22:
                continue
            res = build_t3(us, xs, rng)
            if res:
                emit("t3", made, res, None, f"zeroth:{s}", [u["id"] for u in us])
                made += 1
        print(f"t3: {made} turns")

    if args.single_split:
        for r in rows:
            r["split"] = args.single_split
        with open(out / f"{args.single_split}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        holds = [s["end"] - s["start"] for r in rows for s in r["silence_spans"]
                 if s["label"] == "hold" and s.get("origin") is None]
        print(f"{len(rows)} turns -> {out / (args.single_split + '.jsonl')}; inserted pauses: "
              + ", ".join(f"{lo:g}-{hi:g}s: {sum(lo <= h < hi for h in holds)}" for lo, hi in
                          ([tuple(float(v) for v in b.split('-')) for b in args.pause_bins.split(',')] if args.pause_bins else [(0, 99)])))
        return
    # speaker-disjoint dev split
    speakers = sorted({r["speaker_id"] for r in rows})
    zspk = [s for s in speakers if s.startswith("zeroth:")]
    dev = set(rng.choice(zspk, size=max(1, round(DEV_SHARE * len(zspk))), replace=False)) if zspk else set()
    for r in rows:
        if r["speaker_id"].startswith("minds:"):
            r["split"] = "dev" if rng.random() < DEV_SHARE else "train"
        else:
            r["split"] = "dev" if r["speaker_id"] in dev else "train"
    for split in ("train", "dev"):
        with open(out / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                if r["split"] == split:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
    holds = [s["end"] - s["start"] for r in rows for s in r["silence_spans"] if s["label"] == "hold"]
    stats = {"seed": args.seed, "turns": len(rows), "by_kind": Counter(r["kind"] for r in rows),
             "by_split": Counter(r["split"] for r in rows), "dev_speakers": sorted(dev),
             "tags": Counter(t for r in rows for t in r["tags"]), "hold_spans": len(holds),
             "hold_origin": Counter(s.get("origin", "inserted") for r in rows for s in r["silence_spans"]
                                    if s["label"] == "hold"),
             "hold_median_s": round(float(np.median(holds)), 3) if holds else None,
             "hours": round(sum(r["duration_s"] for r in rows) / 3600, 2)}
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract-zeroth")
    e.add_argument("out", type=Path)
    e.add_argument("parquets", nargs="+")
    b = sub.add_parser("build")
    b.add_argument("--zeroth", type=Path)
    b.add_argument("--minds", type=Path)
    b.add_argument("--out", type=Path, default=Path("data/train_auto"))
    b.add_argument("--n-t2", type=int, default=2000)
    b.add_argument("--n-t3", type=int, default=2000)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--pause-bins", help='diagnostic mode, e.g. "0.3-0.6,0.6-1.2,1.2-2,2-3": one pause per turn, bins balanced')
    b.add_argument("--single-split", help="write every turn to <out>/<name>.jsonl (e.g. diag) instead of train/dev")
    args = ap.parse_args()
    if args.cmd == "extract-zeroth":
        extract_zeroth(args.out, args.parquets)
    else:
        build(args)


if __name__ == "__main__":
    main()
