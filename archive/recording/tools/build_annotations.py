#!/usr/bin/env python3
"""Turn human-corrected Audacity labels into the official annotation files.

Subcommands
-----------
build    Audacity labels + tags.csv + speakers.csv -> per-split manifest/annotation JSONL
    python tools/build_annotations.py build \
        --audio work/audio16k --labels work/labels --tags work/tags.csv \
        --speakers data/speakers.csv --prompts data/prompts.csv \
        --public release --private private

compare  inter-annotator agreement on the end-of-turn time
    python tools/build_annotations.py compare work/labels_ann1 work/labels_ann2

Output layout of `build`
    release/<split>/manifest.jsonl      inputs only (no labels), for every split
    release/<split>/annotations.jsonl   labels, for public splits (train/val)
    private/test/annotations.jsonl      hidden test labels (never publish)
    release/stats.json                  counts, tags, exclusions, pause statistics
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import soundfile as sf

LABEL_VERSION = "v1"
MIN_PAUSE_S = 0.2        # gaps shorter than this are merged into one speech segment
MIN_TRAILING_S = 4.0     # required audio after the final speech
HIDDEN_SPLITS = {"test"}
VALID_TAGS = {"short_end", "mid_pause", "filler", "self_repair", "post_addition",
              "post_end_noise", "long_pause"}
VALID_STATUS = {"ok", "ambiguous", "exclude"}


def read_labels(path: Path) -> list[tuple[float, float]]:
    """Parse an Audacity label export; ignores spectral-selection lines and point labels."""
    segs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("\\"):
            continue
        parts = line.split("\t")
        s, e = float(parts[0]), float(parts[1])
        if e - s > 1e-4:
            segs.append((s, e))
    return sorted(segs)


def merge_segments(segs, min_gap=MIN_PAUSE_S):
    merged: list[list[float]] = []
    for s, e in segs:
        if merged and s - merged[-1][1] < min_gap:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(round(s, 3), round(e, 3)) for s, e in merged]


def read_csv(path: Path, key: str) -> dict[str, dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {r[key].strip(): r for r in csv.DictReader(f) if r.get(key, "").strip()}


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def build(args) -> None:
    speakers = read_csv(args.speakers, "speaker_id")
    prompts = read_csv(args.prompts, "prompt_id")
    tags = read_csv(args.tags, "turn_id") if args.tags and args.tags.exists() else {}
    problems: list[str] = []
    records = []

    for wav in sorted(args.audio.glob("*.wav")):
        turn_id = wav.stem
        spk_id, prompt_id = turn_id.split("_", 1)
        spk, prm = speakers.get(spk_id), prompts.get(prompt_id)
        if spk is None:
            problems.append(f"{turn_id}: speaker {spk_id} not in speakers.csv")
            continue
        if prm is None:
            problems.append(f"{turn_id}: prompt {prompt_id} not in prompts.csv")
            continue
        split = spk["split"].strip()
        if spk.get("prompt_pool") and prm["pool"] != spk["prompt_pool"].strip():
            problems.append(f"{turn_id}: prompt pool {prm['pool']} != speaker pool {spk['prompt_pool']}")

        label_path = args.labels / f"{turn_id}.txt"
        if not label_path.exists():
            problems.append(f"{turn_id}: not annotated yet (no {label_path})")
            continue

        info = sf.info(str(wav))
        dur = info.frames / info.samplerate
        segs = merge_segments(read_labels(label_path))
        segs = [(s, min(e, round(dur, 3))) for s, e in segs if s < dur]

        t = tags.get(turn_id, {})
        status = (t.get("status") or "").strip() or "ok"
        tag_list = sorted({x.strip() for x in (t.get("tags") or "").split(";") if x.strip()})
        if status not in VALID_STATUS:
            problems.append(f"{turn_id}: unknown status '{status}'")
        unknown = set(tag_list) - VALID_TAGS
        if unknown:
            problems.append(f"{turn_id}: unknown tags {sorted(unknown)}")
        if not t:
            problems.append(f"{turn_id}: no row in tags.csv (status defaults to ok)")

        exclude_reasons = []
        if not segs:
            exclude_reasons.append("no_speech")
            eot = trailing = leading = None
            pauses = []
        else:
            eot = segs[-1][1]
            leading = segs[0][0]
            trailing = round(dur - eot, 3)
            pauses = [{"start": a[1], "end": b[0], "duration": round(b[0] - a[1], 3)}
                      for a, b in zip(segs, segs[1:])]
            if trailing < MIN_TRAILING_S:
                exclude_reasons.append(f"trailing_{trailing:.2f}s_lt_{MIN_TRAILING_S:.0f}s")
        if exclude_reasons:
            status = "exclude"

        records.append({
            "turn_id": turn_id, "split": split, "speaker_id": spk_id, "prompt_id": prompt_id,
            "prompt_pool": prm["pool"], "target_type": prm["target_type"], "topic": prm["topic"],
            "audio_path": f"audio/{turn_id}.wav", "duration_s": round(dur, 3), "sample_rate": info.samplerate,
            "speech_segments": [list(s) for s in segs], "eot_s": eot, "hold_pauses": pauses,
            "max_pause_s": max((p["duration"] for p in pauses), default=0.0),
            "leading_s": leading, "trailing_s": trailing, "tags": tag_list, "status": status,
            "exclude_reasons": exclude_reasons, "annotator": (t.get("annotator") or "").strip(),
            "note": (t.get("note") or "").strip(), "label_version": LABEL_VERSION,
        })

    manifest_keys = ["turn_id", "split", "speaker_id", "prompt_id", "audio_path", "duration_s", "sample_rate"]
    stats = {"label_version": LABEL_VERSION, "min_pause_s": MIN_PAUSE_S, "splits": {}}
    for split in sorted({r["split"] for r in records}):
        rows = [r for r in records if r["split"] == split]
        usable = [r for r in rows if r["status"] == "ok"]
        write_jsonl(args.public / split / "manifest.jsonl",
                    [{k: r[k] for k in manifest_keys} for r in rows if r["status"] != "exclude"])
        dest = (args.private if split in HIDDEN_SPLITS else args.public) / split / "annotations.jsonl"
        write_jsonl(dest, rows)
        pauses = [p["duration"] for r in usable for p in r["hold_pauses"]]
        stats["splits"][split] = {
            "turns_total": len(rows),
            "status": dict(Counter(r["status"] for r in rows)),
            "exclude_reasons": dict(Counter(x for r in rows for x in r["exclude_reasons"])),
            "speakers": len({r["speaker_id"] for r in rows}),
            "tags_in_ok": dict(Counter(x for r in usable for x in r["tags"])),
            "turns_with_pause_ok": sum(1 for r in usable if r["hold_pauses"]),
            "pause_count_ok": len(pauses),
            "pause_median_s": round(statistics.median(pauses), 3) if pauses else None,
            "pause_max_s": max(pauses) if pauses else None,
            "speech_duration_median_s": round(statistics.median(
                [r["eot_s"] - r["leading_s"] for r in usable]), 3) if usable else None,
        }
        print(f"[{split}] {len(rows)} turns, status={stats['splits'][split]['status']} -> {dest}")

    args.public.mkdir(parents=True, exist_ok=True)
    (args.public / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    if problems:
        print(f"\n{len(problems)} problem(s):")
        for p in problems:
            print("  -", p)
        if args.strict:
            sys.exit(1)


def compare(args) -> None:
    rows = []
    for a in sorted(args.labels_a.glob("*.txt")):
        b = args.labels_b / a.name
        if not b.exists():
            continue
        sa, sb = merge_segments(read_labels(a)), merge_segments(read_labels(b))
        if not sa or not sb:
            rows.append((a.stem, None, len(sa) - 1, len(sb) - 1))
            continue
        rows.append((a.stem, sb[-1][1] - sa[-1][1], len(sa) - 1, len(sb) - 1))
    diffs = [abs(d) for _, d, _, _ in rows if d is not None]
    if not diffs:
        sys.exit("no overlapping annotated files")
    over = [(tid, d) for tid, d, _, _ in rows if d is not None and abs(d) > args.tolerance]
    print(f"files compared: {len(rows)}")
    print(f"|EOT diff| mean {statistics.mean(diffs)*1000:.0f} ms, median {statistics.median(diffs)*1000:.0f} ms, "
          f"max {max(diffs)*1000:.0f} ms, > {args.tolerance*1000:.0f} ms: {len(over)} ({len(over)/len(diffs):.0%})")
    pause_mismatch = [tid for tid, _, na, nb in rows if na != nb]
    print(f"different pause counts: {len(pause_mismatch)}")
    for tid, d in over:
        print(f"  re-check {tid}: {d*1000:+.0f} ms")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--audio", type=Path, required=True)
    b.add_argument("--labels", type=Path, required=True)
    b.add_argument("--tags", type=Path)
    b.add_argument("--speakers", type=Path, required=True)
    b.add_argument("--prompts", type=Path, default=Path("data/prompts.csv"))
    b.add_argument("--public", type=Path, default=Path("release"))
    b.add_argument("--private", type=Path, default=Path("private"))
    b.add_argument("--strict", action="store_true", help="exit non-zero if any problem is found")
    c = sub.add_parser("compare")
    c.add_argument("labels_a", type=Path)
    c.add_argument("labels_b", type=Path)
    c.add_argument("--tolerance", type=float, default=0.1)
    args = ap.parse_args()
    build(args) if args.cmd == "build" else compare(args)


if __name__ == "__main__":
    main()
