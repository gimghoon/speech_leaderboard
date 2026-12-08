#!/usr/bin/env python3
"""Cut short clips for the homepage "들어 보기" quiz -> site/audio/*.wav + site/listen.json.

    python tools/make_listen_clips.py

Picks, deterministically, HOLD and END examples from Ext-dev (real speech,
eot-bench ko, CC BY 4.0) and Synth-Diag (synthetic). Each clip runs from up to
5 s before the silence to 2 s after the speaker resumes (HOLD) or 2 s into the
final silence (END). The page stops playback shortly after the silence starts,
asks HOLD or END, then plays the rest. Ext-test is never used.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000
PRE, POST = 5.0, 2.0


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def words_around(rec: dict, t0: float, t1: float) -> str:
    w = rec.get("words") or []
    before = "".join(x["word"] for x in w if x["end"] <= t0 + 0.05)[-28:].strip()
    after = "".join(x["word"] for x in w if x["start"] >= t1 - 0.05)[:18].strip()
    return f"“…{before} [쉼] {after}…”" if after else f"“…{before}”"


def cut(src: Path, t0: float, t1: float, out: Path) -> float:
    x, sr = sf.read(str(src), dtype="float32", always_2d=True)
    x = x.mean(1)
    assert sr == SR, src
    seg = x[int(t0 * SR):int(t1 * SR)]
    peak = float(np.abs(seg).max()) or 1.0
    seg = seg * min(1.0, 0.9 / peak)
    sf.write(str(out), seg, SR, subtype="PCM_16")
    return len(seg) / SR


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "site" / "audio"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(3)
    items = []

    def add(rec, audio_dir, span, label, source, note):
        start, end = span["start"], span["end"]
        c0 = max(0.0, start - PRE)
        info = sf.info(str(audio_dir / Path(rec["audio_path"]).name))
        c1 = min(info.duration, (end + POST) if label == "hold" else (start + POST))
        name = f"{rec['turn_id']}_{label}.wav"
        dur = cut(audio_dir / Path(rec["audio_path"]).name, c0, c1, out_dir / name)
        stop = start - c0 + (min(0.6, (end - start) - 0.08) if label == "hold" else 0.6)
        items.append({"src": f"audio/{name}", "duration": round(dur, 3), "stop_at": round(stop, 3),
                      "answer": label, "pause_s": round(end - start, 2), "source": source, "note": note})

    # Ext-dev: real speech
    # skip turns with digits (phone numbers, dates, addresses) so the page shows nothing that looks personal
    ext = [r for r in load(root / "data/ext_ko/dev.jsonl")
           if not any(ch.isdigit() for w in (r.get("words") or []) for ch in w["word"])]
    ext_audio = root / "data/ext_ko/audio"
    holds = [(r, s) for r in ext for i, s in enumerate(r["silence_spans"])
             if s.get("label") == "hold" and 0.45 <= s["end"] - s["start"] <= 1.5 and s["start"] >= 1.5]
    eots = [(r, r["silence_spans"][-1]) for r in ext
            if r["silence_spans"][-1]["end"] - r["silence_spans"][-1]["start"] >= POST and len(r.get("words") or []) >= 3]
    for r, s in rng.sample(holds, 2):
        add(r, ext_audio, s, "hold", "실제 음성 · Ext-dev", "실제 상담 통화 " + words_around(r, s["start"], s["end"]))
    for r, s in rng.sample(eots, 2):
        add(r, ext_audio, s, "eot", "실제 음성 · Ext-dev", "실제 상담 통화 " + words_around(r, s["start"], s["end"]))

    # Synth-Diag: one long inserted pause, one post-addition pause, one end
    syn = load(root / "data/synth_diag/diag.jsonl")
    syn_audio = root / "data/synth_diag/audio"
    t2 = [(r, s) for r in syn if r["kind"] == "t2" for s in r["silence_spans"]
          if s["label"] == "hold" and 1.4 <= s["end"] - s["start"] <= 2.2]
    t3 = [(r, s) for r in syn if r["kind"] == "t3" for s in r["silence_spans"]
          if s["label"] == "hold" and 0.9 <= s["end"] - s["start"] <= 1.6]
    r, s = rng.choice(t2)
    add(r, syn_audio, s, "hold", "합성 · Synth-Diag", "낭독 문장 중간에 쉼을 넣은 합성 예시 (문장 중간 멈춤)")
    r, s = rng.choice(t3)
    add(r, syn_audio, s, "hold", "합성 · Synth-Diag", "완결된 문장 뒤에 같은 화자의 다음 문장을 이어 붙인 합성 예시 (가장 어려운 유형)")
    r = rng.choice([r for r in syn if r["kind"] == "t2"])
    add(r, syn_audio, r["silence_spans"][-1], "eot", "합성 · Synth-Diag", "낭독 문장 하나가 끝난 예시")

    rng.shuffle(items)
    (root / "site" / "listen.json").write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    total = sum((out_dir / Path(i["src"]).name).stat().st_size for i in items)
    print(f"{len(items)} clips, {total / 1e6:.1f} MB -> site/audio, site/listen.json")
    for i in items:
        print(f"  {i['answer']:4s} {i['pause_s']:.2f}s {i['source']}  {i['note'][:60]}")


if __name__ == "__main__":
    main()
