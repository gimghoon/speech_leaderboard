#!/usr/bin/env python3
"""v4 step 6: AI-labelled Korean Test set from YODAS2 (YouTube, CC BY) in eot-bench format.

Labels come from who speaks next, not from a turn-detection model:
  a turn = a run of one speaker's speech with nobody else speaking in between;
  pauses inside it = hold, the gap before the other speaker starts = eot.
Everything is automatic (subtitle heuristics -> diarization -> rules -> Whisper words
-> optional Gemini check), and the data card says "AI 라벨 (사람 확인 없음)".

Stages (each writes into --work and is skipped when its output exists):
  select    rank videos by how conversational their subtitles look
  fetch     stream the chosen YODAS2 audio shards, keep only candidate videos (16 kHz mono)
  diarize   pyannote/speaker-diarization-3.1 (needs HF_TOKEN and accepted model terms)
  turns     build turns from diarization, drop overlaps / music / backchannel-only turns, cut audio
  words     Whisper word timestamps for each turn + the previous speaker's line as `messages`
  check     (optional, Gemini) drop turns whose "eot" is the other speaker cutting in mid-sentence
  export    sample ~400 turns (<= 20 per video), write data/ko/test-*.parquet (+ card), optionally push

    python -m tools.build_test_yodas --work /content/test_v4 --stages select,fetch,diarize,turns,words,check,export \
        --target 400 --push gimghoon/ko-eot-bench-test
"""
from __future__ import annotations

import argparse
import io
import json
import zlib
import os
import re
import subprocess
import tarfile
import urllib.request
from collections import Counter, defaultdict
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 16000
BASE = "https://huggingface.co/datasets/espnet/yodas2.1/resolve/main/data/{sub}/{kind}/{idx:08d}.{ext}"
SHORT = re.compile(r"^(응|어|네|예|아니|아니요|아뇨|그래|그치|맞아|진짜|왜|뭐|헐|음|오|아|야|그렇지|그럼|그죠|그쵸)[?.!~… ]*$")
NOISE_WORDS = ["기자", "[인사이트]", "OSEN", "공부법", "과외", "♪"]


# ------------------------------------------------------------------ helpers
def to16k(x: np.ndarray, sr: int) -> np.ndarray:
    if x.ndim > 1:
        x = x.mean(1)
    if sr == SR:
        return x.astype(np.float32)
    g = gcd(sr, SR)
    return resample_poly(x, SR // g, sr // g).astype(np.float32)


def frame_db(x: np.ndarray, hop: int = 160) -> np.ndarray:
    n = max(1, len(x) // hop)
    fr = x[: n * hop].reshape(n, hop) if len(x) >= hop else np.pad(x, (0, hop - len(x))).reshape(1, hop)
    return 10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-12)


def seg_db(x: np.ndarray, a: float, b: float) -> float:
    y = x[int(a * SR): int(b * SR)]
    return float(10 * np.log10(np.mean(y ** 2) + 1e-12)) if len(y) else -120.0


def room_tone(pool: np.ndarray, seconds: float, rng: np.random.Generator) -> np.ndarray:
    """Tone of the requested length from 50 ms grains of the video's own quiet audio (crossfaded)."""
    n = int(round(seconds * SR))
    grain, fade = int(0.05 * SR), int(0.01 * SR)
    out = np.zeros(0, np.float32)
    t = np.linspace(0, np.pi / 2, fade, dtype=np.float32)
    while len(out) < n + grain:
        s = int(rng.integers(0, max(1, len(pool) - grain)))
        g = pool[s:s + grain].astype(np.float32)
        if len(out) >= fade:
            out = np.concatenate([out[:-fade], out[-fade:] * np.cos(t) + g[:fade] * np.sin(t), g[fade:]])
        else:
            out = np.concatenate([out, g])
    return out[:n]


def quiet_pool(x: np.ndarray) -> np.ndarray:
    db = frame_db(x)
    idx = np.flatnonzero(db <= np.percentile(db, 10) + 3.0)
    return np.concatenate([x[i * 160:(i + 1) * 160] for i in idx]) if len(idx) >= 30 else np.zeros(SR, np.float32) + 1e-5


def snap_span(a: float, b: float) -> tuple[float, float] | None:
    """eot-bench spans sit on a 0.1 s grid inside the true silence."""
    s, e = np.ceil(a * 10 - 1e-6) / 10, np.floor(b * 10 + 1e-6) / 10
    return (round(float(s), 1), round(float(e), 1)) if e - s >= 0.1 - 1e-9 else None


# ------------------------------------------------------------------ select
def stage_select(work: Path, n_shards: int, top: int) -> None:
    out = work / "candidates.json"
    if out.exists():
        return
    rows = []
    for idx in range(n_shards):
        url = BASE.format(sub="ko000", kind="text", idx=idx, ext="json")
        try:
            data = json.loads(urllib.request.urlopen(url, timeout=60).read())
        except Exception as exc:  # missing shard
            print("skip text shard", idx, exc)
            continue
        for v in data:
            items = sorted(v["text"].items())
            if len(items) < 40:
                continue
            lines = [t.strip() for _, t in items]
            hang = sum(len(re.findall(r"[가-힣]", l)) for l in lines) / max(1, sum(len(l) for l in lines))
            if hang < 0.5 or any(w in "".join(lines[:5]) for w in NOISE_WORDS):
                continue
            q = sum(l.endswith("?") for l in lines) / len(lines)
            short = sum(bool(SHORT.match(l)) for l in lines) / len(lines)
            rows.append({"shard": idx, "video": v["audio_id"], "score": 2 * q + 4 * short, "n_lines": len(lines)})
    rows.sort(key=lambda r: -r["score"])
    rows = rows[:top]
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=0))
    print(f"select: {len(rows)} candidate videos in {len({r['shard'] for r in rows})} shards")


# ------------------------------------------------------------------ fetch
def stage_fetch(work: Path, max_shards: int) -> None:
    cands = json.loads((work / "candidates.json").read_text())
    by_shard = defaultdict(set)
    for r in cands:
        by_shard[r["shard"]].add(r["video"])
    shards = sorted(by_shard, key=lambda s: -len(by_shard[s]))[:max_shards]
    adir = work / "audio"
    adir.mkdir(parents=True, exist_ok=True)
    for s in shards:
        want = {v for v in by_shard[s] if not (adir / f"{v}.flac").exists()}
        if not want:
            continue
        url = BASE.format(sub="ko000", kind="audio", idx=s, ext="tar.gz")
        print(f"fetch shard {s}: {len(want)} videos", flush=True)
        with urllib.request.urlopen(url, timeout=600) as resp, tarfile.open(fileobj=resp, mode="r|gz") as tf:
            for m in tf:
                vid = Path(m.name).stem
                if vid in want and m.isfile():
                    x, sr = sf.read(io.BytesIO(tf.extractfile(m).read()), dtype="float32")
                    sf.write(adir / f"{vid}.flac", to16k(x, sr), SR, format="FLAC")
                    want.discard(vid)
                    if not want:
                        break
    print("fetch: videos on disk", len(list(adir.glob("*.flac"))))


# ------------------------------------------------------------------ diarize
def diarize_vad_embed(x: np.ndarray, vad_model, emb_inf, max_speakers: int = 6, threshold: float = 0.75) -> list[dict]:
    """Ungated fallback: Silero VAD segments (pauses >= 100 ms split them), one wespeaker embedding per
    segment (long ones in 2 s pieces), agglomerative clustering on cosine distance.
    Turn changes in the Test always sit at a pause >= 0.3 s, so VAD-level speaker labels are enough."""
    import torch
    from silero_vad import get_speech_timestamps
    from sklearn.cluster import AgglomerativeClustering
    from pyannote.core import Segment

    ts = get_speech_timestamps(torch.from_numpy(x), vad_model, sampling_rate=SR, min_silence_duration_ms=100,
                               speech_pad_ms=20, min_speech_duration_ms=150, return_seconds=True)
    pieces = []  # (start, end, parent)
    for k, t in enumerate(ts):
        a, b = float(t["start"]), float(t["end"])
        n = max(1, int(round((b - a) / 2.0)))
        for i in range(n):
            pieces.append((a + (b - a) * i / n, a + (b - a) * (i + 1) / n, k))
    embs, keep = [], []
    wav = {"waveform": torch.from_numpy(x)[None], "sample_rate": SR}
    for i, (a, b, _) in enumerate(pieces):
        if b - a < 0.3:
            continue
        e = emb_inf.crop(wav, Segment(a, b))
        e = np.asarray(e).reshape(-1)
        if np.all(np.isfinite(e)):
            embs.append(e / (np.linalg.norm(e) + 1e-9))
            keep.append(i)
    if len(keep) < 2:
        return []
    E = np.stack(embs)
    labels = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                     distance_threshold=threshold).fit_predict(E)
    # keep the max_speakers largest clusters; others become "unk" (they break runs, so those turns drop out)
    big = {c for c, _ in Counter(labels).most_common(max_speakers)}
    lab = {i: (f"S{c}" if c in big else "unk") for i, c in zip(keep, labels)}
    segs = []
    for i, (a, b, parent) in enumerate(pieces):
        spk = lab.get(i, "unk")
        if segs and segs[-1]["_p"] == parent and segs[-1]["spk"] == spk:
            segs[-1]["end"] = round(b, 3)  # pieces of one VAD segment with the same speaker merge back
        else:
            segs.append({"start": round(a, 3), "end": round(b, 3), "spk": spk, "_p": parent})
    for s in segs:
        s.pop("_p")
    return segs


def stage_diarize(work: Path, method: str = "pyannote") -> None:
    import torch

    ddir = work / "diar"
    ddir.mkdir(exist_ok=True)
    if method == "vad-embed":
        from silero_vad import load_silero_vad
        from pyannote.audio import Inference, Model
        from pyannote.audio.core.task import Problem, Resolution, Specifications

        # torch >= 2.6 loads checkpoints with weights_only=True; allow exactly the classes pyannote stores
        torch.serialization.add_safe_globals([torch.torch_version.TorchVersion, Specifications, Problem, Resolution])

        vad = load_silero_vad()
        emb = Inference(Model.from_pretrained("pyannote/wespeaker-voxceleb-resnet34-LM"), window="whole")
        if torch.backends.mps.is_available():
            emb.to(torch.device("mps"))
        for f in sorted((work / "audio").glob("*.flac")):
            out = ddir / f"{f.stem}.json"
            if out.exists():
                continue
            x, _ = sf.read(f, dtype="float32")
            segs = diarize_vad_embed(x, vad, emb)
            out.write_text(json.dumps(segs))
            print(f"diarize(vad-embed) {f.stem}: {len(segs)} segments, {len({s['spk'] for s in segs})} speakers", flush=True)
        return
    from pyannote.audio import Pipeline

    pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=os.environ.get("HF_TOKEN"))
    if torch.cuda.is_available():
        pipe.to(torch.device("cuda"))
    elif torch.backends.mps.is_available():
        pipe.to(torch.device("mps"))
    for f in sorted((work / "audio").glob("*.flac")):
        out = ddir / f"{f.stem}.json"
        if out.exists():
            continue
        x, _ = sf.read(f, dtype="float32")
        ann = pipe({"waveform": torch.from_numpy(x)[None], "sample_rate": SR})
        ann = getattr(ann, "speaker_diarization", ann)
        segs = [{"start": round(t.start, 3), "end": round(t.end, 3), "spk": spk} for t, _, spk in ann.itertracks(yield_label=True)]
        out.write_text(json.dumps(segs))
        print(f"diarize {f.stem}: {len(segs)} segments, {len({s['spk'] for s in segs})} speakers", flush=True)


# ------------------------------------------------------------------ turns
def stage_turns(work: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    tdir = work / "turns"
    tdir.mkdir(exist_ok=True)
    rows = []
    stats = Counter()
    for dj in sorted((work / "diar").glob("*.json")):
        vid = dj.stem
        rng = np.random.default_rng([seed, zlib.crc32(vid.encode())])  # per video: adding videos changes nothing else
        segs = sorted(json.loads(dj.read_text()), key=lambda s: s["start"])
        spk_time = Counter()
        for s in segs:
            if s["spk"] != "unk":
                spk_time[s["spk"]] += s["end"] - s["start"]
        if len(spk_time) < 2 or sorted(spk_time.values())[-2] < 30:  # need a real second speaker
            stats["video_one_speaker"] += 1
            continue
        x, _ = sf.read(work / "audio" / f"{vid}.flac", dtype="float32")
        pool = quiet_pool(x)
        # merge each speaker's segments into runs broken by any other speaker's speech
        i = 0
        while i < len(segs):
            spk = segs[i]["spk"]
            j, end = i, segs[i]["end"]
            while j + 1 < len(segs) and segs[j + 1]["spk"] == spk:
                j += 1
                end = max(end, segs[j]["end"])
            run = segs[i:j + 1]
            if spk == "unk":
                i = j + 1
                continue
            nxt = segs[j + 1] if j + 1 < len(segs) else None
            prev = segs[i - 1] if i > 0 else None
            i = j + 1
            if nxt is None or prev is None or nxt["spk"] == "unk":
                continue
            if spk_time[spk] < 20 or spk_time[nxt["spk"]] < 20:  # tiny clusters are often the same voice split off
                stats["minor_speaker"] += 1
                continue
            start = run[0]["start"]
            gap = nxt["start"] - end
            lead = min(0.5, start - prev["end"])
            if gap < 0.3:
                stats["eot_gap_short_or_overlap"] += 1
                continue
            if lead < 0.1:
                stats["overlap_at_start"] += 1
                continue
            if not (1.0 <= end - start <= 30.0):
                stats["turn_length"] += 1
                continue
            # pauses inside the run (diarization keeps each speaker's pauses as gaps between its segments)
            holds, cur = [], run[0]["end"]
            for s in run[1:]:
                if s["start"] > cur:
                    holds.append((cur, s["start"]))
                cur = max(cur, s["end"])
            if any(b - a > 5.0 for a, b in holds):
                stats["hold_over_5s"] += 1
                continue
            speech_db = seg_db(x, start, end)
            gap_db = seg_db(x, end + 0.05, nxt["start"] - 0.05)
            if gap_db > speech_db - 12:  # music or noise under the "silence"
                stats["noisy_gap"] += 1
                continue
            # audio: lead + turn + real gap, then the video's own room tone so the eot pause lasts 1.5-3 s
            t0 = start - lead
            tail = float(rng.uniform(1.5, 3.0))
            seg = x[int(t0 * SR): int(nxt["start"] * SR) - int(0.02 * SR)]
            if gap < tail:
                seg = np.concatenate([seg, room_tone(pool, tail - (len(seg) / SR - (end - t0)), rng)])
            dur = len(seg) / SR
            spans = []
            for a, b in holds:
                sp = snap_span(a - t0, b - t0)
                if sp:
                    spans.append({"start": sp[0], "end": sp[1], "label": "hold"})
            e0 = np.ceil((end - t0) * 10 - 1e-6) / 10
            spans.append({"start": round(float(e0), 1), "end": round(dur, 6), "label": "eot"})
            tid = f"yt_{vid}_{int(start * 10):06d}"
            sf.write(tdir / f"{tid}.wav", seg, SR)
            rows.append({"id": tid, "video": vid, "speaker": run[0]["spk"], "t_start": round(t0, 3), "t_end": round(end, 3),
                         "next_start": round(nxt["start"], 3), "prev": [round(prev["start"], 3), round(prev["end"], 3)],
                         "duration": round(dur, 6), "silence_spans": spans, "natural_eot_gap": round(gap, 3),
                         "speech_db": round(speech_db, 1), "gap_db": round(gap_db, 1)})
            stats["kept"] += 1
    (work / "turns.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    print("turns:", dict(stats), "videos:", len({r["video"] for r in rows}))


# ------------------------------------------------------------------ words
def stage_words(work: Path, per_video: int = 0, seed: int = 0) -> None:
    import torch
    from transformers import pipeline

    out = work / "turns_words.jsonl"
    done = {json.loads(l)["id"] for l in out.read_text().splitlines() if l.strip()} if out.exists() else set()
    dev = 0 if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else -1)
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo", device=dev,
                   torch_dtype=torch.float16 if dev != -1 else torch.float32)
    rows = [json.loads(l) for l in (work / "turns.jsonl").read_text().splitlines() if l.strip()]
    if per_video:  # transcribe at most per_video turns per video (already transcribed ones count first)
        rng = np.random.default_rng(seed)
        by_video = defaultdict(list)
        for r in rows:
            by_video[r["video"]].append(r)
        rows = []
        for v in by_video.values():
            old = [r for r in v if r["id"] in done]
            new = [r for r in v if r["id"] not in done]
            rng.shuffle(new)
            rows += new[:max(0, per_video - len(old))]
    rows = [r for r in rows if r["id"] not in done]  # resumable: only turns not transcribed yet
    if not rows:
        return
    BS = 16 if dev == 0 else 2  # word timestamps keep cross-attention for every step; MPS runs out at 16
    audio_cache: dict[str, np.ndarray] = {}
    res = []
    gen = {"language": "korean", "task": "transcribe", "max_new_tokens": 160}  # a 30 s turn needs < 160 tokens; caps loops
    for k in range(0, len(rows), 16):
        batch = rows[k:k + 16]
        wavs = [sf.read(work / "turns" / f"{r['id']}.wav", dtype="float32")[0] for r in batch]
        hyp = []
        for w in wavs:  # one at a time: a Whisper word-timestamp error on one clip must not stop the batch
            try:
                hyp.append(asr({"raw": w, "sampling_rate": SR}, return_timestamps="word", generate_kwargs=gen))
            except (IndexError, ValueError) as e:  # transformers fails on a token cut inside a Korean character
                print(f"  word timestamps failed ({type(e).__name__}); turn left without words", flush=True)
                hyp.append({"text": "", "chunks": []})
        prevs = []
        for r in batch:
            if r["video"] not in audio_cache:
                audio_cache.clear()
                audio_cache[r["video"]] = sf.read(work / "audio" / f"{r['video']}.flac", dtype="float32")[0]
            a, b = r["prev"]
            prevs.append(audio_cache[r["video"]][int(max(a, b - 10) * SR): int(b * SR)])  # last 10 s is enough context
        prev_txt = asr([{"raw": p, "sampling_rate": SR} for p in prevs], batch_size=BS, generate_kwargs=gen)
        for r, h, p in zip(batch, hyp, prev_txt):
            words = [{"start": round(float(c["timestamp"][0] or 0), 2),
                      "end": round(float(c["timestamp"][1] or c["timestamp"][0] or 0), 2), "word": " " + c["text"].strip()}
                     for c in h.get("chunks", []) if c["text"].strip()]
            r["words"], r["text"], r["prev_text"] = words, h["text"].strip(), p["text"].strip()
            res.append(r)
        with out.open("a") as fh:  # append each batch so a stop loses at most 16 turns
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in batch)
        print(f"words {len(res)}/{len(rows)}", flush=True)


# ------------------------------------------------------------------ check (Gemini)
CHECK_PROMPT = """너는 한국어 대화 전사를 보고 말차례 경계를 확인한다. 각 항목마다 화자 A의 말과, A가 멈춘 뒤 화자 B가 바로 꺼낸 말이 있다.
A가 말을 끝낸 뒤 B가 말한 것이면 "complete", A가 문장 중간인데 B가 끼어든 것이면 "cut_in", A의 전사가 음악·가사·게임 소리·의미 없는 글자라 판단할 수 없으면 "unusable"로 답한다.
B의 말이 "(알 수 없음)"이면 A의 말만 보고 판단한다: A가 한 말을 마쳤으면 "complete", 문장 중간에서 끊겼으면 "cut_in". B를 몰라서 "unusable"로 답하지 않는다.
JSON 배열로만 답한다: [{"index": 0, "label": "complete"}, ...]"""


def stage_check(work: Path, model: str) -> None:
    out = work / "turns_checked.jsonl"
    if out.exists():
        return
    from google import genai
    from google.genai import types

    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    client = genai.Client(api_key=key)
    rows = [json.loads(l) for l in (work / "turns_words.jsonl").read_text().splitlines() if l.strip()]
    # B's first words come from the next turn of the same video when we have it, else unknown
    by_video = defaultdict(list)
    for r in rows:
        by_video[r["video"]].append(r)
    for v in by_video.values():
        v.sort(key=lambda r: r["t_start"])
        for a, b in zip(v, v[1:]):
            if abs(b["prev"][0] - a["next_start"]) < 0.5 or b["speaker"] != a["speaker"]:
                a["next_text"] = b["text"][:80]
    import time

    labels, used = {}, {}
    models = [m.strip() for m in model.split(",") if m.strip()]  # tried in order; a model out of quota is skipped
    dead: set[str] = set()
    B = 50  # 50 turns per request keeps a 500-turn Test to ~10 requests (fits the free tier)
    for k in range(0, len(rows), B):
        batch = rows[k:k + B]
        items = [{"index": i, "A": r["text"][-200:], "B_next": r.get("next_text", "(알 수 없음)")} for i, r in enumerate(batch)]
        for attempt in range(3 * len(models)):
            live = [m for m in models if m not in dead]
            if not live:
                break
            m = live[attempt % len(live)]
            try:
                resp = client.models.generate_content(
                    model=m, contents=CHECK_PROMPT + "\n" + json.dumps(items, ensure_ascii=False),
                    config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.0))
                out_items = json.loads(resp.text)
            except Exception as e:  # quota, overload or bad JSON: next model
                if "PerDay" in str(e) or "404" in str(e):
                    dead.add(m)
                print(f"  {m}: {type(e).__name__} {str(e)[:90]}", flush=True)
                time.sleep(5)
                continue
            for o in out_items:
                if isinstance(o, dict) and isinstance(o.get("index"), int) and 0 <= o["index"] < len(batch):
                    labels[batch[o["index"]]["id"]] = o.get("label")
                    used[batch[o["index"]]["id"]] = m
            break
        print(f"check {min(k + B, len(rows))}/{len(rows)}", flush=True)
    for r in rows:
        r["llm_check"] = labels.get(r["id"], "missing")
        r["llm_check_model"] = used.get(r["id"])
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    print("check:", Counter(r["llm_check"] for r in rows))


# ------------------------------------------------------------------ export
CARD = """---
license: cc-by-4.0
language: [ko]
task_categories: [voice-activity-detection]
configs:
- config_name: ko
  data_files:
  - split: test
    path: data/ko/test-*.parquet
---
# Korean end-of-turn Test (AI-labelled, YODAS2)

**AI 라벨 Test (사람 확인 없음).** Korean test set for end-of-turn (EOT) detection in the
[LiveKit eot-bench](https://github.com/livekit/eot-bench) format, made for the Korean EOT leaderboard
(github.com/gimghoon/speech_leaderboard, v4). LiveKit's Korean validation set (377 turns) is the
Validation set; this set is the Test.

- **Audio:** {n_videos} Korean YouTube videos from [YODAS2](https://huggingface.co/datasets/espnet/yodas2.1)
  (`ko000`, manual subtitles; originally CC BY 3.0, YODAS2 CC BY 4.0). Video ids are in `video`.
- **Labels (all automatic):** {diar_line} A turn is a run of one
  speaker's speech with nobody else speaking in between. Pauses inside it are `hold`; the gap before the other
  speaker starts is the `eot` (kept only when that gap is >= 0.3 s and quiet). The eot pause is extended with the
  video's own background sound to 1.5-3 s so streaming models can respond. Turns with overlap, music under the
  pauses or holds > 5 s are dropped. {check_line}
- **Words:** Whisper large-v3-turbo word timestamps. `messages` holds the previous speaker's line (Whisper).
- **Size:** {n_turns} turns, {n_hold} hold / {n_turns} eot spans (holds 0.2-5 s are scored by eot-bench).

**Limits:** diarization and ASR errors go straight into the labels; the eot rule ("someone else spoke next")
can disagree with what a person would call a finished turn; YouTube conversations (vlogs, interviews, skits)
differ from call-centre dialogues. Synthetic tail tone follows each eot.
"""


def asr_looks_wrong(r: dict) -> bool:
    """Whisper loops ("다기고기 다기고기 ...") or puts words in the eot pause (a missed speaker change)."""
    toks = [w["word"].strip() for w in r["words"]]
    if len(toks) >= 6 and Counter(toks).most_common(1)[0][1] >= max(4, 0.3 * len(toks)):
        return True
    eot_start = r["silence_spans"][-1]["start"]
    return max(w["end"] for w in r["words"]) > eot_start + 0.5


DIAR_LINE = {
    "pyannote": "pyannote speaker-diarization-3.1 gives who speaks when.",
    "vad-embed": ("Silero VAD finds speech; a wespeaker ResNet34 voice embedding per stretch of speech, clustered by "
                  "cosine distance, gives who speaks when (speakers with < 20 s in a video are left out)."),
}


def stage_export(work: Path, target: int, per_video: int, push: str | None, seed: int, diarizer: str = "pyannote") -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    src = work / "turns_checked.jsonl"
    checked = src.exists()
    if not checked:
        src = work / "turns_words.jsonl"
    rows = [json.loads(l) for l in src.read_text().splitlines() if l.strip()]
    # turns.jsonl matches the wavs on disk; take timing from it and only words/text/checks from src
    cur = {r["id"]: r for r in (json.loads(l) for l in (work / "turns.jsonl").read_text().splitlines() if l.strip())}
    rows = [{**r, **{k: cur[r["id"]][k] for k in ("duration", "silence_spans")}} for r in rows if r["id"] in cur]
    n0 = len(rows)
    if checked:
        rows = [r for r in rows if r.get("llm_check") == "complete"]
    n_llm = len(rows)
    rows = [r for r in rows if len(r.get("words", [])) >= 1 and len(re.findall(r"[가-힣]", r.get("text", ""))) >= 2]
    rows = [r for r in rows if not asr_looks_wrong(r)]
    rng = np.random.default_rng(seed)
    by_video = defaultdict(list)
    for r in rows:
        by_video[r["video"]].append(r)
    picked = []
    for v, rs in by_video.items():
        rng.shuffle(rs)
        picked += rs[:per_video]
    rng.shuffle(picked)
    picked = sorted(picked[:target], key=lambda r: r["id"])
    recs = []
    for r in picked:
        wav = (work / "turns" / f"{r['id']}.wav").read_bytes()
        recs.append({"id": r["id"], "audio": {"bytes": wav, "path": None}, "language": "ko", "duration": r["duration"],
                     "silence_spans": [{"start": s["start"], "end": s["end"]} for s in r["silence_spans"]],
                     "words": r["words"], "messages": [{"role": "assistant", "content": r.get("prev_text") or None}],
                     "video": r["video"]})
    out_dir = work / "hf" / "data" / "ko"
    out_dir.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(recs)
    pq.write_table(table, out_dir / "test-00000-of-00001.parquet")
    n_hold = sum(len(r["silence_spans"]) - 1 for r in picked)
    check_line = ((f"Gemini read each turn's transcript and the next speaker's words; {n0 - n_llm} of {n0} candidate "
                   "turns it judged as a cut-in or unusable were dropped. ") if checked else "") + (
        f"{n_llm - len(rows)} more were dropped for a looping transcript or words inside the eot pause. "
        f"At most {per_video} turns per video were kept.")
    (work / "hf" / "README.md").write_text(CARD.format(n_videos=len({r['video'] for r in picked}), n_turns=len(picked),
                                                       n_hold=n_hold, check_line=check_line,
                                                       diar_line=DIAR_LINE[diarizer]))
    (work / "test_manifest.json").write_text(json.dumps({"turns": len(picked), "holds": n_hold, "videos": len({r['video'] for r in picked}),
                                                         "candidates": n0, "after_filters": len(rows)}, indent=1))
    print(f"export: {len(picked)} turns, {n_hold} holds, {len({r['video'] for r in picked})} videos -> {out_dir}")
    if push:
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ.get("HF_TOKEN"))
        api.create_repo(push, repo_type="dataset", exist_ok=True)
        api.upload_folder(folder_path=str(work / "hf"), repo_id=push, repo_type="dataset",
                          commit_message="Korean EOT Test (AI-labelled, YODAS2)")
        print("pushed to", push)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--stages", default="select,fetch,diarize,turns,words,export")
    ap.add_argument("--text-shards", type=int, default=120)
    ap.add_argument("--candidates", type=int, default=150)
    ap.add_argument("--max-shards", type=int, default=14)
    ap.add_argument("--target", type=int, default=400)
    ap.add_argument("--per-video", type=int, default=20)
    ap.add_argument("--gemini-model", default="gemini-3.8-flash,gemini-3.7-flash,gemini-3.6-flash,gemini-3.5-flash,gemini-3.5-flash-lite",
                    help="comma list, tried in order")
    ap.add_argument("--push", help="Hugging Face dataset repo to upload to")
    ap.add_argument("--diarizer", choices=["pyannote", "vad-embed"], default="pyannote",
                    help="pyannote 3.1 (gated) or the ungated Silero VAD + wespeaker clustering fallback")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    st = set(args.stages.split(","))
    if "select" in st:
        stage_select(args.work, args.text_shards, args.candidates)
    if "fetch" in st:
        stage_fetch(args.work, args.max_shards)
    if "diarize" in st:
        stage_diarize(args.work, args.diarizer)
    if "turns" in st:
        stage_turns(args.work, args.seed)
    if "words" in st:
        stage_words(args.work, args.per_video, args.seed)
    if "check" in st:
        stage_check(args.work, args.gemini_model)
    if "export" in st:
        stage_export(args.work, args.target, args.per_video, args.push, args.seed, args.diarizer)


if __name__ == "__main__":
    main()
