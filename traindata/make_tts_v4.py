#!/usr/bin/env python3
"""v4 step 4b: read the LLM scripts with Qwen3-TTS (voice clone) and insert labelled pauses.

Why the whole turn is read in one pass: v3 synthesised every segment on its own,
so every segment ended with the falling pitch of a finished sentence and a hold
sounded exactly like an eot. Smart Turn only hears audio, so that removes the
signal it must learn. Here the TTS reads the whole turn (segments joined with
punctuation), so a segment that the speaker continues is spoken inside a longer
utterance. The script then finds each segment boundary in the audio and widens
it to a sampled pause filled with real room tone.

Boundary finding: the TTS usually leaves a short gap at the punctuation between
segments. For each boundary the expected time is the syllable-proportional
position; the nearest gap within the tolerance wins, else the quietest 30 ms
point near it (recorded as `boundary_method`). `--qc` transcribes every chunk
with Whisper and drops turns whose chunks do not match their segments.

Voices: reference clips of Zeroth-Korean train speakers (CC BY 4.0). 6 speakers
are held out for the dev split. The synthesised audio clones real voices, so
this data is for training only and is not published; the scripts and this code are.

    # Colab GPU
    pip install -U qwen-tts soundfile scipy transformers
    python -m traindata.make_tts_v4 --scripts data/train_tts/scripts.jsonl \
        --zeroth data/sources/zeroth_train --out data/train_tts --qc
    # 1,500 scripts x 2 voices on an L4 (batch 40): about 45 min
    # local smoke test, no TTS install
    python -m traindata.make_tts_v4 --scripts work/train_tts_pilot/scripts_pilot.jsonl \
        --zeroth data/sources/zeroth_train --out work/train_tts_pilot/fake --backend fake
"""
from __future__ import annotations

import argparse
import json
import re
import zlib
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .synth import FRAME, SR, TurnBuilder, augment_level, frame_db, quietest_point, speech_bounds

HANGUL = re.compile(r"[가-힣]")
NON_HANGUL = re.compile(r"[^가-힣\s,.?!~]")
FINAL_END = re.compile(r"(요|다|죠|까|네|구요|고요)$")
QUESTION_END = re.compile(r"(까요|나요|가요|어요\?|래요|ㄹ까|을까|을까요|습니까|합니까)$")
DEV_SPEAKERS = 6
DIGIT_KO = dict(zip("0123456789", ["공", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구"]))


# ----------------------------------------------------------------------------- text
def tts_text(segments: list[str]) -> str:
    """Join segments with the punctuation a reader would expect, so the TTS phrases them naturally."""
    out = []
    for k, s in enumerate(segments):
        s = s.strip().rstrip(".,?!")
        last = k == len(segments) - 1
        if QUESTION_END.search(s):
            out.append(s + "?")
        elif FINAL_END.search(s) or last:
            out.append(s + ".")
        else:
            out.append(s + ",")
    return " ".join(out)


def syllables(text: str) -> int:
    return max(1, len(HANGUL.findall(text)))


LETTER_KO = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                     ["에이", "비", "씨", "디", "이", "에프", "지", "에이치", "아이", "제이", "케이", "엘", "엠",
                      "엔", "오", "피", "큐", "알", "에스", "티", "유", "브이", "더블유", "엑스", "와이", "제트"]))


def normalize_for_cer(text: str) -> str:
    """Hangul only; Whisper writes digits and spelled letters in Latin form, the scripts in Hangul."""
    text = "".join(DIGIT_KO.get(c, LETTER_KO.get(c.upper(), c)) for c in text)
    return "".join(HANGUL.findall(text))


def chunk_passes(ref: str, hyp: str, limit: float) -> bool:
    """Chunks of 1-2 syllables (a spelled letter, one digit) are too short for a stable CER; only require speech."""
    if syllables(ref) <= 2:
        return bool(hyp.strip())
    return cer(ref, hyp) <= limit


def cer(ref: str, hyp: str) -> float:
    r, h = normalize_for_cer(ref), normalize_for_cer(hyp)
    if not r:
        return 0.0 if not h else 1.0
    prev = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, hc in enumerate(h, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc))
        prev = cur
    return prev[-1] / len(r)


# ----------------------------------------------------------------------------- audio
def to16k(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == SR:
        return x.astype(np.float32)
    g = gcd(sr, SR)
    return resample_poly(x, SR // g, sr // g).astype(np.float32)


def telephone(x: np.ndarray) -> np.ndarray:
    """Narrowband call: down to 8 kHz and back (the Validation turns are phone calls)."""
    return resample_poly(resample_poly(x, 1, 2), 2, 1).astype(np.float32)[: len(x)]


def gaps(x: np.ndarray, margin_db: float = 15.0, min_frames: int = 5) -> list[tuple[float, float]]:
    """Non-speech runs (>= 50 ms) strictly inside the speech."""
    db = frame_db(x)
    thr = max(np.percentile(db, 10) + margin_db, -60.0)
    quiet = db <= thr
    edges = np.diff(np.concatenate([[0], quiet.astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    out = [(s * FRAME, e * FRAME) for s, e in zip(starts, ends) if e - s >= min_frames and s > 0 and e < len(db)]
    return out


def find_boundaries(x: np.ndarray, segments: list[str]) -> list[dict]:
    """Cut point (s) between each pair of segments in the TTS audio."""
    sb = speech_bounds(x)
    if sb is None:
        return []
    t0, t1 = sb
    n = [syllables(s) for s in segments]
    cum = np.cumsum(n)[:-1] / sum(n)
    found = gaps(x)
    tol = max(0.35, 0.2 * (t1 - t0) / max(1, len(segments) - 1))
    used: set[int] = set()
    out, last = [], t0
    for c in cum:
        expect = t0 + c * (t1 - t0)
        cands = [(abs((a + b) / 2 - expect), i) for i, (a, b) in enumerate(found)
                 if i not in used and (a + b) / 2 > last and abs((a + b) / 2 - expect) <= tol]
        if cands:
            _, i = min(cands)
            used.add(i)
            a, b = found[i]
            out.append({"start": a, "end": b, "expect": expect, "method": "gap"})
            last = b
        else:
            t = quietest_point(x, max(last + 0.05, expect - 0.15), expect + 0.15)
            out.append({"start": t, "end": t, "expect": expect, "method": "quietest"})
            last = t
    return out


def hold_pause(rng: np.random.Generator) -> float:
    """Validation cuts only happen at holds >= 0.8 s, so long holds get extra weight: 40% 0.25-0.7 s, 60% 0.7-2 s."""
    lo, hi = (0.25, 0.7) if rng.random() < 0.4 else (0.7, 2.0)
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


# ----------------------------------------------------------------------------- backends
class QwenBackend:
    def __init__(self, model_id: str):
        import torch
        from qwen_tts import Qwen3TTSModel

        kw = {"device_map": "cuda:0" if torch.cuda.is_available() else "cpu",
              "dtype": torch.bfloat16 if torch.cuda.is_available() else torch.float32}
        self.model = Qwen3TTSModel.from_pretrained(model_id, **kw)
        self.prompts: dict[str, object] = {}

    def __call__(self, texts: list[str], refs: list[dict]) -> list[tuple[np.ndarray, int]]:
        prompts = []
        for r in refs:
            if r["speaker_id"] not in self.prompts:
                self.prompts[r["speaker_id"]] = self.model.create_voice_clone_prompt(
                    ref_audio=r["path"], ref_text=r["text"], x_vector_only_mode=False)
            prompts.append(self.prompts[r["speaker_id"]])
        # prompts are lists of items; batch by concatenating one item per text
        items = [p[0] if isinstance(p, list) else p for p in prompts]
        wavs, sr = self.model.generate_voice_clone(text=texts, language=["Korean"] * len(texts), voice_clone_prompt=items)
        return [(np.asarray(w, np.float32), sr) for w in wavs]


class FakeBackend:
    """Speech-like bursts with a gap at each comma/period, only to test this script without a GPU."""
    def __init__(self, *_):
        self.rng = np.random.default_rng(0)

    def __call__(self, texts, refs):
        out = []
        for text in texts:
            parts = []
            for piece in re.split(r"(?<=[,.?])\s+", text):
                for _ in range(syllables(piece)):
                    L = int(SR * self.rng.uniform(0.12, 0.2))
                    t = np.arange(L) / SR
                    parts.append(0.2 * np.sin(np.pi * np.arange(L) / L) * np.sin(2 * np.pi * self.rng.uniform(110, 220) * t))
                parts.append(np.zeros(int(SR * self.rng.uniform(0.08, 0.25))))
            out.append((np.concatenate([np.zeros(1600), *parts, np.zeros(1600)]).astype(np.float32), SR))
        return out


class WhisperQC:
    def __init__(self, model_id: str = "openai/whisper-large-v3-turbo"):
        import torch
        from transformers import pipeline

        self.pipe = pipeline("automatic-speech-recognition", model=model_id,
                             device=0 if torch.cuda.is_available() else -1,
                             torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32)

    def __call__(self, chunks: list[np.ndarray]) -> list[str]:
        res = self.pipe([{"raw": c, "sampling_rate": SR} for c in chunks], batch_size=16,
                        generate_kwargs={"language": "korean", "task": "transcribe"})
        return [r["text"] for r in res]


# ----------------------------------------------------------------------------- references
def load_references(zeroth: Path, rng: np.random.Generator) -> list[dict]:
    """One 4-9 s reference clip per Zeroth speaker (with its transcript)."""
    by_spk: dict[str, list[dict]] = {}
    for line in (zeroth / "meta.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        by_spk.setdefault(r["speaker_id"], []).append(r)
    refs = []
    for spk in sorted(by_spk):
        cands = by_spk[spk][:]
        rng.shuffle(cands)
        for r in cands:
            info = sf.info(zeroth / r["path"])
            if 4.0 <= info.duration <= 9.0:
                refs.append({"speaker_id": spk, "path": str(zeroth / r["path"]), "text": r["text"]})
                break
    return refs


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scripts", type=Path, required=True)
    ap.add_argument("--zeroth", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--backend", choices=["qwen", "fake"], default="qwen")
    ap.add_argument("--model", default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--qc", action="store_true", help="check every chunk with Whisper and drop mismatches")
    ap.add_argument("--max-cer", type=float, default=0.35)
    ap.add_argument("--telephone-p", type=float, default=0.5)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--voices", type=int, default=1, help="read every script with this many different speakers")
    ap.add_argument("--dev-share", type=float, default=0.08, help="share of scripts held out (read only by dev speakers)")
    ap.add_argument("--keep-raw", action="store_true", help="also save the TTS audio before pause insertion; keep QC failures")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    scripts = [json.loads(l) for l in args.scripts.read_text(encoding="utf-8").splitlines() if l.strip()]
    # same rule as make_llm_scripts.check: only Hangul and light punctuation survive into the TTS text
    scripts = [sc for sc in scripts if not any(NON_HANGUL.search(seg) for seg in sc["segments"])]
    if args.limit:
        scripts = scripts[: args.limit]
    refs = load_references(args.zeroth, rng)
    # dev = held-out scripts read by held-out speakers, so neither the text nor the voice leaks into train
    pools = {"dev": refs[-DEV_SPEAKERS:], "train": refs[:-DEV_SPEAKERS]}
    jobs = []
    for sc in scripts:
        # split and voices depend only on the script id, so appending scripts later and resuming keeps them stable
        split_rng = np.random.default_rng([args.seed, zlib.crc32(sc["script_id"].encode())])
        split = "dev" if split_rng.random() < args.dev_share else "train"
        pool = pools[split]
        picks = split_rng.choice(len(pool), size=min(args.voices, len(pool)), replace=False)
        for v, i in enumerate(picks):
            jobs.append({**sc, "id": sc["script_id"] if args.voices == 1 else f"{sc['script_id']}_v{v}",
                         "split": split, "ref": pool[int(i)]})
    tts = QwenBackend(args.model) if args.backend == "qwen" else FakeBackend()
    qc = WhisperQC() if args.qc else None

    (args.out / "audio").mkdir(parents=True, exist_ok=True)
    if args.keep_raw:
        (args.out / "raw").mkdir(parents=True, exist_ok=True)
    done = set()
    rows_path = args.out / "turns.jsonl"
    if rows_path.exists():
        done = {json.loads(l)["id"] for l in rows_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [j for j in jobs if j["id"] not in done]
    stats = {"ok": 0, "dropped": 0, "quietest_boundaries": 0}
    with rows_path.open("a", encoding="utf-8") as fout:
        for b in range(0, len(todo), args.batch):
            batch = todo[b:b + args.batch]
            chosen = [j["ref"] for j in batch]
            texts = [tts_text(s["segments"]) for s in batch]
            outs = tts(texts, chosen)
            for s, ref, text, (wav, sr) in zip(batch, chosen, texts, outs):
                x = to16k(wav, sr)
                sb = speech_bounds(x)
                if sb is None:
                    stats["dropped"] += 1
                    continue
                x = x[max(0, int((sb[0] - 0.03) * SR)): int((sb[1] + 0.05) * SR)]
                bounds = find_boundaries(x, s["segments"])
                if len(bounds) != len(s["segments"]) - 1:
                    stats["dropped"] += 1
                    continue
                cuts = [0.0] + [(bd["start"] + bd["end"]) / 2 for bd in bounds] + [len(x) / SR]
                chunks = [x[int(a * SR): int(c * SR)] for a, c in zip(cuts[:-1], cuts[1:])]
                if args.keep_raw:
                    sf.write(args.out / "raw" / f"{s['id']}.wav", x, SR)
                qc_info = None
                if qc is not None:
                    hyps = qc(chunks)
                    errs = [cer(ref_s, h) for ref_s, h in zip(s["segments"], hyps)]
                    limit = args.max_cer * (1.6 if s["type"] == "number_dictation" else 1.0)
                    passed = all(chunk_passes(r_s, h, limit) for r_s, h in zip(s["segments"], hyps))
                    qc_info = {"cer": [round(e, 3) for e in errs], "asr": hyps, "passed": passed}
                    if not passed and not args.keep_raw:
                        stats["dropped"] += 1
                        continue
                # rebuild the turn: real room tone of the reference recording fills every pause
                tone, _ = sf.read(ref["path"], dtype="float32")
                tb = TurnBuilder(rng=rng, tone_sources=[to16k(tone, sf.info(ref["path"]).samplerate)])
                tb.lead(float(rng.uniform(0.2, 0.6)))
                for k, ch in enumerate(chunks):
                    tb.speech(ch)
                    if k < len(chunks) - 1:
                        tb.silence(hold_pause(rng), "hold")
                audio, spans = tb.finish(tail_s=float(rng.uniform(1.0, 2.5)))
                phone = bool(rng.random() < args.telephone_p)
                if phone:
                    audio = telephone(audio)
                audio = augment_level(audio, rng)
                sf.write(args.out / "audio" / f"{s['id']}.wav", audio, SR)
                stats["ok"] += 1
                stats["quietest_boundaries"] += sum(bd["method"] == "quietest" for bd in bounds)
                fout.write(json.dumps({
                    "id": s["id"], "script_id": s["script_id"], "language": "ko", "audio_path": f"audio/{s['id']}.wav",
                    "duration": round(len(audio) / SR, 3), "silence_spans": spans,
                    "segments": s["segments"], "tts_text": text,
                    "messages": [{"role": "assistant", "content": s["context"]}],
                    "type": s["type"], "subtype": s["subtype"], "final_style": s["final_style"],
                    "speaker_id": ref["speaker_id"], "split": s["split"],
                    "telephone": phone, "boundary_methods": [bd["method"] for bd in bounds], "raw_cuts": [round(c, 3) for c in cuts],
                    "tts": args.model if args.backend == "qwen" else "fake", "qc": qc_info,
                }, ensure_ascii=False) + "\n")
            fout.flush()
            print(f"{min(b + args.batch, len(todo))}/{len(todo)} {stats}", flush=True)


if __name__ == "__main__":
    main()
