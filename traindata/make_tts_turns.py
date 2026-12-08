#!/usr/bin/env python3
"""T4: synthetic hesitant explanations read by a Korean TTS, with exact pause labels.

Each script in tts_scripts.json is split at ' / '. Every segment is synthesised
separately, so the inserted pauses (and their HOLD labels) are exact. Fillers
("음", "그러니까" ...) are sometimes prepended to the segment after a pause.

Run on Colab (needs torch):
    pip install git+https://github.com/myshell-ai/MeloTTS.git && python -m unidic download
    python -m traindata.make_tts_turns --out data/train_auto_t4 --variants 20 --backend melo

Backends
  melo  MeloTTS Korean (MIT)              -- default
  mms   facebook/mms-tts-kor (CC BY-NC 4.0, needs `pip install uroman`); non-commercial only
Output: <out>/audio/*.wav and <out>/train.jsonl in the evaluator's canonical form.
"""
from __future__ import annotations

import argparse
import json
import re
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .synth import SR, TurnBuilder, augment_level, sample_pause, speech_bounds

HERE = Path(__file__).resolve().parent
SENTENCE_END = re.compile(r"[.?!]\s*$")


class MeloBackend:
    def __init__(self, device: str = "auto"):
        from melo.api import TTS
        self.model = TTS(language="KR", device=device)
        self.spk = self.model.hps.data.spk2id["KR"]
        self.sr = self.model.hps.data.sampling_rate

    def __call__(self, text: str, speed: float) -> tuple[np.ndarray, int]:
        audio = self.model.tts_to_file(text, self.spk, None, speed=speed, quiet=True)
        return np.asarray(audio, dtype=np.float32), self.sr


class MmsBackend:
    def __init__(self, device: str = "auto"):
        import torch
        import uroman as ur
        from transformers import AutoTokenizer, VitsModel
        self.torch = torch
        self.dev = "cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device)
        self.model = VitsModel.from_pretrained("facebook/mms-tts-kor").to(self.dev)
        self.tok = AutoTokenizer.from_pretrained("facebook/mms-tts-kor")
        self.uroman = ur.Uroman()
        self.sr = self.model.config.sampling_rate

    def __call__(self, text: str, speed: float) -> tuple[np.ndarray, int]:
        self.model.speaking_rate = speed
        inputs = self.tok(self.uroman.romanize_string(text), return_tensors="pt").to(self.dev)
        with self.torch.no_grad():
            wav = self.model(**inputs).waveform[0].cpu().numpy()
        return wav.astype(np.float32), self.sr


class FakeBackend:
    """Speech-like noise bursts, only for testing this script without a TTS install."""
    def __init__(self, device: str = "auto"):
        self.rng = np.random.default_rng(0)
        self.sr = 22050

    def __call__(self, text: str, speed: float) -> tuple[np.ndarray, int]:
        n_syl = max(1, len(re.findall(r"[가-힣0-9]", text)))
        out = []
        for _ in range(n_syl):
            L = int(self.sr * self.rng.uniform(0.12, 0.22) / speed)
            t = np.arange(L) / self.sr
            env = np.sin(np.pi * np.arange(L) / L)
            out.append(0.2 * env * np.sin(2 * np.pi * self.rng.uniform(110, 220) * t))
        x = np.concatenate([np.zeros(800), *out, np.zeros(800)])
        return x.astype(np.float32), self.sr


def to16k(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == SR:
        return x
    g = gcd(sr, SR)
    return resample_poly(x, SR // g, sr // g).astype(np.float32)


def trim(x: np.ndarray) -> np.ndarray:
    sb = speech_bounds(x)
    if sb is None:
        return x
    return x[max(0, int((sb[0] - 0.03) * SR)):int((sb[1] + 0.05) * SR)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/train_auto_t4"))
    ap.add_argument("--backend", choices=["melo", "mms", "fake"], default="melo")
    ap.add_argument("--variants", type=int, default=20, help="turns per script")
    ap.add_argument("--filler-p", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    bank = json.loads((HERE / "tts_scripts.json").read_text(encoding="utf-8"))
    tts = {"melo": MeloBackend, "mms": MmsBackend, "fake": FakeBackend}[args.backend](args.device)
    rng = np.random.default_rng(args.seed)
    (args.out / "audio").mkdir(parents=True, exist_ok=True)
    rows = []
    for si, script in enumerate(bank["scripts"]):
        segs = [s.strip() for s in script.split(" / ") if s.strip()]
        for v in range(args.variants):
            speed = float(rng.uniform(0.85, 1.15))
            pieces, tags = [], set()
            for j, seg in enumerate(segs):
                text = seg
                if j > 0 and rng.random() < args.filler_p:
                    text = f"{rng.choice(bank['fillers'])}, {seg}"
                    tags.add("filler")
                pieces.append(trim(to16k(*tts(text, speed))))
            tone_src = [p for p in pieces if len(p)]
            tb = TurnBuilder(rng, tone_src)
            tb.lead(rng.uniform(0.3, 0.8))
            for j, piece in enumerate(pieces):
                tb.speech(piece)
                if j < len(pieces) - 1:
                    tb.silence(sample_pause(rng), "hold")
                    tags.add("post_addition" if SENTENCE_END.search(segs[j]) else "mid_pause")
            noisy = rng.random() < 0.15
            audio, spans = tb.finish(rng.uniform(4.0, 5.0), post_noise=noisy)
            audio = augment_level(audio, rng)
            if any(s["end"] - s["start"] >= 1.5 for s in spans if s["label"] == "hold"):
                tags.add("long_pause")
            if noisy:
                tags.add("post_end_noise")
            if "아니" in script:
                tags.add("self_repair")
            tid = f"t4_{si:03d}_{v:02d}"
            sf.write(str(args.out / "audio" / f"{tid}.wav"), audio, SR, subtype="PCM_16")
            rows.append({"turn_id": tid, "speaker_id": f"tts:{args.backend}:script{si:03d}",
                         "audio_path": f"audio/{tid}.wav", "duration_s": round(len(audio) / SR, 3),
                         "kind": "t4", "sources": [f"script{si:03d}"], "tags": sorted(tags), "status": "ok",
                         "silence_spans": spans, "split": "train", "synthetic_voice": args.backend})
        print(f"script {si + 1}/{len(bank['scripts'])}", flush=True)
    # hold out whole scripts for dev so a model cannot memorise wording across splits
    dev_scripts = set(rng.choice(len(bank["scripts"]), size=max(1, len(bank["scripts"]) // 10), replace=False))
    for r in rows:
        if int(r["sources"][0][6:]) in dev_scripts:
            r["split"] = "dev"
    for split in ("train", "dev"):
        with open(args.out / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                if r["split"] == split:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} turns -> {args.out}")


if __name__ == "__main__":
    main()
