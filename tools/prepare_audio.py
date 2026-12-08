#!/usr/bin/env python3
"""Convert raw recordings to 16 kHz mono WAV and draft speech labels for Audacity.

Usage:
    python tools/prepare_audio.py RAW_DIR OUT_DIR [--vad silero|energy|auto]

RAW_DIR is searched recursively for audio files named like S03_B12.wav (or .m4a).
Writes:
    OUT_DIR/audio16k/<turn_id>.wav    16 kHz mono PCM16, no trimming or normalisation
    OUT_DIR/labels_auto/<turn_id>.txt Audacity label track, one "s" region per speech segment
    OUT_DIR/prepare_report.csv        per-file checks (trailing silence, clipping, ...)

The draft labels are only a starting point for human annotators; they are never ground truth.
"""
from __future__ import annotations

import argparse
import csv
import re
import shutil
import subprocess
import sys
import tempfile
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 16000
AUDIO_EXTS = {".wav", ".flac", ".m4a", ".mp3", ".ogg", ".aac", ".webm"}
TURN_ID_RE = re.compile(r"^S\d{2,3}_[A-Z]\d{2}$")
MIN_TRAILING_S = 4.0


def load_audio(path: Path) -> tuple[np.ndarray, int]:
    """Return mono float32 audio and its original sample rate."""
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception:
        if shutil.which("ffmpeg") is None:
            raise RuntimeError(f"{path.name}: soundfile cannot read it and ffmpeg is not installed")
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "x.wav"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(path), str(wav)], check=True)
            data, sr = sf.read(str(wav), dtype="float32", always_2d=True)
    return data.mean(axis=1), sr


def to_16k(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == SR:
        return x
    g = gcd(sr, SR)
    return resample_poly(x, SR // g, sr // g).astype(np.float32)


def energy_vad(x: np.ndarray, frame_s: float = 0.02, min_speech_s: float = 0.1,
               merge_gap_s: float = 0.15, margin_db: float = 12.0) -> list[tuple[float, float]]:
    """Simple fallback VAD: frames louder than the noise floor + margin."""
    hop = int(SR * frame_s)
    n = len(x) // hop
    if n == 0:
        return []
    frames = x[: n * hop].reshape(n, hop)
    db = 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-10)
    floor = np.percentile(db, 10)
    active = db > max(floor + margin_db, -55.0)
    segs, start = [], None
    for i, a in enumerate(active):
        if a and start is None:
            start = i
        elif not a and start is not None:
            segs.append([start * frame_s, i * frame_s])
            start = None
    if start is not None:
        segs.append([start * frame_s, n * frame_s])
    return postprocess(segs, min_speech_s, merge_gap_s)


def silero_vad(x: np.ndarray) -> list[tuple[float, float]]:
    from silero_vad import get_speech_timestamps, load_silero_vad  # pip install silero-vad
    import torch

    model = load_silero_vad()
    ts = get_speech_timestamps(torch.from_numpy(x), model, sampling_rate=SR,
                               threshold=0.5, min_speech_duration_ms=100,
                               min_silence_duration_ms=150, speech_pad_ms=30)
    return postprocess([[t["start"] / SR, t["end"] / SR] for t in ts], 0.1, 0.15)


def postprocess(segs, min_speech_s, merge_gap_s):
    merged: list[list[float]] = []
    for s, e in segs:
        if merged and s - merged[-1][1] < merge_gap_s:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(round(s, 3), round(e, 3)) for s, e in merged if e - s >= min_speech_s]


def pick_vad(name: str):
    if name in ("silero", "auto"):
        try:
            import silero_vad  # noqa: F401
            import torch  # noqa: F401
            return "silero", silero_vad
        except ImportError:
            if name == "silero":
                sys.exit("silero-vad/torch not installed: pip install silero-vad")
    return "energy", energy_vad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--vad", default="auto", choices=["auto", "silero", "energy"])
    ap.add_argument("--allow-any-name", action="store_true",
                    help="accept file names that do not match S##_X## (for testing)")
    args = ap.parse_args()

    vad_name, vad_fn = pick_vad(args.vad)
    audio_dir = args.out_dir / "audio16k"
    label_dir = args.out_dir / "labels_auto"
    audio_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in args.raw_dir.rglob("*") if p.suffix.lower() in AUDIO_EXTS)
    if not files:
        sys.exit(f"no audio files under {args.raw_dir}")
    print(f"{len(files)} files, VAD={vad_name}")

    rows = []
    for p in files:
        turn_id = p.stem
        warnings = []
        if not TURN_ID_RE.match(turn_id):
            if not args.allow_any_name:
                print(f"  skip {p.name}: name must look like S03_B12")
                continue
            warnings.append("bad_name")
        x, orig_sr = load_audio(p)
        y = to_16k(x, orig_sr)
        dur = len(y) / SR
        sf.write(str(audio_dir / f"{turn_id}.wav"), y, SR, subtype="PCM_16")

        segs = vad_fn(y)
        with open(label_dir / f"{turn_id}.txt", "w", encoding="utf-8") as f:
            for s, e in segs:
                f.write(f"{s:.3f}\t{e:.3f}\ts\n")

        lead = segs[0][0] if segs else None
        trail = dur - segs[-1][1] if segs else None
        peak = float(np.max(np.abs(y))) if len(y) else 0.0
        if not segs:
            warnings.append("no_speech_detected")
        if trail is not None and trail < MIN_TRAILING_S:
            warnings.append("trailing_lt_4s")
        if lead is not None and lead < 0.3:
            warnings.append("speech_at_start")
        if peak >= 0.999:
            warnings.append("clipping")
        if orig_sr < SR:
            warnings.append(f"upsampled_from_{orig_sr}")
        rows.append({
            "turn_id": turn_id, "source": str(p), "orig_sr": orig_sr, "duration_s": round(dur, 3),
            "n_segments": len(segs), "leading_s": None if lead is None else round(lead, 3),
            "trailing_s": None if trail is None else round(trail, 3), "peak": round(peak, 4),
            "vad": vad_name, "warnings": ";".join(warnings),
        })
        flag = f"  !! {';'.join(warnings)}" if warnings else ""
        print(f"  {turn_id}: {dur:.1f}s, {len(segs)} segs{flag}")

    report = args.out_dir / "prepare_report.csv"
    with open(report, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["turn_id"])
        w.writeheader()
        w.writerows(rows)
    n_warn = sum(1 for r in rows if r["warnings"])
    print(f"wrote {len(rows)} files -> {args.out_dir} ({n_warn} with warnings, see {report.name})")


if __name__ == "__main__":
    main()
