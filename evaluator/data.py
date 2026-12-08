"""Load evaluation turns in one canonical form.

Canonical turn (one JSON line):
    {"turn_id", "speaker_id", "audio_path", "tags": [...], "status",
     "silence_spans": [{"start", "end", "label": "hold"|"eot"}, ...]}

Two inputs are accepted:
  * records that already carry ``silence_spans`` (Ext-ko from eot-bench);
  * our Think annotations from tools/build_annotations.py, which carry
    ``hold_pauses`` and ``eot_s``; spans are derived from them.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .api import SAMPLE_RATE


@dataclass
class Span:
    turn_id: str
    index: int
    label: str          # "hold" | "eot"
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class Turn:
    turn_id: str
    speaker_id: str
    audio_path: Path
    spans: list[Span]
    tags: list[str] = field(default_factory=list)


def _resolve_labels(spans: list[dict]) -> list[str]:
    """eot-bench rule: an unlabeled span is 'hold' unless it is the last one."""
    out = []
    for i, s in enumerate(spans):
        lab = s.get("label")
        out.append(lab if lab in ("hold", "eot") else ("eot" if i == len(spans) - 1 else "hold"))
    return out


def turn_from_record(rec: dict, audio_dir: Path | None) -> Turn | None:
    if rec.get("status", "ok") != "ok":
        return None
    tid = rec.get("turn_id") or rec["id"]
    if "silence_spans" in rec:
        raw = sorted(rec["silence_spans"], key=lambda s: s["start"])
        labels = _resolve_labels(raw)
        spans = [Span(tid, i, lab, float(s["start"]), float(s["end"])) for i, (s, lab) in enumerate(zip(raw, labels))]
    else:  # Think annotation
        if rec.get("eot_s") is None:
            return None
        spans = [Span(tid, i, "hold", p["start"], p["end"]) for i, p in enumerate(rec["hold_pauses"])]
        spans.append(Span(tid, len(spans), "eot", rec["eot_s"], rec["duration_s"]))
    rel = rec.get("audio_path") or f"audio/{tid}.wav"
    path = (audio_dir / Path(rel).name) if audio_dir else Path(rel)
    return Turn(tid, rec.get("speaker_id") or tid, path, spans, list(rec.get("tags") or []))


def load_turns(annotations: Path, audio_dir: Path | None = None) -> list[Turn]:
    turns = []
    with open(annotations, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                t = turn_from_record(json.loads(line), audio_dir)
                if t is not None:
                    turns.append(t)
    return turns


def load_audio_16k(path: Path) -> np.ndarray:
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SAMPLE_RATE:
        g = gcd(sr, SAMPLE_RATE)
        x = resample_poly(x, SAMPLE_RATE // g, sr // g).astype(np.float32)
    return x
