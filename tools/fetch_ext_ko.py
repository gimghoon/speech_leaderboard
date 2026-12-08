#!/usr/bin/env python3
"""Download the Korean subset of LiveKit eot-bench-data (CC BY 4.0) as Ext-ko.

    pip install pyarrow
    python tools/fetch_ext_ko.py data/ext_ko                  # download from Hugging Face
    python tools/fetch_ext_ko.py data/ext_ko ko.parquet       # or use a local parquet file

Writes data/ext_ko/audio/<id>.wav (original sample rate) and
data/ext_ko/annotations.jsonl in the evaluator's canonical form.
Ext-ko is a test set: do not train on it.
"""
from __future__ import annotations

import io
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

API = "https://huggingface.co/api/datasets/livekit/eot-bench-data/parquet/ko/validation"


def main() -> None:
    import pyarrow.parquet as pq

    out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/ext_ko")
    local = sys.argv[2:]  # optional: already-downloaded parquet files
    (out / "audio").mkdir(parents=True, exist_ok=True)
    rows = []
    if local:
        for p in local:
            rows.extend(pq.read_table(p).to_pylist())
    else:
        for url in json.loads(urllib.request.urlopen(API).read()):
            print("downloading", url)
            rows.extend(pq.read_table(io.BytesIO(urllib.request.urlopen(url).read())).to_pylist())
    with open(out / "annotations.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            audio = r["audio"]
            x, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=True)
            sf.write(str(out / "audio" / f"{r['id']}.wav"), x.mean(axis=1).astype(np.float32), sr, subtype="PCM_16")
            f.write(json.dumps({
                "turn_id": r["id"], "speaker_id": r["id"], "audio_path": f"audio/{r['id']}.wav",
                "duration_s": r.get("duration"), "cohort": r.get("cohort"), "tags": [], "status": "ok",
                "silence_spans": r["silence_spans"], "words": r.get("words"),
            }, ensure_ascii=False) + "\n")
    print(f"{len(rows)} turns -> {out}")


if __name__ == "__main__":
    main()
