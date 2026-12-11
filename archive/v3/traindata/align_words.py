#!/usr/bin/env python3
"""Word timestamps for Zeroth utterances with Whisper (Colab GPU), so T2 cuts land exactly
between words instead of at syllable-count estimates.

    python -m traindata.align_words data/sources/zeroth [--model openai/whisper-large-v3-turbo] [--limit 3000]

Appends to <dir>/words.jsonl: {"id", "words": [{"word", "start", "end"}]}; already-aligned ids are skipped.
make_train_auto.py picks the file up automatically.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("--model", default="openai/whisper-large-v3-turbo")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    import torch
    from transformers import pipeline

    meta = [json.loads(l) for l in open(args.src / "meta.jsonl", encoding="utf-8")]
    out_path = args.src / "words.jsonl"
    done = set()
    if out_path.exists():
        done = {json.loads(l)["id"] for l in open(out_path, encoding="utf-8")}
    todo = [u for u in meta if u["id"] not in done][: args.limit]
    print(f"{len(todo)} utterances to align ({len(done)} done)")
    gpu = torch.cuda.is_available()
    asr = pipeline("automatic-speech-recognition", model=args.model,
                   torch_dtype=torch.float16 if gpu else torch.float32, device=0 if gpu else -1)
    with open(out_path, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), args.batch):
            chunk = todo[i:i + args.batch]
            outs = asr([str(args.src / u["path"]) for u in chunk], batch_size=args.batch,
                       return_timestamps="word", generate_kwargs={"language": "korean", "task": "transcribe"})
            for u, o in zip(chunk, outs):
                words = [{"word": c["text"].strip(), "start": round(c["timestamp"][0], 3),
                          "end": round(c["timestamp"][1] if c["timestamp"][1] is not None else c["timestamp"][0], 3)}
                         for c in o.get("chunks", []) if c["text"].strip()]
                f.write(json.dumps({"id": u["id"], "words": words}, ensure_ascii=False) + "\n")
            print(f"  {min(i + args.batch, len(todo))}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
