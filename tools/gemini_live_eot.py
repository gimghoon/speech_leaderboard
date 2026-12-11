"""Gemini Live as an end-of-turn system on Ext-ko (Ext-dev / Ext-test).

Each turn is streamed in real time into a fresh Live session (server VAD on,
barge-in on), followed by digital silence so the server can see the pause after
the last word. Every time the model starts to speak we log the audio time at
that moment ("onset"). A silence span fires at the first onset inside it.

Scores are written in the evaluator format (p = 0 before the onset, 1 from the
first query point at or after it), so ``evaluator.score`` applies the same
policy sweep, the same query window and the same bootstrap as for R1/G1/K1.

Note: an onset is what a caller would hear. It includes Gemini's decision,
its generation time and the network round trip, while R1/G1/K1 latencies are
decision time only. ``voice_activity`` events (server VAD end of speech) are
logged too when the server sends them.

    export GEMINI_API_KEY=...        # or put the key in ~/.config/gemini_api_key
    python tools/gemini_live_eot.py --annotations data/ext_ko/test.jsonl \
        --audio-dir data/ext_ko/audio --out runs/gemini_live/default/ext_test.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluator.api import SAMPLE_RATE  # noqa: E402
from evaluator.data import load_audio_16k, load_turns  # noqa: E402
from evaluator.run import query_times  # noqa: E402

CHUNK_S = 0.04
SYSTEM = ("당신은 한국어 전화 상담원입니다. 고객이 말을 끝냈다고 판단되면 한국어로 짧게 한두 문장으로 답하세요. "
          "고객이 아직 말하는 중이면 끼어들지 말고 기다리세요.")


def api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        p = Path.home() / ".config" / "gemini_api_key"
        if p.exists():
            key = p.read_text().strip()
    if not key:
        sys.exit("GEMINI_API_KEY is not set (or ~/.config/gemini_api_key is missing)")
    return key


def live_config(args):
    from google.genai import types
    aad = {}
    if args.silence_ms is not None:
        aad["silence_duration_ms"] = args.silence_ms
    if args.end_sens:
        aad["end_of_speech_sensitivity"] = getattr(types.EndSensitivity, f"END_SENSITIVITY_{args.end_sens.upper()}")
    if args.prefix_ms is not None:
        aad["prefix_padding_ms"] = args.prefix_ms
    cfg = {"response_modalities": ["AUDIO"], "system_instruction": SYSTEM, "output_audio_transcription": {}}
    if aad:
        cfg["realtime_input_config"] = {"automatic_activity_detection": aad}
    return cfg


async def run_turn(client, args, turn) -> dict:
    from google.genai import types
    audio = load_audio_16k(turn.audio_path)
    eot_start = max(s.start for s in turn.spans if s.label == "eot")
    total = max(len(audio) / SAMPLE_RATE, eot_start + args.pad)
    pcm = np.zeros(int(round(total * SAMPLE_RATE)), dtype=np.int16)
    pcm[: len(audio)] = np.clip(audio * 32767, -32768, 32767).astype(np.int16)
    raw = pcm.tobytes()
    step = int(CHUNK_S * SAMPLE_RATE) * 2

    events, onsets, said = [], [], []
    state = {"speaking": False}
    loop = asyncio.get_running_loop()
    async with client.aio.live.connect(model=args.model, config=live_config(args)) as session:
        t0 = loop.time()

        async def sender():
            for i in range(0, len(raw), step):
                due = t0 + (i // 2 + step // 2) / SAMPLE_RATE  # send a chunk once it has been "spoken"
                await asyncio.sleep(max(0.0, due - loop.time()))
                await session.send_realtime_input(audio=types.Blob(data=raw[i:i + step], mime_type=f"audio/pcm;rate={SAMPLE_RATE}"))

        async def receiver():
            while True:
                async for msg in session.receive():
                    now = round(loop.time() - t0, 3)
                    va = msg.voice_activity
                    if va is not None:
                        events.append({"t": now, "ev": f"va_{va.voice_activity_type}", "audio_offset": str(va.audio_offset)})
                    sc = msg.server_content
                    if sc is None:
                        continue
                    if sc.model_turn and any(p.inline_data for p in sc.model_turn.parts or []):
                        if not state["speaking"]:
                            state["speaking"] = True
                            onsets.append(now)
                            events.append({"t": now, "ev": "onset"})
                    if sc.output_transcription and sc.output_transcription.text:
                        said.append(sc.output_transcription.text)
                    for flag in ("interrupted", "generation_complete", "turn_complete", "waiting_for_input"):
                        if getattr(sc, flag):
                            events.append({"t": now, "ev": flag})
                    if sc.interrupted or sc.turn_complete:
                        state["speaking"] = False

        recv = asyncio.create_task(receiver())
        try:
            await sender()
            await asyncio.sleep(args.tail)
        finally:
            if recv.done() and not recv.cancelled() and recv.exception():
                raise recv.exception()  # e.g. quota error mid-stream: retry instead of logging "no response"
            recv.cancel()
            try:
                await recv
            except asyncio.CancelledError:
                pass
    return {"turn_id": turn.turn_id, "stream_s": round(total, 3), "eot_start": eot_start, "onsets": onsets,
            "events": events, "said": "".join(said)}


def to_scores(turn, onsets: list[float]) -> list[dict]:
    rows = []
    for span in turn.spans:
        ts = query_times(span)
        if not ts:
            continue
        inside = [o - span.start for o in onsets if span.start <= o < span.end + (99 if span.label == "eot" else 0)]
        fire = min(inside) if inside else np.inf
        p = [1.0 if rel + 1e-9 >= fire else 0.0 for rel in ts]
        rows.append({"turn_id": turn.turn_id, "span_index": span.index, "label": span.label,
                     "start": span.start, "end": span.end, "ts": ts, "p": p})
    return rows


async def main_async(args):
    from google import genai
    client = genai.Client(api_key=api_key(), http_options={"api_version": "v1beta"})
    turns = load_turns(args.annotations, args.audio_dir)
    if args.limit:
        turns = turns[: args.limit]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ev_path = args.out.with_suffix(".events.jsonl")
    done = {}
    if ev_path.exists():
        for line in ev_path.read_text().splitlines():
            r = json.loads(line)
            done[r["turn_id"]] = r
    todo = [t for t in turns if t.turn_id not in done]
    print(f"{len(turns)} turns, {len(done)} already done, model {args.model}, config {live_config(args).get('realtime_input_config')}", flush=True)
    sem = asyncio.Semaphore(args.concurrency)
    t_start = time.time()

    async def one(turn):
        async with sem:
            for attempt in range(3):
                try:
                    r = await asyncio.wait_for(run_turn(client, args, turn), timeout=60)  # a turn streams < 20 s
                    break
                except Exception as e:  # network / quota hiccups
                    print(f"  {turn.turn_id}: attempt {attempt + 1} failed: {type(e).__name__}: {e}", flush=True)
                    await asyncio.sleep(5 * (attempt + 1))
            else:
                return
            done[turn.turn_id] = r
            with open(ev_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if len(done) % 20 == 0:
                print(f"  {len(done)}/{len(turns)} turns ({time.time() - t_start:.0f}s)", flush=True)

    await asyncio.gather(*(one(t) for t in todo))
    missing = [t.turn_id for t in turns if t.turn_id not in done]
    with open(args.out, "w", encoding="utf-8") as f:
        for t in turns:
            if t.turn_id in done:
                for row in to_scores(t, done[t.turn_id]["onsets"]):
                    f.write(json.dumps(row) + "\n")
    meta = {"detector": f"Gemini Live ({args.model})", "model": args.model,
            "config": live_config(args).get("realtime_input_config"), "n_turns": len(turns) - len(missing),
            "missing": missing, "pad_s": args.pad, "note": "onset = first model audio; includes generation + network"}
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"scores -> {args.out}; missing {len(missing)}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations", type=Path, required=True)
    ap.add_argument("--audio-dir", type=Path, default=Path("data/ext_ko/audio"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="gemini-4-live")
    ap.add_argument("--silence-ms", type=int, default=None, help="server VAD silence_duration_ms (default: server's)")
    ap.add_argument("--end-sens", choices=["high", "low"], default=None)
    ap.add_argument("--prefix-ms", type=int, default=None)
    ap.add_argument("--pad", type=float, default=5.0, help="seconds of audio streamed after the EoT span starts")
    ap.add_argument("--tail", type=float, default=1.5, help="seconds to keep listening after the last chunk")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
