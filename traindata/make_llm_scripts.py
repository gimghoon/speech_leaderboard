#!/usr/bin/env python3
"""v4 step 4a: spoken Korean turn scripts with pause positions, written by Gemini from KLUE-WoS seeds.

Each seed is one user turn of a KLUE-WoS dialogue (with the system turn before it).
Gemini rewrites it as a phone-call user turn split into segments; a pause goes
between segments (hold) and the turn ends after the last one (eot). The mix
follows docs/failure_analysis_v4.md section 4:

    continue_after_final  40%  formally final ending, then the speaker goes on
    number_dictation      25%  numbers / spelling read out in chunks
    short_closing         20%  short, clear closing answer (eot only)
    connective_filler     15%  pause after a connective ending or a filler

    python -m traindata.make_llm_scripts --n 20 --out data/train_tts/scripts_pilot.jsonl
    python -m traindata.make_llm_scripts --n 3000 --out data/train_tts/scripts.jsonl --resume

Needs `pip install google-genai datasets` and GEMINI_API_KEY (or ~/.config/gemini_api_key).
Scripts derived from KLUE-WoS (CC BY-SA 4.0) are shared under CC BY-SA 4.0.
"""
from __future__ import annotations

import argparse
import threading
from concurrent.futures import ThreadPoolExecutor
import json
import os
import random
import re
import time
from pathlib import Path

PROMPT_VERSION = "v4-2026-12-11"
DEFAULT_MODEL = "gemini-3.8-flash"
TYPES = [("continue_after_final", 0.40), ("number_dictation", 0.25), ("short_closing", 0.20), ("connective_filler", 0.15)]

SUBTYPES = {
    "continue_after_final": [
        ("listing_gogo", "앞 조각이 '-고요/-구요'로 끝나는 나열. 예: '인원은 네 명이고요 / 시간은 저녁 일곱 시쯤이요'"),
        ("background_geodeunyo", "앞 조각이 '-거든요'로 끝나는 배경 설명, 뒤에 본론. 예: '제가 다음 주에 서울에 가거든요 / 혹시 근처에 호텔 있을까요'"),
        ("announce_lgeyo", "앞 조각이 '-ㄹ게요'로 끝나는 예고, 뒤에 내용. 예: '제 번호 불러드릴게요 / 공일공 …'"),
        ("thanks_then_request", "앞 조각이 감사·인사·확인 문장('감사합니다', '네 알겠습니다'), 뒤에 새 요청. 예: '네 감사합니다 / 혹시 주차도 되나요'"),
        ("statement_then_addition", "앞 조각이 '-습니다/-어요'로 끝나는 완결 문장, 뒤에 덧붙임. 예: '그럼 거기로 할게요 / 아 그리고 조식도 포함인가요'"),
    ],
    "number_dictation": [
        ("phone", "전화번호를 서너 덩어리로 끊어 부른다"),
        ("reservation_code", "예약번호·확인번호(영문자+숫자 섞임)를 끊어 부른다"),
        ("email_spelling", "이메일 아이디를 영문자 한 글자씩 끊어 부른다"),
        ("address", "주소를 시·구·도로명·번지로 끊어 부른다"),
        ("date_time_people", "날짜·시간·인원을 하나씩 끊어 말한다"),
    ],
    "short_closing": [
        ("agree", "동의·확정. 예: '네 그렇게 해주세요'"),
        ("thanks", "감사·마무리. 예: '네 감사합니다'"),
        ("decline", "더 필요 없음. 예: '아니요 없습니다'"),
        ("confirm", "확인 대답. 예: '네 맞아요'"),
    ],
    "connective_filler": [
        ("connective", "앞 조각이 연결어미(-는데, -고, -서, -면, -니까, -지만)로 끝나 문장이 이어진다"),
        ("filler", "앞 조각 끝이나 뒤 조각 앞에 '음', '어', '그', '저기' 같은 필러가 있고 그 근처에서 쉰다"),
    ],
}

TYPE_RULES = {
    "continue_after_final": "조각 2~4개. 마지막이 아닌 조각 중 적어도 하나는 [유형 설명]대로 형태상 문장이 끝나지만 말은 이어진다.",
    "number_dictation": "조각 3~6개. 숫자·영문자는 TTS가 읽을 수 있게 한글 발음으로 쓴다(예: 공일공, 에이 비 씨, 칠 번지). 번호는 실제로 존재하지 않을 무작위 값으로 지어낸다. 마지막 조각은 '…입니다', '…이에요' 같은 마무리로 끝낸다.",
    "short_closing": "조각 1개(쉼 없음). 1~8어절의 짧고 분명한 마무리 대답. 직전 상담원 말에 자연스럽게 답한다.",
    "connective_filler": "조각 2~4개. 마지막이 아닌 조각 끝은 [유형 설명]대로 문장이 덜 끝난 채 쉰다.",
}

SYSTEM = """당신은 한국어 음성 대화 데이터를 만드는 작가입니다. 전화 상담에서 고객이 실제로 말하는 것처럼 자연스러운 구어체 한 말차례를 씁니다.
- 말차례를 '조각'으로 나눕니다. 조각 사이에서 고객이 잠깐 쉬고(같은 사람이 이어 말함), 마지막 조각 뒤에 말차례가 끝납니다.
- 글말이 아니라 입말로 씁니다: 구두점은 최소로, 숫자는 한글 발음으로, 괄호·기호·이모지는 쓰지 않습니다.
- 씨앗 대화의 상황(장소, 요청, 슬롯 값)을 따르되 표현은 새로 씁니다. 실존 인물의 실명이나 실제 연락처는 쓰지 않습니다.
- 각 항목의 요구(유형, 유형 설명, 마지막 조각 끝 방식)를 정확히 지킵니다."""


def load_seeds(split: str, rng: random.Random) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("klue/klue", "wos", split=split)
    seeds = []
    for d in ds:
        turns = d["dialogue"]
        for i, t in enumerate(turns):
            if t["role"] != "user":
                continue
            prev = turns[i - 1]["text"] if i > 0 and turns[i - 1]["role"] == "sys" else ""
            seeds.append({"guid": d["guid"], "turn_index": i, "domains": d["domains"], "user": t["text"],
                          "context": prev, "state": t["state"]})
    rng.shuffle(seeds)
    return seeds


def plan_items(n: int, rng: random.Random) -> list[dict]:
    counts = {name: int(round(n * share)) for name, share in TYPES}
    counts[TYPES[0][0]] += n - sum(counts.values())
    items = []
    for name, c in counts.items():
        subs = SUBTYPES[name]
        for k in range(c):
            sub, desc = subs[k % len(subs)]
            # the same 'continuing' endings must also appear at real turn ends (Validation has 18 eots in -ㄹ게요)
            final_style = "plain"
            if name != "short_closing" and rng.random() < 0.25:
                final_style = "continuing_form"
            items.append({"type": name, "subtype": sub, "subtype_desc": desc, "final_style": final_style})
    rng.shuffle(items)
    return items


def request_text(batch: list[dict]) -> str:
    lines = ["아래 항목마다 고객 말차례 하나를 쓰세요. 결과는 항목 순서대로 JSON 배열로 냅니다.", ""]
    for k, it in enumerate(batch):
        s = it["seed"]
        final = ("마지막 조각도 '-고요', '-거든요', '-ㄹ게요' 중 자연스러운 형태로 끝낸다(여기서 정말 말이 끝남)."
                 if it["final_style"] == "continuing_form" else "마지막 조각은 평범한 마무리로 끝낸다.")
        lines += [
            f"[{k}] 유형: {it['type']} / {it['subtype']}",
            f"    유형 설명: {it['subtype_desc']}",
            f"    규칙: {TYPE_RULES[it['type']]}",
            f"    마지막 조각: {final}",
            f"    씨앗 분야: {', '.join(s['domains'])}",
            f"    직전 상담원 말: {s['context'] or '(첫 말차례)'}",
            f"    씨앗 고객 말: {s['user']}",
            f"    슬롯: {', '.join(s['state'][-6:]) or '(없음)'}",
            "",
        ]
    return "\n".join(lines)


RESPONSE_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "index": {"type": "integer"},
            "context": {"type": "string", "description": "직전 상담원 말(씨앗을 고쳐 써도 됨)"},
            "segments": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["index", "context", "segments"],
    },
}

CLOSE = re.compile(r"(없어요|없습니다|없네요|없는 것 같아요|없는 거 같아요|됐어요|됐습니다)$")
COURTESY = re.compile(r"^(네 |아 |그럼 )?(감사|고맙|수고|안녕|들어가세요|좋은 하루)")
BAD = re.compile(r"[^가-힣\s,.?!~]")  # anything but Hangul and light punctuation (digits, Latin, stray scripts)


def check(item: dict, out: dict) -> str | None:
    segs = [s.strip() for s in out.get("segments", []) if s and s.strip()]
    if not segs:
        return "empty"
    if item["type"] == "short_closing" and len(segs) != 1:
        return "short_closing must be one segment"
    if item["type"] != "short_closing" and len(segs) < 2:
        return "needs at least two segments"
    if any(BAD.search(s) for s in segs):
        return "digits or symbols left in text"
    if any(CLOSE.search(segs[k]) and COURTESY.search(segs[k + 1]) for k in range(len(segs) - 1)):
        return "hold after a closing that is followed only by thanks/goodbye"
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="train", help="KLUE-WoS split for seeds")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--workers", type=int, default=8, help="parallel requests")
    args = ap.parse_args()

    from google import genai
    from google.genai import types

    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        path = Path("~/.config/gemini_api_key").expanduser()
        key = path.read_text().strip() if path.exists() else None
    if not key:
        raise SystemExit("GEMINI_API_KEY is not set (or ~/.config/gemini_api_key is missing)")
    client = genai.Client(api_key=key)

    rng = random.Random(args.seed)
    items = plan_items(args.n, rng)
    seeds = load_seeds(args.split, rng)
    for k, it in enumerate(items):
        it["script_id"] = f"tts_{args.seed}_{k:05d}"
        it["seed"] = seeds[k % len(seeds)]

    done = set()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.resume and args.out.exists():
        done = {json.loads(line)["script_id"] for line in args.out.read_text(encoding="utf-8").splitlines() if line.strip()}
    todo = [it for it in items if it["script_id"] not in done]
    config = types.GenerateContentConfig(system_instruction=SYSTEM, response_mime_type="application/json",
                                         response_schema=RESPONSE_SCHEMA, temperature=1.0)
    stats = {"ok": 0, "rejected": 0}
    # --model may list several models: when one runs out of its daily (free-tier) quota the next one takes over
    models = [m.strip() for m in args.model.split(",") if m.strip()]
    exhausted: set[str] = set()
    lock = threading.Lock()

    def ask(batch: list[dict]) -> tuple[list, str | None]:
        """Try the models in order; a model that is overloaded (503) or rate-limited is skipped for this batch."""
        for rnd in range(4):
            live = [m for m in models if m not in exhausted]
            if not live:
                return [], None
            for model in live:
                try:
                    resp = client.models.generate_content(model=model, contents=request_text(batch), config=config)
                    return json.loads(resp.text), model
                except Exception as exc:  # quota, overload, malformed JSON
                    msg = str(exc)
                    if "PerDay" in msg:
                        with lock:
                            if model not in exhausted:
                                exhausted.add(model)
                                print(f"daily quota used up on {model}", flush=True)
                    else:
                        print(f"{model}: {type(exc).__name__}: {msg[:100]}", flush=True)
            time.sleep(15 * (rnd + 1))
        return [], None

    batches = [todo[b:b + args.batch] for b in range(0, len(todo), args.batch)]
    n_done = 0
    with args.out.open("a", encoding="utf-8") as f, ThreadPoolExecutor(args.workers) as pool:
        for batch, (outs, model) in zip(batches, pool.map(ask, batches)):
            if model is None:
                stats["unanswered"] = stats.get("unanswered", 0) + len(batch)
                continue
            by_index = {o.get("index"): o for o in outs if isinstance(o, dict)}
            for k, it in enumerate(batch):
                out = by_index.get(k, {})
                why = check(it, out)
                if why:
                    stats["rejected"] += 1
                    print(f"rejected {it['script_id']} ({it['type']}): {why}: {out.get('segments')}")
                    continue
                segs = [s.strip() for s in out["segments"]]
                rec = {
                    "script_id": it["script_id"], "type": it["type"], "subtype": it["subtype"], "final_style": it["final_style"],
                    "context": out.get("context") or it["seed"]["context"], "segments": segs,
                    "labels": ["hold"] * (len(segs) - 1) + ["eot"],
                    "seed": {"guid": it["seed"]["guid"], "turn_index": it["seed"]["turn_index"], "text": it["seed"]["user"]},
                    "llm": model, "prompt_version": PROMPT_VERSION, "source_license": "CC BY-SA 4.0 (KLUE-WoS)",
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                stats["ok"] += 1
            f.flush()
            n_done += len(batch)
            print(f"{n_done}/{len(todo)} {stats}", flush=True)

if __name__ == "__main__":
    main()
