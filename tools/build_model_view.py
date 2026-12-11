#!/usr/bin/env python3
"""Per-pause model decisions -> listening viewer clips + disagreement analysis.

    /path/to/eot-bench/.venv/bin/python tools/build_model_view.py --bench ../eot-bench

For each model and each scored pause, apply that model's Lat@5% policy (site/leaderboard.json)
exactly as eot-bench's metrics.py does:
  point models   fire at score_point (0.2 s) if p(0.2) > threshold
  other models   fire at the first silence_dur with p > threshold
  response = max(action_delay, fire); a hold is cut if it is longer than the response or the timeout;
  an eot is detected if the response <= timeout, else its latency is the timeout.
Writes site/viewer.json + site/audio/v_*.wav (clips chosen by rule, see CHOOSE) and
site/analysis.json (counts behind the results page).
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
EPS = 1e-9
SR = 16000
SETS = {
    "validation": "livekit__eot-bench-data__validation__min_silence_100ms/ko",
    "test": "gimghoon__ko-eot-bench-test__test__min_silence_100ms/ko",
}
MODELS = [  # (run_id prefix, label, decision)
    ("smart_turn_audio_adapter", "Smart Turn v3.2", "Point"),
    ("smart_turn_ko_adapter", "Fine-tuned (KO)", "Point"),
    ("live_kit_turn_detector_adapter__", "LiveKit v1.1", "Point"),
    ("live_kit_turn_detector_mini_adapter", "LiveKit v1.1-mini", "Point"),
    ("inworld_sava_adapter", "Inworld SAVA", "Streaming"),
    ("vap_adapter", "VAP", "Streaming"),
    ("gemini_live_adapter", "Gemini Live", "Binary"),
]
POINT_S = 0.2


def load_policies() -> dict:
    lb = json.loads((ROOT / "site/leaderboard.json").read_text())
    return {r["run_id"]: {s: (r["results"].get(s) or {}).get("policy") for s in SETS} for r in lb["rows"]}


def decide(spans: pd.DataFrame, pred: pd.DataFrame, policy: dict, point: bool) -> pd.DataFrame:
    th, ad, to = policy["threshold"], policy["action_delay"], policy["timeout"]
    if point:
        p = pred[np.isclose(pred["silence_dur"], POINT_S)].set_index(["id", "span_index"])["p_eot"]
        sc = spans.join(p, on=["id", "span_index"])
        fire = np.where(sc["p_eot"].to_numpy() > th, POINT_S, np.inf)
    else:
        pos = pred[pred["p_eot"] > th].sort_values(["id", "span_index", "silence_dur"])
        first = pos.groupby(["id", "span_index"])["silence_dur"].first()
        fire = spans.join(first.rename("fire"), on=["id", "span_index"])["fire"].fillna(np.inf).to_numpy()
    resp = np.maximum(ad, fire)
    dur = spans["duration"].to_numpy()
    hold = spans["label"].to_numpy() == "hold"
    cut = hold & ((np.isfinite(fire) & (dur > resp + EPS)) | (dur > to + EPS))
    detect = ~hold & np.isfinite(fire) & (resp <= to + EPS)
    lat = np.where(detect, resp, to)
    out = spans[["id", "span_index", "label", "duration"]].copy()
    out["cut"], out["detect"], out["resp"] = cut, detect, np.where(hold, np.where(cut, np.minimum(resp, to), np.nan), lat)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", type=Path, default=ROOT.parent / "eot-bench")
    args = ap.parse_args()
    pol = load_policies()
    view_models, decisions, preds = {}, {}, {}
    for s, rel in SETS.items():
        d = args.bench / "output" / rel
        spans = pd.read_parquet(d / "span_set.parquet")
        spans = spans[(spans["label"] == "eot") | ((spans["duration"] >= 0.2 - EPS) & (spans["duration"] <= 5 + EPS))].reset_index(drop=True)
        tags_p = d / ("extras/tags.parquet" if s == "validation" else "tags.parquet")
        tags = pd.read_parquet(tags_p) if tags_p.exists() else None
        decisions[s], preds[s], view_models[s] = {}, {}, []
        for prefix, label, kind in MODELS:
            runs = [p for p in d.iterdir() if p.name.startswith(prefix) and (p / "predictions.parquet").exists()]
            if not runs:
                continue
            run = runs[0].name
            policy = pol.get(run, {}).get(s)
            if not policy:
                continue
            pred = pd.read_parquet(runs[0] / "predictions.parquet", columns=["id", "span_index", "silence_dur", "p_eot"])
            decisions[s][label] = decide(spans, pred, policy, kind == "Point")
            preds[s][label] = pred
            view_models[s].append({"label": label, "decision": kind, "policy": {k: policy[k] for k in ("threshold", "action_delay", "timeout")}})
        decisions[s]["_spans"] = spans
        decisions[s]["_tags"] = tags

    analysis = analyze(decisions)
    (ROOT / "site/analysis.json").write_text(json.dumps(analysis, ensure_ascii=False, indent=1))
    clips = choose(decisions)
    build_viewer(args.bench, clips, decisions, preds, view_models)


def frame(decisions: dict, s: str) -> pd.DataFrame:
    spans = decisions[s]["_spans"]
    df = spans[["id", "span_index", "label", "duration"]].copy()
    for m, d in decisions[s].items():
        if m.startswith("_"):
            continue
        df[m + "|cut"] = d["cut"].to_numpy()
        df[m + "|detect"] = d["detect"].to_numpy()
        df[m + "|resp"] = d["resp"].to_numpy()
    tags = decisions[s]["_tags"]
    if tags is not None and "tag" in tags.columns:
        df = df.merge(tags[["id", "span_index", "tag"]], on=["id", "span_index"], how="left")
    return df


def analyze(decisions: dict) -> dict:
    out = {}
    for s in SETS:
        df = frame(decisions, s)
        models = [c.split("|")[0] for c in df.columns if c.endswith("|cut")]
        h, e = df[df.label == "hold"], df[df.label == "eot"]
        res = {"n_hold": int(len(h)), "n_eot": int(len(e)), "models": {}}
        for m in models:
            res["models"][m] = {
                "cut_rate": float(h[m + "|cut"].mean()),
                "eot_detect_rate": float(e[m + "|detect"].mean()),
                "eot_mean_latency": float(e[m + "|resp"].mean()),
            }
        def pair(a, b):
            if a not in models or b not in models:
                return None
            r = {
                "hold_only_a_cuts": int((h[a + "|cut"] & ~h[b + "|cut"]).sum()),
                "hold_only_b_cuts": int((~h[a + "|cut"] & h[b + "|cut"]).sum()),
                "eot_only_a_detects": int((e[a + "|detect"] & ~e[b + "|detect"]).sum()),
                "eot_only_b_detects": int((~e[a + "|detect"] & e[b + "|detect"]).sum()),
            }
            if "tag" in h.columns:
                g = h.assign(ac=h[a + "|cut"] & ~h[b + "|cut"], bc=~h[a + "|cut"] & h[b + "|cut"]).groupby("tag")
                r["by_tag"] = {t: {"n": int(len(x)), "only_a_cuts": int(x.ac.sum()), "only_b_cuts": int(x.bc.sum())} for t, x in g}
            return r
        res["pairs"] = {
            "Smart Turn v3.2 vs Fine-tuned (KO)": pair("Smart Turn v3.2", "Fine-tuned (KO)"),
            "Smart Turn v3.2 vs Inworld SAVA": pair("Smart Turn v3.2", "Inworld SAVA"),
            "Smart Turn v3.2 vs LiveKit v1.1": pair("Smart Turn v3.2", "LiveKit v1.1"),
        }
        point = [m for m in models if m in ("Smart Turn v3.2", "Fine-tuned (KO)", "LiveKit v1.1", "LiveKit v1.1-mini")]
        allm = [m for m in models if m != "Gemini Live"]
        res["hold_cut_by_all_point"] = int(h[[m + "|cut" for m in point]].all(axis=1).sum())
        res["hold_cut_by_all"] = int(h[[m + "|cut" for m in allm]].all(axis=1).sum())
        res["eot_missed_by_all"] = int((~e[[m + "|detect" for m in allm]]).all(axis=1).sum())
        if "tag" in h.columns:
            allcut = h[h[[m + "|cut" for m in allm]].all(axis=1)]
            res["hold_cut_by_all_tags"] = allcut["tag"].value_counts().to_dict()
        out[s] = res
    return out


def choose(decisions: dict) -> list[dict]:
    """Deterministic picks: the first pause (by id order) meeting each condition."""
    picks = []
    v, t = frame(decisions, "validation"), frame(decisions, "test")
    def first(df, cond, why, s):
        x = df[cond].sort_values(["duration"], ascending=False) if "duration" in df else df[cond]
        x = x.sort_values("id", key=lambda c: c.str.extract(r"(\d+)$")[0].astype(int))
        if len(x):
            r = x.iloc[0]
            picks.append({"set": s, "id": r["id"], "span_index": int(r["span_index"]), "why": why})
    H, E = v.label == "hold", v.label == "eot"
    tag = v.get("tag")
    first(v, H & (tag == "final_ending") & v["Smart Turn v3.2|cut"] & ~v["Fine-tuned (KO)|cut"] & (v.duration >= 0.6),
          "‘~요’ 뒤 hold: Smart Turn은 끊고 Fine-tuned는 기다림", "validation")
    first(v, H & ~v["Smart Turn v3.2|cut"] & v["Fine-tuned (KO)|cut"] & (v.duration >= 0.6),
          "문장이 끝난 뒤 hold: Fine-tuned와 LiveKit은 끊고 Smart Turn은 기다림", "validation")
    first(v, E & v["LiveKit v1.1|detect"] & ~v["Gemini Live|detect"] & v["Inworld SAVA|detect"],
          "eot: LiveKit·SAVA는 응답, Gemini Live는 timeout", "validation")
    HT, ET = t.label == "hold", t.label == "eot"
    first(t, ET & t["Inworld SAVA|detect"] & ~t["Smart Turn v3.2|detect"] & ~t["Fine-tuned (KO)|detect"],
          "일상 대화 eot: SAVA는 응답, Point 모델은 timeout까지 기다림", "test")
    alld = [c for c in t.columns if c.endswith("|detect") and not c.startswith("Gemini")]
    first(t, ET & ~t[alld].any(axis=1),
          "일상 대화 eot: 어떤 모델도 끝을 알아채지 못함 (Test eot의 23%)", "test")
    return picks


def words_around(words, t0, t1):
    before = "".join(w["word"] for w in words if w["end"] <= t0 + 0.05)[-30:].strip()
    after = "".join(w["word"] for w in words if w["start"] >= t1 - 0.05)[:20].strip()
    return f"“…{before} [쉼] {after}…”" if after else f"“…{before}”"


def build_viewer(bench: Path, clips: list[dict], decisions: dict, preds: dict, view_models: dict) -> None:
    out_dir = ROOT / "site/audio"
    ann = {json.loads(l)["turn_id"]: json.loads(l) for l in open(ROOT / "data/ext_ko/annotations.jsonl", encoding="utf-8") if l.strip()}
    test_pq = sorted((Path.home() / ".cache/huggingface/hub/datasets--gimghoon--ko-eot-bench-test/snapshots").glob("*/data/ko/*.parquet"),
                     key=lambda p: p.stat().st_mtime)[-1]
    test_df = pd.read_parquet(test_pq).set_index("id")
    items = []
    for c in clips:
        spans = decisions[c["set"]]["_spans"]
        sp = spans[(spans.id == c["id"]) & (spans.span_index == c["span_index"])].iloc[0]
        if c["set"] == "validation":
            x, sr = sf.read(str(ROOT / "data/ext_ko/audio" / f"{c['id']}.wav"), dtype="float32", always_2d=True)
            words, source, video = ann[c["id"]]["words"], "Validation · call center", None
        else:
            row = test_df.loc[c["id"]]
            x, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32", always_2d=True)
            words, source, video = list(row["words"]), "Test · YouTube (YODAS2, CC BY 4.0)", row["video"]
        x = x.mean(1)
        view = float(sp.duration) if sp.label == "hold" else min(float(sp.duration), 3.5)
        c0 = max(0.0, float(sp.start) - 4.0)
        c1 = min(len(x) / sr, float(sp.start) + view + (1.5 if sp.label == "hold" else 0.3))
        name = f"v_{c['set'][0]}_{c['id']}_{c['span_index']}.wav"
        sf.write(str(out_dir / name), x[int(c0 * sr):int(c1 * sr)], sr, subtype="PCM_16")
        models = []
        for vm in view_models[c["set"]]:
            m = vm["label"]
            p = preds[c["set"]][m]
            p = p[(p.id == c["id"]) & (p.span_index == c["span_index"])].sort_values("silence_dur")
            p = p[p.silence_dur <= view + EPS]
            d = decisions[c["set"]][m]
            dr = d[(d.id == c["id"]) & (d.span_index == c["span_index"])].iloc[0]
            models.append({**vm, "p": [round(float(v), 4) for v in p.p_eot], "t0": float(p.silence_dur.iloc[0]) if len(p) else 0.0,
                           "cut": bool(dr.cut), "detect": bool(dr.detect),
                           "resp": None if pd.isna(dr.resp) else round(float(dr.resp), 2)})
        items.append({"src": f"audio/{name}", "set": c["set"], "source": source, "video": video, "why": c["why"],
                      "answer": sp.label, "pause_start": round(float(sp.start) - c0, 2), "pause": round(float(sp.duration), 2),
                      "view": round(view, 2), "duration": round(c1 - c0, 2), "stop_at": round(float(sp.start) - c0 + 0.4, 2),
                      "text": words_around(words, float(sp.start), float(sp.end)), "models": models})
    (ROOT / "site/viewer.json").write_text(json.dumps(items, ensure_ascii=False, indent=1))
    print(len(items), "clips:", [i["why"] for i in items])


if __name__ == "__main__":
    main()
