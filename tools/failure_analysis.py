"""v4 step 3: where Smart Turn v3.2 fails on Validation (eot-bench ko), next to LiveKit v1.1.

For every scored silence span (holds of 0.2-5 s, every eot) it collects
  - the pause type of the word before the pause (same rules as the fork's
    scripts/tag_ko_pauses.py, applied to eot spans too),
  - each model's score at the 0.2 s score point,
  - the outcome at each model's own Lat@5% policy (hold cut off? eot latency),
and writes
  - <out>/spans.csv           one row per span, with the words around the pause
  - <out>/summary.json        separability (AUC) and operating-point failures by type
  - stdout                    the same numbers, readable

    <fork>/.venv/bin/python tools/failure_analysis.py --fork ../eot-bench \
        --dataset data/ext_ko/annotations.jsonl --out work/failure_v4
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SPAN_SET = "output/livekit__eot-bench-data__validation__min_silence_100ms/ko"
MODELS = {
    "st": ("smart_turn_audio_adapter__cb4f57229a", "SmartTurn v3.2"),
    "lk": ("live_kit_turn_detector_adapter__turn_detector_v1.1", "LiveKit v1.1"),
}
TAG_ORDER = ["final_ending", "connective_ending", "filler", "number_spelling", "other"]
TAG_KO = {"final_ending": "종결어미", "connective_ending": "연결어미", "filler": "필러",
          "number_spelling": "숫자·철자", "other": "기타"}
DUR_BINS = [(0.2, 0.5), (0.5, 0.7), (0.7, 1.0), (1.0, 5.0)]


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def auc(pos: np.ndarray, neg: np.ndarray) -> float | None:
    if len(pos) == 0 or len(neg) == 0:
        return None
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    return float(roc_auc_score(y, np.r_[pos, neg]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fork", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    fork = args.fork.resolve()
    sys.path.insert(0, str(fork))
    from eot_harness.extras import model_outcomes, select_policy  # noqa: E402

    tagger = load_module(fork / "scripts" / "tag_ko_pauses.py", "tag_ko_pauses")
    span_dir = fork / SPAN_SET
    spans = pd.read_parquet(span_dir / "span_set.parquet")
    rows = tagger.load_rows(args.dataset)
    words_by_id = {str(r.get("id") or r.get("turn_id")): tagger._as_list(r.get("words")) for r in rows}

    # pause type and context for every span (holds and eots)
    def describe(s):
        words = words_by_id[s.id]
        w = tagger.previous_word(words, float(s.start))
        before = [tagger.normalize(x["word"]) for x in words if (float(x["start"]) + float(x["end"])) / 2 < s.start]
        after = [tagger.normalize(x["word"]) for x in words if (float(x["start"]) + float(x["end"])) / 2 >= s.start]
        straddles = any(float(x["start"]) < s.start - 0.051 and float(x["end"]) > s.end + 0.051 for x in words)
        return pd.Series({
            "tag": tagger.tag_word(None if w is None else w["word"]),
            "prev_word": None if w is None else tagger.normalize(w["word"]),
            "before": " ".join(before[-8:]),
            "after": " ".join(after[:6]),
            "n_words_before": len(before),
            "word_straddles_pause": straddles,
        })

    df = pd.concat([spans.reset_index(drop=True), spans.apply(describe, axis=1).reset_index(drop=True)], axis=1)
    scored = (df["label"] == "eot") | ((df["duration"] >= 0.2 - 1e-6) & (df["duration"] <= 5.0 + 1e-6))
    df = df[scored].copy()

    policies = {}
    for key, (run, name) in MODELS.items():
        preds = pd.read_parquet(span_dir / run / "predictions.parquet")
        sp = json.loads((span_dir / run / "manifest.json").read_text()).get("score_point", 0.2)
        at = preds[np.isclose(preds["silence_dur"], sp)][["id", "span_index", "p_eot"]].rename(columns={"p_eot": f"p_{key}"})
        df = df.merge(at, on=["id", "span_index"], how="left")

        mo = model_outcomes(preds, run_id=run, display_name=name, score_point_s=sp)
        i = select_policy(mo, "latency_at_5pct_cutoff")
        policies[key] = mo.policy(i)
        cut = pd.DataFrame({"id": mo.hold_id, "span_index": mo.hold_span_index, f"cut_{key}": mo.cut[i]})
        lat = pd.DataFrame({"id": mo.eot_id, "label": "eot", f"lat_{key}": mo.lat[i]})
        df = df.merge(cut, on=["id", "span_index"], how="left").merge(lat, on=["id", "label"], how="left")
    if df[[f"p_{k}" for k in MODELS]].isna().any().any():
        raise SystemExit("some scored spans have no score at the score point")

    holds, eots = df[df["label"] == "hold"], df[df["label"] == "eot"]
    summary: dict = {"n_holds": len(holds), "n_eots": len(eots), "policies": policies, "models": {}}
    for key, (_, name) in MODELS.items():
        p, th = f"p_{key}", policies[key]["threshold"]
        m = {"name": name, "auc_all": auc(eots[p].to_numpy(), holds[p].to_numpy())}
        # how well the score separates eots from each kind of hold
        m["auc_vs_hold_tag"] = {t: {"n": int((holds.tag == t).sum()), "auc": auc(eots[p].to_numpy(), holds.loc[holds.tag == t, p].to_numpy())}
                                for t in TAG_ORDER}
        # eots the score misses, by the type of their last word
        m["eot_by_tag"] = {t: {"n": int((eots.tag == t).sum()),
                               "median_p": float(eots.loc[eots.tag == t, p].median()) if (eots.tag == t).any() else None,
                               "below_threshold": float((eots.loc[eots.tag == t, p] <= th).mean()) if (eots.tag == t).any() else None,
                               "mean_latency": float(eots.loc[eots.tag == t, f"lat_{key}"].mean()) if (eots.tag == t).any() else None}
                           for t in TAG_ORDER}
        m["hold_by_tag"] = {t: {"n": int((holds.tag == t).sum()),
                                "median_p": float(holds.loc[holds.tag == t, p].median()),
                                "above_threshold": float((holds.loc[holds.tag == t, p] > th).mean()),
                                "cut": int(holds.loc[holds.tag == t, f"cut_{key}"].sum())}
                            for t in TAG_ORDER}
        m["hold_by_duration"] = {f"{a}-{b}s": {"n": int(((holds.duration >= a) & (holds.duration < b)).sum()),
                                              "above_threshold": float((holds.loc[(holds.duration >= a) & (holds.duration < b), p] > th).mean()),
                                              "cut": int(holds.loc[(holds.duration >= a) & (holds.duration < b), f"cut_{key}"].sum())}
                                 for a, b in DUR_BINS}
        m["eot_latency_counts"] = {f"{v:.1f}s": int(c) for v, c in eots[f"lat_{key}"].round(1).value_counts().sort_index().items()}
        summary["models"][key] = m

    # where the two models disagree at their own operating points
    summary["disagree"] = {
        "holds_cut_by_st_only": int((holds.cut_st & ~holds.cut_lk).sum()),
        "holds_cut_by_lk_only": int((~holds.cut_st & holds.cut_lk).sum()),
        "holds_cut_by_both": int((holds.cut_st & holds.cut_lk).sum()),
        "eots_st_slow_lk_fast": int(((eots.lat_st >= 0.95) & (eots.lat_lk <= 0.25)).sum()),
    }

    args.out.mkdir(parents=True, exist_ok=True)
    cols = ["id", "span_index", "label", "duration", "tag", "prev_word", "before", "after", "word_straddles_pause",
            "p_st", "p_lk", "cut_st", "cut_lk", "lat_st", "lat_lk", "start", "end"]
    df[cols].sort_values(["label", "id", "span_index"]).to_csv(args.out / "spans.csv", index=False)
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
