"""Build site/leaderboard.json from eot-bench fork output (proposal v4).

Reads, for each evaluation set, a span-set directory written by the fork
(github.com/gimghoon/eot-bench, branch ko-extras):

    <span_set_dir>/extras/extras.json        headline metrics + CIs, paired comparisons,
                                             p90, turn-level cutoff, pause survival, tags,
                                             0/1-model behaviour  (python -m eot_harness.extras)
    <span_set_dir>/<run>/manifest.json       display name, who measured it, when
    <span_set_dir>/<run>/metrics/tradeoff.parquet   all 5,454 policies -> FCR-latency frontier

    python tools/build_site_data.py \
        --validation ../eot-bench/output/livekit__eot-bench-data__validation__min_silence_100ms/ko \
        [--test <span set dir of the YODAS2 Test: output/gimghoon__ko-eot-bench-test__test__min_silence_100ms/ko>] \
        --out site/leaderboard.json

Needs pandas + pyarrow (the fork's .venv has both).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
from pathlib import Path

import pandas as pd

HEADLINE = {
    "latency_at_2pct_cutoff": "lat@2%",
    "latency_at_5pct_cutoff": "lat@5%",
    "latency_at_10pct_cutoff": "lat@10%",
    "cutoff_at_300ms_latency": "fcr@300ms",
    "cutoff_at_600ms_latency": "fcr@600ms",
}

# kind: rule / open (open weights) / cloud (hosted model, API key) / stt (commercial streaming STT) / frontier (speech-to-speech agent) / finetune
# measured_by: livekit (predictions published in livekit/eot-bench) / ours / harness (computed from the spans)
KNOWN = [
    ("vad_baseline", "rule", "harness"),
    ("live_kit_turn_detector_mini", "open", "livekit"),  # before the cloud v1.1 prefix
    ("live_kit_turn_detector", "cloud", "livekit"),
    ("smart_turn_ko", "finetune", "ours"),  # before "smart_turn": prefixes match in order
    ("smart_turn", "open", "livekit"),
    ("ultra_vad", "open", "livekit"),
    ("vap_", "open", "livekit"),
    ("inworld_sava", "open", "livekit"),
    ("soniox", "stt", "livekit"),
    ("gradium", "stt", "livekit"),
    ("openai_realtime", "frontier", "livekit"),
    ("gemini_live", "frontier", "ours"),
]

NOTES = {  # first matching prefix wins, so longer prefixes go first
    "gemini_live": "서버 VAD의 말 끝 이벤트(ACTIVITY_END) 시각, 0/1",
    "openai_realtime": "semantic VAD의 말 끝 이벤트 시각, 0/1",
    "soniox": "말차례 종료 토큰 시각, 0/1",
    "vad_baseline": "침묵이 d초 이어지면 응답",
    "smart_turn_ko_step690": "미리 정한 규칙(±10ms면 Lat@10% 짧은 쪽)대로 고른 체크포인트. Validation 점수는 낙관적",
    "smart_turn_ko": "공개 기본 파일(step 345, Lat@5% 최솟값). Validation으로 골라 Validation 점수는 낙관적 — Test로 비교",
}


def classify(run_id: str, manifest: dict) -> tuple[str, str]:
    kind = manifest.get("leaderboard_kind")
    measured_by = manifest.get("measured_by")
    for prefix, k, m in KNOWN:
        if run_id.startswith(prefix):
            kind, measured_by = kind or k, measured_by or m
            break
    if kind is None:
        raise SystemExit(f"{run_id}: unknown model kind; set leaderboard_kind in its manifest.json")
    return kind, measured_by or "ours"


def frontier(tradeoff: pd.DataFrame) -> list[list[float]]:
    """Lower envelope of (mean latency, FCR): for each latency, the lowest FCR any policy reaches by then."""
    pts = tradeoff[["mean_latency", "cutoff_rate"]].dropna().sort_values(["mean_latency", "cutoff_rate"])
    out, best = [], float("inf")
    for lat, cr in pts.itertuples(index=False):
        if cr < best - 1e-12:
            best = cr
            out.append([round(float(lat), 4), round(float(cr), 4)])
    return out


def r4(v):
    return None if v is None else round(float(v), 4)


def load_set(span_set_dir: Path) -> tuple[dict, dict]:
    extras_path = span_set_dir / "extras" / "extras.json"
    if not extras_path.exists():
        raise SystemExit(f"missing {extras_path}; run `python -m eot_harness.extras {span_set_dir} --pairs --tags ...` first")
    ex = json.loads(extras_path.read_text())
    pairs5 = ex.get("pairs", {}).get("latency_at_5pct_cutoff", {})
    vad_frontier = None
    rows = {}
    for run_id, m in ex["models"].items():
        manifest_path = span_set_dir / run_id / "manifest.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        if run_id != "vad_baseline":
            t = pd.read_parquet(span_set_dir / run_id / "metrics" / "tradeoff.parquet")
            pareto = frontier(t[t["policy_type"] == "model"])
            if vad_frontier is None:
                vad_frontier = frontier(t[t["policy_type"] == "vad"])
        else:
            pareto = None
        rep = m.get("representative") or {}
        res = {
            "metrics": {short: r4(m["headline"][key]["value"]) for key, short in HEADLINE.items()},
            "ci95": {short: [r4(x) for x in m["headline"][key]["ci95"]] if m["headline"][key].get("ci95") else None
                     for key, short in HEADLINE.items()},
            "policy": rep.get("policy"),
            "p90_latency": r4((rep.get("p90_latency") or {}).get("value")),
            "turn_cutoff_rate": r4((rep.get("turn_cutoff_rate") or {}).get("value")),
            "pause_survival": rep.get("pause_survival"),
            "by_tag": rep.get("by_tag"),
            "binary": m.get("binary_behavior"),
            "pareto": pareto,
            "p_better": {other: round(p, 4) for other, p in pairs5.get(run_id, {}).items()},
        }
        rows[run_id] = {"manifest": manifest, "name": m["display_name"], "result": res}
    if "vad_baseline" in rows:
        rows["vad_baseline"]["result"]["pareto"] = vad_frontier
    info = {
        "span_set": f"{span_set_dir.parent.name}/{span_set_dir.name}",
        "n_turns": ex["n_turns"],
        "n_hold_spans": ex["n_hold_spans"],
        "n_eot_spans": ex["n_eot_spans"],
        "n_boot": ex["n_boot"],
    }
    return info, rows


def git_head(path: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--validation", type=Path, required=True)
    ap.add_argument("--test", type=Path)
    ap.add_argument("--out", type=Path, default=Path("site/leaderboard.json"))
    args = ap.parse_args()

    sets = {"validation": args.validation, "test": args.test}
    loaded = {name: load_set(d) for name, d in sets.items() if d is not None}

    entries: dict[str, dict] = {}
    for set_name, (_, rows) in loaded.items():
        for run_id, r in rows.items():
            e = entries.setdefault(run_id, {"run_id": run_id, "name": r["name"], "results": {}, "manifest": r["manifest"]})
            e["results"][set_name] = r["result"]

    out_rows = []
    for run_id, e in entries.items():
        kind, measured_by = classify(run_id, e["manifest"])
        note = next((v for k, v in NOTES.items() if run_id.startswith(k)), None)
        out_rows.append({
            "run_id": run_id,
            "name": e["name"],
            "kind": kind,
            "measured_by": measured_by,
            "measured_on": e["manifest"].get("measured_on"),
            "note": note,
            "results": e["results"],
        })

    fork = args.validation
    while fork != fork.parent and not (fork / ".git").exists():
        fork = fork.parent
    data = {
        "schema": 2,
        "primary": "validation",
        "generated": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "source": {"repo": "https://github.com/gimghoon/eot-bench", "branch": "ko-extras", "commit": git_head(fork)},
        "sets": {name: info for name, (info, _) in loaded.items()},
        "rows": out_rows,
    }
    args.out.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    md_path = args.out.with_suffix(".md")
    md_path.write_text(markdown_table(data), encoding="utf-8")
    print(f"wrote {args.out} and {md_path}: {len(out_rows)} models, sets={list(loaded)}")


KIND_KO = {"rule": "규칙", "open": "공개 모델", "cloud": "클라우드 모델", "stt": "상용 STT", "frontier": "Frontier", "finetune": "미세조정"}
MEASURED_KO = {"livekit": "LiveKit 공개", "ours": "우리", "harness": "평가기 계산"}


def markdown_table(data: dict) -> str:
    def ms(v):
        return "–" if v is None else f"{round(v * 1000)}"

    def pc(v):
        return "–" if v is None else f"{v * 100:.1f}"

    def v5(r):
        return ((r["results"].get("validation") or {}).get("metrics") or {}).get("lat@5%")

    rows = sorted(data["rows"], key=lambda r: (v5(r) is None, v5(r) or 0))
    has_test = "test" in data["sets"]
    head = ["#", "모델", "종류", "Lat@5% (ms)", "95% CI", "Lat@10% (ms)", "끊음@600ms (%)", "p90 지연 (ms)", "말차례 끊음 (%)"]
    head += ["Test Lat@5% (ms)"] if has_test else []
    head += ["측정"]
    lines = [f"Validation = eot-bench ko {data['sets']['validation']['n_turns']}개 말차례 · "
             f"{data['source']['branch']}@{data['source']['commit']} · {data['generated']}", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for i, r in enumerate(rows, 1):
        v = r["results"]["validation"]
        ci = v["ci95"].get("lat@5%")
        cells = [str(i), r["name"], KIND_KO.get(r["kind"], r["kind"]), ms(v["metrics"]["lat@5%"]),
                 f"{ms(ci[0])}–{ms(ci[1])}" if ci else "–", ms(v["metrics"]["lat@10%"]), pc(v["metrics"]["fcr@600ms"]),
                 ms(v["p90_latency"]), pc(v["turn_cutoff_rate"])]
        if has_test:
            t = r["results"].get("test")
            cells.append(ms(t["metrics"]["lat@5%"]) if t else "–")
        who = MEASURED_KO.get(r["measured_by"], r["measured_by"])
        cells.append(f"{who} {r['measured_on']}" if r.get("measured_on") else who)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
