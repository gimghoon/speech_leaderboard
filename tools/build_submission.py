"""Build the single-file course submission from site/index.html and site/results.html.

    python3 tools/build_submission.py --course ../Speech-Recognition-Challenge-2026

Writes submission/Team_김지훈_202220760.html and copies the viewer clips to
resource/Team_11/. Sections follow the course template order
(Description -> Pipeline -> Baseline & Method -> Dataset -> Evaluation ->
Leaderboard -> References); the participation results are a section of the
same file. CSS, JS and JSON are inlined; audio is referenced as
../resource/Team_11/<file>.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

SITE = Path(__file__).resolve().parents[1] / "site"
TEAM = "Team_11"
OUT_NAME = "Team_김지훈_202220760.html"


def sections(html: str) -> dict[str, str]:
    out = {}
    for m in re.finditer(r'  <section (?:id="([^"]+)" )?class="([^"]*)">.*?\n  </section>\n', html, re.S):
        out[m.group(1) or "hero"] = m.group(0)
    return out


def script_json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--course", type=Path, required=True)
    args = ap.parse_args()

    idx = (SITE / "index.html").read_text(encoding="utf-8")
    res = (SITE / "results.html").read_text(encoding="utf-8")
    S = sections(idx)
    R = sections(res)

    # Split the evaluation section: pipeline figure stays early, metric table moves after Dataset.
    ev = S["evaluation"]
    cut = ev.index('    <div class="table-scroll"')
    pipeline = ev[:cut].replace('id="evaluation"', 'id="pipeline"').replace("<h2>평가</h2>", "<h2>평가 파이프라인</h2>") + "  </section>\n"
    metrics = '  <section id="evaluation" class="wrap">\n    <h2>평가 지표</h2>\n' + ev[cut:]

    # Participation results: prefix ids, fix links back to the leaderboard.
    rhero = R["hero"]
    rhero = re.sub(r'    <p class="eyebrow">.*?</p>\n', '    <p class="eyebrow">리더보드 참가 결과 (Smart Turn KO v4)</p>\n', rhero)
    rhero = rhero.replace('<section class="hero wrap">', '<section id="results" class="wrap results-head">')
    rhero = rhero.replace("<h1>", "<h2>").replace("</h1>", "</h2>")
    rparts = [rhero]
    for k in ["start", "train", "finetune", "types", "data", "next"]:
        part = R[k].replace(f'id="{k}"', f'id="r-{k}"')
        rparts.append(part)
    rblock = "".join(rparts).replace('href="index.html#listen"', 'href="#listen"').replace('href="index.html"', 'href="#top"')

    order = [S["hero"], S["task"], pipeline, S["baselines"], S["data"], metrics, S["leaderboard"], S["listen"], rblock, S["submit"], S["references"]]
    main_html = '<main id="top">\n' + "".join(order) + "</main>\n"

    nav = """    <nav aria-label="섹션">
      <a href="#task">문제 정의</a>
      <a href="#pipeline">파이프라인</a>
      <a href="#baselines">비교 모델</a>
      <a href="#data">데이터</a>
      <a href="#evaluation">평가</a>
      <a href="#leaderboard">리더보드</a>
      <a href="#listen">들어 보기</a>
      <a href="#results">참가 결과</a>
      <a href="#submit">재현</a>
    </nav>"""

    head = idx[: idx.index("<main")]
    head = re.sub(r'    <nav aria-label="섹션">.*?</nav>', nav, head, flags=re.S)
    css = (SITE / "style.css").read_text(encoding="utf-8")
    head = re.sub(r'<link rel="stylesheet" href="style.css[^"]*">', "<style>\n" + css + "\n.results-head { padding-top: 28px; border-top: 2px solid var(--grid); margin-top: 32px; }\n</style>", head)

    viewer = json.loads((SITE / "viewer.json").read_text(encoding="utf-8"))
    clips = []
    for it in viewer:
        name = Path(it["src"]).name
        clips.append(name)
        it["src"] = f"../resource/{TEAM}/{name}"
    data = {
        "leaderboard.json": json.loads((SITE / "leaderboard.json").read_text(encoding="utf-8")),
        "viewer.json": viewer,
        "analysis.json": json.loads((SITE / "analysis.json").read_text(encoding="utf-8")),
    }
    shim = ("<script>\nwindow.__DATA = " + script_json(data) + ";\n"
            "(() => { const f = window.fetch.bind(window); window.fetch = (u, o) => { const k = String(u).split('?')[0];"
            " return k in window.__DATA ? Promise.resolve({ ok: true, json: () => Promise.resolve(window.__DATA[k]) }) : f(u, o); }; })();\n</script>\n")

    foot = idx[idx.index("<footer"): idx.index("<script src=")]
    rscript = res[res.index("<script>\nfetch(\"analysis.json\""): res.index("</body>")]
    body_end = (shim
                + "<script>\n" + (SITE / "demo.js").read_text(encoding="utf-8") + "\n</script>\n"
                + "<script>\n" + (SITE / "app.js").read_text(encoding="utf-8") + "\n</script>\n"
                + rscript + "</body>\n</html>\n")
    html = head + main_html + "\n" + foot + body_end
    for bad in ['href="results.html"', 'href="index.html', 'src="audio/', 'style.css?v', 'src="app.js', 'src="demo.js']:
        assert bad not in html, bad

    out = args.course / "submission" / OUT_NAME
    out.write_text(html, encoding="utf-8")
    rdir = args.course / "resource" / TEAM
    rdir.mkdir(parents=True, exist_ok=True)
    for name in clips:
        shutil.copy2(SITE / "audio" / name, rdir / name)
    print(f"{out} ({len(html.encode()):,} bytes), {len(clips)} clips -> {rdir}")


if __name__ == "__main__":
    main()
