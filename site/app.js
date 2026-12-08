/* Leaderboard, charts and listening quiz. Reads leaderboard.json and listen.json. */
(function () {
  "use strict";
  const PRIMARY = "ext_test";
  const NS = "http://www.w3.org/2000/svg";
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  // score-file folder names used in reports' p_better_than_<dir> -> leaderboard row names
  const SCORE_DIRS = { smart_turn: "Smart Turn v3.2 (G1)", vad_silence: "VAD silence rule (R1)", k1: "Smart Turn K1 (K1)" };
  const EXTRA = ["#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"];  // slots 4-8, fixed order

  // Color follows the entity (model), never its rank.
  const colorCache = {};
  function colorOf(row, idx) {
    if (colorCache[row.name]) return colorCache[row.name];
    const g = row.group;
    let c;
    if (g === "R" && !Object.values(colorCache).includes("--s-R")) c = "--s-R";
    else if (g === "G" && !Object.values(colorCache).includes("--s-G")) c = "--s-G";
    else if (g === "K" && !Object.values(colorCache).includes("--s-K")) c = "--s-K";
    else c = EXTRA[Object.keys(colorCache).length % EXTRA.length];
    colorCache[row.name] = c;
    return c;
  }
  const paint = (c) => (c.startsWith("--") ? css(c) : c);

  const ms = (v) => (v == null ? "–" : Math.round(v * 1000) + "ms");
  const pct = (v) => (v == null ? "–" : (v * 100).toFixed(1) + "%");
  const el = (tag, attrs, text) => {
    const e = document.createElement(tag);
    if (attrs) for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    return e;
  };
  const sv = (tag, attrs) => {
    const e = document.createElementNS(NS, tag);
    if (attrs) for (const k in attrs) e.setAttribute(k, attrs[k]);
    return e;
  };

  // ---------------------------------------------------------------- tooltip
  const tip = document.getElementById("tooltip");
  function showTip(x, y, head, rows) {
    tip.replaceChildren();
    tip.appendChild(el("div", { class: "tt-head" }, head));
    for (const r of rows) {
      const row = el("div", { class: "tt-row" });
      const key = el("span", { class: "tt-key" });
      key.style.background = r.color;
      row.append(key, el("span", { class: "tt-val" }, r.value), el("span", { class: "tt-name" }, r.name));
      tip.appendChild(row);
    }
    tip.hidden = false;
    const w = tip.offsetWidth, h = tip.offsetHeight;
    tip.style.left = Math.min(window.innerWidth - w - 8, x + 14) + "px";
    tip.style.top = Math.max(8, y - h - 10) + "px";
  }
  const hideTip = () => { tip.hidden = true; };

  // ---------------------------------------------------------------- leaderboard table
  let DATA = null;
  let sortKey = PRIMARY + ":lat@5%";

  function metric(row, ds, k) {
    const r = row.results[ds];
    return r && r.metrics ? r.metrics[k] : null;
  }

  function renderTable() {
    const tbody = document.querySelector("#lb-table tbody");
    tbody.replaceChildren();
    const [ds, k] = sortKey.split(":");
    const rows = DATA.rows.slice().sort((a, b) => {
      const va = metric(a, ds, k), vb = metric(b, ds, k);
      if (va == null) return 1;
      if (vb == null) return -1;
      return va - vb;
    });
    // rank always by the primary metric
    const rank = DATA.rows.slice().filter((r) => metric(r, PRIMARY, "lat@5%") != null)
      .sort((a, b) => metric(a, PRIMARY, "lat@5%") - metric(b, PRIMARY, "lat@5%")).map((r) => r.name);
    rows.forEach((row) => {
      const tr = el("tr");
      const rk = rank.indexOf(row.name);
      if (rk === 0) tr.className = "top";
      const res = row.results[PRIMARY] || {};
      const rankCell = el("td", { class: "num" }, rk >= 0 ? String(rk + 1) : "–");
      // paired bootstrap against the next-ranked model: below 95% -> "차이 불확실"
      const nextName = rk >= 0 ? rank[rk + 1] : null;
      const pb = res.p_better || {};
      const key = Object.keys(pb).find((k) => SCORE_DIRS[k] === nextName);
      if (key && pb[key]["lat@5%"] != null && pb[key]["lat@5%"] < 0.95) {
        rankCell.appendChild(el("span", { class: "unsure", title: `다음 순위보다 나을 확률 ${(pb[key]["lat@5%"] * 100).toFixed(0)}%` }, "차이 불확실"));
      }
      tr.appendChild(rankCell);
      const name = el("td", { class: "model" });
      const sw = el("span", { class: "swatch" });
      sw.style.background = paint(colorOf(row));
      name.append(sw, document.createTextNode(row.name.replace(/\s*\([RGK]\d*\)\s*$/, "")));
      tr.appendChild(name);
      const g = el("td");
      const m = row.name.match(/\(([RGK]\d*)\)\s*$/);
      if (m) g.appendChild(el("span", { class: "badge g-" + m[1][0] }, m[1]));
      tr.appendChild(g);
      const main = el("td", { class: "num" });
      main.appendChild(el("span", { class: "main" }, ms(metric(row, PRIMARY, "lat@5%"))));
      const ci = res.ci95 && res.ci95["lat@5%"];
      if (ci && ci[0] != null) main.appendChild(el("span", { class: "ci" }, `[${Math.round(ci[0] * 1000)}, ${Math.round(ci[1] * 1000)}]`));
      tr.appendChild(main);
      tr.appendChild(el("td", { class: "num" }, ms(metric(row, PRIMARY, "lat@10%"))));
      tr.appendChild(el("td", { class: "num" }, pct(metric(row, PRIMARY, "fcr@300ms"))));
      tr.appendChild(el("td", { class: "num" }, pct(metric(row, PRIMARY, "fcr@600ms"))));
      const fx = res.fixed;
      tr.appendChild(el("td", { class: "num" }, fx && fx.cutoff_rate != null ? `${ms(fx.mean_latency)} / ${pct(fx.cutoff_rate)}` : "–"));
      tr.appendChild(el("td", { class: "num" }, ms(metric(row, "ext_dev", "lat@5%"))));
      tr.appendChild(el("td", { class: "num" }, ms(metric(row, "synth_diag", "lat@5%"))));
      tr.appendChild(el("td", { class: "num" }, res.rtf != null ? res.rtf.toFixed(2) : "–"));
      tbody.appendChild(tr);
    });
    document.querySelectorAll("#lb-table th.sortable").forEach((th) => {
      th.setAttribute("aria-sort", th.dataset.key === sortKey ? "ascending" : "none");
    });

    // paired comparisons against the silence rule, when reports carry them
    const foot = document.getElementById("lb-foot");
    const notes = [];
    DATA.rows.forEach((row) => {
      const pb = (row.results[PRIMARY] || {}).p_better || {};
      for (const other in pb) {
        const p = pb[other] && pb[other]["lat@5%"];
        if (p != null) notes.push(`${row.name.replace(/\s*\([RGK]\d*\)\s*$/, "")}이(가) ${({ vad_silence: "침묵 규칙", smart_turn: "Smart Turn v3.2" })[other] || other}보다 Lat@5%가 짧을 확률 ${(p * 100).toFixed(1)}%`);
      }
    });
    foot.textContent = (notes.length ? "짝지은 bootstrap (Ext-test): " + notes.join(" · ") + " · " : "")
      + (DATA.generated ? `갱신 ${DATA.generated}` : "");
  }

  document.querySelectorAll("#lb-table th.sortable").forEach((th) => {
    th.addEventListener("click", () => { sortKey = th.dataset.key; renderTable(); });
    th.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); sortKey = th.dataset.key; renderTable(); }
    });
  });

  // ---------------------------------------------------------------- legend
  function legend(id, rows, kind) {
    const box = document.getElementById(id);
    box.replaceChildren();
    if (rows.length < 2) return;
    rows.forEach((r) => {
      const k = el("span", { class: "key" });
      const s = el("span", { class: kind === "line" ? "line-key" : "rect-key" });
      s.style.background = paint(colorOf(r));
      k.append(s, document.createTextNode(r.name));
      box.appendChild(k);
    });
  }

  function simpleTable(id, head, body) {
    const t = el("table");
    const tr = el("tr");
    head.forEach((h, i) => tr.appendChild(el("th", i ? { class: "num" } : null, h)));
    const thead = el("thead"); thead.appendChild(tr); t.appendChild(thead);
    const tb = el("tbody");
    body.forEach((row) => {
      const r = el("tr");
      row.forEach((c, i) => r.appendChild(el("td", i ? { class: "num" } : null, c)));
      tb.appendChild(r);
    });
    t.appendChild(tb);
    document.getElementById(id).replaceChildren(t);
  }

  // ---------------------------------------------------------------- FCR-latency curve
  // pareto points are (mean latency s, FCR); best FCR within a latency budget is a step function.
  function stepAt(pts, x) {
    let best = null;
    for (const [l, c] of pts) if (l <= x + 1e-9 && (best == null || c < best)) best = c;
    return best;
  }

  function renderCurve() {
    const rows = DATA.rows.filter((r) => r.results[PRIMARY] && r.results[PRIMARY].pareto && r.results[PRIMARY].pareto.length);
    legend("curve-legend", rows, "line");
    const W = 480, H = 300, m = { l: 44, r: 14, t: 12, b: 36 };
    const X0 = 0.2, X1 = 2.0;  // seconds
    const x = (v) => m.l + (Math.min(Math.max(v, X0), X1) - X0) / (X1 - X0) * (W - m.l - m.r);
    const y = (v) => m.t + (1 - v) * (H - m.t - m.b);
    const svg = sv("svg", { viewBox: `0 0 ${W} ${H}` });
    const grid = sv("g", { class: "grid" });
    [0, 0.25, 0.5, 0.75, 1].forEach((v) => {
      grid.appendChild(sv("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v) }));
      const t = sv("text", { x: m.l - 6, y: y(v) + 4, "text-anchor": "end" }); t.textContent = Math.round(v * 100) + "%";
      svg.appendChild(t);
    });
    svg.appendChild(grid);
    [0.2, 0.6, 1.0, 1.4, 1.8].forEach((v) => {
      const t = sv("text", { x: x(v), y: H - m.b + 16, "text-anchor": "middle" }); t.textContent = Math.round(v * 1000);
      svg.appendChild(t);
    });
    const xl = sv("text", { x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle" }); xl.textContent = "평균 응답 지연 (ms)";
    svg.appendChild(xl);
    svg.appendChild(sv("line", { class: "axis-line", x1: m.l, x2: W - m.r, y1: y(0), y2: y(0) }));
    // 5% reference
    svg.appendChild(sv("line", { class: "ref-line", x1: m.l, x2: W - m.r, y1: y(0.05), y2: y(0.05) }));
    const rl = sv("text", { x: W - m.r, y: y(0.05) - 4, "text-anchor": "end" }); rl.textContent = "FCR 5%";
    svg.appendChild(rl);

    const series = rows.map((r) => {
      const pts = r.results[PRIMARY].pareto.slice().sort((a, b) => a[0] - b[0]);
      let d = "", prev = null;
      const xs = [];
      for (let v = X0; v <= X1 + 1e-9; v += 0.01) xs.push(+v.toFixed(2));
      xs.forEach((v) => {
        const c = stepAt(pts, v);
        if (c == null) return;
        if (prev == null) d += `M${x(v)},${y(c)}`;
        else d += `L${x(v)},${y(prev)}L${x(v)},${y(c)}`;
        prev = c;
      });
      const color = paint(colorOf(r));
      svg.appendChild(sv("path", { class: "series-line", d, stroke: color }));
      return { row: r, pts, color };
    });
    // direct labels at 300 ms, only where they don't collide
    const placed = [];
    series.forEach((s) => {
      const c = stepAt(s.pts, 0.3);
      if (c == null) return;
      const yy = y(c);
      if (placed.some((p) => Math.abs(p - yy) < 14)) return;
      placed.push(yy);
      const t = sv("text", { class: "direct-label", x: x(0.3) + 6, y: yy - 6 });
      t.textContent = s.row.name.replace(/\s*\([RGK]\d*\)\s*$/, "");
      svg.appendChild(t);
    });

    const cross = sv("line", { class: "crosshair", y1: m.t, y2: y(0), visibility: "hidden" });
    svg.appendChild(cross);
    const dots = series.map((s) => { const c = sv("circle", { class: "dot", r: 4, fill: s.color, visibility: "hidden" }); svg.appendChild(c); return c; });
    const hit = sv("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: y(0) - m.t, fill: "transparent", tabindex: 0 });
    svg.appendChild(hit);
    const move = (clientX, clientY) => {
      const box = svg.getBoundingClientRect();
      const px = (clientX - box.left) / box.width * W;
      const v = Math.round((X0 + (px - m.l) / (W - m.l - m.r) * (X1 - X0)) * 100) / 100;
      if (v < X0 || v > X1) return;
      cross.setAttribute("x1", x(v)); cross.setAttribute("x2", x(v)); cross.setAttribute("visibility", "visible");
      const rowsT = [];
      series.forEach((s, i) => {
        const c = stepAt(s.pts, v);
        if (c == null) { dots[i].setAttribute("visibility", "hidden"); return; }
        dots[i].setAttribute("cx", x(v)); dots[i].setAttribute("cy", y(c)); dots[i].setAttribute("visibility", "visible");
        rowsT.push({ color: s.color, value: pct(c), name: s.row.name });
      });
      showTip(clientX, clientY, `평균 지연 ≤ ${Math.round(v * 1000)}ms일 때 최저 FCR`, rowsT);
    };
    hit.addEventListener("pointermove", (e) => move(e.clientX, e.clientY));
    hit.addEventListener("pointerleave", () => { hideTip(); cross.setAttribute("visibility", "hidden"); dots.forEach((d) => d.setAttribute("visibility", "hidden")); });
    hit.addEventListener("focus", () => { const b = svg.getBoundingClientRect(); move(b.left + b.width * 0.3, b.top + 20); });
    hit.addEventListener("blur", () => hit.dispatchEvent(new Event("pointerleave")));
    document.getElementById("curve-chart").replaceChildren(svg);

    const budgets = [0.3, 0.5, 0.6, 0.8, 1.0, 1.5];
    simpleTable("curve-table", ["모델"].concat(budgets.map((b) => `≤${b * 1000}ms`)),
      series.map((s) => [s.row.name].concat(budgets.map((b) => pct(stepAt(s.pts, b))))));
  }

  // ---------------------------------------------------------------- pause survival (Synth-Diag)
  function renderSurvival() {
    const rows = DATA.rows.filter((r) => r.results.synth_diag && r.results.synth_diag.analysis && r.results.synth_diag.analysis.pause_survival);
    legend("surv-legend", rows, "rect");
    const box = document.getElementById("surv-chart");
    if (!rows.length) { box.textContent = "아직 결과가 없습니다."; return; }
    const bins = rows[0].results.synth_diag.analysis.pause_survival.filter((b) => b.n > 0).map((b) => b.bin);
    const W = 480, H = 300, m = { l: 44, r: 10, t: 12, b: 36 };
    const y = (v) => m.t + (1 - v) * (H - m.t - m.b);
    const svg = sv("svg", { viewBox: `0 0 ${W} ${H}` });
    const grid = sv("g", { class: "grid" });
    [0, 0.25, 0.5, 0.75, 1].forEach((v) => {
      grid.appendChild(sv("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v) }));
      const t = sv("text", { x: m.l - 6, y: y(v) + 4, "text-anchor": "end" }); t.textContent = Math.round(v * 100) + "%";
      svg.appendChild(t);
    });
    svg.appendChild(grid);
    const band = (W - m.l - m.r) / bins.length;
    const bw = Math.min(24, (band * 0.7 - 2 * (rows.length - 1)) / rows.length);
    const groupW = rows.length * bw + (rows.length - 1) * 2;
    bins.forEach((bin, i) => {
      const cx = m.l + band * (i + 0.5);
      const t = sv("text", { x: cx, y: H - m.b + 16, "text-anchor": "middle" }); t.textContent = bin.replace("s", "초");
      svg.appendChild(t);
      rows.forEach((r, j) => {
        const b = r.results.synth_diag.analysis.pause_survival.find((q) => q.bin === bin);
        if (!b || b.survival == null) return;
        const x0 = cx - groupW / 2 + j * (bw + 2);
        const top = y(b.survival), base = y(0), h = Math.max(0, base - top);
        const rr = Math.min(4, h);
        const d = `M${x0},${base}V${top + rr}Q${x0},${top} ${x0 + rr},${top}H${x0 + bw - rr}Q${x0 + bw},${top} ${x0 + bw},${top + rr}V${base}Z`;
        const color = paint(colorOf(r));
        const p = sv("path", { class: "bar", d, fill: color, tabindex: 0 });
        const hitR = sv("rect", { x: x0 - 1, y: m.t, width: bw + 2, height: base - m.t, fill: "transparent" });
        const show = (cx2, cy2) => showTip(cx2, cy2, `멈춤 ${bin.replace("s", "초")} (n=${b.n})`,
          [{ color, value: pct(b.survival), name: r.name }]);
        [p, hitR].forEach((n) => {
          n.addEventListener("pointermove", (e) => show(e.clientX, e.clientY));
          n.addEventListener("pointerleave", hideTip);
        });
        p.addEventListener("focus", () => { const bb = p.getBoundingClientRect(); show(bb.left, bb.top); });
        p.addEventListener("blur", hideTip);
        svg.appendChild(hitR);
        svg.appendChild(p);
      });
    });
    svg.appendChild(sv("line", { class: "axis-line", x1: m.l, x2: W - m.r, y1: y(0), y2: y(0) }));
    const xl = sv("text", { x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle" }); xl.textContent = "넣은 쉼의 길이";
    svg.appendChild(xl);
    box.replaceChildren(svg);
    simpleTable("surv-table", ["모델"].concat(bins), rows.map((r) => [r.name].concat(bins.map((bin) => {
      const b = r.results.synth_diag.analysis.pause_survival.find((q) => q.bin === bin);
      return b ? `${pct(b.survival)} (n=${b.n})` : "–";
    }))));
  }

  // ---------------------------------------------------------------- listening quiz
  function renderQuiz(items) {
    const box = document.getElementById("quiz");
    box.replaceChildren();
    const score = { right: 0, done: 0 };
    const scoreEl = document.getElementById("quiz-score");
    const updateScore = () => {
      scoreEl.textContent = score.done ? `${items.length}문제 중 ${score.done}문제 풀이 · ${score.right}개 정답` : "";
    };
    items.forEach((it, i) => {
      const card = el("div", { class: "q" });
      const head = el("div", { class: "q-head" });
      head.append(el("span", null, `문제 ${i + 1}`), el("span", null, it.source));
      const audio = el("audio", { preload: "none", src: it.src });
      const play = el("button", { class: "play", type: "button" }, "▶ 듣기");
      const prog = el("div", { class: "progress" }); const bar = el("div"); prog.appendChild(bar);
      const answers = el("div", { class: "answers" });
      const bHold = el("button", { type: "button", disabled: "" }, "이어 말한다 (HOLD)");
      const bEnd = el("button", { type: "button", disabled: "" }, "끝났다 (END)");
      answers.append(bHold, bEnd);
      const reveal = el("div", { class: "reveal" });
      let stopAt = it.stop_at, done = false;
      audio.addEventListener("timeupdate", () => {
        bar.style.width = Math.min(100, audio.currentTime / it.duration * 100) + "%";
        if (!done && audio.currentTime >= stopAt) {
          audio.pause();
          bHold.disabled = false; bEnd.disabled = false;
          play.textContent = "↺ 다시 듣기";
        }
      });
      play.addEventListener("click", () => {
        if (!done) audio.currentTime = 0;
        audio.play();
      });
      const answer = (guess) => {
        if (done) return;
        done = true;
        bHold.disabled = true; bEnd.disabled = true;
        const right = guess === it.answer;
        score.done += 1; if (right) score.right += 1; updateScore();
        reveal.replaceChildren();
        reveal.appendChild(el("span", { class: right ? "ok" : "no" }, right ? "정답! " : "아쉽네요. "));
        reveal.appendChild(document.createTextNode(it.answer === "hold"
          ? `이 사람은 ${it.pause_s.toFixed(1)}초 쉬고 다시 말을 이었습니다.` : "여기서 말차례가 끝났습니다."));
        if (it.note) reveal.appendChild(el("div", { class: "text" }, it.note));
        audio.play();
        play.textContent = "↺ 처음부터";
      };
      bHold.addEventListener("click", () => answer("hold"));
      bEnd.addEventListener("click", () => answer("eot"));
      card.append(head, audio, play, prog, answers, reveal);
      box.appendChild(card);
    });
  }

  // content loads after the browser has already jumped to #hash; jump again once it is in place
  function rescroll() {
    if (!location.hash) return;
    const t = document.getElementById(location.hash.slice(1));
    if (t) t.scrollIntoView({ block: "start" });
  }

  // ---------------------------------------------------------------- boot
  fetch("leaderboard.json", { cache: "no-cache" }).then((r) => r.json()).then((d) => {
    DATA = d;
    // fix colors in a stable order (by name), independent of sorting and filtering
    d.rows.slice().sort((a, b) => a.name.localeCompare(b.name)).forEach((r) => colorOf(r));
    renderTable(); renderCurve(); renderSurvival();
    rescroll();
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { renderTable(); renderCurve(); renderSurvival(); });
  }).catch(() => {
    document.querySelector("#lb-table tbody").innerHTML = '<tr><td colspan="11">leaderboard.json을 불러오지 못했습니다. 로컬에서는 <code>python -m http.server --directory site</code>로 여세요.</td></tr>';
  });
  fetch("listen.json", { cache: "no-cache" }).then((r) => r.json()).then((items) => { renderQuiz(items); rescroll(); }).catch(() => {
    document.getElementById("quiz").textContent = "들어 보기 자료(listen.json)가 아직 없습니다.";
  });
})();
