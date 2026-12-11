/* Leaderboard, FCR-latency curve, breakdown tables and listening quiz.
   Reads leaderboard.json (built by tools/build_site_data.py from the eot-bench fork) and listen.json. */
(function () {
  "use strict";
  const PRIMARY = "validation";
  const NS = "http://www.w3.org/2000/svg";
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

  const KINDS = {
    rule: { label: "규칙", cls: "k-rule" },
    open: { label: "공개 모델", cls: "k-open" },
    stt: { label: "상용 STT", cls: "k-stt" },
    frontier: { label: "Frontier", cls: "k-frontier" },
    finetune: { label: "미세조정", cls: "k-finetune" },
  };
  const MEASURED = { livekit: "LiveKit 공개", ours: "우리", harness: "평가기 계산" };
  const TAGS = [
    ["final_ending", "종결어미"], ["connective_ending", "연결어미"], ["filler", "필러"],
    ["number_spelling", "숫자·철자"], ["other", "기타"],
  ];
  // curve: at most this many models at once (categorical slots 1-6 stay distinguishable)
  const MAX_SERIES = 6;
  const SLOTS = ["--c1", "--c2", "--c3", "--c4", "--c5", "--c6"];
  const DEFAULT_CURVE = [/^vad_baseline/, /^smart_turn/, /^live_kit_turn_detector_adapter/, /^openai_realtime/, /^gemini_live/];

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
  const res = (row, set) => (row.results[set || PRIMARY] || null);
  const metric = (row, set, k) => { const r = res(row, set); return r && r.metrics ? r.metrics[k] : null; };
  const kindBadge = (kind) => { const k = KINDS[kind] || { label: kind, cls: "" }; return el("span", { class: "kind " + k.cls }, k.label); };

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
  let byId = {};

  function rankOrder() {
    return DATA.rows.filter((r) => metric(r, PRIMARY, "lat@5%") != null)
      .sort((a, b) => metric(a, PRIMARY, "lat@5%") - metric(b, PRIMARY, "lat@5%")).map((r) => r.run_id);
  }

  function withCi(value, ci, fmt) {
    const td = el("td", { class: "num" });
    td.appendChild(el("span", { class: "main" }, fmt(value)));
    if (ci && ci[0] != null) {
      const f = fmt === ms ? (v) => Math.round(v * 1000) : (v) => (v * 100).toFixed(1);
      td.appendChild(el("span", { class: "ci" }, `[${f(ci[0])}, ${f(ci[1])}]`));
    }
    return td;
  }

  function renderTable() {
    const tbody = document.querySelector("#lb-table tbody");
    tbody.replaceChildren();
    const [set, k] = sortKey.split(":");
    const val = (r) => (k === "p90" ? (res(r, set) || {}).p90_latency : k === "turn" ? (res(r, set) || {}).turn_cutoff_rate : metric(r, set, k));
    const rows = DATA.rows.slice().sort((a, b) => {
      const va = val(a), vb = val(b);
      if (va == null) return 1;
      if (vb == null) return -1;
      return va - vb || a.name.localeCompare(b.name);
    });
    const rank = rankOrder();
    rows.forEach((row) => {
      const tr = el("tr");
      const rk = rank.indexOf(row.run_id);
      if (rk === 0) tr.className = "top";
      const r = res(row) || {};
      const rankCell = el("td", { class: "num" }, rk >= 0 ? String(rk + 1) : "–");
      // paired bootstrap against the next-ranked model: below 95% -> "차이 불확실"
      const next = rk >= 0 ? rank[rk + 1] : null;
      const p = next && r.p_better ? r.p_better[next] : null;
      if (p != null && p < 0.95) {
        rankCell.appendChild(el("span", { class: "unsure", title: `${byId[next].name}보다 Lat@5%가 짧을 확률 ${(p * 100).toFixed(0)}%` }, "차이 불확실"));
      }
      tr.appendChild(rankCell);
      const name = el("td", { class: "model" }, row.name);
      if (row.note) name.appendChild(el("span", { class: "sub" }, row.note));
      tr.appendChild(name);
      const kt = el("td"); kt.appendChild(kindBadge(row.kind)); tr.appendChild(kt);
      const ci = r.ci95 || {};
      tr.appendChild(withCi(metric(row, PRIMARY, "lat@5%"), ci["lat@5%"], ms));
      tr.appendChild(el("td", { class: "num" }, ms(metric(row, PRIMARY, "lat@2%"))));
      tr.appendChild(el("td", { class: "num" }, ms(metric(row, PRIMARY, "lat@10%"))));
      tr.appendChild(el("td", { class: "num" }, pct(metric(row, PRIMARY, "fcr@300ms"))));
      tr.appendChild(el("td", { class: "num" }, pct(metric(row, PRIMARY, "fcr@600ms"))));
      tr.appendChild(el("td", { class: "num" }, ms(r.p90_latency)));
      tr.appendChild(el("td", { class: "num" }, pct(r.turn_cutoff_rate)));
      const t = res(row, "test");
      tr.appendChild(t ? withCi(metric(row, "test", "lat@5%"), (t.ci95 || {})["lat@5%"], ms) : ((DATA.sets || {}).test
        ? el("td", { class: "num muted", title: "Test는 직접 돌린 모델만 잽니다" }, "–")
        : el("td", { class: "num muted" }, "준비 중")));
      const m = el("td", { class: "measured" }, MEASURED[row.measured_by] || row.measured_by || "–");
      if (row.measured_on) m.appendChild(el("span", { class: "sub" }, row.measured_on));
      tr.appendChild(m);
      tbody.appendChild(tr);
    });
    document.querySelectorAll("#lb-table th.sortable").forEach((th) => {
      th.setAttribute("aria-sort", th.dataset.key === sortKey ? "ascending" : "none");
    });
    const src = DATA.source || {};
    const set0 = (DATA.sets || {})[PRIMARY] || {};
    document.getElementById("lb-foot").textContent =
      `Validation ${set0.n_turns}개 말차례 · 채점 hold ${set0.n_hold_spans}개 · bootstrap ${set0.n_boot}회 · ` +
      `평가기 ${src.branch || ""}@${src.commit || "?"} · 갱신 ${DATA.generated}`;
  }

  document.querySelectorAll("#lb-table th.sortable").forEach((th) => {
    const go = () => { sortKey = th.dataset.key; renderTable(); };
    th.addEventListener("click", go);
    th.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } });
  });

  function simpleTable(target, head, body, opts) {
    const t = el("table", opts && opts.cls ? { class: opts.cls } : null);
    const tr = el("tr");
    head.forEach((h, i) => tr.appendChild(el("th", i ? { class: "num" } : null, h)));
    const thead = el("thead"); thead.appendChild(tr); t.appendChild(thead);
    const tb = el("tbody");
    body.forEach((row) => {
      const r = el("tr");
      row.forEach((c, i) => {
        const td = el("td", i ? { class: "num" } : null);
        if (c instanceof Node) td.appendChild(c); else td.textContent = c;
        r.appendChild(td);
      });
      tb.appendChild(r);
    });
    t.appendChild(tb);
    (typeof target === "string" ? document.getElementById(target) : target).replaceChildren(t);
  }

  // ---------------------------------------------------------------- 0/1 models: behaviour without policy search
  function renderBinary() {
    const rows = DATA.rows.filter((r) => res(r) && res(r).binary);
    if (!rows.length) { document.getElementById("binary-table").textContent = "0/1 모델 결과가 없습니다."; return; }
    const tail = rows[0].results[PRIMARY].binary.eot_tail_median_s;
    simpleTable("binary-table", ["모델", "hold 끊음", "eot 응답 없음", "응답한 eot 평균 지연", "응답한 eot p90 지연"],
      rows.map((r) => { const b = res(r).binary; return [r.name, pct(b.hold_cutoff_rate), pct(b.eot_no_response_rate), ms(b.eot_mean_latency_responded), ms(b.eot_p90_latency_responded)]; }));
    document.getElementById("binary-note").textContent =
      `eot 뒤에 남은 음성 길이의 중앙값은 ${tail != null ? tail.toFixed(2) : "?"}초입니다. 그보다 늦게 응답하는 모델은 "응답 없음"으로 잡히므로, 응답 없음 비율은 늦게 응답한다는 뜻이기도 합니다.`;
  }

  // ---------------------------------------------------------------- breakdowns at the Lat@5% policy
  function renderBreakdowns() {
    const rows = rankOrder().map((id) => byId[id]).filter((r) => res(r).pause_survival);
    if (!rows.length) return;
    const bins = rows[0].results[PRIMARY].pause_survival.filter((b) => b.n > 0);
    simpleTable("pause-table", ["모델"].concat(bins.map((b) => `${b.bin.replace("s", "초")} (n=${b.n})`)),
      rows.map((r) => [r.name].concat(bins.map((bin) => {
        const b = res(r).pause_survival.find((q) => q.bin === bin.bin);
        return b && b.survival != null ? pct(1 - b.survival) : "–";
      }))));
    const tagRows = rows.filter((r) => res(r).by_tag && res(r).by_tag.length);
    if (!tagRows.length) { document.getElementById("tag-table").textContent = "쉼 유형 태그가 없습니다."; return; }
    const ns = Object.fromEntries(tagRows[0].results[PRIMARY].by_tag.map((t) => [t.tag, t.n]));
    const tags = TAGS.filter(([k]) => ns[k]);
    simpleTable("tag-table", ["모델"].concat(tags.map(([k, l]) => `${l} (n=${ns[k]})`)),
      tagRows.map((r) => [r.name].concat(tags.map(([k]) => {
        const t = res(r).by_tag.find((q) => q.tag === k);
        return t ? pct(t.cutoff_rate) : "–";
      }))));
  }

  // ---------------------------------------------------------------- FCR-latency curve
  // pareto points are (mean latency s, FCR); best FCR within a latency budget is a step function.
  function stepAt(pts, x) {
    let best = null;
    for (const [l, c] of pts) if (l <= x + 1e-9 && (best == null || c < best)) best = c;
    return best;
  }
  const slotOf = {};  // run_id -> slot var; a model keeps its color while selected
  function select(id, on) {
    if (on) {
      if (slotOf[id]) return true;
      const used = new Set(Object.values(slotOf));
      const free = SLOTS.find((s) => !used.has(s));
      if (!free) return false;
      slotOf[id] = free;
    } else delete slotOf[id];
    return true;
  }

  function renderChips() {
    const box = document.getElementById("curve-chips");
    box.replaceChildren();
    rankOrder().map((id) => byId[id]).filter((r) => res(r).pareto && res(r).pareto.length).forEach((r) => {
      const on = !!slotOf[r.run_id];
      const b = el("button", { type: "button", class: "chip", "aria-pressed": String(on) });
      const k = el("span", { class: "line-key" });
      k.style.background = on ? css(slotOf[r.run_id]) : "transparent";
      b.append(k, document.createTextNode(r.name));
      b.addEventListener("click", () => {
        if (!select(r.run_id, !on)) {
          document.getElementById("curve-limit").textContent = `한 번에 ${MAX_SERIES}개까지 볼 수 있습니다. 다른 모델을 먼저 끄세요.`;
          return;
        }
        document.getElementById("curve-limit").textContent = "";
        renderChips(); renderCurve();
      });
      box.appendChild(b);
    });
  }

  function renderCurve() {
    const rows = rankOrder().map((id) => byId[id]).filter((r) => slotOf[r.run_id]);
    const narrow = matchMedia("(max-width: 560px)").matches;  // labels are drawn ~2x larger there
    const W = 720, H = narrow ? 420 : 340, m = { l: narrow ? 64 : 44, r: 16, t: 12, b: narrow ? 76 : 36 };
    const X0 = 0.2, X1 = 2.0;
    const x = (v) => m.l + (Math.min(Math.max(v, X0), X1) - X0) / (X1 - X0) * (W - m.l - m.r);
    const Y1 = 0.3;  // the comparison happens below a few percent; higher FCR is clipped (caption says so)
    const y = (v) => m.t + (1 - v / Y1) * (H - m.t - m.b);
    const svg = sv("svg", { viewBox: `0 0 ${W} ${H}` });
    const clip = sv("clipPath", { id: "plot-clip" });
    clip.appendChild(sv("rect", { x: m.l - 2, y: m.t, width: W - m.l - m.r + 4, height: y(0) - m.t + 2 }));
    svg.appendChild(clip);
    const grid = sv("g", { class: "grid" });
    [0, 0.1, 0.2, 0.3].forEach((v) => {
      grid.appendChild(sv("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v) }));
      const t = sv("text", { x: m.l - 6, y: y(v) + 4, "text-anchor": "end" }); t.textContent = Math.round(v * 100) + "%";
      svg.appendChild(t);
    });
    svg.appendChild(grid);
    [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0].forEach((v, i) => {
      const t = sv("text", { x: x(v), y: H - m.b + (narrow ? 32 : 16), "text-anchor": i === 0 ? "start" : i === 9 ? "end" : "middle", class: i % 2 ? "minor" : "" });
      t.textContent = Math.round(v * 1000);
      svg.appendChild(t);
    });
    const xl = sv("text", { x: (m.l + W - m.r) / 2, y: H - 6, "text-anchor": "middle" }); xl.textContent = "평균 응답 지연 (ms)";
    svg.appendChild(xl);
    svg.appendChild(sv("line", { class: "axis-line", x1: m.l, x2: W - m.r, y1: y(0), y2: y(0) }));
    svg.appendChild(sv("line", { class: "ref-line", x1: m.l, x2: W - m.r, y1: y(0.05), y2: y(0.05) }));
    const rl = sv("text", { x: W - m.r, y: y(0.05) - 4, "text-anchor": "end" }); rl.textContent = "끊음 5%";
    svg.appendChild(rl);

    const xs = [];
    for (let v = X0; v <= X1 + 1e-9; v += 0.005) xs.push(+v.toFixed(3));
    const series = rows.map((r) => {
      const pts = res(r).pareto;
      let d = "", prev = null;
      xs.forEach((v) => {
        const c = stepAt(pts, v);
        if (c == null) return;
        if (prev == null) d += `M${x(v)},${y(c)}`;
        else if (c !== prev) d += `L${x(v)},${y(prev)}L${x(v)},${y(c)}`;
        prev = c;
      });
      if (prev != null) d += `L${x(X1)},${y(prev)}`;
      const color = css(slotOf[r.run_id]);
      svg.appendChild(sv("path", { class: "series-line", d, stroke: color, "clip-path": "url(#plot-clip)" }));
      return { row: r, pts, color };
    });
    // mark each curve's Lat@5% point: the first frontier point with FCR <= 5%
    series.forEach((s) => {
      const first = s.pts.find(([, c]) => c <= 0.05);
      if (!first || first[0] > X1) return;
      svg.appendChild(sv("circle", { class: "dot", cx: x(first[0]), cy: y(first[1]), r: 4, fill: s.color }));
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
        if (c == null) { dots[i].setAttribute("visibility", "hidden"); rowsT.push({ color: s.color, value: "도달 못 함", name: s.row.name }); return; }
        dots[i].setAttribute("cx", x(v)); dots[i].setAttribute("cy", y(c)); dots[i].setAttribute("visibility", "visible");
        rowsT.push({ color: s.color, value: pct(c), name: s.row.name });
      });
      rowsT.sort((a, b) => (parseFloat(a.value) || 999) - (parseFloat(b.value) || 999));
      showTip(clientX, clientY, `평균 지연 ≤ ${Math.round(v * 1000)}ms에서 가장 낮은 끊음 비율`, rowsT);
    };
    hit.addEventListener("pointermove", (e) => move(e.clientX, e.clientY));
    hit.addEventListener("pointerleave", () => { hideTip(); cross.setAttribute("visibility", "hidden"); dots.forEach((d) => d.setAttribute("visibility", "hidden")); });
    hit.addEventListener("focus", () => { const b = svg.getBoundingClientRect(); move(b.left + b.width * 0.35, b.top + 20); });
    hit.addEventListener("blur", () => hit.dispatchEvent(new Event("pointerleave")));
    document.getElementById("curve-chart").replaceChildren(svg);

    const budgets = [0.3, 0.5, 0.6, 0.8, 1.0, 1.5];
    const all = rankOrder().map((id) => byId[id]).filter((r) => res(r).pareto && res(r).pareto.length);
    simpleTable("curve-table", ["모델"].concat(budgets.map((b) => `≤${b * 1000}ms`)),
      all.map((r) => [r.name].concat(budgets.map((b) => pct(stepAt(res(r).pareto, b))))));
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
      const bHold = el("button", { type: "button", disabled: "" }, "이어 말한다 (hold)");
      const bEnd = el("button", { type: "button", disabled: "" }, "끝났다 (eot)");
      answers.append(bHold, bEnd);
      const reveal = el("div", { class: "reveal" });
      let done = false;
      audio.addEventListener("timeupdate", () => {
        bar.style.width = Math.min(100, audio.currentTime / it.duration * 100) + "%";
        if (!done && audio.currentTime >= it.stop_at) {
          audio.pause();
          bHold.disabled = false; bEnd.disabled = false;
          play.textContent = "↺ 다시 듣기";
        }
      });
      play.addEventListener("click", () => { if (!done) audio.currentTime = 0; audio.play(); });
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
    byId = Object.fromEntries(d.rows.map((r) => [r.run_id, r]));
    rankOrder().forEach((id) => { if (DEFAULT_CURVE.some((re) => re.test(id))) select(id, true); });
    renderTable(); renderBinary(); renderBreakdowns(); renderChips(); renderCurve();
    rescroll();
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { renderChips(); renderCurve(); });
  }).catch((e) => {
    console.error(e);
    document.querySelector("#lb-table tbody").innerHTML = '<tr><td colspan="12">leaderboard.json을 불러오지 못했습니다. 로컬에서는 <code>python -m http.server --directory site</code>로 여세요.</td></tr>';
  });
  fetch("listen.json", { cache: "no-cache" }).then((r) => r.json()).then((items) => { renderQuiz(items); rescroll(); }).catch(() => {
    document.getElementById("quiz").textContent = "들어 보기 자료(listen.json)가 아직 없습니다.";
  });
})();
