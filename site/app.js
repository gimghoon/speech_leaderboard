/* Leaderboard, FCR-latency curve, breakdown tables and listening scenes.
   Reads leaderboard.json (built by tools/build_site_data.py from the eot-bench fork) and viewer.json (tools/build_model_view.py). */
(function () {
  "use strict";
  const PRIMARY = "validation";
  const NS = "http://www.w3.org/2000/svg";
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

  const KINDS = {
    rule: { label: "Rule", cls: "k-rule" },
    open: { label: "Open model", cls: "k-open" },
    cloud: { label: "Cloud model", cls: "k-stt" },
    stt: { label: "Commercial STT", cls: "k-stt" },
    frontier: { label: "Frontier", cls: "k-frontier" },
    finetune: { label: "Fine-tuned", cls: "k-finetune" },
  };
  const MEASURED = { livekit: "LiveKit", ours: "Ours", harness: "Evaluator" };
  const TAGS = [
    ["final_ending", "Final ending"], ["connective_ending", "Connective ending"], ["filler", "Filler"],
    ["number_spelling", "Number/spelling"], ["other", "Other"],
  ];
  // how the evaluator reads each model: one score 0.2 s into the pause, a score through the pause, or a 0/1 event
  const decision = (id) => /^vad_baseline/.test(id) ? "Rule"
    : /^(inworld_sava|vap_)/.test(id) ? "Streaming"
    : /^(soniox|gradium|openai_realtime|gemini_live)/.test(id) ? "Binary" : "Point";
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
    const val = (r) => metric(r, set, k);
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
      tr.appendChild(el("td", { class: "num" }, rk >= 0 ? String(rk + 1) : "–"));
      const mtd = el("td", { class: "model" }, row.name);
      const sfx = /^smart_turn_ko/.test(row.run_id) ? " †" : /^gemini_live/.test(row.run_id) ? " (default VAD)" : /^openai_realtime/.test(row.run_id) ? " (semantic VAD, auto)" : "";
      if (sfx) mtd.appendChild(el("span", { class: "muted" }, sfx));
      tr.appendChild(mtd);
      const kt = el("td"); kt.appendChild(kindBadge(row.kind)); tr.appendChild(kt);
      tr.appendChild(el("td", { class: "decision" }, decision(row.run_id)));
      const ci = r.ci95 || {};
      tr.appendChild(withCi(metric(row, PRIMARY, "lat@5%"), ci["lat@5%"], ms));
      tr.appendChild(el("td", { class: "num" }, ms(metric(row, PRIMARY, "lat@10%"))));
      tr.appendChild(el("td", { class: "num" }, pct(metric(row, PRIMARY, "fcr@600ms"))));
      const t = res(row, "test");
      tr.appendChild(t ? withCi(metric(row, "test", "lat@5%"), (t.ci95 || {})["lat@5%"], ms) : el("td", { class: "num muted" }, "–"));
      const who = MEASURED[row.measured_by] || row.measured_by || "–";
      tr.appendChild(el("td", { class: "measured" }, t && row.measured_by === "livekit" ? `${who} · Test: Ours` : who));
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
    simpleTable("binary-table", ["Model", "False cutoff", "No response", "Mean latency", "p90 latency"],
      rows.map((r) => { const b = res(r).binary; return [r.name, pct(b.hold_cutoff_rate), pct(b.eot_no_response_rate), ms(b.eot_mean_latency_responded), ms(b.eot_p90_latency_responded)]; }));
  }

  // ---------------------------------------------------------------- breakdowns at the Lat@5% policy
  function renderBreakdowns() {
    const rows = rankOrder().map((id) => byId[id]).filter((r) => res(r).pause_survival);
    if (!rows.length) return;
    const tagRows = rows.filter((r) => res(r).by_tag && res(r).by_tag.length);
    if (!tagRows.length) { document.getElementById("tag-table").textContent = "쉼 유형 태그가 없습니다."; return; }
    const ns = Object.fromEntries(tagRows[0].results[PRIMARY].by_tag.map((t) => [t.tag, t.n]));
    const tags = TAGS.filter(([k]) => ns[k]);
    simpleTable("tag-table", ["Model"].concat(tags.map(([k, l]) => `${l} (n=${ns[k]})`)),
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
    const xl = sv("text", { x: (m.l + W - m.r) / 2, y: H - 6, "text-anchor": "middle" }); xl.textContent = "Mean latency (ms)";
    svg.appendChild(xl);
    svg.appendChild(sv("line", { class: "axis-line", x1: m.l, x2: W - m.r, y1: y(0), y2: y(0) }));
    svg.appendChild(sv("line", { class: "ref-line", x1: m.l, x2: W - m.r, y1: y(0.05), y2: y(0.05) }));
    const rl = sv("text", { x: W - m.r, y: y(0.05) - 4, "text-anchor": "end" }); rl.textContent = "False cutoff 5%";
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
        if (c == null) { dots[i].setAttribute("visibility", "hidden"); rowsT.push({ color: s.color, value: "unreachable", name: s.row.name }); return; }
        dots[i].setAttribute("cx", x(v)); dots[i].setAttribute("cy", y(c)); dots[i].setAttribute("visibility", "visible");
        rowsT.push({ color: s.color, value: pct(c), name: s.row.name });
      });
      rowsT.sort((a, b) => (parseFloat(a.value) || 999) - (parseFloat(b.value) || 999));
      showTip(clientX, clientY, `Mean latency ≤ ${Math.round(v * 1000)}ms: lowest false cutoff`, rowsT);
    };
    hit.addEventListener("pointermove", (e) => move(e.clientX, e.clientY));
    hit.addEventListener("pointerleave", () => { hideTip(); cross.setAttribute("visibility", "hidden"); dots.forEach((d) => d.setAttribute("visibility", "hidden")); });
    hit.addEventListener("focus", () => { const b = svg.getBoundingClientRect(); move(b.left + b.width * 0.35, b.top + 20); });
    hit.addEventListener("blur", () => hit.dispatchEvent(new Event("pointerleave")));
    document.getElementById("curve-chart").replaceChildren(svg);

    const budgets = [0.3, 0.5, 0.6, 0.8, 1.0, 1.5];
    const all = rankOrder().map((id) => byId[id]).filter((r) => res(r).pareto && res(r).pareto.length);
    simpleTable("curve-table", ["Model"].concat(budgets.map((b) => `≤${b * 1000}ms`)),
      all.map((r) => [r.name].concat(budgets.map((b) => pct(stepAt(res(r).pareto, b))))));
  }

  // ---------------------------------------------------------------- listening: scenes with real p_eot per model
  // viewer.json (tools/build_model_view.py): each model's p_eot through the pause and its Lat@5% decision.
  function modelRow(m, it) {
    const W = 680, RH = 54, L = 168, R = 664, top = 8, bot = RH - 14;
    const x = (t) => L + Math.min(t, it.view) / it.view * (R - L);
    const y = (p) => bot - p * (bot - top);
    const g = sv("svg", { viewBox: `0 0 ${W} ${RH}`, class: "mrow" });
    const name = sv("text", { x: 4, y: 24, class: "mname" }); name.textContent = m.label; g.appendChild(name);
    const kind = sv("text", { x: 4, y: 40, class: "mkind" }); kind.textContent = m.decision; g.appendChild(kind);
    g.appendChild(sv("rect", { x: L, y: top, width: R - L, height: bot - top, class: "mband" }));
    const th = m.policy.threshold;
    g.appendChild(sv("line", { x1: L, x2: R, y1: y(th), y2: y(th), class: "mth" }));
    const pts = (arr) => arr.map((v, i) => `${x(m.t0 + i * 0.1).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
    if (m.p.length) {
      if (m.decision === "Point") {
        g.appendChild(sv("polyline", { points: pts(m.p), class: "mcurve faint" }));
        const k = Math.round((0.2 - m.t0) / 0.1);
        const v = m.p[Math.max(0, Math.min(k, m.p.length - 1))];
        g.appendChild(sv("line", { x1: x(0.2), x2: R, y1: y(v), y2: y(v), class: "mcurve" }));
        g.appendChild(sv("circle", { cx: x(0.2), cy: y(v), r: 3.5, class: "mdot" }));
      } else {
        g.appendChild(sv("polyline", { points: pts(m.p), class: "mcurve" }));
      }
    }
    const T = m.policy.timeout;
    if (T <= it.view) g.appendChild(sv("line", { x1: x(T), x2: x(T), y1: top, y2: bot, class: "mto" }));
    let label, cls;
    if (it.answer === "hold") {
      if (m.cut) { label = `False cutoff ${m.resp.toFixed(1)}s`; cls = "bad"; g.appendChild(sv("line", { x1: x(m.resp), x2: x(m.resp), y1: top - 4, y2: bot + 2, class: "mfire bad" })); }
      else { label = "기다림"; cls = "ok"; }
    } else {
      cls = m.detect ? "ok" : "late";
      label = m.detect ? `Latency ${m.resp.toFixed(1)}s` : `timeout ${m.resp.toFixed(1)}s`;
      if (m.resp <= it.view + 1e-9) g.appendChild(sv("line", { x1: x(m.resp), x2: x(m.resp), y1: top - 4, y2: bot + 2, class: "mfire " + cls }));
    }
    const out = sv("text", { x: R, y: RH - 2, "text-anchor": "end", class: "mout " + cls }); out.textContent = label; g.appendChild(out);
    const pol = sv("text", { x: L, y: RH - 2, class: "mpol" });
    pol.textContent = `threshold ${th} · action_delay ${m.policy.action_delay}s · timeout ${T}s`; g.appendChild(pol);
    return g;
  }

  function axisRow(it) {
    const W = 680, L = 168, R = 664;
    const g = sv("svg", { viewBox: `0 0 ${W} 22`, class: "mrow axis" });
    const t = sv("text", { x: 4, y: 15, class: "mkind" }); t.textContent = it.answer === "hold" ? `쉼 ${it.pause}s (hold)` : `쉼 (eot)`; g.appendChild(t);
    g.appendChild(sv("line", { x1: L, x2: R, y1: 18, y2: 18, class: "max" }));
    const step = it.view > 2 ? 0.5 : 0.2;
    for (let v = 0; v <= it.view + 1e-9; v += step) {
      const xx = L + v / it.view * (R - L);
      g.appendChild(sv("line", { x1: xx, x2: xx, y1: 14, y2: 18, class: "max" }));
      const tx = sv("text", { x: xx, y: 11, "text-anchor": v === 0 ? "start" : "middle", class: "mtick" }); tx.textContent = v.toFixed(1) + "s"; g.appendChild(tx);
    }
    return g;
  }

  function renderViewer(items) {
    const box = document.getElementById("scenes");
    box.replaceChildren();
    box.className = "viewer";
    const L = 168, R = 664;
    items.forEach((it, i) => {
      const card = el("div", { class: "q vcard" });
      const head = el("div", { class: "q-head" });
      head.append(el("span", null, `장면 ${i + 1}`), el("span", null, it.source));
      const title = el("div", { class: "vtitle" }, it.why);
      const truth = el("div", { class: "vtruth" });
      truth.append(el("span", { class: "tag " + it.answer }, it.answer === "hold" ? "정답: hold" : "정답: eot"),
        it.answer === "hold" ? ` ${it.pause}초 쉬고 다시 말함` : " 여기서 말차례 끝");
      const text = el("div", { class: "text" }, it.text + (it.video ? ` · YouTube ${it.video}` : ""));
      const audio = el("audio", { preload: "none", src: it.src });
      const row = el("div", { class: "vrow" });
      const play = el("button", { class: "play", type: "button" }, "▶ 듣기");
      const prog = el("div", { class: "progress" }); const bar = el("div"); prog.appendChild(bar);
      row.append(play, prog);
      const models = el("div", { class: "models" });
      models.appendChild(axisRow(it));
      it.models.forEach((m) => models.appendChild(modelRow(m, it)));
      // playhead: a vertical line across every row, at (clip time - pause start)
      const heads = Array.from(models.querySelectorAll("svg.mrow")).map((g) => {
        const vb = g.viewBox.baseVal;
        const ln = sv("line", { x1: L, x2: L, y1: 0, y2: vb.height, class: "mplay", visibility: "hidden" });
        g.appendChild(ln); return ln;
      });
      let raf = 0;
      const tick = () => {
        const t = audio.currentTime;
        bar.style.width = Math.min(100, t / it.duration * 100) + "%";
        const u = t - it.pause_start;
        const show = u >= 0 && u <= it.view;
        const xx = L + Math.max(0, Math.min(u, it.view)) / it.view * (R - L);
        heads.forEach((h) => { h.setAttribute("x1", xx); h.setAttribute("x2", xx); h.setAttribute("visibility", show ? "visible" : "hidden"); });
        if (!audio.paused) raf = requestAnimationFrame(tick);
      };
      audio.addEventListener("play", () => { play.textContent = "❚❚ 멈춤"; cancelAnimationFrame(raf); raf = requestAnimationFrame(tick); });
      audio.addEventListener("pause", () => { play.textContent = "▶ 듣기"; tick(); });
      audio.addEventListener("ended", () => { play.textContent = "↺ 다시 듣기"; });
      play.addEventListener("click", () => {
        if (!audio.paused) { audio.pause(); return; }
        if (audio.ended) audio.currentTime = 0;
        audio.play().catch(() => {});
      });
      card.append(head, title, truth, text, audio, row, models);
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
  if (document.getElementById("lb-table")) fetch("leaderboard.json", { cache: "no-cache" }).then((r) => r.json()).then((d) => {
    DATA = d;
    byId = Object.fromEntries(d.rows.map((r) => [r.run_id, r]));
    rankOrder().forEach((id) => { if (DEFAULT_CURVE.some((re) => re.test(id))) select(id, true); });
    renderTable(); renderBinary(); renderBreakdowns(); renderChips(); renderCurve();
    rescroll();
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { renderChips(); renderCurve(); });
  }).catch((e) => {
    console.error(e);
    document.querySelector("#lb-table tbody").innerHTML = '<tr><td colspan="9">leaderboard.json을 불러오지 못했습니다. 로컬에서는 <code>python -m http.server --directory site</code>로 여세요.</td></tr>';
  });
  if (document.getElementById("scenes")) fetch("viewer.json", { cache: "no-cache" }).then((r) => r.json()).then((items) => { renderViewer(items); rescroll(); }).catch((e) => {
    console.error(e);
    document.getElementById("scenes").textContent = "장면 자료(viewer.json)를 불러오지 못했습니다.";
  });
})();
