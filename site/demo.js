/* 과제: one turn (hold, then eot) with an illustrative p_eot curve; sliders for the policy and a
   Point/Streaming switch show when the agent would answer. The curves are made up for explanation. */
(function () {
  "use strict";
  const box = document.getElementById("policy-demo");
  if (!box) return;
  const NS = "http://www.w3.org/2000/svg";
  const sv = (tag, attrs) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); return e; };

  // timeline (s): speech 0-2.0, hold 2.0-2.8, speech 2.8-4.5, eot pause from 4.5 (drawn up to the longest timeout)
  const HOLD = { start: 2.0, dur: 0.8, p: [0.05, 0.2, 0.45, 0.55, 0.62, 0.58, 0.5, 0.45, 0.4] };
  const EOT = { start: 4.5, p: [0.05, 0.2, 0.4, 0.6, 0.75, 0.85, 0.9, 0.92, 0.93, 0.94, 0.95] };
  while (EOT.p.length < 36) EOT.p.push(0.96);
  const POINT = 0.2;  // point models are read once, 0.2 s into the pause
  const W = 680, H = 250, X0 = 20, X1 = 660, T_END = 8.0;
  const x = (t) => X0 + t / T_END * (X1 - X0);
  const PY0 = 200, PY1 = 70;            // p = 0 / p = 1
  const y = (p) => PY0 - p * (PY0 - PY1);

  const state = { th: 0.5, ad: 0.2, to: 2.5, mode: "stream" };

  const controls = document.createElement("div");
  controls.className = "demo-controls";
  controls.innerHTML = `
    <div class="seg" role="group" aria-label="판단 방식">
      <button type="button" data-mode="stream" aria-pressed="true">Streaming · 계속 판단</button>
      <button type="button" data-mode="point" aria-pressed="false">Point · 0.2s에 한 번</button>
    </div>
    <label>threshold <input type="range" id="d-th" min="0.05" max="0.95" step="0.05" value="0.5"><output id="d-thv"></output></label>
    <label>action_delay <input type="range" id="d-ad" min="0.2" max="1.0" step="0.1" value="0.2"><output id="d-adv"></output></label>
    <label>timeout <input type="range" id="d-to" min="1.0" max="3.5" step="0.5" value="2.5"><output id="d-tov"></output></label>`;
  const svg = sv("svg", { viewBox: `0 0 ${W} ${H}`, class: "demo-svg", role: "img", "aria-label": "예시 말차례의 p_eot 곡선과 응답 시점" });
  const out = document.createElement("div");
  out.className = "demo-out";
  const cap = document.createElement("p");
  cap.className = "demo-cap";
  cap.textContent = "예시 곡선 (실제 측정값 아님)";
  box.append(controls, svg, out, cap);

  // the effective score at each 0.1 s step: the streaming curve, or the 0.2 s value held flat
  const curve = (seg) => state.mode === "point" ? seg.p.map((v, i) => (i < 2 ? v : seg.p[2])) : seg.p;
  // response time within the pause (s): max(action_delay, first p >= threshold), else timeout
  function fire(seg) {
    const p = curve(seg);
    for (let i = 0; i < p.length; i++) {
      const t = +(i * 0.1).toFixed(1);
      if (state.mode === "point" && t < POINT) continue;
      if (p[i] > state.th + 1e-9) {
        const f = Math.max(state.ad, t);
        return f <= state.to + 1e-9 ? { t: f, by: "score" } : { t: state.to, by: "timeout" };
      }
    }
    return { t: state.to, by: "timeout" };
  }

  function draw() {
    svg.replaceChildren();
    const bar = (t0, t1, cls, label) => {
      svg.appendChild(sv("rect", { x: x(t0), y: 18, width: x(t1) - x(t0), height: 22, rx: 3, class: cls }));
      const tx = sv("text", { x: (x(t0) + x(t1)) / 2, y: 33, "text-anchor": "middle", class: "d-lab" }); tx.textContent = label; svg.appendChild(tx);
    };
    bar(0, 2.0, "d-speech", "말소리");
    bar(2.0, 2.8, "d-hold", "hold");
    bar(2.8, 4.5, "d-speech", "말소리");
    bar(4.5, T_END, "d-eot", "eot");
    [[2.0, 2.8], [4.5, T_END]].forEach(([a, b]) => svg.appendChild(sv("rect", { x: x(a), y: PY1 - 8, width: x(b) - x(a), height: PY0 - PY1 + 8, class: "d-band" })));
    svg.appendChild(sv("line", { x1: X0, x2: X1, y1: PY0, y2: PY0, class: "d-axis" }));
    // threshold
    svg.appendChild(sv("line", { x1: X0, x2: X1, y1: y(state.th), y2: y(state.th), class: "d-th" }));
    const tl = sv("text", { x: X0 + 4, y: y(state.th) - 5, class: "d-thl" }); tl.textContent = "threshold"; svg.appendChild(tl);
    const pl = sv("text", { x: X0 + 4, y: PY1 + 4, class: "d-note" }); pl.textContent = "p_eot"; svg.appendChild(pl);
    // curves: raw streaming curve faint in point mode, effective curve solid
    [HOLD, EOT].forEach((seg) => {
      const pts = (arr) => arr.map((v, i) => `${x(seg.start + i * 0.1).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
      const n = seg === HOLD ? seg.p.length : Math.round(state.to * 10) + 1;
      if (state.mode === "point") svg.appendChild(sv("polyline", { points: pts(seg.p.slice(0, n)), class: "d-curve faint" }));
      svg.appendChild(sv("polyline", { points: pts(curve(seg).slice(0, n)), class: "d-curve" }));
      if (state.mode === "point") svg.appendChild(sv("circle", { cx: x(seg.start + POINT), cy: y(seg.p[2]), r: 4, class: "d-dot" }));
    });
    // action_delay and timeout inside the eot pause
    const mark = (t, label) => {
      svg.appendChild(sv("line", { x1: x(EOT.start + t), x2: x(EOT.start + t), y1: PY1 - 8, y2: PY0, class: "d-mark" }));
      const tx = sv("text", { x: x(EOT.start + t), y: PY0 + 14, "text-anchor": "middle", class: "d-note" }); tx.textContent = label; svg.appendChild(tx);
    };
    mark(state.ad, "action_delay");
    mark(state.to, "timeout");

    const h = fire(HOLD), e = fire(EOT);
    const cut = h.t < HOLD.dur - 1e-9;
    if (cut) {
      svg.appendChild(sv("line", { x1: x(HOLD.start + h.t), x2: x(HOLD.start + h.t), y1: 14, y2: PY0, class: "d-fire bad" }));
      const tx = sv("text", { x: x(HOLD.start + h.t), y: PY0 + 30, "text-anchor": "middle", class: "d-bad" }); tx.textContent = "False cutoff"; svg.appendChild(tx);
    }
    svg.appendChild(sv("line", { x1: x(EOT.start + e.t), x2: x(EOT.start + e.t), y1: 14, y2: PY0, class: "d-fire good" }));
    svg.appendChild(sv("line", { x1: x(EOT.start), x2: x(EOT.start + e.t), y1: PY0 + 24, y2: PY0 + 24, class: "d-lat" }));
    const lt = sv("text", { x: x(EOT.start + e.t) + 6, y: PY0 + 28, class: "d-good" }); lt.textContent = `Latency ${e.t.toFixed(1)}s`; svg.appendChild(lt);

    out.innerHTML = `<div class="${cut ? "bad" : "ok"}"><b>hold (쉼 0.8s)</b> · ${cut ? `${h.t.toFixed(1)}s에 응답 → <b>False cutoff</b>` : "응답 안 함 → 기다림"}</div>` +
      `<div class="ok"><b>eot</b> · ${e.by === "score" ? "p ≥ threshold" : "timeout"} → <b>Latency ${e.t.toFixed(1)}s</b></div>`;
  }

  const th = controls.querySelector("#d-th"), ad = controls.querySelector("#d-ad"), to = controls.querySelector("#d-to");
  const sync = () => {
    state.th = +th.value; state.ad = +ad.value; state.to = +to.value;
    controls.querySelector("#d-thv").textContent = state.th.toFixed(2);
    controls.querySelector("#d-adv").textContent = state.ad.toFixed(1) + "s";
    controls.querySelector("#d-tov").textContent = state.to.toFixed(1) + "s";
    draw();
  };
  [th, ad, to].forEach((i) => i.addEventListener("input", sync));
  controls.querySelectorAll(".seg button").forEach((b) => b.addEventListener("click", () => {
    state.mode = b.dataset.mode;
    controls.querySelectorAll(".seg button").forEach((o) => o.setAttribute("aria-pressed", String(o === b)));
    draw();
  }));
  sync();
})();
