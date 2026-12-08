"""Policy sweep and metrics, following livekit/eot-bench (eot_harness/metrics.py).

A policy is (threshold, action_delay, timeout). Inside a silence span the
policy fires at max(action_delay, first query time where p > threshold), or at
timeout if that never happens first.

* Hold span (kept if 0.2 s <= duration <= 5.0 s) is *cut off* when
  duration > timeout, or the model fired and duration > max(action_delay, fire).
* EoT span latency = max(action_delay, fire) if that is <= timeout, else timeout.
* cutoff_rate = mean over hold spans; mean_latency = mean over EoT spans.

Headline numbers pick the best grid point under a budget:
Lat@5% / Lat@10% (lowest mean latency with cutoff <= budget) and
FCR@300ms / FCR@600ms (lowest cutoff with mean latency <= budget).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

EPS = 1e-9
THRESHOLDS = np.round(np.arange(0.0, 1.01, 0.01), 2)
ACTION_DELAYS = np.round(np.arange(0.2, 1.01, 0.1), 2)
TIMEOUTS = np.round(np.arange(1.0, 3.51, 0.5), 2)
VAD_DELAYS = np.unique(np.concatenate([np.round(np.arange(0.2, 5.0 + 1e-9, 0.01), 2), [0.3, 0.6]]))
MIN_HOLD, MAX_HOLD = 0.2, 5.0
CUTOFF_BUDGETS = (0.05, 0.10)
LATENCY_BUDGETS = (0.3, 0.6)
PAUSE_BINS = [(0.2, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 5.0 + EPS)]


def _policy_grid():
    th, ad, to = np.meshgrid(THRESHOLDS, ACTION_DELAYS, TIMEOUTS, indexing="ij")
    th, ad, to = th.ravel(), ad.ravel(), to.ravel()
    keep = to + EPS >= ad
    return th[keep], ad[keep], to[keep], np.searchsorted(THRESHOLDS, th[keep])


POL_TH, POL_AD, POL_TO, POL_TH_IDX = _policy_grid()


def first_fire(ts: list[float], p: list[float]) -> np.ndarray:
    """For every threshold, the first query time with p > threshold (inf if none)."""
    if not ts:
        return np.full(len(THRESHOLDS), np.inf)
    running = np.maximum.accumulate(np.asarray(p, dtype=float))
    idx = np.searchsorted(running, THRESHOLDS, side="right")
    ts_arr = np.append(np.asarray(ts, dtype=float), np.inf)
    return ts_arr[idx]


@dataclass
class SpanSet:
    """Everything the sweep needs, one entry per kept span."""
    hold_dur: np.ndarray          # [H]
    hold_fire: np.ndarray         # [len(THRESHOLDS), H]
    hold_group: np.ndarray        # [H] speaker index
    hold_turn: list[str]
    eot_fire: np.ndarray          # [len(THRESHOLDS), E]
    eot_group: np.ndarray         # [E]
    eot_turn: list[str]
    groups: list[str]
    turn_tags: dict[str, list[str]]

    @classmethod
    def build(cls, turns, scores: dict[tuple[str, int], dict] | None):
        """scores maps (turn_id, span_index) -> {"ts": [...], "p": [...]}; None = no model."""
        groups = sorted({t.speaker_id for t in turns})
        gidx = {g: i for i, g in enumerate(groups)}
        hd, hf, hg, ht, ef, eg, et = [], [], [], [], [], [], []
        missing = 0
        for t in turns:
            for s in t.spans:
                if s.label == "hold" and not (MIN_HOLD - EPS <= s.duration <= MAX_HOLD + EPS):
                    continue
                if scores is None:
                    fire = np.full(len(THRESHOLDS), np.inf)
                else:
                    rec = scores.get((t.turn_id, s.index))
                    if rec is None:
                        missing += 1
                        rec = {"ts": [], "p": []}
                    fire = first_fire(rec["ts"], rec["p"])
                if s.label == "hold":
                    hd.append(s.duration); hf.append(fire); hg.append(gidx[t.speaker_id]); ht.append(t.turn_id)
                else:
                    ef.append(fire); eg.append(gidx[t.speaker_id]); et.append(t.turn_id)
        if missing:
            raise ValueError(f"{missing} spans have no scores; rerun evaluator.run on the same annotations")
        n_th = len(THRESHOLDS)
        return cls(np.asarray(hd), np.asarray(hf).T.reshape(n_th, -1), np.asarray(hg, dtype=int), ht,
                   np.asarray(ef).T.reshape(n_th, -1), np.asarray(eg, dtype=int), et, groups,
                   {t.turn_id: t.tags for t in turns})


# ---------------------------------------------------------------- policy sweep
def outcomes(ss: SpanSet, th_idx=POL_TH_IDX, ad=POL_AD, to=POL_TO):
    """Per policy x span: hold cutoff [P,H], EoT latency [P,E], EoT detected [P,E]."""
    ad, to = np.asarray(ad, float)[:, None], np.asarray(to, float)[:, None]
    hf = ss.hold_fire[th_idx]
    dur = ss.hold_dur[None, :]
    cut = (dur > to + EPS) | (np.isfinite(hf) & (dur > np.maximum(ad, hf) + EPS))
    ef = ss.eot_fire[th_idx]
    fire_t = np.maximum(ad, ef)
    detect = np.isfinite(ef) & (fire_t <= to + EPS)
    lat = np.where(detect, fire_t, to)
    return cut, lat, detect


def _select(cr, ml, budget, kind):
    """Index of the best policy under a budget, with eot-bench tie-breaks (or None)."""
    if kind == "latency_at_cutoff":
        feas = np.flatnonzero(cr <= budget + EPS)
        keys = (POL_TO[feas], POL_AD[feas], -POL_TH[feas], cr[feas], ml[feas])
    else:
        feas = np.flatnonzero(ml <= budget + EPS)
        keys = (POL_TO[feas], POL_AD[feas], -POL_TH[feas], ml[feas], cr[feas])
    if feas.size == 0:
        return None
    return int(feas[np.lexsort(keys)[0]])


def _policy_dict(i, cr, ml, tr):
    return {"threshold": float(POL_TH[i]), "action_delay": float(POL_AD[i]), "timeout": float(POL_TO[i]),
            "cutoff_rate": float(cr[i]), "mean_latency": float(ml[i]), "timeout_rate": float(tr[i])}


def headline(cr, ml):
    """Scalar headline metrics from per-policy curves (vectorised over a trailing axis)."""
    out = {}
    for b in CUTOFF_BUDGETS:
        out[f"lat@{int(b*100)}%"] = np.nanmin(np.where(cr <= b + EPS, ml, np.nan), axis=0)
    for b in LATENCY_BUDGETS:
        out[f"fcr@{int(b*1000)}ms"] = np.nanmin(np.where(ml <= b + EPS, cr, np.nan), axis=0)
    return out


def pareto(cr, ml, max_points=60):
    order = np.lexsort((cr, ml))
    pts, best = [], np.inf
    for i in order:
        if cr[i] < best - EPS:
            best = cr[i]
            pts.append((round(float(ml[i]), 4), round(float(cr[i]), 4)))
    if len(pts) > max_points:
        pts = [pts[int(j)] for j in np.linspace(0, len(pts) - 1, max_points)]
    return pts


def bootstrap(ss: SpanSet, cut, lat, n_boot=1000, seed=0):
    """Speaker-level bootstrap of the headline metrics: returns {metric: (lo, hi, infeasible_frac)}."""
    rng = np.random.default_rng(seed)
    G = len(ss.groups)
    W = rng.multinomial(G, np.full(G, 1.0 / G), size=n_boot).T.astype(float)  # [G,B]
    wh, we = W[ss.hold_group], W[ss.eot_group]                                  # [H,B], [E,B]
    res = {}
    # np.errstate also silences spurious matmul overflow warnings from macOS Accelerate builds
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        cr = (cut.astype(float) @ wh) / wh.sum(0)
        ml = (lat @ we) / we.sum(0)
        for k, v in headline(cr, ml).items():
            ok = v[np.isfinite(v)]
            res[k] = (round(float(np.percentile(ok, 2.5)), 4) if ok.size else None,
                      round(float(np.percentile(ok, 97.5)), 4) if ok.size else None,
                      round(float(1 - ok.size / n_boot), 4))
    return res


def evaluate(ss: SpanSet, n_boot=1000, fixed: tuple[float, float, float] | None = None, seed=0) -> dict:
    cut, lat, det = outcomes(ss)
    cr, ml, tr = cut.mean(1), lat.mean(1), 1 - det.mean(1)
    rep = {"n_turns": len(set(ss.eot_turn) | set(ss.hold_turn)), "n_hold_spans": int(len(ss.hold_dur)),
           "n_eot_spans": int(ss.eot_fire.shape[1]), "n_speakers": len(ss.groups), "metrics": {}, "policies": {}}
    for b in CUTOFF_BUDGETS:
        i = _select(cr, ml, b, "latency_at_cutoff")
        key = f"lat@{int(b*100)}%"
        rep["metrics"][key] = None if i is None else float(ml[i])
        rep["policies"][key] = None if i is None else _policy_dict(i, cr, ml, tr)
    for b in LATENCY_BUDGETS:
        i = _select(cr, ml, b, "cutoff_at_latency")
        key = f"fcr@{int(b*1000)}ms"
        rep["metrics"][key] = None if i is None else float(cr[i])
        rep["policies"][key] = None if i is None else _policy_dict(i, cr, ml, tr)
    if n_boot and len(ss.groups) > 1:
        rep["ci95"] = bootstrap(ss, cut, lat, n_boot, seed)
    rep["pareto"] = pareto(cr, ml)

    ref = rep["policies"].get("lat@5%") or rep["policies"].get("lat@10%")
    if ref:
        rep["analysis_policy"] = {k: ref[k] for k in ("threshold", "action_delay", "timeout")}
        rep["analysis"] = analyse(ss, ref["threshold"], ref["action_delay"], ref["timeout"])
    if fixed:
        rep["fixed"] = evaluate_policy(ss, *fixed)
    return rep


def evaluate_policy(ss: SpanSet, threshold, action_delay, timeout) -> dict:
    th_idx = np.array([int(np.argmin(np.abs(THRESHOLDS - threshold)))])
    cut, lat, det = outcomes(ss, th_idx, [action_delay], [timeout])
    return {"threshold": float(threshold), "action_delay": float(action_delay), "timeout": float(timeout),
            "cutoff_rate": float(cut.mean()), "mean_latency": float(lat.mean()),
            "p90_latency": float(np.percentile(lat, 90)) if lat.size else None,
            "timeout_rate": float(1 - det.mean())}


def analyse(ss: SpanSet, threshold, action_delay, timeout) -> dict:
    """Breakdowns at one operating point: turn-level cutoff, pause-length survival, tags."""
    th_idx = np.array([int(np.argmin(np.abs(THRESHOLDS - threshold)))])
    cut, lat, _ = outcomes(ss, th_idx, [action_delay], [timeout])
    cut, lat = cut[0], lat[0]
    turns = sorted(set(ss.eot_turn) | set(ss.hold_turn))
    cut_turns = {t for t, c in zip(ss.hold_turn, cut) if c}
    survival = []
    for lo, hi in PAUSE_BINS:
        m = (ss.hold_dur >= lo) & (ss.hold_dur < hi)
        survival.append({"bin": f"{lo:.1f}-{min(hi, 5.0):.1f}s", "n": int(m.sum()),
                         "survival": None if not m.any() else float(1 - cut[m].mean())})
    tags = sorted({x for v in ss.turn_tags.values() for x in v})
    by_tag = {}
    for tag in tags:
        hm = np.array([tag in ss.turn_tags.get(t, []) for t in ss.hold_turn], dtype=bool)
        em = np.array([tag in ss.turn_tags.get(t, []) for t in ss.eot_turn], dtype=bool)
        by_tag[tag] = {"n_holds": int(hm.sum()), "cutoff_rate": float(cut[hm].mean()) if hm.any() else None,
                       "n_eots": int(em.sum()), "mean_latency": float(lat[em].mean()) if em.any() else None}
    return {"turn_cutoff_rate": len(cut_turns) / len(turns) if turns else None,
            "p90_latency": float(np.percentile(lat, 90)) if lat.size else None,
            "pause_survival": survival, "by_tag": by_tag}


def vad_rule(ss: SpanSet, fixed_delay: float | None = None, n_boot: int = 1000, seed: int = 0) -> dict:
    """Silence-duration rule (eot-bench VAD baseline): fire at delay d in every span.

    fixed_delay: a delay chosen on another split (e.g. Ext-dev), reported as rep["fixed"]."""
    d = VAD_DELAYS[:, None]
    cr = (ss.hold_dur[None, :] > d + EPS).mean(1)
    ml = VAD_DELAYS.astype(float)
    rep = {"metrics": {}, "policies": {}}
    for b in CUTOFF_BUDGETS:
        feas = np.flatnonzero(cr <= b + EPS)
        i = int(feas[np.argmin(ml[feas])]) if feas.size else None
        rep["metrics"][f"lat@{int(b*100)}%"] = None if i is None else float(ml[i])
        rep["policies"][f"lat@{int(b*100)}%"] = None if i is None else {"delay": float(ml[i]), "cutoff_rate": float(cr[i])}
    for b in LATENCY_BUDGETS:
        feas = np.flatnonzero(ml <= b + EPS)
        i = int(feas[np.argmin(cr[feas])]) if feas.size else None
        rep["metrics"][f"fcr@{int(b*1000)}ms"] = None if i is None else float(cr[i])
        rep["policies"][f"fcr@{int(b*1000)}ms"] = None if i is None else {"delay": float(ml[i]), "cutoff_rate": float(cr[i])}
    rep["pareto"] = pareto(cr, ml)
    if n_boot and len(ss.groups) > 1:
        cut = ss.hold_dur[None, :] > d + EPS
        lat = np.broadcast_to(ml[:, None], (len(ml), ss.eot_fire.shape[1]))
        rep["ci95"] = bootstrap(ss, cut, lat, n_boot, seed)
    ref = rep["policies"].get("lat@5%") or rep["policies"].get("lat@10%")
    if ref:  # pause-length survival at the headline delay
        dd = ref["delay"]
        rep["analysis_policy"] = {"delay": dd}
        cut_turns = {t for t, h in zip(ss.hold_turn, ss.hold_dur) if h > dd + EPS}
        n_turns = len(set(ss.eot_turn) | set(ss.hold_turn))
        rep["analysis"] = {"turn_cutoff_rate": len(cut_turns) / n_turns if n_turns else None, "pause_survival": [
            {"bin": f"{lo:.1f}-{min(hi, 5.0):.1f}s", "n": int(((ss.hold_dur >= lo) & (ss.hold_dur < hi)).sum()),
             "survival": None if not ((ss.hold_dur >= lo) & (ss.hold_dur < hi)).any()
             else float((ss.hold_dur[(ss.hold_dur >= lo) & (ss.hold_dur < hi)] <= dd + EPS).mean())}
            for lo, hi in PAUSE_BINS]}
    if fixed_delay is not None:
        rep["fixed"] = {"delay": float(fixed_delay),
                        "cutoff_rate": float((ss.hold_dur > fixed_delay + EPS).mean()) if len(ss.hold_dur) else None,
                        "mean_latency": float(fixed_delay)}
    return rep
