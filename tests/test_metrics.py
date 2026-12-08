"""Hand-checked cases for the eot-bench policy rules. Run: python -m pytest tests -q  (or python tests/test_metrics.py)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from evaluator.data import Span, Turn  # noqa: E402
from evaluator.metrics import SpanSet, evaluate, evaluate_policy, first_fire  # noqa: E402
from evaluator.run import query_times  # noqa: E402


def make(hold_durs, eot_dur=4.0, speaker="S01", tid="t1"):
    spans, t = [], 1.0
    for i, d in enumerate(hold_durs):
        spans.append(Span(tid, i, "hold", t, t + d)); t += d + 1.0
    spans.append(Span(tid, len(spans), "eot", t, t + eot_dur))
    return Turn(tid, speaker, Path("x.wav"), spans, ["mid_pause"])


def scores_for(turn, fn):
    """fn(span, rel_time) -> p"""
    return {(turn.turn_id, s.index): {"ts": query_times(s), "p": [fn(s, r) for r in query_times(s)]}
            for s in turn.spans}


def test_query_grid():
    s = Span("t", 0, "hold", 2.0, 2.25)
    assert query_times(s) == [0.0, 0.1, 0.2, 0.25]
    assert query_times(Span("t", 0, "hold", 0, 0.05)) == []
    long = query_times(Span("t", 0, "eot", 0, 10))
    assert long[-1] == 3.5 and len(long) == 36


def test_first_fire_strict():
    f = first_fire([0.0, 0.1, 0.2], [0.2, 0.5, 0.9])
    th = np.round(np.arange(0, 1.01, 0.01), 2)
    assert f[list(th).index(0.5)] == 0.2          # p must be > threshold
    assert f[list(th).index(0.49)] == 0.1
    assert np.isinf(f[-1])                         # threshold 1.0 never fires


def test_oracle_detector():
    turn = make([1.0, 0.6])
    ss = SpanSet.build([turn], scores_for(turn, lambda s, r: 1.0 if s.label == "eot" else 0.0))
    r = evaluate_policy(ss, 0.5, 0.2, 3.5)
    assert r["cutoff_rate"] == 0.0 and abs(r["mean_latency"] - 0.2) < 1e-9
    rep = evaluate(ss, n_boot=0)
    assert abs(rep["metrics"]["lat@5%"] - 0.2) < 1e-9


def test_timeout_and_action_delay():
    turn = make([2.0, 1.0])
    # fires at 0.5 s in every span
    ss = SpanSet.build([turn], scores_for(turn, lambda s, r: 1.0 if r >= 0.5 - 1e-9 else 0.0))
    r = evaluate_policy(ss, 0.5, 0.2, 1.5)
    assert r["cutoff_rate"] == 1.0                 # 2.0 s hold > timeout; 1.0 s hold > fire 0.5
    r = evaluate_policy(ss, 0.5, 1.0, 3.5)
    assert r["cutoff_rate"] == 0.5                 # 1.0 s hold not > max(1.0, 0.5); 2.0 s hold is cut
    assert abs(r["mean_latency"] - 1.0) < 1e-9     # eot fires at max(1.0, 0.5)


def test_never_fires_latency_is_timeout():
    turn = make([0.5])
    ss = SpanSet.build([turn], scores_for(turn, lambda s, r: 0.0))
    r = evaluate_policy(ss, 0.5, 0.2, 2.5)
    assert r["cutoff_rate"] == 0.0 and r["mean_latency"] == 2.5 and r["timeout_rate"] == 1.0


def test_hold_filter():
    turn = make([0.15, 6.0, 1.0])                  # only the 1.0 s hold is kept
    ss = SpanSet.build([turn], None)
    assert list(ss.hold_dur) == [1.0]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
