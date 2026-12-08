"""The interface every submission implements.

The evaluator calls ``predict`` at every query point inside a silence span
(every 100 ms from the span start). ``audio`` is the causal prefix of the
turn: 16 kHz mono float32 samples from the start of the turn up to time ``t``.
Nothing after ``t`` is ever passed, and the array is read-only.

Return the probability that the user's turn has ended (0..1).
"""
from __future__ import annotations

import numpy as np

SAMPLE_RATE = 16000


class Detector:
    #: shown on the leaderboard
    name: str = "detector"
    #: if set, the evaluator passes only the last N seconds of the prefix (saves time)
    max_audio_sec: float | None = None

    def reset(self) -> None:
        """Called before each new turn. Clear any per-turn cache here."""

    def predict(self, audio: np.ndarray, t: float, silence_dur: float) -> float:
        """audio: causal prefix [0, t) at 16 kHz; t: seconds from turn start;
        silence_dur: seconds since the current silence span started."""
        raise NotImplementedError
