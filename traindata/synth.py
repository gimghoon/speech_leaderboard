"""Signal helpers for building synthetic turns with known HOLD / EOT silences.

All audio is 16 kHz mono float32. Silences are filled with room tone taken
from the source recording (never digital zeros), and every join gets a short
equal-power crossfade so splices do not click.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SR = 16000
FRAME = 0.01          # 10 ms analysis frames
FADE_S = 0.008        # crossfade length at joins


def frame_db(x: np.ndarray, frame_s: float = FRAME) -> np.ndarray:
    hop = int(SR * frame_s)
    n = max(1, len(x) // hop)
    fr = x[: n * hop].reshape(n, hop) if len(x) >= hop else np.pad(x, (0, hop - len(x))).reshape(1, hop)
    return 10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-12)


def noise_floor_db(x: np.ndarray) -> float:
    return float(np.percentile(frame_db(x), 10))


def speech_bounds(x: np.ndarray, margin_db: float = 15.0) -> tuple[float, float] | None:
    """Start of the first and end of the last speech run (>= 80 ms above the noise floor),
    so isolated clicks or breaths at the edges are not counted as speech."""
    db = frame_db(x)
    thr = max(np.percentile(db, 10) + margin_db, -60.0)
    runs = active_runs(db > thr)
    if not runs:
        return None
    return runs[0][0] * FRAME, runs[-1][1] * FRAME


def active_runs(mask: np.ndarray, min_frames: int = 8) -> list[tuple[int, int]]:
    """[start, end) frame runs where mask is True for at least min_frames frames."""
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends) if e - s >= min_frames]


def quietest_point(x: np.ndarray, t_lo: float, t_hi: float, win_s: float = 0.03) -> float:
    """Time (s) of the lowest-energy 30 ms window inside [t_lo, t_hi]."""
    db = frame_db(x)
    k = max(1, int(win_s / FRAME))
    smooth = np.convolve(db, np.ones(k) / k, mode="same")
    lo, hi = max(0, int(t_lo / FRAME)), min(len(smooth), int(np.ceil(t_hi / FRAME)) + 1)
    if hi <= lo:
        return (t_lo + t_hi) / 2
    return (lo + int(np.argmin(smooth[lo:hi]))) * FRAME + FRAME / 2


def room_tone(sources: list[np.ndarray], seconds: float, rng: np.random.Generator) -> np.ndarray:
    """Room tone of the requested length, stitched from the quiet frames of the sources."""
    n = int(round(seconds * SR))
    if n <= 0:
        return np.zeros(0, np.float32)
    hop = int(SR * FRAME)
    quiet = []
    for x in sources:
        db = frame_db(x)
        thr = np.percentile(db, 10) + 3.0
        for i in np.flatnonzero(db <= thr):
            quiet.append(x[i * hop:(i + 1) * hop])
    if len(quiet) >= 30:  # >= 0.3 s of real background
        pool = np.concatenate(quiet)
        # take random 50 ms grains with crossfades to avoid a periodic loop
        grain = int(0.05 * SR)
        out = np.zeros(0, np.float32)
        while len(out) < n + grain:
            s = rng.integers(0, max(1, len(pool) - grain))
            out = crossfade(out, pool[s:s + grain].astype(np.float32), int(0.01 * SR))
        return out[:n].astype(np.float32)
    level = 10 ** (min(noise_floor_db(np.concatenate(sources)), -55.0) / 20)
    w = rng.standard_normal(n + 64)
    pink = np.convolve(w, np.ones(8) / 8, mode="same")[:n]  # gently low-passed noise
    return (pink / (np.std(pink) + 1e-9) * level).astype(np.float32)


def crossfade(a: np.ndarray, b: np.ndarray, n_fade: int | None = None) -> np.ndarray:
    n_fade = int(FADE_S * SR) if n_fade is None else n_fade
    n_fade = min(n_fade, len(a), len(b))
    if n_fade == 0:
        return np.concatenate([a, b])
    t = np.linspace(0, np.pi / 2, n_fade, dtype=np.float32)
    mid = a[-n_fade:] * np.cos(t) + b[:n_fade] * np.sin(t)
    return np.concatenate([a[:-n_fade], mid, b[n_fade:]])


def sample_pause(rng: np.random.Generator, long_share: float = 0.5) -> float:
    """Pause length: half short (0.2-1.0 s), half long thinking pauses (1.0-3.0 s), log-uniform."""
    lo, hi = (1.0, 3.0) if rng.random() < long_share else (0.2, 1.0)
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def click_events(seconds: float, rng: np.random.Generator, level_db: float = -35.0) -> np.ndarray:
    """A few short decaying bursts (keyboard / object noise) for post-EOT noise augmentation."""
    n = int(seconds * SR)
    out = np.zeros(n, np.float32)
    for _ in range(rng.integers(2, 7)):
        start = rng.integers(0, max(1, n - 800))
        L = rng.integers(200, 800)
        burst = rng.standard_normal(L) * np.exp(-np.linspace(0, 6, L))
        out[start:start + L] += (burst * 10 ** ((level_db + rng.uniform(-6, 6)) / 20)).astype(np.float32)
    return out


@dataclass
class TurnBuilder:
    """Accumulates speech pieces and labelled silences into one turn."""
    rng: np.random.Generator
    tone_sources: list[np.ndarray]
    audio: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    spans: list[dict] = field(default_factory=list)

    @property
    def t(self) -> float:
        return len(self.audio) / SR

    def lead(self, seconds: float) -> None:
        self.audio = room_tone(self.tone_sources, seconds, self.rng)

    def speech(self, x: np.ndarray) -> None:
        self.audio = crossfade(self.audio, x.astype(np.float32))

    def silence(self, seconds: float, label: str) -> None:
        start = self.t
        self.audio = crossfade(self.audio, room_tone(self.tone_sources, seconds, self.rng))
        self.spans.append({"start": round(start, 3), "end": round(self.t, 3), "label": label})

    def finish(self, tail_s: float, post_noise: bool = False) -> tuple[np.ndarray, list[dict]]:
        start = self.t
        tail = room_tone(self.tone_sources, tail_s, self.rng)
        if post_noise:
            gap = int(self.rng.uniform(0.6, 1.5) * SR)  # noise starts after the turn has ended
            clicks = click_events(tail_s, self.rng)[: len(tail) - gap]
            tail[gap:gap + len(clicks)] += clicks
        self.audio = crossfade(self.audio, tail)
        self.spans.append({"start": round(start, 3), "end": round(self.t, 3), "label": "eot"})
        return self.audio, self.spans


def augment_level(x: np.ndarray, rng: np.random.Generator, noise_p: float = 1.0) -> np.ndarray:
    """Random gain (-8..+2 dB) and, with probability noise_p, a steady background noise
    at -62..-42 dBFS (studio-clean sources are much quieter than laptop/phone recordings)."""
    y = x * 10 ** (rng.uniform(-8, 2) / 20)
    if rng.random() < noise_p:
        w = rng.standard_normal(len(y) + 64)
        k = int(rng.integers(1, 12))  # 1 = white ... 12 = darker
        n = np.convolve(w, np.ones(k) / k, mode="same")[: len(y)]
        y = y + (n / (np.std(n) + 1e-9) * 10 ** (rng.uniform(-62, -42) / 20)).astype(np.float32)
    peak = np.max(np.abs(y)) if len(y) else 0
    return (y / peak * 0.95 if peak > 0.95 else y).astype(np.float32)
