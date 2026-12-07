"""Signal processing and control for the independent hybrid maze.

Arrays are channels x samples unless explicitly passed to canonical_score.
No hardware, pygame, or filesystem side effects on import.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy import signal
if __package__:
    from .ssvep_cca import canonical_score, reference
else:
    from ssvep_cca import canonical_score, reference

FREQUENCIES = (8., 11., 13., 15.)
DIRECTIONS = ('UP', 'DOWN', 'LEFT', 'RIGHT')


@dataclass(frozen=True)
class HybridConfig:
    fs: float = 200.
    window: float = 3.
    step: float = .2
    notch: bool = True
    notch_hz: float = 50.
    notch_q: float = 30.
    high: float = 45.
    lows: tuple = (6., 14., 22.)
    weights: tuple = (1., .42, .25)
    frequencies: tuple = FREQUENCIES
    harmonics: int = 3
    threshold: float = .135
    margin: float = .02
    confirmations: int = 2
    baseline: float = 10.
    warmup: float = 2.
    blink_z: float = 6.
    refractory: float = .25
    double_min: float = .25
    double_max: float = .8
    cooldown: float = 1.
    guard: float = .3
    boost: float = 1.5
    boost_seconds: float = 2.
    stale: float = 1.

    @property
    def samples(self):
        return int(round(self.fs*self.window))

    def validate(self):
        numeric = (self.fs, self.window, self.step, self.high, self.notch_hz,
                   self.notch_q, self.threshold, self.margin, self.baseline,
                   self.warmup, self.blink_z, self.refractory, self.double_min,
                   self.double_max, self.cooldown, self.guard, self.boost,
                   self.boost_seconds, self.stale, *self.lows, *self.weights, *self.frequencies)
        if not np.isfinite(numeric).all():
            raise ValueError('configuration must be finite')
        if not (self.fs > 0 and self.window > 0 and self.step > 0 and self.samples > 60):
            raise ValueError('invalid sampling rate, window, or step')
        if len(self.lows) != 3 or len(self.weights) != 3 or any(w <= 0 for w in self.weights):
            raise ValueError('require three positive filter weights')
        if not all(0 < low < self.high < self.fs/2 for low in self.lows):
            raise ValueError('bandpass must be below Nyquist')
        if self.notch and not (0 < self.notch_hz < self.fs/2 and self.notch_q > 0):
            raise ValueError('notch must be below Nyquist')
        if tuple(self.frequencies) != FREQUENCIES or self.harmonics != 3:
            raise ValueError('this maze uses 8/11/13/15 Hz and three harmonics')
        if (self.threshold < 0 or self.margin < 0 or not isinstance(self.confirmations, int)
                or self.confirmations < 1 or not 0 <= self.warmup < self.baseline
                or self.blink_z <= 0 or self.refractory <= 0
                or not 0 < self.double_min <= self.double_max
                or min(self.cooldown, self.guard) < 0 or self.boost < 1
                or self.boost_seconds <= 0 or self.stale <= 0):
            raise ValueError('invalid detection or control parameters')

    def signature(self):
        """Fields that must match a saved physiological model."""
        keys = ('fs', 'window', 'notch', 'notch_hz', 'notch_q', 'high',
                'lows', 'weights', 'frequencies', 'harmonics')
        values = asdict(self)
        return {key: list(values[key]) if isinstance(values[key], tuple) else values[key] for key in keys}


class FilterBank:
    def __init__(self, config: HybridConfig):
        config.validate()
        self.config = config
        self.banks = tuple(signal.butter(4, [low, config.high], btype='bandpass',
                                        fs=config.fs, output='sos') for low in config.lows)
        self.notch = None
        if config.notch:
            self.notch = signal.tf2sos(*signal.iirnotch(config.notch_hz, config.notch_q, fs=config.fs))

    def prepare(self, eeg: np.ndarray) -> tuple:
        values = np.asarray(eeg, dtype=float)
        if values.ndim != 2 or values.shape[0] != 3 or values.shape[1] <= 60:
            raise ValueError('need exactly three EEG channels and more than 60 samples')
        if not np.isfinite(values).all():
            raise ValueError('samples must be finite')
        values = values - values.mean(axis=1, keepdims=True)
        if self.notch is not None:
            values = signal.sosfiltfilt(self.notch, values, axis=1)
        return tuple(signal.sosfiltfilt(sos, values, axis=1) for sos in self.banks)


class FBCCADecoder:
    def __init__(self, config: HybridConfig):
        self.config = config
        self.bank = FilterBank(config)
        self.refs = tuple(reference(np.arange(config.samples)/config.fs, f, config.harmonics)
                          for f in config.frequencies)

    def scores(self, eeg: np.ndarray) -> np.ndarray:
        if np.asarray(eeg).shape != (3, self.config.samples):
            raise ValueError('EEG shape must match configured window')
        banks = self.bank.prepare(eeg)
        return np.array([sum(w*canonical_score(x.T, ref) for w, x in zip(self.config.weights, banks))
                         for ref in self.refs])


def choose_direction(scores: np.ndarray, config: HybridConfig) -> str:
    scores = np.asarray(scores)
    if scores.shape != (4,) or not np.isfinite(scores).all():
        return 'STOP'
    order = np.argsort(scores)
    best, second = scores[order[-1]], scores[order[-2]]
    if best <= 0 or best < config.threshold or best-second < config.margin:
        return 'STOP'
    return DIRECTIONS[order[-1]]


@dataclass(frozen=True)
class BlinkEvent:
    start: float
    peak: float
    end: float


@dataclass(frozen=True)
class BlinkUpdate:
    events: tuple
    contaminated: bool
    clean_after: float
    baseline_ready: bool


class BlinkDetector:
    """Causal event detector. Baseline and event state survive arbitrary chunking."""
    def __init__(self, config: HybridConfig):
        config.validate()
        self.config = config
        self.sos = signal.butter(4, [.5, 10], btype='bandpass', fs=config.fs, output='sos')
        self.reset()

    def reset(self):
        self.zi = None
        self.origin = None
        self.last_time = None
        self.baseline_values = []
        self.ready = False
        self.center = 0.
        self.scale = 0.
        self.active = None
        self.last_peak = -np.inf
        self.last_polarity = 0
        self.clean_after = -np.inf

    def feed(self, values: np.ndarray, times: np.ndarray) -> BlinkUpdate:
        values, times = np.asarray(values, float), np.asarray(times, float)
        if values.ndim != 1 or times.shape != values.shape or not np.isfinite(values).all() or not np.isfinite(times).all():
            raise ValueError('EOG samples and times must be matching finite vectors')
        if not len(times):
            return BlinkUpdate((), self.active is not None, self.clean_after, self.ready)
        if np.any(np.diff(times) <= 0) or (self.last_time is not None and times[0] <= self.last_time):
            raise ValueError('EOG time must increase')
        if self.origin is None:
            self.origin = times[0]
            self.zi = signal.sosfilt_zi(self.sos)*values[0]
        filtered, self.zi = signal.sosfilt(self.sos, values, zi=self.zi)
        events = []
        for t, value in zip(times, filtered):
            elapsed = t-self.origin
            if elapsed < self.config.baseline:
                if elapsed >= self.config.warmup:
                    self.baseline_values.append(value)
                self.clean_after = t+self.config.guard
                continue
            if not self.ready:
                if not self.baseline_values:
                    continue
                self.center = float(np.median(self.baseline_values))
                self.scale = float(1.4826*np.median(np.abs(np.array(self.baseline_values)-self.center)))
                if self.scale < .05:
                    continue
                self.ready = True
                self.baseline_values.clear()
            z = (value-self.center)/self.scale
            if self.active is None:
                if abs(z) >= self.config.blink_z:
                    self.active = [t, t, abs(z), np.sign(z)]
            if self.active is not None:
                self.clean_after = t+self.config.guard
                start, peak, height, polarity = self.active
                if abs(z) > height and np.sign(z) == polarity:
                    self.active[1:3] = [t, abs(z)]
                # End a lobe on return below a lower threshold or sign reversal.
                if abs(z) < self.config.blink_z*.45 or np.sign(z) != polarity:
                    start, peak, height, polarity = self.active
                    gap = peak-self.last_peak
                    rebound = polarity != self.last_polarity and gap < .45
                    if .025 <= t-start <= .35 and gap >= self.config.refractory and not rebound:
                        events.append(BlinkEvent(float(start), float(peak), float(t)))
                        self.last_peak, self.last_polarity = peak, polarity
                    self.active = None
        self.last_time = float(times[-1])
        return BlinkUpdate(tuple(events), self.active is not None,
                           float(self.clean_after), self.ready)


class DoubleBlinkDetector:
    def __init__(self, config: HybridConfig):
        self.config = config
        self.reset()

    def reset(self):
        self.first = None
        self.last_seen = -np.inf
        self.cool_until = -np.inf

    def feed(self, event: BlinkEvent) -> bool:
        t = event.peak
        if not np.isfinite(t) or t <= self.last_seen:
            return False
        self.last_seen = t
        if t < self.cool_until:
            return False
        if self.first is not None:
            gap = t-self.first
            if self.config.double_min-1e-9 <= gap <= self.config.double_max+1e-9:
                self.first = None
                self.cool_until = t+self.config.cooldown
                return True
        self.first = t
        return False


@dataclass(frozen=True)
class ControlState:
    command: str
    multiplier: float
    reason: str
    updated_at: float


class ControlPolicy:
    def __init__(self, config: HybridConfig):
        self.config = config
        self.reset(0.)

    def reset(self, now: float):
        self.state = ControlState('STOP', 1., 'waiting', now)
        self.candidate = 'STOP'
        self.count = 0
        self.before_blink = None
        self.polluted = False
        self.pending = None
        self.boost_until = -np.inf
        self.boost_direction = None

    def handle_blinks(self, events, detector, now):
        """Replay contamination even if an entire blink arrived in one batch."""
        if not events:
            return
        trigger = False
        latest_peak = -np.inf
        for event in events:
            if detector.feed(event):
                trigger = True
                latest_peak = event.peak
        trigger = trigger and now-latest_peak <= self.config.window+2
        self.update(now, 'STOP', False, True, trigger)
        if trigger and self.pending is not None:
            self.pending = (self.pending[0], latest_peak+self.config.window+2)

    def tick(self, now):
        """Expire speed and stale movement on every frame, without confirming."""
        if now-self.state.updated_at > self.config.stale:
            self.reset(now)
        elif now >= self.boost_until and self.state.multiplier > 1:
            self.state = ControlState(self.state.command, 1., 'moving', self.state.updated_at)
        return self.state

    def update(self, now, candidate, valid, polluted, double_blink):
        if not np.isfinite(now) or now < self.state.updated_at:
            self.reset(self.state.updated_at)
            return self.state
        if polluted and not self.polluted:
            self.before_blink = self.state.command if self.state.command != 'STOP' else None
        self.polluted = polluted
        if double_blink and self.boost_until <= now:
            direction = self.before_blink if polluted else self.state.command
            if direction in DIRECTIONS:
                self.pending = (direction, now+self.config.window+2)
        if self.pending is not None and now > self.pending[1]:
            self.pending = None
        if polluted or not valid or candidate not in DIRECTIONS:
            self.count, self.candidate = 0, 'STOP'
            self.boost_until, self.boost_direction = -np.inf, None
            if not polluted:
                self.pending = None
                self.before_blink = None
            self.state = ControlState('STOP', 1., 'blink recovery' if polluted else 'unreliable', now)
            return self.state
        if candidate != self.candidate:
            self.candidate, self.count = candidate, 1
        else:
            self.count += 1
        if candidate != self.boost_direction:
            self.boost_until = -np.inf
        if self.count < self.config.confirmations:
            self.state = ControlState('STOP', 1., 'confirming', now)
            return self.state
        if self.pending is not None:
            if candidate == self.pending[0]:
                self.boost_direction = candidate
                self.boost_until = now+self.config.boost_seconds
            self.pending = None
        self.before_blink = None
        multiplier = self.config.boost if now < self.boost_until else 1.
        self.state = ControlState(candidate, multiplier, 'boost' if multiplier > 1 else 'moving', now)
        return self.state
