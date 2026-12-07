"""Real-time EEG response scoring and labeled recordings for a single stimulus."""

from bisect import bisect_right
from contextlib import ExitStack
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from uuid import uuid4

import numpy as np
from scipy import signal

if __package__:
    from .ssvep_cca import reference
else:
    from ssvep_cca import reference


FREQUENCIES = tuple(range(5, 46))
IDLE_LEVEL = 205
MODULATION_CENTER = 128
MODULATION = 124
WINDOW = 2.5
UPDATE = .25
SETTLING = 1.
STALE = .5
MIN_TRIALS = 3
MIN_SNR_DB = 3.


@dataclass
class Analysis:
    frequency: int | None
    scores: dict
    snr_db: dict
    channels: tuple
    reason: str
    bins: np.ndarray
    psd: np.ndarray
    harmonics_snr_db: dict = field(default_factory=dict)

    @property
    def candidate_frequency(self):
        if self.frequency is not None:
            return self.frequency
        plausible = [hz for hz in self.scores if self.snr_db[hz] >= MIN_SNR_DB]
        return max(plausible or self.scores, key=self.scores.get, default=None)


class Decoder:
    """FBCCA with phase-independent references and an independent spectral gate."""

    def __init__(self, fs, frequencies=FREQUENCIES, mains=50):
        if fs < 120:
            raise ValueError('EEG sampling rate must be at least 120 Hz')
        self.fs = fs
        self.samples = round(fs * WINDOW)
        self.frequencies = frequencies
        high = min(85, fs * .45)
        self.banks = [
            signal.butter(4, (low, high), 'bandpass', fs=fs, output='sos')
            for low in (3, 14, 22)
        ]
        self.notch = signal.iirnotch(mains, 30, fs) if 0 < mains < fs / 2 else None
        times = np.arange(self.samples) / fs
        self.references = []
        self.harmonics = {}
        for hz in frequencies:
            harmonics = min(3, int(high // hz))
            ref = reference(times, hz, harmonics)
            tones = hz * np.arange(1, harmonics + 1)
            if self.notch:
                keep = np.abs(tones - mains) >= 2
                ref = ref[:, np.repeat(keep, 2)]
                tones = tones[keep]
            self.references.append(np.linalg.qr(ref - ref.mean(axis=0))[0])
            self.harmonics[hz] = tuple(int(tone) for tone in tones)
        self.snr_tones = sorted({tone for tones in self.harmonics.values() for tone in tones})

    def analyze(self, eeg):
        if eeg.shape[1] != self.samples:
            return None
        channels = tuple(i for i, row in enumerate(eeg) if np.isfinite(row).all()
                         and np.std(row) >= .5 and np.max(np.abs(row)) < 15_000
                         and np.ptp(row) < 500 and np.max(np.abs(np.diff(row))) < 150)
        if not channels:
            empty = np.array([])
            return Analysis(None, {}, {}, (), 'No usable EEG channels', empty, empty)

        centered = signal.detrend(eeg[list(channels)], axis=1)
        if self.notch:
            centered = signal.filtfilt(*self.notch, centered, axis=1)
        values = np.zeros(len(self.frequencies))
        for band, (weight, bank) in enumerate(zip((.8819, .4730, .3661), self.banks)):
            filtered = signal.sosfiltfilt(bank, centered, axis=1)
            filtered -= filtered.mean(axis=1, keepdims=True)
            # An SVD basis excludes duplicate channels and other rank deficiencies.
            u, singular, _ = np.linalg.svd(filtered.T, full_matrices=False)
            basis = u[:, singular > max(1e-10, singular[0] * 1e-8)]
            if basis.size:
                for i, ref in enumerate(self.references):
                    projected = basis.T @ ref
                    corr = np.linalg.svd(projected, compute_uv=False)[0]
                    values[i] += weight * min(corr, 1.) ** 2
                    if band == 0:
                        # Favor the measured fundamental when harmonics make two templates agree.
                        fundamental = np.linalg.svd(projected[:, :2], compute_uv=False)[0]
                        values[i] += .35 * min(fundamental, 1.) ** 2
            if band == 0:
                bins, power = signal.welch(filtered, fs=self.fs, nperseg=self.samples,
                                           nfft=2 * self.samples, axis=1)
                psd = power.mean(axis=0)

        tone_snr = {}
        for hz in self.snr_tones:
            distance = np.abs(bins - hz)
            peak = psd[distance <= .41].mean()
            background = psd[(distance >= .8) & (distance <= 1.8)].mean()
            tone_snr[hz] = float(10 * np.log10(max(peak, 1e-15) / max(background, 1e-15)))
        snr = {hz: tone_snr[hz] for hz in self.frequencies}
        scores = {hz: float(score) for hz, score in zip(self.frequencies, values)}
        # Require evidence at the fundamental before comparing FBCCA scores.
        # A response at 40 Hz otherwise also matches the 20 Hz template.
        eligible = sorted((hz for hz in self.frequencies if snr[hz] >= MIN_SNR_DB), key=scores.get, reverse=True)
        candidate = None
        if eligible:
            best, *others = eligible
            next_score = scores[others[0]] if others else 0
            if scores[best] >= .13 and scores[best] - next_score >= .04:
                candidate = best
        harmonic_snr = {hz: {tone: tone_snr[tone] for tone in tones}
                        for hz, tones in self.harmonics.items()}
        return Analysis(candidate, scores, snr, channels,
                        'Response detected' if candidate is not None else 'No clear response',
                        bins, psd, harmonic_snr)


@dataclass
class Trial:
    number: int
    frequency: int
    start: float
    end: float = math.inf
    outcome: str = 'active'
    snr: list = field(default_factory=list)
    harmonic_snr: dict = field(default_factory=dict)

    def accepts(self, first, last):
        return self.start + SETTLING <= first <= last < self.end

    def record_response(self, result):
        if result.channels:
            self.snr.append(result.snr_db[self.frequency])
            for hz, snr in result.harmonics_snr_db[self.frequency].items():
                self.harmonic_snr.setdefault(hz, []).append(snr)


def trial_at(trials, timestamp):
    if not math.isfinite(timestamp):
        return None
    index = bisect_right(trials, timestamp, key=lambda trial: trial.start) - 1
    if index >= 0 and timestamp < trials[index].end:
        return trials[index]
    return None


class Probe:
    def __init__(self, frequencies=FREQUENCIES):
        self.frequencies = tuple(frequencies)
        self.frequency = self.frequencies[0]
        self.trials = []
        self.active = None

    def start(self, now):
        if self.active:
            return False
        self.active = Trial(len(self.trials) + 1, self.frequency, now)
        self.trials.append(self.active)
        return True

    def stop(self, now, outcome):
        if self.active:
            self.active.end = now
            self.active.outcome = outcome
            self.active = None

    def adjust(self, direction, now, limit=FREQUENCIES[-1]):
        index = self.frequencies.index(self.frequency)
        selected = self.frequencies[max(0, min(index + direction, len(self.frequencies) - 1))]
        if self.active and selected > limit:
            return
        if selected != self.frequency:
            was_active = self.active is not None
            self.stop(now, 'complete')
            self.frequency = selected
            if was_active:
                self.start(now)

    def summary(self):
        result = {}
        for hz in self.frequencies:
            scores = [float(np.median(trial.snr)) for trial in self.trials
                      if trial.frequency == hz and trial.outcome == 'complete' and trial.snr]
            result[hz] = {'valid_trials': len(scores),
                          'median_snr_db': float(np.median(scores)) if len(scores) >= MIN_TRIALS else None}
        return result


def stimulus_level(elapsed, frequency):
    return round(MODULATION_CENTER + MODULATION * math.cos(2 * math.pi * frequency * elapsed))


class LiveWindow:
    def __init__(self, fs, channels, samples):
        self.fs, self.samples = fs, samples
        self.times = np.empty(0)
        self.eeg = np.empty((channels, 0))

    def append(self, times, eeg):
        if times.size:
            self.times = np.concatenate((self.times, times))[-self.samples:]
            self.eeg = np.concatenate((self.eeg, eeg), axis=1)[:, -self.samples:]

    def fresh(self, now):
        if self.times.size != self.samples or not np.isfinite(self.times).all():
            return None
        age = now - self.times[-1]
        steps = np.diff(self.times)
        if not -.05 <= age <= STALE or np.any((steps <= 0) | (steps > 1.5 / self.fs)):
            return None
        return self.times, self.eeg


class SyntheticEEG:
    fs = 200
    preferred = 13

    def __init__(self, channels=(1, 2, 3, 4)):
        self.channels = tuple(channels)
        self.next_sample = 0
        self.random = np.random.default_rng(3330)

    def read(self, now, trials):
        end = math.floor(now * self.fs) + 1
        t = np.arange(self.next_sample, end) / self.fs
        self.next_sample = end
        eeg = self.random.normal(0, 3.5, (len(t), len(self.channels))).T
        eeg += 5 * np.sin(2 * np.pi * 50 * t)
        for trial in trials:
            mask = (t >= trial.start + .2) & (t < trial.end)
            phase = 2 * np.pi * trial.frequency * (t[mask] - trial.start - .2)
            gain = 8 if trial.frequency == self.preferred else 2.5
            gains = 1.2 - .2 * np.asarray(self.channels)
            eeg[:, mask] += gains[:, None] * gain * (
                np.sin(phase) + .3 * np.sin(2 * phase))
        return t, np.full(t.size, np.nan), eeg


class Recording:
    def __init__(self, root: Path, metadata, channels):
        timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        self.path = root / f'{timestamp}-{uuid4().hex[:8]}'
        self.path.mkdir(parents=True)
        self.metadata = metadata
        self.channels = channels
        self.files = ExitStack()

    def __enter__(self):
        with ExitStack() as opening:
            def table(name, columns):
                stream = opening.enter_context(self.path.joinpath(name).open('x', newline='', encoding='utf-8'))
                writer = csv.writer(stream)
                writer.writerow(columns)
                return stream, writer

            self.path.joinpath('metadata.json').write_text(
                json.dumps(self.metadata, indent=2), encoding='utf-8')
            self.raw, self.raw_rows = table('samples.csv',
                ('elapsed_s', 'board_epoch_s', 'trial_id', 'label', 'stimulus_hz',
                 *(f'eeg_ch{ch}_uv' for ch in self.channels)))
            self.frames, self.frame_rows = table('frames.csv',
                ('requested_s', 'flip_return_s', 'trial_id', 'stimulus_hz', 'gray_level'))
            self.decoded, self.decode_rows = table('windows.csv',
                ('start_s', 'end_s', 'trial_id', 'stimulus_hz', 'estimated_hz', 'reason',
                 'usable_channels', 'scores_json', 'snr_db_json', 'candidate_hz',
                 'target_harmonics_snr_db_json'))
            self.files = opening.pop_all()
        return self

    def __exit__(self, *error):
        self.files.close()

    def samples(self, times, epochs, eeg, trials):
        for timestamp, epoch, values in zip(times, epochs, eeg.T):
            trial = trial_at(trials, timestamp)
            label = 'unknown' if not np.isfinite(timestamp) else 'rest'
            if trial:
                label = 'stimulus' if trial.accepts(timestamp, timestamp) else 'settling'
            self.raw_rows.writerow((timestamp, epoch if np.isfinite(epoch) else None,
                                    trial.number if trial else None, label,
                                    trial.frequency if trial else None, *values))

    def window(self, trial, first, last, result, decode_channels):
        self.decode_rows.writerow((first, last, trial.number, trial.frequency, result.frequency,
                                  result.reason, ' '.join(str(decode_channels[i]) for i in result.channels),
                                  json.dumps(result.scores), json.dumps(result.snr_db), result.candidate_frequency,
                                  json.dumps(result.harmonics_snr_db.get(trial.frequency, {}))))

    def checkpoint(self, probe):
        for stream in (self.raw, self.frames, self.decoded):
            stream.flush()
        path = self.path / 'summary.json'
        temporary = path.with_suffix('.tmp')
        trials = [{'trial_id': t.number, 'stimulus_hz': t.frequency, 'start_s': t.start,
                   'end_s': t.end if math.isfinite(t.end) else None, 'outcome': t.outcome,
                   'usable_windows': len(t.snr),
                   'median_snr_db': float(np.median(t.snr)) if t.snr else None,
                   'median_harmonics_snr_db': {hz: float(np.median(values))
                                              for hz, values in t.harmonic_snr.items()}} for t in probe.trials]
        temporary.write_text(json.dumps({'trials': trials, 'frequencies': probe.summary()},
                                        indent=2), encoding='utf-8')
        temporary.replace(path)
