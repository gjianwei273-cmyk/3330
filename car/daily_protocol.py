"""Short daily prompts and bounded, per-attempt quality retries."""
from collections import deque
import random
import threading

import numpy as np

from car.mains_filter import MainsFilter
from car.quality_gate import FrontalStop
from car.three_target_protocol import Controller, DIRECTIONS, Segment


def build_daily_protocol(seed=2026):
    rng = random.Random(seed)
    result = []
    trial = 0
    for block, rounds, blinks in ((1, 8, 6), (2, 3, 4)):
        # Separate quiet exposures; no gaze-to-rest transition enters these labels.
        for _ in range(3):
            trial += 1
            result.append(Segment('BASELINE', 10., 'REST', block, trial))
        for _ in range(rounds):
            order = list(DIRECTIONS)
            rng.shuffle(order)
            for target in order:
                trial += 1
                result.extend((Segment('CUE', .5, target, block, trial),
                               Segment('GAZE', 3.5, target, block, trial),
                               Segment('REST', 1., 'REST', block, trial)))
        for _ in range(blinks):
            trial += 1
            result.extend((Segment('BLINK_CUE', .75, 'REST', block, trial),
                           Segment('BLINK', 3., 'REST', block, trial)))
    return result


def check_attempt(times, eeg, phase):
    """Signal eligibility only. Prompt compliance remains unverified."""
    times, eeg = np.asarray(times), np.asarray(eeg)
    if eeg.shape != (4, len(times)) or len(times) < 300:
        return 'insufficient fresh samples'
    if not np.isfinite(eeg).all() or not np.isfinite(times).all():
        return 'nonfinite EEG or timestamp'
    if np.any(np.diff(times) <= 0) or np.any(np.diff(times) > .015):
        return 'sample gap or backwards time'
    clean = MainsFilter(200).process(eeg)
    if np.ptp(clean[3]) >= 2000 or np.max(np.abs(eeg-eeg.mean(axis=1, keepdims=True))) >= 15000:
        return 'CH4/contact amplitude too large; check electrodes'
    # BLINK may contaminate occipital channels: it must not become gaze training.
    if phase != 'BLINK':
        if np.any(np.std(clean[:3], axis=1) < .5):
            return 'flat occipital channel'
        if np.any(np.ptp(clean[:3], axis=1) >= 500) or np.any(np.abs(np.diff(clean[:3])) >= 150):
            return 'occipital amplitude or step artifact'
    elif FrontalStop(200,threshold=120.).process(clean[3]) is None:
        return 'no detectable prompted transient; blink once naturally or check CH4'
    return None


class SampleBuffer:
    """Acquisition-owned writes and UI snapshots; keep only the latest 30 s."""
    def __init__(self):
        self.blocks = deque()
        self.lock = threading.Lock()

    def append(self, times, eeg):
        if not len(times):
            return
        with self.lock:
            self.blocks.append((np.asarray(times).copy(), np.asarray(eeg).copy()))
            while self.blocks and times[-1]-self.blocks[0][0][-1] > 30:
                self.blocks.popleft()

    def between(self, start, end):
        with self.lock:
            blocks = list(self.blocks)
        if not blocks:
            return np.empty(0), np.empty((4, 0))
        times = np.concatenate([x[0] for x in blocks])
        eeg = np.concatenate([x[1] for x in blocks], axis=1)
        use = (times >= start) & (times < end)
        return times[use], eeg[:, use]


class DailyController(Controller):
    def __init__(self, protocol, buffer, max_retries=2):
        super().__init__(list(protocol))
        self.buffer = buffer
        self.max_retries = max_retries
        self.attempts = {}
        self.failures = []
        self.failed = False
        self.status = ''

    def repeat(self, reason):
        segment = self.segment
        key = (segment.phase, segment.block, segment.trial)
        count = self.attempts.get(key, 0) + 1
        self.attempts[key] = count
        self.failures.append(dict(phase=segment.phase, trial=segment.trial,
                                  block=segment.block, attempt=count, reason=reason))
        self.invalidate_previous = True
        self.status = f'Retry {count}/{self.max_retries}: {reason}'
        if count > self.max_retries:
            self.failed = self.done = True
            self.revision += 1
            return
        # Re-present this same segment, preserving all other valid attempts.
        self.revision += 1

    def advance(self, now):
        if (not self.started or self.paused or self.done or self.segment_start is None
                or self.revision != self.presented_revision):
            return
        if now-self.segment_start < self.segment.duration:
            return
        if self.segment.phase in ('GAZE', 'BASELINE', 'BLINK'):
            start, end = self.segment_start, now
            times, eeg = self.buffer.between(start, end)
            problem = check_attempt(times, eeg, self.segment.phase)
            if problem is None and (times[0] > start+.15 or times[-1] < end-.25):
                problem = 'EEG does not cover the prompted attempt'
            if problem:
                self.repeat(problem)
                return
            self.status = 'Attempt accepted'
        super().advance(now)
