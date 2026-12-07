"""Prompt schedules, observed exposures and lossless three-target archives.

Labels describe requested/intended gaze, never measured eye position.
"""
from bisect import bisect_right
from collections import Counter
import csv
from dataclasses import asdict, dataclass
from datetime import datetime
import json
import math
from pathlib import Path
import random
from uuid import uuid4

import numpy as np


DIRECTIONS = ('UP', 'LEFT', 'RIGHT')
FREQUENCIES = {'UP': 7., 'LEFT': 8., 'RIGHT': 9.}
SETTLING = .75


@dataclass(frozen=True)
class Segment:
    phase: str
    duration: float
    target: str = 'UNKNOWN'
    block: int = 0
    trial: int = 0


def build_protocol(seed=2026, rounds=5, blocks=3):
    if not isinstance(rounds, int) or not isinstance(blocks, int) or min(rounds, blocks) < 1:
        raise ValueError('rounds and blocks must be positive integers')
    rng = random.Random(seed)
    protocol = [Segment('BASELINE', 15., 'REST')]
    trial = 0
    for block in range(1, blocks + 1):
        for _ in range(rounds):
            order = list(DIRECTIONS)
            rng.shuffle(order)
            for direction in order:
                trial += 1
                protocol.extend((Segment('CUE', .75, direction, block, trial),
                                 Segment('GAZE', 4., direction, block, trial),
                                 Segment('REST', 1.5, 'REST', block, trial)))
        if block != blocks:
            protocol.append(Segment('BREAK', 20.))
    protocol.append(Segment('BREAK', 10.))
    # Euler circuit on the directed three-target graph, two copies of each edge.
    edges = {a: [b for b in DIRECTIONS if b != a] * 2 for a in DIRECTIONS}
    for values in edges.values():
        rng.shuffle(values)
    stack, route = [rng.choice(DIRECTIONS)], []
    while stack:
        a = stack[-1]
        if edges[a]:
            stack.append(edges[a].pop())
        else:
            route.append(stack.pop())
    for target in reversed(route):
        trial += 1
        protocol.append(Segment('SWITCH', 4., target, blocks + 1, trial))
    protocol.append(Segment('REST', 15., 'REST'))
    return protocol


def manual_label(keys):
    labels = {'1': 'LEFT', '2': 'UP', '3': 'RIGHT', '0': 'REST'}
    held = set(keys) & labels.keys()
    return labels[next(iter(held))] if len(held) == 1 else 'UNKNOWN'


@dataclass
class Exposure:
    start: float
    segment: Segment
    end: float | None = None
    valid: bool = True


class Timeline:
    def __init__(self):
        self.exposures = []
        self.starts = []
        self.manual_events = []

    def enter(self, segment, now, invalidate_previous=False):
        if not math.isfinite(now) or (self.starts and now < self.starts[-1]):
            raise ValueError('exposure times must be finite and ordered')
        if self.exposures:
            previous = self.exposures[-1]
            previous.end = now
            if invalidate_previous:
                previous.valid = False
        self.starts.append(now)
        self.exposures.append(Exposure(now, segment))

    def annotate(self, now, label):
        if not self.manual_events or self.manual_events[-1][1] != label:
            self.manual_events.append((now, label))

    def finish(self, now, interrupted=False):
        if self.exposures:
            self.exposures[-1].end = now
            if interrupted:
                self.exposures[-1].valid = False

    def label(self, now):
        unknown = dict(label='UNKNOWN', prompt_label='UNKNOWN', manual_label='UNKNOWN',
                       stable=False, valid=False, phase='UNKNOWN', block=0, trial=0, exposure=-1)
        if not math.isfinite(now):
            return unknown
        i = bisect_right(self.starts, now) - 1
        if i < 0:
            return unknown
        exposure = self.exposures[i]
        if exposure.end is not None and now >= exposure.end:
            return unknown
        segment = exposure.segment
        target = segment.target if segment.phase in ('GAZE', 'SWITCH', 'BASELINE', 'REST', 'MANUAL') else 'UNKNOWN'
        j = bisect_right(self.manual_events, (now, chr(0x10ffff))) - 1
        manual = self.manual_events[j][1] if j >= 0 else 'UNKNOWN'
        valid = exposure.valid and target != 'UNKNOWN'
        return dict(label=target, prompt_label=target if segment.phase != 'MANUAL' else 'UNKNOWN',
                    manual_label=manual, stable=valid and now - exposure.start >= SETTLING,
                    valid=valid, phase=segment.phase, block=segment.block,
                    trial=segment.trial, exposure=i)


class Controller:
    """Advance at observed flip boundaries; pause repeats the interrupted segment."""
    def __init__(self, protocol, manual=False):
        self.protocol = protocol
        self.manual = manual
        self.timeline = Timeline()
        self.index = 0
        self.started = self.paused = self.done = False
        self.segment_start = None
        self.session_start = None
        self.current_label = 'UNKNOWN'
        self.revision = 0
        self.presented_revision = -1
        self.invalidate_previous = False
        self.last_flip = None
        self.presented_index = 0

    @property
    def segment(self):
        if self.done:
            return Segment('DONE', 0.)
        if not self.started:
            return Segment('WAIT', 0.)
        if self.paused:
            return Segment('PAUSE', 0.)
        return (Segment('MANUAL', self.protocol[0].duration, self.current_label)
                if self.manual else self.protocol[self.index])

    def start(self):
        if not self.started:
            self.started = True
            self.revision += 1

    def pause(self):
        if self.started and not self.paused and not self.done:
            self.paused = True
            self.invalidate_previous = True
            self.revision += 1

    def resume(self):
        if self.paused:
            self.paused = False
            self.current_label = 'UNKNOWN'
            self.revision += 1

    def set_manual(self, label):
        if self.manual and label != self.current_label:
            self.current_label = label
            self.revision += 1

    def advance(self, now):
        if (not self.started or self.paused or self.done or self.segment_start is None
                or self.revision != self.presented_revision or self.manual):
            return
        if now - self.segment_start >= self.segment.duration:
            self.index += 1
            self.done = self.index == len(self.protocol)
            self.revision += 1

    def remaining(self, now):
        start = self.session_start if self.manual else self.segment_start
        duration = self.protocol[0].duration if self.manual else self.segment.duration
        return max(0., duration-(now-start)) if start is not None else duration

    def present(self, now):
        if self.revision != self.presented_revision:
            self.timeline.enter(self.segment, now, self.invalidate_previous)
            self.invalidate_previous = False
            self.segment_start = now
            if self.started and self.session_start is None:
                self.session_start = now
            self.presented_revision = self.revision
            self.presented_index = self.index
            return True
        return False

    def observe_flip(self, now):
        previous = self.last_flip
        self.last_flip = now
        active = (self.timeline.exposures and self.timeline.exposures[-1].segment.phase
                  not in ('WAIT', 'PAUSE', 'BREAK', 'DONE'))
        if previous is not None and now-previous > .1 and active and not self.paused:
            # A new segment may have been queued before a blocked flip returned.
            # Repeat the actually held segment, not an unseen next segment.
            self.index = self.presented_index
            self.done = False
            self.pause()
            return True
        return False


class PacketClock:
    """Nominal-rate sample estimate disciplined by host packet receipts.

    Repeated Ganglion receipt timestamps are retained. Gaps restart the estimate,
    never delete preceding samples or claim an exact lost-packet count.
    """
    def __init__(self, fs):
        self.fs = fs
        self.last_raw = self.last_estimated = None

    def reconstruct(self, raw):
        raw = np.asarray(raw, dtype=float)
        if not raw.size:
            return np.empty(0)
        if (not np.isfinite(raw).all() or np.any(np.diff(raw) < 0)
                or (self.last_raw is not None and raw[0] < self.last_raw)):
            raise ValueError('invalid or backwards board timestamp')
        result = np.empty(raw.size)
        starts = np.r_[0, np.flatnonzero(np.diff(raw) > .25) + 1]
        ends = np.r_[starts[1:], raw.size]
        for start, end in zip(starts, ends):
            chunk = raw[start:end]
            predicted = (self.last_estimated + 1/self.fs if self.last_estimated is not None else None)
            anchor = chunk[-1] - (len(chunk)-1)/self.fs
            if (predicted is None or self.last_raw is None or chunk[0]-self.last_raw > .25
                    or abs(anchor-predicted) > .5):
                first = anchor
            else:
                first = predicted + float(np.clip(.05*(anchor-predicted), -.4/self.fs, .4/self.fs))
            result[start:end] = first + np.arange(len(chunk))/self.fs
            self.last_raw, self.last_estimated = float(chunk[-1]), float(result[end-1])
        return result


class Archive:
    RAW_FIELDS = ('sample_s', 'board_epoch_s', 'receipt_s', 'ch1_uv', 'ch2_uv', 'ch3_uv', 'ch4_uv')
    LABEL_FIELDS = ('label', 'prompt_label', 'manual_label', 'stable', 'valid', 'phase', 'block', 'trial', 'exposure')

    def __init__(self, root, metadata):
        self.directory = Path(root)/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:8])
        self.directory.mkdir(parents=True)
        self.metadata = dict(metadata, schema=1, closed=False,
                             label_note='Prompt/manual intended gaze; not eye-tracker verified.',
                             timing_note='Estimated nominal-rate samples and flip-return software times; optical onset and wireless delay unmeasured.')
        self.closed = False
        self.streams = {}
        try:
            self.raw = self._csv('samples', self.RAW_FIELDS)
            self.frames = self._csv('frames', ('requested_s', 'flip_s', 'interval_s', 'phase',
                                               'target', 'up_gray', 'left_gray', 'right_gray'))
            self._metadata()
        except BaseException:
            for stream in self.streams.values():
                stream.close()
            raise

    def _csv(self, name, fields):
        stream = (self.directory/f'{name}.csv').open('x', encoding='utf-8', newline='')
        self.streams[name] = stream
        writer = csv.writer(stream)
        writer.writerow(fields)
        return writer

    def _metadata(self):
        temporary = self.directory/'metadata.tmp'
        temporary.write_text(json.dumps(self.metadata, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        temporary.replace(self.directory/'metadata.json')

    def samples(self, times, raw_times, values, receipt_s):
        values = np.asarray(values)
        if values.shape != (4, len(times)) or len(raw_times) != len(times):
            raise ValueError('sample block must have four aligned channels')
        self.raw.writerows((float(t), float(raw), float(receipt_s), *map(float, row))
                           for t, raw, row in zip(times, raw_times, values.T))
        self.streams['samples'].flush()

    def frame(self, requested, flip, interval, segment, grays):
        self.frames.writerow((requested, flip, interval, segment.phase, segment.target, *grays))

    def close(self, timeline, reason):
        if self.closed:
            return
        for stream in self.streams.values():
            stream.close()
        exposures = [dict(start_s=e.start, end_s=e.end, valid=e.valid, **asdict(e.segment))
                     for e in timeline.exposures]
        (self.directory/'events.json').write_text(json.dumps(dict(exposures=exposures,
                manual_events=timeline.manual_events), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        counts, stable, total, nonfinite = Counter(), Counter(), 0, 0
        with (self.directory/'samples.csv').open(encoding='utf-8', newline='') as source, \
                (self.directory/'labeled_samples.csv').open('x', encoding='utf-8', newline='') as dest:
            writer = csv.DictWriter(dest, fieldnames=(*self.RAW_FIELDS, *self.LABEL_FIELDS))
            writer.writeheader()
            for row in csv.DictReader(source):
                labels = timeline.label(float(row['sample_s']))
                if not all(math.isfinite(float(row[field])) for field in self.RAW_FIELDS):
                    labels.update(valid=False, stable=False)
                    nonfinite += 1
                writer.writerow({**row, **labels})
                total += 1
                if labels['valid']:
                    counts[labels['label']] += 1
                if labels['stable']:
                    stable[labels['label']] += 1
        self.metadata.update(closed=True, stop_reason=reason, samples=total,
                             nonfinite_samples=nonfinite,
                             valid_label_samples=dict(counts), stable_label_samples=dict(stable),
                             completed_gaze_trials=dict(Counter(e.segment.target for e in timeline.exposures
                                 if e.valid and e.segment.phase == 'GAZE' and e.end is not None
                                 and e.end-e.start >= e.segment.duration-.02)))
        self._metadata()
        self.closed = True
