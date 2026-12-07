"""Single-owner acquisition and append-only hybrid session archives."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import threading
import time
from uuid import uuid4

import numpy as np

from maze_hybrid_core import HybridConfig, BlinkDetector, BlinkUpdate


class StimulusClock:
    def __init__(self):
        self.monotonic = time.monotonic()
        self.epoch = time.time()

    def elapsed(self):
        return time.monotonic()-self.monotonic

    def sample_times(self, epoch_times):
        return np.asarray(epoch_times)-self.epoch

    def stable(self):
        return abs(time.time()-self.epoch-self.elapsed()) < .5


class GanglionSampleClock:
    """Estimate sample times without discarding the two samples in each packet.

    BrainFlow host receipt timestamps may repeat within a Ganglion packet and
    jitter between packets. Keep their raw values separately. Pace samples at
    the nominal sampling rate and slowly discipline the clock to packet receipt
    times. These estimates are not device hardware timestamps or lost-packet
    measurements.
    """
    def __init__(self, fs):
        self.fs = fs
        self.reset()

    def reset(self):
        self.last_raw = None
        self.last_estimated = None

    def reconstruct(self, raw_times):
        raw_times = np.asarray(raw_times, float)
        if (not len(raw_times) or not np.isfinite(raw_times).all()
                or np.any(np.diff(raw_times) < 0)
                or (self.last_raw is not None and raw_times[0] < self.last_raw)):
            raise ValueError('invalid or backwards Ganglion packet timestamps')
        gaps = np.flatnonzero(np.diff(raw_times) > .25)
        restart = bool(len(gaps) or (self.last_raw is not None and raw_times[0]-self.last_raw > .25))
        start = int(gaps[-1]+1) if len(gaps) else 0
        kept = raw_times[start:]
        if restart:
            self.reset()
        dt = 1/self.fs
        if self.last_estimated is None:
            first = kept[-1]-(len(kept)-1)*dt
        else:
            first = self.last_estimated+dt
            error = kept[-1]-(first+(len(kept)-1)*dt)
            if abs(error) > .5:
                restart = True
                first = kept[-1]-(len(kept)-1)*dt
            else:
                # Limit boundary corrections to keep samples strictly ordered.
                first += float(np.clip(.05*error, -.4*dt, .4*dt))
        result = first+np.arange(len(kept))*dt
        self.last_raw = float(kept[-1])
        self.last_estimated = float(result[-1])
        return result, start, restart


class AsyncScores:
    """At most one in-flight decode; UI never waits for numerical processing."""
    def __init__(self, decoder):
        self.decoder = decoder
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='hybrid-decode')
        self.future = None
        self.generation = 0

    def invalidate(self):
        self.generation += 1

    def submit(self, eeg, times):
        if self.future is not None:
            return False
        self.times = np.array(times, copy=True)
        self.submitted_generation = self.generation
        self.future = self.executor.submit(self.decoder.scores, np.array(eeg, copy=True), self.times.copy())
        return True

    def poll(self):
        if self.future is None or not self.future.done():
            return None
        future, self.future = self.future, None
        if self.submitted_generation != self.generation:
            return None
        return self.times, future.result()

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)


@dataclass(frozen=True)
class SampleBlock:
    times: np.ndarray
    exg: np.ndarray
    raw_epoch_times: np.ndarray | None = None


@dataclass(frozen=True)
class StreamSnapshot:
    times: np.ndarray
    eeg: np.ndarray
    blink: BlinkUpdate
    connected: bool
    reason: str
    generated_at: float


class SessionArchive:
    def __init__(self, parent, metadata):
        parent = Path(parent)
        parent.mkdir(parents=True, exist_ok=True)
        self.directory = parent/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:8])
        self.directory.mkdir()
        self.metadata = {**metadata, 'schema': 1, 'session_id': uuid4().hex, 'closed': False,
                         'channel_roles': ['SSVEP', 'SSVEP', 'SSVEP', 'EOG'],
                         'units': 'microvolts', 'synchronization': 'Software epoch/monotonic mapping; display and wireless latency unmeasured.'}
        self.lock = threading.RLock()
        self.closed = False
        self.streams = {}
        self.writers = {}
        for name, fields in {
            'samples': ['elapsed_s', 'board_epoch_s', 'ch1_uv', 'ch2_uv', 'ch3_uv', 'ch4_uv'],
            'frames': ['elapsed_s', 'host_epoch_s', 'phase', 'trial', 'target_hz'],
            'events': ['kind', 'elapsed_s', 'payload'],
        }.items():
            stream = (self.directory/f'{name}.csv').open('x', encoding='utf-8', newline='')
            self.streams[name] = stream
            self.writers[name] = csv.writer(stream)
            self.writers[name].writerow(fields)
            stream.flush()
        self._metadata()

    def _metadata(self):
        temporary = self.directory/'metadata.tmp'
        temporary.write_text(json.dumps(self.metadata, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
        temporary.replace(self.directory/'metadata.json')

    def append(self, block):
        with self.lock:
            raw_times = (block.times+self.metadata['stimulus_epoch']
                         if block.raw_epoch_times is None else block.raw_epoch_times)
            for t, raw, values in zip(block.times, raw_times, block.exg.T):
                self.writers['samples'].writerow([t, raw, *values])
            self.streams['samples'].flush()

    def frame(self, elapsed, epoch, phase, trial, target):
        with self.lock:
            self.writers['frames'].writerow([elapsed, epoch, phase, trial, '' if target is None else target])
            self.streams['frames'].flush()

    def event(self, kind, elapsed, payload):
        with self.lock:
            self.writers['events'].writerow([kind, elapsed, json.dumps(payload, allow_nan=False)])
            self.streams['events'].flush()

    def close(self, reason):
        with self.lock:
            if self.closed:
                return
            self.metadata.update(closed=True, stop_reason=reason)
            for stream in self.streams.values():
                stream.close()
            self._metadata()
            self.closed = True


class StreamWorker:
    def __init__(self, board, config, clock, archive, channels=None, timestamp_row=None):
        config.validate()
        self.board, self.config, self.clock, self.archive = board, config, clock, archive
        if channels is None or timestamp_row is None:
            from brainflow.board_shim import BoardShim
            channels = BoardShim.get_eeg_channels(board.board_id)[:4]
            timestamp_row = BoardShim.get_timestamp_channel(board.board_id)
        if len(channels) != 4 or len(set(channels)) != 4:
            raise ValueError('board must supply four distinct acquisition channels')
        self.channels, self.timestamp_row = list(channels), timestamp_row
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.thread = None
        self.prepared = self.streaming = self.closed = False
        self.times = deque(maxlen=config.samples)
        self.values = deque(maxlen=config.samples)
        self.events = []
        self.detector = BlinkDetector(config)
        self.blink = BlinkUpdate((), False, -np.inf, False)
        self.last_received = -np.inf
        self.last_sample = None
        self.reason = 'waiting for samples'
        self.healthy = False
        self.sample_clock = GanglionSampleClock(config.fs) if board.board_id in (1, 46) else None
        if self.sample_clock is not None:
            self.archive.metadata['sample_timing'] = {
                'elapsed_s': 'estimated nominal-rate sample clock, slowly aligned to packet receipt timestamps',
                'board_epoch_s': 'unmodified BrainFlow host receipt timestamp; duplicates are retained',
                'large_packet_gap_seconds': .25,
                'packet_loss': 'unknown; host timing gaps are not an exact packet-loss count',
            }
            self.archive._metadata()

    def start(self):
        try:
            self.board.prepare_session()
            self.prepared = True
            self.board.start_stream()
            self.streaming = True
            self.thread = threading.Thread(target=self._loop, name='hybrid-acquisition', daemon=True)
            self.thread.start()
        except BaseException as error:
            self.reason = str(error)
            self.close()
            raise

    def _reset(self, reason, preserve_sample_clock=False):
        self.times.clear()
        self.values.clear()
        self.events.clear()
        self.detector.reset()
        self.blink = BlinkUpdate((), False, -np.inf, False)
        self.healthy = False
        self.last_sample = None
        self.reason = reason
        if self.sample_clock is not None and not preserve_sample_clock:
            self.sample_clock.reset()

    def process_block(self, data):
        if data.ndim != 2 or data.shape[0] <= max(*self.channels, self.timestamp_row):
            raise ValueError('board data shape mismatch')
        if not data.shape[1]:
            return
        raw_epochs = np.asarray(data[self.timestamp_row], float)
        times = self.clock.sample_times(raw_epochs)
        exg = np.asarray(data[self.channels], float)
        with self.lock:
            if self.healthy and time.monotonic()-self.last_received > self.config.stale:
                self._reset('data timeout; reinitializing')
            if self.sample_clock is not None:
                try:
                    normalized, start, restart = self.sample_clock.reconstruct(times)
                except ValueError:
                    self.archive.append(SampleBlock(times, exg, raw_epochs))
                    self._reset('invalid or backwards packet timestamps')
                    return
                # Preserve every raw sample, including any pre-gap segment that
                # is excluded from the current decoding buffer.
                archived_times = times.copy()
                archived_times[start:] = normalized
                self.archive.append(SampleBlock(archived_times, exg, raw_epochs))
                if restart:
                    self._reset('large packet gap; reinitializing', preserve_sample_clock=True)
                times, exg = normalized, exg[:, start:]
            else:
                self.archive.append(SampleBlock(times, exg, raw_epochs))
            invalid = (not np.isfinite(times).all() or not np.isfinite(exg).all()
                       or np.any(np.diff(times) <= 0)
                       or (self.last_sample is not None and times[0] <= self.last_sample))
            if invalid:
                self._reset('invalid or non-increasing samples')
                return
            gaps = np.flatnonzero(np.diff(times) > 1.5/self.config.fs)
            if len(gaps) or (self.last_sample is not None and times[0]-self.last_sample > 1.5/self.config.fs):
                self._reset('sampling gap; reinitializing')
                if len(gaps):
                    start = gaps[-1]+1
                    times, exg = times[start:], exg[:, start:]
            old_clean_after = self.blink.clean_after
            self.blink = self.detector.feed(exg[3], times)
            self.events.extend(self.blink.events)
            # Archive conservative contamination spans, including delayed onset.
            if self.blink.clean_after > old_clean_after and np.isfinite(self.blink.clean_after):
                self.archive.event('pollution', float(times[-1]),
                                   {'start': float(times[0]-.2), 'end': self.blink.clean_after})
            for event in self.blink.events:
                self.archive.event('blink', event.peak, {'start': event.start, 'end': event.end})
            self.times.extend(times)
            self.values.extend(exg[:3].T)
            self.last_sample = float(times[-1])
            self.last_received = time.monotonic()
            self.healthy = True
            if self.blink.baseline_ready:
                self.reason = f'streaming; EEG buffer {len(self.times)}/{self.config.samples}'
            else:
                elapsed = times[-1]-self.detector.origin
                self.reason = (f'EOG baseline {min(elapsed, self.config.baseline):.1f}/{self.config.baseline:g}s'
                               if elapsed < self.config.baseline else 'EOG baseline invalid; check CH4 signal')

    def _loop(self):
        try:
            while not self.stop.is_set():
                if not self.clock.stable():
                    raise RuntimeError('host clock changed; restart acquisition')
                self.process_block(self.board.get_board_data())
                self.stop.wait(.02)
        except Exception as error:
            with self.lock:
                self._reset(f'acquisition failed: {error}')
            self.stop.set()
        finally:
            self._release()

    def _release(self):
        if self.streaming:
            try:
                self.board.stop_stream()
            except Exception as error:
                self.reason += f'; stop: {error}'
            self.streaming = False
        if self.prepared:
            try:
                self.board.release_session()
            except Exception as error:
                self.reason += f'; release: {error}'
            self.prepared = False

    def snapshot(self):
        with self.lock:
            fresh = time.monotonic()-self.last_received <= self.config.stale
            if self.healthy and not fresh:
                self._reset('data timeout; reinitializing')
            events = tuple(self.events)
            self.events.clear()
            blink = BlinkUpdate(events, self.blink.contaminated, self.blink.clean_after, self.blink.baseline_ready)
            return StreamSnapshot(np.array(self.times), np.array(self.values).T if self.values else np.empty((3, 0)),
                                  blink, self.healthy and fresh,
                                  self.reason if fresh or not self.healthy else 'data timeout', self.clock.elapsed())

    def close(self, reason=None):
        if self.closed:
            return
        self.stop.set()
        if self.thread is not None and self.thread is not threading.current_thread():
            self.thread.join(timeout=5)
            if self.thread.is_alive():
                raise RuntimeError('acquisition thread did not stop; cannot release active resources')
        self._release()
        self.archive.close(reason if reason is not None else self.reason)
        self.closed = True
