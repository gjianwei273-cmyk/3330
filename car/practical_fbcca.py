"""7/8/9 Hz FBCCA car application, shared by preview and serial launchers."""

import argparse
from collections import deque
from contextlib import ExitStack
import json
import math
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
from scipy import signal

from car.mains_filter import MainsFilter
from car.quality_gate import inspect_quality, FrontalStop
from car.stimulus_display import TARGETS,stimulus_rects,TargetRenderer,TextCache,DeadlinePacer
from car.benchmark_display import RefreshRequest,FrameStats,open_screen
from car.intent_gate import IntentGate
from car.runtime_diagnostics import control_now, DecisionReporter, HangTrace
from src.ssvep_cca import canonical_score, reference
from src.ssvep_calibration import connection_error_guidance

COMMANDS = {"UP": b"F", "LEFT": b"L", "RIGHT": b"R", "STOP": b"S"}
STALE = .5
STEP = .2


class DirectionGate:
    """High entry gate, lower hold gate; every direction change passes STOP."""

    def __init__(self, enter=.13, exit=.08, enter_margin=.02, exit_margin=.01, confirmations=2):
        if (not np.isfinite([enter, exit, enter_margin, exit_margin]).all()
                or not 0 < exit < enter or not 0 < exit_margin <= enter_margin
                or not isinstance(confirmations, int) or confirmations < 1):
            raise ValueError("require 0 < exit < enter, 0 < exit margin <= entry margin, confirmations >= 1")
        self.enter, self.exit = enter, exit
        self.enter_margin, self.exit_margin = enter_margin, exit_margin
        self.confirmations = confirmations
        self.reset()

    def reset(self):
        self.active = self.pending = "STOP"
        self.count = 0

    def update(self, scores):
        scores = np.asarray(scores)
        if scores.shape != (3,) or not np.isfinite(scores).all():
            self.reset()
            return {"command": "STOP", "scores": None, "reason": "invalid scores"}
        second, first = np.argsort(scores)[-2:]
        winner = TARGETS[first][1]
        best, gap = float(scores[first]), float(scores[first]-scores[second])
        detail = {"scores": scores.tolist(), "winner": winner, "score": best, "margin": gap}
        if self.active != "STOP":
            if winner != self.active:
                self.reset()
                return {**detail, "command": "STOP", "reason": "direction changed; re-confirm required"}
            if best >= self.exit and gap >= self.exit_margin:
                return {**detail, "command": self.active, "reason": "holding direction (exit thresholds)"}
            self.reset()
            return {**detail, "command": "STOP", "reason": "below exit score or margin"}
        if best < self.enter or gap < self.enter_margin:
            self.reset()
            return {**detail, "command": "STOP", "reason": "below entry score or margin"}
        self.count = self.count + 1 if winner == self.pending else 1
        self.pending = winner
        if self.count >= self.confirmations:
            self.active = winner
        return {**detail, "command": self.active,
                "reason": "direction confirmed" if self.active != "STOP" else "confirming direction"}


class Decoder:
    """Streaming mains notch, quality rejection, then FBCCA bandpass/scoring."""

    def __init__(self, fs, window=1.5, gate=None, eeg_channels=(0, 1, 2, 3),
                 eog_channels=(), artifact_ptp=500., artifact_step=150., eog_ptp=150.,
                 mains_frequency=50., mains_q=20., blink_channel=None, blink_threshold=150.,intent_gate=None,
                 blink_recovery='manual'):
        self.samples = round(fs * window)
        if fs <= 90 or self.samples <= 60:
            raise ValueError("sampling rate must exceed 90 Hz and window must exceed 60 samples")
        if not eeg_channels or set(eeg_channels) & set(eog_channels):
            raise ValueError("EEG and EOG channels must be nonempty/disjoint")
        if not np.isfinite([artifact_ptp, artifact_step, eog_ptp]).all() or min(artifact_ptp, artifact_step, eog_ptp) <= 0:
            raise ValueError("artifact limits must be finite and positive")
        self.eeg_channels, self.eog_channels = tuple(eeg_channels), tuple(eog_channels)
        self.artifact_ptp, self.artifact_step, self.eog_ptp = artifact_ptp, artifact_step, eog_ptp
        self.gate = gate or DirectionGate()
        self.mains = MainsFilter(fs, mains_frequency, mains_q)
        self.intent_gate=intent_gate
        if intent_gate is not None:
            intent_gate.validate_configuration(fs,self.samples,self.eeg_channels,mains_frequency,mains_q)
        if blink_channel is not None and blink_channel not in range(4):
            raise ValueError('blink channel must be an internal index 0-3')
        self.blink_channel=blink_channel
        if blink_recovery not in ('auto','manual'):
            raise ValueError('blink recovery must be auto or manual')
        self.blink_recovery=blink_recovery
        self.blink_monitor=FrontalStop(fs,blink_threshold) if blink_channel is not None else None
        self.banks = [signal.butter(4, [low, 45], fs=fs, btype="bandpass", output="sos")
                      for low in (6, 14, 22)]
        self.refs = [reference(np.arange(self.samples)/fs, hz) for hz, _ in TARGETS]
        self.values = deque(maxlen=self.samples)
        self.filtered_values = deque(maxlen=self.samples)
        self.sample_times = deque(maxlen=self.samples)
        self.reset()

    def reset(self, keep_mains=False, preserve_frontal=False):
        front_active=(preserve_frontal and self.blink_recovery=='auto'
                      and self.blink_monitor is not None and self.blink_monitor.active)
        self.values.clear()
        self.filtered_values.clear()
        self.sample_times.clear()
        self.gate.reset()
        if not keep_mains:
            self.last_received = self.last_sample = None
            self.mains.reset()
            self.previous_filtered=None
            self.last_artifact_at=None
            self.emergency_latched=False
            if self.blink_monitor is not None:
                self.blink_monitor.reset()
                # Data faults cannot count as quiet or release an existing STOP.
                self.blink_monitor.active=front_active

    def stop(self, reason, keep_mains=False):
        self.reset(keep_mains=keep_mains,preserve_frontal=True)
        return {"command": "STOP", "scores": None, "reason": reason}

    def scores(self, eeg):
        """FBCCA scores; streaming callers supply the already notched window."""
        centered = eeg - eeg.mean(axis=1, keepdims=True)
        filtered = [signal.sosfiltfilt(bank, centered, axis=1).T for bank in self.banks]
        return [sum(weight*canonical_score(data, ref)
                    for weight, data in zip((.881906, .473018, .366076), filtered))
                for ref in self.refs]

    def artifact(self, data):
        """Quality checks before FBCCA bandpass, on mains-cleaned samples."""
        events=self.quality_details(data)
        return events[0]['reason'] if events else None

    def quality_details(self,data):
        return inspect_quality(data,self.eeg_channels,self.eog_channels,
                               self.artifact_ptp,self.artifact_step,self.eog_ptp)

    def _retain_clean_suffix(self,eeg,cleaned,timestamps):
        events=[]
        for i in range(cleaned.shape[1]):
            sample=cleaned[:,i]
            edge=np.column_stack((self.previous_filtered,sample)) if self.previous_filtered is not None else sample[:,None]
            candidate=np.column_stack((np.asarray(self.filtered_values).T,sample)) if self.filtered_values else sample[:,None]
            candidate=candidate[:,-self.samples:]
            violations=self.quality_details(edge) or self.quality_details(candidate)
            self.previous_filtered=sample.copy()
            if violations:
                self.values.clear(); self.filtered_values.clear(); self.sample_times.clear(); self.gate.reset()
                self.last_artifact_at=float(timestamps[i])
                events.extend({**v,'sample_s':float(timestamps[i])} for v in violations)
            else:
                self.values.append(eeg[:,i].copy())
                self.filtered_values.append(sample.copy())
                self.sample_times.append(float(timestamps[i]))
        self.gate.reset()
        return dict(command='STOP',scores=None,reason=(events[0]['reason'] if events else 'coarse block range; re-confirm direction'),
                    quality=dict(artifact_events=len(events),events=events[-8:],
                        retained_clean_samples=len(self.values),last_artifact_s=self.last_artifact_at))

    def ingest(self, eeg, timestamps, now):
        if self.emergency_latched:
            return dict(command='STOP',scores=None,reason=f'frontal blink-like STOP latched: CH{self.blink_channel+1}; reset to resume',emergency_latched=True)
        eeg, timestamps = np.asarray(eeg), np.asarray(timestamps)
        selected = tuple(dict.fromkeys(self.eeg_channels + self.eog_channels +
                                      (() if self.blink_channel is None else (self.blink_channel,))))
        if (eeg.ndim != 2 or timestamps.ndim != 1 or eeg.shape[1] != timestamps.size
                or max(selected) >= eeg.shape[0] or min(selected) < 0
                or not np.isfinite(eeg[list(selected)]).all() or not np.isfinite(timestamps).all()):
            return self.stop("invalid EEG block")
        if self.last_received is not None and now-self.last_received >= STALE:
            self.reset(preserve_frontal=True)
            if not timestamps.size:
                return self.stop("EEG timeout")
        if not timestamps.size:
            return None
        delta = np.diff(timestamps, prepend=self.last_sample if self.last_sample is not None else timestamps[0])
        if np.any(delta < 0):
            return self.stop("backwards EEG clock")
        gaps = np.flatnonzero(delta > .25)
        if gaps.size:
            self.reset(preserve_frontal=True)
            eeg, timestamps = eeg[:, gaps[-1]:], timestamps[gaps[-1]:]
        # Reject gross raw faults before any filtering can smooth them.
        raw_check = np.column_stack((self.values[-1], eeg)) if self.values else eeg
        for channel in selected:
            row = raw_check[channel]
            peak = np.max(np.abs(row-row.mean()))
            if peak >= 15000:
                return self.stop(f"EEG amplitude artifact: CH{channel+1} raw centered abs {peak:.0f} >= 15000 uV")
        cleaned = np.asarray(eeg, dtype=float).copy()
        cleaned[list(selected)] = self.mains.process(eeg[list(selected)])
        # The notch consumed this block even if its quality check rejects it.
        # Keep these cursors with its state to detect the next discontinuity.
        self.last_received, self.last_sample = now, timestamps[-1]
        if self.blink_monitor is not None:
            eye_event=self.blink_monitor.process(cleaned[self.blink_channel])
            if eye_event:
                if self.blink_recovery=='auto':
                    result=self.stop(f'frontal artifact STOP: CH{self.blink_channel+1}; waiting for quiet, then fresh EEG confirmation',keep_mains=True)
                    return {**result,'frontal_stopped':True,'eye_stop':{**eye_event,'channel':self.blink_channel+1}}
                result=self.stop(f'frontal blink-like artifact: CH{self.blink_channel+1}; SPACE to resume',keep_mains=True)
                self.emergency_latched=True
                return {**result,'emergency_latched':True,'eye_stop':{**eye_event,'channel':self.blink_channel+1}}
        # Include the previous sample so steps at block boundaries cannot slip through.
        check = np.column_stack((self.previous_filtered, cleaned)) if self.previous_filtered is not None else cleaned
        reason = self.artifact(check)
        prospective=np.column_stack((np.asarray(self.filtered_values).T,cleaned)) if self.filtered_values else cleaned
        if reason or self.artifact(prospective[:,-self.samples:]):
            return self._retain_clean_suffix(eeg,cleaned,timestamps)
        self.previous_filtered=cleaned[:,-1].copy()
        self.values.extend(eeg[:, -self.samples:].T)
        self.filtered_values.extend(cleaned[:, -self.samples:].T)
        self.sample_times.extend(map(float,timestamps[-self.samples:]))
        quality = np.asarray(self.filtered_values).T
        reason = self.artifact(quality)
        if reason:
            return self.stop(reason, keep_mains=True)
        if len(self.values) < self.samples:
            return {"command": "STOP", "scores": None,
                    "reason": f"collecting fresh EEG: {len(self.values)}/{self.samples} samples"}
        selected_eeg = quality[list(self.eeg_channels)]
        if np.any(np.std(selected_eeg, axis=1) < .5):
            flat = [f"CH{ch+1}" for ch, row in zip(self.eeg_channels, selected_eeg) if np.std(row) < .5]
            return self.stop("flat EEG channel: " + ", ".join(flat))
        scores=self.scores(selected_eeg)
        evidence=self.intent_gate.assess(selected_eeg,scores) if self.intent_gate is not None else {}
        if evidence.get('intent_allowed') is False:
            self.gate.reset()
            return dict(command='STOP',scores=scores,reason='no control intent: target/background evidence below calibration',**evidence)
        return {**self.gate.update(scores),**evidence}


class SafeOutput:
    """Owned by the UI thread: fresh decisions only, with serial heartbeat."""

    def __init__(self, link=None, reporter=None):
        self.link = link
        self.reporter = reporter
        self.last_sent_at = self.last_decision_at = None
        self.last_command = None
        self.decision = {"command": "STOP", "scores": None, "reason": "waiting for EEG"}

    def send(self, now, force=False):
        command = self.decision["command"]
        if force or command != self.last_command or self.last_sent_at is None or now-self.last_sent_at >= STEP:
            if self.link is not None and self.link.write(COMMANDS[command]) != 1:
                self.decision = {"command": "STOP", "scores": None, "reason": "serial write failed"}
                raise OSError("incomplete car serial write")
            self.last_command, self.last_sent_at = command, now

    def publish(self, decision, now, enabled=True):
        self.decision = dict(decision) if enabled else {"command": "STOP", "scores": None, "reason": "paused"}
        if (self.last_command not in (None, "STOP") and self.decision["command"] != "STOP"
                and self.decision["command"] != self.last_command):
            self.decision = {**self.decision, "command": "STOP", "reason": "output direction change; stop first"}
        self.last_decision_at = now
        self.send(now, force=not enabled)
        if self.reporter is not None:
            self.reporter.submit({"time": now, **self.decision,
                                  "byte": COMMANDS[self.decision["command"]].decode(),
                                  "serial_enabled": self.link is not None})

    def tick(self, now):
        paused = self.decision["command"] == "STOP" and self.decision.get("reason", "").startswith("paused")
        if not paused and (self.last_decision_at is None or now-self.last_decision_at >= STALE):
            self.decision = {"command": "STOP", "scores": None, "reason": "decision timeout"}
        self.send(now)


def enqueue_decision(pending, item):
    """Single producer: a queued STOP must be consumed before later movement."""
    try:
        previous = pending.get_nowait()
    except queue.Empty:
        previous = None
    if (previous is not None and previous[0] == item[0]
            and previous[2]["command"] == "STOP" and item[2]["command"] != "STOP"):
        item = previous
    pending.put_nowait(item)


def prepare_publication(decoder,decision,started,finished):
    """STOP alarms remain fresh even if processing stalls; old motion never does."""
    if decision.get('emergency_latched') or decision.get('frontal_stopped'):
        return finished,decision
    if finished-started>=STALE:
        return finished,decoder.stop('slow decoding cycle')
    return started,decision


def draw_frame(pygame, screen, rects, fonts, elapsed, decision, live, enabled, args,
               renderer=None,text_cache=None):
    screen.fill((15, 15, 15))
    title, detail = fonts
    width, height = screen.get_size()
    renderer=renderer or TargetRenderer(pygame,screen,rects)
    text_cache=text_cache or renderer.text_cache
    renderer.draw(elapsed,enabled,active=decision['command'],label_font=title)
    scores = decision.get("scores")
    values = ["--"]*3 if scores is None else [f"{s:.3f}" for s in scores]
    lines = [f'{"CAR" if live else "PREVIEW / NO CAR"} | {decision["command"]}{" | PAUSED - SPACE to resume" if not enabled else ""}',
             "   ".join(f"{direction}: {value}" for (_, direction), value in zip(TARGETS, values)),
             decision.get("reason", ""),
             decision.get('gate_label') or f"Entry {args.enter_threshold:g}/{args.enter_margin:g}  Exit {args.exit_threshold:g}/{args.exit_margin:g} (score/gap)",
             "SPACE: pause/resume  |  ESC: stop & quit"]
    start = max(r.bottom for r in rects)+round(.045*min(width, height))
    for i, line in enumerate(lines):
        font = title if i == 0 else detail
        color = (0, 255, 100) if i == 0 and decision["command"] != "STOP" else (210,)*3
        rendered = text_cache.render(font,line,color)
        screen.blit(rendered, rendered.get_rect(midtop=(width//2, start+i*detail.get_linesize()*1.15)))


def parse_args(argv=None, car=False):
    parser = argparse.ArgumentParser(description=__doc__)
    if car:
        parser.add_argument("--car-port", required=True, help="Bluetooth serial COM port; close Arduino Serial Monitor first")
    parser.add_argument("--board-id", type=int, choices=(1, 46), default=46)
    parser.add_argument("--serial-port", default="COM6", help="BCI BLED112 port, separate from car port")
    parser.add_argument("--mac-address", default="")
    parser.add_argument("--windowed", action="store_true")
    parser.add_argument('--refresh-rate',type=int,choices=(0,60,120,144,165,240),default=240,
                        help='Primary monitor refresh request; windowed keeps desktop mode')
    parser.add_argument('--frame-log',type=Path,default=None,help='Optional software frame timing JSON output')
    parser.add_argument('--vsync',action='store_true',help='Explicit driver vsync; default uses one deadline clock')
    parser.add_argument('--intent-profile',type=Path,default=None,help='Optional calibrated target/background gate JSON')
    parser.add_argument("--window", type=float, default=1.5)
    parser.add_argument("--enter-threshold", type=float, default=.13)
    parser.add_argument("--exit-threshold", type=float, default=.08)
    parser.add_argument("--enter-margin", type=float, default=.02)
    parser.add_argument("--exit-margin", type=float, default=.01)
    parser.add_argument("--confirmations", type=int, default=2)
    parser.add_argument("--mains-frequency", type=int, choices=(0, 50, 60), default=50,
                        help="Causal mains notch in Hz; 0 bypasses it (default 50)")
    parser.add_argument("--mains-q", type=float, default=20., help="Notch quality factor; default 20")
    parser.add_argument("--blink-channel",type=int,choices=(1,2,3,4),default=None,
                        help="Optional frontal protective STOP channel; confirmed FPz is CH4")
    parser.add_argument("--blink-threshold",type=float,default=150.,help="Frontal low-pass p-p STOP threshold in uV")
    parser.add_argument('--blink-recovery',choices=('auto','manual'),default='manual',
                        help='Auto waits for quiet and fresh EEG confirmation; manual requires SPACE')
    parser.add_argument("--channels", type=int, nargs="+", default=None, help="EEG channel labels 1-4; default all four excluding EOG (internal indices 0-3)")
    parser.add_argument("--eog-channels", type=int, nargs="+", default=[], help="Dedicated EOG channels 1-4; excluded from FBCCA")
    parser.add_argument("--artifact-ptp", type=float, default=500., help="Mains-cleaned EEG peak-to-peak limit in uV")
    parser.add_argument("--artifact-step", type=float, default=150., help="Mains-cleaned EEG sample step limit in uV")
    parser.add_argument("--eog-ptp", type=float, default=150., help="EOG peak-to-peak limit in uV")
    args = parser.parse_args(argv)
    if args.channels is None:
        args.channels = [i for i in (1, 2, 3, 4) if i not in args.eog_channels]
    try:
        DirectionGate(args.enter_threshold, args.exit_threshold, args.enter_margin, args.exit_margin, args.confirmations)
        if not math.isfinite(args.window) or args.window*200 <= 60:
            raise ValueError("--window must be finite and exceed 0.3 seconds")
        if (not args.channels or any(i not in range(1, 5) for i in args.channels+args.eog_channels)
                or set(args.channels) & set(args.eog_channels)
                or len(set(args.channels)) != len(args.channels) or len(set(args.eog_channels)) != len(args.eog_channels)):
            raise ValueError("channels must be unique, disjoint, and within 1-4")
        if any(not math.isfinite(v) or v <= 0 for v in (args.artifact_ptp, args.artifact_step, args.eog_ptp)):
            raise ValueError("artifact limits must be finite and positive")
        MainsFilter(200, args.mains_frequency, args.mains_q)
        FrontalStop(200,args.blink_threshold)
        if car and args.board_id == 1 and args.car_port.upper() == args.serial_port.upper():
            raise ValueError("car and BCI must use different COM ports")
    except ValueError as error:
        parser.error(str(error))
    return args


def main(argv=None, car=False, decoder_type=None, on_event=None, decoder_label='FBCCA'):
    args = parse_args(argv, car)
    import pygame
    from brainflow.board_shim import BoardShim, BrainFlowInputParams

    fs = BoardShim.get_sampling_rate(args.board_id)
    intent=IntentGate.load(args.intent_profile) if args.intent_profile is not None else None
    decoder = (decoder_type or Decoder)(fs, args.window,
                      DirectionGate(args.enter_threshold, args.exit_threshold, args.enter_margin,
                                    args.exit_margin, args.confirmations),
                      tuple(i-1 for i in args.channels), tuple(i-1 for i in args.eog_channels),
                      args.artifact_ptp, args.artifact_step, args.eog_ptp,
                      mains_frequency=args.mains_frequency, mains_q=args.mains_q,
                      blink_channel=None if args.blink_channel is None else args.blink_channel-1,
                      blink_threshold=args.blink_threshold,intent_gate=intent,blink_recovery=args.blink_recovery)
    params = BrainFlowInputParams()
    params.mac_address = args.mac_address
    if args.board_id == 1:
        params.serial_port = args.serial_port
    board = BoardShim(args.board_id, params)
    channels = BoardShim.get_eeg_channels(args.board_id)[:4]
    timestamp_row = BoardShim.get_timestamp_channel(args.board_id)
    stop = threading.Event()
    ready = threading.Event()
    results = queue.Queue(maxsize=1)
    errors = []
    # UI owns generation; each pause invalidates pending/active decoder state.
    control = {"enabled": False, "generation": 0}
    link = None
    output = SafeOutput()
    thread = None
    display_context=ExitStack()
    frame_stats=None
    display_details={}
    reporter = trace = None

    def worker():
        prepared = streaming = False
        generation = -1
        try:
            board.prepare_session()
            prepared = True
            board.start_stream()
            streaming = True
            ready.set()
            while not stop.is_set():
                started = control_now()
                current = control["generation"]
                block = board.get_board_data()
                if current != generation or not control["enabled"]:
                    decoder.reset()
                    generation = current
                    # Discard the backlog collected before this generation.
                    stop.wait(STEP)
                    continue
                decision = decoder.ingest(block[channels], block[timestamp_row], started)
                if decision is not None:
                    reported,decision=prepare_publication(decoder,decision,started,control_now())
                    enqueue_decision(results, (current, reported, decision))
                stop.wait(max(0, STEP-(control_now()-started)))
        except Exception as error:
            errors.append(str(error) if ready.is_set() else connection_error_guidance(args.board_id, error))
            stop.set()
        finally:
            ready.set()
            try:
                if streaming:
                    board.stop_stream()
            finally:
                if prepared:
                    board.release_session()

    try:
        reporter = DecisionReporter(console_stream=sys.stdout,
                    event_path=None if args.frame_log is None else args.frame_log.with_suffix('.events.jsonl'))
        output.reporter = reporter
        if args.frame_log is not None:
            trace = HangTrace(args.frame_log.with_suffix('.hang.log'))
            trace.pulse(control_now())
        if car:
            import serial
            link = serial.Serial(args.car_port, 9600, write_timeout=.2)
            output.link = link
        output.publish({"command": "STOP", "scores": None, "reason": "startup"}, control_now())
        thread = threading.Thread(target=worker, name="practical-fbcca-acquisition", daemon=True)
        reporter.submit(dict(time=control_now(),event='connecting',mains_hz=args.mains_frequency,mains_q=args.mains_q))
        thread.start()
        ready.wait()
        if errors:
            raise RuntimeError(errors[0])
        refresh=display_context.enter_context(RefreshRequest(0 if args.windowed else args.refresh_rate))
        reporter.submit(dict(time=control_now(),event='display_mode',message=refresh.message))
        pygame.init()
        screen,vsync_requested=open_screen(pygame,args.windowed,vsync=args.vsync)
        display_details=dict(requested_refresh_hz=args.refresh_rate,display_os_hz=refresh.actual_hz,
                             vsync_requested=vsync_requested,optical_timing_verified=False,
                             controller_clock=vars(time.get_clock_info('perf_counter')))
        pygame.display.set_caption(f"SSVEP {decoder_label} - " + ("Car control" if car else "Preview (no car)"))
        width, height = screen.get_size()
        rects = stimulus_rects(pygame, width, height)
        fonts = (pygame.font.Font(None, max(22, min(width, height)//25)),
                 pygame.font.Font(None, max(18, min(width, height)//34)))
        renderer=TargetRenderer(pygame,screen,rects)
        text_cache=TextCache()
        pacer=DeadlinePacer(refresh.actual_hz or args.refresh_rate or 120)
        frame_stats=FrameStats(refresh.actual_hz or args.refresh_rate or 120)
        started = last_frame = control_now()
        set_clock = getattr(decoder, 'set_stimulus_clock', None)
        if set_clock is not None:
            before = control_now()
            epoch = time.time()
            after = control_now()
            set_clock(started, epoch + started - (before + after) / 2)
        control["enabled"] = True
        control["generation"] += 1
        while not stop.is_set():
            now = control_now()
            if trace is not None:
                trace.pulse(now)
            pause_reason = 'UI loop stall' if now-last_frame >= .1 else None
            last_frame = now
            for event in pygame.event.get():
                if on_event is not None:
                    on_event(event)
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    stop.set()
                    pause_reason = 'quit requested'
                elif event.type == pygame.WINDOWFOCUSLOST:
                    pause_reason = 'window focus lost'
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                    control["enabled"] = not control["enabled"]
                    control["generation"] += 1
                    output.publish({"command": "STOP", "scores": None, "reason": "collecting fresh EEG"}, now,
                                   enabled=control["enabled"])
            if pause_reason:
                control["enabled"] = False
                control["generation"] += 1
                output.publish({"command": "STOP", "scores": None,
                                "reason": f"paused; {pause_reason}; SPACE to resume"}, now)
            try:
                generation, received, decision = results.get_nowait()
                if generation == control["generation"] and now-received < STALE:
                    output.publish(decision, received, enabled=control["enabled"] and not stop.is_set())
                    if decision.get('emergency_latched'):
                        control['enabled']=False
                        control['generation']+=1
                        output.publish({**decision,'reason':'paused; '+decision['reason']},now)
            except queue.Empty:
                pass
            output.tick(now)
            draw_frame(pygame, screen, rects, fonts, now-started, output.decision, car, control["enabled"], args,
                       renderer=renderer,text_cache=text_cache)
            pygame.display.flip()
            flip=control_now()
            interval=frame_stats.add(flip)
            if interval>.1 and control['enabled']:
                control['enabled']=False
                control['generation']+=1
                output.publish(dict(command='STOP',scores=None,reason='paused; display stall; SPACE to resume'),flip)
            pacer.wait()
        if errors:
            raise RuntimeError(errors[0])
    except (OSError, RuntimeError, ImportError) as error:
        raise SystemExit(f"FBCCA stopped: {error}") from error
    finally:
        stop.set()
        try:
            display_details['last_decision'] = dict(output.decision)
            output.decision = {"command": "STOP", "scores": None, "reason": "shutdown"}
            output.send(control_now(), force=True)
            if reporter is not None:
                reporter.submit(dict(time=control_now(),event='shutdown',**output.decision))
        finally:
            try:
                if link is not None:
                    link.close()
                pygame.quit()
                display_context.close()
                if thread is not None:
                    thread.join(timeout=3.)
            finally:
                if trace is not None:
                    trace.close()
                if reporter is not None:
                    reporter.close()
                if args.frame_log is not None and frame_stats is not None:
                    args.frame_log.parent.mkdir(parents=True,exist_ok=True)
                    args.frame_log.write_text(json.dumps({**display_details,**frame_stats.summary(),
                        'diagnostics':reporter.snapshot() if reporter is not None else {}},indent=2),encoding='utf-8')


if __name__ == "__main__":
    main()
