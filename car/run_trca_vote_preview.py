"""Run FBCCA + TRCA voting with independent abstention."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from car.mains_filter import MainsFilter
from car.practical_fbcca import STALE
from car.quality_gate import FrontalStop
from car.run_adaptive_preview import LiveDecoder, main as run_adaptive
from car.three_target_protocol import PacketClock
from car.trca_vote_model import PhaseScorer, VoteGate, direction_evidence


MODEL = Path(__file__).with_name('calibration') / 'trca_vote_20261129.json'


def load_profiles(thresholds, path=MODEL):
    profile = json.loads(Path(path).read_text(encoding='utf-8'))
    if (profile['schema'], profile['fs'], profile['samples'], profile['frequencies']) != (1, 200, 300, [7., 8., 9.]):
        raise ValueError('Unexpected TRCA vote model metadata')
    models = {}
    for row in profile['profiles']:
        mask = tuple(row['channels'])
        threshold = float(row['threshold'])
        if (mask not in thresholds or mask in models or not 0 < threshold <= 1
                or thresholds[mask] != row['fbcca_threshold']):
            raise ValueError('TRCA profile does not match FBCCA calibration')
        scorer = PhaseScorer(row['weights'], row['coefficients'])
        if scorer.weights.shape[1] != len(mask):
            raise ValueError('TRCA profile channel count does not match its mask')
        models[mask] = (scorer, threshold)
    if (0, 1, 2) not in models:
        raise ValueError('Missing TRCA profile for CH1–CH3')
    return models


class AgreementDecoder(LiveDecoder):
    def __init__(self, fs, thresholds, profiles, *, monitor=False, frontal_guard=False, frontal_config=None):
        super().__init__(fs, thresholds)
        self.profiles = profiles
        self.monitor = monitor
        self.vote = VoteGate('abstention')
        self.clock = PacketClock(fs)
        self.stimulus_start = self.epoch = None
        self.frontal = FrontalStop(fs, **(frontal_config or {})) if frontal_guard else None
        self.daily_guard = frontal_config is not None
        self.frontal_notch = MainsFilter(fs, 50, 20) if frontal_guard else None
        self.frontal_last_sample = None

    def set_stimulus_clock(self, start, epoch):
        self.stimulus_start, self.epoch = start, epoch

    def _clear_recognition(self):
        super().reset()
        self.vote.reset()

    def _reset_frontal(self, *, preserve_active=False):
        if self.frontal is not None:
            was_active = self.frontal.active
            self.frontal.reset()
            self.frontal.active = preserve_active and was_active
            self.frontal_notch.reset()
            self.frontal_last_sample = None

    def reset(self):
        self._clear_recognition()
        self.clock = PacketClock(self.fs)
        self._reset_frontal()

    def stop(self, reason):
        self._clear_recognition()
        self.clock = PacketClock(self.fs)
        self._reset_frontal(preserve_active=True)
        return dict(command='STOP', scores=None, reason=reason, active_channels=[])

    def _check_frontal(self, eeg, stamps):
        if self.frontal is None or not stamps.size:
            return None
        if (eeg.ndim != 2 or eeg.shape[0] < 4 or eeg.shape[1] != stamps.size
                or not np.isfinite(eeg[3]).all() or not np.isfinite(stamps).all()):
            return self.stop('invalid frontal CH4 data')
        previous = self.frontal_last_sample if self.frontal_last_sample is not None else stamps[0]
        if self.daily_guard and np.ptp(eeg[3]) >= 2000:
            return self.stop('CH4 contact amplitude >=2000 uV; check electrodes')
        steps = np.diff(stamps, prepend=previous)
        if np.any(steps < 0) or np.any(steps > .25):
            return self.stop('frontal CH4 sample gap; collecting fresh EEG')
        self.frontal_last_sample = float(stamps[-1])
        values = self.frontal_notch.process(eeg[3:4])[0]
        event = self.frontal.process(values)
        if event is None:
            return None
        self._clear_recognition()
        return dict(command='STOP', scores=None, active_channels=[], frontal_stopped=True,
                    reason='CH4 frontal artifact STOP | Waiting for quiet and fresh EEG',
                    eye_stop={**event, 'channel': 4})

    def ingest(self, eeg, timestamps, now):
        if self.epoch is None:
            return self.stop('waiting for stimulus clock')
        relative = np.asarray(timestamps) - self.epoch
        if relative.size and not -.1 <= now - self.stimulus_start - relative[-1] < STALE:
            return self.stop('EEG timestamp is stale or out of sync')
        try:
            stamps = self.clock.reconstruct(relative)
        except ValueError:
            return self.stop('invalid or backwards EEG timestamp')
        return self.ingest_relative(eeg, stamps, now)

    def ingest_relative(self, eeg, stamps, now):
        frontal = self._check_frontal(eeg, stamps)
        if frontal is not None:
            return frontal
        baseline = super().ingest(eeg, stamps, now)
        if baseline is None:
            return None
        if self.mask not in self.evidence:
            return self.vote.decide(baseline)
        if self.mask not in self.profiles:
            return self.vote.decide({**baseline, 'reason': 'FBCCA only | ' + baseline['reason'],
                                     'vote_mode': 'fbcca_only'})
        scores, evidence = self.evidence[self.mask]
        raw = np.asarray([np.asarray(self.channels[c].values)[:, c] for c in self.mask])
        scorer, threshold = self.profiles[self.mask]
        trca_scores = scorer.score(raw[None, ...], np.array([self.sample_span[0]]))[0]
        background = max(evidence['background_scores'])
        fb_threshold = self.thresholds[self.mask]
        fbcca = direction_evidence(scores, .13, background=background, intent=fb_threshold)
        trca = direction_evidence(trca_scores, threshold) if np.isfinite(trca_scores).all() else None
        decision = self.vote.decide(baseline, self.mask, fbcca, trca)
        diagnostics = dict(vote_mode='monitor' if self.monitor else 'abstention',
                           fbcca_scores=list(scores), trca_scores=None if trca is None else trca_scores.tolist(),
                           fbcca_evidence=fbcca.tolist(), trca_evidence=None if trca is None else trca.tolist(),
                           fbcca_intent_contrast=evidence['intent_contrast'],
                           fbcca_intent_threshold=fb_threshold, trca_threshold=threshold,
                           fbcca_command=baseline['command'], vote_command=decision['command'],
                           vote_reason=decision['reason'], vote_source=decision['vote_source'],
                           fbcca_vote=decision['fbcca_vote'], trca_vote=decision['trca_vote'])
        channels = '/'.join(f'CH{c+1}' for c in self.mask)
        if self.monitor:
            return {**baseline, **diagnostics, 'vote_scores': decision['vote_scores'],
                    'reason': f"{baseline['reason']} | Vote: {decision['command']}"}
        source, reason = decision['vote_source'], decision['reason']
        status = source if source == reason else f'{source}: {reason}'
        return {**baseline, **decision, **diagnostics, 'reason': f'Vote: {status} | Active {channels}',
                'gate_label': 'Vote entry 1.00/0.02  Exit 0.90/0.01 (score/gap)'}


def main(argv=None, *, car=False):
    argv = list(sys.argv[1:] if argv is None else argv)
    daily_parser = argparse.ArgumentParser(add_help=False)
    daily_parser.add_argument('--daily-profile', type=Path)
    daily_args, argv = daily_parser.parse_known_args(argv)
    monitor = '--monitor-trca' in argv
    guard = '--frontal-guard' in argv
    daily = None
    if daily_args.daily_profile:
        if car or not guard:
            raise SystemExit('--daily-profile requires --frontal-guard in the no-car preview.')
        from car.calibrate_daily import load_daily
        daily = load_daily(daily_args.daily_profile)
        profile = daily[0]
        if ('--windowed' in argv) != profile['windowed'] or ('--vsync' in argv) != profile['vsync_requested']:
            raise SystemExit('Use the same --windowed / --vsync settings as daily collection.')
        from car.benchmark_display import WindowsDisplay
        if WindowsDisplay().current().hz != profile['display_os_hz']:
            raise SystemExit('Display refresh differs from daily calibration; restore it or recalibrate.')
    if monitor and car:
        raise SystemExit('--monitor-trca is only available in the no-car preview.')
    argv = [arg for arg in argv if arg not in ('--monitor-trca', '--frontal-guard')]
    if any(arg in ('-h', '--help') for arg in argv):
        print('--frontal-guard: stop on CH4 frontal artifacts before either model can vote')
        if not car:
            print('--monitor-trca: show the original FBCCA output and log TRCA voting alongside it')
            print('--daily-profile PATH: use a validated profile collected today (requires --frontal-guard)')

    def build(thresholds):
        if daily:
            _, thresholds, profiles = daily
        else:
            profiles = load_profiles(thresholds)

        def factory(fs, *args, **kwargs):
            return AgreementDecoder(fs, thresholds, profiles, monitor=monitor, frontal_guard=guard,
                                    frontal_config=daily[0]['frontal_config'] if daily else None)

        return factory

    label = 'FBCCA + TRCA Monitor' if monitor else 'FBCCA + TRCA Vote'
    prefix = 'trca_monitor' if monitor else ('trca_vote_car' if car else 'trca_vote_preview')
    if guard:
        label += ' / CH4 Guard'
        prefix += '_frontal'
    run_adaptive(argv, car=car, decoder_builder=build, decoder_label=label, log_prefix=prefix)


if __name__ == '__main__':
    main()
