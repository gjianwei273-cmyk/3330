"""Offline FBCCA/TRCA score voting on a recorded three-target session."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from car.compare_candidates import AdaptiveDecoder, load, run
from car.event_metrics import DIRECTIONS, _clip, _intervals, analyze
from car.practical_fbcca import STALE, SafeOutput
from car.recovery_metrics import rest_metrics
from car.run_adaptive_preview import load_thresholds
from car.trca_vote_model import PhaseScorer, VoteGate, combine, direction_evidence


class ReplayWindows(AdaptiveDecoder):
    def __init__(self, fs, thresholds):
        super().__init__(fs, thresholds)
        self.windows = {}

    def ingest(self, eeg, timestamps, now):
        row = super().ingest(eeg, timestamps, now)
        if row is not None:
            self.windows[now] = None
            if self.mask in self.evidence:
                scores, evidence = self.evidence[self.mask]
                raw = np.asarray([np.asarray(self.channels[c].values)[:, c] for c in self.mask])
                self.windows[now] = (self.mask, raw, *self.sample_span, scores,
                                     max(evidence['background_scores']))
        return row


def replay_votes(baseline, windows, trca_votes, fb_thresholds, mode):
    # The single fused scale has the same entry and hold thresholds in both arms.
    gate = VoteGate(mode)
    output = SafeOutput()
    rows = []
    for row in baseline:
        now = row['now']
        if now in windows:
            entry = windows[now]
            mask = entry[0] if entry is not None and now in trca_votes else None
            base = {k: v for k, v in row.items() if k != 'now'}
            if mask is None:
                decision = gate.decide(base)
            else:
                fbcca = direction_evidence(entry[4], .13, background=entry[5],
                                           intent=fb_thresholds[mask])
                decision = gate.decide(base, mask, fbcca, trca_votes[now])
            output.publish(decision, now)
        output.tick(now)
        rows.append(dict(now=now, **output.decision))
    return rows


def summarize_all_directions(rows, exposures, until):
    report = analyze(rows, exposures, observed_until=until)
    metrics = report['summary']
    intervals = _intervals(rows, until, STALE)
    outputs = (*DIRECTIONS, 'STOP', 'unknown')
    confusion = {direction: dict.fromkeys(outputs, 0.) for direction in DIRECTIONS}
    for trial in report['trials']:
        if trial['phase'] != 'GAZE':
            continue
        for part in _clip(intervals, trial['evaluation_start_s'], trial['evaluation_end_s']):
            confusion[trial['target']][part['command'] or 'unknown'] += part['end_s'] - part['start_s']
    gaze = metrics['gaze']
    directions = {direction: metrics['gaze_' + direction.lower()] for direction in DIRECTIONS}
    class_fractions = [m['correct_fraction'] for m in directions.values() if m['trials']]
    emitted = gaze['correct_s'] + gaze['wrong_s']
    observed = gaze['observed_s']

    # Use all post-gaze REST cues and include the immediate transition into REST.
    rest = []
    for previous, current in zip(exposures, exposures[1:]):
        if (previous['valid'] and previous['phase'] == 'GAZE' and previous['target'] in DIRECTIONS
                and current['valid'] and current['phase'] == 'REST'):
            rest.append(dict(current, trial=0))
    rest_summary = analyze(rows, rest, observed_until=until, settling=0.)['summary']['center']

    switch_by_pair = {}
    for event in report['events']['switch_transitions']:
        pair = event['previous_target'] + '->' + event['target']
        switch_by_pair.setdefault(pair, []).append(event['latency_confirmed_s'])
    pairs = {}
    for pair, times in switch_by_pair.items():
        successful = [t for t in times if t is not None]
        pairs[pair] = {'trials': len(times), 'acquired': len(successful),
                       'median_confirmed_s': float(np.median(successful)) if successful else None}

    return {'gaze': gaze, 'directions': directions, 'gaze_confusion_seconds': confusion,
            'macro_correct_fraction': float(np.mean(class_fractions)) if class_fractions else None,
            'direction_output_accuracy': gaze['correct_s'] / emitted if emitted else None,
            'direction_output_coverage': emitted / observed if observed else None,
            'switch_changes': metrics['switch_changes'], 'switch_by_pair': pairs,
            'rest_after_any_direction': rest_summary}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    parser.add_argument('training_npz', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--model-out', type=Path, help='Export live agreement model and calibration')
    parser.add_argument('--fbcca-config', type=Path, help='Use thresholds from a new labeled session')
    args = parser.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'vendor'))
    from tdca_ssvep.tdca import TRCA

    data = load(args.session)
    events = data[4]
    with np.load(args.training_npz, allow_pickle=False) as archive:
        x, y = archive['X'], archive['y']
        meta = json.loads(str(archive['meta']))
    if (data[0]['sampling_rate_hz'] != 200 or meta['fs'] != 200
            or meta['freqs'] != [7., 8., 9.] or meta['session'] != args.session.name
            or meta['phase'] != 'GAZE' or meta['phase_alignment'] != 'estimated_sample_clock_target_cycle'
            or x.shape[1] < 3 or x.shape[2] < 300 or len(meta['trials']) != len(y)):
        raise ValueError('Expected aligned training trials from the same 200 Hz session')
    for name in ('metadata.json', 'events.json'):
        if hashlib.sha256((args.session / name).read_bytes()).hexdigest() != meta['source_sha256'][name]:
            raise ValueError(f'Training archive does not match replay {name}')
    fit = np.array([trial['block'] in (1, 2) for trial in meta['trials']])
    counts = np.bincount(y[fit], minlength=3)
    if np.any(counts < 2):
        raise ValueError('Not enough early trials per direction')
    thresholds = load_thresholds(args.fbcca_config) if args.fbcca_config else load_thresholds()
    collector = ReplayWindows(200, thresholds)
    print('Replaying FBCCA and collecting usable windows', flush=True)
    baseline, _ = run(data, collector)
    trca_votes = {}
    cuts = {}
    profiles = []
    for mask in thresholds:
        windows = [(now, item) for now, item in collector.windows.items()
                   if item is not None and item[0] == mask]
        calibration = [i for i, (now, item) in enumerate(windows) if any(
            e['valid'] and (e['phase'] == 'BASELINE' or (e['phase'] == 'REST' and e['block'] in (1, 2)))
            and e['start_s'] + .15 <= item[2] <= item[3] < e['end_s']
            and now < e['end_s'] for e in events)]
        if len(calibration) < 5:
            continue
        model = TRCA(200, [7, 8, 9], bands=[(6, 45)], notch_hz=50, notch_q=30)
        model.fit(x[fit][:, list(mask), :300], y[fit])
        scorer = PhaseScorer.from_trca(model)
        scores = scorer.score(np.stack([item[1] for _, item in windows]),
                              np.array([item[2] for _, item in windows]))
        cut = max(.05, float(np.quantile(scores[calibration].max(axis=1), .95)))
        cuts[str(mask)] = {'threshold': cut, 'calibration_windows': len(calibration)}
        profiles.append(dict(channels=list(mask), threshold=cut, fbcca_threshold=thresholds[mask],
                             weights=scorer.weights.tolist(), coefficients=scorer.coefficients.tolist()))
        trca_votes.update((now, direction_evidence(score, cut))
                          for (now, _), score in zip(windows, scores))
    held = [dict(e, valid=e['valid'] and (e['block'] >= 3 or e['phase'] == 'SWITCH')) for e in events]
    until = float(data[1][-1])
    result = {'training_counts': counts.tolist(), 'trca_thresholds': cuts,
              'window_votes': len(trca_votes), 'arms': {}}
    for mode in ('baseline', 'fbcca_scaled', 'agreement', 'weighted', 'abstention'):
        rows = baseline if mode == 'baseline' else replay_votes(
            baseline, collector.windows, trca_votes, thresholds, mode)
        metrics = summarize_all_directions(rows, held, until)
        result['arms'][mode] = {**metrics, 'gaze_up': metrics['directions']['UP'],
                                'rest_after_up': rest_metrics(rows, held, until)}
        if mode == 'abstention':
            result['arms'][mode]['vote_sources'] = dict(Counter(
                row['vote_source'] for row in rows if 'vote_source' in row))
        if mode == 'weighted':
            result['sample_weighted_outputs'] = [
                {k: row[k] for k in ('now', 'command', 'vote_scores', 'reason')}
                for row in rows if 'vote_scores' in row and row['command'] == 'UP'][:5]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as report:
        json.dump(result, report, indent=2, allow_nan=False)
    if args.model_out is not None:
        args.model_out.parent.mkdir(parents=True, exist_ok=True)
        with args.model_out.open('x', encoding='utf-8') as model_file:
            json.dump(dict(schema=1, source_session=args.session.name, fs=200, samples=300,
                           frequencies=[7., 8., 9.], fit_trials=counts.tolist(), profiles=profiles),
                      model_file, indent=2, allow_nan=False)
    print(args.out, flush=True)


if __name__ == '__main__':
    main()
