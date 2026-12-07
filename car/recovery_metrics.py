"""Forward continuity and post-cue stop metrics for recovery experiments."""
from collections import Counter
import numpy as np
from car.event_metrics import _intervals, _clip, _runs

def rest_metrics(rows, exposures, until):
    intervals = _intervals(rows, until, .5)
    trials = []
    for i, e in enumerate(exposures):
        if (i == 0 or not e.get('valid') or e['phase'] != 'REST'
                or exposures[i-1]['phase'] != 'GAZE' or exposures[i-1]['target'] != 'UP'
                or not exposures[i-1].get('valid')):
            continue
        start, end = e['start_s'], min(e['end_s'], until)
        parts = _clip(intervals, start, end)
        stable = [r for r in _runs(parts) if r['command'] == 'STOP' and r['end_s']-r['start_s'] >= .4-1e-8]
        trials.append(dict(trial=e['trial'], block=e['block'],
                           up_s=sum(p['end_s']-p['start_s'] for p in parts if p['command']=='UP'),
                           stop_onset_s=stable[0]['start_s']-start if stable else None))
    delays = [t['stop_onset_s'] for t in trials if t['stop_onset_s'] is not None]
    return dict(trials=trials, up_s=sum(t['up_s'] for t in trials),
                stop_onset_median_s=float(np.median(delays)) if delays else None,
                stop_onset_max_s=max(delays) if delays else None,
                no_stable_stop=sum(t['stop_onset_s'] is None for t in trials))


def forward_diagnostics(rows, report, exposures, until):
    reasons = Counter()
    intervals = _intervals(rows, until, .5)
    for e in exposures:
        if not e.get('valid') or e['phase'] != 'GAZE' or e['target'] != 'UP':
            continue
        for part in _clip(intervals, e['start_s']+.75, min(e['end_s'], until)):
            if part['command'] == 'STOP':
                reasons[part['reason']] += part['end_s']-part['start_s']
    losses = Counter()
    for event in report['events']['dropouts']:
        if event['target'] == 'UP':
            row = next(r for r in rows if abs(r['now']-event['start_s']) < 1e-7)
            losses[row['reason']] += 1
    return dict(stop_seconds_by_reason=dict(reasons), dropout_start_reasons=dict(losses))
