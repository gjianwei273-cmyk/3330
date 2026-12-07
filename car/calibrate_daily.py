"""Fit daily templates/thresholds and validate with the actual streaming decoder.

python -m car.calibrate_daily SESSION_DIRECTORY
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import linalg, signal

from car.compare_candidates import load, probe, run
from car.daily_frontal import assess_recording, fit_recording
from car.daily_protocol import check_attempt
from car.event_metrics import analyze
from car.intent_gate import fit_threshold
from car.mains_filter import MainsFilter
from car.practical_fbcca import Decoder
from car.three_target_protocol import DIRECTIONS
from car.trca_vote_model import PhaseScorer, harmonics


def fit_phase(x, y):
    """Single-component TRCA, same filtering and ridge as the frozen model."""
    x, y = np.asarray(x, float), np.asarray(y)
    if (x.ndim != 3 or x.shape[2] != 300 or x.shape[1] not in (1, 2, 3)
            or y.shape != (len(x),) or not np.isfinite(x).all()
            or any(np.sum(y == k) < 2 for k in range(3))):
        raise ValueError('need aligned finite trials for each direction')
    notch = signal.iirnotch(50/(200/2), 30)
    band = signal.butter(4, [6/(200/2), 45/(200/2)], btype='bandpass')
    clean = signal.filtfilt(*notch, x, axis=-1, padlen=9)
    clean = signal.filtfilt(*band, clean, axis=-1, padlen=27)
    clean -= clean.mean(axis=-1, keepdims=True)
    weights, coefficients = [], []
    for k, hz in enumerate((7., 8., 9.)):
        trials = clean[y == k]
        within = np.einsum('nct,ndt->cd', trials, trials)
        total = trials.sum(axis=0)
        between = total @ total.T-within
        ridge = 1e-6*np.trace(within)/x.shape[1]+1e-12
        _, vectors = linalg.eigh(between, within+ridge*np.eye(x.shape[1]))
        w = vectors[:, -1:]
        weights.append(w)
        template = (w.T @ trials.mean(axis=0)).T
        coefficients.append(np.linalg.lstsq(harmonics(hz, np.arange(300)/200), template, rcond=None)[0])
    return PhaseScorer(weights, coefficients)


def extract(data):
    meta, _, times, eeg, events = data
    if not meta.get('daily_calibration'):
        raise ValueError('need a labelled daily calibration archive; legacy logs have no blink labels')
    if meta.get('simulated') or meta.get('practice'):
        raise ValueError('need real EEG, not rehearsal')
    if (meta.get('sampling_rate_hz') != 200 or meta.get('channel_labels') != ['O1','Oz','O2','FPz']
            or not meta.get('closed') or meta.get('stop_reason') != 'complete'):
        raise ValueError('need complete 200 Hz recording with CH1=O1 CH2=Oz CH3=O2 CH4=FPz')
    groups = {b:dict(gaze=[], quiet=[], blink=[], normal=[]) for b in (1, 2)}
    for e in events:
        if not e['valid'] or e['block'] not in groups or e['phase'] not in ('GAZE','BASELINE','BLINK'):
            continue
        lo, hi = np.searchsorted(times, [e['start_s'], e['end_s']])
        t, x = times[lo:hi], eeg[:, lo:hi]
        problem = check_attempt(t, x, e['phase'])
        if problem:
            raise ValueError(f"trial {e['trial']}: {problem}; recollect failed attempts")
        group = groups[e['block']]
        if e['phase'] == 'BLINK':
            group['blink'].append(x[3])
            continue
        group['normal'].append(x[3])
        cleaned = MainsFilter(200).process(x)
        if e['phase'] == 'GAZE':
            # All three integer-Hz frequencies have a common phase at integer seconds.
            start = np.ceil(e['start_s']+.75)
            index = np.searchsorted(times, start)
            if index+300 > hi or abs(times[index]-start) > .0075:
                raise ValueError('gaze trial lacks a phase-aligned 1.5 second window')
            group['gaze'].append((DIRECTIONS.index(e['target']), eeg[:, index:index+300],
                                  float(times[index]), e['trial'], cleaned[:, index-lo:index-lo+300]))
        else:
            for start in np.arange(e['start_s']+.75, e['end_s']-1.5, 1.5):
                index = np.searchsorted(times, start)
                if index+300 <= hi:
                    group['quiet'].append((eeg[:, index:index+300], float(times[index]),
                                           cleaned[:, index-lo:index-lo+300]))
    for block, count, blink_count in ((1, 8, 6), (2, 3, 4)):
        g = groups[block]
        counts = [sum(row[0] == k for row in g['gaze']) for k in range(3)]
        ids = [row[3] for row in g['gaze']]
        if min(counts) < count or len(ids) != len(set(ids)) or len(g['quiet']) < 12 or len(g['blink']) < blink_count:
            raise ValueError(f'insufficient independent trials in block {block}: {counts}; need {count}/direction')
    return groups


def accept_recognition(metrics, rest_motion_fraction):
    gaze = metrics['gaze']
    return bool(gaze['observed_s'] > 0 and gaze['correct_fraction'] is not None
                and gaze['correct_fraction'] >= .40
                and gaze['wrong_s']/gaze['observed_s'] <= .10
                and rest_motion_fraction <= .05
                and all(v['trials'] >= 3 and v['acquired_trials'] >= 2 for v in metrics['directions'].values()))


def fit_profiles(group):
    raw = np.array([r[1] for r in group['gaze']])
    y = np.array([r[0] for r in group['gaze']])
    # Use the measured start's fractional remainder to remove <=one sample of phase error.
    starts = np.array([r[2] for r in group['gaze']])
    result = []
    scorer_fb = Decoder(200)
    # Export only the mask exercised by held-out validation. Reduced-channel
    # fallback would require independent validation for each additional mask.
    for mask in ((0, 1, 2),):
        phase = fit_phase(raw[:, list(mask)], y)
        # Fit projected harmonic coefficients against absolute times per trial.
        clean = signal.filtfilt(*phase.notch, raw[:, list(mask)], axis=-1, padlen=9)
        clean = signal.filtfilt(*phase.bandpass, clean, axis=-1, padlen=27)
        for k, hz in enumerate((7., 8., 9.)):
            ids = np.flatnonzero(y == k)
            designs = harmonics(hz, starts[ids, None]+phase.times)
            projected = np.einsum('ck,nct->ntk', phase.weights[k], clean[ids])
            phase.coefficients[k] = np.linalg.lstsq(designs.reshape(-1, 6), projected.reshape(-1, 1), rcond=None)[0]
        intent = probe(200, 1.5, mask)
        def features(window):
            cleaned = window[list(mask)]
            scores = np.asarray(scorer_fb.scores(cleaned))
            background = max(intent.measure(cleaned, scores)['background_scores'])
            return scores, background
        target = [features(r[4]) for r in group['gaze']]
        quiet = [features(r[2]) for r in group['quiet']]
        try:
            fb = fit_threshold([s[label]-bg for (s,bg),label in zip(target,y)],
                               [max(s)-bg for s,bg in quiet],
                               [r[3] for r in group['gaze']], .85)['threshold']
        except ValueError:
            if mask == (0,1,2):
                raise ValueError('today target/background evidence inadequate; check contacts and recollect')
            continue
        negative = phase.score(np.array([r[0][list(mask)] for r in group['quiet']]),
                               np.array([r[1] for r in group['quiet']]))
        threshold = max(.05, float(np.quantile(negative.max(axis=1), .95)))
        result.append(dict(channels=list(mask), threshold=min(1., threshold), fbcca_threshold=fb,
                           weights=phase.weights.tolist(), coefficients=phase.coefficients.tolist()))
    return result


def calibrate(data):
    groups = extract(data)
    guard = fit_recording(data[2], data[3][3], data[4])
    report = dict(accepted=False, guard_fit=guard,
                  label_limit='Prompted gaze/blink actions, not verified eye position or physiological blink labels.')
    legacy_guard = dict(threshold=150., window=.4, release_ratio=.6, quiet_seconds=.4)
    # A rejected CH4 fit must not hide whether the independent recognition data
    # are useful. Diagnostic replay uses the original protection, never a rejected
    # candidate and never exports a model based on this fallback.
    guard_config = guard.get('config', legacy_guard)
    report.update(recognition_guard_config=guard_config,
                  recognition_is_diagnostic=not guard['accepted'])
    held_guard = assess_recording(data[2], data[3][3], data[4], 2, guard_config)
    report['guard_validation'] = held_guard
    report['legacy_guard_validation'] = assess_recording(data[2], data[3][3], data[4], 2,
        legacy_guard)
    try:
        profiles = fit_profiles(groups[1])
    except ValueError as error:
        report['reason'] = f'recognition fitting failed: {error}'
        return report, None
    thresholds = {tuple(p['channels']):p['fbcca_threshold'] for p in profiles}
    models = {tuple(p['channels']):(PhaseScorer(p['weights'],p['coefficients']),p['threshold']) for p in profiles}
    from car.run_trca_vote_preview import AgreementDecoder
    class Recorded(AgreementDecoder):
        def ingest(self, eeg, timestamps, now):
            return self.ingest_relative(eeg, timestamps, now)
    decoder = Recorded(200, thresholds, models, frontal_guard=True, frontal_config=guard_config)
    # Replay streaming state through all samples; only block 2 contributes validation.
    rows, _ = run(data, decoder)
    # ReplayWindows' floating arange may repeat its explicit terminal timestamp.
    # Keep the final publication at a timestamp, and never score beyond recording.
    until = float(data[1][-1])
    by_time = {row['now']:row for row in rows if row['now'] <= until}
    rows = [by_time[t] for t in sorted(by_time)]
    held = [dict(e, valid=e['valid'] and e['block']==2) for e in data[4]]
    validation = analyze(rows, held, observed_until=until)
    metrics = dict(gaze=validation['summary']['gaze'],
                   directions={d:validation['summary']['gaze_'+d.lower()] for d in DIRECTIONS},
                   trials=validation['trials'])
    center = validation['summary']['center']
    rest_fraction = center['wrong_s']/center['observed_s'] if center['observed_s'] else 1.
    report.update(recognition_validation=metrics, rest_motion_fraction=rest_fraction,
                  fit_counts=[sum(r[0]==k for r in groups[1]['gaze']) for k in range(3)],
                  validation_counts=[sum(r[0]==k for r in groups[2]['gaze']) for k in range(3)])
    report['accepted'] = guard['accepted'] and held_guard['passed'] and accept_recognition(metrics, rest_fraction)
    if not report['accepted']:
        report['reason'] = 'independent validation failed; model not exported; inspect report before a new recording'
        return report, None
    meta = data[0]
    bundle = dict(schema=1, kind='daily-trca-vote', fs=200, samples=300, frequencies=[7.,8.,9.],
                  accepted=True, simulated=False, calibration_date=meta['calibration_date'],
                  channel_labels=meta['channel_labels'], display_os_hz=meta['display_os_hz'],
                  windowed=meta['windowed'], vsync_requested=meta['vsync_requested'],
                  profiles=profiles, frontal_config=guard['config'], validation=report)
    return report, bundle


def load_daily(path, *, today=None):
    profile = json.loads(Path(path).read_text(encoding='utf-8'))
    if profile.get('kind') != 'daily-trca-vote' or not profile.get('accepted') or profile.get('simulated'):
        raise ValueError('daily profile has not passed real-data validation')
    today = today or datetime.now().date().isoformat()
    if profile.get('calibration_date') != today:
        raise ValueError('daily profile date differs from today; recalibrate')
    if (profile.get('channel_labels') != ['O1','Oz','O2','FPz']
            or not profile.get('validation',{}).get('accepted')):
        raise ValueError('invalid daily profile validation or wiring')
    config = profile.get('frontal_config', {})
    if (set(config) != {'threshold','window','release_ratio','quiet_seconds'}
            or not 120 <= config['threshold'] <= 300
            or (config['window'],config['release_ratio'],config['quiet_seconds']) != (.4,.6,.4)):
        raise ValueError('invalid daily frontal configuration')
    thresholds = {tuple(p['channels']):float(p['fbcca_threshold']) for p in profile['profiles']}
    if any(not np.isfinite(t) or not 0 <= t <= 2 for t in thresholds.values()):
        raise ValueError('invalid daily FBCCA thresholds')
    from car.run_trca_vote_preview import load_profiles
    return profile, thresholds, load_profiles(thresholds, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    args = parser.parse_args(argv)
    report_path = args.session/'daily_report.json'
    profile_path = args.session/'daily_profile.json'
    if report_path.exists() or profile_path.exists():
        raise SystemExit('Daily output already exists; preserve previous validation results.')
    data = load(args.session)
    try:
        report, bundle = calibrate(data)
    except ValueError as error:
        report, bundle = dict(accepted=False, reason=str(error)), None
    hashes = {name:hashlib.sha256((args.session/name).read_bytes()).hexdigest()
              for name in ('metadata.json','events.json','samples.csv')}
    report['source_sha256'] = hashes
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    if bundle is None:
        print(f'NOT ACCEPTED: {report.get("reason")}\nReport: {report_path}')
        return False
    bundle['source_sha256'] = hashes
    bundle['source_session'] = args.session.name
    profile_path.write_text(json.dumps(bundle, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    print(f'Validated daily profile: {profile_path}')
    print(f'.\\.venv\\Scripts\\python.exe -m car.run_trca_vote_preview --windowed --frontal-guard --daily-profile "{profile_path}"')
    return True


if __name__ == '__main__':
    raise SystemExit(0 if main() else 2)
