"""Fit only bounded CH4 thresholds; evaluate untouched prompted actions separately."""
import numpy as np

from car.mains_filter import MainsFilter
from car.quality_gate import FrontalStop


def guard_trace(values, config):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError('finite CH4 vector required')
    guard, notch = FrontalStop(200, **config), MainsFilter(200)
    rows = []
    recover_until = 0.
    for start in range(0, len(values), 40):
        block = values[start:start+40]
        end = (start+len(block))/200
        event = guard.process(notch.process(block[None])[0])
        # Include the fresh 1.5 s recognition window after a protected block.
        if event is not None:
            recover_until = end+1.5
        rows.append((len(block)/200, event is not None, end < recover_until))
    return rows


def assess_guard(normal, actions, config):
    traces = [guard_trace(x, config) for x in normal]
    duration = sum(dt for trace in traces for dt, _, _ in trace)
    loss = sum(dt for trace in traces for dt, stopped, recovering in trace if stopped or recovering)
    hits = sum(any(stopped for _, stopped, _ in guard_trace(x, config)) for x in actions)
    fraction = loss/duration if duration else 1.
    return dict(normal_seconds=duration, normal_loss_fraction=fraction,
                actions=len(actions), actions_detected=hits,
                passed=bool(duration >= 20 and len(actions) >= 4
                            and hits == len(actions) and fraction <= .10))


def fit_guard(normal, actions):
    if len(actions) < 6 or sum(len(x) for x in normal) < 6000:
        return dict(accepted=False, reason='need >=30 s normal and 6 prompted actions')
    candidates = []
    for threshold in (120., 150., 180., 210., 240., 270., 300.):
        config = dict(threshold=threshold, window=.4, release_ratio=.6, quiet_seconds=.4)
        metrics = assess_guard(normal, actions, config)
        if metrics['passed']:
            candidates.append((metrics['normal_loss_fraction'], threshold, config, metrics))
    if not candidates:
        return dict(accepted=False, reason='normal/action separation inadequate; check contact or recollect')
    _, _, config, metrics = min(candidates, key=lambda x: x[:2])
    return dict(accepted=True, config=config, training=metrics)


def assess_recording(times, values, events, block, config):
    """Continuous-state metrics; labels only select evaluation intervals."""
    selected = [e for e in events if e['valid'] and e['block']==block
                and e['phase'] in ('GAZE','BASELINE','BLINK')]
    normal = [e for e in selected if e['phase'] != 'BLINK']
    actions = [e for e in selected if e['phase'] == 'BLINK']
    guard, notch = FrontalStop(200, **config), MainsFilter(200)
    detected = set()
    protected_seconds = np.zeros(len(actions))
    duration = loss = 0.
    recover_until = -np.inf
    if not selected:
        return dict(passed=False, normal_seconds=0., normal_loss_fraction=1., actions=0, actions_detected=0)
    # Training metrics stop before validation begins. History before this block
    # warms filters exactly as it does during continuous decoder replay.
    last = max(e['end_s'] for e in selected)
    times, values = np.asarray(times), np.asarray(values)
    for start in range(0, len(times), 40):
        t, x = times[start:start+40], values[start:start+40]
        if not len(t) or t[0] >= last:
            break
        if not np.isfinite(x).all() or not np.isfinite(t).all():
            guard.reset(); notch.reset()
            continue
        was_active = guard.active
        event = guard.process(notch.process(x[None])[0])
        end = float(t[-1])+1/200
        if event is not None:
            recover_until = end+1.5
        for e in normal:
            overlap = max(0., min(end,e['end_s'])-max(float(t[0]),e['start_s']))
            duration += overlap
            if event is not None or end < recover_until:
                loss += overlap
        if event is not None:
            for i,e in enumerate(actions):
                protected_seconds[i] += max(0.,min(end,e['end_s'])-max(float(t[0]),e['start_s']))
        if event is not None and not was_active:
            onset = float(t[min(event['sample_index'],len(t)-1)])
            for i,e in enumerate(actions):
                if e['start_s'] <= onset < e['end_s']:
                    detected.add(i)
    fraction = loss/duration if duration else 1.
    return dict(normal_seconds=duration, normal_loss_fraction=fraction,
                actions=len(actions), actions_detected=len(detected),
                action_details=[dict(trial=e['trial'], new_onset_detected=i in detected,
                                     protected_fraction=min(1.,protected_seconds[i]/(e['end_s']-e['start_s'])))
                                for i,e in enumerate(actions)],
                passed=bool(duration>=20 and len(actions)>=4 and len(detected)==len(actions) and fraction<=.10))


def fit_recording(times, values, events):
    candidates = []
    diagnostics = []
    for threshold in (120.,150.,180.,210.,240.,270.,300.):
        config = dict(threshold=threshold,window=.4,release_ratio=.6,quiet_seconds=.4)
        metrics = assess_recording(times,values,events,1,config)
        diagnostics.append(dict(config=config,training=metrics))
        if metrics['passed'] and metrics['actions']>=6:
            candidates.append((metrics['normal_loss_fraction'],threshold,config,metrics))
    if not candidates:
        return dict(accepted=False,reason='normal/action separation inadequate; inspect candidate/action details before recollecting',
                    candidates=diagnostics)
    _,_,config,metrics = min(candidates,key=lambda x:x[:2])
    return dict(accepted=True,config=config,training=metrics,candidates=diagnostics)
