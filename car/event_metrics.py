"""Event metrics against intended-gaze cues, independent of decoder fitting.

Time is measured from held output intervals, never overlapping-window counts.
These labels describe cues, not verified eye position or physiological artifacts.
"""
from collections import Counter
import math
import numpy as np

DIRECTIONS=('UP','LEFT','RIGHT')
EPS=1e-8


def stage(row):
    reason=row.get('reason','')
    if row.get('frontal_stopped') or reason.startswith('frontal'):
        return 'frontal_quality'
    if 'raw centered' in reason:return 'gross_raw_quality'
    if 'artifact' in reason:return 'occipital_quality'
    if reason.startswith('collecting fresh EEG'):return 'window_recollection'
    if reason.startswith('no control intent'):return 'intent_rejection'
    if reason.startswith('confirming'):return 'direction_confirmation'
    if 'direction change' in reason:return 'direction_transition'
    if 'below ' in reason or 'ambiguous' in reason:return 'score_rejection'
    if any(s in reason for s in ('timeout','invalid','clock','slow decoding','flat EEG')):
        return 'data_fault'
    return 'other'


def _intervals(rows,until,max_hold):
    result=[];last_trigger=None
    for i,row in enumerate(rows):
        kind=stage(row)
        if kind in ('frontal_quality','occipital_quality','gross_raw_quality','data_fault'):
            last_trigger=kind
        elif row['command']!='STOP' or row.get('scores') is not None:
            last_trigger=None
        end=min(until,row['now']+max_hold,rows[i+1]['now'] if i+1<len(rows) else until)
        if end>row['now']:
            result.append(dict(start_s=row['now'],end_s=end,command=row['command'],stage=kind,
                               last_trigger=last_trigger if kind=='window_recollection' else None,
                               reason=row.get('reason','')))
    return result


def _clip(intervals,start,end):
    result=[];cursor=start
    for interval in intervals:
        a=max(start,interval['start_s']);b=min(end,interval['end_s'])
        if b<=a:continue
        if a>cursor+EPS:
            result.append(dict(start_s=cursor,end_s=a,command=None,stage='unobserved',reason='unobserved',last_trigger=None))
        result.append({**interval,'start_s':a,'end_s':b})
        cursor=b
    if cursor<end-EPS:
        result.append(dict(start_s=cursor,end_s=end,command=None,stage='unobserved',reason='unobserved',last_trigger=None))
    return result


def _runs(intervals):
    runs=[]
    for part in intervals:
        if runs and runs[-1]['command']==part['command'] and abs(runs[-1]['end_s']-part['start_s'])<EPS:
            runs[-1]['end_s']=part['end_s']
        else:runs.append(dict(start_s=part['start_s'],end_s=part['end_s'],command=part['command']))
    return runs


def _state(command,target):
    if command is None:return 'unknown'
    if command==target:return 'correct'
    if command=='STOP':return 'stop'
    return 'wrong'


def _costs(intervals,start,end,target):
    values=Counter();stages=Counter();triggers=Counter()
    for part in intervals:
        duration=max(0.,min(end,part['end_s'])-max(start,part['start_s']))
        state=_state(part['command'],target)
        values[state]+=duration
        if state=='stop':
            stages[part['stage']]+=duration
            if part['stage']=='window_recollection':triggers[part['last_trigger'] or 'initial_or_unknown']+=duration
    return values,stages,triggers


def _stats(values):
    return dict(median=float(np.median(values)) if values else None,
                p95=float(np.percentile(values,95)) if values else None)


def _summary(trials,dropouts):
    acquired=[t for t in trials if t['stable_onset_s'] is not None]
    onset=_stats([t['stable_onset_s']-t['cue_start_s'] for t in acquired])
    confirmed=_stats([t['stable_confirmed_s']-t['cue_start_s'] for t in acquired])
    values={name:sum(t[name] for t in trials) for name in ('observed_s','correct_s','stop_s','wrong_s','unknown_s')}
    stages=Counter();triggers=Counter();dropout_stages=Counter()
    for t in trials:
        stages.update(t['stop_s_by_stage']);triggers.update(t['recollection_s_by_last_trigger'])
    for event in dropouts:dropout_stages.update(event['stop_s_by_stage'])
    return dict(trials=len(trials),acquired_trials=len(acquired),never_acquired_trials=len(trials)-len(acquired),
                **values,correct_fraction=values['correct_s']/values['observed_s'] if values['observed_s'] else None,
                latency_onset_median_s=onset['median'],latency_onset_p95_s=onset['p95'],
                latency_confirmed_median_s=confirmed['median'],latency_confirmed_p95_s=confirmed['p95'],
                dropouts=len(dropouts),unrecovered_dropouts=sum(e['status']=='censored' for e in dropouts),
                dropout_observed_span_s=sum(e['observed_span_s'] for e in dropouts),
                dropout_noncorrect_s=sum(e['noncorrect_s'] for e in dropouts),
                longest_correct_run_s=max((t['longest_correct_run_s'] for t in trials),default=0.),
                stop_s_by_stage=dict(stages),recollection_s_by_last_trigger=dict(triggers),
                dropout_stop_s_by_stage=dict(dropout_stages))


def analyze(rows,exposures,*,observed_until,dwell=.4,settling=.75,max_hold=.5):
    """Output timestamps are availability times; cues never influence decoding.

    A recovered dropout ends at stable-run ONSET, verified retrospectively after
    dwell. Its span includes unsuccessful brief correct attempts; noncorrect_s
    excludes those attempts. Unresolved events are censored at cue/observation end.
    """
    if not all(math.isfinite(x) for x in (observed_until,dwell,settling,max_hold)) or dwell<=0 or settling<0 or max_hold<=0:
        raise ValueError('invalid event metric settings')
    previous=-math.inf
    for row in rows:
        if not math.isfinite(row['now']) or row['now']<=previous or row['command'] not in (*DIRECTIONS,'STOP'):
            raise ValueError('decision times must be finite and strictly ordered, with valid commands')
        previous=row['now']
    previous=-math.inf
    for e in exposures:
        a,b=e['start_s'],e['end_s']
        if not math.isfinite(a) or not math.isfinite(b) or b<=a or a<previous-EPS:
            raise ValueError('exposures must be finite, ordered and nonoverlapping')
        previous=b
    intervals=_intervals(rows,observed_until,max_hold)
    trials=[];dropouts=[];wrong=[];excluded=0
    for index,e in enumerate(exposures):
        if not e.get('valid',False):
            excluded+=1;continue
        phase=e['phase'];target=e['target']
        center=phase=='BASELINE' or (phase=='REST' and e.get('trial',0)==0)
        if not ((phase in ('GAZE','SWITCH') and target in DIRECTIONS) or (center and target=='REST')):continue
        expected='STOP' if center else target
        end=max(e['start_s'],min(e['end_s'],observed_until))
        start=min(end,e['start_s']+(settling if phase!='SWITCH' else 0.))
        parts=_clip(intervals,start,end);runs=_runs(parts)
        correct=[r for r in runs if r['command']==expected]
        stable=[r for r in correct if r['end_s']-r['start_s']>=dwell-EPS]
        values,stages,triggers=_costs(parts,start,end,expected)
        preceding=exposures[index-1] if index else None
        transition=bool(phase=='SWITCH' and preceding and preceding.get('valid')
                        and preceding['phase']=='SWITCH' and preceding['target']!=target
                        and abs(preceding['end_s']-e['start_s'])<EPS)
        identity=dict(exposure=index,trial=e.get('trial',0),block=e.get('block',0),phase=phase,target=target)
        trial=dict(**identity,cue_start_s=e['start_s'],evaluation_start_s=start,evaluation_end_s=end,
                   observed_s=end-start,observation_truncated=observed_until<e['end_s']-EPS,
                   stable_onset_s=stable[0]['start_s'] if stable else None,
                   stable_confirmed_s=stable[0]['start_s']+dwell if stable else None,
                   longest_correct_run_s=max((r['end_s']-r['start_s'] for r in correct),default=0.),
                   **{name+'_s':values[name] for name in ('correct','stop','wrong','unknown')},
                   stop_s_by_stage=dict(stages),recollection_s_by_last_trigger=dict(triggers),
                   switch_transition=transition,previous_target=preceding['target'] if transition else None,
                   previous_direction_s=sum(p['end_s']-p['start_s'] for p in parts
                                            if transition and p['command']==preceding['target']))
        trials.append(trial)
        for run in runs:
            if _state(run['command'],expected)=='wrong':
                wrong.append(dict(**identity,**run,duration_s=run['end_s']-run['start_s'],
                                  previous_direction_carryover=transition and run['command']==preceding['target']))
        if phase=='GAZE':
            for number,run in enumerate(stable):
                lost=run['end_s']
                if lost>=end-EPS:continue
                recovery=stable[number+1]['start_s'] if number+1<len(stable) else None
                finish=recovery if recovery is not None else end
                cost,why,_=_costs(parts,lost,finish,expected)
                dropouts.append(dict(**identity,start_s=lost,end_s=finish,
                    status='recovered' if recovery is not None else 'censored',
                    recovery_onset_s=recovery,recovery_confirmed_s=recovery+dwell if recovery is not None else None,
                    observed_span_s=finish-lost,noncorrect_s=cost['stop']+cost['wrong']+cost['unknown'],
                    stop_s=cost['stop'],wrong_s=cost['wrong'],unknown_s=cost['unknown'],stop_s_by_stage=dict(why)))
    groups={'gaze':lambda t:t['phase']=='GAZE',
            'validation_gaze':lambda t:t['phase']=='GAZE' and t['block']==3,
            'fit_gaze':lambda t:t['phase']=='GAZE' and t['block'] in (1,2),
            'switch_changes':lambda t:t['phase']=='SWITCH' and t['switch_transition'],
            'switch_initial':lambda t:t['phase']=='SWITCH' and not t['switch_transition'],
            'center':lambda t:t['target']=='REST'}
    for direction in DIRECTIONS:
        groups['gaze_'+direction.lower()]=lambda t,d=direction:t['phase']=='GAZE' and t['target']==d
    summary={}
    for name,select in groups.items():
        selected=[t for t in trials if select(t)];ids={t['exposure'] for t in selected}
        summary[name]=_summary(selected,[e for e in dropouts if e['exposure'] in ids])
    switches=[]
    for t in trials:
        if not t['switch_transition']:continue
        switches.append(dict(exposure=t['exposure'],trial=t['trial'],block=t['block'],phase=t['phase'],target=t['target'],
            start_s=t['cue_start_s'],end_s=t['evaluation_end_s'],previous_target=t['previous_target'],
            previous_direction_s=t['previous_direction_s'],stable_onset_s=t['stable_onset_s'],
            stable_confirmed_s=t['stable_confirmed_s'],status='stable' if t['stable_onset_s'] is not None else 'censored',
            latency_onset_s=t['stable_onset_s']-t['cue_start_s'] if t['stable_onset_s'] is not None else None,
            latency_confirmed_s=t['stable_confirmed_s']-t['cue_start_s'] if t['stable_confirmed_s'] is not None else None))
    return dict(settings=dict(dwell_s=dwell,hold_settling_s=settling,max_decision_hold_s=max_hold,
                              observed_until_s=observed_until),summary=summary,trials=trials,
                excluded_exposures=excluded,events=dict(dropouts=dropouts,wrong_directions=wrong,switch_transitions=switches))
