"""Experimental offline arms only; never modifies the frozen live controller."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
from car.practical_fbcca import Decoder,DirectionGate,SafeOutput,STALE
from car.intent_gate import IntentGate,fit_threshold
from car.benchmark_baseline import verify_sources,check_output,PROFILE
from car.event_metrics import analyze


def probe(fs,window,mask):
    return IntentGate(dict(schema=1,kind='target-background-contrast',sampling_rate_hz=fs,
        window_samples=round(fs*window),eeg_channels=list(mask),mains_frequency=50.,mains_q=20.,threshold=0.))


class AdaptiveDecoder:
    """Signal-quality exclusion, not EOG/ECG or intentional blink recognition.

    FPz never enters scoring or triggers STOP. Each occipital channel is checked
    independently with baseline quality limits; contaminated windows are not used.
    No usable/calibrated channels still means STOP, never hold old movement.
    """
    def __init__(self,fs,thresholds=None,window=1.5):
        self.fs=fs;self.thresholds=thresholds;self.window=window
        self.channels=[Decoder(fs,window=window,eeg_channels=(c,)) for c in range(3)]
        for d in self.channels:d.scores=lambda x:[0.,0.,0.]
        self.scorer=Decoder(fs,window=window);self.gate=DirectionGate();self.mask=()
        self.probes={m:probe(fs,window,m) for n in (1,2,3) for m in itertools.combinations(range(3),n)}
        self.evidence={};self.sample_span=None;self.collect_subsets=False
        self.channel_results=[]

    def select_mask(self, healthy):
        return tuple(healthy)

    def intent_threshold(self, mask):
        return self.thresholds[mask]

    def ingest(self,eeg,timestamps,now):
        self.evidence={};healthy=[];results=[]
        for c,d in enumerate(self.channels):
            result=d.ingest(eeg,timestamps,now)
            results.append(result)
            if result is not None and result.get('scores') is not None:healthy.append(c)
        self.channel_results=results
        if all(result is None for result in results):return None
        mask=self.select_mask(healthy)
        if mask!=self.mask:self.gate.reset();self.mask=mask
        detail=dict(active_channels=[c+1 for c in mask])
        if not mask:return dict(command='STOP',reason='no healthy occipital window',scores=None,**detail)
        stamps=[np.asarray(self.channels[c].sample_times) for c in mask]
        if any(not np.array_equal(stamps[0],s) for s in stamps[1:]):
            self.gate.reset();return dict(command='STOP',reason='unaligned channel windows',scores=None,**detail)
        self.sample_span=(float(stamps[0][0]),float(stamps[0][-1]))
        # Calibration may examine every available subset, without target labels.
        subsets=[s for n in range(1,len(mask)+1) for s in itertools.combinations(mask,n)] if self.collect_subsets else [mask]
        for subset in subsets:
                data=np.array([np.asarray(self.channels[c].filtered_values)[:,c] for c in subset])
                scores=self.scorer.scores(data)
                self.evidence[subset]=(scores,self.probes[subset].measure(data,scores))
        scores,evidence=self.evidence[mask]
        if self.thresholds is not None:
            if mask not in self.thresholds:
                self.gate.reset();return dict(command='STOP',reason='uncalibrated channel mask',scores=scores,**detail)
            if evidence['intent_contrast']<self.intent_threshold(mask):
                self.gate.reset();return dict(command='STOP',reason='no control intent: candidate threshold',scores=scores,**detail)
        return {**self.gate.update(scores),**evidence,**detail}


def load(session):
    metadata=json.loads((session/'metadata.json').read_text())
    if not metadata.get('closed') or metadata.get('stop_reason')!='complete' or metadata.get('simulated') or metadata.get('practice'):
        raise ValueError('complete real archive required')
    with (session/'samples.csv').open(newline='') as f:raw=list(csv.DictReader(f))
    receipt=np.array([float(r['receipt_s']) for r in raw]);times=np.array([float(r['sample_s']) for r in raw])
    eeg=np.array([[float(r[f'ch{i}_uv']) for r in raw] for i in (1,2,3,4)])
    if not np.isfinite(receipt).all() or not np.isfinite(times).all() or np.any(np.diff(receipt)<0):raise ValueError('invalid timestamps')
    exposures=json.loads((session/'events.json').read_text())['exposures']
    return metadata,receipt,times,eeg,exposures


def run(data,decoder,collect=False):
    metadata,receipt,times,eeg,exposures=data
    output=SafeOutput();rows=[];training={};cursor=0
    starts=np.array([e['start_s'] for e in exposures])
    p=probe(metadata['sampling_rate_hz'],1.,(0,1,2)) if collect and not isinstance(decoder,AdaptiveDecoder) else None
    for now in [*np.arange(receipt[0]+.2,receipt[-1],.2),float(receipt[-1])]:
        if isinstance(decoder,AdaptiveDecoder):
            index=int(np.searchsorted(starts,now,side='right'))-1
            e=exposures[index] if index>=0 else {}
            # Only extra, stateless subset feature extraction is restricted to
            # fitting exposures. Full-mask runtime scores never use cue labels.
            decoder.collect_subsets=bool(collect and e.get('valid') and
                (e.get('phase')=='BASELINE' or (e.get('phase')=='GAZE' and e.get('block') in (1,2)))
                and now>=e['start_s']+decoder.window+.75)
        if output.last_decision_at is not None and output.decision['command']!='STOP' and output.last_decision_at+STALE<now-1e-9:
            deadline=float(np.nextafter(output.last_decision_at+STALE,np.inf));output.tick(deadline)
            rows.append(dict(now=deadline,**output.decision))
        end=int(np.searchsorted(receipt,now,side='right'))
        decision=decoder.ingest(eeg[:,cursor:end],times[cursor:end],float(now));cursor=end
        if decision is not None:output.publish(decision,float(now))
        output.tick(float(now));rows.append(dict(now=float(now),**output.decision))
        if not collect:continue
        if isinstance(decoder,AdaptiveDecoder):
            evidence=decoder.evidence;span=decoder.sample_span
        else:
            evidence={};span=None
            if decision and decision.get('scores') is not None:
                window=np.asarray(decoder.filtered_values).T[:3]
                evidence[(0,1,2)]=(decision['scores'],p.measure(window,decision['scores']))
                span=(decoder.sample_times[0],decoder.sample_times[-1])
        index=int(np.searchsorted(starts,now,side='right'))-1
        if index<0 or span is None:continue
        e=exposures[index]
        if not e['valid'] or now>=e['end_s'] or span[0]<e['start_s']+.75 or span[1]>=e['end_s']:continue
        label='center' if e['phase']=='BASELINE' else 'target' if e['phase']=='GAZE' and e['block'] in (1,2) else None
        if label:
            for mask,(_,v) in evidence.items():training.setdefault(mask,[]).append((label,e['trial'],v['intent_contrast']))
    return rows,training


def fit(training):
    thresholds={};details={}
    for mask,values in training.items():
        target=[v for v in values if v[0]=='target'];center=[v[2] for v in values if v[0]=='center']
        try:
            fitted=fit_threshold([v[2] for v in target],center,[v[1] for v in target],.95)
            thresholds[mask]=fitted['threshold'];details[str(mask)]=fitted
        except ValueError:
            if len(target)>=2 and len(center)>=2:
                from collections import Counter
                counts=Counter(v[1] for v in target)
                retained=sum(1/(len(counts)*counts[v[1]]) for v in target if v[2]>=0.)
                thresholds[mask]=0.
                details[str(mask)]=dict(threshold=0.,target_retention=retained,
                    center_acceptance=float(np.mean(np.asarray(center)>=0)),target_windows=len(target),
                    requested_retention=.95,note='95% infeasible; zero threshold maximizes retention within allowed nonnegative range')
            else:details[str(mask)]=dict(disabled='insufficient fitting data')
    return thresholds,details


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('session',type=Path);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args(argv);check_output(args.session,args.out);frozen=verify_sources();data=load(args.session);fs=data[0]['sampling_rate_hz']
    common=dict(eeg_channels=(0,1,2),blink_channel=3,blink_recovery='auto')
    print('Fitting 1-second and channel-mask candidate thresholds on initial center/blocks1-2 only...',flush=True)
    _,train=run(data,Decoder(fs,window=1.,**common),collect=True);short_threshold,short_fit=fit(train)
    print('1-second fitting complete; fitting available channel subsets...',flush=True)
    _,train=run(data,AdaptiveDecoder(fs),collect=True);adaptive_threshold,adaptive_fit=fit(train)
    print('Channel-subset fitting complete.',flush=True)
    if (0,1,2) not in short_threshold:raise ValueError('insufficient one-second calibration')
    short_profile=probe(fs,1.,(0,1,2)).profile;short_profile['threshold']=short_threshold[(0,1,2)]
    decoders={'baseline':Decoder(fs,window=1.5,intent_gate=IntentGate.load(PROFILE),**common),
              'window_1s':Decoder(fs,window=1.,intent_gate=IntentGate(short_profile),**common),
              'adaptive_channels':AdaptiveDecoder(fs,adaptive_threshold)}
    args.out.mkdir(parents=True)
    reports={}
    for name,decoder in decoders.items():
        print('Evaluating '+name,flush=True);rows,_=run(data,decoder)
        report=analyze(rows,data[4],observed_until=float(data[1][-1]));reports[name]=report
        (args.out/(name+'.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        with (args.out/(name+'.jsonl')).open('w',encoding='utf-8') as f:
            for row in rows:f.write(json.dumps(row,allow_nan=False)+'\n')
    old=Path('results/baseline_d2e616a_20261129/decisions.jsonl')
    if old.exists():
        previous=[json.loads(s) for s in old.read_text().splitlines()]
        current=[json.loads(s) for s in (args.out/'baseline.jsonl').read_text().splitlines()]
        if [(r['now'],r['command']) for r in previous]!=[(r['now'],r['command']) for r in current]:raise ValueError('baseline engine mismatch')
    if frozen!=verify_sources():raise ValueError('frozen source changed')
    config=dict(baseline_commit='d2e616a',frozen_sources=frozen,short_profile=short_profile,
        analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        short_fit=short_fit,adaptive_fit=adaptive_fit,
        source_sha256={p:hashlib.sha256((args.session/p).read_bytes()).hexdigest() for p in ('samples.csv','metadata.json','events.json')},
        note='Exploratory same-session comparison; no live promotion. Adaptive masks need separate calibration; FPz excluded in all arms.')
    (args.out/'configuration.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    lines=['# 三组离线对照','', '基线 d2e616a 保持不变。第三组=1.5秒，逐后枕通道剔除，关闭FPz停车；不是1秒与剔除的组合。','',
        '| 配置 | 范围 | 稳定获得/试次 | 正确秒 | 错向秒 | STOP秒 | 掉线/未恢复 | 切换成功/次数 | 成功切换确认中位秒 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,r in reports.items():
        sw=r['summary']['switch_changes']
        for scope in ('gaze','validation_gaze'):
            g=r['summary'][scope];lat=sw['latency_confirmed_median_s']
            lines.append(f"| {name} | {scope} | {g['acquired_trials']}/{g['trials']} | {g['correct_s']:.3f} | {g['wrong_s']:.3f} | {g['stop_s']:.3f} | {g['dropouts']}/{g['unrecovered_dropouts']} | {sw['acquired_trials']}/{sw['trials']} | {lat if lat is not None else 'NA'} |")
        lines.append(f"\n{name} 初始/最终中央误运动秒：{r['summary']['center']['wrong_s']:.3f}\n")
    lines+=['','窗口及通道集合变化后均独立校准意图阈值，只用初始中央和前两块；第三块及最终中央不参与拟合。',
        '稳定连续正确0.4秒；掉线次数须与从未获得输出、正确时间、错向和中央误启动一起看。',
        '仅有一条正常后枕通道也允许尝试识别，但须有该通道集合的校准配置；没有正常/已校准通道则STOP。',
        '同次采集已被用于诊断，不是独立盲测；此结果不能直接证明实车安全性或在线改善。']
    (args.out/'comparison.md').write_text('\n'.join(lines),encoding='utf-8')
    print(args.out/'comparison.md',flush=True)


if __name__=='__main__':main()
