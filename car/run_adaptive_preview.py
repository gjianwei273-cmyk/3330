"""Live preview of the compared 1.5s adaptive-channel configuration (no car)."""
import ast
from datetime import datetime
import json
from pathlib import Path
import sys
from uuid import uuid4
import numpy as np
from car import practical_fbcca as base
from car.compare_candidates import AdaptiveDecoder
from car.channel_health import channel_health

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'results/three_way_d2e616a_20261129/configuration.json'


def load_thresholds(path=CONFIG):
    config=json.loads(Path(path).read_text(encoding='utf-8'))
    if config.get('baseline_commit') != 'd2e616a' and config.get('kind') != 'adaptive-fbcca-thresholds':
        raise ValueError('unexpected FBCCA calibration format')
    thresholds={}
    for key,value in config['adaptive_fit'].items():
        mask=ast.literal_eval(key)
        if not isinstance(mask,tuple) or not mask or tuple(sorted(set(mask)))!=mask or any(c not in (0,1,2) for c in mask):
            raise ValueError('invalid occipital channel mask')
        if 'threshold' in value:
            threshold=float(value['threshold'])
            if not np.isfinite(threshold) or not 0<=threshold<=2:raise ValueError('invalid threshold')
            thresholds[mask]=threshold
    if not thresholds:raise ValueError('no calibrated channel combinations')
    return thresholds


class LiveDecoder(AdaptiveDecoder):
    def __init__(self,fs,thresholds):
        if fs!=200:raise ValueError('compared calibration requires 200Hz')
        super().__init__(fs,thresholds,window=1.5)

    def reset(self):
        for child in self.channels:child.reset()
        self.gate.reset();self.mask=();self.evidence={};self.sample_span=None
        self.channel_results=[]

    def stop(self,reason):
        self.reset()
        return dict(command='STOP',scores=None,reason=reason,active_channels=[])

    def ingest(self,eeg,timestamps,now):
        result=super().ingest(eeg,timestamps,now)
        if result is not None:
            health=channel_health(self)
            channels='/'.join(f'CH{c}' for c in result['active_channels']) or 'none'
            reason=result['reason']+' | Active '+channels
            if not result['active_channels']:
                reason='no healthy EEG | '+' '.join(f"CH{h['channel']}:{h['status']}" for h in health)
            result={**result,'reason':reason,'channel_health':health}
        return result


class ForwardGracePreview(LiveDecoder):
    """Allow one near-threshold miss during an already confirmed UP command."""
    contrast_slack = .02
    max_grace_seconds = .25

    def __init__(self, fs, thresholds):
        super().__init__(fs, thresholds)
        self.grace_started = None
        self.normal_up_updates = 0

    def reset(self):
        super().reset()
        self.grace_started = None
        self.normal_up_updates = 0

    def ingest(self, eeg, timestamps, now):
        previous_mask = self.mask
        was_up = self.gate.active == 'UP'
        result = super().ingest(eeg, timestamps, now)
        if self.grace_started is not None and (
                result is None or now-self.grace_started > self.max_grace_seconds):
            self.gate.reset()
            self.grace_started = None
            self.normal_up_updates = 0
            return {**(result or {'scores': None, 'active_channels': []}),
                    'command': 'STOP', 'reason': 'UP grace expired'}
        if result is None:
            return None
        if result['command'] == 'UP':
            self.normal_up_updates += 1
            self.grace_started = None
            return result
        normal_up_updates = self.normal_up_updates
        self.normal_up_updates = 0
        self.grace_started = None
        if (not was_up or normal_up_updates < 2 or previous_mask != (0, 1, 2)
                or self.mask != previous_mask
                or not result['reason'].startswith('no control intent:')):
            return result
        scores, evidence = self.evidence[self.mask]
        contrast = evidence['intent_contrast']
        threshold = self.thresholds[self.mask]
        if (np.isfinite([*scores, contrast]).all()
                and max(0., threshold-self.contrast_slack) <= contrast < threshold
                and scores[0] >= self.gate.exit
                and scores[0]-max(scores[1:]) >= self.gate.exit_margin):
            self.gate.active = 'UP'
            self.grace_started = now
            return {**result, 'command': 'UP', 'reason': 'UP grace: one near-threshold update',
                    'intent_contrast': contrast, 'intent_threshold': threshold}
        return result


def main(argv=None,*,car=False,decoder_builder=None,decoder_label='FBCCA',log_prefix=None):
    argv=list(sys.argv[1:] if argv is None else argv)
    grace='--forward-grace' in argv
    if grace and decoder_builder is not None:
        raise SystemExit('--forward-grace is unavailable in voting mode.')
    if grace and car:
        raise SystemExit('--forward-grace is only available in the no-car preview.')
    argv=[arg for arg in argv if arg!='--forward-grace']
    if not car and decoder_builder is None and any(arg in ('-h','--help') for arg in argv):
        print('--forward-grace: preview one near-threshold UP update before STOP')
    log_prefix=log_prefix or ('forward_grace' if grace else 'adaptive')
    defaults={'--channels':['1','2','3'],'--window':['1.5'],
        '--frame-log':[str(ROOT/'results/runtime'/f'{log_prefix}_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}.json')]}
    prefix=[]
    for option,values in defaults.items():
        if not any(a==option or a.startswith(option+'=') for a in argv):prefix.extend([option,*values])
    argv=prefix+argv
    args=base.parse_args(argv,car=car)
    if (args.window!=1.5 or args.channels!=[1,2,3] or args.eog_channels or args.blink_channel is not None
            or args.intent_profile is not None or args.mains_frequency!=50 or args.mains_q!=20
            or args.artifact_ptp!=500 or args.artifact_step!=150
            or (args.enter_threshold,args.exit_threshold,args.enter_margin,args.exit_margin,args.confirmations)!=(.13,.08,.02,.01,2)):
        raise SystemExit('This preview pins the compared 1.5s/CH1-3/50Hz/Q20 quality and direction settings; FPz STOP is disabled.')
    thresholds=load_thresholds()
    decoder_type=ForwardGracePreview if grace else LiveDecoder
    if decoder_builder is not None:
        decoder_type=decoder_builder(thresholds)
        base.main(argv,car=car,decoder_type=decoder_type,decoder_label=decoder_label)
    else:
        def factory(fs,*unused,**kwargs):return decoder_type(fs,thresholds)
        base.main(argv,car=car,decoder_type=factory)


if __name__=='__main__':main()
