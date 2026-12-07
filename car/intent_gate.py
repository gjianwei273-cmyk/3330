"""Calibrated target-versus-background evidence; no labels enter runtime scoring."""
from collections import Counter
import json
import math
from pathlib import Path
import numpy as np
from scipy import signal
from src.ssvep_cca import canonical_score,reference


WEIGHTS=(.881906,.473018,.366076)
BACKGROUND=(10.,11.,12.)


def fit_threshold(target,center,trial_ids,min_retention=.9):
    target=np.asarray(target,dtype=float);center=np.asarray(center,dtype=float)
    if (target.ndim!=1 or center.ndim!=1 or min(len(target),len(center))<2
            or len(trial_ids)!=len(target) or not np.isfinite(target).all()
            or not np.isfinite(center).all() or not 0<min_retention<=1):
        raise ValueError('need finite center/target calibration data and matching trial IDs')
    groups=Counter(trial_ids)
    weights=np.array([1/(len(groups)*groups[g]) for g in trial_ids])
    candidates=np.unique(np.r_[0.,np.maximum(0.,np.nextafter(center,np.inf)),
                                   np.maximum(0.,np.nextafter(target,np.inf))])
    feasible=[]
    for threshold in candidates:
        retained=float(weights[target>=threshold].sum())
        if retained+1e-12>=min_retention:
            accepted=float(np.mean(center>=threshold))
            feasible.append((accepted,-retained,float(threshold)))
    if not feasible:raise ValueError('no threshold preserves the requested target retention')
    accepted,negative_retained,threshold=min(feasible)
    return dict(threshold=threshold,target_retention=-negative_retained,center_acceptance=accepted,
                target_trials=len(groups),target_windows=len(target),center_windows=len(center))


class IntentGate:
    def __init__(self,profile):
        self.profile=dict(profile)
        try:
            channels=profile['eeg_channels']
            self.fs=float(profile['sampling_rate_hz'])
            self.samples=int(profile['window_samples'])
            self.threshold=float(profile['threshold'])
            frequency=float(profile['mains_frequency']);q=float(profile['mains_q'])
            valid=(profile['schema']==1 and profile['kind']=='target-background-contrast'
                and isinstance(channels,list) and bool(channels)
                and all(isinstance(c,int) and not isinstance(c,bool) and c in range(4) for c in channels)
                and len(channels)==len(set(channels)) and self.samples==profile['window_samples']
                and self.samples>60 and self.fs>90
                and all(math.isfinite(v) for v in (self.fs,self.threshold,frequency,q))
                and 0<=self.threshold<=sum(WEIGHTS) and frequency in (0,50,60) and q>0)
        except (KeyError,TypeError,ValueError,OverflowError) as error:
            raise ValueError('invalid intent profile') from error
        if not valid:raise ValueError('invalid intent profile')
        self.channels=tuple(channels)
        self.banks=[signal.butter(4,[low,45],fs=self.fs,btype='bandpass',output='sos') for low in (6,14,22)]
        self.refs=[reference(np.arange(self.samples)/self.fs,hz) for hz in BACKGROUND]

    @classmethod
    def load(cls,path):
        return cls(json.loads(Path(path).read_text(encoding='utf-8')))

    def validate_configuration(self,fs,samples,channels,mains_frequency,mains_q):
        expected=(self.fs,self.samples,self.channels,self.profile['mains_frequency'],self.profile['mains_q'])
        actual=(float(fs),int(samples),tuple(channels),float(mains_frequency),float(mains_q))
        if actual!=expected:raise ValueError('intent profile does not match sampling/window/channels/mains settings; recalibrate or omit --intent-profile')

    def measure(self,eeg,scores):
        eeg=np.asarray(eeg,dtype=float);scores=np.asarray(scores,dtype=float)
        if (eeg.shape!=(len(self.channels),self.samples) or scores.shape!=(3,)
                or not np.isfinite(eeg).all() or not np.isfinite(scores).all()):
            raise ValueError('invalid intent evidence window')
        centered=eeg-eeg.mean(axis=1,keepdims=True)
        bands=[signal.sosfiltfilt(bank,centered,axis=1).T for bank in self.banks]
        background=[sum(w*canonical_score(data,ref) for w,data in zip(WEIGHTS,bands)) for ref in self.refs]
        return dict(intent_contrast=float(scores.max()-max(background)),background_scores=background)

    def assess(self,eeg,scores):
        evidence=self.measure(eeg,scores)
        return dict(**evidence,intent_threshold=self.threshold,
                    intent_allowed=evidence['intent_contrast']>=self.threshold)
