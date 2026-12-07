"""Measured quality violations and optional frontal blink-like STOP monitoring.

Without verified ocular labels, a frontal transient is a protective stop cue,
not a validated physiological blink classification.
"""
from collections import deque
import numpy as np
from scipy import signal


def inspect_quality(data, eeg_channels, eog_channels, ptp_limit, step_limit, eog_limit):
    events=[]
    for channel in eeg_channels:
        row=data[channel]
        peak=float(np.max(np.abs(row-row.mean())))
        ptp=float(np.ptp(row))
        step=float(np.max(np.abs(np.diff(row)))) if len(row)>1 else 0.
        for kind,value,limit,text in (
                ('centered_abs',peak,15000.,'centered abs'),
                ('peak_to_peak',ptp,ptp_limit,'p-p'),
                ('step',step,step_limit,'step')):
            if value>=limit:
                prefix='EEG step artifact' if kind=='step' else 'EEG amplitude artifact'
                events.append(dict(channel=channel+1,kind=kind,value_uv=value,threshold_uv=float(limit),
                    reason=f'{prefix}: CH{channel+1} {text} {value:.0f} >= {limit:g} uV'))
    for channel in eog_channels:
        row=data[channel]
        ptp=float(np.ptp(row)); peak=float(np.max(np.abs(row-row.mean())))
        if ptp>=eog_limit or peak>=15000:
            events.append(dict(channel=channel+1,kind='eog_amplitude',value_uv=ptp,
                threshold_uv=float(eog_limit),reason=f'EOG artifact: CH{channel+1} p-p {ptp:.0f} uV'))
    return events


class FrontalStop:
    def __init__(self, fs, threshold=150., window=.4, release_ratio=.6, quiet_seconds=.4):
        if not np.isfinite([fs,threshold,window]).all() or fs<=16 or threshold<=0 or window<=0:
            raise ValueError('invalid frontal STOP configuration')
        if not np.isfinite([release_ratio,quiet_seconds]).all() or not 0<release_ratio<1 or quiet_seconds<=0:
            raise ValueError('invalid frontal STOP recovery configuration')
        self.threshold=threshold
        self.release_threshold=threshold*release_ratio
        self.quiet_samples=max(1,round(fs*quiet_seconds))
        self.samples=max(3,round(fs*window))
        self.sos=signal.butter(2,8.,fs=fs,output='sos')
        self.reset()

    def reset(self):
        self.state=None
        self.values=deque(maxlen=self.samples)
        self.active=False
        self.quiet_count=0

    def process(self, values):
        if not len(values):return None
        values=np.asarray(values,dtype=float)
        if self.state is None:
            self.state=signal.sosfilt_zi(self.sos)*values[0]
        cleaned,self.state=signal.sosfilt(self.sos,values,zi=self.state)
        event=None
        peak_span=0.
        for i,value in enumerate(cleaned):
            self.values.append(float(value))
            span=float(np.ptp(self.values))
            peak_span=max(peak_span,span)
            if span>=self.threshold:
                self.active=True
                self.quiet_count=0
            if self.active:
                if event is None:
                    event=dict(kind='frontal_blink_like',value_uv=span,threshold_uv=self.threshold,sample_index=i)
                self.quiet_count=self.quiet_count+1 if span<self.release_threshold else 0
                if self.quiet_count>=self.quiet_samples:
                    self.active=False
                    self.quiet_count=0
        # Consume the entire block, including samples after a crossing or release.
        # A block containing ANY protected sample remains STOP even if it ends quiet.
        if event is not None:
            event.update(peak_span_uv=peak_span,current_span_uv=span,active_at_end=self.active,
                         release_threshold_uv=self.release_threshold,
                         quiet_samples=self.quiet_count,required_quiet_samples=self.quiet_samples)
        return event
