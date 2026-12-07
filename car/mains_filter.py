"""Causal mains notch with continuous state across EEG acquisition blocks."""
import numpy as np
from scipy import signal


class MainsFilter:
    def __init__(self, fs, frequency=50., q=20.):
        if (not np.isfinite([fs, frequency, q]).all() or fs <= 0 or q <= 0
                or frequency < 0 or (frequency and frequency >= fs/2)):
            raise ValueError('require finite fs/Q > 0 and mains frequency 0 or below Nyquist')
        self.frequency, self.q = float(frequency), float(q)
        self.sos = (signal.tf2sos(*signal.iirnotch(frequency, q, fs=fs))
                    if frequency else None)
        self.reset()

    def reset(self):
        self.state = None

    def process(self, values):
        data = np.asarray(values, dtype=float)
        if data.ndim != 2 or not np.isfinite(data).all():
            raise ValueError('mains filter requires finite channels-by-samples input')
        if self.sos is None or not data.shape[1]:
            return data.copy()
        if self.state is None:
            # Steady-state initialization avoids manufacturing transients from DC offsets.
            self.state = signal.sosfilt_zi(self.sos)[:, None, :] * data[None, :, :1]
        if self.state.shape[1] != data.shape[0]:
            raise ValueError('mains filter channel count changed without reset')
        result, self.state = signal.sosfilt(self.sos, data, axis=1, zi=self.state)
        return result
