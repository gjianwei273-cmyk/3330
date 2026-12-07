"""Shared phase-aligned TRCA scoring and agreement gate."""
import numpy as np
from scipy import signal

from car.practical_fbcca import DirectionGate
from car.stimulus_display import TARGETS


def direction_evidence(scores, threshold, margin=.02, *, background=None, intent=None):
    scores = np.asarray(scores, dtype=float)
    competitors = np.array([max(np.delete(scores, index)) for index in range(3)])
    value = np.minimum(scores / threshold, 1 + (scores - competitors - margin) / .10)
    if background is not None:
        value = np.minimum(value, 1 + (scores - background - intent) / .10)
    return np.clip(value, 0, 2)


def combine(fbcca, trca, mode):
    if mode == 'fbcca_scaled':
        return fbcca
    if mode == 'agreement':
        return np.minimum(fbcca, trca)
    if mode == 'weighted':
        return .65 * fbcca + .35 * trca
    raise ValueError('Unknown voting mode')


def harmonics(frequency, times):
    angle = 2 * np.pi * frequency * times[..., None] * np.arange(1, 4)
    return np.concatenate([np.sin(angle), np.cos(angle)], axis=-1)


class PhaseScorer:
    fs = 200
    n_samples = 300
    frequencies = (7., 8., 9.)

    def __init__(self, weights, coefficients):
        self.weights = np.asarray(weights, dtype=float)
        self.coefficients = np.asarray(coefficients, dtype=float)
        if (self.weights.ndim != 3 or self.weights.shape[0] != 3
                or self.weights.shape[1] not in (1, 2, 3) or self.weights.shape[2] != 1
                or self.coefficients.shape != (3, 6, 1)
                or not np.isfinite(self.weights).all() or not np.isfinite(self.coefficients).all()):
            raise ValueError('Invalid TRCA phase model dimensions or values')
        self.times = np.arange(self.n_samples) / self.fs
        self.notch = signal.iirnotch(50 / (self.fs / 2), 30)
        self.bandpass = signal.butter(4, [6 / (self.fs / 2), 45 / (self.fs / 2)], btype='bandpass')

    @classmethod
    def from_trca(cls, model):
        times = np.arange(cls.n_samples) / cls.fs
        weights = model.weights_[0]
        coefficients = []
        for index, frequency in enumerate(cls.frequencies):
            template = weights[index].T @ model.templates_[0, index]
            coefficients.append(np.linalg.lstsq(harmonics(frequency, times), template.T, rcond=None)[0])
        return cls(weights, coefficients)

    def score(self, eeg, starts):
        clean = signal.filtfilt(*self.notch, eeg, axis=-1, padlen=9)
        clean = signal.filtfilt(*self.bandpass, clean, axis=-1, padlen=27)
        columns = []
        for index, frequency in enumerate(self.frequencies):
            reference = harmonics(frequency, starts[:, None] + self.times) @ self.coefficients[index]
            projected = np.einsum('ck,nct->ntk', self.weights[index], clean)
            projected -= projected.mean(axis=1, keepdims=True)
            reference -= reference.mean(axis=1, keepdims=True)
            denom = np.linalg.norm(projected, axis=1) * np.linalg.norm(reference, axis=1)
            columns.append((np.sum(projected * reference, axis=1) / (denom + 1e-12)).mean(axis=1))
        return np.array(columns).T


class VoteGate:
    def __init__(self, mode='agreement'):
        self.mode = mode
        self.direction = DirectionGate(enter=1., exit=.90, enter_margin=.02, exit_margin=.01)
        self.reset()

    def reset(self):
        self.mask = None
        self.direction.reset()

    def _qualified_vote(self, evidence):
        if evidence is None:
            return None
        scores = np.asarray(evidence)
        if scores.shape != (3,) or not np.isfinite(scores).all():
            return None
        runner, winner = np.argsort(scores)[-2:]
        holding = TARGETS[winner][1] == self.direction.active
        floor = self.direction.exit if holding else self.direction.enter
        margin = self.direction.exit_margin if holding else self.direction.enter_margin
        return int(winner) if scores[winner] >= floor and scores[winner]-scores[runner] >= margin else None

    def _with_abstention(self, fbcca, trca):
        fb_vote, trca_vote = self._qualified_vote(fbcca), self._qualified_vote(trca)
        if fb_vote is None and trca_vote is None:
            scores, source = np.zeros(3), 'both abstain'
        elif trca_vote is None:
            scores, source = np.asarray(fbcca), 'FBCCA only'
        elif fb_vote is None:
            scores, source = np.asarray(trca), 'TRCA only'
        elif fb_vote == trca_vote:
            scores, source = np.minimum(fbcca, trca), 'both agree'
        else:
            scores, source = np.zeros(3), 'different qualified directions'
        result = self.direction.update(scores)
        if source in ('both abstain', 'different qualified directions'):
            result['reason'] = source
        return {**result, 'vote_scores': scores.tolist(), 'vote_source': source,
                'fbcca_vote': None if fb_vote is None else TARGETS[fb_vote][1],
                'trca_vote': None if trca_vote is None else TARGETS[trca_vote][1]}

    def decide(self, baseline, mask=None, fbcca=None, trca=None):
        if mask is None:
            self.reset()
            return baseline
        if self.mask != mask:
            self.direction.reset()
        self.mask = mask
        if self.mode == 'abstention':
            return self._with_abstention(fbcca, trca)
        scores = combine(fbcca, trca, self.mode)
        return {**self.direction.update(scores), 'vote_scores': scores.tolist()}
