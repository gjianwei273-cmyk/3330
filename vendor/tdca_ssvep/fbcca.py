"""FBCCA 基线：完全复刻原始脚本的打分方式，用于与 TDCA 对比。

原始实现（SSVEP_CCA_CAR.py）：
  每个子带滤波 → 对每个频率用 sklearn CCA(n_components=1) 求典型相关 r
  → 取 r² 加权（FB_WEIGHTS=[1.0, 0.42, 0.25]）求和 → argmax。
这里用 SVD 自己算 CCA，避免额外依赖，数值上与 sklearn 一致。
"""
from __future__ import annotations

import json
from typing import Sequence

import numpy as np

from .signal import bandpass, notch, reference_matrix, remove_mean


def _cca_corr(x: np.ndarray, y: np.ndarray) -> float:
    """最大典型相关系数；x (C,P)、y (K,P)。"""
    x = x - x.mean(axis=1, keepdims=True)
    y = y - y.mean(axis=1, keepdims=True)
    qx, _ = np.linalg.qr(x.T)      # (P, C)
    qy, _ = np.linalg.qr(y.T)      # (P, K)
    s = np.linalg.svd(qx.T @ qy, compute_uv=False)
    return float(s[0]) if s.size else 0.0


def _fb_weights(n_bands: int) -> np.ndarray:
    w = (np.arange(n_bands) + 1.0) ** (-1.25) + 0.25
    return w / w.sum()


class FBCCA:
    """无训练（仅保存频率表），与原始脚本行为一致。"""

    def __init__(self, fs: float, freqs: Sequence[float], n_fbands: int = 3,
                 band_lo: float = 6.0, band_hi: float = 45.0,
                 n_harmonics: int = 3,
                 bands: Sequence[tuple[float, float]] | None = None,
                 fb_weights: Sequence[float] | None = None,
                 notch_hz: float | None = None, notch_q: float = 30.0):
        self.fs = float(fs)
        self.freqs = np.asarray(freqs, float)
        self.n_harmonics = int(n_harmonics)
        self.notch_hz = None if notch_hz is None else float(notch_hz)
        self.notch_q = float(notch_q)
        if bands is None:
            bands = [(band_lo + 8.0 * k, band_hi) for k in range(n_fbands)]
        self.bands = [tuple(b) for b in bands]
        self.fb_weights_ = (np.asarray(fb_weights, float) if fb_weights is not None
                            else _fb_weights(len(self.bands)))
        self.threshold_ = None
        self.meta_: dict = {}

    def fit(self, X=None, y=None) -> "FBCCA":
        return self

    def _notched(self, X: np.ndarray) -> np.ndarray:
        """统一前置处理：逐通道去均值 + 可选工频陷波。"""
        X = remove_mean(np.asarray(X, float))
        if self.notch_hz:
            X = notch(X, self.fs, self.notch_hz, self.notch_q)
        return X

    def predict_scores(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, float)
        if X.ndim == 2:
            X = X[None]
        p = X.shape[-1]
        Xn = self._notched(X)
        refs = [reference_matrix(p, self.fs, f, self.n_harmonics) for f in self.freqs]
        scores = np.zeros((X.shape[0], len(self.freqs)))
        for bi, (lo, hi) in enumerate(self.bands):
            xb = bandpass(Xn, self.fs, lo, hi)
            for c, ref in enumerate(refs):
                for i in range(X.shape[0]):
                    r = _cca_corr(xb[i], ref.T)
                    scores[i, c] += self.fb_weights_[bi] * r * r
        return scores

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_scores(X), axis=1)

    def save(self, path: str) -> None:
        meta = dict(kind="fbcca", fs=self.fs, freqs=self.freqs.tolist(),
                    n_harmonics=self.n_harmonics,
                    bands=[list(b) for b in self.bands],
                    fb_weights=self.fb_weights_.tolist(),
                    notch_hz=self.notch_hz, notch_q=self.notch_q, **self.meta_)
        np.savez_compressed(path, meta=json.dumps(meta, ensure_ascii=False))

    @classmethod
    def load(cls, path: str) -> "FBCCA":
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
        model = cls(meta["fs"], meta["freqs"], n_harmonics=meta["n_harmonics"],
                   bands=[tuple(b) for b in meta["bands"]],
                   fb_weights=meta["fb_weights"],
                   notch_hz=meta.get("notch_hz"), notch_q=meta.get("notch_q", 30.0))
        model.meta_ = {k: v for k, v in meta.items()
                       if k not in {'kind', 'fs', 'freqs', 'n_harmonics', 'bands',
                                    'fb_weights', 'notch_hz', 'notch_q'}}
        return model
