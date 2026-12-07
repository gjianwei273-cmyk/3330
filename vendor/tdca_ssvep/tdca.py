"""TDCA（任务判别成分分析）与 TRCA（任务相关成分分析）实现。

TDCA 依据：
  Liu B., Chen X., Shi N., Wang Y., Gao S., Gao X. (2021).
  Improving the performance of individually calibrated SSVEP-BCI by
  task-discriminant component analysis. IEEE TNSRE, 29, 1998-2007.
  https://doi.org/10.1109/TNSRE.2021.3114340

实现要点（TDCA 核心步骤；本项目采用等长截断的延迟块）：
  1) 时-空延拓：X~ = [X; X 延迟 1 点; ...]，把 (C,P) 变成 (l*C, P-l+1)；
  2) 子空间正交投影：对每个刺激频率的正余弦参考信号做 QR 得正交基 Q_i，
     投影 P_i = Q_i Q_i^T，得到 X~P_i；
  3) 二次延拓：X_a = [X~, X~P_i]（时间列数加倍，行数保持 l*C，论文公式 12）；
  4) 二维 Fisher：H_b w = λ H_w w，取前 k 个特征向量作为跨类别共享的空间滤波器。
  识别时把测试试次投影到各类别滤波器上，与该类模板算 Pearson 相关，
  再按 FBCCA 权重融合各子带得分，取最大者。

TRCA 作为对照基线（Nakanishi et al., 2018），每类单独学滤波器。
本项目 n_delay 表示延迟块总数（论文记为 l+1），5 块会裁去末端 4 点。
algorithm_version=2 修正了增广方向与测试信号的空间投影；无版本旧文件保持原有评分兼容。
"""
from __future__ import annotations

import json
from typing import Sequence

import numpy as np
from scipy import linalg

from .signal import (augment_delay, bandpass, notch, orthonormal_basis,
                     reference_matrix, remove_mean, row_corr)


def _default_bands(fs: float, n_fbands: int, lo: float, hi: float) -> list[tuple[float, float]]:
    bands, hi = [], min(hi, 0.95 * fs / 2.0)
    for k in range(n_fbands):
        left = lo + 8.0 * k
        if left >= hi - 2.0:
            break
        bands.append((left, hi))
    return bands


def _fb_weights(n_bands: int) -> np.ndarray:
    w = (np.arange(n_bands) + 1.0) ** (-1.25) + 0.25
    return w / w.sum()


def _as_class_index(y, freqs: Sequence[float]) -> np.ndarray:
    y = np.asarray(y)
    if y.dtype.kind in "US":
        lut = {f"{float(f):g}": i for i, f in enumerate(freqs)}
        return np.array([lut[f"{float(v):g}"] for v in y], dtype=int)
    freqs = np.asarray(freqs, float)
    if y.dtype.kind == "f":
        idx = [int(np.argmin(np.abs(freqs - v))) for v in y]
        if not np.allclose(freqs[idx], y):
            raise ValueError("标签频率不在模型频率表中")
        return np.asarray(idx, dtype=int)
    return y.astype(int)


class TDCA:
    """任务判别成分分析（共享空间滤波器 + 时-空延拓 + Fisher 判别）。"""

    def __init__(self, fs: float, freqs: Sequence[float], n_delay: int = 5,
                 n_fbands: int = 5, band_lo: float = 6.0, band_hi: float = 45.0,
                 n_components: int = 1, n_harmonics: int = 3,
                 bands: Sequence[tuple[float, float]] | None = None,
                 ridge: float = 1e-2, n_phase_shifts: int = 0,
                 notch_hz: float | None = None, notch_q: float = 30.0,
                 augmentation_axis: str = 'time', legacy_scoring: bool = False):
        self.fs = float(fs)
        self.freqs = np.asarray(freqs, float)
        self.n_delay = int(n_delay)
        self.n_components = int(n_components)
        self.n_harmonics = int(n_harmonics)
        self.bands = list(bands) if bands is not None else _default_bands(
            fs, n_fbands, band_lo, band_hi)
        self.ridge = float(ridge)
        if augmentation_axis not in ('time', 'channels'):
            raise ValueError('augmentation_axis must be time or channels')
        # Liu 2021 eq.12: [X~, X~P] doubles time, sharing one spatial filter.
        # channels only preserves the geometry used by old files from this repo.
        self.augmentation_axis = augmentation_axis
        self.legacy_scoring = bool(legacy_scoring)
        # 工频陷波：在带通之前做一次，离线/在线/回放共享同一套预处理
        self.notch_hz = None if notch_hz is None else float(notch_hz)
        self.notch_q = float(notch_q)
        # >0 时在识别阶段做相位搜索：以最低频率的一个周期为范围做循环移位，
        # 逐类取最大相关。论文版假设刺激锁相（窗起点=刺激起点），
        # 而原项目的在线循环是任意相位滑窗，因此默认关闭、在线时可打开。
        self.n_phase_shifts = int(n_phase_shifts)

        self.weights_: np.ndarray | None = None      # (n_bands, D2, k)
        self.templates_: np.ndarray | None = None    # (n_bands, n_classes, D2, P_a)
        self.ref_basis_: list[np.ndarray] | None = None
        self.fb_weights_ = _fb_weights(len(self.bands))
        self.threshold_: float | None = None
        self.meta_: dict = {}
        self._basis_cache: dict[int, list[np.ndarray]] = {}

    def _bases(self, p: int) -> list[np.ndarray]:
        """给定分析段长度 p 的各类正交基（滑动窗长度变化时按需重建）。"""
        if p not in self._basis_cache:
            self._basis_cache[p] = [
                orthonormal_basis(reference_matrix(p, self.fs, f, self.n_harmonics))
                for f in self.freqs]
        return self._basis_cache[p]

    def _notched(self, X: np.ndarray) -> np.ndarray:
        """统一前置处理：逐通道去均值 + 可选工频陷波（子带带通在各自循环里做）。"""
        X = remove_mean(np.asarray(X, float))
        if self.notch_hz:
            X = notch(X, self.fs, self.notch_hz, self.notch_q)
        return X

    # ---------------- 内部工具 ----------------
    def _second_augment(self, xt: np.ndarray, q: np.ndarray) -> np.ndarray:
        """X_a = [X~, X~ Q Q^T]，沿时间拼接，形状 (..., D, 2P)。"""
        proj = (xt @ q) @ q.T
        return np.concatenate([xt, proj], axis=-1 if self.augmentation_axis == 'time' else -2)

    def _fit_band(self, xb: np.ndarray, y: np.ndarray):
        xt = augment_delay(xb, self.n_delay)
        n_classes = len(self.freqs)
        d2 = xt.shape[1] * (2 if self.augmentation_axis == 'channels' else 1)
        n_samples = xt.shape[-1] * (2 if self.augmentation_axis == 'time' else 1)

        means = np.zeros((n_classes, d2, n_samples))
        hw = np.zeros((d2, d2))
        xs = []
        for c in range(n_classes):
            idx = np.flatnonzero(y == c)
            if idx.size == 0:
                raise ValueError(f"类别 {c}（{self.freqs[c]} Hz）没有训练试次")
            xa = np.stack([self._second_augment(xt[i], self.ref_basis_[c]) for i in idx])
            xs.append(xa)
            means[c] = xa.mean(axis=0)
            diff = xa - means[c]
            hw += np.einsum("ndp,nep->de", diff, diff)

        # 全局均值按试次数加权，与 Fisher 定义一致
        counts = np.array([x.shape[0] for x in xs], float)
        global_mean = np.tensordot(counts / counts.sum(), means, axes=(0, 0))
        hb = np.zeros((d2, d2))
        for c in range(n_classes):
            d = means[c] - global_mean
            hb += counts[c] * (d @ d.T)

        # 先按 Hw 的平均特征值归一化，使 ridge 成为“相对正则化强度”：
        # D2 往往大于试次数，Hw 奇异，绝对尺度上的 tiny ridge 会放大数值误差。
        scale = np.trace(hw) / d2 + 1e-12
        hw = hw / scale
        hb = hb / scale
        eigvals, eigvecs = linalg.eigh(hb, hw + self.ridge * np.eye(d2))
        order = np.argsort(eigvals)[::-1][: self.n_components]
        w = eigvecs[:, order]
        return w, means

    # ---------------- 训练/识别 ----------------
    def fit(self, X: np.ndarray, y) -> "TDCA":
        X = np.asarray(X, float)
        if X.ndim != 3:
            raise ValueError("X 形状应为 (n_trials, n_channels, n_samples)")
        y = _as_class_index(y, self.freqs)
        p_aug = X.shape[-1] - self.n_delay + 1
        if p_aug <= 0:
            raise ValueError("分析窗过短")
        self.ref_basis_ = [orthonormal_basis(reference_matrix(p_aug, self.fs, f,
                                                              self.n_harmonics))
                           for f in self.freqs]

        n_bands, d2 = len(self.bands), X.shape[1] * self.n_delay
        if self.augmentation_axis == 'channels':
            d2 *= 2
        self.weights_ = np.zeros((n_bands, d2, self.n_components))
        template_time = p_aug * (2 if self.augmentation_axis == 'time' else 1)
        self.templates_ = np.zeros((n_bands, len(self.freqs), d2, template_time))
        Xn = self._notched(X)
        for bi, (lo, hi) in enumerate(self.bands):
            xb = bandpass(Xn, self.fs, lo, hi)
            self.weights_[bi], self.templates_[bi] = self._fit_band(xb, y)
        return self

    def _scores_once(self, X: np.ndarray) -> np.ndarray:
        p_test = X.shape[-1] - self.n_delay + 1
        if p_test <= 0:
            raise ValueError("分析窗过短")
        bases = self._bases(p_test)
        scores = np.zeros((X.shape[0], len(self.freqs)))
        Xn = self._notched(X)
        for bi, (lo, hi) in enumerate(self.bands):
            xt = augment_delay(bandpass(Xn, self.fs, lo, hi), self.n_delay)
            w = self.weights_[bi]
            for c in range(len(self.freqs)):
                xa = self._second_augment(xt, bases[c])
                zx = (np.einsum("dk,nkp->ndp", w, xa) if self.legacy_scoring else
                      np.einsum("dk,ndp->nkp", w, xa))
                tpl = w.T @ self.templates_[bi, c]
                if self.augmentation_axis == 'time':
                    # Crop both temporal halves independently for shorter windows.
                    p_train = tpl.shape[-1] // 2
                    n = min(p_test, p_train)
                    zx = np.concatenate([zx[..., :n], zx[..., p_test:p_test+n]], axis=-1)
                    tpl = np.concatenate([tpl[..., :n], tpl[..., p_train:p_train+n]], axis=-1)
                else:
                    n = min(zx.shape[-1], tpl.shape[-1])
                    zx, tpl = zx[..., :n], tpl[..., :n]
                scores[:, c] += self.fb_weights_[bi] * row_corr(zx, tpl)
        return scores

    def predict_scores(self, X: np.ndarray) -> np.ndarray:
        """返回 (n_trials, n_classes) 的相关得分（各子带加权融合）。"""
        if self.weights_ is None:
            raise RuntimeError("模型尚未训练")
        X = np.asarray(X, float)
        if X.ndim == 2:
            X = X[None]
        if self.n_phase_shifts <= 0:
            return self._scores_once(X)
        # 相位搜索：窗起点与刺激起点不一定对齐，按最低频率的一个周期循环移位取最大。
        # 所有移位拼成一个批次一次算完（比逐个移位调用快 2~4 倍，结果完全一致）。
        period = self.fs / float(np.min(self.freqs))
        shifts = np.unique(np.round(np.linspace(0.0, period, self.n_phase_shifts,
                                                endpoint=False)).astype(int))
        n = X.shape[0]
        rolled = np.concatenate([np.roll(X, int(s), axis=-1) for s in shifts], axis=0)
        scores = self._scores_once(rolled).reshape(len(shifts), n, len(self.freqs))
        return scores.max(axis=0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_scores(X), axis=1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        s = self.predict_scores(X)
        s = np.clip(s, 0.0, None) + 1e-9
        return s / s.sum(axis=1, keepdims=True)

    # ---------------- 存取 ----------------
    def save(self, path: str) -> None:
        if self.weights_ is None:
            raise RuntimeError("模型尚未训练")
        meta = dict(kind="tdca", fs=self.fs, freqs=self.freqs.tolist(),
                    n_delay=self.n_delay, n_components=self.n_components,
                    n_harmonics=self.n_harmonics, bands=[list(b) for b in self.bands],
                    fb_weights=self.fb_weights_.tolist(), ridge=self.ridge,
                    n_phase_shifts=self.n_phase_shifts,
                    augmentation_axis=self.augmentation_axis,
                    algorithm_version=1 if self.legacy_scoring else 2,
                    notch_hz=self.notch_hz, notch_q=self.notch_q,
                    threshold=self.threshold_, **self.meta_)
        np.savez_compressed(path, meta=json.dumps(meta, ensure_ascii=False),
                            weights=self.weights_, templates=self.templates_,
                            ref_basis=np.stack(self.ref_basis_))

    @classmethod
    def load(cls, path: str) -> "TDCA":
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            m = cls(meta["fs"], meta["freqs"], n_delay=meta["n_delay"],
                    bands=[tuple(b) for b in meta["bands"]],
                    n_components=meta["n_components"],
                    n_harmonics=meta["n_harmonics"],
                    ridge=meta.get("ridge", 1e-2),
                    n_phase_shifts=meta.get("n_phase_shifts", 0),
                    notch_hz=meta.get("notch_hz"), notch_q=meta.get("notch_q", 30.0),
                    augmentation_axis=meta.get('augmentation_axis', 'channels'),
                    legacy_scoring=meta.get('algorithm_version', 1) < 2)
            m.weights_ = z["weights"]
            m.templates_ = z["templates"]
            m.ref_basis_ = [q for q in z["ref_basis"]]
            m.fb_weights_ = np.asarray(meta["fb_weights"], float)
            m.threshold_ = meta.get("threshold")
            m.meta_ = {k: v for k, v in meta.items()
                       if k not in {"kind", "fs", "freqs", "n_delay", "n_components",
                                    "n_harmonics", "bands", "fb_weights", "threshold",
                                    "ridge", "n_phase_shifts", "notch_hz", "notch_q",
                                    "augmentation_axis", "algorithm_version"}}
        return m


class TRCA:
    """任务相关成分分析（对照基线）：每类单独最大化试次间协方差。"""

    def __init__(self, fs: float, freqs: Sequence[float], n_fbands: int = 5,
                 band_lo: float = 6.0, band_hi: float = 45.0,
                 n_components: int = 1,
                 bands: Sequence[tuple[float, float]] | None = None,
                 ridge: float = 1e-6,
                 notch_hz: float | None = None, notch_q: float = 30.0,
                 legacy_scoring: bool = False, input_n_channels: int | None = None):
        self.fs = float(fs)
        self.freqs = np.asarray(freqs, float)
        self.n_components = int(n_components)
        self.bands = list(bands) if bands is not None else _default_bands(
            fs, n_fbands, band_lo, band_hi)
        self.input_n_channels = input_n_channels
        if input_n_channels is not None and input_n_channels < 1:
            raise ValueError('input_n_channels must be positive')
        self.ridge = float(ridge)
        self.legacy_scoring = bool(legacy_scoring)
        self.notch_hz = None if notch_hz is None else float(notch_hz)
        self.notch_q = float(notch_q)
        self.weights_: np.ndarray | None = None      # (n_bands, n_classes, C, k)
        self.templates_: np.ndarray | None = None    # (n_bands, n_classes, C, P)
        self.fb_weights_ = _fb_weights(len(self.bands))
        self.threshold_: float | None = None
        self.meta_: dict = {}

    def _notched(self, X: np.ndarray) -> np.ndarray:
        """统一前置处理：逐通道去均值 + 可选工频陷波。"""
        X = remove_mean(np.asarray(X, float))
        if self.notch_hz:
            X = notch(X, self.fs, self.notch_hz, self.notch_q)
        return X

    def _fit_band(self, xb: np.ndarray, y: np.ndarray):
        n_ch, p = xb.shape[1], xb.shape[2]
        w = np.zeros((len(self.freqs), n_ch, self.n_components))
        t = np.zeros((len(self.freqs), n_ch, p))
        for c in range(len(self.freqs)):
            xc = xb[y == c]
            if len(xc) == 0:
                raise ValueError(f"类别 {c} 没有训练试次")
            s = np.einsum("ncp,ndp->cd", xc, xc)
            total = xc.sum(axis=0)
            q = total @ total.T - s          # sum_{i != j} X_i X_j^T
            reg = self.ridge * np.trace(s) / n_ch + 1e-12
            eigvals, eigvecs = linalg.eigh(q, s + reg * np.eye(n_ch))
            order = np.argsort(eigvals)[::-1][: self.n_components]
            w[c] = eigvecs[:, order]
            t[c] = xc.mean(axis=0)
        return w, t

    def _select_channels(self, X):
        X = np.asarray(X, float)
        if self.input_n_channels is not None:
            if X.shape[-2] < self.input_n_channels:
                raise ValueError(f'TRCA requires the first {self.input_n_channels} channels')
            X = X[..., :self.input_n_channels, :]
        return X

    def fit(self, X: np.ndarray, y) -> "TRCA":
        X = self._select_channels(X)
        y = _as_class_index(y, self.freqs)
        nb, c, p = len(self.bands), len(self.freqs), X.shape[2]
        self.weights_ = np.zeros((nb, c, X.shape[1], self.n_components))
        self.templates_ = np.zeros((nb, c, X.shape[1], p))
        Xn = self._notched(X)
        for bi, (lo, hi) in enumerate(self.bands):
            self.weights_[bi], self.templates_[bi] = self._fit_band(
                bandpass(Xn, self.fs, lo, hi), y)
        return self

    def predict_scores(self, X: np.ndarray) -> np.ndarray:
        X = self._select_channels(X)
        if X.ndim == 2:
            X = X[None]
        scores = np.zeros((X.shape[0], len(self.freqs)))
        Xn = self._notched(X)
        for bi, (lo, hi) in enumerate(self.bands):
            xb = bandpass(Xn, self.fs, lo, hi)
            for c in range(len(self.freqs)):
                w = self.weights_[bi, c]
                zx = (np.einsum("dk,nkp->ndp", w, xb) if self.legacy_scoring else
                      np.einsum("dk,ndp->nkp", w, xb))
                scores[:, c] += self.fb_weights_[bi] * row_corr(
                    zx, w.T @ self.templates_[bi, c])
        return scores

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_scores(X), axis=1)

    def save(self, path: str) -> None:
        meta = dict(kind="trca", fs=self.fs, freqs=self.freqs.tolist(),
                    algorithm_version=1 if self.legacy_scoring else 2,
                    input_n_channels=self.input_n_channels, ridge=self.ridge,
                    n_components=self.n_components,
                    bands=[list(b) for b in self.bands],
                    fb_weights=self.fb_weights_.tolist(),
                    notch_hz=self.notch_hz, notch_q=self.notch_q,
                    threshold=self.threshold_, **self.meta_)
        np.savez_compressed(path, meta=json.dumps(meta, ensure_ascii=False),
                            weights=self.weights_, templates=self.templates_)

    @classmethod
    def load(cls, path: str) -> "TRCA":
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            m = cls(meta["fs"], meta["freqs"],
                    bands=[tuple(b) for b in meta["bands"]],
                    n_components=meta["n_components"],
                    input_n_channels=meta.get('input_n_channels'), ridge=meta.get('ridge', 1e-6),
                    notch_hz=meta.get("notch_hz"), notch_q=meta.get("notch_q", 30.0),
                    legacy_scoring=meta.get('algorithm_version', 1) < 2)
            m.weights_ = z["weights"]
            m.templates_ = z["templates"]
            m.fb_weights_ = np.asarray(meta["fb_weights"], float)
            m.threshold_ = meta.get("threshold")
            m.meta_ = {k: v for k, v in meta.items()
                       if k not in {'kind', 'fs', 'freqs', 'n_components', 'bands',
                                    'fb_weights', 'notch_hz', 'notch_q', 'threshold', 'algorithm_version',
                                    'input_n_channels', 'ridge'}}
        return m


def load_model(path: str):
    """按 meta 中的 kind 载入 TDCA / TRCA / FBCCA。"""
    with np.load(path, allow_pickle=False) as z:
        kind = json.loads(str(z["meta"]))["kind"]
    if kind == "tdca":
        return TDCA.load(path)
    if kind == "trca":
        return TRCA.load(path)
    if kind == "fbcca":
        from .fbcca import FBCCA
        return FBCCA.load(path)
    raise ValueError(f"未知模型类型 {kind}")
