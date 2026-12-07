"""信号处理基础函数：滤波、参考信号、相关、ITR、滑窗。

所有函数只依赖 numpy/scipy，可脱离硬件单独测试。
"""
from __future__ import annotations

import numpy as np
from scipy import signal as sps


def bandpass(x: np.ndarray, fs: float, lo: float, hi: float, order: int = 4) -> np.ndarray:
    """零相位带通滤波（沿最后一维，即时间轴）。"""
    x = np.asarray(x, dtype=float)
    hi = min(hi, 0.95 * fs / 2.0)
    if hi <= lo or hi <= 0:
        return x.copy()
    b, a = sps.butter(order, [lo / (fs / 2.0), hi / (fs / 2.0)], btype="bandpass")
    padlen = min(3 * max(len(a), len(b)), x.shape[-1] - 1)
    return sps.filtfilt(b, a, x, axis=-1, padlen=padlen)


def notch(x: np.ndarray, fs: float, f0: float = 50.0, q: float = 30.0) -> np.ndarray:
    """零相位工频陷波（沿时间轴）。信号过短时直接返回原信号。"""
    x = np.asarray(x, float)
    b, a = sps.iirnotch(f0 / (fs / 2.0), q)
    padlen = min(3 * max(len(a), len(b)), x.shape[-1] - 1)
    if padlen <= 0:
        return x.copy()
    return sps.filtfilt(b, a, x, axis=-1, padlen=padlen)


def remove_mean(x: np.ndarray) -> np.ndarray:
    """逐通道去均值（原代码 eeg_data - mean(axis=1)）。"""
    return x - np.mean(x, axis=-1, keepdims=True)


def preprocess(x: np.ndarray, fs: float, lo: float, hi: float,
               notch_hz: float | None = None, notch_q: float = 30.0,
               order: int = 4) -> np.ndarray:
    """统一预处理链：逐通道去均值 → 可选工频陷波 → 带通。

    解码器内部是把「去均值 + 陷波」做一次、再按子带分别带通，
    这个函数是给离线分析/可视化用的等价封装。
    """
    x = remove_mean(np.asarray(x, float))
    if notch_hz:
        x = notch(x, fs, float(notch_hz), notch_q)
    return bandpass(x, fs, lo, hi, order=order)


def reference_matrix(n_samples: int, fs: float, freq: float,
                     n_harmonics: int = 3, start_sample: int = 0) -> np.ndarray:
    """sin/cos 参考信号矩阵，形状 (n_samples, 2 * n_harmonics)。

    与原始代码 build_reference_signals 的频率成分一致（1..n_harmonics 次谐波）。
    """
    t = (np.arange(n_samples) + start_sample) / float(fs)
    cols = []
    for h in range(1, n_harmonics + 1):
        cols.append(np.sin(2 * np.pi * h * freq * t))
        cols.append(np.cos(2 * np.pi * h * freq * t))
    return np.stack(cols, axis=1)


def orthonormal_basis(y: np.ndarray) -> np.ndarray:
    """对参考信号做 thin QR，返回列正交基 Q（n_samples, 2H）。"""
    q, _ = np.linalg.qr(y)
    return q


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    """一维 Pearson 相关系数；任一向量近似常量时返回 0。"""
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    a = a - a.mean()
    b = b - b.mean()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(a @ b / (na * nb))


def row_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """批量相关：a (N, K, P)，b (K, P)，返回 (N,) 为各成分相关的均值。"""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a = a - a.mean(axis=-1, keepdims=True)
    b = b - b.mean(axis=-1, keepdims=True)
    num = np.einsum("nkp,kp->nk", a, b)
    den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12
    return (num / den).mean(axis=1)


def itr_bits_per_min(n_classes: int, accuracy: float, decision_time: float) -> float:
    """Wolpaw ITR（bits/min）。decision_time 单位秒。"""
    if n_classes <= 1 or decision_time <= 0:
        return 0.0
    if accuracy <= 1.0 / n_classes:
        return 0.0
    p = float(min(max(accuracy, 1e-12), 1.0 - 1e-12))
    bits = (np.log2(n_classes) + p * np.log2(p)
            + (1 - p) * np.log2((1 - p) / (n_classes - 1)))
    return float(max(bits, 0.0) * 60.0 / decision_time)


def sliding_windows(trial: np.ndarray, win: int, step: int) -> np.ndarray:
    """把一段连续数据切成滑窗，返回 (n_windows, n_channels, win)。"""
    trial = np.asarray(trial, float)
    if trial.shape[-1] < win:
        return np.empty((0,) + trial.shape[:-1] + (win,))
    idx = range(0, trial.shape[-1] - win + 1, step)
    return np.stack([trial[..., i:i + win] for i in idx], axis=0)


def augment_delay(x: np.ndarray, n_delay: int) -> np.ndarray:
    """时-空延拓：把 (…, C, P) 扩展为 (…, l·C, P-l+1)。

    第 d 块（d=0..l-1）是该试次延迟 d 个采样点的副本，d=0 即原始信号；
    训练/测试采用同样的截断方式，因此两者完全一致（只损失 l-1 个采样点，
    200 Hz 下 5 点 = 20 ms）。
    """
    x = np.asarray(x, float)
    if n_delay <= 1:
        return x
    n = x.shape[-1] - n_delay + 1
    if n <= 0:
        raise ValueError("数据长度小于延迟点数")
    blocks = [x[..., d:d + n] for d in range(n_delay)]
    return np.concatenate(blocks, axis=-2)
