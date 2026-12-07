"""数据集读写：统一为 .npz（X, y, meta），与采集模块/离线数据兼容。

约定：
  X    : float32, (n_trials, n_channels, n_samples)
  y    : int32,   类别下标（对应 meta["freqs"] 的顺序）
  meta : JSON 字符串，含 fs / freqs / eeg_channels / win_time / subject 等
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np


REQUIRED_META = ("fs", "freqs", "eeg_channels")


def save_dataset(path: str | Path, X: np.ndarray, y: np.ndarray, meta: dict) -> Path:
    """按约定写盘；写之前先把形状/标签/必备字段校验一遍，避免写出打不开的数据集。"""
    path = Path(path)
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int32)
    if X.ndim != 3:
        raise ValueError(f"X 应为 (n_trials, n_channels, n_samples)，实际 {X.shape}")
    if y.ndim != 1 or len(y) != X.shape[0]:
        raise ValueError(f"y 长度 {y.shape} 与试次数 {X.shape[0]} 不一致")
    missing = [k for k in REQUIRED_META if k not in meta]
    if missing:
        raise ValueError(f"meta 缺少必备字段：{missing}")
    n_classes = len(meta.get("freqs") or [])
    if n_classes and y.size and (int(y.min()) < 0 or int(y.max()) >= n_classes):
        raise ValueError(f"标签越界：y∈[{int(y.min())}, {int(y.max())}]，"
                         f"但 meta['freqs'] 只有 {n_classes} 个类别")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, X=X, y=y, meta=json.dumps(meta, ensure_ascii=False))
    return path


def load_dataset(path: str | Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        for key in ("X", "y", "meta"):
            if key not in z:
                raise ValueError(f"{path} 缺少字段 {key}，不是本项目的数据文件")
        meta = json.loads(str(z["meta"]))
        X, y = z["X"], z["y"]
    missing = [k for k in REQUIRED_META if k not in meta]
    if missing:
        raise ValueError(f"{path} 的 meta 缺少字段 {missing}")
    if X.ndim != 3 or y.ndim != 1 or len(y) != X.shape[0]:
        raise ValueError(f"{path} 形状不一致：X={X.shape} y={y.shape}")
    return {"X": X, "y": y, "meta": meta, "path": str(path)}


def load_datasets(patterns: str | list[str]) -> dict:
    """支持 glob 或多个路径；校验 fs/通道一致后按试次拼接。"""
    if isinstance(patterns, (str, Path)):
        patterns = [str(patterns)]
    files: list[str] = []
    for p in patterns:
        hits = sorted(glob.glob(p)) if any(ch in str(p) for ch in "*?[") else [str(p)]
        files.extend(hits)
    if not files:
        raise FileNotFoundError(f"没有匹配的数据文件：{patterns}")

    xs, ys, metas = [], [], []
    for f in files:
        d = load_dataset(f)
        xs.append(d["X"])
        ys.append(d["y"])
        metas.append(d["meta"])
    base = metas[0]
    for f, m in zip(files[1:], metas[1:]):
        for k in REQUIRED_META:
            if m.get(k) != base.get(k):
                raise ValueError(f"{f} 的 {k} 与第一个文件不一致："
                                 f"{base.get(k)} vs {m.get(k)}")
    shapes = {x.shape[1:] for x in xs}
    if len(shapes) > 1:
        detail = "；".join(f"{Path(f).name}: X={x.shape}" for f, x in zip(files, xs))
        raise ValueError(f"多个文件的通道数/试次长度不一致，无法拼接（{detail}）。"
                         f"请按同一 win_time 重新采集，或训练时用 --win-time 截到共同长度")
    n_trials = int(sum(x.shape[0] for x in xs))
    if n_trials == 0:
        raise ValueError(f"数据文件里没有任何试次（{files}）：是不是采集一开始就中止了？"
                         f"重新采一轮再用")
    return {
        "X": np.concatenate(xs, axis=0),
        "y": np.concatenate(ys, axis=0),
        "meta": base,
        "files": files,
    }


def check_compat(model, meta: dict) -> None:
    """校验「模型」与「数据」是同一套配置（采样率 / 类别频率）。

    用错采样率训练、或拿 A 套频率的模型评估 B 套频率的数据，都不会报错，
    只会静默给出一个错误的准确率——这里提前拦住。
    """
    fs = float(meta.get("fs", 0) or 0)
    mfs = float(getattr(model, "fs", fs) or fs)
    if fs and abs(mfs - fs) > 1e-6:
        raise ValueError(f"模型是在 {mfs:g} Hz 采样的数据上训练的，这批数据是 {fs:g} Hz；"
                         f"请用同一采样率的数据重新训练")
    mfreqs = [float(f) for f in getattr(model, "freqs", [])]
    dfreqs = [float(f) for f in meta.get("freqs", [])]
    if mfreqs and dfreqs:
        if len(mfreqs) != len(dfreqs):
            raise ValueError(f"模型类别数 {len(mfreqs)} ≠ 数据类别数 {len(dfreqs)}")
        if max(abs(a - b) for a, b in zip(mfreqs, dfreqs)) > 1e-6:
            raise ValueError(f"模型频率 {mfreqs} 与数据 {dfreqs} 不一致：标签顺序对不上，"
                             f"评估结果没有意义")


def subset_window(data: dict, win_time: float) -> dict:
    """按给定窗长截取每个试次的前段（用于评估不同数据长度）。"""
    fs = float(data["meta"]["fs"])
    n = int(round(win_time * fs))
    X = data["X"]
    if X.shape[-1] < n:
        raise ValueError(f"试次长度 {X.shape[-1]} 不足以截取 {win_time}s")
    return {"X": X[..., :n], "y": data["y"], "meta": data["meta"]}
