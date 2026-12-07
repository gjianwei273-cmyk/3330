"""Reference waveforms and canonical correlation scoring for SSVEP decoders."""

import warnings

import numpy as np
from sklearn.cross_decomposition import CCA


def reference(times: np.ndarray, frequency: float, harmonics: int = 3) -> np.ndarray:
    phase = 2*np.pi*frequency*np.asarray(times)
    return np.column_stack([fn(h*phase) for h in range(1, harmonics+1)
                            for fn in (np.sin, np.cos)])


def canonical_score(x: np.ndarray, y: np.ndarray) -> float:
    """Squared first canonical correlation; rank/constant failures yield zero."""
    x, y = np.asarray(x), np.asarray(y)
    if (x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        return 0.
    x = x[:, np.std(x, axis=0) > 1e-8]
    y = y[:, np.std(y, axis=0) > 1e-8]
    if not x.size or not y.size:
        return 0.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            xc, yc = CCA(n_components=1, max_iter=1000).fit_transform(x, y)
            r = np.corrcoef(xc[:, 0], yc[:, 0])[0, 1]
        return float(np.clip(r*r, 0, 1)) if np.isfinite(r) else 0.
    except (ValueError, ArithmeticError, np.linalg.LinAlgError, Warning):
        return 0.
