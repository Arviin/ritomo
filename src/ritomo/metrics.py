"""Quantitative assessment of reconstructions.

All metrics accept an optional boolean ``mask`` that restricts the
evaluation region. Definitions are given explicitly because published
values of, e.g., the contrast-to-noise ratio depend on them.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

__all__ = ["rmse", "mae", "bias", "nrmse", "psnr", "cnr", "correlation",
           "line_profile", "evaluate"]


def _select(a: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    if mask is None:
        return a.ravel()
    mask = np.broadcast_to(np.asarray(mask, dtype=bool), a.shape)
    if not mask.any():
        raise ValueError("The evaluation mask is empty.")
    return a[mask]


def rmse(x: np.ndarray, truth: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Root-mean-square error ``sqrt(mean((x - truth)^2))``."""
    return float(np.sqrt(np.mean(_select(np.asarray(x) - np.asarray(truth), mask) ** 2)))


def mae(x: np.ndarray, truth: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Mean absolute error."""
    return float(np.mean(np.abs(_select(np.asarray(x) - np.asarray(truth), mask))))


def bias(x: np.ndarray, truth: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Mean signed error ``mean(x - truth)``."""
    return float(np.mean(_select(np.asarray(x) - np.asarray(truth), mask)))


def nrmse(x: np.ndarray, truth: np.ndarray, mask: np.ndarray | None = None) -> float:
    """RMSE normalised by the RMS of the reference ``truth`` in the mask."""
    ref = np.sqrt(np.mean(_select(truth, mask) ** 2))
    return rmse(x, truth, mask) / ref if ref > 0 else float("inf")


def psnr(x: np.ndarray, truth: np.ndarray, mask: np.ndarray | None = None,
         data_range: float | None = None) -> float:
    """Peak signal-to-noise ratio in dB, ``20 log10(range / RMSE)``."""
    t = _select(truth, mask)
    rng = float(t.max() - t.min()) if data_range is None else data_range
    e = rmse(x, truth, mask)
    return float("inf") if e == 0 else float(20 * np.log10(rng / e))


def cnr(image: np.ndarray, feature: np.ndarray, background: np.ndarray) -> float:
    """Contrast-to-noise ratio between two regions.

    ``CNR = (mean_f - mean_b) / sqrt((var_f + var_b) / 2)``, where the
    variances are the within-region variances in the reconstruction. The sign
    is kept, so that a feature reconstructed with the wrong contrast yields a
    negative CNR.
    """
    f = _select(image, feature)
    b = _select(image, background)
    noise = np.sqrt(0.5 * (f.var() + b.var()))
    return float((f.mean() - b.mean()) / noise) if noise > 0 else float("inf")


def correlation(x: np.ndarray, truth: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Pearson correlation coefficient between ``x`` and ``truth``."""
    a, b = _select(x, mask), _select(truth, mask)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def line_profile(image: np.ndarray, start: tuple[float, float], end: tuple[float, float],
                 n_points: int | None = None, order: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Sample a 2D image along a straight line (``(row, col)`` coordinates).

    Returns the distance from ``start`` in pixels and the interpolated values.
    """
    (r0, c0), (r1, c1) = start, end
    length = float(np.hypot(r1 - r0, c1 - c0))
    n = n_points or max(2, int(np.ceil(length)) + 1)
    rr = np.linspace(r0, r1, n)
    cc = np.linspace(c0, c1, n)
    values = ndimage.map_coordinates(np.asarray(image, dtype=np.float64), [rr, cc], order=order)
    return np.linspace(0.0, length, n), values


def evaluate(x: np.ndarray, truth: np.ndarray, regions: dict[str, np.ndarray]) -> dict[str, float]:
    """RMSE, MAE and bias of ``x`` against ``truth`` in several named regions."""
    out: dict[str, float] = {}
    for name, mask in regions.items():
        out[f"rmse_{name}"] = rmse(x, truth, mask)
        out[f"mae_{name}"] = mae(x, truth, mask)
        out[f"bias_{name}"] = bias(x, truth, mask)
    return out
