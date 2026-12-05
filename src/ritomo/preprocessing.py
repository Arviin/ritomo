"""Projection pre-processing: dark/open-beam normalisation and log transform.

The transmission of a projection is

    T = (I - D) / (F - D),

where ``I`` is the sample radiograph, ``D`` the averaged dark-current image
and ``F`` the averaged open-beam (flat-field) image, all acquired with the
same exposure time. Optionally, fluctuations of the incident intensity are
corrected with a *dose* region of interest that sees the open beam in every
radiograph:

    T_k <- T_k * mean(F - D)_roi / mean(I_k - D)_roi.

Attenuation (line-integral) projections are ``p = -ln T``. Under counting
statistics, several low-count radiographs of the same view should be
*averaged before* the logarithm (see :func:`ritomo.reference`), because the
mean of ``-ln T`` is biased at low counts.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

__all__ = [
    "average_frames",
    "remove_outliers",
    "normalize",
    "attenuation",
    "dose_factors",
]


def average_frames(frames: np.ndarray, method: str = "mean") -> np.ndarray:
    """Average a stack of dark or open-beam frames ``(n, rows, cols)``.

    ``"median"`` is robust against sporadic bright spots (e.g. from gamma
    radiation or cosmic rays) at the cost of slightly higher noise.
    """
    frames = np.asarray(frames, dtype=np.float32)
    if frames.ndim == 2:
        return frames
    if frames.ndim != 3 or frames.shape[0] == 0:
        raise ValueError(f"Expected a stack (n, rows, cols) with n >= 1, got {frames.shape}.")
    if method == "mean":
        return frames.mean(axis=0, dtype=np.float64).astype(np.float32)
    if method == "median":
        return np.median(frames, axis=0).astype(np.float32)
    raise ValueError("method must be 'mean' or 'median'.")


def remove_outliers(images: np.ndarray, threshold: float = 5.0, size: int = 3) -> np.ndarray:
    """Replace isolated bright outliers by the local median.

    A pixel is replaced when it exceeds its ``size x size`` median by more
    than ``threshold`` robust standard deviations of the frame's
    median-filter residual (MAD estimate). Applied frame by frame.
    """
    images = np.array(images, dtype=np.float32, copy=True)
    single = images.ndim == 2
    if single:
        images = images[None]
    for k in range(images.shape[0]):
        med = ndimage.median_filter(images[k], size=size, mode="nearest")
        diff = images[k] - med
        sigma = 1.4826 * np.median(np.abs(diff - np.median(diff))) + 1e-12
        bad = diff > threshold * sigma
        images[k][bad] = med[bad]
    return images[0] if single else images


def dose_factors(projections: np.ndarray, flat: np.ndarray, dark: np.ndarray,
                 roi: tuple[int, int, int, int]) -> np.ndarray:
    """Per-frame intensity correction factors from an open-beam region.

    Parameters
    ----------
    roi:
        ``(row_start, row_stop, col_start, col_stop)`` in the coordinates of
        the arrays passed. The region must not be covered by the sample.
    """
    r0, r1, c0, c1 = roi
    ref = float(np.mean(flat[r0:r1, c0:c1] - dark[r0:r1, c0:c1]))
    val = np.mean(projections[:, r0:r1, c0:c1] - dark[None, r0:r1, c0:c1], axis=(1, 2))
    if ref <= 0 or np.any(val <= 0):
        raise ValueError("Dose region has non-positive open-beam signal; check 'dose_roi'.")
    return (ref / val).astype(np.float32)


def normalize(projections: np.ndarray, flat: np.ndarray, dark: np.ndarray | float = 0.0, *,
              dose: np.ndarray | None = None, min_flat: float = 1e-6) -> np.ndarray:
    """Dark- and open-beam-normalised transmission ``(I - D) / (F - D)``.

    Parameters
    ----------
    projections:
        Raw radiographs ``(n, rows, cols)`` (or one 2D image).
    flat, dark:
        Averaged open-beam and dark images (2D, matching ``rows, cols``).
    dose:
        Optional per-frame intensity correction factors, e.g. from
        :func:`dose_factors` evaluated on an open-beam region of the full
        detector.
    min_flat:
        Pixels with ``F - D <= min_flat`` (dead or masked pixels) are set to
        ``T = 1``.

    Returns
    -------
    numpy.ndarray
        Transmission (float32). Values are not clipped here; see
        :func:`attenuation`.
    """
    proj = np.asarray(projections, dtype=np.float32)
    single = proj.ndim == 2
    if single:
        proj = proj[None]
    flat = np.asarray(flat, dtype=np.float32)
    dark = np.broadcast_to(np.asarray(dark, dtype=np.float32), flat.shape)
    if flat.shape != proj.shape[1:]:
        raise ValueError(f"Open-beam image shape {flat.shape} does not match projections {proj.shape[1:]}.")
    denom = flat - dark
    dead = denom <= min_flat
    denom = np.where(dead, 1.0, denom).astype(np.float32)
    trans = (proj - dark) / denom
    trans[:, dead] = 1.0
    if dose is not None:
        dose = np.asarray(dose, dtype=np.float32).ravel()
        if dose.size != trans.shape[0]:
            raise ValueError("dose must contain one factor per projection.")
        trans *= dose[:, None, None]
    return trans[0] if single else trans


def attenuation(transmission: np.ndarray, min_transmission: float = 1e-3) -> np.ndarray:
    """Attenuation projections ``-ln(T)``.

    Transmission values below ``min_transmission`` (noise-induced zeros or
    negative values at very low counts) are clipped before the logarithm.
    """
    if not 0 < min_transmission < 1:
        raise ValueError("min_transmission must be in (0, 1).")
    t = np.asarray(transmission, dtype=np.float32)
    return -np.log(np.maximum(t, np.float32(min_transmission)))
