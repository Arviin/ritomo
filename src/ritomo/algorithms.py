"""Reconstruction algorithms: filtered back projection (FBP) and SIRT.

Both algorithms operate on attenuation projections (``-ln T``) or on
residual projections and are linear in the data. They are used for the
conventional reconstruction of complete attenuation fields and for the
reconstruction of attenuation *changes* (residuals) relative to a reference.

References
----------
* A. C. Kak and M. Slaney, *Principles of Computerized Tomographic Imaging*
  (IEEE Press, 1988), ch. 3 -- discrete ramp filter and FBP.
* P. Gilbert, J. Theor. Biol. 36, 105-117 (1972) -- SIRT.
* The SIRT normalisation follows the formulation used in the ASTRA Toolbox
  (row- and column-sum preconditioning, van Aarle et al. 2015).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .geometry import angular_weights
from .projectors import Projector

__all__ = ["ramp_filter", "filter_projections", "fbp", "sirt", "FILTERS"]

FILTERS = ("ram-lak", "shepp-logan", "cosine", "hamming", "hann")


def ramp_filter(n_det: int, filter_name: str = "ram-lak", *, padded_length: int | None = None,
                cutoff: float = 1.0) -> np.ndarray:
    """Frequency response of the discrete ramp filter (unit detector spacing).

    The filter is derived from the band-limited spatial-domain ramp kernel of
    Kak & Slaney (``h(0) = 1/4``, ``h(n) = -1/(n pi)^2`` for odd ``n``), which
    avoids the DC error of a sampled ``|omega|`` filter, and is optionally
    apodised.

    Parameters
    ----------
    n_det:
        Number of detector columns.
    filter_name:
        One of ``"ram-lak"``, ``"shepp-logan"``, ``"cosine"``, ``"hamming"``,
        ``"hann"``.
    padded_length:
        FFT length (default: next power of two >= ``2 * n_det``).
    cutoff:
        Relative cut-off frequency in ``(0, 1]`` (1 = Nyquist).
    """
    name = filter_name.lower()
    if name not in FILTERS:
        raise ValueError(f"Unknown filter '{filter_name}'. Available: {', '.join(FILTERS)}.")
    if not 0 < cutoff <= 1:
        raise ValueError("cutoff must be in (0, 1].")
    length = padded_length or max(64, int(2 ** np.ceil(np.log2(2 * n_det))))
    k = np.concatenate([np.arange(0, length // 2 + 1), np.arange(-(length // 2) + 1, 0)])
    h = np.zeros(length)
    h[0] = 0.25
    odd = (k % 2) == 1
    h[odd] = -1.0 / (np.pi * k[odd]) ** 2
    response = np.real(np.fft.fft(h))                           # ~ |f|, f in cycles/sample
    freq = np.abs(np.fft.fftfreq(length))                       # cycles / sample, 0..0.5
    w = freq / (0.5 * cutoff)                                   # 0..1 at cutoff
    if name == "shepp-logan":
        response *= np.sinc(w / 2.0)
    elif name == "cosine":
        response *= np.cos(np.pi * w / 2.0)
    elif name == "hamming":
        response *= 0.54 + 0.46 * np.cos(np.pi * w)
    elif name == "hann":
        response *= 0.5 + 0.5 * np.cos(np.pi * w)
    response[w > 1.0] = 0.0
    return response


def filter_projections(projections: np.ndarray, filter_name: str = "ram-lak", *,
                       padding: str = "edge", cutoff: float = 1.0) -> np.ndarray:
    """Apply the ramp filter along the detector axis (last axis).

    Parameters
    ----------
    padding:
        ``"edge"`` (replicate boundary values; reduces cupping when the object
        extends beyond the field of view) or ``"zero"``.
    """
    p = np.asarray(projections, dtype=np.float32)
    n_det = p.shape[-1]
    resp = ramp_filter(n_det, filter_name, cutoff=cutoff)
    length = resp.size
    pad_total = length - n_det
    left = pad_total // 2
    if padding == "edge":
        mode = "edge"
    elif padding == "zero":
        mode = "constant"
    else:
        raise ValueError("padding must be 'edge' or 'zero'.")
    pad_width = [(0, 0)] * (p.ndim - 1) + [(left, pad_total - left)]
    padded = np.pad(p, pad_width, mode=mode)
    spec = np.fft.rfft(padded, axis=-1)
    spec *= resp[: spec.shape[-1]].astype(np.complex64)
    out = np.fft.irfft(spec, n=length, axis=-1)[..., left:left + n_det]
    return out.astype(np.float32)


def fbp(projections: np.ndarray, angles: np.ndarray, projector: Projector, *,
        filter_name: str = "ram-lak", weights: np.ndarray | None = None,
        padding: str = "edge", cutoff: float = 1.0) -> np.ndarray:
    """Filtered back projection for parallel-beam data.

    Parameters
    ----------
    projections:
        Line-integral data ``(n_angles, n_rows, n_det)`` or ``(n_angles, n_det)``.
    angles:
        Projection angles in radians.
    projector:
        Projection back end defining the detector and volume geometry.
    weights:
        Angular quadrature weights; default: :func:`~ritomo.geometry.angular_weights`
        (Voronoi weights modulo 180 degrees, summing to ``pi``).

    Returns
    -------
    numpy.ndarray
        Attenuation coefficients in inverse units of ``projector.pixel_size``.
    """
    angles = np.atleast_1d(np.asarray(angles, dtype=np.float64))
    if weights is None:
        weights = angular_weights(angles)
    q = filter_projections(projections, filter_name, padding=padding, cutoff=cutoff)
    rec = projector.backproject(q, angles, weights)
    rec /= np.float32(projector.pixel_size)
    return rec


def sirt(projections: np.ndarray, angles: np.ndarray, projector: Projector, *,
         n_iterations: int = 100, x0: np.ndarray | None = None,
         lower: float | np.ndarray | None = None, upper: float | np.ndarray | None = None,
         mask: np.ndarray | None = None, relaxation: float = 1.0,
         callback: Callable[[int, np.ndarray], None] | None = None) -> np.ndarray:
    """Simultaneous Iterative Reconstruction Technique.

    Iterates ``x <- P[x + lambda C A^T R (p - A x)]`` with ``R = 1/(A 1)``,
    ``C = 1/(A^T 1)`` and ``P`` the projection onto the box constraints and the
    support ``mask``.

    Parameters
    ----------
    projections:
        Line-integral data ``(n_angles, n_rows, n_det)`` or ``(n_angles, n_det)``.
    n_iterations:
        Number of iterations. SIRT is regularised by early stopping: fewer
        iterations give smoother, less noisy, but lower-resolution results.
    x0:
        Initial estimate (default zeros).
    lower, upper:
        Optional bounds (scalars or arrays broadcastable to the volume). Use
        ``lower=0`` for a complete attenuation field. For a residual
        ``delta_mu`` the bound ``lower=-mu_ref`` enforces a non-negative total
        attenuation ``mu_ref + delta_mu``.
    mask:
        Optional boolean support (slice ``(n, n)`` or volume); voxels outside
        are fixed to zero. The preconditioner is computed for the restricted
        operator.
    relaxation:
        Relaxation factor ``lambda`` in ``(0, 2)``.
    callback:
        Called as ``callback(iteration, x)`` after every iteration.
    """
    if n_iterations < 0:
        raise ValueError("n_iterations must be >= 0.")
    if not 0 < relaxation < 2:
        raise ValueError("relaxation must be in (0, 2).")
    angles = np.atleast_1d(np.asarray(angles, dtype=np.float64))
    p = np.asarray(projections, dtype=np.float32)
    squeeze = p.ndim == 2
    if squeeze:
        p = p[:, None, :]
    n_rows = p.shape[1]
    shape = (n_rows, projector.n, projector.n)

    support = None
    if mask is not None:
        support = np.broadcast_to(np.asarray(mask, dtype=bool), shape)
    ones = np.ones(shape, dtype=np.float32) if support is None else support.astype(np.float32)
    row_sum = projector.forward(ones, angles)
    col_sum = projector.adjoint(np.ones_like(p), angles)
    eps = 1e-6 * max(float(row_sum.max()), 1e-30)
    R = np.where(row_sum > eps, 1.0 / np.maximum(row_sum, eps), 0.0).astype(np.float32)
    eps_c = 1e-6 * max(float(col_sum.max()), 1e-30)
    C = np.where(col_sum > eps_c, 1.0 / np.maximum(col_sum, eps_c), 0.0).astype(np.float32)
    if support is not None:
        C *= support
    C *= np.float32(relaxation)

    if x0 is None:
        x = np.zeros(shape, dtype=np.float32)
    else:
        x = np.array(np.broadcast_to(np.asarray(x0, dtype=np.float32), shape))

    def constrain(v: np.ndarray) -> None:
        if lower is not None or upper is not None:
            np.clip(v, lower, upper, out=v)
        if support is not None:
            v *= support

    constrain(x)
    for it in range(n_iterations):
        residual = p - projector.forward(x, angles)
        residual *= R
        x += C * projector.adjoint(residual, angles)
        constrain(x)
        if callback is not None:
            callback(it, x)
    return x[0] if squeeze else x
