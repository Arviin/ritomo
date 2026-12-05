"""Reference construction and reference-informed residual projections.

Model
-----
The attenuation field is written relative to a reference state,

    mu(r, t) = mu_ref(r) + delta_mu(r, t).                                (1)

With the linear ray-integral operator ``A_k`` of projection ``k`` the
attenuation projections are approximately

    p_k     = A_k mu_ref + A_k delta_mu(t_k) + e_k,                       (2)
    p_ref,k = A_k mu_ref + e_ref,k,                                       (3)

so that the *residual projection*

    r_k = p_k - p_ref,k = A_k delta_mu(t_k) + e_k - e_ref,k               (4)

encodes the (signed) attenuation change. If the reference is a measured,
angularly corresponding transmission ``T_0,k`` this is ``r_k = -ln(T_k/T_0,k)``.
``delta_mu`` is reconstructed from the residuals of each time window and
added to a reconstruction of ``mu_ref`` obtained from the (much larger)
reference data set.

Two ways of obtaining ``p_ref,k`` are implemented:

* **measured** -- angularly corresponding radiographs of several
  quasi-stationary rotations are averaged *in transmission* and then
  log-transformed (:func:`measured_reference_projections`);
* **forward** -- a reference volume is reconstructed and forward projected
  at the dynamic angles (:func:`forward_reference_projections`).

Both require accurate angular correspondence; a mismatch produces spurious
residuals at edges of stationary structures (see :func:`mismatch_curve`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .algorithms import fbp, sirt
from .geometry import ContinuousScan, angular_weights, split_rotations
from .preprocessing import attenuation
from .projectors import Projector

__all__ = [
    "AngularMatch",
    "match_reference_angles",
    "combine_reference_transmissions",
    "measured_reference_projections",
    "reference_volume",
    "forward_reference_projections",
    "residual_projections",
    "recover_attenuation",
    "estimate_center_of_rotation",
    "mismatch_curve",
    "estimate_angular_offset",
]

TWO_PI = 2.0 * np.pi


@dataclass(frozen=True)
class AngularMatch:
    """Correspondence between target angles and reference rotations.

    Attributes
    ----------
    index0, index1:
        ``(n_target, n_rotations)`` indices into the reference frames
        (``index1 == index0`` for nearest-neighbour matching).
    weight1:
        Interpolation weight of ``index1`` (0 for nearest-neighbour).
    mismatch_deg:
        Signed angular difference ``target - matched reference`` in degrees
        (nearest neighbour) or the distance to the closer bracketing frame
        (linear interpolation), shape ``(n_target, n_rotations)``.
    """

    index0: np.ndarray
    index1: np.ndarray
    weight1: np.ndarray
    mismatch_deg: np.ndarray

    @property
    def n_rotations(self) -> int:
        return self.index0.shape[1]


def _wrap(a: np.ndarray) -> np.ndarray:
    """Wrap angles to (-pi, pi]."""
    return np.angle(np.exp(1j * a))


def match_reference_angles(target_angles: np.ndarray, reference: ContinuousScan, *,
                           method: str = "nearest", offset_deg: float = 0.0,
                           max_mismatch_deg: float | None = None) -> AngularMatch:
    """Find, in every complete reference rotation, the views matching each target angle.

    Angles are compared modulo 360 degrees, i.e. a dynamic projection is
    matched with reference projections acquired at the *same* physical
    orientation (not the opposite view at +180 degrees), which keeps
    detector-fixed effects identical.

    Parameters
    ----------
    target_angles:
        Angles (radians) of the projections that need a reference.
    reference:
        The reference projection sequence (several continuous rotations).
    method:
        ``"nearest"`` (use the closest reference view; appropriate when the
        acquisitions are synchronised) or ``"linear"`` (interpolate between the
        two bracketing views in angle; reduces mismatch for unsynchronised
        acquisitions at the cost of slight angular smoothing).
    offset_deg:
        Angular offset of the reference sequence: its true angles are the
        recorded angles plus ``offset_deg`` (e.g. from
        :func:`estimate_angular_offset`).
    max_mismatch_deg:
        If given, raise an error when any nearest-neighbour mismatch exceeds it.
    """
    if method not in ("nearest", "linear"):
        raise ValueError("method must be 'nearest' or 'linear'.")
    target = np.asarray(target_angles, dtype=np.float64).ravel()
    turns = split_rotations(reference)
    if not turns:
        raise ValueError("The reference sequence does not contain a complete 360 degree rotation.")
    ref_angles = reference.angles + np.deg2rad(offset_deg)
    n_t, n_r = target.size, len(turns)
    i0 = np.empty((n_t, n_r), dtype=np.int64)
    i1 = np.empty((n_t, n_r), dtype=np.int64)
    w1 = np.zeros((n_t, n_r), dtype=np.float32)
    mis = np.empty((n_t, n_r))
    for r, idx in enumerate(turns):
        phi = np.mod(ref_angles[idx], TWO_PI)
        order = np.argsort(phi)
        phi_s = phi[order]
        idx_s = idx[order]
        t = np.mod(target, TWO_PI)
        pos = np.searchsorted(phi_s, t)              # phi_s[pos-1] <= t < phi_s[pos]
        lo = (pos - 1) % phi_s.size
        hi = pos % phi_s.size
        d_lo = _wrap(t - phi_s[lo])                  # >= 0 normally
        d_hi = _wrap(phi_s[hi] - t)                  # >= 0 normally
        if method == "nearest":
            use_hi = np.abs(d_hi) < np.abs(d_lo)
            sel = np.where(use_hi, hi, lo)
            i0[:, r] = i1[:, r] = idx_s[sel]
            mis[:, r] = np.rad2deg(_wrap(t - phi_s[sel]))
        else:
            gap = d_lo + d_hi
            frac = np.where(gap > 0, d_lo / np.where(gap > 0, gap, 1.0), 0.0)
            i0[:, r] = idx_s[lo]
            i1[:, r] = idx_s[hi]
            w1[:, r] = frac
            mis[:, r] = np.rad2deg(np.minimum(np.abs(d_lo), np.abs(d_hi)))
    if max_mismatch_deg is not None and method == "nearest":
        worst = float(np.max(np.abs(mis)))
        if worst > max_mismatch_deg:
            raise ValueError(
                f"Largest angular mismatch between dynamic and reference projections is "
                f"{worst:.3f} deg (> max_mismatch_deg = {max_mismatch_deg}). Use matching = "
                "'linear', correct the angles, or relax the limit.")
    return AngularMatch(i0, i1, w1, mis)


def combine_reference_transmissions(reference_transmissions: np.ndarray,
                                    match: AngularMatch) -> np.ndarray:
    """Average angularly corresponding reference transmissions over rotations.

    Parameters
    ----------
    reference_transmissions:
        Normalised transmissions of all reference frames
        ``(n_reference_frames, rows, cols)``, indexed like the reference scan.
    match:
        Output of :func:`match_reference_angles`.

    Returns
    -------
    numpy.ndarray
        Averaged transmission ``(n_target, rows, cols)``.
    """
    t = np.asarray(reference_transmissions, dtype=np.float32)
    n_t, n_r = match.index0.shape
    out = np.zeros((n_t,) + t.shape[1:], dtype=np.float64)
    for r in range(n_r):
        w1 = match.weight1[:, r][:, None, None]
        out += (1.0 - w1) * t[match.index0[:, r]] + w1 * t[match.index1[:, r]]
    return (out / n_r).astype(np.float32)


def measured_reference_projections(reference_transmissions: np.ndarray, reference: ContinuousScan,
                                   target_angles: np.ndarray, *, method: str = "nearest",
                                   offset_deg: float = 0.0, min_transmission: float = 1e-3,
                                   max_mismatch_deg: float | None = None
                                   ) -> tuple[np.ndarray, AngularMatch]:
    """Reference attenuation projections ``p_ref,k`` from measured radiographs.

    Angularly corresponding views of all complete reference rotations are
    averaged in transmission and then log-transformed, which improves the
    counting statistics by the number of rotations without bias from the
    logarithm of low-count data.

    Returns
    -------
    p_ref, match:
        Reference attenuation projections ``(n_target, rows, cols)`` and the
        angular correspondence (inspect ``match.mismatch_deg``).
    """
    match = match_reference_angles(target_angles, reference, method=method,
                                   offset_deg=offset_deg, max_mismatch_deg=max_mismatch_deg)
    t_ref = combine_reference_transmissions(reference_transmissions, match)
    return attenuation(t_ref, min_transmission), match


def reference_volume(reference_transmissions: np.ndarray, reference: ContinuousScan,
                     projector: Projector, *, method: str = "fbp", n_iterations: int = 200,
                     filter_name: str = "ram-lak", min_transmission: float = 1e-3,
                     combine_rotations: bool = True) -> np.ndarray:
    """Reconstruct the reference attenuation volume ``mu_ref``.

    Parameters
    ----------
    combine_rotations:
        If ``True`` (default) the reference rotations are first averaged in
        transmission on the angular grid of the first complete rotation (see
        :func:`measured_reference_projections`), which avoids the low-count
        log bias. If ``False`` every reference frame is reconstructed
        individually-weighted (use for unsynchronised or non-repeating angles).
    method:
        ``"fbp"`` or ``"sirt"`` (with non-negativity).
    """
    if combine_rotations:
        turns = split_rotations(reference)
        if not turns:
            raise ValueError("The reference sequence does not contain a complete rotation.")
        grid = reference.angles[turns[0]]
        p_ref, _ = measured_reference_projections(reference_transmissions, reference, grid,
                                                  min_transmission=min_transmission)
        angles = grid
    else:
        p_ref = attenuation(reference_transmissions, min_transmission)
        angles = reference.angles
    if method == "fbp":
        return fbp(p_ref, angles, projector, filter_name=filter_name,
                   weights=angular_weights(angles))
    if method == "sirt":
        return sirt(p_ref, angles, projector, n_iterations=n_iterations, lower=0.0)
    raise ValueError("method must be 'fbp' or 'sirt'.")


def forward_reference_projections(mu_ref: np.ndarray, target_angles: np.ndarray,
                                  projector: Projector, offset_deg: float = 0.0) -> np.ndarray:
    """Reference projections by forward projection of ``mu_ref`` at the target angles.

    ``offset_deg`` is subtracted from the target angles, consistent with an
    offset that was *added* to the reference angles in
    :func:`match_reference_angles`.
    """
    angles = np.asarray(target_angles, dtype=np.float64) - np.deg2rad(offset_deg)
    return projector.forward(mu_ref, angles)


def residual_projections(dynamic: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Residual ``r_k = p_k - p_ref,k`` (positive where attenuation increased)."""
    dynamic = np.asarray(dynamic, dtype=np.float32)
    reference = np.asarray(reference, dtype=np.float32)
    if dynamic.shape != reference.shape:
        raise ValueError(f"Dynamic {dynamic.shape} and reference {reference.shape} projections "
                         "differ in shape.")
    return dynamic - reference


def recover_attenuation(mu_ref: np.ndarray, delta_mu: np.ndarray) -> np.ndarray:
    """Complete attenuation ``mu = mu_ref + delta_mu`` (Eq. 1)."""
    return np.asarray(mu_ref, dtype=np.float32) + np.asarray(delta_mu, dtype=np.float32)


def estimate_center_of_rotation(p0: np.ndarray, p180: np.ndarray, *,
                                search: float | None = None) -> float:
    """Estimate the detector column of the rotation axis from opposing views.

    ``p0`` and ``p180`` are attenuation projections (2D ``rows x cols`` or 1D)
    acquired 180 degrees apart. The mirrored ``p180`` is registered to ``p0``
    by cross-correlation with sub-pixel parabolic refinement.
    """
    a = np.atleast_2d(np.asarray(p0, dtype=np.float64))
    b = np.atleast_2d(np.asarray(p180, dtype=np.float64))[:, ::-1]
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    n = a.shape[1]
    fa = np.fft.rfft(a, 2 * n, axis=1)
    fb = np.fft.rfft(b, 2 * n, axis=1)
    xc = np.fft.irfft(fa * np.conj(fb), 2 * n, axis=1).sum(axis=0)
    shifts = np.concatenate([np.arange(0, n), np.arange(-n, 0)])
    if search is not None:
        xc = np.where(np.abs(shifts) <= 2 * search, xc, -np.inf)
    k = int(np.argmax(xc))
    y0, y1, y2 = xc[k - 1], xc[k], xc[(k + 1) % xc.size]
    denom = y0 - 2 * y1 + y2
    frac = 0.5 * (y0 - y2) / denom if np.isfinite(denom) and denom != 0 else 0.0
    shift = shifts[k] + frac          # a(x) ~ b(x - shift), b is mirrored p180
    return float((n - 1) / 2.0 + shift / 2.0)


def _edge_mask(p_ref: np.ndarray, quantile: float = 0.9) -> np.ndarray:
    g = np.abs(ndimage.sobel(p_ref, axis=-1))
    return g >= np.quantile(g, quantile)


def mismatch_curve(dynamic: np.ndarray, dynamic_angles: np.ndarray,
                   reference_at: Callable[[np.ndarray], np.ndarray],
                   offsets_deg: np.ndarray, *, edge_quantile: float = 0.9) -> dict[str, np.ndarray]:
    """Residual magnitude as a function of an imposed angular offset.

    Parameters
    ----------
    dynamic:
        Dynamic attenuation projections ``(n, rows, cols)``.
    dynamic_angles:
        Their angles in radians.
    reference_at:
        Function returning reference attenuation projections for an array of
        angles (e.g. a forward projection of ``mu_ref``, or interpolation of a
        densely sampled measured reference).
    offsets_deg:
        Candidate angular offsets in degrees, with the same meaning as
        ``offset_deg`` in :func:`match_reference_angles`: the reference is
        evaluated at ``theta_k - offset``.

    Returns
    -------
    dict
        ``offset_deg``, ``rms`` (all pixels), ``edge_rms`` (pixels at strong
        gradients of the reference, where angular mismatch acts most) and
        their values normalised to the minimum over the scanned offsets.
    """
    dynamic = np.asarray(dynamic, dtype=np.float32)
    angles = np.asarray(dynamic_angles, dtype=np.float64)
    offsets = np.asarray(offsets_deg, dtype=np.float64)
    edges = _edge_mask(reference_at(angles), edge_quantile)
    rms, edge_rms = [], []
    for off in offsets:
        r = dynamic - reference_at(angles - np.deg2rad(off))
        rms.append(np.sqrt(np.mean(r ** 2)))
        edge_rms.append(np.sqrt(np.mean(r[edges] ** 2)))
    rms_a, edge_a = np.array(rms), np.array(edge_rms)
    tiny = np.finfo(np.float64).tiny
    return {"offset_deg": offsets, "rms": rms_a, "edge_rms": edge_a,
            "rms_normalized": rms_a / max(rms_a.min(), tiny),
            "edge_rms_normalized": edge_a / max(edge_a.min(), tiny)}


def estimate_angular_offset(dynamic: np.ndarray, dynamic_angles: np.ndarray,
                            reference_at: Callable[[np.ndarray], np.ndarray], *,
                            search_deg: float = 3.0, step_deg: float = 0.1) -> tuple[float, dict]:
    """Estimate a global angular offset between dynamic and reference projections.

    The offset ``delta`` minimising the residual edge energy
    ``|| p_k - p_ref(theta_k - delta) ||`` over a grid ``[-search, search]`` is
    refined by a parabolic fit. Use projections from an interval in which the
    sample changes little, since genuine changes also contribute to the
    residual.

    Returns
    -------
    offset_deg, curve:
        The estimated offset in degrees, to be passed as ``offset_deg`` to
        :func:`match_reference_angles` / :func:`forward_reference_projections`,
        and the :func:`mismatch_curve` data.
    """
    offsets = np.arange(-search_deg, search_deg + 0.5 * step_deg, step_deg)
    curve = mismatch_curve(dynamic, dynamic_angles, reference_at, offsets)
    y = curve["edge_rms"]
    k = int(np.argmin(y))
    best = offsets[k]
    if 0 < k < y.size - 1:
        denom = y[k - 1] - 2 * y[k] + y[k + 1]
        if denom > 0:
            best += 0.5 * step_deg * (y[k - 1] - y[k + 1]) / denom
    return float(best), curve
