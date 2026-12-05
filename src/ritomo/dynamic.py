"""Sliding-window reconstruction of continuously acquired projections.

Every :class:`~ritomo.geometry.Window` is reconstructed independently from
its projections. The same engine reconstructs either complete attenuation
projections (conventional time-resolved tomography) or residual projections
(reference-informed reconstruction of ``delta_mu``).

Incremental FBP
---------------
FBP is linear and, with per-projection quadrature weights that do not
depend on the window (:func:`~ritomo.geometry.sequence_weights`), the
unnormalised back projection of window ``w + 1`` follows from window ``w`` by
back-projecting only the projections that enter and leave the window:

    S_{w+1} = S_w + sum_{k in}  w_k B q_k - sum_{k out} w_k B q_k,

followed by the scalar normalisation ``pi / sum_window(w_k)``. For a window
shift of one projection this replaces ~N back projections by two, while
giving the same result as a direct reconstruction (up to floating-point
round-off; the accumulator is float64 and is periodically recomputed).
This optimisation is an addition to the workflow described in the
accompanying manuscript and does not change its results.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from .algorithms import filter_projections, sirt
from .geometry import ContinuousScan, Window, sequence_weights
from .projectors import Projector

__all__ = ["FBPSettings", "SIRTSettings", "reconstruct_windows"]


@dataclass
class FBPSettings:
    """Options for filtered back projection."""

    filter_name: str = "ram-lak"
    padding: str = "edge"
    cutoff: float = 1.0
    incremental: bool = True
    refresh_every: int = 200


@dataclass
class SIRTSettings:
    """Options for SIRT.

    ``lower``/``upper`` may be scalars or arrays broadcastable to the volume
    (e.g. ``lower = -mu_ref`` for residual reconstruction with non-negative
    total attenuation). ``mask`` restricts the reconstruction support.
    """

    n_iterations: int = 100
    lower: float | np.ndarray | None = None
    upper: float | np.ndarray | None = None
    mask: np.ndarray | None = None
    relaxation: float = 1.0


def reconstruct_windows(projections: np.ndarray, scan: ContinuousScan, windows: Sequence[Window],
                        projector: Projector, *, method: str = "fbp",
                        fbp_settings: FBPSettings | None = None,
                        sirt_settings: SIRTSettings | None = None,
                        frame_offset: int = 0) -> Iterator[tuple[Window, np.ndarray]]:
    """Reconstruct a sequence of windows, yielding ``(window, volume)`` pairs.

    Parameters
    ----------
    projections:
        Line-integral projections ``(n_frames, rows, n_det)``: attenuation
        ``-ln T`` (conventional) or residuals ``p - p_ref`` (reference-informed).
        Frame ``i`` of this array corresponds to scan index ``frame_offset + i``.
    scan:
        The complete scan; window indices refer to it.
    windows:
        Windows to reconstruct, in increasing order of ``start``.
    method:
        ``"fbp"`` or ``"sirt"``.
    frame_offset:
        Scan index of ``projections[0]`` (allows passing only the frames that
        the windows use).

    Yields
    ------
    (Window, numpy.ndarray)
        The window and its reconstruction ``(rows, n, n)`` in inverse units of
        ``projector.pixel_size``.
    """
    projections = np.asarray(projections, dtype=np.float32)
    if projections.ndim != 3:
        raise ValueError("projections must have shape (frames, rows, detector columns).")
    if not windows:
        return
    lo = min(w.start for w in windows) - frame_offset
    hi = max(w.stop for w in windows) - frame_offset
    if lo < 0 or hi > projections.shape[0]:
        raise ValueError("The windows need projections that are not contained in 'projections' "
                         f"(scan frames {lo + frame_offset}..{hi + frame_offset - 1}, available "
                         f"{frame_offset}..{frame_offset + projections.shape[0] - 1}).")
    if method == "fbp":
        yield from _fbp_windows(projections, scan, windows, projector,
                                fbp_settings or FBPSettings(), frame_offset)
    elif method == "sirt":
        s = sirt_settings or SIRTSettings()
        for w in windows:
            sl = slice(w.start - frame_offset, w.stop - frame_offset)
            vol = sirt(projections[sl], scan.angles[w.start:w.stop], projector,
                       n_iterations=s.n_iterations, lower=s.lower, upper=s.upper,
                       mask=s.mask, relaxation=s.relaxation)
            yield w, vol
    else:
        raise ValueError("method must be 'fbp' or 'sirt'.")


def _fbp_windows(projections: np.ndarray, scan: ContinuousScan, windows: Sequence[Window],
                 projector: Projector, s: FBPSettings, offset: int
                 ) -> Iterator[tuple[Window, np.ndarray]]:
    weights = sequence_weights(scan.angles)
    angles = scan.angles
    scale = np.float32(np.pi / projector.pixel_size)

    def filtered(idx: np.ndarray) -> np.ndarray:
        return filter_projections(projections[idx - offset], s.filter_name,
                                  padding=s.padding, cutoff=s.cutoff)

    def back(idx: np.ndarray) -> np.ndarray:
        if idx.size == 0:
            return 0.0
        return projector.backproject(filtered(idx), angles[idx], weights[idx]).astype(np.float64)

    acc: np.ndarray | None = None
    members = np.empty(0, dtype=np.int64)
    since_refresh = 0
    for w in windows:
        new = w.indices
        if acc is None or not s.incremental or since_refresh >= s.refresh_every:
            acc = back(new)
            since_refresh = 0
        else:
            leaving = np.setdiff1d(members, new, assume_unique=True)
            entering = np.setdiff1d(new, members, assume_unique=True)
            if leaving.size + entering.size >= new.size:
                acc = back(new)
                since_refresh = 0
            else:
                acc = acc + back(entering) - back(leaving)
                since_refresh += 1
        members = new
        total_w = float(weights[new].sum())
        yield w, (acc * (scale / total_w)).astype(np.float32)
