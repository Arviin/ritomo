"""Acquisition geometry for continuous-rotation tomography.

This module describes *when* and *at which angle* every projection was
acquired, how projections are grouped into (overlapping) reconstruction
windows, and how angular quadrature weights are assigned for filtered back
projection.

Conventions
-----------
* Angles are stored in **radians** in all numerical code; user-facing
  constructors accept **degrees** (parameter names end in ``_deg``).
* The angle assigned to a projection is the rotation angle at the **centre of
  its exposure**. With continuous rotation every exposure integrates over an
  angular interval ``omega * exposure_time`` (angular blur), which is reported
  by :attr:`ContinuousScan.angular_blur_deg` but not modelled by the
  reconstruction (see the README, "Assumptions").
* The geometry is parallel-beam with a rotation axis parallel to the detector
  columns, so every detector row is an independent 2D reconstruction problem.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "ContinuousScan",
    "Window",
    "sliding_windows",
    "angular_weights",
    "sequence_weights",
    "split_rotations",
]


@dataclass(frozen=True)
class ContinuousScan:
    """Angles and time stamps of a projection sequence.

    Parameters
    ----------
    angles:
        Exposure-centre rotation angles in radians, one per projection, in
        acquisition order. Angles are *unwrapped* (they keep increasing or
        decreasing over several turns, e.g. ``0 ... 4*pi`` for two rotations).
    times:
        Exposure-centre time stamps in seconds, one per projection.
    exposure_time:
        Exposure time per projection in seconds (optional, informative).
    """

    angles: np.ndarray
    times: np.ndarray
    exposure_time: float | None = None

    def __post_init__(self) -> None:
        angles = np.asarray(self.angles, dtype=np.float64).ravel()
        times = np.asarray(self.times, dtype=np.float64).ravel()
        if angles.size == 0:
            raise ValueError("A scan must contain at least one projection.")
        if angles.shape != times.shape:
            raise ValueError(
                f"angles ({angles.size}) and times ({times.size}) must have the same length."
            )
        if not (np.all(np.isfinite(angles)) and np.all(np.isfinite(times))):
            raise ValueError("Angles and times must be finite numbers.")
        if angles.size > 1 and np.any(np.diff(times) <= 0):
            raise ValueError("Time stamps must be strictly increasing (acquisition order).")
        if self.exposure_time is not None and self.exposure_time <= 0:
            raise ValueError("exposure_time must be positive.")
        object.__setattr__(self, "angles", angles)
        object.__setattr__(self, "times", times)

    # ------------------------------------------------------------------ factories
    @classmethod
    def from_rotation(
        cls,
        n_projections: int,
        *,
        frame_interval: float,
        rotation_period: float,
        start_angle_deg: float = 0.0,
        exposure_time: float | None = None,
        first_frame_time: float = 0.0,
        direction: int = 1,
    ) -> ContinuousScan:
        """Angles of an ideal continuous rotation at constant angular velocity.

        Parameters
        ----------
        n_projections:
            Number of acquired frames.
        frame_interval:
            Time between the starts of consecutive frames in seconds
            (``1 / frame_rate``).
        rotation_period:
            Time for one full 360 degree revolution in seconds.
        start_angle_deg:
            Rotation angle at the *centre* of the first exposure, in degrees.
        exposure_time:
            Exposure time per frame (only used for reporting angular blur).
        first_frame_time:
            Exposure-centre time of the first frame in seconds.
        direction:
            ``+1`` for increasing angles, ``-1`` for decreasing angles.
        """
        if n_projections < 1:
            raise ValueError("n_projections must be >= 1.")
        if frame_interval <= 0 or rotation_period <= 0:
            raise ValueError("frame_interval and rotation_period must be positive.")
        if direction not in (1, -1):
            raise ValueError("direction must be +1 or -1.")
        times = first_frame_time + frame_interval * np.arange(n_projections)
        omega = direction * 2.0 * np.pi / rotation_period
        angles = np.deg2rad(start_angle_deg) + omega * (times - first_frame_time)
        return cls(angles=angles, times=times, exposure_time=exposure_time)

    @classmethod
    def from_angles(
        cls,
        angles_deg: np.ndarray,
        times: np.ndarray | None = None,
        *,
        frame_interval: float = 1.0,
        exposure_time: float | None = None,
    ) -> ContinuousScan:
        """Scan from explicitly measured angles (e.g. encoder read-out), in degrees.

        If ``times`` is not given, frames are assumed equally spaced in time
        with ``frame_interval`` seconds.
        """
        angles_deg = np.asarray(angles_deg, dtype=np.float64).ravel()
        if times is None:
            times = frame_interval * np.arange(angles_deg.size)
        return cls(angles=np.deg2rad(angles_deg), times=np.asarray(times),
                   exposure_time=exposure_time)

    # ---------------------------------------------------------------- properties
    def __len__(self) -> int:
        return int(self.angles.size)

    @property
    def angles_deg(self) -> np.ndarray:
        return np.rad2deg(self.angles)

    @property
    def angular_step_deg(self) -> float:
        """Median absolute angular increment between consecutive frames."""
        if len(self) < 2:
            return float("nan")
        return float(np.rad2deg(np.median(np.abs(np.diff(self.angles)))))

    @property
    def angular_velocity_deg(self) -> float:
        """Median angular velocity in degrees per second."""
        if len(self) < 2:
            return float("nan")
        return float(np.rad2deg(np.median(np.diff(self.angles) / np.diff(self.times))))

    @property
    def angular_blur_deg(self) -> float | None:
        """Angle swept during one exposure (``|omega| * exposure_time``)."""
        if self.exposure_time is None or len(self) < 2:
            return None
        return abs(self.angular_velocity_deg) * self.exposure_time

    def subset(self, indices: np.ndarray | slice) -> ContinuousScan:
        """Return the scan restricted to the selected projections."""
        return ContinuousScan(self.angles[indices], self.times[indices], self.exposure_time)

    def shifted(self, offset_deg: float) -> ContinuousScan:
        """Return a copy with all angles shifted by ``offset_deg`` degrees."""
        return ContinuousScan(self.angles + np.deg2rad(offset_deg), self.times,
                              self.exposure_time)


@dataclass(frozen=True)
class Window:
    """A contiguous group of projections reconstructed as one time point.

    Attributes
    ----------
    index:
        Running index of the window.
    start, stop:
        Projection indices ``[start, stop)`` of the window.
    time:
        Assigned time: centre of the acquisition interval, i.e. the mean of
        the exposure-centre times of the first and last projection.
    angular_span_deg:
        Angular coverage ``|theta_last - theta_first| + step`` in degrees.
    max_gap_deg:
        Largest angular gap between consecutive projections (detects missing
        frames).
    """

    index: int
    start: int
    stop: int
    time: float
    angular_span_deg: float
    max_gap_deg: float

    @property
    def n_projections(self) -> int:
        return self.stop - self.start

    @property
    def indices(self) -> np.ndarray:
        return np.arange(self.start, self.stop)


def sliding_windows(
    scan: ContinuousScan,
    *,
    angular_range_deg: float = 180.0,
    step: int = 1,
    first: int = 0,
    last: int | None = None,
) -> list[Window]:
    """Group a continuous projection sequence into overlapping angular windows.

    A window starting at projection ``s`` contains all following projections
    ``k >= s`` whose angle differs from ``theta_s`` by *less* than
    ``angular_range_deg``. For uniform sampling with step ``delta`` this gives
    ``ceil(angular_range / delta)`` projections, e.g. 50 projections of 3.6
    degrees for a 180 degree window. Successive windows start ``step``
    projections apart, so with ``step=1`` adjacent windows share all but one
    projection.

    The window *update interval* (``step`` frames) is the temporal sampling of
    the reconstructed sequence; it is not an independent temporal resolution,
    which is set by the window duration.

    Parameters
    ----------
    scan:
        The projection sequence (angles must be monotonic, as in continuous
        rotation).
    angular_range_deg:
        Angular coverage of each window. 180 degrees is sufficient for
        parallel-beam geometry; 360 degrees can be used to average opposing
        projections at the cost of doubling the window duration.
    step:
        Window shift in projections (>= 1).
    first, last:
        Restrict window *start* indices to ``first <= s < last``.

    Returns
    -------
    list of Window
        Only complete windows (with full angular coverage) are returned.
    """
    if angular_range_deg <= 0:
        raise ValueError("angular_range_deg must be positive.")
    if step < 1:
        raise ValueError("step must be a positive integer.")
    angles = scan.angles
    diffs = np.diff(angles)
    if diffs.size and not (np.all(diffs > 0) or np.all(diffs < 0)):
        raise ValueError(
            "Sliding windows require monotonic (unwrapped) angles in acquisition order. "
            "Unwrap angles that jump back by 360 degrees, e.g. with numpy.unwrap."
        )
    n = len(scan)
    last = n if last is None else min(last, n)
    rng = np.deg2rad(angular_range_deg) - 1e-9
    travelled = np.abs(angles - angles[0])
    step_deg = scan.angular_step_deg if n > 1 else 0.0
    windows: list[Window] = []
    for s in range(max(first, 0), last, step):
        # first index whose angular distance from theta_s reaches the range
        stop = int(np.searchsorted(travelled, travelled[s] + rng, side="left"))
        stop = max(stop, s + 1)
        if stop >= n and travelled[-1] - travelled[s] + np.deg2rad(step_deg) < rng:
            break  # incomplete coverage at the end of the sequence
        stop = min(stop, n)
        seg = angles[s:stop]
        span = np.rad2deg(abs(seg[-1] - seg[0])) + step_deg
        gap = float(np.rad2deg(np.max(np.abs(np.diff(seg))))) if seg.size > 1 else 0.0
        t = 0.5 * (scan.times[s] + scan.times[stop - 1])
        windows.append(Window(len(windows), s, stop, float(t), float(span), gap))
    return windows


def angular_weights(angles: np.ndarray, period: float = np.pi,
                    tolerance: float = 1e-6) -> np.ndarray:
    """Quadrature weights for filtered back projection over arbitrary angles.

    Each projection receives the width of its angular Voronoi cell, computed
    on the circle of circumference ``period`` (``pi`` for parallel-beam data,
    where ``theta`` and ``theta + pi`` are redundant). The weights sum to
    ``period``. For ``n`` uniformly spaced angles over 180 degrees every
    weight equals ``pi / n``, i.e. the standard FBP normalisation; for
    irregular sampling or missing frames the weights compensate the local
    sampling density. Angles that coincide within ``tolerance`` (radians,
    e.g. repeated rotations) share their cell equally.
    """
    angles = np.asarray(angles, dtype=np.float64).ravel()
    n = angles.size
    if n == 0:
        raise ValueError("angles must not be empty.")
    wrapped = np.mod(angles, period)
    order = np.argsort(wrapped, kind="stable")
    sorted_angles = wrapped[order]
    # group coinciding angles (also across the 0/period seam)
    new_group = np.concatenate([[True], np.diff(sorted_angles) > tolerance])
    group = np.cumsum(new_group) - 1
    if group[-1] > 0 and sorted_angles[0] + period - sorted_angles[-1] <= tolerance:
        group[group == group[-1]] = 0
    n_groups = int(group.max()) + 1
    if n_groups == 1:
        weights = np.full(n, period / n)
        return weights
    centers = np.array([sorted_angles[group == g][0] for g in range(n_groups)])
    nxt = np.roll(centers, -1)
    nxt[-1] += period
    prv = np.roll(centers, 1)
    prv[0] -= period
    widths = 0.5 * (nxt - prv)
    counts = np.bincount(group, minlength=n_groups)
    weights = np.empty(n)
    weights[order] = widths[group] / counts[group]
    return weights


def sequence_weights(angles: np.ndarray) -> np.ndarray:
    """Quadrature weights from the local angular spacing of a monotonic sequence.

    ``w_k = |theta_{k+1} - theta_{k-1}| / 2`` (one-sided at the ends). These
    weights depend only on a projection's neighbours in acquisition order, so
    they are identical in every sliding window that contains the projection.
    This makes incremental (add one / remove one projection) FBP updates exact.
    They compensate missing frames inside a window; the small redundancy at
    the seam of a window whose span slightly exceeds 180 degrees is handled by
    normalising the window weights to sum to ``pi``.
    """
    angles = np.asarray(angles, dtype=np.float64).ravel()
    n = angles.size
    if n < 2:
        return np.full(n, np.pi)
    d = np.abs(np.diff(angles))
    w = np.empty(n)
    w[1:-1] = 0.5 * (d[:-1] + d[1:])
    w[0] = d[0]
    w[-1] = d[-1]
    return w


def split_rotations(scan: ContinuousScan, period_deg: float = 360.0) -> list[np.ndarray]:
    """Split a monotonic projection sequence into complete turns.

    Returns a list of index arrays, one per turn of ``period_deg`` degrees,
    counted from the first projection. A trailing incomplete turn is included
    as the last element only if it covers at least 99 percent of a period.
    """
    travelled = np.rad2deg(np.abs(scan.angles - scan.angles[0]))
    turn = np.floor(travelled / period_deg + 1e-9).astype(int)
    groups = [np.flatnonzero(turn == k) for k in range(int(turn.max()) + 1)]
    if groups and len(groups[-1]) > 0:
        last = groups[-1]
        step = scan.angular_step_deg if len(scan) > 1 else 0.0
        covered = travelled[last[-1]] - travelled[last[0]] + step
        if covered < 0.99 * period_deg:
            groups = groups[:-1]
    return [g for g in groups if g.size]
