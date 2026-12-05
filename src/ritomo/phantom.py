"""Synthetic dynamic phantoms with analytic projections.

The phantom consists of a cylindrical container, stationary spherical grains
and liquid bodies (spheres) whose centre and radius may change linearly in
time. Projections are computed *analytically* (exact chord lengths through
spheres and cylinders), with sub-pixel, sub-exposure angular and temporal
integration of the transmitted intensity and Poisson counting noise. Because
the data are not generated with the reconstruction's own projector, the
validation avoids the "inverse crime".

All lengths are in the same physical unit as ``pixel_size`` (e.g. cm);
attenuation coefficients are in its inverse unit.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .geometry import ContinuousScan

__all__ = ["Sphere", "Container", "DynamicPhantom", "PhantomParameters",
           "make_granular_phantom", "DetectorModel", "simulate_transmission",
           "detector_counts", "simulate_projections", "simulate_open_beam"]


@dataclass(frozen=True)
class Sphere:
    """A sphere moving and changing radius linearly between times ``t0`` and ``t1``.

    Stationary spheres have identical start and end states.
    """

    center0: tuple[float, float, float]
    radius0: float
    mu: float
    center1: tuple[float, float, float] | None = None
    radius1: float | None = None
    t0: float = 0.0
    t1: float = 0.0
    label: str = "grain"

    @property
    def is_dynamic(self) -> bool:
        return ((self.center1 is not None and tuple(self.center1) != tuple(self.center0))
                or (self.radius1 is not None and self.radius1 != self.radius0))

    def state(self, t: float) -> tuple[np.ndarray, float]:
        """Centre and radius at time ``t``."""
        c0 = np.asarray(self.center0, dtype=np.float64)
        if not self.is_dynamic:
            return c0, float(self.radius0)
        c1 = c0 if self.center1 is None else np.asarray(self.center1, dtype=np.float64)
        r1 = self.radius0 if self.radius1 is None else self.radius1
        f = 0.0 if self.t1 <= self.t0 else float(np.clip((t - self.t0) / (self.t1 - self.t0), 0, 1))
        return c0 + f * (c1 - c0), float(self.radius0 + f * (r1 - self.radius0))


@dataclass(frozen=True)
class Container:
    """Vertical cylindrical shell centred on the rotation axis."""

    outer_radius: float
    inner_radius: float
    mu: float


@dataclass
class DynamicPhantom:
    """Container plus spheres; provides analytic projections and voxelisation."""

    spheres: list[Sphere]
    container: Container | None = None

    # -------------------------------------------------------- projections
    def line_integrals(self, theta: float, t: float, s: np.ndarray, z: np.ndarray,
                       which: str = "all") -> np.ndarray:
        """Line integrals for detector coordinates ``s`` (columns) and ``z`` (rows).

        ``s`` and ``z`` are broadcastable arrays in physical units; the ray at
        ``(s, z)`` is perpendicular to the direction ``(cos theta, sin theta)``.
        ``which`` selects ``"all"``, ``"static"`` or ``"dynamic"`` components.
        """
        s, z = np.broadcast_arrays(np.asarray(s, dtype=np.float64), np.asarray(z, dtype=np.float64))
        out = np.zeros(s.shape)
        c, sn = np.cos(theta), np.sin(theta)
        if self.container is not None and which in ("all", "static"):
            ro, ri = self.container.outer_radius, self.container.inner_radius
            out += self.container.mu * 2.0 * (np.sqrt(np.clip(ro ** 2 - s ** 2, 0, None))
                                              - np.sqrt(np.clip(ri ** 2 - s ** 2, 0, None)))
        for sph in self.spheres:
            if which == "static" and sph.is_dynamic or which == "dynamic" and not sph.is_dynamic:
                continue
            cen, rad = sph.state(t)
            if rad <= 0:
                continue
            sc = cen[0] * c + cen[1] * sn
            d2 = (s - sc) ** 2 + (z - cen[2]) ** 2
            out += sph.mu * 2.0 * np.sqrt(np.clip(rad ** 2 - d2, 0, None))
        return out

    # -------------------------------------------------------- voxelisation
    def voxelize(self, t: float | np.ndarray, n: int, n_rows: int, pixel_size: float, *,
                 which: str = "all", supersample: int = 3) -> np.ndarray:
        """Attenuation volume ``(n_rows, n, n)`` at time ``t``.

        Partial-volume effects are modelled by ``supersample^3`` sub-voxels.
        If ``t`` is an array, the volume is averaged over these times (e.g.
        over a reconstruction window).
        """
        times = np.atleast_1d(np.asarray(t, dtype=np.float64))
        vol = np.zeros((n_rows, n, n))
        ss = int(supersample)
        sub = (np.arange(ss) + 0.5) / ss - 0.5
        if self.container is not None and which in ("all", "static"):
            vol += self._voxelize_container(n, pixel_size, ss)[None]
        for sph in self.spheres:
            if which == "static" and sph.is_dynamic or which == "dynamic" and not sph.is_dynamic:
                continue
            for tt in times:
                cen, rad = sph.state(tt)
                if rad > 0:
                    self._add_sphere(vol, cen, rad, sph.mu / times.size, pixel_size, sub)
        return vol.astype(np.float32)

    def _voxelize_container(self, n: int, px: float, ss: int) -> np.ndarray:
        idx = (np.arange(n * ss) + 0.5) / ss - 0.5 - (n - 1) / 2.0
        xx, yy = np.meshgrid(idx * px, -idx * px)
        r2 = xx ** 2 + yy ** 2
        c = self.container
        fine = np.where((r2 <= c.outer_radius ** 2) & (r2 > c.inner_radius ** 2), c.mu, 0.0)
        return fine.reshape(n, ss, n, ss).mean(axis=(1, 3))

    @staticmethod
    def _add_sphere(vol: np.ndarray, cen: np.ndarray, rad: float, mu: float, px: float,
                    sub: np.ndarray) -> None:
        n_rows, n, _ = vol.shape
        half, half_z = (n - 1) / 2.0, (n_rows - 1) / 2.0
        col_c = cen[0] / px + half
        row_c = half - cen[1] / px
        lay_c = cen[2] / px + half_z
        r = rad / px
        c0, c1 = max(0, int(np.floor(col_c - r - 1))), min(n, int(np.ceil(col_c + r + 2)))
        r0, r1 = max(0, int(np.floor(row_c - r - 1))), min(n, int(np.ceil(row_c + r + 2)))
        l0, l1 = max(0, int(np.floor(lay_c - r - 1))), min(n_rows, int(np.ceil(lay_c + r + 2)))
        if c0 >= c1 or r0 >= r1 or l0 >= l1:
            return
        ll = (np.arange(l0, l1)[:, None] + sub[None, :]).ravel()
        rr = (np.arange(r0, r1)[:, None] + sub[None, :]).ravel()
        cc = (np.arange(c0, c1)[:, None] + sub[None, :]).ravel()
        L, R, C = np.meshgrid(ll - lay_c, rr - row_c, cc - col_c, indexing="ij")
        inside = (L ** 2 + R ** 2 + C ** 2 <= r ** 2).astype(np.float64)
        ss = sub.size
        frac = inside.reshape(l1 - l0, ss, r1 - r0, ss, c1 - c0, ss).mean(axis=(1, 3, 5))
        vol[l0:l1, r0:r1, c0:c1] += mu * frac

    def labels(self, n: int, n_rows: int, pixel_size: float, t: float | np.ndarray = 0.0,
               label: str | Sequence[str] | None = None, dynamic: bool | None = None,
               margin: float = 0.0) -> np.ndarray:
        """Boolean mask of sphere interiors (voxel centres).

        ``t`` may be an array of times (union over time). ``label`` selects
        spheres by label, ``dynamic`` by whether they change, and ``margin``
        (physical units) shrinks (positive) or grows (negative) the radii.
        """
        mask = np.zeros((n_rows, n, n), dtype=bool)
        labels = None if label is None else ({label} if isinstance(label, str) else set(label))
        for sph in self.spheres:
            if labels is not None and sph.label not in labels:
                continue
            if dynamic is not None and sph.is_dynamic != dynamic:
                continue
            for tt in np.atleast_1d(t):
                self._mask_sphere(mask, sph, float(tt), pixel_size, margin)
        return mask

    def _mask_sphere(self, mask, sph, t, pixel_size, margin):
        cen, rad = sph.state(t)
        rad -= margin
        if rad > 0:
            tmp = np.zeros(mask.shape)
            self._add_sphere(tmp, cen, rad, 1.0, pixel_size, np.array([0.0]))
            mask |= tmp > 0.5


@dataclass
class PhantomParameters:
    """Parameters of :func:`make_granular_phantom` (lengths in physical units).

    The defaults describe a generic granular packing in a thin-walled
    cylinder; they are chosen for demonstration purposes only.
    """

    container_outer_radius: float = 1.5
    container_wall: float = 0.1
    mu_container: float = 0.1
    grain_radii: tuple[float, ...] = (0.12, 0.20)
    grain_fraction: float = 0.35
    mu_grain: float = 0.6
    mu_liquid: float = 1.5
    n_retained_bodies: int = 4
    liquid_radius: tuple[float, float] = (0.05, 0.09)
    height: float = 0.5
    events: dict = field(default_factory=lambda: {
        "shrinking": 2, "splitting": 1, "moving": 1, "growing": 1})


def _random_sphere_packing(rng, radii, fraction, r_cyl, z_half, reserved, max_tries=20000):
    volume = np.pi * r_cyl ** 2 * 2 * (z_half + max(radii))
    target = fraction * volume
    placed: list[tuple[np.ndarray, float]] = []
    blocked = list(reserved)
    filled, tries = 0.0, 0
    while filled < target and tries < max_tries:
        tries += 1
        rad = float(rng.choice(radii))
        rho = (r_cyl - rad) * np.sqrt(rng.random())
        phi = rng.random() * 2 * np.pi
        z = (rng.random() * 2 - 1) * (z_half + rad)
        c = np.array([rho * np.cos(phi), rho * np.sin(phi), z])
        if all(np.linalg.norm(c - p) >= rad + q + 0.005 for p, q in placed + blocked):
            placed.append((c, rad))
            filled += 4 / 3 * np.pi * rad ** 3
    return placed


def make_granular_phantom(params: PhantomParameters | None = None, *, t_start: float = 0.0,
                          t_end: float = 1.0, seed: int = 0) -> DynamicPhantom:
    """Random granular packing with retained and evolving liquid bodies.

    Liquid events take place between ``t_start`` and ``t_end``:

    * ``shrinking``: a body loses volume (negative attenuation change);
    * ``splitting``: two touching bodies separate (loss of connectivity);
    * ``moving``: a body is displaced (paired positive/negative changes);
    * ``growing``: a body forms where there was none (positive change).

    Additional ``n_retained_bodies`` liquid bodies remain unchanged.
    """
    p = params or PhantomParameters()
    rng = np.random.default_rng(seed)
    r_in = p.container_outer_radius - p.container_wall
    z_half = p.height / 2
    spheres: list[Sphere] = []
    occupied: list[tuple[np.ndarray, float]] = []   # liquid bodies are placed first

    def free(c, r, margin=0.01):
        if np.hypot(c[0], c[1]) + r > r_in - margin or abs(c[2]) > z_half:
            return False
        return all(np.linalg.norm(c - q) >= r + qr + margin for q, qr in occupied)

    def draw(r, extra=None, tries=5000):
        for _ in range(tries):
            rho = (r_in - r) * np.sqrt(rng.random())
            phi = rng.random() * 2 * np.pi
            z = (rng.random() * 2 - 1) * max(z_half - r, 0.3 * z_half)   # bodies may be cut by the slab
            c = np.array([rho * np.cos(phi), rho * np.sin(phi), z])
            if free(c, r) and (extra is None or extra(c)):
                return c
        raise RuntimeError("Could not place a liquid body; reduce the grain fraction or body sizes.")

    duration = t_end - t_start

    def window():
        a = t_start + duration * rng.uniform(0.0, 0.3)
        b = a + duration * rng.uniform(0.4, 0.7)
        return a, min(b, t_end)

    def radius():
        return float(rng.uniform(*p.liquid_radius))

    for _ in range(p.n_retained_bodies):
        r = radius()
        c = draw(r)
        occupied.append((c, r))
        spheres.append(Sphere(tuple(c), r, p.mu_liquid, label="retained"))
    for _ in range(p.events.get("shrinking", 0)):
        r = radius() * 1.2
        c = draw(r)
        occupied.append((c, r))
        a, b = window()
        spheres.append(Sphere(tuple(c), r, p.mu_liquid, radius1=0.25 * r, t0=a, t1=b,
                              label="shrinking"))
    for _ in range(p.events.get("growing", 0)):
        r = radius()
        c = draw(r)
        occupied.append((c, r))
        a, b = window()
        spheres.append(Sphere(tuple(c), 0.0, p.mu_liquid, radius1=r, t0=a, t1=b, label="growing"))
    for _ in range(p.events.get("moving", 0)):
        r = radius()
        shift = np.array([*(rng.normal(size=2)), 0.0])
        shift *= 2.5 * r / np.linalg.norm(shift)
        c = draw(r, extra=lambda c, r=r, shift=shift: free(c + shift, r) and free(c + 0.5 * shift, r))
        occupied += [(c, r), (c + 0.5 * shift, r), (c + shift, r)]
        a, b = window()
        spheres.append(Sphere(tuple(c), r, p.mu_liquid, center1=tuple(c + shift), t0=a, t1=b,
                              label="moving"))
    for _ in range(p.events.get("splitting", 0)):
        r = radius()
        d = np.array([*(rng.normal(size=2)), 0.0])
        d /= np.linalg.norm(d)
        sep = 1.5 * r

        def ok(c, r=r, d=d, sep=sep):
            return all(free(c + sgn * (r + sep) * d, r) for sgn in (-1, 1))

        c = draw(r, extra=ok)
        occupied += [(c + sgn * (r + k) * d, r) for sgn in (-1, 1) for k in (0.0, sep)]
        a, b = window()
        for sgn in (-1, 1):
            spheres.append(Sphere(tuple(c + sgn * r * d), r, p.mu_liquid,
                                  center1=tuple(c + sgn * (r + sep) * d), radius1=0.8 * r,
                                  t0=a, t1=b, label="splitting"))
    grains = _random_sphere_packing(rng, p.grain_radii, p.grain_fraction, r_in, z_half, occupied)
    spheres = [Sphere(tuple(c), r, p.mu_grain, label="grain") for c, r in grains] + spheres
    container = Container(p.container_outer_radius, r_in, p.mu_container)
    return DynamicPhantom(spheres, container)


@dataclass
class DetectorModel:
    """Detector and counting-statistics model for :func:`simulate_projections`.

    Attributes
    ----------
    n_det, n_rows:
        Detector columns and rows.
    pixel_size:
        Pixel size in physical units (equal to the voxel size).
    incident_counts:
        Mean detected open-beam counts per pixel and frame (sets the noise).
    dark_level, read_noise:
        Dark-current offset and Gaussian read-out noise (counts).
    dose_fluctuation:
        Relative standard deviation of the frame-to-frame incident intensity.
    subpixels, subframes:
        Sub-samples per pixel side and per exposure for integrating the
        transmitted intensity over pixel area and the rotation during the
        exposure.
    """

    n_det: int
    n_rows: int
    pixel_size: float
    incident_counts: float = 200.0
    dark_level: float = 100.0
    read_noise: float = 2.0
    dose_fluctuation: float = 0.0
    subpixels: int = 2
    subframes: int = 5

    @property
    def s(self) -> np.ndarray:
        return (np.arange(self.n_det) - (self.n_det - 1) / 2.0) * self.pixel_size

    @property
    def z(self) -> np.ndarray:
        return (np.arange(self.n_rows) - (self.n_rows - 1) / 2.0) * self.pixel_size


def simulate_transmission(phantom: DynamicPhantom, scan: ContinuousScan,
                          detector: DetectorModel) -> np.ndarray:
    """Noise-free transmission ``(n_frames, n_rows, n_det)`` of a continuous scan.

    Each frame integrates ``exp(-line integral)`` over the pixel area
    (``subpixels^2`` samples) and over the exposure (``subframes`` samples of
    rotation angle and time, using ``scan.exposure_time``).
    """
    d = detector
    sp = d.subpixels
    off = ((np.arange(sp) + 0.5) / sp - 0.5) * d.pixel_size
    S = d.s[None, :, None, None] + off[None, None, :, None]       # (1, det, sp, 1)
    Z = d.z[:, None, None, None] + off[None, None, None, :]       # (rows, 1, 1, sp)
    exp_t = scan.exposure_time or 0.0
    omega = np.deg2rad(scan.angular_velocity_deg) if len(scan) > 1 else 0.0
    nf = max(1, d.subframes) if exp_t > 0 else 1
    frac = (np.arange(nf) + 0.5) / nf - 0.5
    out = np.empty((len(scan), d.n_rows, d.n_det), dtype=np.float32)
    for k in range(len(scan)):
        trans = np.zeros((d.n_rows, d.n_det))
        for f in frac:
            li = phantom.line_integrals(scan.angles[k] + omega * exp_t * f,
                                        scan.times[k] + exp_t * f, S, Z)   # (rows, det, sp, sp)
            trans += np.exp(-li).mean(axis=(2, 3))
        out[k] = trans / frac.size
    return out


def detector_counts(transmission: np.ndarray, detector: DetectorModel,
                    rng: np.random.Generator | None = None, *,
                    dose: np.ndarray | None = None) -> np.ndarray:
    """Raw detector images from transmissions: Poisson counts, dark offset, read noise.

    ``dose`` are per-frame relative incident intensities (default: drawn with
    standard deviation ``detector.dose_fluctuation``).
    """
    rng = rng or np.random.default_rng()
    t = np.asarray(transmission, dtype=np.float64)
    if dose is None:
        dose = 1.0 + detector.dose_fluctuation * rng.standard_normal(t.shape[0])
    expected = detector.incident_counts * np.asarray(dose)[:, None, None] * t
    counts = rng.poisson(expected).astype(np.float64)
    if detector.read_noise > 0:
        counts += detector.read_noise * rng.standard_normal(counts.shape)
    return (counts + detector.dark_level).astype(np.float32)


def simulate_projections(phantom: DynamicPhantom, scan: ContinuousScan, detector: DetectorModel,
                         rng: np.random.Generator | None = None) -> np.ndarray:
    """Raw detector counts of a continuous scan (see :func:`simulate_transmission`)."""
    return detector_counts(simulate_transmission(phantom, scan, detector), detector, rng)


def simulate_open_beam(detector: DetectorModel, n_frames: int, rng: np.random.Generator | None = None,
                       *, dark: bool = False) -> np.ndarray:
    """Open-beam (``dark=False``) or dark-current (``dark=True``) frames."""
    rng = rng or np.random.default_rng()
    shape = (n_frames, detector.n_rows, detector.n_det)
    signal = np.zeros(shape) if dark else rng.poisson(detector.incident_counts, size=shape).astype(np.float64)
    noise = detector.read_noise * rng.standard_normal(shape) if detector.read_noise > 0 else 0.0
    return (signal + noise + detector.dark_level).astype(np.float32)
