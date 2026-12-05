"""Parallel-beam projection operators.

Two interchangeable back ends are provided:

``"numpy"`` (default, always available)
    A CPU implementation based on NumPy/SciPy. Forward projection uses
    Joseph's method (linear interpolation along rays, Joseph 1982); the
    :meth:`~Projector.adjoint` is its exact matrix transpose, so the pair is
    suitable for iterative reconstruction. The FBP back projection
    (:meth:`~Projector.backproject`) is a standard pixel-driven, linearly
    interpolating back projector. System-matrix blocks are cached per angle,
    which makes overlapping sliding windows cheap.

``"astra"``
    The ASTRA Toolbox (van Aarle et al. 2015, 2016). On a CUDA-capable GPU the
    3D parallel-beam GPU projectors are used; without GPU the 2D CPU
    ``"linear"`` (Joseph-type) projector is used slice by slice.

Geometry conventions (shared by both back ends and identical to ASTRA's
``parallel`` geometry)
--------------------------------------------------------------------------
* A slice is an ``(n, n)`` array indexed ``[row, col]``; pixel centres are at
  ``x = col - (n - 1)/2`` and ``y = (n - 1)/2 - row`` in pixel units.
* A projection at angle ``theta`` maps the point ``(x, y)`` to the detector
  coordinate ``s = x cos(theta) + y sin(theta)``; the rotation axis projects
  onto detector column ``center`` (default ``(n_det - 1)/2``), i.e. detector
  column ``j`` has coordinate ``s_j = j - center``.
* Data layouts: projections ``(n_angles, n_rows, n_det)``; volumes
  ``(n_rows, n, n)`` where detector row ``r`` reconstructs slice ``r``.
* ``pixel_size`` (physical length of a detector/voxel pixel) converts line
  integrals to physical units: attenuation coefficients are returned in
  inverse units of ``pixel_size`` (e.g. cm^-1 for ``pixel_size`` in cm).
"""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp

__all__ = ["Projector", "NumpyProjector", "AstraProjector", "make_projector",
           "astra_available", "astra_cuda_available"]


def _as_volume(volume: np.ndarray) -> tuple[np.ndarray, bool]:
    volume = np.asarray(volume, dtype=np.float32)
    if volume.ndim == 2:
        return volume[None], True
    if volume.ndim != 3:
        raise ValueError(f"Expected a 2D slice or a 3D (rows, n, n) volume, got shape {volume.shape}.")
    return volume, False


def _as_sinogram(sino: np.ndarray, n_angles: int) -> tuple[np.ndarray, bool]:
    sino = np.asarray(sino, dtype=np.float32)
    if sino.ndim == 2:
        sino, squeeze = sino[:, None, :], True
    elif sino.ndim == 3:
        squeeze = False
    else:
        raise ValueError("Expected projections of shape (angles, rows, det) or (angles, det), "
                         f"got {sino.shape}.")
    if sino.shape[0] != n_angles:
        raise ValueError(f"Number of projections ({sino.shape[0]}) does not match the number "
                         f"of angles ({n_angles}).")
    return sino, squeeze


class Projector:
    """Common interface of the projection back ends.

    Parameters
    ----------
    n_det:
        Number of detector columns.
    n:
        Width of the reconstructed square slice in pixels (default ``n_det``).
    center:
        Detector column (may be fractional) onto which the rotation axis
        projects. Default: the detector centre ``(n_det - 1) / 2``.
    pixel_size:
        Physical pixel size; attenuation is expressed in its inverse unit.
    """

    name = "base"

    def __init__(self, n_det: int, n: int | None = None, center: float | None = None,
                 pixel_size: float = 1.0) -> None:
        if n_det < 2:
            raise ValueError("n_det must be at least 2.")
        if pixel_size <= 0:
            raise ValueError("pixel_size must be positive.")
        self.n_det = int(n_det)
        self.n = int(n if n is not None else n_det)
        self.center = float((self.n_det - 1) / 2 if center is None else center)
        self.pixel_size = float(pixel_size)

    # Subclasses implement the unit-pixel operators.
    def _forward(self, vol: np.ndarray, angles: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _adjoint(self, sino: np.ndarray, angles: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _backproject(self, sino: np.ndarray, angles: np.ndarray, weights: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    # ------------------------------------------------------------- public API
    def forward(self, volume: np.ndarray, angles: np.ndarray) -> np.ndarray:
        """Line integrals ``A mu`` of a volume at the given angles (radians).

        Returns an array ``(n_angles, n_rows, n_det)`` (or ``(n_angles, n_det)``
        for a single 2D slice).
        """
        angles = np.atleast_1d(np.asarray(angles, dtype=np.float64))
        vol, squeeze = _as_volume(volume)
        if vol.shape[1:] != (self.n, self.n):
            raise ValueError(f"Volume slices must be ({self.n}, {self.n}), got {vol.shape[1:]}.")
        out = self._forward(vol, angles) * np.float32(self.pixel_size)
        return out[:, 0, :] if squeeze else out

    def adjoint(self, sino: np.ndarray, angles: np.ndarray) -> np.ndarray:
        """Matched back projection ``A^T p`` (transpose of :meth:`forward`)."""
        angles = np.atleast_1d(np.asarray(angles, dtype=np.float64))
        sino, squeeze = _as_sinogram(sino, angles.size)
        self._check_det(sino)
        out = self._adjoint(sino, angles) * np.float32(self.pixel_size)
        return out[0] if squeeze else out

    def backproject(self, sino: np.ndarray, angles: np.ndarray,
                    weights: np.ndarray | None = None) -> np.ndarray:
        """Interpolating back projection ``sum_k w_k q_k(s(x, y))`` used by FBP.

        No ray-length weighting and no ``pixel_size`` scaling are applied:
        a constant sinogram of value ``c`` back-projects to ``c * sum(w)``
        inside the field of view.
        """
        angles = np.atleast_1d(np.asarray(angles, dtype=np.float64))
        sino, squeeze = _as_sinogram(sino, angles.size)
        self._check_det(sino)
        w = np.ones(angles.size) if weights is None else np.asarray(weights, dtype=np.float64)
        if w.shape != angles.shape:
            raise ValueError("weights must have one entry per angle.")
        out = self._backproject(sino, angles, w)
        return out[0] if squeeze else out

    def _check_det(self, sino: np.ndarray) -> None:
        if sino.shape[-1] != self.n_det:
            raise ValueError(f"Projections have {sino.shape[-1]} detector columns, expected {self.n_det}.")

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(n_det={self.n_det}, n={self.n}, center={self.center:.2f}, "
                f"pixel_size={self.pixel_size:g})")


class NumpyProjector(Projector):
    """CPU projector (Joseph forward / exact transpose / pixel-driven FBP back projection).

    Parameters
    ----------
    cache_bytes:
        Memory budget for cached per-angle system-matrix blocks (default
        1 GiB). Each block has ``~2 n n_det`` non-zeros (8 bytes each).
    n_threads:
        Number of worker threads (default: number of CPUs, at most 8).
    """

    name = "numpy"

    def __init__(self, n_det: int, n: int | None = None, center: float | None = None,
                 pixel_size: float = 1.0, *, cache_bytes: int = 1 << 30,
                 n_threads: int | None = None) -> None:
        super().__init__(n_det, n, center, pixel_size)
        self.cache_bytes = int(cache_bytes)
        self.n_threads = int(n_threads or min(8, os.cpu_count() or 1))
        self._cache: OrderedDict[float, sp.csr_matrix] = OrderedDict()
        self._cache_size = 0
        self._lock = threading.Lock()
        half = (self.n - 1) / 2.0
        coords = np.arange(self.n, dtype=np.float64) - half
        self._x = coords                    # x of column index
        self._y = -coords                   # y of row index (row 0 at the top)

    # -------------------------------------------------------- system matrix
    def _block(self, theta: float) -> sp.csr_matrix:
        """Joseph system-matrix block ``(n_det, n*n)`` for one angle (unit pixels)."""
        key = round(float(theta), 12)
        with self._lock:
            blk = self._cache.get(key)
            if blk is not None:
                self._cache.move_to_end(key)
                return blk
        blk = self._build_block(theta)
        nbytes = blk.data.nbytes + blk.indices.nbytes + blk.indptr.nbytes
        with self._lock:
            if nbytes <= self.cache_bytes:
                self._cache[key] = blk
                self._cache_size += nbytes
                while self._cache_size > self.cache_bytes and self._cache:
                    _, old = self._cache.popitem(last=False)
                    self._cache_size -= old.data.nbytes + old.indices.nbytes + old.indptr.nbytes
        return blk

    def _build_block(self, theta: float) -> sp.csr_matrix:
        n, n_det = self.n, self.n_det
        c, s = np.cos(theta), np.sin(theta)
        det = np.arange(n_det, dtype=np.float64) - self.center          # s_j
        half = (n - 1) / 2.0
        if abs(c) >= abs(s):
            # Ray direction (sin, -cos) is closer to the y axis: march over rows.
            # x(row) = (s_j - y sin) / cos
            y = self._y[None, :]                                           # (1, n)
            xf = (det[:, None] - y * s) / c + half                        # fractional column
            step = 1.0 / abs(c)
            i0 = np.floor(xf).astype(np.int64)
            f = xf - i0
            rows_img = np.broadcast_to(np.arange(n)[None, :], xf.shape)
            cols = [(i0, 1.0 - f), (i0 + 1, f)]
            flat = [(rows_img * n + ci, wi, (ci >= 0) & (ci < n)) for ci, wi in cols]
        else:
            # March over columns: y(col) = (s_j - x cos) / sin
            x = self._x[None, :]
            yf = (det[:, None] - x * c) / s                                # y coordinate
            rf = half - yf                                                 # fractional row
            step = 1.0 / abs(s)
            i0 = np.floor(rf).astype(np.int64)
            f = rf - i0
            cols_img = np.broadcast_to(np.arange(n)[None, :], rf.shape)
            rws = [(i0, 1.0 - f), (i0 + 1, f)]
            flat = [(ri * n + cols_img, wi, (ri >= 0) & (ri < n)) for ri, wi in rws]
        det_idx = np.broadcast_to(np.arange(n_det)[:, None], (n_det, n))
        r_list, c_list, v_list = [], [], []
        for idx, w, valid in flat:
            valid = valid & (w > 0)
            r_list.append(det_idx[valid])
            c_list.append(idx[valid])
            v_list.append(w[valid] * step)
        rows = np.concatenate(r_list)
        cols_ = np.concatenate(c_list)
        vals = np.concatenate(v_list).astype(np.float32)
        mat = sp.csr_matrix((vals, (rows, cols_)), shape=(n_det, n * n))
        mat.sum_duplicates()
        return mat

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()
            self._cache_size = 0

    # ---------------------------------------------------------- operators
    def _map_angles(self, func, n_angles: int) -> None:
        if self.n_threads > 1 and n_angles > 1:
            with ThreadPoolExecutor(self.n_threads) as pool:
                list(pool.map(func, range(n_angles)))
        else:
            for k in range(n_angles):
                func(k)

    def _forward(self, vol: np.ndarray, angles: np.ndarray) -> np.ndarray:
        n_rows = vol.shape[0]
        x = np.ascontiguousarray(vol.reshape(n_rows, -1).T)               # (n*n, rows)
        out = np.empty((angles.size, n_rows, self.n_det), dtype=np.float32)

        def work(k: int) -> None:
            out[k] = (self._block(angles[k]) @ x).T

        self._map_angles(work, angles.size)
        return out

    def _adjoint(self, sino: np.ndarray, angles: np.ndarray) -> np.ndarray:
        n_rows = sino.shape[1]
        n_chunks = max(1, min(self.n_threads, angles.size))
        bounds = np.linspace(0, angles.size, n_chunks + 1).astype(int)
        partial = [np.zeros((self.n * self.n, n_rows), dtype=np.float32) for _ in range(n_chunks)]

        def work(c: int) -> None:
            acc = partial[c]
            for k in range(bounds[c], bounds[c + 1]):
                acc += self._block(angles[k]).T @ np.ascontiguousarray(sino[k].T)

        self._map_angles(work, n_chunks)
        total = partial[0]
        for p in partial[1:]:
            total += p
        return np.ascontiguousarray(total.T).reshape(n_rows, self.n, self.n)

    def _backproject(self, sino: np.ndarray, angles: np.ndarray, weights: np.ndarray) -> np.ndarray:
        n, n_rows = self.n, sino.shape[1]
        xx = np.broadcast_to(self._x[None, :], (n, n)).ravel()
        yy = np.broadcast_to(self._y[:, None], (n, n)).ravel()
        n_chunks = max(1, min(self.n_threads, angles.size))
        bounds = np.linspace(0, angles.size, n_chunks + 1).astype(int)
        partial = [np.zeros((n_rows, n * n), dtype=np.float32) for _ in range(n_chunks)]

        def work(c: int) -> None:
            acc = partial[c]
            for k in range(bounds[c], bounds[c + 1]):
                if weights[k] == 0:
                    continue
                jf = xx * np.cos(angles[k]) + yy * np.sin(angles[k]) + self.center
                j0 = np.floor(jf).astype(np.int64)
                f = (jf - j0).astype(np.float32)
                w0 = np.where((j0 >= 0) & (j0 < self.n_det), 1.0 - f, 0.0).astype(np.float32)
                w1 = np.where((j0 + 1 >= 0) & (j0 + 1 < self.n_det), f, 0.0).astype(np.float32)
                row = sino[k]
                v = (np.take(row, np.clip(j0, 0, self.n_det - 1), axis=1) * w0
                     + np.take(row, np.clip(j0 + 1, 0, self.n_det - 1), axis=1) * w1)
                acc += np.float32(weights[k]) * v

        self._map_angles(work, n_chunks)
        total = partial[0]
        for p in partial[1:]:
            total += p
        return total.reshape(n_rows, n, n)


# ----------------------------------------------------------------------------
#  ASTRA Toolbox back end
# ----------------------------------------------------------------------------
def astra_available() -> bool:
    """True if the ASTRA Toolbox can be imported."""
    try:
        import astra  # noqa: F401
    except Exception:
        return False
    return True


def astra_cuda_available() -> bool:
    """True if ASTRA is installed with CUDA support and a GPU is usable."""
    try:
        import astra

        return bool(astra.use_cuda())
    except Exception:
        return False


class AstraProjector(Projector):
    """Projector based on the ASTRA Toolbox.

    Parameters
    ----------
    gpu:
        ``True`` to use the CUDA projectors (requires a CUDA build of ASTRA and
        a GPU), ``False`` for the 2D CPU ``linear`` projector, ``None``
        (default) to use the GPU when available.

    Notes
    -----
    The geometry is passed to ASTRA as ``parallel_vec`` / ``parallel3d_vec``
    vectors built from the conventions documented in this module, so results
    are directly comparable with :class:`NumpyProjector`. ASTRA's GPU back
    projector is only approximately the transpose of its forward projector;
    this is common practice and adequate for SIRT. For FBP on the CPU the
    interpolating back projector of :class:`NumpyProjector` is used, since the
    transposed Joseph operator is not an interpolating back projector.
    """

    name = "astra"

    def __init__(self, n_det: int, n: int | None = None, center: float | None = None,
                 pixel_size: float = 1.0, *, gpu: bool | None = None,
                 gpu_index: int = 0) -> None:
        super().__init__(n_det, n, center, pixel_size)
        try:
            import astra
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ImportError(
                "The 'astra' back end requires the ASTRA Toolbox "
                "(conda-forge package 'astra-toolbox')."
            ) from exc
        self._astra = astra
        cuda = astra_cuda_available()
        if gpu is None:
            gpu = cuda
        if gpu and not cuda:
            raise RuntimeError("ASTRA was requested with GPU, but CUDA is not available to ASTRA.")
        self.gpu = bool(gpu)
        if self.gpu:
            import astra.experimental  # noqa: F401  (direct GPU FP/BP; not imported by 'import astra')

            astra.set_gpu_index(gpu_index)
        self._fbp_helper = NumpyProjector(n_det, n, center, pixel_size)

    def __repr__(self) -> str:
        return super().__repr__()[:-1] + f", gpu={self.gpu})"

    def _vectors(self, angles: np.ndarray, three_d: bool) -> np.ndarray:
        # ASTRA 'parallel' convention: ray = (sin, -cos), u = (cos, sin), which
        # gives s = x cos + y sin. The detector centre is shifted along u so
        # that the rotation axis projects onto detector column `center`.
        a = angles
        shift = (self.n_det - 1) / 2.0 - self.center
        ray = np.stack([np.sin(a), -np.cos(a)], axis=1)
        u = np.stack([np.cos(a), np.sin(a)], axis=1)
        d = shift * u
        if not three_d:
            return np.concatenate([ray, d, u], axis=1)
        z = np.zeros((angles.size, 1))
        v = np.tile([0.0, 0.0, 1.0], (angles.size, 1))
        return np.concatenate([ray, z, d, z, u, z, v], axis=1)

    def _forward(self, vol: np.ndarray, angles: np.ndarray) -> np.ndarray:
        astra = self._astra
        n_rows = vol.shape[0]
        if self.gpu:
            vg = astra.create_vol_geom(self.n, self.n, n_rows)
            pg = astra.create_proj_geom("parallel3d_vec", n_rows, self.n_det, self._vectors(angles, True))
            proj = np.zeros((n_rows, angles.size, self.n_det), dtype=np.float32)
            pid = astra.create_projector("cuda3d", pg, vg)
            try:
                astra.experimental.direct_FP3D(pid, np.ascontiguousarray(vol), proj)
            finally:
                astra.projector3d.delete(pid)
            return np.ascontiguousarray(proj.transpose(1, 0, 2))
        vg = astra.create_vol_geom(self.n, self.n)
        pg = astra.create_proj_geom("parallel_vec", self.n_det, self._vectors(angles, False))
        pid = astra.create_projector("linear", pg, vg)
        try:
            op = astra.OpTomo(pid)
            out = np.empty((angles.size, n_rows, self.n_det), dtype=np.float32)
            for r in range(n_rows):
                out[:, r, :] = op.FP(vol[r]).reshape(angles.size, self.n_det)
        finally:
            astra.projector.delete(pid)
        return out

    def _adjoint(self, sino: np.ndarray, angles: np.ndarray) -> np.ndarray:
        astra = self._astra
        n_rows = sino.shape[1]
        if self.gpu:
            vg = astra.create_vol_geom(self.n, self.n, n_rows)
            pg = astra.create_proj_geom("parallel3d_vec", n_rows, self.n_det, self._vectors(angles, True))
            vol = np.zeros((n_rows, self.n, self.n), dtype=np.float32)
            pid = astra.create_projector("cuda3d", pg, vg)
            try:
                astra.experimental.direct_BP3D(
                    pid, vol, np.ascontiguousarray(sino.transpose(1, 0, 2)))
            finally:
                astra.projector3d.delete(pid)
            return vol
        vg = astra.create_vol_geom(self.n, self.n)
        pg = astra.create_proj_geom("parallel_vec", self.n_det, self._vectors(angles, False))
        pid = astra.create_projector("linear", pg, vg)
        try:
            op = astra.OpTomo(pid)
            out = np.empty((n_rows, self.n, self.n), dtype=np.float32)
            for r in range(n_rows):
                out[r] = op.BP(np.ascontiguousarray(sino[:, r, :])).reshape(self.n, self.n)
        finally:
            astra.projector.delete(pid)
        return out

    def _backproject(self, sino: np.ndarray, angles: np.ndarray, weights: np.ndarray) -> np.ndarray:
        if self.gpu:
            # ASTRA's GPU back projector interpolates linearly (pixel driven);
            # per-angle quadrature weights are applied to the data beforehand,
            # and the result is normalised so that a constant sinogram of value
            # c back-projects to c * sum(weights), as for the CPU back end.
            weighted = sino * weights[:, None, None].astype(np.float32)
            return self._adjoint(weighted, angles) * np.float32(self._gpu_bp_scale())
        return self._fbp_helper._backproject(sino, angles, weights)

    def _gpu_bp_scale(self) -> float:
        if getattr(self, "_bp_scale", None) is None:
            ones = np.ones((1, 1, self.n_det), dtype=np.float32)
            centre = self._adjoint(ones, np.array([0.3]))[0, self.n // 2, self.n // 2]
            if not centre > 0:
                raise RuntimeError("Could not calibrate the ASTRA GPU back projector.")
            self._bp_scale = 1.0 / float(centre)
        return self._bp_scale


def make_projector(backend: str, n_det: int, n: int | None = None, center: float | None = None,
                   pixel_size: float = 1.0, **kwargs) -> Projector:
    """Create a projector by name.

    Parameters
    ----------
    backend:
        ``"numpy"`` (CPU, always available), ``"astra"`` (ASTRA, GPU if
        available), ``"astra-cpu"`` or ``"astra-gpu"``, or ``"auto"`` (ASTRA GPU
        if available, otherwise NumPy).
    """
    key = backend.lower()
    if key == "auto":
        key = "astra-gpu" if astra_cuda_available() else "numpy"
    if key == "numpy":
        return NumpyProjector(n_det, n, center, pixel_size, **kwargs)
    if key == "astra":
        return AstraProjector(n_det, n, center, pixel_size, **kwargs)
    if key == "astra-cpu":
        return AstraProjector(n_det, n, center, pixel_size, gpu=False, **kwargs)
    if key in ("astra-gpu", "astra-cuda"):
        return AstraProjector(n_det, n, center, pixel_size, gpu=True, **kwargs)
    raise ValueError(f"Unknown projector back end '{backend}'. "
                     "Choose 'numpy', 'astra', 'astra-cpu', 'astra-gpu' or 'auto'.")
