"""Configuration-driven reconstruction pipeline.

The pipeline processes the detector in blocks of rows (``chunk_rows``), so
that memory use is bounded by one block of the dynamic projection sequence:

1. read and average open-beam and dark images; normalise radiographs
   (optional incident-intensity correction from an open-beam region);
2. build the acquisition geometry (angles and times) and the sliding windows;
3. reconstruct the reference volume ``mu_ref`` from the quasi-stationary
   rotations, and obtain reference projections at the dynamic angles
   (measured or forward projected);
4. form residual projections and reconstruct ``delta_mu`` for every stored
   window; recover ``mu = mu_ref + delta_mu``;
5. write everything to an HDF5 file together with times, window limits and
   the full configuration.

With ``reference.mode = "none"`` steps 3-4 are replaced by a conventional
reconstruction of the complete attenuation in every window.
"""

from __future__ import annotations

import datetime as _dt
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import __version__
from .config import Config
from .dynamic import FBPSettings, SIRTSettings, reconstruct_windows
from .geometry import ContinuousScan, Window, sliding_windows, split_rotations
from .io import ImageStack, open_stack, read_angles
from .preprocessing import attenuation, average_frames, dose_factors, normalize, remove_outliers
from .projectors import make_projector
from .reference import (
    estimate_angular_offset,
    estimate_center_of_rotation,
    forward_reference_projections,
    measured_reference_projections,
    reference_volume,
)

__all__ = ["run_pipeline", "PipelineResult"]

log = logging.getLogger("ritomo")


@dataclass
class PipelineResult:
    """Summary of a pipeline run."""

    output_file: Path
    n_windows: int
    times: np.ndarray
    center_of_rotation: float
    angular_offset_deg: float
    max_angular_mismatch_deg: float | None


# ----------------------------------------------------------------- helpers
def _frames(spec: list[int], n: int, name: str) -> tuple[int, int]:
    if not spec:
        return 0, n
    first, stop = int(spec[0]), int(spec[1])
    if stop < 0:
        stop = n + 1 + stop
    if not (0 <= first < stop <= n):
        raise ValueError(f"{name} = {spec} is outside the available frames [0, {n}).")
    return first, stop


def _scan(cfg: Config, n_frames: int, angles_file: str, times_file: str = "") -> ContinuousScan:
    a = cfg.acquisition
    exposure = a.exposure_time or None
    if angles_file:
        angles = read_angles(cfg.resolve(angles_file))
        if angles.size != n_frames:
            raise ValueError(f"'{angles_file}' has {angles.size} angles for {n_frames} frames.")
        times = read_angles(cfg.resolve(times_file)) if times_file else None
        interval = a.frame_interval if a.frame_interval > 0 else 1.0
        return ContinuousScan.from_angles(np.unwrap(angles, period=360.0), times,
                                          frame_interval=interval, exposure_time=exposure)
    scan = ContinuousScan.from_rotation(n_frames, frame_interval=a.frame_interval,
                                        rotation_period=a.rotation_period,
                                        start_angle_deg=a.start_angle_deg,
                                        exposure_time=exposure, direction=a.direction)
    if times_file:
        times = read_angles(cfg.resolve(times_file))
        if times.size != n_frames:
            raise ValueError(f"'{times_file}' has {times.size} entries for {n_frames} frames.")
        scan = ContinuousScan(scan.angles, times, exposure)
    return scan


class _Normalizer:
    """Turns raw frames of one row block into transmission or attenuation."""

    def __init__(self, cfg: Config, flats: ImageStack | None, darks: ImageStack | None,
                 dose: dict[int, np.ndarray]) -> None:
        self.cfg = cfg
        self.flats, self.darks, self.dose = flats, darks, dose
        self._rows: slice | None = None

    def set_rows(self, rows: slice) -> None:
        pre = self.cfg.preprocessing
        self._rows = rows
        if self.cfg.input.data_type != "raw":
            return
        self.flat = average_frames(self.flats.read(rows=rows), pre.flat_average)
        self.dark = (average_frames(self.darks.read(rows=rows), pre.dark_average)
                     if self.darks is not None else np.zeros_like(self.flat))

    def transmission(self, stack: ImageStack, frames: np.ndarray, key: int) -> np.ndarray:
        data = stack.read(frames, self._rows)
        kind = self.cfg.input.data_type
        if kind == "transmission":
            return data
        if kind == "attenuation":
            return np.exp(-data)
        if self.cfg.preprocessing.outlier_threshold > 0:
            data = remove_outliers(data, self.cfg.preprocessing.outlier_threshold)
        dose = self.dose[key][frames] if key in self.dose else None
        return normalize(data, self.flat, self.dark, dose=dose)


def _row_blocks(rows: tuple[int, int], size: int) -> list[slice]:
    return [slice(r, min(r + size, rows[1])) for r in range(rows[0], rows[1], size)]


# -------------------------------------------------------------------- run
def run_pipeline(cfg: Config) -> PipelineResult:
    """Run the complete reconstruction described by ``cfg``."""
    import h5py

    i, a, pre, ref, rec, out = (cfg.input, cfg.acquisition, cfg.preprocessing, cfg.reference,
                                cfg.reconstruction, cfg.output)
    projections = open_stack(cfg.resolve(i.projections), i.projections_dataset or None)
    n_frames, n_det_rows, n_det = projections.shape
    log.info("Projections: %s", projections)
    flats = open_stack(cfg.resolve(i.flats), i.flats_dataset or None) if i.flats else None
    darks = open_stack(cfg.resolve(i.darks), i.darks_dataset or None) if i.darks else None
    for name, st in (("flats", flats), ("darks", darks)):
        if st is not None and st.shape[1:] != (n_det_rows, n_det):
            raise ValueError(f"{name} have image shape {st.shape[1:]}, projections {(n_det_rows, n_det)}.")

    scan = _scan(cfg, n_frames, a.angles_file, a.times_file)
    log.info("Scan: %d frames, step %.3f deg, angular velocity %.1f deg/s, blur %s deg",
             n_frames, scan.angular_step_deg, scan.angular_velocity_deg,
             f"{scan.angular_blur_deg:.2f}" if scan.angular_blur_deg else "n/a")

    use_reference = ref.mode != "none"
    if use_reference and i.reference_projections:
        ref_stack = open_stack(cfg.resolve(i.reference_projections),
                               i.reference_projections_dataset or None)
        if ref_stack.shape[1:] != (n_det_rows, n_det):
            raise ValueError("reference_projections and projections have different image shapes.")
        ref_scan_full = _scan(cfg, len(ref_stack), a.reference_angles_file)
        ref_key = 1
    else:
        ref_stack, ref_scan_full, ref_key = projections, scan, 0
    ref_first, ref_stop = (_frames(ref.frames, len(ref_stack), "reference.frames")
                           if use_reference else (0, 0))
    ref_idx = np.arange(ref_first, ref_stop)
    ref_scan = ref_scan_full.subset(ref_idx) if use_reference else None
    if use_reference and not split_rotations(ref_scan):
        raise ValueError("The reference frames must contain at least one complete 360 degree rotation.")

    dyn_first, dyn_stop = _frames(rec.dynamic_frames, n_frames, "reconstruction.dynamic_frames")
    if use_reference and ref_stack is projections and ref_first < dyn_stop and dyn_first < ref_stop:
        log.warning("Reference frames [%d, %d) overlap the dynamic frames [%d, %d); changes "
                    "inside the overlap are partly absorbed by the reference.",
                    ref_first, ref_stop, dyn_first, dyn_stop)
    windows = [w for w in sliding_windows(scan, angular_range_deg=rec.angular_range_deg,
                                          step=rec.window_step, first=dyn_first, last=dyn_stop)
               if w.stop <= dyn_stop]
    if out.time_range:
        windows = [w for w in windows if out.time_range[0] <= w.time <= out.time_range[1]]
    windows = windows[::out.save_every]
    if not windows:
        raise ValueError("No complete reconstruction window lies in the selected frames/time range.")
    windows = [Window(k, w.start, w.stop, w.time, w.angular_span_deg, w.max_gap_deg)
               for k, w in enumerate(windows)]
    log.info("%d windows of %d projections (%.3f s each), update interval %.4f s",
             len(windows), windows[0].n_projections,
             scan.times[windows[0].stop - 1] - scan.times[windows[0].start] + (a.frame_interval or 0),
             (windows[1].time - windows[0].time) if len(windows) > 1 else float("nan"))
    big_gap = max(w.max_gap_deg for w in windows)
    if big_gap > 2.5 * scan.angular_step_deg:
        log.warning("Largest angular gap inside a window is %.2f deg (missing frames?).", big_gap)

    rows = tuple(i.rows) if i.rows else (0, n_det_rows)
    if rows[1] > n_det_rows:
        raise ValueError(f"input.rows {list(rows)} exceed the detector height {n_det_rows}.")
    n_rows = rows[1] - rows[0]
    n = rec.volume_size or n_det

    # Output size check
    n_stored = int(out.store_residual and use_reference) + int(out.store_total)
    size_gb = len(windows) * n_rows * n * n * 4 * max(n_stored, 1) / 1e9
    log.info("Output: %d windows x %d x %d x %d voxels (%.2f GB)", len(windows), n_rows, n, n, size_gb)
    if size_gb > out.max_output_gb:
        raise ValueError(f"The output would need {size_gb:.1f} GB (> max_output_gb = "
                         f"{out.max_output_gb}). Use output.save_every, output.time_range or input.rows.")

    # Incident-intensity (dose) factors from the full detector
    dose: dict[int, np.ndarray] = {}
    if pre.dose_roi and i.data_type == "raw":
        r0, r1, c0, c1 = pre.dose_roi
        roi_rows = slice(r0, r1)
        flat_roi = average_frames(flats.read(rows=roi_rows), pre.flat_average)
        dark_roi = (average_frames(darks.read(rows=roi_rows), pre.dark_average)
                    if darks is not None else np.zeros_like(flat_roi))
        local = (0, r1 - r0, c0, c1)
        for key, st in {0: projections, 1: ref_stack}.items():
            if key == 1 and st is projections:
                continue
            dose[key] = np.ones(len(st), dtype=np.float32)
            for b in range(0, len(st), 256):
                fr = np.arange(b, min(b + 256, len(st)))
                dose[key][fr] = dose_factors(st.read(fr, roi_rows), flat_roi, dark_roi, local)
        log.info("Dose correction: factors in [%.3f, %.3f]", dose[0].min(), dose[0].max())
    norm = _Normalizer(cfg, flats, darks, dose)

    # Centre of rotation
    center = float((n_det - 1) / 2)
    if isinstance(a.center_of_rotation, float):
        center = a.center_of_rotation
    elif a.center_of_rotation == "auto":
        src_stack, src_scan, key = (ref_stack, ref_scan_full, ref_key) if use_reference else (
            projections, scan, 0)
        first = ref_first if use_reference else dyn_first
        ang = src_scan.angles
        target = ang[first] + np.pi * np.sign(ang[-1] - ang[0])
        k180 = int(np.argmin(np.abs(ang - target)))
        mid = slice(max(rows[0], (rows[0] + rows[1]) // 2 - 8), min(rows[1], (rows[0] + rows[1]) // 2 + 8))
        norm.set_rows(mid)
        t2 = norm.transmission(src_stack, np.array([first, k180]), key)
        p2 = attenuation(t2, pre.min_transmission)
        center = estimate_center_of_rotation(p2[0], p2[1])
        log.info("Estimated centre of rotation: column %.2f", center)

    extra = {"n_threads": rec.threads} if rec.threads and rec.backend == "numpy" else {}
    projector = make_projector(rec.backend, n_det, n, center, a.pixel_size, **extra)
    log.info("Projector: %r", projector)

    support = None
    if rec.support_mask:
        support = np.load(cfg.resolve(rec.support_mask)).astype(bool)

    # Angular offset between reference and dynamic data
    offset = float(ref.angular_offset_deg) if not isinstance(ref.angular_offset_deg, str) else 0.0
    dyn_needed = np.arange(min(w.start for w in windows), max(w.stop for w in windows))
    if use_reference and ref.angular_offset_deg == "estimate":
        mid = slice(max(rows[0], (rows[0] + rows[1]) // 2 - 4), min(rows[1], (rows[0] + rows[1]) // 2 + 4))
        norm.set_rows(mid)
        t_ref = norm.transmission(ref_stack, ref_idx, ref_key)
        n_est = min(windows[0].n_projections * 2, n_frames - dyn_first)
        est_idx = np.arange(dyn_first, dyn_first + n_est)
        p_dyn = attenuation(norm.transmission(projections, est_idx, 0), pre.min_transmission)

        # Register against the forward projection of a data-consistent (SIRT)
        # reference volume: it is continuous in angle and almost noise free.
        # (Interpolating measured views biases the estimate through noise
        # smoothing; an FBP volume from coarse angular sampling is not
        # consistent with the data between the sampled angles.)
        mu_mid = reference_volume(t_ref, ref_scan, projector, method="sirt",
                                  n_iterations=max(ref.volume_iterations, 100),
                                  min_transmission=pre.min_transmission)

        def reference_at(angles: np.ndarray) -> np.ndarray:
            return projector.forward(mu_mid, angles)

        offset, _ = estimate_angular_offset(p_dyn, scan.angles[est_idx], reference_at,
                                            search_deg=ref.offset_search_deg,
                                            step_deg=max(scan.angular_step_deg / 20, 0.02))
        log.info("Estimated angular offset of the reference: %.3f deg", offset)

    # Output file
    path = Path(cfg.resolve(out.file))
    if path.exists() and not out.overwrite:
        raise FileExistsError(f"Output '{path}' exists; set output.overwrite = true or change output.file.")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    if tmp.exists():
        os.remove(tmp)

    method = rec.method
    fbp_settings = FBPSettings(filter_name=rec.filter, padding=rec.padding)
    max_mismatch = None
    with h5py.File(tmp, "w") as h5:
        chunks = (1, min(rec.chunk_rows, n_rows), n, n)
        ds_total = (h5.create_dataset("mu", (len(windows), n_rows, n, n), "f4", chunks=chunks)
                    if out.store_total else None)
        ds_delta = (h5.create_dataset("delta_mu", (len(windows), n_rows, n, n), "f4", chunks=chunks)
                    if out.store_residual and use_reference else None)
        ds_ref = h5.create_dataset("mu_ref", (n_rows, n, n), "f4") if use_reference else None
        h5["time"] = np.array([w.time for w in windows])
        h5["window_start"] = np.array([w.start for w in windows])
        h5["window_stop"] = np.array([w.stop for w in windows])
        h5["angles_deg"] = scan.angles_deg
        h5.attrs.update({
            "software": "ritomo", "version": __version__,
            "created": _dt.datetime.now().isoformat(timespec="seconds"),
            "mode": "residual" if use_reference else "conventional",
            "reference_mode": ref.mode, "method": method,
            "attenuation_unit": f"1/{a.length_unit}", "pixel_size": a.pixel_size,
            "center_of_rotation": center, "angular_offset_deg": offset,
            "rows": list(rows), "config_toml": cfg.source_text,
        })

        for block in _row_blocks(rows, rec.chunk_rows):
            local = slice(block.start - rows[0], block.stop - rows[0])
            log.info("Rows %d-%d", block.start, block.stop - 1)
            norm.set_rows(block)
            p_dyn = attenuation(norm.transmission(projections, dyn_needed, 0), pre.min_transmission)
            mask = None
            if support is not None:
                mask = support if support.ndim == 2 else support[block.start:block.stop]
            if use_reference:
                t_ref = norm.transmission(ref_stack, ref_idx, ref_key)
                mu_ref = reference_volume(t_ref, ref_scan, projector, method=ref.volume_method,
                                          n_iterations=ref.volume_iterations,
                                          filter_name=rec.filter, min_transmission=pre.min_transmission)
                ds_ref[local] = mu_ref
                if ref.mode == "measured":
                    p_ref, match = measured_reference_projections(
                        t_ref, ref_scan, scan.angles[dyn_needed], method=ref.matching,
                        offset_deg=offset, min_transmission=pre.min_transmission,
                        max_mismatch_deg=ref.max_mismatch_deg or None)
                    max_mismatch = float(np.max(np.abs(match.mismatch_deg)))
                else:
                    p_ref = forward_reference_projections(mu_ref, scan.angles[dyn_needed], projector,
                                                          offset_deg=offset)
                data = p_dyn - p_ref
                del p_ref, t_ref
            else:
                mu_ref = None
                data = p_dyn
            lower = rec.sirt_lower_bound
            if lower == "auto":
                lower = -mu_ref if use_reference else 0.0
            elif lower == "none":
                lower = None
            sirt_settings = SIRTSettings(n_iterations=rec.sirt_iterations, lower=lower, mask=mask)
            for w, vol in reconstruct_windows(data, scan, windows, projector, method=method,
                                              fbp_settings=fbp_settings, sirt_settings=sirt_settings,
                                              frame_offset=int(dyn_needed[0])):
                if ds_delta is not None:
                    ds_delta[w.index, local] = vol
                if ds_total is not None:
                    ds_total[w.index, local] = vol + mu_ref if use_reference else vol
            del data, p_dyn
        if max_mismatch is not None:
            h5.attrs["max_angular_mismatch_deg"] = max_mismatch
    os.replace(tmp, path)
    log.info("Wrote %s", path)
    return PipelineResult(path, len(windows), np.array([w.time for w in windows]), center, offset,
                          max_mismatch)
