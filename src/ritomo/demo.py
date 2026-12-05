"""Self-contained synthetic demonstration and validation.

A granular packing with retained and evolving liquid bodies is "measured"
with a continuously rotating, count-limited parallel-beam set-up
(analytic projections, angular and temporal integration during each
exposure, Poisson statistics, dark offset, read noise, incident-intensity
fluctuations). The data are then reconstructed in overlapping 180 degree
windows with

* conventional FBP and SIRT of the complete attenuation,
* reference-informed residual reconstruction (FBP and SIRT) with a measured
  reference (angularly matched radiographs of quasi-stationary rotations),
* residual SIRT with a forward-projected reference,

and compared with the known ground truth, *averaged over each window* (the
best that any reconstruction of a window can recover). Several studies
probe when the residual approach helps and when it does not: counting
statistics, SIRT iteration number, and angular mismatch between reference
and dynamic projections.

Run with ``ritomo demo`` (``--quick`` for a reduced version).
"""

from __future__ import annotations

import dataclasses
import json
import logging
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage

from . import metrics as M
from .algorithms import fbp, sirt
from .dynamic import FBPSettings, reconstruct_windows
from .geometry import ContinuousScan, sliding_windows
from .phantom import (
    DetectorModel,
    PhantomParameters,
    detector_counts,
    make_granular_phantom,
    simulate_open_beam,
    simulate_transmission,
)
from .preprocessing import attenuation, average_frames, dose_factors, normalize
from .projectors import make_projector
from .reference import (
    forward_reference_projections,
    measured_reference_projections,
    mismatch_curve,
    reference_volume,
)

__all__ = ["DemoSettings", "run_demo", "load_demo_settings"]

log = logging.getLogger("ritomo")

METHODS = ["FBP", "SIRT", "Residual FBP", "Residual SIRT", "Residual SIRT (fwd. ref.)"]


@dataclass
class DemoSettings:
    """Parameters of the synthetic demonstration (lengths in cm, times in s)."""

    n_det: int = 176
    n_rows: int = 16
    field_of_view: float = 3.52
    rotation_period: float = 1.0
    frame_interval: float = 0.01
    exposure_time: float = 0.01
    reference_rotations: int = 5
    dynamic_duration: float = 3.0
    event_start: float = 0.4
    event_end: float = 2.6
    incident_counts: float = 200.0
    count_levels: list[float] = field(default_factory=lambda: [50.0, 200.0, 1000.0, 5000.0])
    dark_level: float = 100.0
    read_noise: float = 2.0
    dose_fluctuation: float = 0.01
    n_flats: int = 50
    n_darks: int = 20
    sirt_iterations: int = 50
    max_iterations: int = 200
    reference_method: str = "sirt"
    reference_iterations: int = 200
    eval_times: list[float] = field(default_factory=lambda: [0.9, 1.5, 2.1])
    time_series_stride: int = 10
    mismatch_offsets_deg: list[float] = field(
        default_factory=lambda: [-3.0, -2.0, -1.5, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0])
    backend: str = "numpy"
    seed: int = 7
    phantom: dict = field(default_factory=dict)

    @property
    def pixel_size(self) -> float:
        return self.field_of_view / self.n_det

    @classmethod
    def quick(cls) -> DemoSettings:
        """Reduced problem size for a fast check (about a minute)."""
        return cls(n_det=96, n_rows=6, reference_rotations=2, dynamic_duration=1.6, event_start=0.2,
                   event_end=1.4, count_levels=[100.0, 2000.0], max_iterations=60, sirt_iterations=30,
                   eval_times=[0.8], time_series_stride=20,
                   mismatch_offsets_deg=[-2.0, -1.0, 0.0, 1.0, 2.0])


def load_demo_settings(path: str | Path | None, quick: bool = False) -> DemoSettings:
    """Default (or quick) settings, updated from the ``[demo]`` table of a TOML file."""
    settings = DemoSettings.quick() if quick else DemoSettings()
    if path is None:
        return settings
    data = tomllib.loads(Path(path).read_text(encoding="utf-8")).get("demo", {})
    names = {f.name for f in dataclasses.fields(DemoSettings)}
    for key, value in data.items():
        if key not in names:
            raise ValueError(f"Unknown key '{key}' in [demo] of {path}.")
        setattr(settings, key, value)
    return settings


# --------------------------------------------------------------------------
class _Experiment:
    """Simulated acquisition plus everything needed to reconstruct it."""

    def __init__(self, s: DemoSettings) -> None:
        self.s = s
        px = s.pixel_size
        per_rot = int(round(s.rotation_period / s.frame_interval))
        self.n_ref = s.reference_rotations * per_rot
        n_dyn = int(round(s.dynamic_duration / s.frame_interval))
        self.scan = ContinuousScan.from_rotation(self.n_ref + n_dyn, frame_interval=s.frame_interval,
                                                 rotation_period=s.rotation_period,
                                                 exposure_time=s.exposure_time)
        self.t_dyn = float(self.scan.times[self.n_ref])
        pp = PhantomParameters(height=s.n_rows * px, **s.phantom)
        self.pp = pp
        self.phantom = make_granular_phantom(pp, t_start=self.t_dyn + s.event_start,
                                             t_end=self.t_dyn + s.event_end, seed=s.seed)
        self.detector = DetectorModel(s.n_det, s.n_rows, px, incident_counts=s.incident_counts,
                                      dark_level=s.dark_level, read_noise=s.read_noise,
                                      dose_fluctuation=s.dose_fluctuation)
        t0 = time.perf_counter()
        self.trans_exact = simulate_transmission(self.phantom, self.scan, self.detector)
        log.info("Simulated %d projections (%d x %d) in %.1f s", len(self.scan), s.n_rows, s.n_det,
                 time.perf_counter() - t0)
        self.ref_scan = self.scan.subset(slice(0, self.n_ref))
        self.dyn_idx = np.arange(self.n_ref, len(self.scan))
        self.windows = sliding_windows(self.scan, first=self.n_ref)
        self.projector = make_projector(s.backend, s.n_det, pixel_size=px)
        n = s.n_det
        margin_px = int((s.field_of_view / 2 - pp.container_outer_radius) / px)
        self.dose_roi = (0, s.n_rows, 0, max(2, margin_px - 2))
        # Evaluation regions
        yy, xx = np.mgrid[:n, :n]
        rr = np.hypot(xx - (n - 1) / 2, yy - (n - 1) / 2) * px
        inner = pp.container_outer_radius - pp.container_wall
        self.inside = np.broadcast_to(rr < inner - px, (s.n_rows, n, n))
        t_all = np.linspace(self.t_dyn, float(self.scan.times[-1]), 25)
        moving = self.phantom.labels(n, s.n_rows, px, t=t_all, dynamic=True, margin=-px)
        self.dynamic_region = ndimage.binary_dilation(moving, iterations=1) & self.inside
        self.static_region = self.inside & ~self.dynamic_region
        grains = self.phantom.labels(n, s.n_rows, px, label="grain")
        liquid_any = self.phantom.labels(n, s.n_rows, px, t=t_all, label=None, margin=-px) & ~grains
        self.grain_core = self.phantom.labels(n, s.n_rows, px, label="grain", margin=px) & self.inside
        self.pore = (self.inside & ~ndimage.binary_dilation(grains, iterations=1)
                     & ~ndimage.binary_dilation(liquid_any, iterations=1))
        self.truth_ref = self.phantom.voxelize(0.0, n, s.n_rows, px)

    # ---------------------------------------------------------------- data
    def measure(self, counts: float, rng: np.random.Generator) -> dict:
        """Noisy measurement at a given incident count level and its pre-processing."""
        det = dataclasses.replace(self.detector, incident_counts=counts)
        raw = detector_counts(self.trans_exact, det, rng)
        flat = average_frames(simulate_open_beam(det, self.s.n_flats, rng))
        dark = average_frames(simulate_open_beam(det, self.s.n_darks, rng, dark=True))
        dose = dose_factors(raw, flat, dark, self.dose_roi)
        trans = normalize(raw, flat, dark, dose=dose)
        t_ref = trans[: self.n_ref]
        mu_ref = reference_volume(t_ref, self.ref_scan, self.projector,
                                  method=self.s.reference_method,
                                  n_iterations=self.s.reference_iterations)
        dyn_angles = self.scan.angles[self.dyn_idx]
        p_ref, match = measured_reference_projections(t_ref, self.ref_scan, dyn_angles)
        p_dyn = attenuation(trans[self.dyn_idx])
        p_fwd = forward_reference_projections(mu_ref, dyn_angles, self.projector)
        return {"raw": raw, "p_dyn": p_dyn, "p_ref": p_ref, "p_fwd": p_fwd, "mu_ref": mu_ref,
                "max_mismatch_deg": float(np.abs(match.mismatch_deg).max())}

    def window_at(self, t_rel: float):
        target = self.t_dyn + t_rel
        return min(self.windows, key=lambda w: abs(w.time - target))

    def truth(self, w) -> np.ndarray:
        times = np.linspace(self.scan.times[w.start], self.scan.times[w.stop - 1], 7)
        return self.phantom.voxelize(times, self.s.n_det, self.s.n_rows, self.s.pixel_size)

    def reconstruct(self, d: dict, w, iterations: int, methods=METHODS) -> dict[str, np.ndarray]:
        sl = slice(w.start - self.n_ref, w.stop - self.n_ref)
        ang = self.scan.angles[w.start:w.stop]
        P, mu_ref = self.projector, d["mu_ref"]
        r_meas = d["p_dyn"][sl] - d["p_ref"][sl]
        out = {}
        if "FBP" in methods:
            out["FBP"] = fbp(d["p_dyn"][sl], ang, P)
        if "SIRT" in methods:
            out["SIRT"] = sirt(d["p_dyn"][sl], ang, P, n_iterations=iterations, lower=0.0)
        if "Residual FBP" in methods:
            out["Residual FBP"] = mu_ref + fbp(r_meas, ang, P)
        if "Residual SIRT" in methods:
            out["Residual SIRT"] = mu_ref + sirt(r_meas, ang, P, n_iterations=iterations, lower=-mu_ref)
        if "Residual SIRT (fwd. ref.)" in methods:
            r_fwd = d["p_dyn"][sl] - d["p_fwd"][sl]
            out["Residual SIRT (fwd. ref.)"] = mu_ref + sirt(r_fwd, ang, P, n_iterations=iterations,
                                                              lower=-mu_ref)
        return out

    def score(self, rec: np.ndarray, truth: np.ndarray) -> dict[str, float]:
        liquid = self._liquid_core
        return {
            "rmse_inside": M.rmse(rec, truth, self.inside),
            "rmse_stationary": M.rmse(rec, truth, self.static_region),
            "rmse_dynamic": M.rmse(rec, truth, self.dynamic_region),
            "cnr_grain": M.cnr(rec, self.grain_core, self.pore),
            "cnr_liquid": M.cnr(rec, liquid, self.pore) if liquid.any() else float("nan"),
        }

    def set_eval_window(self, w) -> None:
        tc = w.time
        n, rows, px = self.s.n_det, self.s.n_rows, self.s.pixel_size
        self._liquid_core = (self.phantom.labels(n, rows, px, t=tc, label=None, margin=px)
                             & ~self.phantom.labels(n, rows, px, label="grain") & self.inside)


# --------------------------------------------------------------------------
def run_demo(output: str | Path = "results/demo", settings: DemoSettings | None = None) -> dict:
    """Run the demonstration; writes figures, ``metrics.json`` and ``metrics.md``."""
    from . import visualization as V

    s = settings or DemoSettings()
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    rng = np.random.default_rng(s.seed)
    ex = _Experiment(s)
    px, unit = s.pixel_size, "cm$^{-1}$"
    report: dict = {"settings": dataclasses.asdict(s), "pixel_size_cm": px,
                    "projections_per_window": ex.windows[0].n_projections,
                    "angular_blur_deg": ex.scan.angular_blur_deg}
    log.info("Pixel %.4f cm, %d projections per 180 deg window, angular blur %.2f deg",
             px, ex.windows[0].n_projections, ex.scan.angular_blur_deg or 0)

    shown = ex.windows[: 4 * s.time_series_stride + 1 : s.time_series_stride]
    V.plot_windows(ex.scan.subset(slice(ex.n_ref - 10, shown[-1].stop + 10)),
                   [dataclasses.replace(w, start=w.start - ex.n_ref + 10, stop=w.stop - ex.n_ref + 10)
                    for w in shown], path=out / "fig_windows.png")

    # ---- main measurement --------------------------------------------------
    data = ex.measure(s.incident_counts, rng)
    report["max_reference_mismatch_deg"] = data["max_mismatch_deg"]
    eval_windows = [ex.window_at(t) for t in s.eval_times]
    per_window = []
    for w in eval_windows:
        ex.set_eval_window(w)
        truth = ex.truth(w)
        recs = ex.reconstruct(data, w, s.sirt_iterations)
        scores = {k: ex.score(v, truth) for k, v in recs.items()}
        scores["Reference only (no update)"] = ex.score(data["mu_ref"], truth)
        per_window.append({"time_s": w.time - ex.t_dyn, "scores": scores})
        log.info("Window t = %.2f s evaluated", w.time - ex.t_dyn)
    report["windows"] = per_window

    # ---- figures for the central evaluation window --------------------------
    w = eval_windows[len(eval_windows) // 2]
    ex.set_eval_window(w)
    truth = ex.truth(w)
    recs = ex.reconstruct(data, w, s.sirt_iterations)
    row = _most_dynamic_row(ex, truth)
    imgs = {"Ground truth (window avg.)": truth[row], **{k: v[row] for k, v in recs.items()}}
    V.show_images(imgs, ncols=3, vmin=-0.2, vmax=1.6, unit=unit,
                  title=f"t = {w.time - ex.t_dyn:.2f} s, slice {row}, {s.incident_counts:g} counts/pixel",
                  path=out / "fig_comparison.png")
    dtruth = truth - ex.truth_ref
    dimgs = {"True change": dtruth[row], **{k: v[row] - data["mu_ref"][row] for k, v in recs.items()
                                            if k.startswith("Residual")}}
    dimgs["SIRT minus $\\mu_{ref}$"] = recs["SIRT"][row] - data["mu_ref"][row]
    V.show_images(dimgs, ncols=5, vmin=-1.2, vmax=1.2, cmap="RdBu_r", unit=unit,
                  title=r"Attenuation change $\Delta\mu$ relative to the reference state",
                  path=out / "fig_change.png")
    # Profile through the centre of the most changed region of this slice
    r0, c0 = np.unravel_index(np.argmax(ndimage.gaussian_filter(np.abs(dtruth[row]), 2)), dtruth[row].shape)
    half = int(0.25 / px)
    start, end = (r0, max(c0 - half, 0)), (r0, min(c0 + half, s.n_det - 1))
    profiles = {"Ground truth": M.line_profile(truth[row], start, end)}
    profiles.update({k: M.line_profile(v[row], start, end) for k, v in recs.items()})
    profiles = {k: (x * px * 10, y) for k, (x, y) in profiles.items()}
    V.plot_profiles(profiles, reference="Ground truth", xlabel="distance (mm)",
                    ylabel=f"attenuation ({unit})", title="Profile through an evolving liquid body",
                    path=out / "fig_profiles.png")
    sl = slice(w.start - ex.n_ref, w.stop - ex.n_ref)
    V.plot_decomposition(data["p_dyn"][sl, row], data["p_ref"][sl, row],
                         data["p_dyn"][sl, row] - data["p_ref"][sl, row], data["mu_ref"][row],
                         recs["Residual SIRT"][row] - data["mu_ref"][row], recs["Residual SIRT"][row],
                         unit=unit, path=out / "fig_decomposition.png")

    # ---- SIRT iteration dependence -----------------------------------------
    report["iterations"] = _iteration_study(ex, data, w, truth, s)
    _plot_iterations(report["iterations"], out / "fig_iterations.png", unit)

    # ---- time series of liquid volume ---------------------------------------
    report["time_series"] = _time_series(ex, data, s)
    _plot_time_series(report["time_series"], out / "fig_time_series.png")

    # ---- counting statistics ------------------------------------------------
    report["counts"] = _count_study(ex, w, truth, s)
    _plot_counts(report["counts"], out / "fig_counts.png", unit)

    # ---- angular mismatch ---------------------------------------------------
    report["mismatch"] = _mismatch_study(ex, data, w, truth, s)
    _plot_mismatch(report["mismatch"], ex.scan.angular_step_deg, out / "fig_mismatch.png", unit)

    V.plt.close("all")
    report["runtime_s"] = time.perf_counter() - t_start
    (out / "metrics.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    (out / "metrics.md").write_text(_markdown(report), encoding="utf-8")
    log.info("Demo finished in %.0f s; results in %s", report["runtime_s"], out)
    return report


def _most_dynamic_row(ex: _Experiment, truth: np.ndarray) -> int:
    change = np.abs(truth - ex.truth_ref).sum(axis=(1, 2))
    return int(np.argmax(change))


def _iteration_study(ex, data, w, truth, s) -> dict:
    sl = slice(w.start - ex.n_ref, w.stop - ex.n_ref)
    ang = ex.scan.angles[w.start:w.stop]
    mu_ref = data["mu_ref"]
    record = sorted({k for k in (1, 2, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300)
                     if k <= s.max_iterations} | {s.max_iterations})
    cases = {"SIRT": (data["p_dyn"][sl], 0.0, 0.0),
             "Residual SIRT": (data["p_dyn"][sl] - data["p_ref"][sl], -mu_ref, mu_ref),
             "Residual SIRT (fwd. ref.)": (data["p_dyn"][sl] - data["p_fwd"][sl], -mu_ref, mu_ref)}
    result = {"iterations": record}
    for name, (p, lower, offset) in cases.items():
        rows = {"rmse_inside": [], "rmse_stationary": [], "rmse_dynamic": []}

        def cb(it, x, rows=rows, offset=offset):
            if it + 1 in record:
                total = x + offset
                rows["rmse_inside"].append(M.rmse(total, truth, ex.inside))
                rows["rmse_stationary"].append(M.rmse(total, truth, ex.static_region))
                rows["rmse_dynamic"].append(M.rmse(total, truth, ex.dynamic_region))

        sirt(p, ang, ex.projector, n_iterations=s.max_iterations, lower=lower, callback=cb)
        result[name] = rows
    return result


def _time_series(ex, data, s) -> dict:
    """Liquid volume of each evolving body versus time (window centres)."""
    n, rows_, px = s.n_det, s.n_rows, s.pixel_size
    windows = ex.windows[:: s.time_series_stride]
    labels = [lab for lab in ("shrinking", "growing", "moving", "splitting")
              if any(sp.label == lab for sp in ex.phantom.spheres)]
    t_all = np.linspace(ex.t_dyn, float(ex.scan.times[-1]), 25)
    regions = {}
    for lab in labels:
        m = ex.phantom.labels(n, rows_, px, t=t_all, label=lab, margin=-2 * px)
        regions[lab] = ndimage.binary_dilation(m, iterations=1) & ex.inside
    voxel = px ** 3
    mu_liq = ex.pp.mu_liquid

    def volume(delta: np.ndarray) -> dict[str, float]:
        return {lab: float(delta[reg].sum() * voxel / mu_liq * 1000.0) for lab, reg in regions.items()}

    series = {"time_s": [w.time - ex.t_dyn for w in windows], "unit": "mm^3",
              "Ground truth": [], "Residual FBP": [], "Residual SIRT": [], "SIRT minus mu_ref": []}
    mu_ref = data["mu_ref"]
    for w in windows:
        series["Ground truth"].append(volume(ex.truth(w) - ex.truth_ref))
    resid = data["p_dyn"] - data["p_ref"]
    for _w, vol in reconstruct_windows(resid, ex.scan, windows, ex.projector, method="fbp",
                                      fbp_settings=FBPSettings(), frame_offset=ex.n_ref):
        series["Residual FBP"].append(volume(vol))
    for w in windows:
        sl = slice(w.start - ex.n_ref, w.stop - ex.n_ref)
        ang = ex.scan.angles[w.start:w.stop]
        d = sirt(resid[sl], ang, ex.projector, n_iterations=s.sirt_iterations, lower=-mu_ref)
        series["Residual SIRT"].append(volume(d))
        c = sirt(data["p_dyn"][sl], ang, ex.projector, n_iterations=s.sirt_iterations, lower=0.0)
        series["SIRT minus mu_ref"].append(volume(c - mu_ref))
    series["bodies"] = labels
    return series


def _count_study(ex, w, truth, s) -> dict:
    ex.set_eval_window(w)
    result = {"counts": list(s.count_levels)}
    for level in s.count_levels:
        d = ex.measure(level, np.random.default_rng(s.seed + int(level)))
        recs = ex.reconstruct(d, w, s.sirt_iterations)
        for name, rec in recs.items():
            sc = ex.score(rec, truth)
            for key, val in sc.items():
                result.setdefault(name, {}).setdefault(key, []).append(val)
        log.info("Count level %g evaluated", level)
    return result


def _mismatch_study(ex, data, w, truth, s) -> dict:
    """Imposed angular offsets between reference and dynamic projections."""
    sl = slice(w.start - ex.n_ref, w.stop - ex.n_ref)
    ang = ex.scan.angles[w.start:w.stop]
    mu_ref = data["mu_ref"]
    offsets = np.asarray(s.mismatch_offsets_deg, dtype=float)

    def reference_at(angles):
        return ex.projector.forward(mu_ref, angles)

    # edge residual over a quasi-stationary rotation (the last reference rotation)
    per_rot = int(round(s.rotation_period / s.frame_interval))
    idx = np.arange(ex.n_ref - per_rot, ex.n_ref)
    p_static = attenuation(normalize(*_static_counts(ex, idx, s)))
    curve = mismatch_curve(p_static, ex.scan.angles[idx], reference_at, offsets)
    rmse_static, rmse_dyn = [], []
    for off in offsets:
        p_ref = forward_reference_projections(mu_ref, ang, ex.projector, offset_deg=off)
        rec = mu_ref + fbp(data["p_dyn"][sl] - p_ref, ang, ex.projector)
        rmse_static.append(M.rmse(rec, truth, ex.static_region))
        rmse_dyn.append(M.rmse(rec, truth, ex.dynamic_region))
    return {"offset_deg": offsets.tolist(), "edge_residual_normalized": curve["edge_rms_normalized"].tolist(),
            "residual_rms_normalized": curve["rms_normalized"].tolist(),
            "rmse_stationary_residual_fbp": rmse_static, "rmse_dynamic_residual_fbp": rmse_dyn}


def _static_counts(ex, idx, s):
    rng = np.random.default_rng(s.seed + 99)
    det = ex.detector
    raw = detector_counts(ex.trans_exact[idx], det, rng, dose=np.ones(idx.size))
    flat = average_frames(simulate_open_beam(det, s.n_flats, rng))
    dark = average_frames(simulate_open_beam(det, s.n_darks, rng, dark=True))
    return raw, flat, dark


# -------------------------------------------------------------------- plots
def _plot_iterations(it: dict, path: Path, unit: str) -> None:
    from . import visualization as V

    fig, axes = V.plt.subplots(1, 3, figsize=(11, 3.1), layout="constrained")
    names = [k for k in it if k != "iterations"]
    for ax, key, title in zip(axes, ("rmse_inside", "rmse_stationary", "rmse_dynamic"),
                              ("whole sample", "stationary region", "evolving region"), strict=True):
        V.plot_curves(it["iterations"], {n: it[n][key] for n in names}, xlabel="SIRT iterations",
                      ylabel=f"RMSE ({unit})", title=title, logx=True, ax=ax)
    fig.savefig(path, bbox_inches="tight")
    V.plt.close(fig)


def _plot_time_series(ts: dict, path: Path) -> None:
    from . import visualization as V

    bodies = ts["bodies"]
    fig, axes = V.plt.subplots(1, len(bodies), figsize=(3.0 * len(bodies) + 0.5, 2.9),
                               layout="constrained", squeeze=False)
    names = ["Ground truth", "Residual FBP", "Residual SIRT", "SIRT minus mu_ref"]
    for ax, body in zip(axes[0], bodies, strict=True):
        curves = {n: [entry[body] for entry in ts[n]] for n in names}
        V.plot_curves(ts["time_s"], curves, reference="Ground truth", xlabel="time (s)",
                      ylabel="liquid volume change (mm$^3$)", title=f"{body} body", ax=ax)
        if ax is not axes[0][0]:
            ax.get_legend().remove()
    fig.savefig(path, bbox_inches="tight")
    V.plt.close(fig)


def _plot_counts(cs: dict, path: Path, unit: str) -> None:
    from . import visualization as V

    fig, axes = V.plt.subplots(1, 3, figsize=(11, 3.1), layout="constrained")
    names = [k for k in cs if k != "counts"]
    for ax, key, title in zip(axes, ("rmse_inside", "rmse_stationary", "cnr_liquid"),
                              ("RMSE, whole sample", "RMSE, stationary region", "liquid CNR"),
                              strict=True):
        V.plot_curves(cs["counts"], {n: cs[n][key] for n in names},
                      xlabel="incident counts per pixel and frame",
                      ylabel="CNR" if key.startswith("cnr") else f"RMSE ({unit})", title=title,
                      logx=True, ax=ax)
        if ax is not axes[0]:
            ax.get_legend().remove()
    fig.savefig(path, bbox_inches="tight")
    V.plt.close(fig)


def _plot_mismatch(mm: dict, step: float, path: Path, unit: str) -> None:
    from . import visualization as V

    fig, axes = V.plt.subplots(1, 2, figsize=(8.4, 3.0), layout="constrained")
    V.plot_curves(mm["offset_deg"], {"edge residual": mm["edge_residual_normalized"],
                                     "all pixels": mm["residual_rms_normalized"]},
                  xlabel="imposed angular offset (deg)", ylabel="normalised residual RMS",
                  title="Projection residual (stationary rotation)", ax=axes[0])
    V.plot_curves(mm["offset_deg"], {"stationary region": mm["rmse_stationary_residual_fbp"],
                                     "evolving region": mm["rmse_dynamic_residual_fbp"]},
                  xlabel="imposed angular offset (deg)", ylabel=f"RMSE ({unit})",
                  title="Residual FBP error", ax=axes[1])
    for ax in axes:
        ax.axvspan(-step / 2, step / 2, color="#dddddd", zorder=0, label="_half step")
    fig.savefig(path, bbox_inches="tight")
    V.plt.close(fig)


def _markdown(r: dict) -> str:
    lines = ["# Synthetic demonstration: quantitative results", "",
             f"Pixel size {r['pixel_size_cm'] * 10:.3f} mm, {r['projections_per_window']} projections per "
             f"180 deg window, angular blur per exposure {r['angular_blur_deg']:.2f} deg, "
             f"{r['settings']['incident_counts']:g} incident counts per pixel and frame, "
             f"{r['settings']['reference_rotations']} reference rotations, SIRT with "
             f"{r['settings']['sirt_iterations']} iterations. Ground truth = phantom averaged over "
             "each window. Attenuation in cm^-1.", ""]
    for win in r["windows"]:
        lines += [f"## Window centred at t = {win['time_s']:.2f} s after the onset of the dynamic phase", "",
                  "| Method | RMSE whole | RMSE stationary | RMSE evolving | CNR grains | CNR liquid |",
                  "|---|---:|---:|---:|---:|---:|"]
        for name, sc in win["scores"].items():
            lines.append(f"| {name} | {sc['rmse_inside']:.3f} | {sc['rmse_stationary']:.3f} | "
                         f"{sc['rmse_dynamic']:.3f} | {sc['cnr_grain']:.2f} | {sc['cnr_liquid']:.2f} |")
        lines.append("")
    cs = r["counts"]
    lines += ["## Dependence on counting statistics (RMSE whole sample)", "",
              "| Method | " + " | ".join(f"{c:g} counts" for c in cs["counts"]) + " |",
              "|---|" + "---:|" * len(cs["counts"])]
    for name in [k for k in cs if k != "counts"]:
        lines.append(f"| {name} | " + " | ".join(f"{v:.3f}" for v in cs[name]["rmse_inside"]) + " |")
    lines += ["", f"Runtime: {r['runtime_s']:.0f} s", ""]
    return "\n".join(lines)
