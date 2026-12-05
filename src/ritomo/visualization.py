"""Plotting helpers for reconstructions and quantitative comparisons.

All functions return a :class:`matplotlib.figure.Figure` and optionally save
it (``path``). Images use a common grey scale per panel group so that
methods are compared at identical display ranges; attenuation *changes* use a
diverging colour map centred at zero. Series colours follow a fixed,
colour-vision-deficiency-checked categorical order and are paired with
distinct line styles and markers, so curves are never identified by colour
alone.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from .geometry import ContinuousScan, Window

__all__ = ["SERIES_COLORS", "style_for", "show_images", "plot_profiles", "plot_decomposition",
           "plot_windows", "plot_curves", "plot_bars"]

#: Categorical colours in fixed order (blue, orange, aqua, violet, red, green, magenta, yellow).
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647", "#008a17", "#ee7fac",
                 "#f2a600"]
_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
_LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1)), "-", "--"]
_REFERENCE_STYLE = {"color": "#191919", "linestyle": (0, (2, 2)), "linewidth": 1.6}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "font.size": 9, "axes.titlesize": 9,
    "axes.labelsize": 9, "legend.fontsize": 8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": False, "lines.linewidth": 1.6,
})


def style_for(index: int) -> dict:
    """Colour, line style and marker of categorical series ``index``."""
    i = index % len(SERIES_COLORS)
    return {"color": SERIES_COLORS[i], "linestyle": _LINESTYLES[i], "marker": _MARKERS[i]}


def _save(fig, path):
    if path is not None:
        fig.savefig(path, bbox_inches="tight")
    return fig


def show_images(images: Mapping[str, np.ndarray], *, ncols: int | None = None,
                vmin: float | None = None, vmax: float | None = None, cmap: str = "gray",
                unit: str = "", title: str | None = None, boxes: Sequence[tuple] = (),
                lines: Sequence[tuple] = (), panel_size: float = 2.4, path=None):
    """Show 2D images side by side with a shared display range and colour bar.

    ``boxes`` are ``(row0, row1, col0, col1, label)`` rectangles and ``lines``
    are ``((r0, c0), (r1, c1))`` segments drawn on every panel.
    """
    names = list(images)
    ncols = ncols or len(names)
    nrows = int(np.ceil(len(names) / ncols))
    arrays = [np.asarray(images[k]) for k in names]
    lo = vmin if vmin is not None else float(np.percentile(np.concatenate([a.ravel() for a in arrays]), 0.5))
    hi = vmax if vmax is not None else float(np.percentile(np.concatenate([a.ravel() for a in arrays]), 99.5))
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel_size * ncols + 0.6, panel_size * nrows + 0.3),
                             squeeze=False, layout="constrained")
    im = None
    for ax, name, arr in zip(axes.ravel(), names, arrays, strict=False):
        im = ax.imshow(arr, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
        ax.set_title(name)
        ax.set_xticks([])
        ax.set_yticks([])
        for r0, r1, c0, c1, label in boxes:
            ax.add_patch(plt.Rectangle((c0 - 0.5, r0 - 0.5), c1 - c0, r1 - r0, fill=False,
                                       edgecolor="#f2a600", linewidth=1.2))
            ax.text(c0, r0 - 1.5, label, color="#f2a600", fontsize=7, va="bottom")
        for (r0, c0), (r1, c1) in lines:
            ax.plot([c0, c1], [r0, r1], color="#00b894", linewidth=1.0)
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    if im is not None:
        cb = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, pad=0.01)
        cb.set_label(unit)
    if title:
        fig.suptitle(title)
    return _save(fig, path)


def plot_profiles(profiles: Mapping[str, tuple[np.ndarray, np.ndarray]], *, reference: str | None = None,
                  xlabel: str = "distance", ylabel: str = "attenuation", title: str | None = None,
                  ax=None, path=None):
    """Line profiles; the entry named ``reference`` is drawn as a dashed black line."""
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(4.6, 3.0), layout="constrained")
    k = 0
    for name, (x, y) in profiles.items():
        if name == reference:
            ax.plot(x, y, label=name, **_REFERENCE_STYLE)
        else:
            st = style_for(k)
            ax.plot(x, y, label=name, color=st["color"], linestyle=st["linestyle"])
            k += 1
    ax.axhline(0, color="#bbbbbb", linewidth=0.8, zorder=0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.legend(frameon=False)
    return _save(fig or ax.figure, path)


def plot_decomposition(p_dyn: np.ndarray, p_ref: np.ndarray, residual: np.ndarray,
                       mu_ref: np.ndarray, delta_mu: np.ndarray, mu: np.ndarray, *,
                       unit: str = "", path=None):
    """Projection- and reconstruction-domain view of the residual workflow.

    Top: dynamic, reference and residual sinograms (angles x detector).
    Bottom: reference volume, reconstructed change and recovered attenuation.
    """
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 6.4), layout="constrained")
    lo, hi = np.percentile(np.concatenate([p_dyn.ravel(), p_ref.ravel()]), [0.5, 99.5])
    rmax = float(np.percentile(np.abs(residual), 99.5))
    panels = [
        (p_dyn, "dynamic sinogram  $p_k$", "gray", lo, hi, ""),
        (p_ref, "reference sinogram  $p_{ref,k}$", "gray", lo, hi, ""),
        (residual, "residual  $r_k = p_k - p_{ref,k}$", "RdBu_r", -rmax, rmax, ""),
    ]
    for ax, (img, t, cm, a, b, _) in zip(axes[0], panels, strict=True):
        im = ax.imshow(img, cmap=cm, vmin=a, vmax=b, aspect="auto", interpolation="nearest")
        ax.set_title(t)
        ax.set_xlabel("detector column")
        ax.set_ylabel("projection in window")
        fig.colorbar(im, ax=ax, shrink=0.8, label="line integral")
    mlo, mhi = np.percentile(np.concatenate([mu_ref.ravel(), mu.ravel()]), [0.5, 99.8])
    dmax = float(np.percentile(np.abs(delta_mu), 99.8))
    panels = [(mu_ref, r"reference  $\mu_{ref}$", "gray", mlo, mhi),
              (delta_mu, r"change  $\Delta\mu$", "RdBu_r", -dmax, dmax),
              (mu, r"recovered  $\mu_{ref} + \Delta\mu$", "gray", mlo, mhi)]
    for ax, (img, t, cm, a, b) in zip(axes[1], panels, strict=True):
        im = ax.imshow(img, cmap=cm, vmin=a, vmax=b, interpolation="nearest")
        ax.set_title(t)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, shrink=0.8, label=unit)
    return _save(fig, path)


def plot_windows(scan: ContinuousScan, windows: Sequence[Window], *, path=None):
    """Sliding-window schematic.

    Top: rotation angle (modulo 360 degrees) of every projection versus time.
    Bottom: the time span of each given window as a bar, with its assigned
    time (centre of the acquisition interval) marked.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.4, 4.2), sharex=True, layout="constrained",
                                   gridspec_kw={"height_ratios": [1.2, 1]})
    ax1.plot(scan.times, np.mod(scan.angles_deg, 360), ".", color="#666666", markersize=2)
    ax1.set_ylabel("angle mod 360 (deg)")
    ax1.set_yticks([0, 90, 180, 270, 360])
    dt = float(np.median(np.diff(scan.times))) if len(scan) > 1 else 0.0
    for k, w in enumerate(windows):
        st = style_for(k)
        t0, t1 = scan.times[w.start] - dt / 2, scan.times[w.stop - 1] + dt / 2
        ax2.barh(k, t1 - t0, left=t0, height=0.6, color=st["color"], edgecolor="white", linewidth=2)
        ax2.plot([w.time], [k], "|", color="#191919", markersize=12, markeredgewidth=2)
        a0 = np.mod(scan.angles_deg[w.start], 360)
        ax2.text(t1 + 2 * dt, k, f"window {w.index}: {w.n_projections} proj., "
                 f"{a0:.0f}\u00b0 + {w.angular_span_deg:.0f}\u00b0", va="center", fontsize=7)
    ax2.set_yticks([])
    ax2.invert_yaxis()
    ax2.set_xlabel("time (s)   (| = time assigned to the window)")
    ax2.spines["left"].set_visible(False)
    lo, hi = ax2.get_xlim()
    ax2.set_xlim(lo, hi + 0.35 * (hi - lo))
    return _save(fig, path)


def plot_curves(x, curves: Mapping[str, np.ndarray], *, reference: str | None = None,
                xlabel: str = "", ylabel: str = "", title: str | None = None, logx: bool = False,
                ax=None, path=None):
    """Several y(x) curves with markers; ``reference`` is drawn dashed black."""
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(4.6, 3.0), layout="constrained")
    k = 0
    for name, y in curves.items():
        xx = x[name] if isinstance(x, Mapping) else x
        if name == reference:
            ax.plot(xx, y, label=name, **_REFERENCE_STYLE)
        else:
            st = style_for(k)
            ax.plot(xx, y, label=name, color=st["color"], linestyle=st["linestyle"],
                    marker=st["marker"], markersize=4)
            k += 1
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.legend(frameon=False)
    return _save(fig or ax.figure, path)


def plot_bars(values: Mapping[str, float], *, ylabel: str = "", title: str | None = None,
              ax=None, fmt: str = "{:.3f}", path=None):
    """Bar chart of one value per method, labelled with the value."""
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(4.0, 2.8), layout="constrained")
    names = list(values)
    vals = [values[k] for k in names]
    bars = ax.bar(range(len(names)), vals, color=[style_for(i)["color"] for i in range(len(names))],
                  edgecolor="white", linewidth=2)
    for b, v in zip(bars, vals, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(v), ha="center",
                va="bottom", fontsize=7)
    ax.set_xticks(range(len(names)), names, rotation=25, ha="right")
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    return _save(fig or ax.figure, path)
