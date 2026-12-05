"""Command-line interface: ``ritomo <command> ...``.

Commands
--------
check     verify the installation and list available back ends
template  write an annotated configuration template
run       run the reconstruction pipeline from a TOML configuration
demo      synthetic demonstration with figures and metrics
export    export volumes from a result file to TIFF / NumPy
info      summarise a result file
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from . import __version__


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")


def cmd_check(args: argparse.Namespace) -> int:
    import platform

    import numpy as np

    from .algorithms import fbp
    from .projectors import astra_available, astra_cuda_available, make_projector

    print(f"ritomo {__version__} | Python {platform.python_version()} | {platform.platform()}")
    for mod in ("numpy", "scipy", "matplotlib", "tifffile", "h5py", "astropy", "astra"):
        try:
            m = __import__(mod)
            print(f"  {mod:<11s} {getattr(m, '__version__', 'installed')}")
        except Exception:
            print(f"  {mod:<11s} not installed" + (" (optional)" if mod in ("astropy", "astra") else ""))
    backends = ["numpy"] + (["astra-cpu"] if astra_available() else []) + (
        ["astra-gpu"] if astra_cuda_available() else [])
    print("Available back ends: " + ", ".join(backends))
    # Numerical self-test: FBP of a uniform disc must recover its attenuation.
    n, radius, mu = 64, 20.0, 0.5
    s = np.arange(n) - (n - 1) / 2
    line = 2 * np.sqrt(np.clip(radius ** 2 - s ** 2, 0, None)) * mu
    angles = np.linspace(0, np.pi, 90, endpoint=False)
    ok = True
    for b in backends:
        rec = fbp(np.tile(line, (angles.size, 1)), angles, make_projector(b, n))
        value = float(rec[n // 2 - 5:n // 2 + 5, n // 2 - 5:n // 2 + 5].mean())
        good = abs(value - mu) < 0.01 * mu
        ok &= good
        print(f"  self-test [{b}]: disc attenuation {value:.4f} (expected {mu}) "
              + ("OK" if good else "FAILED"))
    print("Installation OK." if ok else "Installation check FAILED.")
    return 0 if ok else 1


def cmd_template(args: argparse.Namespace) -> int:
    from .config import write_template

    path = write_template(args.path, overwrite=args.overwrite)
    print(f"Wrote annotated configuration template to {path}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from .config import load_config
    from .pipeline import run_pipeline

    _setup_logging(args.verbose)
    cfg = load_config(args.config)
    if args.output:
        cfg.output.file = str(Path(args.output).resolve())
    if args.overwrite:
        cfg.output.overwrite = True
    t0 = time.perf_counter()
    result = run_pipeline(cfg)
    print(f"Reconstructed {result.n_windows} windows in {time.perf_counter() - t0:.1f} s -> "
          f"{result.output_file}")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    import matplotlib

    matplotlib.use("Agg")  # figures are written to files only
    from .demo import load_demo_settings, run_demo

    _setup_logging(args.verbose)
    settings = load_demo_settings(args.config, quick=args.quick)
    if args.backend:
        settings.backend = args.backend
    run_demo(args.output, settings)
    print(f"Figures and metrics written to {Path(args.output).resolve()}")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    import h5py
    import numpy as np

    from .io import save_stack

    with h5py.File(args.result, "r") as f:
        if args.dataset not in f:
            raise SystemExit(f"Dataset '{args.dataset}' not in {args.result}; available: {list(f)}")
        ds = f[args.dataset]
        if args.dataset == "mu_ref":
            data, name = ds[()], "mu_ref"
            items = [(name, data)]
        else:
            idx = range(ds.shape[0]) if args.window is None else [args.window]
            times = f["time"][()]
            items = [(f"{args.dataset}_w{k:05d}_t{times[k]:.4f}s", ds[k]) for k in idx]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, arr in items:
        target = out / (name + (".tif" if args.format == "tiff" else ".npy"))
        save_stack(target, np.asarray(arr))
        print(f"wrote {target}")
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    import h5py

    with h5py.File(args.result, "r") as f:
        print(f"{args.result}")
        for k, v in f.attrs.items():
            if k != "config_toml":
                print(f"  {k}: {v}")
        for k in f:
            print(f"  /{k}: shape {f[k].shape}, dtype {f[k].dtype}")
        if "time" in f:
            t = f["time"][()]
            print(f"  windows: {t.size}, t = {t.min():.4f} ... {t.max():.4f} s")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ritomo", description=(
        "Reference-informed residual reconstruction for time-resolved tomography."))
    p.add_argument("--version", action="version", version=f"ritomo {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("check", help="verify the installation")
    s.set_defaults(func=cmd_check)

    s = sub.add_parser("template", help="write an annotated configuration template")
    s.add_argument("path", nargs="?", default="ritomo_config.toml")
    s.add_argument("--overwrite", action="store_true")
    s.set_defaults(func=cmd_template)

    s = sub.add_parser("run", help="run the reconstruction pipeline")
    s.add_argument("config", help="TOML configuration file")
    s.add_argument("-o", "--output", help="override output.file")
    s.add_argument("--overwrite", action="store_true", help="overwrite an existing output file")
    s.add_argument("-v", "--verbose", action="store_true")
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("demo", help="synthetic demonstration and validation")
    s.add_argument("-o", "--output", default="results/demo")
    s.add_argument("--quick", action="store_true", help="reduced problem size (about a minute)")
    s.add_argument("--config", help="TOML file with a [demo] table overriding the settings")
    s.add_argument("--backend", help="projector back end (numpy, astra, astra-cpu, astra-gpu, auto)")
    s.add_argument("-v", "--verbose", action="store_true")
    s.set_defaults(func=cmd_demo)

    s = sub.add_parser("export", help="export volumes from a result file")
    s.add_argument("result", help="HDF5 file written by 'ritomo run'")
    s.add_argument("--dataset", default="mu", choices=["mu", "delta_mu", "mu_ref"])
    s.add_argument("--window", type=int, help="window index (default: all)")
    s.add_argument("--format", default="tiff", choices=["tiff", "npy"])
    s.add_argument("--out", default="export")
    s.set_defaults(func=cmd_export)

    s = sub.add_parser("info", help="summarise a result file")
    s.add_argument("result")
    s.set_defaults(func=cmd_info)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except (ValueError, FileNotFoundError, FileExistsError, KeyError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
