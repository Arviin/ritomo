"""End-to-end example of the file-based workflow.

1. Simulates a small continuous-rotation acquisition (three quasi-stationary
   rotations followed by an evolving phase) and writes it as ordinary image
   files: a directory of TIFF projections plus multi-page TIFF open-beam and
   dark images -- exactly as one would organise measured data.
2. Reconstructs the files with the configuration in
   ``synthetic_pipeline.toml`` (the same call as ``ritomo run``).
3. Plots a slice of the reference, the attenuation change and the total
   attenuation for a few time points.

Run from the repository root:  pixi run example-pipeline
"""

import logging
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import tifffile

matplotlib.use("Agg")  # write figures to files (no display needed)


from ritomo import load_config
from ritomo.geometry import ContinuousScan
from ritomo.phantom import (
    DetectorModel,
    PhantomParameters,
    detector_counts,
    make_granular_phantom,
    simulate_open_beam,
    simulate_transmission,
)
from ritomo.pipeline import run_pipeline
from ritomo.visualization import plt, show_images

HERE = Path(__file__).resolve().parent
N_DET, N_ROWS, PIXEL = 112, 8, 0.03


def write_synthetic_files(folder: Path) -> None:
    rng = np.random.default_rng(3)
    scan = ContinuousScan.from_rotation(500, frame_interval=0.01, rotation_period=1.0,
                                        exposure_time=0.01)
    phantom = make_granular_phantom(PhantomParameters(height=N_ROWS * PIXEL), t_start=3.3,
                                    t_end=4.7, seed=11)
    detector = DetectorModel(N_DET, N_ROWS, PIXEL, incident_counts=500, dose_fluctuation=0.01)
    raw = detector_counts(simulate_transmission(phantom, scan, detector), detector, rng)
    (folder / "projections").mkdir(parents=True, exist_ok=True)
    for k, frame in enumerate(raw):
        tifffile.imwrite(folder / "projections" / f"proj_{k:05d}.tif", frame)
    tifffile.imwrite(folder / "open_beam.tif", simulate_open_beam(detector, 30, rng),
                     photometric="minisblack")
    tifffile.imwrite(folder / "dark.tif", simulate_open_beam(detector, 10, rng, dark=True),
                     photometric="minisblack")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    data = HERE / "data"
    if not (data / "projections").is_dir():
        print("Writing synthetic example data to", data)
        write_synthetic_files(data)
    cfg = load_config(HERE / "synthetic_pipeline.toml")
    result = run_pipeline(cfg)
    print(f"{result.n_windows} windows written to {result.output_file}")
    print(f"centre of rotation: column {result.center_of_rotation:.2f}")

    with h5py.File(result.output_file) as f:
        times, mu_ref = f["time"][()], f["mu_ref"][()]
        picks = np.linspace(0, len(times) - 1, 3).astype(int)
        row = mu_ref.shape[0] // 2
        images = {"reference $\\mu_{ref}$": mu_ref[row]}
        images.update({f"$\\mu$, t = {times[k]:.2f} s": f["mu"][k, row] for k in picks})
        changes = {f"$\\Delta\\mu$, t = {times[k]:.2f} s": f["delta_mu"][k, row] for k in picks}
    out = result.output_file.parent
    show_images(images, ncols=4, vmin=-0.1, vmax=1.6, unit="cm$^{-1}$",
                path=out / "pipeline_example_mu.png")
    show_images(changes, ncols=3, vmin=-1.2, vmax=1.2, cmap="RdBu_r", unit="cm$^{-1}$",
                path=out / "pipeline_example_delta.png")
    plt.close("all")
    print("Figures written to", out)


if __name__ == "__main__":
    main()
