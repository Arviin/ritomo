"""Minimal use of the Python API with in-memory arrays.

Replace the synthetic arrays by your own data:

* ``raw``    -- radiographs (n_frames, rows, columns) in acquisition order
* ``flat``   -- averaged open-beam image (rows, columns)
* ``dark``   -- averaged dark-current image (rows, columns)
"""

import numpy as np

import ritomo as rt
from ritomo.phantom import (
    DetectorModel,
    PhantomParameters,
    detector_counts,
    make_granular_phantom,
    simulate_transmission,
)

# --- 1. data (synthetic here) --------------------------------------------------
n_det, n_rows, pixel = 96, 4, 0.036                     # pixel size in cm
scan = rt.ContinuousScan.from_rotation(400, frame_interval=0.01, rotation_period=1.0,
                                       exposure_time=0.01)
phantom = make_granular_phantom(PhantomParameters(height=n_rows * pixel), t_start=3.2, t_end=3.9)
det = DetectorModel(n_det, n_rows, pixel, incident_counts=300, dark_level=0, read_noise=0)
raw = detector_counts(simulate_transmission(phantom, scan, det), det)
flat, dark = np.full((n_rows, n_det), 300.0), np.zeros((n_rows, n_det))

# --- 2. pre-processing ------------------------------------------------------------
trans = rt.normalize(raw, flat, dark)                     # transmission T
ref_frames = slice(0, 300)                                # three quasi-stationary rotations
ref_scan, dyn = scan.subset(ref_frames), np.arange(300, 400)

# --- 3. reference ------------------------------------------------------------------
projector = rt.make_projector("numpy", n_det, pixel_size=pixel)
mu_ref = rt.reference_volume(trans[ref_frames], ref_scan, projector, method="sirt")
p_ref, match = rt.measured_reference_projections(trans[ref_frames], ref_scan, scan.angles[dyn])
print("largest angular mismatch (deg):", np.abs(match.mismatch_deg).max())

# --- 4. residuals and sliding windows -----------------------------------------------
residual = rt.residual_projections(rt.attenuation(trans[dyn]), p_ref)
windows = rt.sliding_windows(scan, first=300, step=10)
settings = rt.SIRTSettings(n_iterations=30, lower=-mu_ref)   # enforces mu_ref + delta_mu >= 0
for window, delta_mu in rt.reconstruct_windows(residual, scan, windows, projector, method="sirt",
                                               sirt_settings=settings, frame_offset=300):
    mu = rt.recover_attenuation(mu_ref, delta_mu)
    print(f"t = {window.time:.3f} s: integrated change {delta_mu.sum() * pixel**3:+.5f} cm^2, "
          f"mean mu = {mu.mean():.3f} cm^-1")
