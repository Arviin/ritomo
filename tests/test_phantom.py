import numpy as np

from ritomo.geometry import ContinuousScan
from ritomo.phantom import (
    DetectorModel,
    PhantomParameters,
    Sphere,
    detector_counts,
    make_granular_phantom,
    simulate_transmission,
)
from ritomo.projectors import NumpyProjector


def test_sphere_dynamics():
    s = Sphere((0, 0, 0), 1.0, 1.0, center1=(2, 0, 0), radius1=0.5, t0=1, t1=3)
    assert s.is_dynamic
    c, r = s.state(2.0)
    assert np.allclose(c, [1, 0, 0]) and np.isclose(r, 0.75)
    assert np.isclose(s.state(10)[1], 0.5)
    assert not Sphere((0, 0, 0), 1.0, 1.0).is_dynamic


def test_analytic_projection_matches_voxelisation():
    px, n, rows = 0.04, 96, 6
    ph = make_granular_phantom(PhantomParameters(height=rows * px), t_start=0.5, t_end=1.0, seed=3)
    labels = {s.label for s in ph.spheres}
    assert {"grain", "retained", "shrinking", "growing", "moving", "splitting"} <= labels
    det = DetectorModel(n, rows, px, subpixels=4, subframes=1)
    scan = ContinuousScan.from_rotation(6, frame_interval=0.1, rotation_period=1.0)
    p_an = -np.log(simulate_transmission(ph, scan, det))
    p_num = NumpyProjector(n, pixel_size=px).forward(ph.voxelize(0.0, n, rows, px), scan.angles)
    assert np.abs(p_an - p_num).mean() < 0.02 * p_an.mean()


def test_counts_statistics(rng):
    det = DetectorModel(8, 2, 1.0, incident_counts=400, dark_level=0, read_noise=0)
    raw = detector_counts(np.full((2000, 2, 8), 0.5), det, rng, dose=np.ones(2000))
    assert abs(raw.mean() - 200) < 1
    assert abs(raw.var() / 200 - 1) < 0.05
