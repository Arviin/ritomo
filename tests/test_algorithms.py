import numpy as np
import pytest

from ritomo.algorithms import fbp, filter_projections, ramp_filter, sirt
from ritomo.projectors import NumpyProjector

from conftest import disc_sinogram


@pytest.mark.parametrize("filt", ["ram-lak", "shepp-logan", "cosine", "hamming", "hann"])
def test_fbp_quantitative_disc(filt):
    n, px, mu = 128, 0.05, 1.3
    p = NumpyProjector(n, pixel_size=px)
    ang = np.linspace(0, np.pi, 200, endpoint=False)
    sino = disc_sinogram(n, 2.0, mu, ang, pixel_size=px)
    rec = fbp(sino, ang, p, filter_name=filt)
    c = n // 2
    assert abs(rec[c - 8:c + 8, c - 8:c + 8].mean() - mu) < 0.01 * mu
    # background inside the field of view (outside the disc) is close to zero
    assert abs(rec[c, c + 50]) < 0.03 * mu


def test_fbp_360_equals_180():
    n = 64
    p = NumpyProjector(n)
    a180 = np.linspace(0, np.pi, 60, endpoint=False)
    a360 = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    s180 = disc_sinogram(n, 15, 0.2, a180, offset=(4, -3))
    s360 = disc_sinogram(n, 15, 0.2, a360, offset=(4, -3))
    r1, r2 = fbp(s180, a180, p), fbp(s360, a360, p)
    assert np.abs(r1 - r2)[16:48, 16:48].max() < 0.01


def test_ramp_filter_shape():
    r = ramp_filter(100)
    assert r.size >= 200 and r[0] > 0 and r[0] < 0.01
    with pytest.raises(ValueError):
        ramp_filter(10, "unknown")
    out = filter_projections(np.ones((2, 3, 20)))
    assert out.shape == (2, 3, 20)


def test_sirt_converges_and_respects_bounds(rng):
    n = 48
    p = NumpyProjector(n)
    truth = np.zeros((n, n), np.float32)
    truth[10:30, 15:35] = 1.0
    truth[30:40, 10:20] = 0.5
    ang = np.linspace(0, np.pi, 60, endpoint=False)
    sino = p.forward(truth, ang)
    errs = []
    x = sirt(sino, ang, p, n_iterations=300, lower=0.0,
             callback=lambda i, x: errs.append(float(np.abs(x - truth).mean())))
    assert x.min() >= 0
    assert errs[-1] < 0.25 * errs[0]
    assert np.all(np.diff(errs[5:]) < 1e-3)
    masked = sirt(sino, ang, p, n_iterations=5, mask=truth > 0)
    assert np.all(masked[truth == 0] == 0)


def test_sirt_linear_without_bounds(rng):
    n = 32
    p = NumpyProjector(n)
    ang = np.linspace(0, np.pi, 20, endpoint=False)
    a = rng.random((20, n)).astype(np.float32)
    b = rng.random((20, n)).astype(np.float32)
    xa, xb, xab = (sirt(s, ang, p, n_iterations=10) for s in (a, b, a + b))
    assert np.allclose(xa + xb, xab, atol=1e-4)
