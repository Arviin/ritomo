import numpy as np
import pytest

from ritomo.projectors import (
    AstraProjector,
    NumpyProjector,
    astra_available,
    astra_cuda_available,
    make_projector,
)

from conftest import disc_sinogram

needs_astra = pytest.mark.skipif(not astra_available(), reason="ASTRA Toolbox not installed")


def test_adjoint_identity(rng):
    p = NumpyProjector(40, 36, center=19.3, pixel_size=0.5)
    ang = np.deg2rad(np.linspace(0, 360, 23, endpoint=False) + 1.7)
    x = rng.random((3, 36, 36)).astype(np.float32)
    y = rng.random((23, 3, 40)).astype(np.float32)
    lhs = np.vdot(p.forward(x, ang).astype(np.float64), y)
    rhs = np.vdot(x.astype(np.float64), p.adjoint(y, ang))
    assert np.isclose(lhs, rhs, rtol=1e-5)


def test_forward_matches_analytic_disc():
    n, px = 128, 0.1
    p = NumpyProjector(n, pixel_size=px)
    yy, xx = np.mgrid[:n, :n]
    x = (xx - (n - 1) / 2) * px
    y = ((n - 1) / 2 - yy) * px
    cx, cy, rad, mu = 1.5, -0.8, 2.5, 0.7
    # supersampled disc
    ss = 4
    off = (np.arange(ss) + 0.5) / ss - 0.5
    img = np.zeros((n, n))
    for a in off:
        for b in off:
            img += ((x + a * px - cx) ** 2 + (y - b * px - cy) ** 2 <= rad ** 2)
    img *= mu / ss ** 2
    ang = np.deg2rad(np.arange(0, 180, 7.5))
    num = p.forward(img, ang)
    ana = disc_sinogram(n, rad, mu, ang, pixel_size=px, offset=(cx, cy))
    assert np.abs(num - ana).mean() < 0.005 * ana.max()
    assert np.abs(num - ana).max() < 0.1 * ana.max()
    assert np.allclose(num.sum(1), ana.sum(1), rtol=0.01)


def test_geometry_convention_point():
    """A point at (x, y) projects onto s = x cos(theta) + y sin(theta)."""
    n = 64
    p = NumpyProjector(n)
    img = np.zeros((n, n), np.float32)
    row, col = 10, 45
    img[row, col] = 1.0
    x, y = col - (n - 1) / 2, (n - 1) / 2 - row
    for deg in (0, 30, 90, 135, 250):
        th = np.deg2rad(deg)
        prof = p.forward(img, [th])[0]
        centroid = (prof * np.arange(n)).sum() / prof.sum()
        assert abs(centroid - (x * np.cos(th) + y * np.sin(th) + (n - 1) / 2)) < 0.35


def test_center_of_rotation_shift():
    n = 64
    base = NumpyProjector(n)
    shifted = NumpyProjector(n, center=(n - 1) / 2 + 3)
    img = np.zeros((n, n), np.float32)
    img[20:30, 30:40] = 1
    ang = np.deg2rad([0, 33, 90])
    a = base.forward(img, ang)
    b = shifted.forward(img, ang)
    assert np.allclose(np.roll(a, 3, axis=-1)[:, 5:-5], b[:, 5:-5], atol=1e-5)


def test_backproject_constant():
    p = NumpyProjector(32)
    ang = np.linspace(0, np.pi, 10, endpoint=False)
    w = np.full(10, 0.3)
    bp = p.backproject(np.ones((10, 32), np.float32), ang, w)
    assert np.allclose(bp[12:20, 12:20], 3.0, atol=1e-5)


def test_cache_budget():
    p = NumpyProjector(64, cache_bytes=200_000)
    p.forward(np.ones((64, 64), np.float32), np.linspace(0, np.pi, 20))
    assert p._cache_size <= 200_000


def test_input_validation():
    p = NumpyProjector(32)
    with pytest.raises(ValueError):
        p.forward(np.ones((30, 30)), [0.0])
    with pytest.raises(ValueError):
        p.adjoint(np.ones((3, 31)), [0.0, 1.0, 2.0])
    with pytest.raises(ValueError):
        make_projector("nonsense", 32)


@needs_astra
def test_astra_cpu_matches_numpy(rng):
    n, nd = 48, 52
    x = rng.random((2, n, n)).astype(np.float32)
    ang = np.deg2rad(np.linspace(0, 360, 19, endpoint=False) + 2.1)
    for center in (None, 24.7):
        a = AstraProjector(nd, n, center=center, pixel_size=0.3, gpu=False)
        b = NumpyProjector(nd, n, center=center, pixel_size=0.3)
        fa, fb = a.forward(x, ang), b.forward(x, ang)
        assert np.abs(fa - fb).max() < 1e-3 * np.abs(fb).max()
        y = rng.random(fa.shape).astype(np.float32)
        assert np.abs(a.adjoint(y, ang) - b.adjoint(y, ang)).max() < 1e-3 * np.abs(b.adjoint(y, ang)).max()


@pytest.mark.skipif(not astra_cuda_available(), reason="ASTRA with CUDA and a GPU not available")
def test_astra_gpu_matches_numpy(rng):
    from ritomo.algorithms import fbp, sirt
    n = 64
    ang = np.linspace(0, np.pi, 90, endpoint=False)
    sino = np.repeat(disc_sinogram(n, 20, 0.5, ang)[:, None, :], 3, axis=1)
    gpu, cpu = AstraProjector(n, gpu=True), NumpyProjector(n)
    assert np.allclose(fbp(sino, ang, gpu)[:, 24:40, 24:40], fbp(sino, ang, cpu)[:, 24:40, 24:40],
                       atol=0.01)
    assert np.allclose(sirt(sino, ang, gpu, n_iterations=50)[:, 24:40, 24:40], 0.5, atol=0.02)
    x = rng.random((3, n, n)).astype(np.float32)
    assert np.abs(gpu.forward(x, ang) - cpu.forward(x, ang)).max() < 0.02 * np.abs(cpu.forward(x, ang)).max()
