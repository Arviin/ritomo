import numpy as np
import pytest


@pytest.fixture
def rng():
    return np.random.default_rng(1234)


def disc_sinogram(n_det, radius, mu, angles, center=None, pixel_size=1.0, offset=(0.0, 0.0)):
    """Analytic parallel-beam projections of a uniform disc (physical units)."""
    center = (n_det - 1) / 2 if center is None else center
    s = (np.arange(n_det) - center) * pixel_size
    sc = offset[0] * np.cos(angles) + offset[1] * np.sin(angles)
    d = s[None, :] - sc[:, None]
    return (2 * mu * np.sqrt(np.clip(radius ** 2 - d ** 2, 0, None))).astype(np.float32)
