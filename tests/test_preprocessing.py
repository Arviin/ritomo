import numpy as np
import pytest

from ritomo.preprocessing import attenuation, average_frames, dose_factors, normalize, remove_outliers


def test_normalize_and_dose(rng):
    flat = np.full((4, 6), 1000.0, np.float32)
    dark = np.full((4, 6), 100.0, np.float32)
    t_true = np.full((3, 4, 6), 0.5, np.float32)
    t_true[:, :, :2] = 1.0  # open-beam columns
    dose = np.array([1.0, 1.1, 0.9], np.float32)
    raw = (flat - dark) * dose[:, None, None] * t_true + dark
    f = dose_factors(raw, flat, dark, (0, 4, 0, 2))
    assert np.allclose(f, 1 / dose)
    t = normalize(raw, flat, dark, dose=f)
    assert np.allclose(t, t_true, atol=1e-6)
    assert np.allclose(attenuation(t)[:, :, 3], np.log(2), atol=1e-6)


def test_dead_pixels_and_clipping():
    flat = np.ones((2, 2), np.float32)
    flat[0, 0] = 0
    t = normalize(np.zeros((1, 2, 2)), flat, 0.0)
    assert t[0, 0, 0] == 1.0
    assert np.isfinite(attenuation(t, 1e-3)).all()
    assert attenuation(np.array([-1.0]), 1e-3)[0] == pytest.approx(-np.log(1e-3))
    with pytest.raises(ValueError):
        normalize(np.zeros((1, 3, 3)), flat, 0.0)


def test_average_and_outliers(rng):
    frames = rng.normal(100, 1, (5, 20, 20)).astype(np.float32)
    assert average_frames(frames).shape == (20, 20)
    img = frames[0].copy()
    img[5, 5] = 1000
    clean = remove_outliers(img, threshold=5)
    assert clean[5, 5] < 110
    assert np.allclose(np.delete(clean.ravel(), 5 * 20 + 5), np.delete(img.ravel(), 5 * 20 + 5))
