import numpy as np
import pytest

from ritomo.algorithms import fbp, sirt
from ritomo.dynamic import FBPSettings, SIRTSettings, reconstruct_windows
from ritomo.geometry import ContinuousScan, sliding_windows
from ritomo.projectors import NumpyProjector


@pytest.fixture
def setup(rng):
    n = 40
    scan = ContinuousScan.from_rotation(160, frame_interval=0.025, rotation_period=1.0)  # 9 deg/frame
    P = NumpyProjector(n)
    data = rng.normal(size=(160, 2, n)).astype(np.float32)
    return scan, P, data


def test_incremental_fbp_equals_direct(setup):
    scan, P, data = setup
    wins = sliding_windows(scan, first=20)[:30]
    inc = list(reconstruct_windows(data, scan, wins, P, method="fbp"))
    direct = list(reconstruct_windows(data, scan, wins, P, method="fbp",
                                      fbp_settings=FBPSettings(incremental=False)))
    for (w1, a), (w2, b) in zip(inc, direct, strict=True):
        assert w1 == w2
        assert np.allclose(a, b, atol=1e-4 * np.abs(b).max())
    # window FBP equals plain FBP for uniform sampling
    w = wins[5]
    ref = fbp(data[w.start:w.stop], scan.angles[w.start:w.stop], P)
    assert np.allclose(inc[5][1], ref, atol=1e-4 * np.abs(ref).max())


def test_frame_offset_and_sirt(setup):
    scan, P, data = setup
    wins = sliding_windows(scan, first=100, step=7)[:3]
    sub = data[100:]
    out = list(reconstruct_windows(sub, scan, wins, P, method="sirt",
                                   sirt_settings=SIRTSettings(n_iterations=5), frame_offset=100))
    w, vol = out[1]
    expected = sirt(data[w.start:w.stop], scan.angles[w.start:w.stop], P, n_iterations=5)
    assert np.allclose(vol, expected, atol=1e-6)
    with pytest.raises(ValueError):
        list(reconstruct_windows(data[110:], scan, wins, P, frame_offset=110))
    with pytest.raises(ValueError):
        list(reconstruct_windows(data, scan, wins, P, method="art"))
