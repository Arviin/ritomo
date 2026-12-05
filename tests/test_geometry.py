import numpy as np
import pytest

from ritomo.geometry import (
    ContinuousScan,
    angular_weights,
    sequence_weights,
    sliding_windows,
    split_rotations,
)


def test_from_rotation_angles_and_blur():
    scan = ContinuousScan.from_rotation(200, frame_interval=0.01, rotation_period=1.0,
                                        start_angle_deg=10.0, exposure_time=0.01)
    assert np.isclose(scan.angular_step_deg, 3.6)
    assert np.isclose(scan.angles_deg[0], 10.0)
    assert np.isclose(scan.angular_blur_deg, 3.6)
    assert np.isclose(scan.angular_velocity_deg, 360.0)
    rev = ContinuousScan.from_rotation(10, frame_interval=0.01, rotation_period=1.0, direction=-1)
    assert np.all(np.diff(rev.angles) < 0)


def test_scan_validation():
    with pytest.raises(ValueError):
        ContinuousScan(np.zeros(3), np.zeros(2))
    with pytest.raises(ValueError):
        ContinuousScan(np.zeros(3), np.array([0.0, 0.0, 1.0]))


def test_sliding_windows_uniform():
    scan = ContinuousScan.from_rotation(300, frame_interval=0.01, rotation_period=1.0)
    wins = sliding_windows(scan, angular_range_deg=180, step=1)
    assert all(w.n_projections == 50 for w in wins)
    assert len(wins) == 300 - 50 + 1
    assert wins[1].start - wins[0].start == 1
    # time = centre of the acquisition interval
    w = wins[10]
    assert np.isclose(w.time, 0.5 * (scan.times[w.start] + scan.times[w.stop - 1]))
    assert np.isclose(w.angular_span_deg, 180.0)
    # 360 degree windows and larger steps
    wins360 = sliding_windows(scan, angular_range_deg=360, step=5)
    assert all(w.n_projections == 100 for w in wins360)
    assert wins360[1].start == 5


def test_sliding_windows_non_divisible_step_and_reverse():
    scan = ContinuousScan.from_rotation(200, frame_interval=0.01, rotation_period=1.3, direction=-1)
    step = scan.angular_step_deg
    w = sliding_windows(scan)[0]
    assert w.n_projections == int(np.ceil(180 / step - 1e-9))
    assert (w.n_projections - 1) * step < 180 <= w.n_projections * step + 1e-9


def test_sliding_windows_require_monotonic():
    scan = ContinuousScan.from_angles(np.array([0, 10, 5, 20.0]))
    with pytest.raises(ValueError, match="monotonic"):
        sliding_windows(scan)


def test_missing_frame_detected():
    scan = ContinuousScan.from_rotation(120, frame_interval=0.01, rotation_period=1.0)
    keep = np.setdiff1d(np.arange(120), [20])
    gappy = scan.subset(keep)
    w = sliding_windows(gappy)[0]
    assert np.isclose(w.max_gap_deg, 7.2)


@pytest.mark.parametrize("n", [7, 50, 180])
def test_angular_weights_uniform(n):
    ang = np.linspace(0, np.pi, n, endpoint=False)
    w = angular_weights(ang)
    assert np.allclose(w, np.pi / n)
    assert np.isclose(w.sum(), np.pi)


def test_angular_weights_redundant_and_irregular():
    ang = np.linspace(0, 4 * np.pi, 400, endpoint=False)  # two turns, 4-fold redundant mod pi
    w = angular_weights(ang)
    assert np.isclose(w.sum(), np.pi)
    assert np.allclose(w, np.pi / 400)
    irregular = np.array([0.0, 0.1, 0.5, 2.0])
    w = angular_weights(irregular)
    assert np.isclose(w.sum(), np.pi)
    assert w[3] > w[1]


def test_sequence_weights_gap():
    ang = np.deg2rad(np.array([0, 3.6, 7.2, 14.4, 18.0]))
    w = np.rad2deg(sequence_weights(ang))
    assert np.allclose(w, [3.6, 3.6, 5.4, 5.4, 3.6])


def test_split_rotations():
    scan = ContinuousScan.from_rotation(350, frame_interval=0.01, rotation_period=1.0)
    turns = split_rotations(scan)
    assert len(turns) == 3
    assert all(t.size == 100 for t in turns)
