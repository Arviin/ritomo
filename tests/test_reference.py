import numpy as np
import pytest

from ritomo.algorithms import fbp
from ritomo.geometry import ContinuousScan, angular_weights
from ritomo.projectors import NumpyProjector
from ritomo.reference import (
    combine_reference_transmissions,
    estimate_angular_offset,
    estimate_center_of_rotation,
    forward_reference_projections,
    match_reference_angles,
    measured_reference_projections,
    recover_attenuation,
    residual_projections,
)

from conftest import disc_sinogram


def _ref_scan(rotations=3, per_rot=40):
    return ContinuousScan.from_rotation(rotations * per_rot, frame_interval=1.0 / per_rot,
                                        rotation_period=1.0)


def test_nearest_matching_synchronised():
    ref = _ref_scan()
    dyn = ContinuousScan.from_rotation(200, frame_interval=0.025, rotation_period=1.0)
    m = match_reference_angles(dyn.angles, ref)
    assert m.n_rotations == 3
    assert np.abs(m.mismatch_deg).max() < 1e-9
    # every dynamic frame k is matched with frame k mod 40 of each rotation
    k = 77
    assert set(m.index0[k]) == {k % 40, k % 40 + 40, k % 40 + 80}


def test_linear_matching_and_offset():
    ref = _ref_scan(1, 40)  # 9 degree steps
    target = np.deg2rad([4.5, 9.0, 359.0])
    m = match_reference_angles(target, ref, method="linear")
    assert np.isclose(m.weight1[0, 0], 0.5)
    assert m.index0[0, 0] == 0 and m.index1[0, 0] == 1
    assert np.isclose(m.weight1[1, 0], 0.0) or np.isclose(m.weight1[1, 0], 1.0)
    # wrap-around between 351 and 0 degrees
    assert {m.index0[2, 0], m.index1[2, 0]} == {39, 0}
    m2 = match_reference_angles(np.deg2rad([9.0]), ref, offset_deg=9.0)
    assert m2.index0[0, 0] == 0
    with pytest.raises(ValueError, match="mismatch"):
        match_reference_angles(np.deg2rad([4.5]), ref, max_mismatch_deg=1.0)


def test_combination_averages_before_log():
    ref = _ref_scan(2, 4)
    t = np.zeros((8, 1, 3), np.float32)
    t[:4] = 0.2
    t[4:] = 0.4
    p, m = measured_reference_projections(t, ref, ref.angles[:4])
    assert np.allclose(p, -np.log(0.3))
    assert np.allclose(combine_reference_transmissions(t, m), 0.3)


def test_residual_sign_and_recovery():
    n = 64
    P = NumpyProjector(n)
    ang = np.linspace(0, np.pi, 90, endpoint=False)
    mu_ref = np.zeros((n, n), np.float32)
    mu_ref[20:44, 20:44] = 0.3
    delta = np.zeros_like(mu_ref)
    delta[25:30, 25:30] = -0.3   # material removed
    delta[35:40, 35:40] = 0.5    # material added
    p_ref = P.forward(mu_ref, ang)
    p_dyn = P.forward(mu_ref + delta, ang)
    r = residual_projections(p_dyn, p_ref)
    assert np.allclose(r, P.forward(delta, ang), atol=1e-5)
    assert np.allclose(r, -np.log(np.exp(-p_dyn) / np.exp(-p_ref)), atol=1e-5)
    rec_delta = fbp(r, ang, P)
    assert rec_delta[26:29, 26:29].mean() < -0.2
    assert rec_delta[36:39, 36:39].mean() > 0.35
    # linearity: mu_ref + FBP(r) == FBP(p_dyn) when mu_ref is reconstructed from the same angles
    total = recover_attenuation(fbp(p_ref, ang, P), rec_delta)
    assert np.allclose(total, fbp(p_dyn, ang, P), atol=1e-4)


def test_forward_reference_is_consistent():
    n = 48
    P = NumpyProjector(n)
    mu = np.zeros((2, n, n), np.float32)
    mu[:, 10:30, 12:20] = 0.4
    ang = np.deg2rad(np.arange(0, 360, 7.2))
    p = forward_reference_projections(mu, ang, P)
    assert np.allclose(p, P.forward(mu, ang))
    shifted = forward_reference_projections(mu, ang, P, offset_deg=2.0)
    assert np.allclose(shifted, P.forward(mu, ang - np.deg2rad(2.0)))


def test_offset_estimation_recovers_known_shift():
    n = 64
    P = NumpyProjector(n)
    mu = np.zeros((3, n, n), np.float32)
    yy, xx = np.mgrid[:n, :n]
    mu[:, ((xx - 40) ** 2 + (yy - 22) ** 2) < 64] = 0.5
    mu[:, 30:50, 12:18] = 0.8
    true_offset = 0.7
    dyn_angles = np.deg2rad(np.arange(0, 180, 3.6))
    p_dyn = P.forward(mu, dyn_angles - np.deg2rad(true_offset))   # reference frame rotated
    est, curve = estimate_angular_offset(p_dyn, dyn_angles, lambda a: P.forward(mu, a),
                                         search_deg=2.0, step_deg=0.1)
    assert abs(est - true_offset) < 0.05
    assert np.argmin(curve["edge_rms"]) == np.argmin(np.abs(curve["offset_deg"] - true_offset))


def test_center_of_rotation_estimate():
    n = 101
    true_center = 53.4
    ang = np.array([0.0, np.pi])
    s = disc_sinogram(n, 12, 1.0, ang, center=true_center, offset=(9.0, 0.0))
    assert abs(estimate_center_of_rotation(s[0], s[1]) - true_center) < 0.1


def test_reference_volume_quantitative():
    from ritomo.reference import reference_volume
    n = 64
    P = NumpyProjector(n)
    ref = _ref_scan(2, 90)
    p = disc_sinogram(n, 20, 0.04, ref.angles)[:, None, :]
    t = np.exp(-p)
    for method in ("fbp", "sirt"):
        mu = reference_volume(t, ref, P, method=method, n_iterations=150)
        assert abs(mu[0, 28:36, 28:36].mean() - 0.04) < 0.0005
    assert np.isclose(angular_weights(ref.angles).sum(), np.pi)
