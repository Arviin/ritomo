"""End-to-end tests of the file-based pipeline and the command-line interface."""

import h5py
import numpy as np
import pytest

from ritomo.cli import main
from ritomo.config import TEMPLATE, config_from_dict, load_config
from ritomo.geometry import ContinuousScan
from ritomo.phantom import (
    DetectorModel,
    PhantomParameters,
    detector_counts,
    make_granular_phantom,
    simulate_open_beam,
    simulate_transmission,
)

N_DET, ROWS, PX, PER_ROT = 64, 4, 0.06, 40


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(5)
    scan = ContinuousScan.from_rotation(3 * PER_ROT + 80, frame_interval=1 / PER_ROT,
                                        rotation_period=1.0, exposure_time=1 / PER_ROT)
    ph = make_granular_phantom(PhantomParameters(height=ROWS * PX, container_outer_radius=1.7,
                                                 container_wall=0.1), t_start=3.2, t_end=4.8, seed=2)
    det = DetectorModel(N_DET, ROWS, PX, incident_counts=2000, dose_fluctuation=0.02, subpixels=1,
                        subframes=2)
    raw = detector_counts(simulate_transmission(ph, scan, det), det, rng)
    np.save(d / "proj.npy", raw)
    np.save(d / "flats.npy", simulate_open_beam(det, 20, rng))
    np.save(d / "darks.npy", simulate_open_beam(det, 10, rng, dark=True))
    return d


def _config(d, **over):
    data = {
        "input": {"projections": "proj.npy", "flats": "flats.npy", "darks": "darks.npy"},
        "acquisition": {"frame_interval": 1 / PER_ROT, "rotation_period": 1.0, "pixel_size": PX,
                        "length_unit": "cm"},
        "preprocessing": {"dose_roi": [0, ROWS, 0, 2]},
        "reference": {"mode": "measured", "frames": [0, 3 * PER_ROT]},
        "reconstruction": {"method": "fbp", "dynamic_frames": [3 * PER_ROT, -1], "chunk_rows": 3},
        "output": {"file": "out.h5", "overwrite": True},
    }
    for key, value in over.items():
        section, name = key.split("__")
        data[section][name] = value
    return config_from_dict(data, base_dir=d)


def test_pipeline_residual_fbp(dataset):
    from ritomo.pipeline import run_pipeline
    res = run_pipeline(_config(dataset))
    assert res.n_windows == 80 - 20 + 1
    assert res.max_angular_mismatch_deg < 1e-6
    with h5py.File(res.output_file) as f:
        mu, dmu, ref = f["mu"][()], f["delta_mu"][()], f["mu_ref"][()]
        assert mu.shape == (res.n_windows, ROWS, N_DET, N_DET)
        assert np.allclose(mu, dmu + ref[None], atol=1e-5)
        assert np.all(np.diff(f["time"][()]) > 0)
        assert "config_toml" in f.attrs
    # stationary attenuation recovered: reference mean inside the sample is positive and plausible
    assert 0.1 < ref[:, 20:44, 20:44].mean() < 1.0


def test_pipeline_options(dataset):
    from ritomo.pipeline import run_pipeline
    cfg = _config(dataset, reference__mode="forward", reconstruction__method="sirt",
                  reconstruction__sirt_iterations=5, output__save_every=20,
                  acquisition__center_of_rotation="auto", reference__angular_offset_deg="estimate",
                  reconstruction__backend="numpy", output__store_residual=False)
    res = run_pipeline(cfg)
    assert abs(res.center_of_rotation - (N_DET - 1) / 2) < 0.5
    assert abs(res.angular_offset_deg) < 0.5
    with h5py.File(res.output_file) as f:
        assert "delta_mu" not in f and f["mu"].shape[0] == 4
        assert np.nanmin(f["mu"][()]) >= -1e-6       # total attenuation >= 0 enforced


def test_pipeline_conventional_and_errors(dataset):
    from ritomo.pipeline import run_pipeline
    res = run_pipeline(_config(dataset, reference__mode="none", output__time_range=[3.4, 3.6],
                               input__rows=[1, 3]))
    with h5py.File(res.output_file) as f:
        assert "mu_ref" not in f and f["mu"].shape[1] == 2
        assert np.all((f["time"][()] >= 3.4) & (f["time"][()] <= 3.6))
    with pytest.raises(ValueError, match="Unknown key 'frams'"):
        config_from_dict({"reference": {"frams": [0, 1]}})
    with pytest.raises(ValueError, match="flats"):
        config_from_dict({"input": {"projections": "x.npy"},
                          "acquisition": {"frame_interval": 1.0, "rotation_period": 1.0},
                          "reference": {"mode": "none"}})
    with pytest.raises(ValueError, match="max_output_gb"):
        run_pipeline(_config(dataset, output__max_output_gb=1e-6))


def test_template_is_valid(tmp_path):
    path = tmp_path / "t.toml"
    assert main(["template", str(path)]) == 0
    assert path.read_text() == TEMPLATE
    cfg = load_config(path)
    assert cfg.reference.frames == [0, 500]


def test_cli_run_info_export(dataset, tmp_path, capsys):
    cfg = dataset / "cfg.toml"
    cfg.write_text(f"""
[input]
projections = "proj.npy"
flats = "flats.npy"
darks = "darks.npy"
[acquisition]
frame_interval = {1 / PER_ROT}
rotation_period = 1.0
[reference]
frames = [0, {3 * PER_ROT}]
[reconstruction]
method = "fbp"
dynamic_frames = [{3 * PER_ROT}, -1]
[output]
file = "cli.h5"
save_every = 30
overwrite = true
""")
    assert main(["run", str(cfg)]) == 0
    assert main(["info", str(dataset / "cli.h5")]) == 0
    assert main(["export", str(dataset / "cli.h5"), "--window", "1", "--out", str(tmp_path / "e")]) == 0
    assert len(list((tmp_path / "e").glob("*.tif"))) == 1
    assert main(["run", str(dataset / "missing.toml")]) == 2
    assert main(["check"]) == 0
    assert "Installation OK" in capsys.readouterr().out
