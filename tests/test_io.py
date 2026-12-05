import numpy as np
import pytest
import tifffile

from ritomo.io import load_stack, open_stack, read_angles, save_stack


@pytest.fixture
def stack(rng):
    return rng.random((5, 6, 7)).astype(np.float32)


@pytest.mark.parametrize("suffix", [".tif", ".npy", ".h5", ".fits"])
def test_roundtrip(tmp_path, stack, suffix):
    if suffix == ".fits":
        pytest.importorskip("astropy")
    path = tmp_path / f"data{suffix}"
    save_stack(path, stack)
    st = open_stack(path)
    assert st.shape == stack.shape
    assert np.allclose(st.read(), stack)
    assert np.allclose(st.read([3, 1], slice(2, 4)), stack[[3, 1], 2:4])


def test_file_series_natural_order(tmp_path, stack):
    d = tmp_path / "series"
    d.mkdir()
    for i in range(5):
        tifffile.imwrite(d / f"img_{i * 5}.tif", stack[i])   # img_0, img_5, img_10 ...
    for src in (d, str(d / "img_*.tif")):
        assert np.allclose(load_stack(src), stack)
    assert np.allclose(load_stack(d, frames=[4], rows=slice(0, 2)), stack[[4], 0:2])


def test_hdf5_dataset_selection(tmp_path, stack):
    import h5py
    path = tmp_path / "multi.h5"
    with h5py.File(path, "w") as f:
        f["a"] = stack
        f["b/c"] = stack * 2
    with pytest.raises(ValueError, match="dataset"):
        open_stack(path)
    assert np.allclose(load_stack(path, "b/c", frames=[4, 0, 2]), stack[[4, 0, 2]] * 2)


def test_errors_and_angles(tmp_path):
    with pytest.raises(FileNotFoundError):
        open_stack(tmp_path / "missing.tif")
    (tmp_path / "angles.txt").write_text("# deg\n0\n3.6\n7.2\n")
    assert np.allclose(read_angles(tmp_path / "angles.txt"), [0, 3.6, 7.2])
    np.save(tmp_path / "a.npy", np.arange(3.0))
    assert np.allclose(read_angles(tmp_path / "a.npy"), [0, 1, 2])
