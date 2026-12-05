"""Reading and writing image stacks.

Supported inputs
----------------
* a single 3D file: multi-page TIFF, FITS cube, ``.npy``, ``.npz`` (with
  ``dataset`` = array name) or HDF5 (with ``dataset`` = path inside the file);
* a series of 2D images given as a directory, a glob pattern
  (``"proj/img_*.tif"``) or an explicit list of files (TIFF, FITS or NPY).
  Files are sorted in natural order (``img_2`` before ``img_10``).

Stacks are opened lazily (:func:`open_stack`) so that only the requested
frames and detector rows are read, which keeps memory use bounded for large
data sets. All data are returned as ``float32`` arrays of shape
``(frames, rows, columns)``.
"""

from __future__ import annotations

import glob
import os
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np

__all__ = ["ImageStack", "open_stack", "load_stack", "save_stack", "read_angles"]

_IMAGE_SUFFIXES = (".tif", ".tiff", ".fits", ".fit", ".fts", ".npy")
_FITS_SUFFIXES = (".fits", ".fit", ".fts")
_H5_SUFFIXES = (".h5", ".hdf5", ".hdf", ".nxs")


def _natural_key(path: str) -> list:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", os.path.basename(path))]


def _read_fits(path: str, memmap: bool = True) -> np.ndarray:
    try:
        from astropy.io import fits
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError("Reading FITS files requires 'astropy' (pip install astropy).") from exc
    with fits.open(path, memmap=memmap) as hdul:
        for hdu in hdul:
            if hdu.data is not None:
                return np.asarray(hdu.data)
    raise ValueError(f"No image data found in FITS file '{path}'.")


def _read_image(path: str) -> np.ndarray:
    suffix = Path(path).suffix.lower()
    if suffix in (".tif", ".tiff"):
        import tifffile

        return tifffile.imread(path)
    if suffix in _FITS_SUFFIXES:
        return _read_fits(path, memmap=False)
    if suffix == ".npy":
        return np.load(path)
    raise ValueError(f"Unsupported image file type '{suffix}' ({path}).")


class ImageStack:
    """Lazy, read-only view of a ``(frames, rows, columns)`` image stack."""

    def __init__(self, shape: tuple[int, int, int], reader, description: str) -> None:
        self.shape = tuple(int(s) for s in shape)
        self._reader = reader
        self.description = description

    def __len__(self) -> int:
        return self.shape[0]

    def __repr__(self) -> str:
        return f"ImageStack(shape={self.shape}, source={self.description})"

    def read(self, frames: Sequence[int] | slice | None = None,
             rows: slice | None = None) -> np.ndarray:
        """Read selected frames and detector rows as ``float32``."""
        if frames is None:
            idx = np.arange(self.shape[0])
        elif isinstance(frames, slice):
            idx = np.arange(self.shape[0])[frames]
        else:
            idx = np.asarray(frames, dtype=np.int64).ravel()
        if idx.size and (idx.min() < 0 or idx.max() >= self.shape[0]):
            raise IndexError(f"Frame index out of range for a stack of {self.shape[0]} frames.")
        rows = slice(None) if rows is None else rows
        return np.asarray(self._reader(idx, rows), dtype=np.float32)


def _from_array(arr, description: str) -> ImageStack:
    if arr.ndim == 2:
        arr = arr[None]
    if arr.ndim != 3:
        raise ValueError(f"Expected a 2D image or a 3D stack, got shape {arr.shape} ({description}).")

    def reader(idx, rows):
        if idx.size == 0:
            return np.empty((0,) + arr[0, rows, :].shape)
        return np.stack([arr[i, rows, :] for i in idx])

    return ImageStack(arr.shape, reader, description)


def open_stack(source: str | os.PathLike | Sequence[str], dataset: str | None = None) -> ImageStack:
    """Open an image stack lazily.

    Parameters
    ----------
    source:
        File, directory, glob pattern, or list of 2D image files.
    dataset:
        Dataset path for HDF5 files or array name for ``.npz`` files. For HDF5
        files containing exactly one 3D dataset it may be omitted.
    """
    if isinstance(source, np.ndarray):
        return _from_array(source, "array")
    if isinstance(source, (list, tuple)):
        files = [str(f) for f in source]
        return _from_files(files, "file list")
    src = str(source)
    if os.path.isdir(src):
        files = [f for f in glob.glob(os.path.join(src, "*")) if Path(f).suffix.lower() in _IMAGE_SUFFIXES]
        if not files:
            raise FileNotFoundError(f"No TIFF/FITS/NPY images found in directory '{src}'.")
        return _from_files(sorted(files, key=_natural_key), src)
    if any(ch in src for ch in "*?["):
        files = sorted(glob.glob(src), key=_natural_key)
        if not files:
            raise FileNotFoundError(f"No files match the pattern '{src}'.")
        return _from_files(files, src)
    if not os.path.isfile(src):
        raise FileNotFoundError(f"Input '{src}' does not exist.")
    suffix = Path(src).suffix.lower()
    if suffix in _H5_SUFFIXES:
        return _from_hdf5(src, dataset)
    if suffix == ".npy":
        return _from_array(np.load(src, mmap_mode="r"), src)
    if suffix == ".npz":
        with np.load(src) as npz:
            keys = list(npz.keys())
            key = dataset or (keys[0] if len(keys) == 1 else None)
            if key is None:
                raise ValueError(f"'{src}' contains several arrays {keys}; set 'dataset'.")
            return _from_array(npz[key], f"{src}[{key}]")
    if suffix in (".tif", ".tiff"):
        import tifffile

        try:
            arr = tifffile.memmap(src, mode="r")
        except Exception:
            arr = tifffile.imread(src)
        return _from_array(arr, src)
    if suffix in _FITS_SUFFIXES:
        return _from_array(_read_fits(src), src)
    raise ValueError(f"Unsupported file type '{suffix}' for '{src}'.")


def _from_files(files: list[str], description: str) -> ImageStack:
    first = _read_image(files[0])
    if first.ndim != 2:
        raise ValueError(f"Image series must consist of 2D images; '{files[0]}' has shape {first.shape}.")
    shape = (len(files),) + first.shape

    def reader(idx, rows):
        out = np.empty((idx.size,) + first[rows, :].shape, dtype=np.float32)
        for n, i in enumerate(idx):
            img = _read_image(files[i])
            if img.shape != first.shape:
                raise ValueError(f"Image '{files[i]}' has shape {img.shape}, expected {first.shape}.")
            out[n] = img[rows, :]
        return out

    return ImageStack(shape, reader, f"{description} ({len(files)} files)")


def _from_hdf5(path: str, dataset: str | None) -> ImageStack:
    import h5py

    with h5py.File(path, "r") as f:
        if dataset is None:
            found: list[str] = []
            f.visititems(lambda name, obj: found.append(name)
                         if isinstance(obj, h5py.Dataset) and obj.ndim == 3 else None)
            if len(found) != 1:
                raise ValueError(f"Specify 'dataset' for '{path}'; 3D datasets found: {found or 'none'}.")
            dataset = found[0]
        if dataset not in f:
            raise KeyError(f"Dataset '{dataset}' not found in '{path}'.")
        shape = f[dataset].shape
        if len(shape) == 2:
            shape = (1,) + shape
        elif len(shape) != 3:
            raise ValueError(f"Dataset '{dataset}' must be 2D or 3D, has shape {shape}.")

    def reader(idx, rows):
        with h5py.File(path, "r") as f:
            ds = f[dataset]
            if ds.ndim == 2:
                return np.stack([ds[rows, :] for _ in idx])
            if idx.size == 0:
                return np.empty((0,) + ds[0, rows, :].shape)
            order = np.argsort(idx)
            uniq, inv = np.unique(idx[order], return_inverse=True)
            if uniq.size == uniq[-1] - uniq[0] + 1:
                data = ds[int(uniq[0]):int(uniq[-1]) + 1, rows, :]
            else:
                data = ds[uniq, rows, :]
            out = np.empty((idx.size,) + data.shape[1:], dtype=data.dtype)
            out[order] = data[inv]
            return out

    return ImageStack(shape, reader, f"{path}:{dataset}")


def load_stack(source, dataset: str | None = None, frames=None, rows: slice | None = None) -> np.ndarray:
    """Read (a part of) an image stack into memory as ``float32``."""
    return open_stack(source, dataset).read(frames, rows)


def read_angles(path: str | os.PathLike, column: int = 0) -> np.ndarray:
    """Read a 1D array of values (e.g. angles in degrees) from a text/CSV, NPY or HDF5 file.

    For HDF5 use ``"file.h5"`` with a single 1D dataset.
    """
    path = str(path)
    suffix = Path(path).suffix.lower()
    if suffix == ".npy":
        return np.asarray(np.load(path), dtype=np.float64).ravel()
    if suffix in _H5_SUFFIXES:
        import h5py

        with h5py.File(path, "r") as f:
            found: list[str] = []
            f.visititems(lambda name, obj: found.append(name)
                         if isinstance(obj, h5py.Dataset) and obj.ndim == 1 else None)
            if len(found) != 1:
                raise ValueError(f"'{path}' must contain exactly one 1D dataset, found {found}.")
            return np.asarray(f[found[0]][()], dtype=np.float64)
    delimiter = "," if suffix == ".csv" else None
    data = np.loadtxt(path, delimiter=delimiter, ndmin=2, comments="#")
    return data[:, column].astype(np.float64)


def save_stack(path: str | os.PathLike, array: np.ndarray, *, dataset: str = "data",
               dtype=np.float32) -> None:
    """Write a 3D array as multi-page TIFF, ``.npy``, HDF5 or a directory of TIFFs.

    The format is chosen from the suffix; a path without suffix is created as a
    directory of numbered 2D TIFF files (``slice_00000.tif`` ...).
    """
    path = str(path)
    array = np.asarray(array, dtype=dtype)
    suffix = Path(path).suffix.lower()
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    if suffix in (".tif", ".tiff"):
        import tifffile

        tifffile.imwrite(path, array, photometric="minisblack")
    elif suffix == ".npy":
        np.save(path, array)
    elif suffix in _H5_SUFFIXES:
        import h5py

        with h5py.File(path, "a") as f:
            if dataset in f:
                del f[dataset]
            f.create_dataset(dataset, data=array, compression="gzip", compression_opts=4)
    elif suffix in _FITS_SUFFIXES:
        from astropy.io import fits

        fits.writeto(path, array, overwrite=True)
    elif suffix == "":
        import tifffile

        os.makedirs(path, exist_ok=True)
        for i, img in enumerate(array):
            tifffile.imwrite(os.path.join(path, f"slice_{i:05d}.tif"), img)
    else:
        raise ValueError(f"Unsupported output format '{suffix}'.")
