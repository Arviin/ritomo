"""TOML configuration of the reconstruction pipeline.

A configuration file has the sections ``[input]``, ``[acquisition]``,
``[preprocessing]``, ``[reference]``, ``[reconstruction]`` and ``[output]``.
Every key is optional except ``input.projections`` and, for raw data,
``input.flats``. Unknown keys are rejected to catch spelling mistakes.

Run ``ritomo template my_config.toml`` to obtain a fully annotated template.
Relative paths are resolved with respect to the directory of the
configuration file.
"""

from __future__ import annotations

import dataclasses
import difflib
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["Config", "load_config", "config_from_dict", "write_template", "TEMPLATE"]


@dataclass
class InputConfig:
    projections: str = ""
    projections_dataset: str = ""
    flats: str = ""
    flats_dataset: str = ""
    darks: str = ""
    darks_dataset: str = ""
    reference_projections: str = ""
    reference_projections_dataset: str = ""
    data_type: str = "raw"            # raw | transmission | attenuation
    rows: list[int] = field(default_factory=list)


@dataclass
class AcquisitionConfig:
    frame_interval: float = 0.0
    rotation_period: float = 0.0
    exposure_time: float = 0.0
    start_angle_deg: float = 0.0
    direction: int = 1
    angles_file: str = ""
    times_file: str = ""
    reference_angles_file: str = ""
    pixel_size: float = 1.0
    length_unit: str = "pixel"
    center_of_rotation: float | str = ""


@dataclass
class PreprocessingConfig:
    flat_average: str = "mean"
    dark_average: str = "mean"
    dose_roi: list[int] = field(default_factory=list)
    outlier_threshold: float = 0.0
    min_transmission: float = 1e-3


@dataclass
class ReferenceConfig:
    mode: str = "measured"            # measured | forward | none
    frames: list[int] = field(default_factory=list)
    matching: str = "nearest"         # nearest | linear
    angular_offset_deg: float | str = 0.0
    offset_search_deg: float = 3.0
    max_mismatch_deg: float = 0.0     # 0 = no check
    volume_method: str = "fbp"        # fbp | sirt
    volume_iterations: int = 200


@dataclass
class ReconstructionConfig:
    method: str = "sirt"              # fbp | sirt
    dynamic_frames: list[int] = field(default_factory=list)
    angular_range_deg: float = 180.0
    window_step: int = 1
    backend: str = "numpy"            # numpy | astra | astra-cpu | astra-gpu | auto
    volume_size: int = 0
    filter: str = "ram-lak"
    padding: str = "edge"
    sirt_iterations: int = 50
    sirt_lower_bound: float | str = "auto"
    support_mask: str = ""
    chunk_rows: int = 16
    threads: int = 0


@dataclass
class OutputConfig:
    file: str = "results/reconstruction.h5"
    save_every: int = 1
    time_range: list[float] = field(default_factory=list)
    store_total: bool = True
    store_residual: bool = True
    overwrite: bool = False
    max_output_gb: float = 20.0


@dataclass
class Config:
    input: InputConfig = field(default_factory=InputConfig)
    acquisition: AcquisitionConfig = field(default_factory=AcquisitionConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    reference: ReferenceConfig = field(default_factory=ReferenceConfig)
    reconstruction: ReconstructionConfig = field(default_factory=ReconstructionConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    base_dir: Path = field(default_factory=Path.cwd)
    source_text: str = ""

    def resolve(self, path: str) -> str:
        """Resolve a (possibly relative) path against the configuration directory."""
        if not path:
            return path
        p = Path(path).expanduser()
        return str(p if p.is_absolute() else self.base_dir / p)

    def validate(self) -> None:
        """Check consistency; raises ``ValueError`` with an explanation."""
        errors: list[str] = []
        i, a, pre, ref, rec, out = (self.input, self.acquisition, self.preprocessing,
                                    self.reference, self.reconstruction, self.output)
        if not i.projections:
            errors.append("input.projections is required.")
        if i.data_type not in ("raw", "transmission", "attenuation"):
            errors.append("input.data_type must be 'raw', 'transmission' or 'attenuation'.")
        if i.data_type == "raw" and not i.flats:
            errors.append("input.flats (open-beam images) are required for raw data.")
        if i.rows and (len(i.rows) != 2 or i.rows[0] >= i.rows[1]):
            errors.append("input.rows must be [first, stop) with first < stop.")
        if not a.angles_file and (a.frame_interval <= 0 or a.rotation_period <= 0):
            errors.append("Set acquisition.frame_interval and acquisition.rotation_period (> 0), "
                          "or provide acquisition.angles_file.")
        if a.direction not in (1, -1):
            errors.append("acquisition.direction must be 1 or -1.")
        if a.pixel_size <= 0:
            errors.append("acquisition.pixel_size must be positive.")
        if isinstance(a.center_of_rotation, str) and a.center_of_rotation not in ("", "auto"):
            errors.append("acquisition.center_of_rotation must be a number, 'auto' or empty.")
        if pre.flat_average not in ("mean", "median") or pre.dark_average not in ("mean", "median"):
            errors.append("preprocessing.flat_average/dark_average must be 'mean' or 'median'.")
        if pre.dose_roi and len(pre.dose_roi) != 4:
            errors.append("preprocessing.dose_roi must be [row_start, row_stop, col_start, col_stop].")
        if not 0 < pre.min_transmission < 1:
            errors.append("preprocessing.min_transmission must be in (0, 1).")
        if ref.mode not in ("measured", "forward", "none"):
            errors.append("reference.mode must be 'measured', 'forward' or 'none'.")
        if ref.mode != "none" and not ref.frames and not i.reference_projections:
            errors.append("reference.frames ([first, stop)) or input.reference_projections is "
                          "required unless reference.mode = 'none'.")
        if ref.frames and len(ref.frames) != 2:
            errors.append("reference.frames must be [first, stop).")
        if ref.matching not in ("nearest", "linear"):
            errors.append("reference.matching must be 'nearest' or 'linear'.")
        if isinstance(ref.angular_offset_deg, str) and ref.angular_offset_deg != "estimate":
            errors.append("reference.angular_offset_deg must be a number or 'estimate'.")
        if ref.volume_method not in ("fbp", "sirt"):
            errors.append("reference.volume_method must be 'fbp' or 'sirt'.")
        if rec.method not in ("fbp", "sirt"):
            errors.append("reconstruction.method must be 'fbp' or 'sirt'.")
        if rec.dynamic_frames and len(rec.dynamic_frames) != 2:
            errors.append("reconstruction.dynamic_frames must be [first, stop).")
        if rec.window_step < 1 or rec.chunk_rows < 1 or rec.sirt_iterations < 0:
            errors.append("window_step and chunk_rows must be >= 1, sirt_iterations >= 0.")
        if rec.angular_range_deg <= 0:
            errors.append("reconstruction.angular_range_deg must be positive.")
        if isinstance(rec.sirt_lower_bound, str) and rec.sirt_lower_bound not in ("auto", "none"):
            errors.append("reconstruction.sirt_lower_bound must be a number, 'auto' or 'none'.")
        if out.save_every < 1:
            errors.append("output.save_every must be >= 1.")
        if out.time_range and len(out.time_range) != 2:
            errors.append("output.time_range must be [t_start, t_stop] in seconds.")
        if errors:
            raise ValueError("Invalid configuration:\n  - " + "\n  - ".join(errors))


_SECTIONS = {
    "input": InputConfig,
    "acquisition": AcquisitionConfig,
    "preprocessing": PreprocessingConfig,
    "reference": ReferenceConfig,
    "reconstruction": ReconstructionConfig,
    "output": OutputConfig,
}


def _coerce(name: str, value: Any, default: Any) -> Any:
    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise TypeError(f"'{name}' must be true or false.")
        return value
    if isinstance(default, int) and not isinstance(default, bool):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"'{name}' must be an integer.")
        return value
    if isinstance(default, float):
        if isinstance(value, str):
            return value  # options that also accept a keyword ('auto', 'estimate'), checked later
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"'{name}' must be a number.")
        return float(value)
    if isinstance(default, str):
        if isinstance(value, (int, float)) and not isinstance(value, bool) and name.endswith(
                ("center_of_rotation", "angular_offset_deg", "sirt_lower_bound")):
            return float(value)
        if not isinstance(value, str):
            raise TypeError(f"'{name}' must be a string.")
        return value
    if isinstance(default, list):
        if not isinstance(value, list):
            raise TypeError(f"'{name}' must be a list.")
        return value
    return value


def config_from_dict(data: dict[str, Any], base_dir: str | Path | None = None,
                     source_text: str = "") -> Config:
    """Build and validate a :class:`Config` from a (TOML-like) nested dictionary."""
    cfg = Config(base_dir=Path(base_dir) if base_dir else Path.cwd(), source_text=source_text)
    for section, values in data.items():
        if section not in _SECTIONS:
            hint = difflib.get_close_matches(section, list(_SECTIONS), n=1)
            suggestion = f"; did you mean [{hint[0]}]?" if hint else "."
            raise ValueError(f"Unknown section [{section}]{suggestion}")
        if not isinstance(values, dict):
            raise ValueError(f"[{section}] must be a table of key = value pairs.")
        obj = getattr(cfg, section)
        names = {f.name for f in dataclasses.fields(obj)}
        for key, value in values.items():
            if key not in names:
                hint = difflib.get_close_matches(key, sorted(names), n=1)
                raise ValueError(f"Unknown key '{key}' in [{section}]"
                                 + (f"; did you mean '{hint[0]}'?" if hint else "."))
            setattr(obj, key, _coerce(f"{section}.{key}", value, getattr(obj, key)))
    cfg.validate()
    return cfg


def load_config(path: str | Path) -> Config:
    """Read and validate a TOML configuration file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file '{path}' not found.")
    text = path.read_text(encoding="utf-8")
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"Could not parse '{path}': {exc}") from exc
    return config_from_dict(data, base_dir=path.resolve().parent, source_text=text)


TEMPLATE = '''\
# =============================================================================
#  ritomo reconstruction configuration
#
#  Paths are relative to this file. Angles in degrees, times in seconds.
#  Remove or leave empty any optional entry you do not need.
#  Run:  ritomo run this_file.toml      (or: pixi run reconstruct this_file.toml)
# =============================================================================

[input]
# All radiographs in acquisition order (reference rotations and dynamic part).
# A directory, glob pattern (*.tif, *.fits), multi-page TIFF, .npy, .npz or HDF5.
projections = "data/projections/*.tif"
projections_dataset = ""        # dataset path for HDF5/.npz input, e.g. "/entry/data"
flats = "data/open_beam/*.tif"  # open-beam images (same exposure time)
flats_dataset = ""
darks = "data/dark/*.tif"       # dark-current images (optional but recommended)
darks_dataset = ""
# Optional separate acquisition of the quasi-stationary reference state. If
# empty, the reference frames are taken from `projections` (see [reference]).
reference_projections = ""
reference_projections_dataset = ""
# "raw" (counts; needs flats), "transmission" (already normalised) or
# "attenuation" (already -ln T).
data_type = "raw"
# Detector rows to reconstruct, [first, stop). Empty = all rows.
rows = []

[acquisition]
frame_interval = 0.01           # time between frame starts (1 / frame rate), s
rotation_period = 1.0           # time for one 360 degree revolution, s
exposure_time = 0.01            # exposure per frame, s (informative: angular blur)
start_angle_deg = 0.0           # angle at the centre of the first exposure
direction = 1                   # +1 increasing angles, -1 decreasing
# Measured per-frame angles in degrees (text/CSV, .npy, HDF5) override the ideal
# rotation defined above; optional per-frame times likewise.
angles_file = ""
times_file = ""
reference_angles_file = ""      # angles of `reference_projections`, if separate
pixel_size = 0.01               # physical pixel size; attenuation is in 1/unit
length_unit = "cm"              # label used in the output metadata
# Detector column of the rotation axis: a number, "auto" (estimated from
# opposing reference views) or empty (detector centre).
center_of_rotation = ""

[preprocessing]
flat_average = "mean"           # "mean" or "median"
dark_average = "mean"
# Open-beam region [row_start, row_stop, col_start, col_stop] for correcting
# incident-intensity fluctuations; must never be covered by the sample.
dose_roi = []
outlier_threshold = 0.0         # > 0 enables bright-spot removal (robust sigmas)
min_transmission = 0.001        # clipping before the logarithm

[reference]
# "measured": average angularly corresponding radiographs of the reference
#             rotations (in transmission), then subtract (manuscript workflow).
# "forward":  reconstruct the reference volume and forward project it at the
#             dynamic angles.
# "none":     conventional reconstruction of the complete attenuation.
mode = "measured"
frames = [0, 500]               # [first, stop) frames of the quasi-stationary state
matching = "nearest"            # "nearest" (synchronised) or "linear" (interpolate)
angular_offset_deg = 0.0        # number, or "estimate" (registration of edges)
offset_search_deg = 3.0         # search range for "estimate"
max_mismatch_deg = 0.0          # > 0: abort if the angular mismatch exceeds this
volume_method = "fbp"           # reconstruction of mu_ref: "fbp" or "sirt"
volume_iterations = 200         # SIRT iterations for the reference volume

[reconstruction]
method = "sirt"                 # "sirt" or "fbp" for the windows
dynamic_frames = [500, -1]      # [first, stop) frames forming windows; -1 = end
angular_range_deg = 180.0       # angular coverage of a window
window_step = 1                 # window shift in frames (temporal sampling)
backend = "numpy"               # "numpy", "astra", "astra-cpu", "astra-gpu", "auto"
volume_size = 0                 # slice width in pixels; 0 = detector width
filter = "ram-lak"              # FBP filter: ram-lak, shepp-logan, cosine, hamming, hann
padding = "edge"                # FBP padding: "edge" or "zero"
sirt_iterations = 50
# Lower bound for SIRT: "auto" (mu >= 0 for conventional, mu_ref + delta_mu >= 0
# for residual reconstruction), "none", or a number.
sirt_lower_bound = "auto"
support_mask = ""               # optional boolean .npy mask (n x n, or rows x n x n)
chunk_rows = 16                 # detector rows processed together (memory)
threads = 0                     # 0 = automatic

[output]
file = "results/reconstruction.h5"
save_every = 1                  # store every k-th window
time_range = []                 # [t_start, t_stop] in s; empty = all windows
store_total = true              # store mu = mu_ref + delta_mu
store_residual = true           # store delta_mu
overwrite = false
max_output_gb = 20.0            # refuse to write larger outputs
'''


def write_template(path: str | Path, overwrite: bool = False) -> Path:
    """Write the annotated configuration template to ``path``."""
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"'{path}' exists; choose another name or use --overwrite.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(TEMPLATE, encoding="utf-8")
    return path
