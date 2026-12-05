"""ritomo: reference-informed residual reconstruction for time-resolved tomography.

The package reconstructs continuously acquired, count-limited parallel-beam
tomography data (neutron or X-ray) in overlapping angular windows. A
higher-statistics reference state is reconstructed once; for every window
only the attenuation *change* relative to that reference is reconstructed
from residual projections and added back.

Main entry points
-----------------
* :func:`ritomo.pipeline.run_pipeline` / ``ritomo run config.toml`` --
  complete file-based workflow driven by a TOML configuration.
* Building blocks for scripting: :mod:`ritomo.geometry`,
  :mod:`ritomo.preprocessing`, :mod:`ritomo.projectors`,
  :mod:`ritomo.algorithms`, :mod:`ritomo.reference`, :mod:`ritomo.dynamic`,
  :mod:`ritomo.metrics`, :mod:`ritomo.phantom`.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("ritomo")
except PackageNotFoundError:  # pragma: no cover - running from a source tree
    __version__ = "0.0.0+unknown"

from .algorithms import fbp, sirt  # noqa: E402
from .config import Config, load_config  # noqa: E402
from .dynamic import FBPSettings, SIRTSettings, reconstruct_windows  # noqa: E402
from .geometry import ContinuousScan, Window, angular_weights, sliding_windows  # noqa: E402
from .io import load_stack, open_stack, save_stack  # noqa: E402
from .preprocessing import attenuation, average_frames, normalize  # noqa: E402
from .projectors import make_projector  # noqa: E402
from .reference import (  # noqa: E402
    forward_reference_projections,
    measured_reference_projections,
    recover_attenuation,
    reference_volume,
    residual_projections,
)

__all__ = [
    "__version__",
    "ContinuousScan",
    "Window",
    "sliding_windows",
    "angular_weights",
    "normalize",
    "attenuation",
    "average_frames",
    "make_projector",
    "fbp",
    "sirt",
    "reference_volume",
    "measured_reference_projections",
    "forward_reference_projections",
    "residual_projections",
    "recover_attenuation",
    "reconstruct_windows",
    "FBPSettings",
    "SIRTSettings",
    "Config",
    "load_config",
    "open_stack",
    "load_stack",
    "save_stack",
]
