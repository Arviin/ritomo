# ritomo

**Reference-informed residual reconstruction for high-speed, count-limited, time-resolved tomography**

`ritomo` reconstructs continuously acquired parallel-beam tomography data (neutron or X-ray) in
overlapping angular windows. A higher-statistics *reference* state is reconstructed once from
quasi-stationary rotations; for every time window only the attenuation **change** relative to that
reference is reconstructed from *residual projections* and then added back. Conventional filtered
back projection (FBP) and SIRT of the complete attenuation are included for comparison, together
with tools for angular correspondence, quantitative assessment, and a fully synthetic validation.

The software accompanies the manuscript listed under [Citation](#citation). It implements and
integrates **established** reconstruction principles; it does not introduce a new mathematical
reconstruction method.

---

## Contents

1. [When to use it](#when-to-use-it)
2. [Scientific background](#scientific-background)
3. [Method](#method)
4. [Installation](#installation)
5. [Quick start](#quick-start)
6. [Reconstructing your own data](#reconstructing-your-own-data)
7. [Python interface](#python-interface)
8. [Synthetic demonstration and validation](#synthetic-demonstration-and-validation)
9. [Assumptions and practical considerations](#assumptions-and-practical-considerations)
10. [Repository layout and testing](#repository-layout-and-testing)
11. [Citation](#citation)
12. [References](#references)
13. [License](#license)

---

## When to use it

Use `ritomo` when

* the sample is rotated **continuously** and radiographs are recorded at a high frame rate, so that
  every 180° interval contains few, low-count projections;
* most of the sample (container, matrix, grains, …) is **stationary**, and only part of it
  changes (e.g. liquid redistribution, phase transformation, infiltration);
* the stationary state can be measured with better statistics, typically during several
  **quasi-stationary rotations** before (or after) the process of interest.

It provides the complete workflow: normalisation with open-beam and dark images, angles and time
stamps of a continuous rotation, sliding-window grouping, reference construction (measured or
forward-projected), residual reconstruction with FBP or SIRT, recovery of the complete attenuation,
comparison methods, metrics and figures. Large data sets are processed in blocks of detector rows,
and results are written to a single HDF5 file.

## Scientific background

In time-resolved (4D) tomography, the attenuation must stay approximately constant while one
tomogram is acquired. Shortening the acquisition reduces motion artefacts but leaves fewer
projections, each with fewer detected counts: the relative counting uncertainty scales as
*N*<sup>−1/2</sup>, and angular undersampling produces streaks. At flux-limited neutron (and
laboratory or fast synchrotron X-ray) instruments these effects quickly dominate. Continuous
rotation with overlapping 180° windows provides densely sampled reconstructed time series (e.g. a
0.5 s window updated every 10 ms), but each window remains strongly undersampled and noisy.

When most of the attenuation belongs to structures that do not change, it is wasteful to
reconstruct them again from every short window. Separating stationary and dynamic contributions,
and using prior knowledge of the stationary state, is an established strategy in dynamic CT, e.g.
prior-image-constrained reconstruction [1], iterative reconstruction with stationary/dynamic
region priors [2], dynamic tomography with a priori information [3], interlaced time-space
reconstruction [4], spatio-temporal reconstruction of dynamic processes [5,6], and sparse-view
dynamic neutron tomography [7]. `ritomo` implements one transparent variant of this idea:
reference-based subtraction in the projection domain followed by reconstruction of the residual.

## Method

### Model

Let $`p_k(u,v) = -\ln T_k(u,v)`$ be the attenuation projection $`k`$ (angle $`\theta_k`$,
time $`t_k`$). The attenuation field is written relative to a reference state:

```math
\mu(\mathbf{r},t) = \mu_\mathrm{ref}(\mathbf{r}) + \Delta\mu(\mathbf{r},t) \qquad (1)
```

With the linear ray-integral operator $`A_\theta`$:

```math
p_k \approx A_{\theta_k}\,\mu_\mathrm{ref} + A_{\theta_k}\,\Delta\mu(\cdot,t_k) + \epsilon_k \qquad (2a)
```

```math
p_{\mathrm{ref},k} \approx A_{\theta_k}\,\mu_\mathrm{ref} + \epsilon_{\mathrm{ref},k} \qquad (2b)
```

so the **residual projection**

```math
r_k = p_k - p_{\mathrm{ref},k} \approx A_{\theta_k}\,\Delta\mu(\cdot,t_k) + \epsilon_k - \epsilon_{\mathrm{ref},k} \qquad (3)
```

encodes the signed change (positive where attenuation increased). For a measured, angularly
corresponding reference transmission $`T_{0,k}`$, this is $`r_k = -\ln\left(T_k / T_{0,k}\right)`$.
$`\Delta\mu`$ is reconstructed from the residuals of each window and added to $`\mu_\mathrm{ref}`$.

### Workflow

```mermaid
flowchart LR
    subgraph Acquisition
        R[Radiographs<br/>continuous rotation]
        F[Open-beam / dark]
    end
    R --> N["Normalise<br/>T = (I-D)/(F-D)<br/>dose correction"]
    F --> N
    N --> S{Split frames}
    S -->|quasi-stationary rotations| REF["Average matched views<br/>in transmission<br/>→ p_ref,k"]
    REF --> MUREF["Reference volume μ_ref<br/>(FBP or SIRT)"]
    MUREF -. forward projection .-> PREF2["p_ref,k = A μ_ref<br/>(alternative)"]
    S -->|dynamic frames| PD["p_k = −ln T_k"]
    PD --> RES["Residual r_k = p_k − p_ref,k"]
    REF --> RES
    PREF2 -.-> RES
    RES --> W["Overlapping 180° windows<br/>(shift = 1 projection)"]
    W --> DM["Δμ(t): FBP or SIRT<br/>(bound μ_ref+Δμ ≥ 0)"]
    DM --> MU["μ(t) = μ_ref + Δμ(t)"]
    MUREF --> MU
    MU --> H5[(HDF5: μ_ref, Δμ, μ, times)]
```

### Building blocks

| Step | Implementation | Module |
|---|---|---|
| Normalisation | *T* = (*I* − *D*)/(*F* − *D*); optional per-frame incident-intensity correction from an open-beam region; optional bright-spot removal; clipping before the logarithm | `preprocessing` |
| Angles and times | ideal continuous rotation (frame interval, rotation period, start angle, direction) or measured per-frame angles/times; angle = exposure centre | `geometry` |
| Sliding windows | all frames within `angular_range_deg` (default 180°) of the first frame; shift of `window_step` frames; time = centre of the acquisition interval | `geometry` |
| Angular correspondence | reference views matched **modulo 360°** in every complete reference rotation (nearest view, or linear interpolation between bracketing views); optional known or estimated offset | `reference` |
| Measured reference | matched views of *R* rotations averaged **in transmission, then** log-transformed | `reference` |
| Forward-projected reference | μ<sub>ref</sub> projected at the dynamic angles | `reference` |
| Reconstruction | FBP (discrete ramp filter after Kak & Slaney [8], apodisation windows, edge padding); SIRT [9] with ASTRA-type row/column normalisation [10], box constraints and optional support mask | `algorithms` |
| Projectors | NumPy/SciPy Joseph projector [11] with exact transpose and interpolating FBP back projector; ASTRA Toolbox [10,12] on CPU or CUDA GPU, using the identical geometry convention | `projectors` |
| Sliding-window engine | independent reconstruction of each window; exact incremental FBP | `dynamic` |
| Assessment | RMSE, MAE, bias, PSNR, CNR, correlation, line profiles; angular-mismatch curves | `metrics`, `reference` |

### What is from the manuscript and what is added

| Described in the manuscript | Added in this implementation |
|---|---|
| Continuous rotation, overlapping 180° windows shifted by one projection, time = window centre | Configurable angular coverage and step; detection of missing frames; quadrature weights that compensate irregular angular sampling |
| Reference from several quasi-stationary rotations, angularly corresponding views combined before the log transform | Nearest or linear angular matching with mismatch reporting and an optional hard limit |
| Reference projections measured or obtained by forward projection | Both available in the pipeline (`reference.mode`); forward projection of a SIRT reference volume recommended for coarse angular sampling (see below) |
| Residual *r*<sub>k</sub> = *p*<sub>k</sub> − *p*<sub>ref,k</sub>, reconstruction of Δμ, μ = μ<sub>ref</sub> + Δμ | Choice of FBP or SIRT for Δμ, lower bound μ<sub>ref</sub> + Δμ ≥ 0, optional support mask |
| Angular-mismatch sensitivity (imposed shifts) | `mismatch_curve` and automatic offset estimation by edge-residual registration; centre-of-rotation estimation |
| Comparison with FBP and SIRT | Metrics module; synthetic phantom with analytic projections; count, iteration and mismatch studies |
| — | Incremental FBP for 1-frame window shifts (identical results, ~25× fewer back projections); row-chunked processing; HDF5 output with metadata |

The manuscript does not specify the algorithm used for the residual reconstruction; both FBP and
SIRT are therefore offered, and their different behaviour is documented below.

### Two remarks that matter in practice

**Noise.** FBP is linear: with a measured reference,
μ<sub>ref</sub> + FBP(*r*) contains the full noise of the dynamic projections plus the (smaller)
noise of the reference. Residual FBP therefore does **not** reduce noise compared with
conventional FBP, and if the reference rotations sample the same angles as the windows (as with
synchronised continuous rotation) it does not remove undersampling streaks either. The benefit of
the residual formulation appears when the reconstruction of Δμ is **regularised** (here by
early-stopped SIRT and the bound μ<sub>ref</sub> + Δμ ≥ 0): the change can be smoothed strongly while
the fine stationary structure comes from the reference. Residual FBP, being unbiased, remains
the most accurate choice for integrated quantities such as changes of liquid volume.

**Reference volume.** Forward projection of an FBP reference reconstructed from coarsely sampled
rotations is *not* consistent with the measured projections (undersampling streaks are aligned with
the acquisition angles). This biases forward-projected references and angular registration. Use
`reference.volume_method = "sirt"` for forward-projected references and angular-offset estimation
(the pipeline always uses SIRT for the latter).

## Installation

### With Pixi (recommended)

[Pixi](https://pixi.sh) installs Python and all dependencies from conda-forge into a project-local
environment that is fully specified by `pixi.lock`.

```bash
# 1. Install Pixi (once). Linux/macOS:
curl -fsSL https://pixi.sh/install.sh | sh
#    Windows (PowerShell):  powershell -ExecutionPolicy ByPass -c "irm -useb https://pixi.sh/install.ps1 | iex"

# 2. Get the code and install the environment
git clone https://github.com/<your-github-username>/ritomo.git
cd ritomo
pixi install

# 3. Verify
pixi run check
```

| Environment | Command | Contents |
|---|---|---|
| `default` | `pixi install` | Python 3.13, NumPy, SciPy, Matplotlib, tifffile, h5py, Astropy, ASTRA Toolbox (CPU), pytest, ruff |
| `notebook` | `pixi install -e notebook` | default + JupyterLab |
| `gpu` | `pixi install -e gpu` | ASTRA Toolbox CUDA build (Linux, Windows; NVIDIA driver for CUDA ≥ 12 required) |

Pixi tasks:

| Task | Purpose |
|---|---|
| `pixi run check` | report versions and back ends, numerical self-test |
| `pixi run demo` | full synthetic demonstration (≈ 4 min) → `results/demo/` |
| `pixi run demo-quick` | reduced demonstration (≈ 20 s) |
| `pixi run example-pipeline` | write synthetic image files and reconstruct them from a TOML file |
| `pixi run template my.toml` | annotated configuration template |
| `pixi run reconstruct my.toml` | run the reconstruction pipeline |
| `pixi run test` / `pixi run lint` | test suite / static checks |
| `pixi run -e notebook notebook` | open the introductory notebook |
| `pixi run -e gpu check` | verify the GPU environment |

### With pip

```bash
python -m pip install ".[fits]"        # NumPy back end, TIFF/HDF5/NumPy/FITS input
python -m pip install astra-toolbox     # optional ASTRA back end (wheels for Linux and Windows)
```

### Tested configurations

| Configuration | Status |
|---|---|
| Linux x86-64, `default` environment (Python 3.13), NumPy and ASTRA-CPU back ends | tests, quick and full demonstration, pipeline example and notebook executed |
| Linux x86-64, `gpu` environment installed on a machine **without** GPU | installation and CPU back ends verified; CUDA code path **not executed** |
| macOS (x86-64, arm64), Windows x86-64 | environments solved in `pixi.lock`; exercised by the GitHub Actions workflow, not run by the author |
| NVIDIA GPU (ASTRA CUDA) | implemented with the same geometry as the verified CPU path and a self-calibrated FBP scale; a GPU test runs automatically when a GPU is present |

## Quick start

```bash
pixi run demo-quick          # ~20 s: synthetic data, all methods, figures + metrics
pixi run example-pipeline    # files on disk -> TOML configuration -> HDF5 result
```

Results are written to `results/demo-quick/` and `examples/results/`.

## Reconstructing your own data

### 1. Organise the data

| Data | Shape | Formats |
|---|---|---|
| Radiographs, in acquisition order (reference rotations and dynamic part, or two separate sets) | `(frames, rows, columns)` | directory or glob of 2D TIFF/FITS/NPY files (natural sort order), multi-page TIFF, FITS cube, `.npy`, `.npz`, HDF5 dataset |
| Open-beam images | `(n, rows, columns)` | same |
| Dark-current images | `(n, rows, columns)` | same |
| Optional: measured angles (deg) and times (s) per frame | `(frames,)` | text/CSV, `.npy`, HDF5 |

The rotation axis must be parallel to the detector columns (vertical), so detector row *r*
reconstructs slice *r*. Data may also be supplied already normalised (`data_type = "transmission"`
or `"attenuation"`).

### 2. Write a configuration

```bash
pixi run template my_experiment.toml
```

The template is fully commented. The most important parameters:

| Key | Meaning |
|---|---|
| `acquisition.frame_interval` | time between frames (1/frame rate), s |
| `acquisition.rotation_period` | time per 360° revolution, s (angular step = 360° × frame_interval / rotation_period) |
| `acquisition.exposure_time` | exposure per frame; the angle swept during it (angular blur) is reported |
| `acquisition.angles_file`, `times_file` | measured per-frame angles/times (override the ideal rotation) |
| `acquisition.pixel_size`, `length_unit` | physical pixel size; attenuation is returned in 1/`length_unit` |
| `acquisition.center_of_rotation` | detector column of the rotation axis, `"auto"`, or empty (centre) |
| `preprocessing.dose_roi` | open-beam region `[r0, r1, c0, c1]` for incident-intensity correction |
| `reference.mode` | `"measured"`, `"forward"` or `"none"` (conventional reconstruction) |
| `reference.frames` | `[first, stop)` frames of the quasi-stationary reference rotations |
| `reference.matching` | `"nearest"` (synchronised acquisition) or `"linear"` |
| `reference.angular_offset_deg` | known offset of the reference angles, or `"estimate"` |
| `reference.volume_method` | reconstruction of μ<sub>ref</sub>: `"fbp"` or `"sirt"` |
| `reconstruction.method` | `"sirt"` or `"fbp"` for the windows |
| `reconstruction.dynamic_frames` | `[first, stop)` frames that form windows (`-1` = end) |
| `reconstruction.angular_range_deg`, `window_step` | window coverage (180°) and shift in frames (temporal sampling) |
| `reconstruction.sirt_iterations`, `sirt_lower_bound` | SIRT iterations (regularisation by early stopping); bound (`"auto"`: μ ≥ 0, μ<sub>ref</sub> + Δμ ≥ 0) |
| `reconstruction.backend` | `"numpy"`, `"astra"`, `"astra-cpu"`, `"astra-gpu"`, `"auto"` |
| `reconstruction.chunk_rows` | detector rows processed together (memory control) |
| `output.save_every`, `time_range` | which windows to store; the expected output size is checked against `max_output_gb` |

Paths are relative to the configuration file. Unknown keys are rejected with a suggestion, and
inconsistent settings produce explicit error messages.

### 3. Run

```bash
pixi run reconstruct my_experiment.toml     # or: ritomo run my_experiment.toml [-o out.h5] [--overwrite]
```

### 4. Results

The HDF5 output contains

| Dataset | Shape | Content |
|---|---|---|
| `mu` | `(windows, rows, n, n)` | μ = μ<sub>ref</sub> + Δμ (or the conventional reconstruction) |
| `delta_mu` | `(windows, rows, n, n)` | Δμ (residual mode) |
| `mu_ref` | `(rows, n, n)` | reference volume |
| `time`, `window_start`, `window_stop` | `(windows,)` | window centre time (s) and frame range |
| `angles_deg` | `(frames,)` | angles used |
| attributes | | units, centre of rotation, angular offset and largest mismatch, software version, full configuration |

```bash
ritomo info results/reconstruction.h5
ritomo export results/reconstruction.h5 --dataset mu --window 10 --out export/   # TIFF stacks
```

**Interpretation.** A window integrates all changes during its acquisition (e.g. 0.5 s); the
window shift (e.g. 10 ms) is the temporal *sampling*, and consecutive volumes are strongly
correlated. Δμ is signed: negative where material left, positive where it arrived. Segmentation
and connectivity results depend on the noise level, the regularisation (SIRT iterations) and the
threshold, which should be reported.

## Python interface

```python
import ritomo as rt

scan = rt.ContinuousScan.from_rotation(n_frames, frame_interval=0.01, rotation_period=1.0)
trans = rt.normalize(raw, flat, dark)                                   # (frames, rows, cols)
projector = rt.make_projector("numpy", n_det, pixel_size=0.01)          # or "astra-gpu"

ref = slice(0, 500)
mu_ref = rt.reference_volume(trans[ref], scan.subset(ref), projector, method="sirt")
dyn = slice(500, None)
p_ref, match = rt.measured_reference_projections(trans[ref], scan.subset(ref), scan.angles[dyn])
residual = rt.residual_projections(rt.attenuation(trans[dyn]), p_ref)

windows = rt.sliding_windows(scan, first=500)
for w, delta_mu in rt.reconstruct_windows(residual, scan, windows, projector, method="sirt",
                                          sirt_settings=rt.SIRTSettings(50, lower=-mu_ref),
                                          frame_offset=500):
    mu = rt.recover_attenuation(mu_ref, delta_mu)
```

A runnable version is `examples/scripting_api.py`; `notebooks/introduction.ipynb` explains each
step with figures.

## Synthetic demonstration and validation

`pixi run demo` simulates a cylinder (Ø 3 cm) packed with spherical grains of two sizes and
liquid bodies, rotating at 1 rev/s and recorded at 100 frames/s with 10 ms exposures (3.6° per
frame, 50 projections per 180° window). Five quasi-stationary rotations are followed by 3 s in
which liquid bodies shrink, grow, move, and split. Projections are computed **analytically** with
sub-pixel and sub-exposure integration (so the reconstruction projector is not used to generate the
data), and carry Poisson noise (200 open-beam counts per pixel and frame by default), dark
offset, read noise and 1 % incident-intensity fluctuations. The reference volume is reconstructed
by SIRT from the averaged reference rotations. The ground truth for each window is the phantom
**averaged over that window**. All numbers below are produced by `pixi run demo` (seed 7) and are
reproducible.

![Sliding windows](docs/figures/fig_windows.png)

**Reconstructions** (one slice, t = 1.5 s, 200 counts/pixel; SIRT with 50 iterations):

![Comparison](docs/figures/fig_comparison.png)
![Change](docs/figures/fig_change.png)

**Projection and reconstruction domains** of the residual workflow:

![Decomposition](docs/figures/fig_decomposition.png)

**Errors at t = 1.5 s** (cm<sup>−1</sup>; "evolving" = voxels touched by moving liquid, "stationary" = the rest of the sample):

| Method | RMSE whole | RMSE stationary | RMSE evolving | CNR grains | CNR liquid |
|---|---:|---:|---:|---:|---:|
| FBP | 0.418 | 0.418 | 0.424 | 1.42 | 3.43 |
| SIRT | 0.141 | 0.139 | 0.201 | 4.72 | 7.85 |
| Residual FBP | 0.446 | 0.446 | 0.456 | 1.31 | 3.15 |
| Residual SIRT | 0.121 | 0.116 | 0.240 | 5.10 | 5.20 |
| Residual SIRT (forward-projected reference) | 0.117 | 0.112 | 0.245 | 5.31 | 5.16 |
| Reference only (no update) | 0.140 | 0.087 | 0.684 | 7.98 | 2.23 |

**Counting statistics** (RMSE whole sample, same window):

| Method | 50 counts | 200 counts | 1000 counts | 5000 counts |
|---|---:|---:|---:|---:|
| FBP | 0.895 | 0.416 | 0.195 | 0.107 |
| SIRT | 0.212 | 0.141 | 0.115 | 0.109 |
| Residual FBP | 0.953 | 0.444 | 0.205 | 0.110 |
| Residual SIRT | 0.210 | 0.121 | 0.082 | 0.073 |
| Residual SIRT (fwd. ref.) | 0.204 | 0.116 | 0.080 | 0.071 |

![Counts](docs/figures/fig_counts.png)
![Iterations](docs/figures/fig_iterations.png)
![Time series](docs/figures/fig_time_series.png)
![Mismatch](docs/figures/fig_mismatch.png)

**What the demonstration shows**

* Residual SIRT gives the lowest overall and stationary-region error at moderate to high counts
  (−14 % RMSE at 200 counts, −29 % at 1000 counts relative to SIRT), because the stationary
  structure is taken from the reference. At very low counts (50) the gain vanishes.
* In the **evolving** region the picture is mixed: residual SIRT is better early in the process
  (0.160 vs 0.231 cm<sup>−1</sup> at t = 0.9 s), worse once the changes are large
  (0.240 vs 0.201 at t = 1.5 s). The iteration study explains why: the stationary error of
  residual SIRT is lowest after few iterations, while large changes need many; no single iteration
  number is optimal for both. Region-specific regularisation (e.g. `support_mask`) addresses this
  trade-off.
* Residual and conventional FBP have practically the same noise (see [Method](#two-remarks-that-matter-in-practice));
  residual FBP tracks **integrated** changes (liquid volume) most accurately, while early-stopped
  SIRT underestimates large changes by ≈ 10–20 %.
* The angular-mismatch study reproduces the expected behaviour: residuals at structural edges grow
  roughly quadratically with the offset (+4 % at 1°, +32 % at 3°), and offsets below half an
  angular step have little effect.
* CNR depends strongly on smoothing; it is reported for completeness but RMSE against the ground
  truth is the more reliable figure of merit here.

These conclusions hold for this phantom and these parameters; the demonstration is meant to show
*how* to evaluate the methods, not to claim a universal ranking. Change `examples/demo_settings.toml`
(e.g. counts, rotation speed, number of reference rotations) and rerun with
`ritomo demo --config examples/demo_settings.toml`.

## Assumptions and practical considerations

**Validity conditions**

1. **Parallel-beam geometry** with the rotation axis parallel to the detector columns (neutron
   imaging, synchrotron X-ray imaging). Cone-beam (laboratory X-ray CT) geometry is not supported.
2. **Linear attenuation model** (Beer–Lambert). Beam hardening (polychromatic X-rays) and
   neutron scattering, energy dependence and detector non-linearity are not corrected; they affect
   reference and dynamic projections similarly and partially cancel in the residual, but not
   exactly. Apply suitable corrections beforehand if they matter.
3. **Stationary reference structure.** Container and matrix must not move, deform or change
   attenuation between the reference and the dynamic acquisition. Any such change appears as
   spurious Δμ. Check Δμ in regions known to be stationary.
4. **Identical acquisition conditions** for reference and dynamic data (geometry, detector, exposure,
   rotation speed). Changes of the incident intensity are handled by `dose_roi`.
5. **Angular correspondence.** Reference views are matched modulo 360°. Verify the reported
   mismatch; use `angular_offset_deg = "estimate"` or measured angles if the rotation is not
   synchronised with the detector.
6. **Temporal stationarity within a window.** Changes during a window are averaged; the window
   duration, not the window shift, sets the temporal resolution.

**Not modelled.** Angular integration during an exposure (blur growing with radius, ≈ *r*·Δθ),
scintillator afterglow (matched-angle subtraction can suppress common-mode afterglow of stationary
structures but does not deconvolve it), detector point-spread function. These limit the effective
spatial and temporal resolution.

**Neutron and X-ray use.** Nothing in the code is specific to the radiation type; the conditions
above decide applicability.

**Performance and memory.** Per-angle system-matrix blocks are cached (budget 1 GiB, adjustable),
so overlapping windows reuse them; FBP of consecutive windows is updated incrementally. Memory
scales with `chunk_rows` × dynamic frames × detector width. For large detectors and many SIRT
iterations use the ASTRA GPU back end. On a 2-core cloud machine the full demonstration (16 slices
of 176², ≈ 300 SIRT reconstructions of 50 iterations) takes ≈ 4 min with the NumPy back end.

## Repository layout and testing

```
ritomo/
├── pyproject.toml          package metadata, Pixi environments and tasks, tool configuration
├── pixi.lock               exact, cross-platform environment specification
├── src/ritomo/
│   ├── geometry.py         continuous-rotation scans, sliding windows, quadrature weights
│   ├── preprocessing.py    open-beam/dark normalisation, dose correction, log transform
│   ├── projectors.py       NumPy (Joseph) and ASTRA (CPU/GPU) projectors
│   ├── algorithms.py       FBP and SIRT
│   ├── reference.py        angular matching, measured/forward references, residuals, registration
│   ├── dynamic.py          sliding-window reconstruction (incremental FBP)
│   ├── pipeline.py         row-chunked, configuration-driven workflow -> HDF5
│   ├── config.py           TOML configuration and template
│   ├── io.py               TIFF, FITS, HDF5, NumPy readers/writers
│   ├── metrics.py          RMSE, CNR, profiles, ...
│   ├── phantom.py          analytic dynamic phantom and acquisition simulator
│   ├── visualization.py    figures
│   ├── demo.py             synthetic demonstration
│   └── cli.py              command-line interface
├── examples/               configuration and scripts
├── notebooks/              introductory notebook
├── tests/                  automated tests (pytest)
└── docs/figures/           figures shown in this README
```

The test suite (`pixi run test`) verifies, among others: the projection geometry (point projection,
centre-of-rotation shift, analytic disc projections, agreement with ASTRA to < 10<sup>−3</sup>);
the adjoint identity ⟨*Ax*, *y*⟩ = ⟨*x*, *A*<sup>T</sup>*y*⟩; quantitative FBP and SIRT recovery of a
known attenuation for all filters; quadrature weights for uniform, redundant and irregular angles;
window construction and missing-frame detection; angular matching across rotations, interpolation
and wrap-around; averaging before the logarithm; residual signs and attenuation recovery
(μ<sub>ref</sub> + Δμ); recovery of an imposed angular offset and of the centre of rotation; equality
of incremental and direct FBP; I/O round trips; the full pipeline and CLI. GitHub Actions runs the
tests, the quick demonstration, the pipeline example and the notebook on Linux, macOS and Windows
with the locked Pixi environment, plus a plain `pip` installation.

## Citation

If you use `ritomo`, please cite the software (see `CITATION.cff`; GitHub shows a "Cite this
repository" button) and the associated manuscript:

> F. Mirzaei [complete author list to be added], "Sub-Second Neutron Tomography? Pushing the
> Temporal Limits of Neutron Tomography at Paul Scherrer Institute (PSI)", manuscript in
> preparation (2026).

Please also cite the methods and software you rely on, in particular the ASTRA Toolbox [10,12] when
using the ASTRA back end.

## References

1. G.-H. Chen, J. Tang, S. Leng, "Prior image constrained compressed sensing (PICCS): a method to accurately reconstruct dynamic CT images from highly undersampled projection data sets," *Med. Phys.* **35**, 660–663 (2008).
2. G. Van Eyndhoven, K. J. Batenburg, D. Kazantsev, *et al.*, "An iterative CT reconstruction algorithm for fast fluid flow imaging," *IEEE Trans. Image Process.* **24**, 4446–4458 (2015).
3. G. R. Myers, A. M. Kingston, T. K. Varslot, *et al.*, "Dynamic tomography with a priori information," *Appl. Opt.* **50**, 3685–3690 (2011).
4. K. A. Mohan, S. V. Venkatakrishnan, J. W. Gibbs, *et al.*, "TIMBIR: A method for time-space reconstruction from interlaced views," *IEEE Trans. Comput. Imaging* **1**, 96–111 (2015).
5. A. Kaestner, B. Münch, P. Trtik, L. G. Butler, "Spatiotemporal computed tomography of dynamic processes," *Opt. Eng.* **50**, 123201 (2011).
6. D. Kazantsev, W. M. Thompson, W. R. B. Lionheart, *et al.*, "4D-CT reconstruction with unified spatial-temporal patch-based regularization," *Inverse Probl. Imaging* **9**, 447–467 (2015).
7. H. Wang, A. Kaestner, Y. Zou, *et al.*, "Sparse-view reconstruction of dynamic processes by neutron tomography," *Phys. Procedia* **88**, 290–298 (2017).
8. A. C. Kak, M. Slaney, *Principles of Computerized Tomographic Imaging* (IEEE Press, 1988; SIAM, 2001).
9. P. Gilbert, "Iterative methods for the three-dimensional reconstruction of an object from projections," *J. Theor. Biol.* **36**, 105–117 (1972).
10. W. van Aarle, W. J. Palenstijn, J. De Beenhouwer, *et al.*, "The ASTRA Toolbox: A platform for advanced algorithm development in electron tomography," *Ultramicroscopy* **157**, 35–47 (2015).
11. P. M. Joseph, "An improved algorithm for reprojecting rays through pixel images," *IEEE Trans. Med. Imaging* **1**, 192–196 (1982).
12. W. van Aarle, W. J. Palenstijn, J. Cant, *et al.*, "Fast and flexible X-ray tomography using the ASTRA toolbox," *Opt. Express* **24**, 25129–25147 (2016).

Software: NumPy (Harris *et al.*, *Nature* **585**, 357–362, 2020), SciPy (Virtanen *et al.*,
*Nat. Methods* **17**, 261–272, 2020), Matplotlib (Hunter, *Comput. Sci. Eng.* **9**, 90–95, 2007),
h5py, tifffile, Astropy (Astropy Collaboration, *ApJ* **935**, 167, 2022), Pixi.

## License

`ritomo` is released under the BSD 3-Clause License (see `LICENSE`). The optional ASTRA Toolbox is
a separate package distributed under the GNU General Public License v3; it is not included in this
repository and is installed only as an optional dependency. All other dependencies are distributed
under permissive licenses.

Author and maintainer: Arvin Fazel Mirzaei (<fazel.mirzaei@psi.ch>).
