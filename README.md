# TVPSim: A GPU-Accelerated Photopolymerization Simulator for Tomographic Volumetric Printing

TVPSim models photopolymerization during tomographic volumetric printing. It fits a one-dimensional resin model to measured ATR-FTIR double-bond conversion, then uses time-resolved light fields to simulate oxygen inhibition, heat transport, and conversion in a three-dimensional resin volume. The same resin kinetics are available on CPU and OpenGL compute backends.

## Example results

<img src="docs/figures/calibration_fit.png" width="560" alt="Measured and fitted double-bond conversion over time, rising to about 38%.">

**Resin calibration.** Open circles show the ATR-FTIR measurements. The line shows the fitted model for the 460 nm exposure (RMSE 0.273 percentage points).

![Eight lattice cross-sections per row, showing monomer concentration, temperature and oxygen concentration over time.](docs/figures/simulation_output.png)

**Lattice simulation.** The rows show monomer concentration, temperature and oxygen concentration from top to bottom. The columns span 81.8 to 100 s. Illumination ends at 96 s, so the final columns show how the resin evolves in the dark.

## Installation

From the repository root (the directory containing `pyproject.toml`), create a virtual environment with Python 3.10 or newer.

```sh
python -m venv .venv
```

Activate it with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on Linux or macOS. Install the package with desktop GPU support and accelerated CPU solvers.

```sh
python -m pip install -e ".[fast,gpu]"
python -c "import tvpsim; print(tvpsim.__version__)"
```

For CPU-only use, install `python -m pip install -e ".[fast]"` and set `BACKEND = 'cpu'` in the calibration and 3D simulation scripts (examples 01, 02 and 04). The base installation (`python -m pip install -e .`) also runs on CPU. Numba, supplied by the `fast` extra, accelerates iterative fits and volume runs. The first accelerated CPU run compiles the numerical kernels.

The GPU backend requires an OpenGL 4.3 or newer compute driver with double-precision support. The desktop examples use GLFW. On headless Linux with a suitable EGL driver, set `GPU_CONTEXT = 'egl'` in the simulation script. Use the CPU backend on macOS.

## Run the examples

Run each script from the project root so that relative output paths resolve to the same location. The `# %%` cells can also be run in order in a Python editor with an interactive console.

| Example | Input | Output |
| --- | --- | --- |
| [01 · Calibrate the resin](examples/01_calibrate.py) | The [included conversion workbook](src/tvpsim/resources/Conversion_Data.xlsx) or your own measurements | Refined material fit, conversion figures, optional Excel report |
| [02 · Simulate selected fields](examples/02_selected_species.py) | A TomoPrint light bundle, resin parameters, and save times | Selected fields under `outputs/lattice_selected_8`, plus optional RI |
| [03 · Visualize saved fields](examples/03_visualize_fields.py) | The result directory from example 02 | Horizontal slice sequences at selected times, conversion traces, and optional figure exports |
| [04 · Export sparse conversion for TomoPrint](examples/04_sparse_conversion.py) | A TomoPrint light bundle, resin parameters, and a time interval | Spatially registered conversion and RI keyframes, timestamps, and metadata for optical replay |

```sh
python examples/01_calibrate.py
```

Example 01 fits the included ATR-FTIR trace at 460 nm using staged initialization, a four-start joint fit and a final refit on a finer grid. Its default backend is GPU.

In examples 02 and 04, replace `path/to/lattice_orthographic_8rot` in `DOSE_BUNDLE_DIR` with your TomoPrint export folder. It should contain `metadata.json` and the light-field arrays. Both examples use the refined 460 nm calibration by default. Example 02 also exposes the conversion-to-refractive-index (RI) coefficients, field colormaps, display limits, titles and figure layout. To replot a saved run, open its result directory in example 03.

## User guides

- [Calibration](docs/calibration.md) covers workbook layout, measurement units, experimental conditions, selection of fitted and fixed parameters, bounds, starting values, and Excel export.
- [3D simulation and visualization](docs/volume.md) covers field selection, exposure, boundary conditions, save times, and plot controls.
- [Sparse conversion for TomoPrint](docs/sparse-conversion.md) describes keyframe spacing, the conversion–RI relation, and the files the optical workflow reads.
- [Model and numerics](docs/model.md) defines the state variables, reaction and transport terms, time stepping, and grid conventions.

## Citation

Safari, Hossein (2026). TVPSim: A GPU-Accelerated Photopolymerization Simulator for Tomographic Volumetric Printing. Technical University of Denmark. Software. <https://doi.org/10.11583/DTU.35060635.v1>

```bibtex
@software{TVPSim,
  author    = {Safari, Hossein},
  title     = {{TVPSim: A GPU-Accelerated Photopolymerization Simulator for Tomographic Volumetric Printing}},
  year      = {2026},
  version   = {5.0.4},
  publisher = {Technical University of Denmark},
  doi       = {10.11583/DTU.35060635.v1},
  url       = {https://doi.org/10.11583/DTU.35060635.v1}
}
```

## License

TVPSim is available for non-commercial use, including research and education. Commercial use requires prior written permission from the Technical University of Denmark. The [TVPSim Non-Commercial License 1.0](LICENSE) gives the full terms for use, modification, and redistribution.
