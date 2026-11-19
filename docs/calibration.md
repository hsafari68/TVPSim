# Fit a material to conversion measurements

[Example 01](../examples/01_calibrate.py) reads one conversion trace, solves the one-dimensional photopolymerization model, and adjusts the selected material parameters to match the measurements. The bundled workbook contains 32 ATR-FTIR observations from 0 to 124 s. Run the script from the extracted project root, or execute its `# %%` cells in order.

```console
python examples/01_calibrate.py
```

The example defaults to GPU forward simulations (`BACKEND = "gpu"`, `GPU_CONTEXT = "glfw"`, `GPU_KERNEL = "parallel"`). SciPy runs the optimizer on the CPU. For a CPU-only run, set `BACKEND = "cpu"` and install the `fast` extra with `python -m pip install ".[fast]"`. Numba compiles the CPU kernels on first use.

## Replace the measurement workbook

Set `DATA_FILE` to your own `.xlsx` file. The default is [Conversion_Data.xlsx](../src/tvpsim/resources/Conversion_Data.xlsx). Use a header row and one observation per row. The two default headers are `Time (s)` and `Conversion (%)`. You can use other column names, positions, time units and conversion units.

For example, a sheet named `Replicate mean` with fractional conversion and elapsed time in minutes might contain the following data.

| elapsed_min | conversion | conversion_sd |
|---:|---:|---:|
| 0.00 | 0.000 | 0.002 |
| 0.50 | 0.074 | 0.004 |
| 1.00 | 0.266 | 0.007 |

Point the first cell of the example to that sheet and its headers.

```python
DATA_FILE = Path("data/resin_B.xlsx")
SHEET_NAME = "Replicate mean"
TIME_COLUMN = "elapsed_min"
CONVERSION_COLUMN = "conversion"
SIGMA_COLUMN = "conversion_sd"
TIME_UNIT = "min"
CONVERSION_UNIT = "fraction"
OUTPUT_DIR = Path("outputs/resin_B_fit")
```

- Sheet and column positions are zero-based. For the first worksheet and its first two columns, use `SHEET_NAME = 0`, `TIME_COLUMN = 0` and `CONVERSION_COLUMN = 1`.
- Use `"s"` or `"min"` for time and `"percent"` or `"fraction"` for conversion. Choose the unit of the **stored number**. Excel may display 12.5% while storing 0.125. That cell uses `"fraction"`. A stored value of 12.5 uses `"percent"`.
- Supply at least two finite measurements with strictly increasing, nonnegative times. Times may be irregular. Empty rows are skipped. Partially filled or nonnumeric rows in the selected columns need correcting. The loader preserves small excursions outside the physical conversion range caused by measurement noise.
- Set `SIGMA_COLUMN = None` for equal weighting. To weight by experimental uncertainty, supply a positive standard deviation for each measurement, expressed in the same units as conversion. The fit then minimizes the sum of squared residuals divided by their respective variances. The displayed RMSE remains unweighted, in percentage points.

## Describe the experiment

Edit the `MATERIAL`, `EXPERIMENT` and `SOLVER` assignments before fitting your data. For the included example, light enters the top of a 0.5 mm slab at 460 nm and 10 mW/cm². The initial concentrations of reactive double bonds, camphorquinone and dissolved oxygen are 6107.9414, 6.7708062 and 1.02 mol/m³, respectively. The model uses a decadic extinction coefficient of 46 L/(mol·cm), reported for CQ near 470 nm, as an approximation at the 460 nm illumination wavelength. The bleaching yield is fixed at 0.07. The measurement is the mean conversion in the bottom 20 µm at the ATR crystal. Oxygen has zero flux at both surfaces. The upper surface is thermally insulated and the lower surface is held at 295 K.

| Input | Physical meaning |
|---|---|
| `thickness_m`, `atr_depth_m` | Slab thickness and uniform ATR sampling depth, both in metres |
| `observation` | `"atr_uniform"` averages over the bottom sampling layer. `"atr_exponential"` uses an exponentially decaying intensity with `atr_penetration_m` as the amplitude decay length. `"transmission"` averages over the slab. |
| `irradiance_mW_cm2`, `light` | Incident irradiance and its time-dependent multiplier. The default illuminates the full measurement interval. For a run illuminated from 5 to 65 s, use `LightProfile.constant(start_s=5.0, stop_s=65.0)`. Keep the workbook times relative to the start of the simulation. |
| `initial_temperature_K`, `thermal_bottom_value_K` | Initial resin temperature and temperature of the fixed lower boundary, in kelvin |
| `M0`, `PI0`, `Z0` | Initial concentrations of reactive C=C groups, photoinitiator and oxygen, in mol/m³ |
| `wavelength_nm`, `epsilon_M_cm` | Illumination wavelength in nm and decadic molar extinction coefficient at that wavelength in L/(mol·cm) |
| `FIT_CELLS`, `FIT_DT_S` | Number of slab cells and maximum timestep for initialization and the first joint fit. Defaults are 60 cells and 0.2 s. |
| `REFINED_CELLS`, `REFINED_DT_S` | Grid and maximum timestep for the final refit. Defaults are 150 cells and 0.1 s. |

## Select parameters, starting values and bounds

Each row in `FIT_PARAMETERS` frees one field of `MATERIAL`. Specify its name, lower bound and upper bound. Values and bounds use the physical units of that field. TVPSim optimizes positive parameters in log coordinates by default. Any material field omitted from the list retains its value in `MATERIAL`.

The six default fitted parameters are listed below. The reference estimates are rounded results for the included workbook with the 460 nm settings and final refined grid.

| Parameter | Physical meaning | Starting value | Bounds | Reference estimate |
|---|---|---:|---:|---:|
| `initiation_yield` | Effective radical-source coefficient | 0.8 | 0.02–1 | 0.84287 |
| `kp_ref` | Reference propagation coefficient, m³/(mol·s) | 4.019 | 0.05–5000 | 1.868 |
| `Ap` | Strength of propagation suppression as free volume decreases | 1.801 | 0.10–8 | 6.0684 |
| `fc_p` | Critical free-volume fraction for propagation | 0.05972 | 0.035–0.10 | 0.0561575 |
| `At` | Strength of termination suppression as free volume decreases | 10.94 | 0.15–40 | 16.0151 |
| `fc_t` | Critical free-volume fraction for termination | 0.06434 | 0.035–0.10 | 0.0555168 |

For a two-parameter fit, replace the entire list with the following. This narrows the propagation search and sets its starting guess to 2.0 m³/(mol·s).

```python
FIT_PARAMETERS = [
    FitParameter("initiation_yield", 0.10, 1.0),
    FitParameter("kp_ref", 0.5, 10.0, initial=2.0),
]
```

To include another parameter, add a row to the same list. For example, a bleaching yield with a physically admissible lower bound of zero needs linear coordinates.

```python
FIT_PARAMETERS.append(
    FitParameter("bleaching_yield", 0.0, 0.30, initial=0.07, transform="linear")
)
```

Remove that row to fix the bleaching yield again. To change a fixed value, edit `MATERIAL`, for example `MATERIAL = MATERIAL.updated(bleaching_yield=0.05)`. Set `initial=` for a fitted value when the value in `MATERIAL` lies outside your chosen bounds. Parameter names are case-sensitive. Specify at least one unique parameter and a finite lower bound below the upper bound. Positive parameters require positive physical values even with a linear transform. Initiation and bleaching yields stay within [0, 1].

All [Material fields](../src/tvpsim/parameters.py) may be selected. Other than the dimensionless yields and free-volume parameters, their units are grouped below.

| Fields | Units |
|---|---|
| `M0`, `PI0`, `Z0` | mol/m³ |
| `kp_ref`, `kt_ref`, `kz_ref` | m³/(mol·s) |
| `Ep`, `Et`, `Ez`, `reaction_enthalpy` | J/mol |
| `Rrd` | m³/mol |
| `T_ref`, `Tg_m`, `Tg_p` | K |
| `alpha_m`, `alpha_p` | K⁻¹ |
| `rho_m`, `rho_p` | kg/m³ |
| `D_oxygen` | m²/s |
| `rho_Cp`, `thermal_conductivity` | J/(m³·K), W/(m·K), respectively |
| `epsilon_M_cm`, `wavelength_nm` | L/(mol·cm), nm, respectively |

A single conversion trace may constrain several combinations of parameters equally well. In particular, source strength, dissolved oxygen and absolute radical-rate scales can compensate for one another. Use independent measurements for fixed inputs where available and choose bounds appropriate to the formulation.

## How the fit runs

Each stage starts from the preceding estimates. All stages use bounded trust-region reflective least squares with linear loss. The objective uses the residual between the measured and simulated ATR conversion at each included observation time.

| Stage | Data and parameters | Cells | Maximum step | Starts |
|---|---|---:|---:|---:|
| Early source estimate | Fit `initiation_yield` alone, using observations before the first measurement above 3% conversion. The bundled trace contributes seven observations. | 60 | 0.2 s | 1 |
| Growth initialization | Hold the source estimate fixed and fit the remaining selected parameters to the full trace. | 60 | 0.2 s | 1 |
| Joint fit | Fit all selected parameters together to all 32 observations. Start from the initialized values and three perturbed starting points. | 60 | 0.2 s | 4 |
| Refined joint fit | Refit all selected parameters to the same measurements, starting from the best joint-fit material. | 150 | 0.1 s | 1 |

The threshold is a fraction (`EARLY_CONVERSION_THRESHOLD = 0.03`). The first point above it is excluded from source initialization. If fewer than three early points qualify or `initiation_yield` is fixed, that stage is skipped. When only `initiation_yield` is selected, there are no growth parameters to initialize. The full-curve joint fit always uses every measurement.

To change the numerical resolution, edit `FIT_CELLS` and `FIT_DT_S` for the first three stages and `REFINED_CELLS` and `REFINED_DT_S` for the last stage. The local reaction solve uses a tolerance of `1e-8` and up to 60 iterations, with up to two step halvings on a failed solve. To start the joint fit directly from the declared parameter guesses, set `RUN_INITIALIZATION = False`. With `REFINE_FINAL_FIT = False`, the joint fit on the first grid becomes the reported fit.

Edit `OPTIMIZER` to change `n_starts`, `max_nfev`, `seed`, or `start_spread`. The defaults allow 300 objective evaluations per start with seed 2026 and a perturbation spread of 0.25 in the optimization coordinates. Numerical derivative calculations require additional forward solves. The relative finite-difference step is `1e-4`. The termination tolerances are `ftol = 1e-9`, `xtol = 1e-9` and `gtol = 1e-8`. GPU calibration batches finite-difference candidates. A start that stops at its evaluation budget may need a larger budget or a different initial guess.

## Read the results

The reference 460 nm fit gives an RMSE of approximately **0.2735 percentage points** and a maximum absolute residual of **0.7046 percentage points** on the included trace. The parameter table above gives the corresponding refined estimates. Optimizer and numerical-library differences can change the final digits. A fit to another workbook should be assessed against that workbook's own residuals.

| Output in `OUTPUT_DIR` | Contents |
|---|---|
| `calibration.json` | Final material, fitted parameters and bounds, experimental and numerical settings, measured and predicted conversion, fit metrics, optimization history, and a summary of the fitting stages. |
| `calibration.xlsx` | Optional workbook for the final fit. The sheets contain measurements and predictions at matching times, fitted and fixed parameters, fit statistics, and settings. Set `EXPORT_EXCEL = False` to skip it. |
| `calibration_fit.png`, `calibration_fit.svg` | Measured conversion and the model curve. The default raster export is 600 dpi. |

The line in the figure comes from another forward solve with the **final fitted material, grid and timestep**. Its sampling times include the original observations and a regular sequence at `PLOT_TIME_SPACING_S = 0.5` s. The 32 predictions at the measurement times determine the reported R² and RMSE. Changing the sampling interval changes only the plotted line.

Change `OUTPUT_DIR` for each dataset or parameter study to retain separate runs. Files with matching output names are replaced on a rerun. Adjust `FIGURE_FORMATS`, `FIGURE_DPI` and `CalibrationFigureStyle` to change the exports. Set `SHOW_FIGURE = False` to save the files without opening a window. Relative paths are resolved from the working directory.

## Use the fitted material in 3D

Examples 02 and 04 use the **refined 460 nm fit** for the supplied material and workbook by default. Example 02 exposes its fitted parameters in the resin cell. Example 04 loads the same values from the bundled material file. To apply a fit from a different experiment, set `CALIBRATION_FILE` in either script to the JSON written by Example 01.

```python
CALIBRATION_FILE = Path("outputs/calibration/calibration.json")
```

This loads the composition, optical coefficients (including wavelength) and kinetic parameters from the file. Set the 3D light input, boundary conditions and exposure for the intended experiment. The empirical conversion-to-RI relation is a separate wavelength-dependent input. [Continue to 3D simulation and visualization](volume.md).
