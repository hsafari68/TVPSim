"""Fit material parameters to an ATR-FTIR conversion trace."""
# %% Measurements and output
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from tvpsim import (
    Experiment, FitParameter, LightProfile, Material, OptimizerConfig, SolverConfig,
    bundled_data_path, load_ftir, simulate, staged_calibration,
)
from tvpsim.calibration_figure import (
    CalibrationFigureStyle, plot_calibration_figure, save_calibration_figure,
)
from tvpsim.console import print_fit_summary
from tvpsim.report import export_excel

DATA_FILE = bundled_data_path()       # Or Path("data/my_conversion.xlsx")
SHEET_NAME = "Sheet1"                 # Sheet name or zero-based position
TIME_COLUMN = "Time (s)"              # Header or zero-based column position
CONVERSION_COLUMN = "Conversion (%)"
SIGMA_COLUMN = None                   # Optional standard deviation of conversion
TIME_UNIT = "s"                       # "s" or "min"
CONVERSION_UNIT = "percent"           # "percent" or "fraction"

OUTPUT_DIR = Path("outputs/calibration")
EXPORT_EXCEL = True
FIGURE_FORMATS = ("png", "svg")
FIGURE_DPI = 600
SHOW_FIGURE = True
PLOT_TIME_SPACING_S = 0.5

# %% Material, experimental conditions and numerical settings
# Material parameters and their units are listed in docs/calibration.md.
MATERIAL = Material(
    M0=6107.9414, PI0=6.7708062, Z0=1.02,
    wavelength_nm=460.0, epsilon_M_cm=46.0, bleaching_yield=0.07,
    kt_ref=406.3, kz_ref=4.0e5,
    initiation_yield=0.8, kp_ref=4.019,
    Ap=1.801, fc_p=0.05972, At=10.94, fc_t=0.06434,
    Rrd=0.004, Ep=0.0, Et=0.0, Ez=0.0, T_ref=295.0,
    alpha_m=5.0e-4, alpha_p=7.5e-5, Tg_m=213.0, Tg_p=261.0,
    rho_m=1125.4434088, rho_p=1210.0, D_oxygen=3.34e-11, Az=0.037628,
    rho_Cp=1.91325379494e6, thermal_conductivity=0.2, reaction_enthalpy=57800.0,
)

BACKEND = "gpu"                  # "gpu" or "cpu"
GPU_CONTEXT = "glfw"             # Use "egl" for a headless Linux GPU
GPU_KERNEL = "parallel"          # Parallel cyclic reduction across slab cells
FIT_CELLS = 60
FIT_DT_S = 0.2

EXPERIMENT = Experiment(
    thickness_m=0.5e-3,
    n_cells=FIT_CELLS,
    irradiance_mW_cm2=10.0,
    light=LightProfile.constant(start_s=0.0),
    optics="dynamic",
    observation="atr_uniform",
    atr_depth_m=20e-6,
    initial_temperature_K=295.0,
    thermal="transient",
    thermal_top="no_flux", thermal_bottom="fixed", thermal_bottom_value_K=295.0,
    oxygen_top="no_flux", oxygen_bottom="no_flux",
    oxygen_top_value=MATERIAL.Z0, oxygen_bottom_value=MATERIAL.Z0,
)
SOLVER = SolverConfig(
    backend=BACKEND, gpu_context=GPU_CONTEXT, gpu_kernel=GPU_KERNEL,
    gpu_steps_per_dispatch=128, dt_max_s=FIT_DT_S, reaction_tolerance=1e-8,
    reaction_max_iterations=60, retry_halvings=2,
)

# %% Fitted parameters and bounds
# Each row gives the material field name and lower and upper bounds in physical units.
# Add or remove rows here. Omitted fields are held at their MATERIAL values.
FIT_PARAMETERS = [
    FitParameter("initiation_yield", 0.02, 1.0),
    FitParameter("kp_ref", 0.05, 5000.0),
    FitParameter("Ap", 0.10, 8.0),
    FitParameter("fc_p", 0.035, 0.10),
    FitParameter("At", 0.15, 40.0),
    FitParameter("fc_t", 0.035, 0.10),
]
OPTIMIZER = OptimizerConfig(
    method="least_squares", least_squares_method="trf", loss="linear",
    n_starts=4, max_nfev=300, seed=2026, start_spread=0.25,
    finite_difference_step=1e-4, ftol=1e-9, xtol=1e-9, gtol=1e-8,
    batch_gpu_jacobian=True, fuse_gpu_objective_jacobian=True,
)

RUN_INITIALIZATION = True
EARLY_CONVERSION_THRESHOLD = 0.03   # Fraction, for the initiation-yield starting estimate
REFINE_FINAL_FIT = True
REFINED_CELLS = 150
REFINED_DT_S = 0.1

# %% Read the measurements and fit the selected parameters
data = load_ftir(
    DATA_FILE, sheet_name=SHEET_NAME, time_column=TIME_COLUMN,
    conversion_column=CONVERSION_COLUMN, sigma_column=SIGMA_COLUMN,
    time_unit=TIME_UNIT, conversion_unit=CONVERSION_UNIT,
)
fit, stages = staged_calibration(
    data, experiment=EXPERIMENT, material=MATERIAL, parameters=FIT_PARAMETERS,
    solver=SOLVER, optimizer=OPTIMIZER, initialize=RUN_INITIALIZATION,
    early_conversion_threshold=EARLY_CONVERSION_THRESHOLD,
    refined_cells=REFINED_CELLS if REFINE_FINAL_FIT else None,
    refined_dt_s=REFINED_DT_S if REFINE_FINAL_FIT else None,
)
fit.save(OUTPUT_DIR / "calibration.json")
if EXPORT_EXCEL:
    export_excel(OUTPUT_DIR / "calibration.xlsx", fit)

print_fit_summary(fit)

# %% Draw and export the conversion curve
# Draw a smooth model line by solving at additional times. Compute the fit
# statistics from the predictions at the original measurement times.
if not np.isfinite(PLOT_TIME_SPACING_S) or PLOT_TIME_SPACING_S <= 0:
    raise ValueError("PLOT_TIME_SPACING_S must be finite and positive")
curve_times = np.unique(np.r_[data.times_s, np.arange(0.0, data.times_s[-1], PLOT_TIME_SPACING_S)])
curve = simulate(fit.material, curve_times, fit.cases[0].experiment, fit.solver)
figure = plot_calibration_figure(
    data, fit.simulations[0], curve=curve,
    style=CalibrationFigureStyle(font_family="Times New Roman"),
)
save_calibration_figure(
    figure, OUTPUT_DIR / "calibration_fit", formats=FIGURE_FORMATS,
    dpi=FIGURE_DPI, save_plot_data=False, overwrite=True,
)
print(f"Wrote calibration outputs to {OUTPUT_DIR.resolve()}")
if SHOW_FIGURE:
    plt.show()
