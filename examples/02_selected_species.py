"""Simulate photopolymerization under a TomoPrint illumination sequence."""

# %% Input and output
from pathlib import Path

import matplotlib.pyplot as plt

from tvpsim import Material
from tvpsim.volume import (
    Boundaries3D, FaceBoundary, FigureStyle, Output3DConfig, RefractiveIndexModel,
    Solver3DConfig, calibrated_material, derive_refractive_index, estimate_3d_storage,
    load_tomoprint_bundle, plot_conversion_trace, plot_slice_history, save_figure,
    save_slice_frames, simulate_3d,
)

DOSE_BUNDLE_DIR = Path('path/to/lattice_orthographic_8rot')  # Set this to your TomoPrint export.
OUTPUT_DIR = Path('outputs/lattice_selected_8')
OVERWRITE_OUTPUT = False  # True replaces the entire existing run directory.
CALIBRATION_FILE = None  # e.g. Path('outputs/calibration/calibration.json')

# %% Resin and initial state
# The inline material uses the 460 nm ATR-FTIR fit. Set CALIBRATION_FILE to load a different material.
material = Material(
    # Initial concentrations (mol/m³); M0 counts reactive C=C bonds.
    M0=6107.9414,
    PI0=6.7708062,
    Z0=1.02,

    # Photochemistry
    wavelength_nm=460.0,                   # nm
    epsilon_M_cm=46.0,                     # L/(mol cm), CQ molar extinction
    initiation_yield=0.8428695444438568,   # fitted effective source coefficient
    bleaching_yield=0.07,                  # CQ disappearance coefficient

    # Reference rates before free-volume correction
    kp_ref=1.8680008647959538,             # m^3/(mol s), fitted
    kt_ref=406.3,                          # m^3/(mol s)
    kz_ref=4.0e5,                          # m^3/(mol s)
    Ep=0.0,                                # J/mol
    Et=0.0,                                # J/mol
    Ez=0.0,                                # J/mol
    T_ref=295.0,                           # K, kinetic reference, distinct from initial T

    # Conversion/free-volume dependence
    Ap=6.068400235569452,                  # dimensionless, fitted
    At=16.01512886082064,                  # dimensionless, fitted
    fc_p=0.0561575224654677,               # dimensionless, fitted
    fc_t=0.05551676798452639,              # dimensionless, fitted
    Rrd=0.004,                             # m^3/mol, reaction-diffusion termination term
    alpha_m=5.0e-4,                        # 1/K
    alpha_p=7.5e-5,                        # 1/K
    Tg_m=213.0,                            # K
    Tg_p=261.0,                            # K
    rho_m=1125.4434088,                    # kg/m^3
    rho_p=1210.0,                          # kg/m^3

    # Oxygen transport
    D_oxygen=3.34e-11,                     # m^2/s, initial-resin diffusivity
    Az=0.037628,                           # dimensionless free-volume sensitivity

    # Heat generation and transport
    rho_Cp=1913253.79494,                  # J/(m^3 K), volumetric heat capacity
    thermal_conductivity=0.2,              # W/(m K)
    reaction_enthalpy=57800.0,             # J/mol of consumed C=C
).validate()
if CALIBRATION_FILE is not None:
    material = calibrated_material(CALIBRATION_FILE)

INITIAL_RADICAL_CONCENTRATION = 0.0     # mol/m^3
INITIAL_TEMPERATURE_K = 295.0           # K
THERMAL_MODEL = 'transient'             # 'transient', 'isothermal', 'adiabatic'

# %% Boundary conditions
# Unspecified domain faces and resin-mask interfaces default to zero flux.
boundaries = Boundaries3D()
# For heat transfer to a bath at the resin-mask interface, for example:
# boundaries = Boundaries3D(temperature={'wall': FaceBoundary('robin', 295.0, 20.0)})

# %% Conversion-to-refractive-index relation
# n(X) = A*X**2 + B*X + C, with X the double-bond conversion fraction (0.10 = 10%).
# The 460 nm projection uses the 470 nm coefficient set as an approximation.
# Replace A, B and C with coefficients measured at your chosen wavelength when available.
RI_A = -0.0177
RI_B = 0.0221
RI_C = 1.5377
RI_WAVELENGTH_NM = 460.0
ri_model = RefractiveIndexModel(a=RI_A, b=RI_B, c=RI_C, wavelength_nm=RI_WAVELENGTH_NM)

# %% Exposure, snapshots and solver
DELIVERED_LIGHT_SCALE = 0.52
LIGHT_STOP_S = 96.0
SAVE_TIMES_S = (74., 76., 78., 81., 81.8, 85., 87.8, 90.8, 93.1, 96., 97., 98., 100.)
SAVE_FIELDS = ('M', 'conversion', 'PI', 'Z', 'R', 'T')
DERIVE_RI = 'conversion' in SAVE_FIELDS  # Set False to omit the additional RI volume.
BACKEND = 'gpu'  # 'cpu' or 'gpu'
GPU_CONTEXT = 'glfw'  # 'egl' for a compatible headless Linux installation
DT_MAX_S = 0.05
DT_DARK_MAX_S = 0.05
REACTION_TOLERANCE = 1e-8
REACTION_MAX_ITERATIONS = 60

# %% Slice and figure settings
# Rerun this cell and the final plotting cell to change the view of an existing run.
PLOT_TIMES_S = SAVE_TIMES_S  # Or select a subset, e.g. (81.8, 87.8, 96., 100.)
VISUALIZE_FIELDS = SAVE_FIELDS  # Or select fields, e.g. ('conversion', 'refractive_index')
SLICE_AXIS = 'z'  # z: XY, y: XZ, x: YZ
SLICE_INDEX = None  # Middle voxel along SLICE_AXIS
FLIP_HORIZONTAL = False
FLIP_VERTICAL = False

FIELD_CMAPS = {
    'M': 'jet', 'PI': 'jet', 'Z': 'jet', 'R': 'jet',
    'T': 'jet', 'conversion': 'jet', 'refractive_index': 'jet',
}
# None uses one automatic range across the selected times for a field.
# Set limits in displayed units, e.g. 'conversion': (0., 60.) for 0–60%.
FIELD_LIMITS = {
    'M': None, 'PI': None, 'Z': None, 'R': None,
    'T': None, 'conversion': None, 'refractive_index': None,
}
# A string adds a title to that field's timeline and frames, e.g. 'T': 'Temperature'.
FIELD_TITLES = {
    'M': None, 'PI': None, 'Z': None, 'R': None,
    'T': None, 'conversion': None, 'refractive_index': None,
}
FIELD_COLORBAR_LABELS = {
    'M': 'mol/m³', 'PI': 'mol/m³', 'Z': 'mol/m³', 'R': 'mol/m³',
    'T': 'K', 'conversion': '%', 'refractive_index': '',
}

plot_style = FigureStyle(
    font_family='Times New Roman',
    font_size=12.0,
    title_size=13.0,
    time_size=12.0,
    label_size=12.0,
    tick_size=10.0,
    colorbar_label_size=12.0,
    colorbar_tick_size=10.0,
    show_axis_labels=False,
    show_ticks=False,
    show_grid=False,
    show_times=True,
    show_light_phase=False,
    show_frame=True,
    show_colorbar=True,
    panel_width_inches=2.8,
    panel_height_inches=None,  # Preserve the physical aspect ratio of the slice.
    panel_gap_inches=0.08,
    colorbar_height=1.0,       # Fraction of the image height
    colorbar_width_inches=0.10,
    colorbar_pad_inches=0.12,
)

SHOW_CONVERSION_TRACE = True
EXPERIMENTAL_ONSET_TIME_S = None  # Draw a reference line at this elapsed time (s).
CONVERSION_TRACE_TITLE = None
TRACE_SHOW_AXIS_LABELS = True
TRACE_SHOW_TICKS = True

SAVE_TIMELINES = False
SAVE_FRAMES = False
FIGURE_DIR = OUTPUT_DIR / 'publication'
FIGURE_FORMATS = ('png', 'svg')
FIGURE_DPI = 600
TRANSPARENT = False
SVG_FONTTYPE = 'path'  # 'none' preserves editable SVG text
OVERWRITE_FIGURES = False

# %% Load the prescribed fluence rate and run the solver
bundle = load_tomoprint_bundle(DOSE_BUNDLE_DIR)
settings = Solver3DConfig(
    backend=BACKEND, gpu_context=GPU_CONTEXT, dt_max_s=DT_MAX_S,
    dt_dark_max_s=DT_DARK_MAX_S, initial_temperature_K=INITIAL_TEMPERATURE_K,
    initial_radical_concentration=INITIAL_RADICAL_CONCENTRATION, thermal=THERMAL_MODEL,
    reaction_tolerance=REACTION_TOLERANCE, reaction_max_iterations=REACTION_MAX_ITERATIONS,
    light_scale=DELIVERED_LIGHT_SCALE, light_scale_note='Multiplier applied to the input fluence rate.',
    light_stop_s=LIGHT_STOP_S,
)
output = Output3DConfig(times_s=SAVE_TIMES_S, fields=SAVE_FIELDS, directory=OUTPUT_DIR,
                        dtype='float32', overwrite=OVERWRITE_OUTPUT)
if DERIVE_RI and 'conversion' not in SAVE_FIELDS:
    raise ValueError("Add 'conversion' to SAVE_FIELDS to derive refractive index.")
stored_bytes = estimate_3d_storage(bundle.grid, output)['selected_output_bytes']
if DERIVE_RI:
    stored_bytes += stored_bytes // len(SAVE_FIELDS)
print(f'{len(SAVE_TIMES_S)} snapshots, approximately {stored_bytes / 2**30:.2f} GiB of fields.')
result = simulate_3d(material, bundle.light, bundle.grid, config=settings, boundaries=boundaries,
                     resin_mask=bundle.resin_mask, output=output, provenance=bundle.input_provenance())
if DERIVE_RI:
    derive_refractive_index(result, ri_model)
print('Saved run:', result.directory)

# %% Plot and optionally export the selected slices
slice_options = dict(
    times_s=PLOT_TIMES_S, axis=SLICE_AXIS, index=SLICE_INDEX, target_mask=bundle.target_mask,
    cmaps=FIELD_CMAPS, field_limits=FIELD_LIMITS, field_titles=FIELD_TITLES,
    colorbar_labels=FIELD_COLORBAR_LABELS, style=plot_style,
    flip_horizontal=FLIP_HORIZONTAL, flip_vertical=FLIP_VERTICAL,
)
export_options = dict(formats=FIGURE_FORMATS, dpi=FIGURE_DPI, transparent=TRANSPARENT,
                      svg_fonttype=SVG_FONTTYPE, overwrite=OVERWRITE_FIGURES)
for field in VISUALIZE_FIELDS:
    figure = plot_slice_history(result, field, **slice_options, show=False)
    if SAVE_TIMELINES:
        save_figure(figure, FIGURE_DIR / f'{field}_timeline', **export_options)
    if SAVE_FRAMES:
        save_slice_frames(result, FIGURE_DIR / 'frames', field, **slice_options, **export_options)
if SHOW_CONVERSION_TRACE and 'conversion' in result.fields:
    figure, stats = plot_conversion_trace(
        result, bundle.target_mask, style=plot_style, show=False,
        experimental_onset_s=EXPERIMENTAL_ONSET_TIME_S, figure_title=CONVERSION_TRACE_TITLE,
        show_axis_labels=TRACE_SHOW_AXIS_LABELS, show_ticks=TRACE_SHOW_TICKS,
    )
    print(stats.to_string(index=False))
    if SAVE_TIMELINES:
        save_figure(figure, FIGURE_DIR / 'conversion_history', **export_options)
plt.show()
# In an interactive session, result.close() releases the files before another run.
