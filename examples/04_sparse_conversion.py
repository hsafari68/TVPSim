"""Save sparse 3D conversion maps and their refractive indices for TomoPrint."""

# %% Input and output
from pathlib import Path

from tvpsim.volume import (
    Boundaries3D,
    Output3DConfig,
    RefractiveIndexModel,
    Solver3DConfig,
    calibrated_material,
    finalize_interval_history,
    interval_schedule,
    load_tomoprint_bundle,
    preflight_interval_output,
    simulate_3d,
)

DOSE_BUNDLE_DIR = Path("path/to/lattice_orthographic_8rot")  # Set this to your TomoPrint export.
OUTPUT_DIR = Path("outputs/lattice_sparse_conversion")
OVERWRITE_OUTPUT = False

# %% Material, exposure and optical relation
CALIBRATION_FILE = None  # Or the calibration JSON from Example 01.
material = calibrated_material(CALIBRATION_FILE)
boundaries = Boundaries3D()  # No oxygen or heat flux on all faces and the resin wall.
DELIVERED_LIGHT_SCALE = 0.52
LIGHT_STOP_S = 96.0  # Elapsed seconds. None uses the entire input schedule.

# The 460 nm projection uses the supplied 470 nm RI coefficients.
RI_WAVELENGTH_NM = 460.0
RI_A = -0.0177  # n(X) = a X² + b X + c, where X is fractional conversion
RI_B = 0.0221
RI_C = 1.5377
ri_model = RefractiveIndexModel(a=RI_A, b=RI_B, c=RI_C, wavelength_nm=RI_WAVELENGTH_NM)

# %% Time window and sampling
INTERVAL_START_S = 74.0
INTERVAL_END_S = 96.0
KEYFRAME_STRIDE = 4  # Retain every fourth target time plus both endpoints.
EXTRA_KEYFRAME_TIMES_S = ()  # Optional exact times within the interval.
DARK_OUTPUT_DT_S = 0.05  # Target spacing if the interval extends beyond the bundle.

# %% Solver
BACKEND = "gpu"  # Use "cpu" for a small volume on a machine without OpenGL.
GPU_CONTEXT = "glfw"  # Use "egl" for a compatible headless Linux system.
DT_MAX_S = 0.05
DT_DARK_MAX_S = 0.05
INITIAL_TEMPERATURE_K = 295.0
INITIAL_RADICAL_CONCENTRATION = 0.0  # mol/m³
THERMAL_MODEL = "transient"
REACTION_TOLERANCE = 1e-8
REACTION_MAX_ITERATIONS = 60
settings = Solver3DConfig(
    backend=BACKEND,
    gpu_context=GPU_CONTEXT,
    dt_max_s=DT_MAX_S,
    dt_dark_max_s=DT_DARK_MAX_S,
    initial_temperature_K=INITIAL_TEMPERATURE_K,
    initial_radical_concentration=INITIAL_RADICAL_CONCENTRATION,
    thermal=THERMAL_MODEL,
    reaction_tolerance=REACTION_TOLERANCE,
    reaction_max_iterations=REACTION_MAX_ITERATIONS,
    light_scale=DELIVERED_LIGHT_SCALE,
    light_scale_note="Multiplier applied to the input fluence rate.",
    light_stop_s=LIGHT_STOP_S,
)

# %% Plan storage and retained times
bundle = load_tomoprint_bundle(DOSE_BUNDLE_DIR)
schedule = interval_schedule(
    bundle.light,
    start_s=INTERVAL_START_S,
    end_s=INTERVAL_END_S,
    mode="sparse",
    time_grid="light_frames",
    keyframe_stride=KEYFRAME_STRIDE,
    interval_dt_s=DARK_OUTPUT_DT_S,
    extra_keyframe_times_s=EXTRA_KEYFRAME_TIMES_S,
    light_stop_s=LIGHT_STOP_S,
)
estimate = preflight_interval_output(OUTPUT_DIR, bundle.grid, schedule, dtype="float32")
print(f"{len(schedule.save_times_s)} saved times from {schedule.start_s:g} to {schedule.end_s:g} s")
print(f"Conversion and refractive-index arrays: {estimate['total_field_bytes'] / 2**30:.2f} GiB")

# %% Evolve from t = 0, save the interval and write the TomoPrint input folder
output = Output3DConfig(
    times_s=schedule.save_times_s,
    fields=("conversion",),
    directory=OUTPUT_DIR,
    dtype="float32",
    overwrite=OVERWRITE_OUTPUT,
)
result = simulate_3d(
    material, bundle.light, bundle.grid,
    config=settings, boundaries=boundaries, resin_mask=bundle.resin_mask,
    output=output, provenance=bundle.input_provenance(),
)
try:
    finalize_interval_history(result, schedule, ri_model, overwrite=OVERWRITE_OUTPUT)
finally:
    result.close()

print(f"TomoPrint optical history: {OUTPUT_DIR.resolve()}")
