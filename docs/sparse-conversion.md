# Sparse conversion maps for TomoPrint

[Example 04](../examples/04_sparse_conversion.py) produces a folder that TomoPrint can open as a time-dependent optical history. Each retained time has two registered three-dimensional fields, double-bond conversion and the corresponding refractive index (RI). Saving every fourth projection time reduces the size of both arrays while retaining the full spatial resolution.

## Run the interval simulation

Edit the settings in the example, then run it from the repository root.

```bash
python examples/04_sparse_conversion.py
```

| Setting | Default | Purpose |
| --- | --- | --- |
| `DOSE_BUNDLE_DIR` | `path/to/lattice_orthographic_8rot` | Replace this path with the folder containing your TomoPrint light-field bundle and its `metadata.json`. |
| `OUTPUT_DIR` | `outputs/lattice_sparse_conversion` | Destination for this history. Choose a new run folder or set `OVERWRITE_OUTPUT=True` to replace an existing TVPSim run. |
| `CALIBRATION_FILE` | `None` | Loads the bundled material from the refined 460 nm kinetic calibration. Set a path to the calibration JSON from [Example 01](calibration.md) to use your own fit. |
| `DELIVERED_LIGHT_SCALE`, `LIGHT_STOP_S` | `0.52`, `96.0` | Lattice exposure settings shared with [Example 02](volume.md). A scale of 1 uses the bundle's calibrated light level. A stop of `None` uses the full input schedule. |
| `INTERVAL_START_S`, `INTERVAL_END_S` | `74.0`, `96.0` | First and last saved times, in seconds from the start of the simulation. |
| `KEYFRAME_STRIDE` | `4` | Distance in target times between directly simulated, saved snapshots. Set 1 for all target times or increase it for a smaller history. |
| `EXTRA_KEYFRAME_TIMES_S` | `()` | Additional elapsed times to retain exactly, e.g. `(81.8, 90.8)`. |
| `BACKEND`, `GPU_CONTEXT` | `"gpu"`, `"glfw"` | Choose `"cpu"` for CPU execution or `"egl"` as the GPU context for compatible headless Linux systems. |
| `RI_A`, `RI_B`, `RI_C`, `RI_WAVELENGTH_NM` | −0.0177, 0.0221, 1.5377, 460 nm | The supplied 470 nm polynomial is used as an approximation at the 460 nm projection wavelength. Enter the coefficients and corresponding wavelength from your RI measurements to use another relation. |

The solver evolves the resin from zero to the end of the requested interval. Target times follow the chronological frame edges, including repeated rotations. The interval endpoints, any in-window shutter closure, and extra requested times are always saved. After the light bundle ends, `DARK_OUTPUT_DT_S` sets the target spacing. `DT_MAX_S` controls time integration independently of the output stride. Reducing the stride resolves more temporal variation between retained maps. Examples 02 and 04 share the same default material, irradiation, boundaries and numerical settings. Use the same calibration file and solver settings in both when changing the experiment. A requested time inside an integration step splits that step and can slightly affect subsequent numerical values. For comparisons, use common frame-edge times or the same output schedule in both runs.

## Files and coordinates

| File | Contents |
| --- | --- |
| `conversion.npy` | Fractional conversion, from 0 to 1, in `(time, z, y, x)` order. |
| `refractive_index.npy` | Dimensionless RI for the same voxels and times. TomoPrint's optical-history loader reads this file even when conversion interpolation is selected. |
| `times_s.npy` | Elapsed seconds corresponding to the leading dimension of both field arrays. |
| `dense_times_s.npy`, `keyframe_indices.npy` | All target times and the indices of the retained maps. Only the time vector is dense. |
| `resin_mask.npy` | Resin domain on the simulation grid. |
| `interval_manifest.json` | Interval endpoints, optical relation, spatial calibration and paths. The voxel pitches and lower/upper **cell-edge** bounds are in **XYZ millimetres**. |
| `metadata.json` | TVPSim geometry in SI units, material, exposure, numerical settings and saved fields. |

Both field arrays use float32. At a grid shape of `(nz, ny, nx)`, their combined size is approximately `8 × number of retained times × nz × ny × nx` bytes. The script prints the planned size before simulation. Keep the files together and use the manifest's bounds to place the grid in the resin frame.

## Load the folder in TomoPrint

With TomoPrint 0.25.55.post5, set `ri_directory` in its dynamic RI example to the output folder. Use `ri_interpolation = "conversion"` and set `ri_coefficients` to the exported `(a, b, c)`. TomoPrint reads the spacing, origin and saved times when their overrides are left as `None`. The following code uses the same loader and reads the coefficients directly from the manifest.

```python
import json
from pathlib import Path

from tomoprint import RIHistory

folder = Path("outputs/lattice_sparse_conversion")
manifest = json.loads((folder / "interval_manifest.json").read_text())
model = manifest["refractive_index_model"]

with RIHistory.load(
    folder, interpolation="conversion",
    coefficients=(model["a"], model["b"], model["c"]),
    before="error", after="error",
) as history:
    sample_time = (history.times_s[0] + history.times_s[-1]) / 2
    n_zyx = history.at(sample_time)
```

For a projection time between saved states, TomoPrint interpolates conversion linearly in elapsed time and evaluates `n(X) = aX² + bX + c`. Associate projection angles with their physical times on the same clock. The snippet requires sample times to lie inside the history. For optical replay starting before the first map, `before="homogeneous"` explicitly uses the homogeneous resin during that period. For replay beyond the final map, `after="hold"` uses the last field. Choose either assumption only when it represents the experiment, or extend the simulated interval.

TVPSim can also reopen the folder for inspection on a CPU.

```python
from tvpsim.volume import load_interval_history

with load_interval_history("outputs/lattice_sparse_conversion") as history:
    sample_time = (history.times_s[0] + history.times_s[-1]) / 2
    conversion_zyx = history.frame_at(sample_time, field="conversion")
```

## Change the optical relation after simulation

Example 03 can display another RI relation directly from saved conversion. To create a second **TomoPrint input folder** for different optical coefficients, update the RI settings in Example 04 and rerun the material and optical relation cell. The following code reuses the original `schedule` from the interval planning cell and applies the updated `ri_model` to a copy. The interval finalizer records the new relation in both metadata files. Only the RI field is recalculated.

```python
from contextlib import closing
from shutil import copytree
from tvpsim.volume import finalize_interval_history, load_volume_result

new_folder = copytree(OUTPUT_DIR, OUTPUT_DIR.with_name(OUTPUT_DIR.name + "_alternate_ri"))
with closing(load_volume_result(new_folder)) as saved:
    finalize_interval_history(saved, schedule, ri_model, overwrite=True)
```
