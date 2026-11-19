# Simulate and visualize selected fields

[02_selected_species.py](../examples/02_selected_species.py) simulates a resin under a prescribed sequence of three-dimensional light fields. [03_visualize_fields.py](../examples/03_visualize_fields.py) reopens the saved fields, displays slices at selected times and exports figures. Both scripts have `# %%` cells for interactive execution. Run commands from the release root so that the relative output paths agree.

## 1. Prepare the light input

In Example 02, replace `path/to/lattice_orthographic_8rot` in `DOSE_BUNDLE_DIR` with the path to your TomoPrint export. Choose the folder containing `metadata.json`, `dose_4d.npy`, frame timing, and the target and resin masks. The array `dose_4d.npy` contains the local fluence **rate** in mW/cm² in (stored frame, z, y, x) order. The metadata specifies how the stored frames map onto the delivered sequence.

TVPSim reads the voxel spacing, physical origin and illumination schedule from the bundle. Each axis of a saved array follows the same orientation as its input. The target marks the intended printed part for overlays and regional statistics. The resin mask defines the reactive domain.

## 2. Choose the resin and exposure

The **Resin and initial state** cell gives the initial concentrations, optical coefficients, reaction rates and thermal properties. Its kinetic parameters come from the refined **460 nm** ATR-FTIR fit in Example 01, including an effective initiation yield of 0.84287. The 3D model uses 460 nm as the projection wavelength when converting local fluence rate to absorbed photon rate. To use a material from [calibration](calibration.md), set the following in Example 02. The file supplies the entire `Material` object, including its illumination wavelength.

```python
CALIBRATION_FILE = Path('outputs/calibration/calibration.json')
```

Initial temperature, initial radical concentration, the exposure and boundary conditions remain run settings. Concentrations are in mol/m³ and temperatures are in K. All boundaries default to zero oxygen flux and zero heat flux. In `Boundaries3D`, use `z_min`, `z_max`, `y_min`, `y_max`, `x_min` and `x_max` for domain faces, or `wall` for internal interfaces between resin and masked voxels. For example, the following represents heat transfer from that interface to a 295 K bath with a coefficient of 20 W/(m²·K).

```python
boundaries = Boundaries3D(temperature={'wall': FaceBoundary('robin', 295.0, 20.0)})
```

The lattice example multiplies the input fluence rate by `DELIVERED_LIGHT_SCALE = 0.52`. Use `1.0` to apply the supplied fluence rate directly. `LIGHT_STOP_S = 96.0` closes the shutter at 96 s or at the end of the input, whichever comes first. Set it to `None` to use the complete schedule. The last value in `SAVE_TIMES_S` determines the end of the simulation. Times after shutter closure capture dark polymerization. The lattice run advances to 100 s.

## 3. Select the outputs and run

Edit `SAVE_FIELDS` and `SAVE_TIMES_S`. All five state variables evolve during integration. The field selection controls the arrays written to disk.

| Field | Stored quantity | Unit |
| --- | --- | --- |
| `M` | Unreacted double-bond concentration | mol/m³ |
| `PI` | Photoinitiator concentration | mol/m³ |
| `Z` | Dissolved oxygen concentration | mol/m³ |
| `R` | Radical concentration | mol/m³ |
| `T` | Temperature | K |
| `conversion` | Fraction of initial double bonds consumed, 1 − M/M₀ | fraction |
| `refractive_index` | RI derived after simulation when `DERIVE_RI` is enabled | dimensionless |

For a conversion-only run, use the following settings. A trailing comma makes a single field name a tuple.

```python
SAVE_FIELDS = ('conversion',)
DERIVE_RI = False
SAVE_TIMES_S = (74., 81.8, 85., 96., 100.)
```

Times are elapsed seconds from the beginning of the light schedule and must increase. To write RI as well, include `'conversion'` in `SAVE_FIELDS` and set `DERIVE_RI = True`. In the **Conversion-to-refractive-index relation** cell, `RI_A`, `RI_B` and `RI_C` set the relation

$$n(X) = A X^2 + B X + C,$$

where $X$ is the stored conversion fraction (0.10 for 10%). The default values are $A = -0.0177$, $B = 0.0221$ and $C = 1.5377$. The supplied relation is labeled 470 nm and serves as an approximation at the default `RI_WAVELENGTH_NM = 460.0`. To use a wavelength-specific measurement, enter its coefficients and its wavelength together. This optical relation operates on conversion after the reaction–diffusion solve.

`BACKEND = 'gpu'` uses the OpenGL solver and defaults to a GLFW context. It requires OpenGL 4.3 or later with double-precision shader support. Use `BACKEND = 'cpu'` on a computer without a suitable GPU. `DT_MAX_S` and `DT_DARK_MAX_S` limit step size during illumination and darkness. Both default to 0.05 s.

```bash
python examples/02_selected_species.py
```

The default output path is `outputs/lattice_selected_8/`. It contains `metadata.json`, `times_s.npy`, `resin_mask.npy` and one NPY per selected field, each in (saved time, z, y, x) order. `DERIVE_RI` adds `refractive_index.npy`. The script prints the estimated disk size for the selected arrays before integration. For float32 output, the field arrays require 4 bytes × number of voxels × number of saved times × number of stored fields, including derived RI.

Choose a new `OUTPUT_DIR` to retain a previous run. Setting `OVERWRITE_OUTPUT = True` replaces the existing run directory, including figures inside it. In an interactive Windows session, close mappings from previous runs with `result.close()` before replacing their files.

## 4. Set up and replot figures in Example 02

In the **Slice and figure settings** cell, `VISUALIZE_FIELDS` selects fields to draw and `PLOT_TIMES_S` selects times already saved. They initially follow `SAVE_FIELDS` and `SAVE_TIMES_S`. To include the RI volume in the figures, add `'refractive_index'` to `VISUALIZE_FIELDS` after enabling `DERIVE_RI`. Each field gets a horizontal row of slices with one color scale across the selected times.

| Setting | What to edit |
| --- | --- |
| `SLICE_AXIS`, `SLICE_INDEX`, `FLIP_HORIZONTAL`, `FLIP_VERTICAL` | Choose `'z'` for XY, `'y'` for XZ or `'x'` for YZ. `None` selects the central slice. Either flip mirrors the image and its overlays. |
| `FIELD_CMAPS` | Choose a Matplotlib colormap for each field, e.g. `'viridis'` for conversion or `'turbo'` for RI. |
| `FIELD_LIMITS` | Use `None` to take the range across the displayed slices, or give a fixed `(minimum, maximum)` in display units. Conversion uses percent, concentrations use mol/m³, temperature uses K and RI is dimensionless. |
| `FIELD_TITLES`, `FIELD_COLORBAR_LABELS` | Set the heading and colorbar text for each field. A title of `None` omits the heading. An empty colorbar label omits the unit text. |
| `plot_style` | Edit the `FigureStyle(...)` arguments for fonts, title and time sizes, axes, ticks, grid, frame, time headers, light-phase annotation and colorbar visibility. Panel width, height and gap use inches. A panel height of `None` preserves the slice aspect ratio. Colorbar height is a fraction of the image height, while width and padding use inches. |
| `SHOW_CONVERSION_TRACE`, `EXPERIMENTAL_ONSET_TIME_S`, `CONVERSION_TRACE_TITLE` | Display the saved conversion history and optionally mark a measured onset time with a vertical line. `TRACE_SHOW_AXIS_LABELS` and `TRACE_SHOW_TICKS` control the line-plot axes separately. |
| `SAVE_TIMELINES`, `SAVE_FRAMES` | Enable full rows or individual time frames for export. Both default to `False` in Example 02. `FIGURE_DIR`, `FIGURE_FORMATS`, `FIGURE_DPI`, `TRANSPARENT`, `SVG_FONTTYPE` and `OVERWRITE_FIGURES` control destination and output. |

For example, add the following at the **end of the Slice and figure settings cell** to plot three XY slices of conversion with a shared 0–60% scale, larger timestamps and an opaque PNG export.

```python
from dataclasses import replace

VISUALIZE_FIELDS = ('conversion',)
PLOT_TIMES_S = (81.8, 90.8, 96.0)
SLICE_AXIS = 'z'
FIELD_CMAPS['conversion'] = 'viridis'
FIELD_LIMITS['conversion'] = (0.0, 60.0)
FIELD_TITLES['conversion'] = 'Double-bond conversion'
FIELD_COLORBAR_LABELS['conversion'] = '%'
plot_style = replace(plot_style, time_size=16, colorbar_tick_size=14,
                     show_times=True, panel_gap_inches=0.15)
SHOW_CONVERSION_TRACE = False
SAVE_TIMELINES = True
FIGURE_FORMATS = ('png',)
TRANSPARENT = False
FIGURE_DIR = OUTPUT_DIR / 'conversion_figures'
```

After a simulation has finished in an interactive session, rerun the **Slice and figure settings** cell and then **Plot and optionally export the selected slices**. Both use the `result` already in memory. To replace an existing export, set `OVERWRITE_FIGURES = True` or choose another `FIGURE_DIR`. For a new Python session or an older run, use Example 03.

## 5. Reopen saved fields in Example 03

Point `RESULT_DIR` in Example 03 to the simulation output. By default it opens `outputs/lattice_selected_8`, uses read-only memory mappings and selects the six times shown below.

```python
VISUALIZE_FIELDS = ('M', 'refractive_index')
PLOT_TIMES_S = (81.8, 87.8, 90.8, 93.1, 96., 100.)
```

Set `PLOT_TIMES_S = None` for every saved time. A sequence must contain strictly increasing times present in `times_s.npy`. Each selected time contributes one panel, in order. Choose `AXIS = 'z'` for an XY plane, `'y'` for XZ or `'x'` for YZ. `SLICE_INDEX = None` selects the middle voxel along that axis. `FLIP_HORIZONTAL` and `FLIP_VERTICAL` mirror the display and its overlays together.

| Display control | Effect |
| --- | --- |
| `RI_SOURCE = 'conversion'` | Evaluate the quadratic on the selected saved conversion slices. The defaults for `RI_A`, `RI_B`, `RI_C` and `RI_WAVELENGTH_NM` match Example 02, including the 470 nm relation used as an approximation at 460 nm. To display another optical wavelength, enter its measured coefficients and wavelength together. Set `RI_VALID_CONVERSION_RANGE` to flag extrapolation beyond the measured fractional-conversion range. |
| `RI_SOURCE = 'saved'` | Plot the RI stored in the run. This retains the wavelength and relation originally used to derive the saved volume, including for earlier runs. |
| `FIELD_LIMITS` | Set one scale per field across the selected times, e.g. `{'conversion': (0., 60.)}` for 0–60%. The files store conversion as a fraction. |
| `FIELD_CMAPS`, `FIELD_TITLES`, `FIELD_COLORBAR_LABELS` | Set the colormap, heading and colorbar units for individual fields. |
| `plot_style` | Set fonts, sizes, axes, time headers and colorbar dimensions. Colorbars mark the displayed minimum, midpoint and maximum. |
| `SHOW_CONVERSION_TRACE` | Plot domain mean conversion at all saved times. Supply `TARGET_MASK_FILE` for separate in-target and out-of-target means within the resin. |
| `SAVE_TIMELINES`, `SAVE_FRAMES` | Export a row of selected times, individual frames, or both. Disable both to display only. |
| `FIGURE_FORMATS`, `FIGURE_DPI`, `TRANSPARENT` | Set output formats, raster resolution and background. Defaults are PNG and SVG at 600 dpi with a transparent background. |

```bash
python examples/03_visualize_fields.py
```

The default figure directory is `publication/` inside the selected run. Individual frames are under `frames/`. RI figures use wavelength-specific filenames when calculated from conversion. Their adjacent JSON records the display relation. `SVG_FONTTYPE = 'none'` retains editable SVG text. `OVERWRITE_FIGURES = True` replaces figure exports with the same filenames.

If you only have standalone NPY arrays, choose `INPUT_MODE = 'arrays'`. Supply the physical grid in `RAW_GRID` with voxel counts in z, y, x order, spacing in metres and the lower *edge* of the first voxel for the origin. Provide `RAW_TIMES_S` or a matching `times_s.npy`. All fields must have shape (time, z, y, x) and the units listed above. `RAW_FIELD_FILES` accepts a mapping such as `{'conversion': 'sample_conversion.npy'}`. Set `RAW_RESIN_MASK_FILE` if regional statistics should exclude voxels outside the resin.
