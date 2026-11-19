"""Display and export slices from a saved TVPSim simulation."""

# %% Select the run, fields and times
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from tvpsim import __version__
from tvpsim.volume import (
    FigureStyle, Grid3D, RefractiveIndexModel, load_volume_arrays, load_volume_result,
    plot_conversion_trace, plot_slice_history, save_figure, save_slice_frames,
)

RESULT_DIR = Path('outputs/lattice_selected_8')
VISUALIZE_FIELDS = ('M', 'refractive_index')  # 'all' selects all available fields.
PLOT_TIMES_S = (81.8, 87.8, 90.8, 93.1, 96., 100.)  # None selects every saved time.
AXIS = 'z'
SLICE_INDEX = None
FLIP_HORIZONTAL = False
FLIP_VERTICAL = False
DISPLAY_TIME_OFFSET_S = 0.0
SHOW_CONVERSION_TRACE = True
TARGET_MASK_FILE = None  # Optional 3D target mask in (z, y, x) order.

# %% Open the fields
INPUT_MODE = 'result'

# Standalone NPY input only. Use the physical coordinates and times of your arrays.
RAW_GRID = Grid3D(
    shape_zyx=(257, 357, 258),
    spacing_zyx_m=(90e-6, 90e-6, 90e-6),
    origin_zyx_m=(-0.011550399780273437, -0.016056934356689454, -0.011587692260742188),
)
RAW_TIMES_S = None  # reads times_s.npy; otherwise supply saved times in seconds
RAW_FIELD_FILES = None  # discovers standard filenames, e.g. M.npy
RAW_RESIN_MASK_FILE = None  # e.g. 'resin_mask.npy' if available

if INPUT_MODE == 'result':
    result = load_volume_result(RESULT_DIR)
elif INPUT_MODE == 'arrays':
    result = load_volume_arrays(
        RESULT_DIR, grid=RAW_GRID, times_s=RAW_TIMES_S, field_files=RAW_FIELD_FILES,
        resin_mask_file=RAW_RESIN_MASK_FILE,
    )
else:
    raise ValueError("INPUT_MODE must be 'result' or 'arrays'.")
target_mask = None if TARGET_MASK_FILE is None else np.load(TARGET_MASK_FILE, mmap_mode='r', allow_pickle=False)
print('Run:', result.directory)
print('Fields:', tuple(result.fields))
print('Saved times (s):', result.times_s)

# %% Optical relation for display
RI_SOURCE = 'conversion'  # 'saved' displays the original RI field.
# The 460 nm projection uses the supplied 470 nm RI coefficients.
RI_WAVELENGTH_NM = 460.0
RI_A = -0.0177  # n(X) = a X² + b X + c, where X is fractional conversion
RI_B = 0.0221
RI_C = 1.5377
RI_VALID_CONVERSION_RANGE = None  # e.g. (0., 0.4) for a measured range of 0–40%
RI_SHOW_WAVELENGTH_IN_TITLE = False

# %% Figure settings
FIELD_CMAPS = {'M': 'jet', 'PI': 'jet', 'Z': 'jet', 'R': 'jet', 'T': 'jet',
               'conversion': 'jet', 'refractive_index': 'turbo'}
# Use display units, e.g. set conversion to (0., 60.) for a 0–60% scale.
FIELD_LIMITS = {
    'M': None, 'PI': None, 'Z': None, 'R': None,
    'T': None, 'conversion': None, 'refractive_index': None,
}
# Enter a title beside each field you want to label, e.g. 'T': 'Temperature'.
FIELD_TITLES = {
    'M': None, 'PI': None, 'Z': None, 'R': None,
    'T': None, 'conversion': None, 'refractive_index': None,
}
FIELD_COLORBAR_LABELS = {
    'M': 'mol/m³', 'PI': 'mol/m³', 'Z': 'mol/m³', 'R': 'mol/m³',
    'T': 'K', 'conversion': '%', 'refractive_index': '',
}
plot_style = FigureStyle(
    font_family='Times New Roman', font_size=34, title_size=34, time_size=12,
    label_size=12, tick_size=10, colorbar_label_size=34, colorbar_tick_size=34,
    colorbar_tick_font_family='Times New Roman', colorbar_label_font_family='Times New Roman',
    show_times=False, show_axis_labels=False, show_ticks=False, show_grid=False,
    show_light_phase=False, show_frame=True, show_colorbar=True, panel_width_inches=2.8,
    panel_height_inches=None,  # Use the physical aspect ratio of the slice.
    panel_gap_inches=0.08, colorbar_height=1.0, colorbar_width_inches=0.30,
    colorbar_pad_inches=0.12, colorbar_label_pad_points=5.0, colorbar_tick_pad_points=3.0,
    colorbar_format=None,  # e.g. '%.4f' for four decimal places.
)
CONVERSION_TRACE_TITLE = None
TRACE_SHOW_AXIS_LABELS = True
TRACE_SHOW_TICKS = True

SAVE_TIMELINES = True
SAVE_FRAMES = True
FIGURE_DIR = result.directory / 'publication'
FIGURE_FORMATS = ('png', 'svg')
FIGURE_DPI = 600
TRANSPARENT = True
SVG_FONTTYPE = 'path'  # 'none' preserves editable SVG text
OVERWRITE_FIGURES = True

# %% Draw the selected fields and export figures
ri_model = None
if RI_SOURCE == 'conversion':
    ri_model = RefractiveIndexModel(a=RI_A, b=RI_B, c=RI_C, wavelength_nm=RI_WAVELENGTH_NM,
                                   label='Slice visualization', valid_conversion_range=RI_VALID_CONVERSION_RANGE)
elif RI_SOURCE != 'saved':
    raise ValueError("RI_SOURCE must be 'conversion' or 'saved'.")

fields = VISUALIZE_FIELDS
if fields == 'all':
    fields = list(result.fields)
    if ri_model is not None and 'conversion' in fields and 'refractive_index' not in fields:
        fields.append('refractive_index')
elif isinstance(fields, str):
    raise ValueError("Use a tuple for field names, e.g. ('T',), or use 'all'.")

titles = dict(FIELD_TITLES)
if ri_model is not None and RI_SHOW_WAVELENGTH_IN_TITLE:
    titles['refractive_index'] = f"{titles.get('refractive_index') or 'Refractive index'} — {RI_WAVELENGTH_NM:g} nm"
slice_options = dict(
    times_s=PLOT_TIMES_S, axis=AXIS, index=SLICE_INDEX, time_offset_s=DISPLAY_TIME_OFFSET_S,
    target_mask=target_mask, cmaps=FIELD_CMAPS, field_limits=FIELD_LIMITS, style=plot_style,
    field_titles=titles, colorbar_labels=FIELD_COLORBAR_LABELS, ri_model=ri_model,
    flip_horizontal=FLIP_HORIZONTAL, flip_vertical=FLIP_VERTICAL,
)
export_options = dict(formats=FIGURE_FORMATS, dpi=FIGURE_DPI, transparent=TRANSPARENT,
                      svg_fonttype=SVG_FONTTYPE, overwrite=OVERWRITE_FIGURES)

for field in fields:
    stem = field
    record_path = None
    if field == 'refractive_index':
        stem = f'{field}_{RI_WAVELENGTH_NM:g}nm' if ri_model is not None else f'{field}_saved'
        if SAVE_TIMELINES or SAVE_FRAMES:
            record_path = FIGURE_DIR / f'{stem}_display.json'
            if record_path.exists() and not OVERWRITE_FIGURES:
                raise FileExistsError(record_path)
    figure = plot_slice_history(result, field, **slice_options, show=False)
    if SAVE_TIMELINES:
        save_figure(figure, FIGURE_DIR / f'{stem}_timeline', **export_options)
    if SAVE_FRAMES:
        save_slice_frames(result, FIGURE_DIR / 'frames', field, base_name=stem, **slice_options, **export_options)
    if record_path is not None:
        record = dict(figure._tvpsim_ri_visualization, tvpsim_version=__version__)
        with record_path.open('w' if OVERWRITE_FIGURES else 'x', encoding='utf-8') as stream:
            json.dump(record, stream, indent=2, allow_nan=False)

if SHOW_CONVERSION_TRACE and 'conversion' in result.fields:
    figure, stats = plot_conversion_trace(
        result, target_mask, style=plot_style, show=False, figure_title=CONVERSION_TRACE_TITLE,
        show_axis_labels=TRACE_SHOW_AXIS_LABELS, show_ticks=TRACE_SHOW_TICKS,
    )
    print(stats.to_string(index=False))
    if SAVE_TIMELINES:
        save_figure(figure, FIGURE_DIR / 'conversion_history', **export_options)
plt.show()
# Use result.close() at the end of an interactive session to release file mappings.
