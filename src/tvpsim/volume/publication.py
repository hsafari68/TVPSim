"""Layout and export controls for Matplotlib figures."""
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from functools import lru_cache
from pathlib import Path
import math
import warnings

import numpy as np
import matplotlib as mpl
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from matplotlib import font_manager
from matplotlib.text import Text
from matplotlib.transforms import Bbox


@dataclass(frozen=True)
class FigureStyle:
    """Explicit display controls; dimensions are inches and font sizes are points.

    Axes/ticks/grid and descriptive titles are hidden by default. Time headers
    remain independent. ``colorbar_height=1`` matches the actual image axes,
    excluding headers and tick labels; width/padding are absolute inches.
    ``panel_height_inches=None`` derives height from physical voxel aspect.
    Colorbars show only their displayed minimum, arithmetic midpoint and maximum.
    Tick and unit-title fonts/sizes can be set independently of the image headers.
    """
    font_family: str = 'Times New Roman'
    font_size: float = 12.0
    title_size: float | None = None
    time_size: float | None = None
    label_size: float | None = None
    tick_size: float | None = None
    colorbar_label_size: float | None = None
    colorbar_tick_size: float | None = None
    colorbar_tick_font_family: str | None = None   # None inherits font_family
    colorbar_label_font_family: str | None = None  # unit-title font; None inherits font_family
    show_axis_labels: bool = False
    show_ticks: bool = False
    show_grid: bool = False
    show_times: bool = True
    show_light_phase: bool = False
    show_frame: bool = True
    show_colorbar: bool = True
    show_colorbar_ticks: bool = True
    show_colorbar_label: bool = True
    panel_width_inches: float = 2.8
    panel_height_inches: float | None = None
    panel_gap_inches: float = 0.08
    colorbar_height: float = 1.0
    colorbar_width_inches: float = 0.10
    colorbar_pad_inches: float = 0.12
    colorbar_label_pad_points: float = 5.0
    colorbar_tick_pad_points: float = 3.0
    colorbar_format: str | None = None   # e.g. '%.4f'; None gives distinct, compact values without an offset
    time_format: str = 't = {time:g} s'
    time_pad_points: float = 6.0
    figure_title_pad_inches: float = 0.12
    frame_linewidth: float = 0.6

    def validate(self):
        if not isinstance(self.font_family, str) or not self.font_family.strip():
            raise ValueError('font_family must be a nonempty installed font family name')
        for name in ('colorbar_tick_font_family', 'colorbar_label_font_family'):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f'{name} must be a nonempty font family name or None')
        optional_sizes = ('title_size', 'time_size', 'label_size', 'tick_size',
                          'colorbar_label_size', 'colorbar_tick_size', 'panel_height_inches')
        positive = ('font_size', 'panel_width_inches', 'colorbar_height',
                    'colorbar_width_inches', 'frame_linewidth')
        nonnegative = ('panel_gap_inches', 'colorbar_pad_inches', 'colorbar_label_pad_points',
                       'colorbar_tick_pad_points', 'time_pad_points', 'figure_title_pad_inches')
        for name in positive + optional_sizes + nonnegative:
            value = getattr(self, name)
            if value is None and name in optional_sizes:
                continue
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
                raise ValueError(f'{name} must be a finite number')
            if value < 0 or (name not in nonnegative and value == 0):
                raise ValueError(f'{name} must be {"nonnegative" if name in nonnegative else "positive"}')
        if self.colorbar_height > 1:
            raise ValueError('colorbar_height must be in (0, 1]; 1 matches the image height')
        for f in fields(self):
            if f.name.startswith('show_') and not isinstance(getattr(self, f.name), bool):
                raise TypeError(f'{f.name} must be True or False')
        try:
            self.time_format.format(time=0., simulation_time=0.)
        except (AttributeError, ValueError, KeyError, IndexError) as exc:
            raise ValueError('time_format must format {time} or {simulation_time}') from exc
        if self.colorbar_format is not None:
            try:
                self.colorbar_format % 1.23
            except (TypeError, ValueError) as exc:
                raise ValueError("colorbar_format must be a printf string such as '%.4f'") from exc
        return self

    def size(self, name):
        value = getattr(self, name)
        return float(self.font_size if value is None else value)


def resolve_style(style=None, **overrides):
    if style is None:
        style = FigureStyle()
    elif isinstance(style, Mapping):
        style = FigureStyle(**style)
    elif not isinstance(style, FigureStyle):
        raise TypeError('style must be a FigureStyle or dictionary of display settings')
    if overrides:
        style = replace(style, **overrides)
    return style.validate()


@lru_cache(maxsize=32)
def resolve_font_family(requested):
    """Resolve a font family and report any substitution."""
    candidates = (requested, 'Times New Roman', 'Times', 'Nimbus Roman',
                  'Liberation Serif', 'DejaVu Serif')
    for family in dict.fromkeys(candidates):
        try:
            path = font_manager.findfont(font_manager.FontProperties(family=[family]),
                                         fallback_to_default=False)
            resolved = font_manager.FontProperties(fname=path).get_name()
            if family != requested:
                warnings.warn(f'Font {requested!r} is unavailable. Using {resolved!r}.',
                              RuntimeWarning, stacklevel=3)
            return resolved
        except ValueError:
            continue
    raise RuntimeError('No usable serif font was found')


def style_context(style):
    family = resolve_font_family(style.font_family)
    return mpl.rc_context({'font.family': [family], 'font.size': style.font_size,
                           'axes.grid': False, 'mathtext.fontset': 'stix',
                           'svg.fonttype': 'path', 'pdf.fonttype': 42,
                           'figure.autolayout': False,
                           'figure.constrained_layout.use': False})


def style_axes(ax, style, *, colorbar=False):
    """Apply explicit per-artist fonts so later notebook rc changes do not alter them."""
    family = resolve_font_family(style.font_family)
    for text in ax.findobj(match=Text):
        text.set_fontfamily(family)
    if colorbar:
        tick_family = resolve_font_family(style.colorbar_tick_font_family or style.font_family)
        label_family = resolve_font_family(style.colorbar_label_font_family or style.font_family)
        ax.tick_params(axis='both', which='both', labelsize=style.size('colorbar_tick_size'),
                       pad=style.colorbar_tick_pad_points)
        for axis in (ax.xaxis, ax.yaxis):
            for tick in axis.get_major_ticks():
                for text in (tick.label1, tick.label2):
                    text.set_fontfamily(tick_family)
                    text.set_fontsize(style.size('colorbar_tick_size'))
            axis.label.set_fontfamily(label_family)
            axis.label.set_fontsize(style.size('colorbar_label_size'))
            axis.get_offset_text().set_visible(False)
        return
    ax.tick_params(axis='both', which='both', bottom=style.show_ticks,
                   left=style.show_ticks, top=False, right=False,
                   labelbottom=style.show_ticks, labelleft=style.show_ticks,
                   labelsize=style.size('tick_size'))
    ax.xaxis.get_offset_text().set_visible(style.show_ticks)
    ax.yaxis.get_offset_text().set_visible(style.show_ticks)
    ax.xaxis.label.set_fontsize(style.size('label_size'))
    ax.yaxis.label.set_fontsize(style.size('label_size'))
    if style.show_grid:
        ax.grid(True, alpha=.25)
    else:
        ax.grid(False, which='both')
    for spine in ax.spines.values():
        spine.set_visible(style.show_frame)
        spine.set_linewidth(style.frame_linewidth)


def colorbar_display_label(field, *, percent=True, label=None, labels=None):
    """Unit-only display labels, separate from descriptive saved-field metadata.

    An explicit string (including '') overrides the per-field mapping. A missing
    or None mapping entry uses the unit default. This never changes field values.
    """
    if labels is not None and not isinstance(labels, Mapping):
        raise TypeError('colorbar_labels must map field names to text or None')
    value = label if label is not None else (labels or {}).get(field)
    if value is not None:
        if not isinstance(value, str):
            raise TypeError('colorbar labels must be strings or None')
        return value
    if field in ('M', 'PI', 'Z', 'R'):
        return 'mol/m³'
    if field == 'T':
        return 'K'
    if field == 'conversion':
        return '%' if percent else 'fraction'
    return ''  # RI and correlation values are dimensionless.


def _colorbar_tick_spec(low, high, number_format=None, *, warn=True):
    """Return stable tick positions and a no-offset formatter."""
    if not np.isfinite([low, high]).all() or high <= low:
        raise ValueError('Colorbar limits must be finite and increasing')
    ticks = np.array((low, low/2.0 + high/2.0, high), dtype=float)
    if number_format is None:
        precision = 4
        for precision in range(4, 18):
            if len({format(float(t), f'.{precision}g') for t in ticks}) == len(np.unique(ticks)):
                break
        def format_tick(value, position=None):
            text = format(float(value), f'.{precision}g')
            return '0' if text == '-0' else text
    else:
        def format_tick(value, position=None):
            return number_format % float(value)
        if warn and len({format_tick(t) for t in ticks}) < len(np.unique(ticks)):
            warnings.warn('colorbar_format rounds different ticks to identical labels; '
                          'use more digits or colorbar_format=None.', UserWarning, stacklevel=3)
    return ticks, format_tick


def colorbar_text_width_inches(low, high, label, style):
    """Reserve space for the actual numeric strings/font, including small R.

    Measurement is in typographic points and does not depend on display/export
    DPI. Width is additional to the existing physical bar width and image gap.
    No full image or simulation array is read to make this measurement.
    """
    from matplotlib.textpath import TextPath
    width = 0.0
    if style.show_colorbar_ticks:
        ticks, formatter = _colorbar_tick_spec(low, high, style.colorbar_format, warn=False)
        prop = font_manager.FontProperties(
            family=resolve_font_family(style.colorbar_tick_font_family or style.font_family),
            size=style.size('colorbar_tick_size'))
        # The ascent/descent from TextPath excludes whitespace; reserve a small
        # additional fraction of one glyph to accommodate backend differences.
        widths = [TextPath((0, 0), formatter(t), prop=prop).get_extents().width for t in ticks]
        width += (max(widths) + .20*style.size('colorbar_tick_size')
                  + style.colorbar_tick_pad_points + 3.5)/72.
    if style.show_colorbar_label and label:
        # The y-label is rotated; its line height, not its text length, uses
        # horizontal space. Multiple lines are included in this allowance.
        width += (style.size('colorbar_label_size')*1.3*(label.count('\n')+1)
                  + style.colorbar_label_pad_points)/72.
    return width


def configure_colorbar(colorbar, style=None, *, label=''):
    """Three physical values only: min, (min + max)/2, max; no minor ticks.

    The range is the final displayed normalization, not the raw whole-volume
    extrema. A tick includes its exponent when needed (e.g. 2e-6), so there is
    no fourth offset/multiplier annotation. This also keeps close RI values
    distinguishable. Calling code still owns the colorbar's placement.
    """
    style = resolve_style(style)
    ticks, format_tick = _colorbar_tick_spec(float(colorbar.vmin), float(colorbar.vmax),
                                            style.colorbar_format)
    colorbar.locator = FixedLocator(ticks if style.show_colorbar_ticks else [])
    colorbar.formatter = FuncFormatter(format_tick)
    colorbar.update_ticks()
    colorbar.minorticks_off()
    colorbar.ax.xaxis.set_minor_locator(NullLocator())
    colorbar.ax.yaxis.set_minor_locator(NullLocator())
    colorbar.set_label(label if style.show_colorbar_label else '',
                       labelpad=style.colorbar_label_pad_points)
    colorbar.outline.set_linewidth(style.frame_linewidth)
    style_axes(colorbar.ax, style, colorbar=True)
    colorbar._tvpsim_display_ticks = ticks.copy()
    return colorbar


class ImageColorbarLocator:
    """Anchor to the displayed image box on every render, resize and export."""
    def __init__(self, image_axes, style):
        self.image_axes, self.style = image_axes, style

    def __call__(self, axes, renderer):
        box = self.image_axes.get_position()
        width = self.image_axes.figure.get_size_inches()[0]
        s = self.style
        height = box.height * s.colorbar_height
        return Bbox.from_bounds(box.x1 + s.colorbar_pad_inches/width,
                                box.y0 + (box.height-height)/2,
                                s.colorbar_width_inches/width, height)


def save_figure(figure, filename, *, formats=('png', 'svg'), dpi=600,
                            transparent=False, svg_fonttype='path', overwrite=False,
                            pad_inches=0.03):
    """Save a figure in one or more formats. SVG text can use paths or editable text."""
    if not formats or isinstance(formats, str):
        raise ValueError("formats must be a tuple, e.g. ('png', 'svg')")
    formats = tuple(str(ext).lower().lstrip('.') for ext in formats)
    if len(set(formats)) != len(formats) or not set(formats) <= {'png', 'svg', 'pdf', 'tif', 'tiff'}:
        raise ValueError('Choose unique formats from png, svg, pdf, tif, tiff')
    if not isinstance(dpi, (int, float)) or not math.isfinite(dpi) or dpi <= 0:
        raise ValueError('dpi must be positive')
    if svg_fonttype not in ('path', 'none'):
        raise ValueError("svg_fonttype must be 'path' or 'none'")
    if not math.isfinite(pad_inches) or pad_inches < 0:
        raise ValueError('pad_inches must be nonnegative')
    base = Path(filename).expanduser()
    # Do not treat a decimal time in the stem (e.g. t_35.025s) as an extension.
    if base.suffix.lower().lstrip('.') in {'png', 'svg', 'pdf', 'tif', 'tiff'}:
        base = base.with_suffix('')
    paths = [base.parent/(base.name+'.'+ext) for ext in formats]
    if not overwrite:
        existing = [str(p) for p in paths if p.exists()]
        if existing:
            raise FileExistsError('Figure export already exists: '+', '.join(existing))
    base.parent.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context({'svg.fonttype': svg_fonttype, 'pdf.fonttype': 42,
                         'font.family': [getattr(figure, '_tvpsim_font_family', 'serif')],
                         'mathtext.fontset': 'stix'}):
        for path in paths:
            figure.savefig(path, dpi=dpi, bbox_inches='tight', pad_inches=pad_inches,
                           transparent=transparent)
    return paths


# Preserve imports used by existing plotting scripts.
PublicationStyle = FigureStyle
save_publication_figure = save_figure
