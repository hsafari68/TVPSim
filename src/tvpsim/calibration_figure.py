"""Plot measured and simulated FTIR conversion and export the figure."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import hashlib
import json
import math
import warnings

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.ticker import AutoMinorLocator, MultipleLocator


@dataclass(frozen=True)
class CalibrationFigureStyle:
    """Editable typography and drawing settings. Conversion is displayed in %.

    figsize_inches=(width, height) controls the complete canvas. An optional
    axes_box_aspect sets the height-to-width ratio of the plotting box.
    Marker size/edge width and all font sizes are in points. stats_position is
    in axes fractions, independent of the chosen numeric limits.
    """
    font_family: str = 'Times New Roman'
    font_size: float = 18.0
    label_size: float = 20.0
    tick_size: float = 18.0
    legend_size: float = 17.0
    title_size: float = 20.0
    statistics_size: float = 17.0
    figsize_inches: tuple = (7.0, 5.4)
    display_dpi: float = 150.0
    axes_box_aspect: float | None = None
    # left, bottom, right, top: fixed fractional margins preserve output size.
    margins: tuple = (0.17, 0.17, 0.97, 0.96)
    auto_layout: bool = True  # expand margins as needed to keep text inside canvas
    text_color: object = 'black'
    background_color: object = 'white'
    axes_color: object = 'black'
    spine_width: float = 1.0
    show_top_spine: bool = False
    show_right_spine: bool = False
    xlabel: str = 'Time (s)'
    ylabel: str = 'Conversion (%)'
    title: str | None = None
    label_pad: float = 8.0
    title_pad: float = 10.0
    x_limits_s: tuple | None = None
    y_limits_percent: tuple | None = None
    x_major_step: float | None = None
    y_major_step: float | None = None
    minor_ticks: bool = True
    minor_subdivisions: int = 5
    tick_direction: str = 'in'
    major_tick_length: float = 6.0
    minor_tick_length: float = 3.0
    tick_width: float = 1.0
    show_grid: bool = False
    grid_color: object = '#dddddd'
    fit_label: str = 'Model fit'
    fit_color: object = '#1f3e65'
    fit_linewidth: float = 2.8
    fit_linestyle: object = '-'
    experiment_label: str = 'FTIR experiment'
    experiment_marker: object = 'o'
    experiment_marker_size: float = 8.0
    experiment_marker_facecolor: object = 'white'
    experiment_marker_edgecolor: object = '#c92317'
    experiment_marker_edgewidth: float = 1.6
    show_errorbars: bool = True  # Show measured standard deviations when available.
    errorbar_color: object = '#c92317'
    errorbar_width: float = 1.0
    errorbar_capsize: float = 2.0
    show_legend: bool = True
    legend_location: str = 'upper left'
    legend_frame: bool = False
    legend_title: str | None = None
    show_statistics: bool = True
    show_r_squared: bool = True
    show_rmse: bool = True
    statistics_position: tuple = (0.97, 0.07)
    statistics_ha: str = 'right'
    statistics_va: str = 'bottom'
    r_squared_decimals: int = 4
    rmse_decimals: int = 3

    def validate(self):
        for name in ('font_family', 'xlabel', 'ylabel', 'fit_label', 'experiment_label'):
            if not isinstance(getattr(self, name), str):
                raise TypeError(f'{name} must be a string')
        if not self.font_family.strip():
            raise ValueError('font_family must not be empty')
        for name in ('title', 'legend_title'):
            if getattr(self, name) is not None and not isinstance(getattr(self, name), str):
                raise TypeError(f'{name} must be a string or None')
        for name in ('font_size', 'label_size', 'tick_size', 'legend_size', 'title_size',
                     'statistics_size', 'display_dpi', 'spine_width', 'fit_linewidth',
                     'experiment_marker_size', 'tick_width', 'errorbar_width'):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be positive and finite')
        for name in ('label_pad', 'title_pad', 'major_tick_length', 'minor_tick_length',
                     'experiment_marker_edgewidth', 'errorbar_capsize'):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be nonnegative and finite')
        size = np.asarray(self.figsize_inches, float)
        if size.shape != (2,) or not np.isfinite(size).all() or np.any(size <= 0):
            raise ValueError('figsize_inches must be a positive finite (width, height)')
        margins = np.asarray(self.margins, float)
        if (margins.shape != (4,) or not np.isfinite(margins).all()
                or not 0 <= margins[0] < margins[2] <= 1
                or not 0 <= margins[1] < margins[3] <= 1):
            raise ValueError('margins must be (left, bottom, right, top) in [0, 1]')
        for name in ('axes_box_aspect', 'x_major_step', 'y_major_step'):
            value = getattr(self, name)
            if value is not None and (isinstance(value, (bool, np.bool_))
                                      or not np.isfinite(value) or value <= 0):
                raise ValueError(f'{name} must be positive and finite, or None')
        for name in ('x_limits_s', 'y_limits_percent'):
            value = getattr(self, name)
            if value is not None:
                limits = np.asarray(value, float)
                if limits.shape != (2,) or not np.isfinite(limits).all() or limits[0] >= limits[1]:
                    raise ValueError(f'{name} must contain two finite increasing limits')
        for name in ('minor_subdivisions', 'r_squared_decimals', 'rmse_decimals'):
            value = getattr(self, name)
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
                    or value < (1 if name == 'minor_subdivisions' else 0)
                    or value > 15):
                raise ValueError(f'{name} must be an integer in the supported range (up to 15)')
        for name in ('auto_layout', 'show_top_spine', 'show_right_spine', 'minor_ticks', 'show_grid',
                     'show_errorbars', 'show_legend', 'legend_frame', 'show_statistics',
                     'show_r_squared', 'show_rmse'):
            if not isinstance(getattr(self, name), (bool, np.bool_)):
                raise TypeError(f'{name} must be True or False')
        if self.tick_direction not in ('in', 'out', 'inout'):
            raise ValueError('tick_direction must be in, out or inout')
        if self.statistics_ha not in ('left', 'center', 'right'):
            raise ValueError('statistics_ha must be left, center or right')
        if self.statistics_va not in ('top', 'center', 'bottom', 'baseline', 'center_baseline'):
            raise ValueError('Invalid statistics_va')
        position = np.asarray(self.statistics_position, float)
        if position.shape != (2,) or not np.isfinite(position).all() or np.any((position < 0) | (position > 1)):
            raise ValueError('statistics_position must contain two axes fractions in [0, 1]')
        for name in ('text_color', 'background_color', 'axes_color', 'grid_color',
                     'fit_color', 'experiment_marker_facecolor', 'experiment_marker_edgecolor',
                     'errorbar_color'):
            to_rgba(getattr(self, name))
        MarkerStyle(self.experiment_marker)
        Line2D([], [], linestyle=self.fit_linestyle)  # validate without creating a figure
        return self


def _resolved_font(requested):
    """Use installed font only; report a named serif fallback when unavailable."""
    try:
        path = font_manager.findfont(font_manager.FontProperties(family=requested),
                                     fallback_to_default=False)
        return font_manager.FontProperties(fname=path).get_name()
    except ValueError:
        for fallback in ('Liberation Serif', 'DejaVu Serif'):
            try:
                path = font_manager.findfont(font_manager.FontProperties(family=fallback),
                                             fallback_to_default=False)
                resolved = font_manager.FontProperties(fname=path).get_name()
                warnings.warn(f'Font {requested!r} is not installed; using {resolved!r} for this figure.',
                              UserWarning, stacklevel=3)
                return resolved
            except ValueError:
                continue
        raise RuntimeError('No suitable installed font was found')


def _font_rc(style, family):
    return {
        'font.family': [family], 'font.size': style.font_size,
        'text.usetex': False, 'mathtext.fontset': 'custom', 'mathtext.rm': family,
        'mathtext.it': family + ':italic', 'mathtext.bf': family + ':bold',
        'mathtext.cal': family + ':italic',
        'mathtext.fallback': 'stix', 'figure.dpi': style.display_dpi,
        'axes.grid': False, 'axes.facecolor': style.background_color,
        'figure.facecolor': style.background_color, 'text.color': style.text_color,
        'axes.labelcolor': style.text_color, 'axes.edgecolor': style.axes_color,
        'xtick.color': style.axes_color, 'ytick.color': style.axes_color,
        'figure.autolayout': False, 'figure.constrained_layout.use': False,
    }


def _series(times, values, name):
    t, x = np.asarray(times, dtype=float), np.asarray(values, dtype=float)
    if (t.ndim != 1 or not t.size or x.shape != t.shape
            or not np.isfinite(t).all() or not np.isfinite(x).all()
            or np.any(np.diff(t) <= 0)):
        raise ValueError(f'{name} must contain matching finite 1D values and strictly increasing times')
    return t, x


def calibration_plot_statistics(data, simulation):
    """Return unweighted R² and RMSE at the experimental observation times.

    R² is dimensionless and is undefined (None) for a constant measured
    conversion. RMSE is expressed in percentage points.
    """
    t, y = _series(data.times_s, data.conversion, 'Experimental data')
    tp, p = _series(simulation.times_s, simulation.observed_conversion, 'Fit prediction')
    if t.shape != tp.shape or not np.allclose(t, tp, rtol=0., atol=1e-9):
        raise ValueError('Statistics require the final prediction at the experimental timestamps; '
                         'pass a dense display simulation as curve= instead')
    residual = p - y
    rss = float(np.dot(residual, residual))
    tss = 0. if np.all(y == y[0]) else float(np.sum((y - y.mean())**2))
    return {'n_observations': int(len(t)), 'r_squared': 1. - rss/tss if tss > 0 else None,
            'rmse_percentage_points': float(100*np.sqrt(rss/len(t))),
            'rss_conversion_fraction2': rss,
            'basis': 'Unweighted original fit residuals at all experimental timestamps; '
                     'not calculated from the display curve, axis limits, or optimizer loss.'}


def _fit_text_inside_canvas(fig, ax):
    # Preserve exact physical canvas size rather than using bbox_inches='tight'.
    # Caller margins are minimum reserves. Large fonts/titles may need more.
    for _ in range(4):
        fig.canvas.draw()
        bbox = ax.get_tightbbox(fig.canvas.get_renderer())
        width, height = fig.bbox.width, fig.bbox.height
        pad = 3.0
        extra = (max(0., pad-bbox.x0)/width, max(0., pad-bbox.y0)/height,
                 max(0., bbox.x1-width+pad)/width, max(0., bbox.y1-height+pad)/height)
        if max(extra) < 1e-5:
            break
        margins = fig.subplotpars
        left, bottom = margins.left+extra[0], margins.bottom+extra[1]
        right, top = margins.right-extra[2], margins.top-extra[3]
        if right-left < .1 or top-bottom < .1:
            raise ValueError('Fonts/labels are too large for this canvas; increase figsize_inches or reduce the font sizes')
        fig.subplots_adjust(left=left, bottom=bottom, right=right, top=top)


def plot_calibration_figure(data, simulation, *, curve=None, style=None, show=False):
    """Return a figure with the fitted curve and measured conversion.

    data and simulation use fractional conversion. An optional curve controls
    only the drawn line (usually an already computed dense forward solution).
    No interpolation, smoothing, fitting, time shift or solver call is performed.
    """
    if style is not None and not isinstance(style, CalibrationFigureStyle):
        raise TypeError('style must be CalibrationFigureStyle')
    style = (style or CalibrationFigureStyle()).validate()
    metrics = calibration_plot_statistics(data, simulation)
    t, y = _series(data.times_s, data.conversion, 'Experimental data')
    _, predicted = _series(simulation.times_s, simulation.observed_conversion, 'Fit prediction')
    plotted = simulation if curve is None else curve
    tc, yc = _series(plotted.times_s, plotted.observed_conversion, 'Display curve')
    if tc[0] > t[0]+1e-9 or tc[-1] < t[-1]-1e-9:
        raise ValueError('The display curve must cover the experimental time interval')
    sigma = getattr(data, 'sigma_conversion', None)
    if sigma is not None:
        sigma = np.asarray(sigma, float)
        if sigma.shape != y.shape or not np.isfinite(sigma).all() or np.any(sigma < 0):
            raise ValueError('Measurement uncertainties must be finite, nonnegative and match the observations')
    family = _resolved_font(style.font_family)
    with mpl.rc_context(_font_rc(style, family)):
        fig, ax = plt.subplots(figsize=style.figsize_inches, dpi=style.display_dpi)
        left, bottom, right, top = style.margins
        fig.subplots_adjust(left=left, bottom=bottom, right=right, top=top)
        line, = ax.plot(tc, 100*yc, color=style.fit_color, linewidth=style.fit_linewidth,
                        linestyle=style.fit_linestyle, label=style.fit_label, zorder=2)
        if style.show_errorbars and sigma is not None:
            ax.errorbar(t, 100*y, yerr=100*sigma, fmt='none', ecolor=style.errorbar_color,
                        elinewidth=style.errorbar_width, capsize=style.errorbar_capsize,
                        capthick=style.errorbar_width, zorder=2.5)
        points, = ax.plot(t, 100*y, linestyle='none', marker=style.experiment_marker,
                          markersize=style.experiment_marker_size,
                          markerfacecolor=style.experiment_marker_facecolor,
                          markeredgecolor=style.experiment_marker_edgecolor,
                          markeredgewidth=style.experiment_marker_edgewidth,
                          label=style.experiment_label, zorder=3)
        ax.set_xlabel(style.xlabel, fontsize=style.label_size, labelpad=style.label_pad)
        ax.set_ylabel(style.ylabel, fontsize=style.label_size, labelpad=style.label_pad)
        if style.title:
            ax.set_title(style.title, fontsize=style.title_size, pad=style.title_pad)
        for name, spine in ax.spines.items():
            spine.set_visible(name in ('left', 'bottom') or
                              (name == 'top' and style.show_top_spine) or
                              (name == 'right' and style.show_right_spine))
            spine.set_linewidth(style.spine_width)
            spine.set_edgecolor(style.axes_color)
        ax.tick_params(which='both', direction=style.tick_direction, labelsize=style.tick_size,
                       width=style.tick_width, bottom=True, left=True,
                       top=style.show_top_spine, right=style.show_right_spine,
                       labelbottom=True, labelleft=True)
        ax.tick_params(which='major', length=style.major_tick_length)
        ax.tick_params(which='minor', length=style.minor_tick_length)
        ax.minorticks_off()
        if style.minor_ticks:
            ax.xaxis.set_minor_locator(AutoMinorLocator(style.minor_subdivisions))
            ax.yaxis.set_minor_locator(AutoMinorLocator(style.minor_subdivisions))
        if style.x_major_step is not None:
            ax.xaxis.set_major_locator(MultipleLocator(style.x_major_step))
        if style.y_major_step is not None:
            ax.yaxis.set_major_locator(MultipleLocator(style.y_major_step))
        ax.margins(x=0.025, y=0.025)
        if style.x_limits_s is not None:
            ax.set_xlim(*style.x_limits_s)
        if style.y_limits_percent is not None:
            ax.set_ylim(*style.y_limits_percent)
        if style.axes_box_aspect is not None:
            ax.set_box_aspect(style.axes_box_aspect)
        ax.grid(False, which='both')
        if style.show_grid:
            ax.grid(True, which='major', color=style.grid_color, linewidth=.6)
            ax.set_axisbelow(True)
        if style.show_legend:
            legend = ax.legend(handles=[line, points], loc=style.legend_location,
                               frameon=style.legend_frame, title=style.legend_title,
                               prop={'family': family, 'size': style.legend_size},
                               borderaxespad=.5, handlelength=2.2,
                               labelcolor=style.text_color)
            legend.get_title().set_fontfamily(family)
            legend.get_title().set_fontsize(style.legend_size)
            legend.get_title().set_color(style.text_color)
        stat_lines = []
        if style.show_statistics:
            if style.show_r_squared:
                r2 = metrics['r_squared']
                value = 'undefined' if r2 is None else f'{r2:.{style.r_squared_decimals}f}'
                stat_lines.append(r'$R^2$ = ' + value)
            if style.show_rmse:
                stat_lines.append(f'RMSE = {metrics["rmse_percentage_points"]:.{style.rmse_decimals}f} pp')
        text = None
        if stat_lines:
            text = ax.text(*style.statistics_position, '\n'.join(stat_lines),
                           transform=ax.transAxes, ha=style.statistics_ha, va=style.statistics_va,
                           fontsize=style.statistics_size, color=style.text_color)
        fig._tvpsim_calibration_style = style
        fig._tvpsim_font_family = family
        fig._tvpsim_calibration_metrics = metrics
        fig._tvpsim_calibration_statistics_artist = text
        fig._tvpsim_calibration_data = dict(
            time_s=t.copy(), experiment_fraction=y.copy(), fit_fraction=predicted.copy(),
            sigma_fraction=None if sigma is None else sigma.copy(),
            curve_time_s=tc.copy(), curve_fraction=yc.copy(),
            source=str(getattr(data, 'source', 'in-memory')),
            source_sha256=getattr(data, 'source_sha256', None),
        )
        # Resolve text/mathtext while this figure's local style is active.
        if style.auto_layout:
            _fit_text_inside_canvas(fig, ax)
        fig.canvas.draw()
    if show:
        plt.show()
    return fig


@dataclass(frozen=True)
class CalibrationPlotCurve:
    """Prediction arrays only, for replotting without a forward solve."""
    times_s: np.ndarray
    observed_conversion: np.ndarray


def load_calibration_plot_data(path, *, case_index=0):
    """Read saved observations/predictions without refitting or simulating.

    The model line joins the saved predictions at the observation times.
    """
    from .data import FTIRData
    path = Path(path)
    stored = json.loads(path.read_text(encoding='utf-8'))
    if stored.get('schema') not in {'tvpsim.ftir.calibration/1', 'tvpsim.ftir.calibration/0.4.0'}:
        raise ValueError('Not a supported TVPSim calibration.json file')
    cases = stored.get('cases', [])
    if isinstance(case_index, bool) or not isinstance(case_index, (int, np.integer)) or not 0 <= case_index < len(cases):
        raise IndexError('case_index must identify a saved calibration case')
    c = cases[case_index]
    data = FTIRData(c['times_s'], c['conversion'], name=c.get('name', 'FTIR'),
                    sigma_conversion=c.get('sigma_conversion'),
                    source=c.get('source', str(path)), source_sha256=c.get('source_sha256'),
                    columns=c.get('columns', {}))
    curve = CalibrationPlotCurve(data.times_s.copy(), np.asarray(c['prediction'], float))
    calibration_plot_statistics(data, curve)
    return data, curve


def _json_value(value):
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def save_calibration_figure(fig, stem, *, formats=('png', 'svg', 'pdf'), dpi=600,
                                  transparent=False, svg_fonttype='path', overwrite=False,
                                  save_plot_data=True, calibration_file=None):
    """Save the figure and its optional CSV data and JSON metadata.

    Pass a filename stem without an extension. The canvas size in inches and
    the chosen dpi determine the raster dimensions. The default white
    background can be made transparent. SVG 'path' outlines text and
    'none' keeps editable text. PDF uses embedded TrueType text when available.
    Rendering completes in a staging directory before export. Use separate
    output directories when exporting figures concurrently.
    """
    from . import __version__
    if not hasattr(fig, '_tvpsim_calibration_style'):
        raise TypeError('Pass a figure returned by plot_calibration_figure')
    if isinstance(formats, str):
        raise TypeError('formats must be a tuple/list, for example ("png", "svg")')
    formats = tuple(str(f).lower().lstrip('.') for f in formats)
    if not formats or len(set(formats)) != len(formats) or any(f not in ('png', 'svg', 'pdf', 'tif', 'tiff') for f in formats):
        raise ValueError('Choose unique formats from png, svg, pdf, tif, tiff')
    if isinstance(dpi, (bool, np.bool_)) or not math.isfinite(dpi) or dpi <= 0:
        raise ValueError('dpi must be positive and finite')
    if svg_fonttype not in ('path', 'none'):
        raise ValueError('svg_fonttype must be path or none')
    for name, value in (('transparent', transparent), ('overwrite', overwrite), ('save_plot_data', save_plot_data)):
        if not isinstance(value, (bool, np.bool_)):
            raise TypeError(f'{name} must be True or False')
    stem = Path(stem)
    if stem.suffix.lower() in ('.png', '.svg', '.pdf', '.tif', '.tiff', '.json', '.csv'):
        raise ValueError('stem must omit the extension; select formats separately')
    if not stem.name:
        raise ValueError('A nonempty filename stem is required')
    names = [f'{stem.name}.{f}' for f in formats]
    if save_plot_data:
        names += [f'{stem.name}_points.csv', f'{stem.name}_curve.csv', f'{stem.name}_plot.json']
    paths = [stem.parent / n for n in names]
    if not overwrite:
        existing = [p for p in paths if p.exists()]
        if existing:
            raise FileExistsError(f'{existing[0]} already exists; choose another stem or overwrite=True')
    calibration = None
    if calibration_file is not None:
        calibration_path = Path(calibration_file)
        calibration = {'path': str(calibration_path.resolve()),
                       'sha256': hashlib.sha256(calibration_path.read_bytes()).hexdigest()}
    style = fig._tvpsim_calibration_style
    family = fig._tvpsim_font_family
    rc = _font_rc(style, family)
    rc.update({'svg.fonttype': svg_fonttype, 'pdf.fonttype': 42, 'ps.fonttype': 42,
               'savefig.bbox': None})
    stem.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.tvpsim-calibration-', dir=stem.parent) as temp:
        temp = Path(temp)
        with mpl.rc_context(rc):
            for fmt in formats:
                fig.savefig(temp / f'{stem.name}.{fmt}', format=fmt, dpi=dpi,
                            transparent=bool(transparent), bbox_inches=None,
                            facecolor='none' if transparent else style.background_color)
        if save_plot_data:
            d = fig._tvpsim_calibration_data
            headers = ['time_s', 'experiment_conversion_percent', 'fit_conversion_percent', 'residual_percentage_points']
            arrays = [d['time_s'], 100*d['experiment_fraction'], 100*d['fit_fraction'],
                      100*(d['fit_fraction']-d['experiment_fraction'])]
            if d['sigma_fraction'] is not None:
                headers.append('sigma_percentage_points'); arrays.append(100*d['sigma_fraction'])
            with (temp / f'{stem.name}_points.csv').open('w', newline='', encoding='utf-8') as stream:
                w = csv.writer(stream); w.writerow(headers); w.writerows(zip(*arrays))
            with (temp / f'{stem.name}_curve.csv').open('w', newline='', encoding='utf-8') as stream:
                w = csv.writer(stream); w.writerow(['time_s', 'model_conversion_percent'])
                w.writerows(zip(d['curve_time_s'], 100*d['curve_fraction']))
            metadata = {'schema': 'tvpsim.calibration_figure/1', 'tvpsim_version': __version__,
                        'style': _json_value(asdict(style)), 'resolved_font_family': family,
                        'metrics': fig._tvpsim_calibration_metrics,
                        'export': {'formats': formats, 'dpi': float(dpi), 'transparent': bool(transparent),
                                   'svg_fonttype': svg_fonttype, 'canvas_inches': fig.get_size_inches().tolist(),
                                   'tight_crop': False, 'actual_axes_box': list(fig.axes[0].get_position().bounds)},
                        'source': d['source'], 'source_sha256': d['source_sha256'],
                        'calibration_file': calibration,
                        'data_units': 'Saved CSV conversion values and residuals are in percent/percentage points.',
                        'display_curve': 'Supplied curve only; no added spline, smoothing, normalization or time shift.'}
            (temp / f'{stem.name}_plot.json').write_text(json.dumps(_json_value(metadata), indent=2,
                                                                  allow_nan=False), encoding='utf-8')
        for source, destination in zip([temp/n for n in names], paths):
            source.replace(destination)
    return paths
