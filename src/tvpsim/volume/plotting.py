"""Slice timelines and regional conversion statistics."""
from collections.abc import Mapping
from dataclasses import asdict
from copy import deepcopy
import warnings
from .ri import RefractiveIndexModel
from matplotlib.colors import Colormap
import numpy as np
import matplotlib.pyplot as plt
from .publication import (PublicationStyle, resolve_style, style_context, style_axes,
                          resolve_font_family, ImageColorbarLocator, save_publication_figure,
                          configure_colorbar, colorbar_display_label, colorbar_text_width_inches)


def _field_style(field, *, cmap=None, cmaps=None, limits=None, field_limits=None):
    """Resolve per-field display settings without modifying simulation arrays.

    Explicit ``cmap`` / ``limits`` override their respective mapping entries.
    Missing entries or None retain the default colormap / automatic limits.
    Limits are in displayed units: percent for conversion when percent=True,
    Kelvin for temperature, and mol/m^3 for species.
    """
    for name, value in (("cmaps", cmaps), ("field_limits", field_limits)):
        if value is not None and not isinstance(value, Mapping):
            raise TypeError(f"{name} must map field names to display settings")
    selected_cmap = cmap if cmap is not None else (cmaps or {}).get(field)
    if selected_cmap is not None:
        if not isinstance(selected_cmap, (str, Colormap)):
            raise TypeError(f"Colormap for {field!r} must be a name or Colormap object")
        try:
            selected_cmap = plt.get_cmap(selected_cmap)
        except ValueError as exc:
            raise ValueError(f"Invalid colormap for {field!r}: {selected_cmap!r}") from exc
    selected_limits = limits if limits is not None else (field_limits or {}).get(field)
    if selected_limits is not None:
        values = np.asarray(selected_limits, dtype=float)
        if values.shape != (2,) or not np.isfinite(values).all() or values[0] >= values[1]:
            raise ValueError(f"limits for {field!r} must be two finite increasing values")
        selected_limits = tuple(map(float, values))
    return selected_cmap, selected_limits


def _light_phase(result, time_s):
    """Display-only shutter labels; raw simulation times are never shifted."""
    stop = result.metadata.get("optical_input", {}).get("light_end_s")
    if stop is None:
        return ""
    delta = float(time_s) - float(stop)
    if abs(delta) <= 1e-9:
        return " (light off)"
    if delta > 0.:
        return f" (dark +{delta:g} s)"
    return ""


def _slice(volume,axis,index):
    k='zyx'.index(axis)
    selection=[slice(None)]*3;selection[k]=int(index)
    return np.asarray(volume[tuple(selection)])



def _display_plane(result, field, snapshot, axis, index, percent, ri_model=None):
    """Read a saved plane, applying an optional RI model to fractional conversion."""
    if field == 'refractive_index' and ri_model is not None:
        if not isinstance(ri_model, RefractiveIndexModel):
            raise TypeError('ri_model must be a RefractiveIndexModel or None')
        if 'conversion' not in result.fields:
            raise ValueError(
                'Recomputing RI for visualization requires saved conversion fractions '
                '(conversion.npy). A saved refractive_index.npy alone cannot identify '
                'conversion at another wavelength. Use RI_SOURCE="saved" to show that '
                'original field, or load the corresponding saved conversion history.'
            )
        x = _slice(result['conversion'][snapshot], axis, index)
        if x.dtype.kind not in 'fiu' or not x.size:
            raise ValueError('Expected a nonempty numeric conversion slice.')
        low, high = float(x.min()), float(x.max())
        if not np.isfinite((low, high)).all() or low < -1e-6 or high > 1.0 + 1e-6:
            raise ValueError('Saved conversion must contain finite fractions in [0, 1].')
        if ri_model.valid_conversion_range is not None:
            vlow, vhigh = ri_model.valid_conversion_range
            if low < vlow or high > vhigh:
                warnings.warn('RI visualization extrapolates outside the declared '
                              'fractional-conversion calibration range; values are not clipped.',
                              RuntimeWarning, stacklevel=3)
        return ri_model.evaluate(x, dtype='float64')
    scale = 100. if field == 'conversion' and percent else 1.
    return _slice(result[field][snapshot], axis, index)*scale


def _attach_ri_display_record(fig, result, field, ri_model, *, axis, index):
    """Attach the displayed optical relation and slice selection to the figure."""
    if field != 'refractive_index':
        return
    model = (asdict(ri_model) if ri_model is not None else
             deepcopy(result.metadata.get('refractive_index_model')))
    fig._tvpsim_ri_visualization = {
        'schema': 'tvpsim.ri_visualization/1',
        'source_field': 'conversion' if ri_model is not None else 'refractive_index',
        'source_result': str(result.directory) if result.directory is not None else None,
        'ri_source': 'conversion' if ri_model is not None else 'saved',
        'model': model,
        'formula': 'n = a*X**2 + b*X + c' if ri_model is not None else None,
        'input_conversion_units': 'fraction' if ri_model is not None else None,
        'wavelength_does_not_automatically_change_coefficients': True,
        'times_s': [float(t) for t in fig._tvpsim_times_s],
        'slice_axis': axis,
        'slice_index': int(index),
        'display_time_offset_s': fig._tvpsim_display_time_offset_s,
        'flip_horizontal': fig._tvpsim_flip_horizontal,
        'flip_vertical': fig._tvpsim_flip_vertical,
        'color_limits': [float(v) for v in fig._tvpsim_image_axes[0].images[0].get_clim()],
        'source_arrays_modified': False,
        'full_volume_ri_recalculated': False,
    }


def _timeline_data(result, field, times_s, axis, index, percent, ri_model=None):
    if axis not in ('z', 'y', 'x'):
        raise ValueError('axis is z, y or x')
    times = np.asarray(result.times_s if times_s is None else times_s, dtype=float)
    if (times.ndim != 1 or not len(times) or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0)):
        raise ValueError('Timeline times must be nonempty and strictly increasing')
    ids = []
    for t in times:
        hits = np.flatnonzero(np.isclose(result.times_s, t, rtol=0., atol=1e-9))
        if len(hits) != 1:
            raise ValueError(f't={t:g} s was not saved; available {result.times_s}')
        ids.append(int(hits[0]))
    k = 'zyx'.index(axis)
    shape = result.grid.shape_zyx
    index = shape[k]//2 if index is None else index
    if isinstance(index, bool) or int(index) != index or not 0 <= index < shape[k]:
        raise IndexError('Slice index out of range')
    index = int(index)
    # Map after slicing: never allocate a complete RI volume/history to plot it.
    planes = [_display_plane(result, field, i, axis, index, percent, ri_model) for i in ids]
    vertical, horizontal = [j for j in range(3) if j != k]
    origin, spacing = result.grid.origin_zyx_m, result.grid.spacing_zyx_m
    extent = [origin[horizontal]*1e3, (origin[horizontal]+spacing[horizontal]*shape[horizontal])*1e3,
              origin[vertical]*1e3, (origin[vertical]+spacing[vertical]*shape[vertical])*1e3]
    return times, planes, index, vertical, horizontal, extent


def _plane_limits(planes, limits):
    if limits is not None:
        return limits
    low, high = float('inf'), float('-inf')
    for plane in planes:
        finite = plane[np.isfinite(plane)]
        if finite.size:
            low, high = min(low, float(finite.min())), max(high, float(finite.max()))
    if not np.isfinite([low, high]).all():
        raise ValueError('Selected planes contain no finite values')
    if low == high:
        high = low + max(abs(low)*1e-6, 1e-8)
    return low, high


def _render_planes(result, field, times, planes, index, vertical, horizontal,
                   extent, *, axis, target_mask, cmap, limits, percent, style,
                   figure_title, field_titles, colorbar_label, time_offset_s,
                   show_location, flip_horizontal, flip_vertical, colorbar_labels=None):
    if field_titles is not None and not isinstance(field_titles, Mapping):
        raise TypeError('field_titles must map field names to figure titles')
    if figure_title is None:
        figure_title = (field_titles or {}).get(field)
    if figure_title is not None and not isinstance(figure_title, str):
        raise TypeError('figure_title must be a string or None')
    if show_location:
        location = result.grid.centres_m(axis)[index]*1e3
        figure_title = ((figure_title+' | ') if figure_title else '') + f'{axis} = {location:.4g} mm'
    contour = None
    if target_mask is not None:
        target = np.asarray(target_mask)
        if target.shape != result.grid.shape_zyx:
            raise ValueError('Target contour must share the grid')
        contour = _slice(target, axis, index)
    low, high = _plane_limits(planes, limits)
    label = colorbar_display_label(field, percent=percent, label=colorbar_label, labels=colorbar_labels)
    # Explicit image geometry prevents aspect-ratio shrinkage from inflating
    # colorbars and gaps. The requested physical aspect is never distorted.
    ratio = (extent[3]-extent[2])/(extent[1]-extent[0])
    width = style.panel_width_inches
    if style.panel_height_inches is not None:
        width = min(width, style.panel_height_inches/ratio)
    height = width*ratio
    left = .08 + (.30 if style.show_ticks else 0.) + (.25 if style.show_axis_labels else 0.)
    bottom = .07 + (.26 if style.show_ticks else 0.) + (.25 if style.show_axis_labels else 0.)
    if style.show_colorbar and style.show_colorbar_ticks:
        bottom = max(bottom, style.size('colorbar_tick_size')/144.+.05)
    headers = []
    for t in times:
        header = style.time_format.format(time=t+time_offset_s, simulation_time=t)
        if style.show_light_phase:
            header += _light_phase(result, t)
        headers.append(header if style.show_times else '')
    header_lines = max((h.count('\n')+1 if h else 0) for h in headers)
    headroom = .08 + (style.time_pad_points + header_lines*style.size('time_size')*1.25)/72. if header_lines else .08
    title_height = ((figure_title.count('\n')+1)*style.size('title_size')*1.3/72.
                    + style.figure_title_pad_inches) if figure_title else 0.
    right = .08
    if style.show_colorbar:
        right += style.colorbar_pad_inches + style.colorbar_width_inches
        right += colorbar_text_width_inches(low, high, label, style)
        headroom = max(headroom, style.size('colorbar_tick_size')/144.+.06
                       if style.show_colorbar_ticks else .08)
    figure_width = left + len(planes)*width + (len(planes)-1)*style.panel_gap_inches + right
    figure_height = bottom + height + headroom + title_height
    with style_context(style):
        fig = plt.figure(figsize=(figure_width, figure_height))
        axes = []
        for j, (plane, header) in enumerate(zip(planes, headers)):
            x = left + j*(width+style.panel_gap_inches)
            ax = fig.add_axes([x/figure_width, bottom/figure_height,
                               width/figure_width, height/figure_height])
            image = ax.imshow(plane, origin='lower', extent=extent, vmin=low, vmax=high,
                              interpolation='nearest', aspect='equal', cmap=cmap)
            if contour is not None and contour.any() and not contour.all():
                ax.contour(result.grid.centres_m(horizontal)*1e3, result.grid.centres_m(vertical)*1e3,
                           contour, levels=[.5], linewidths=.7)
            # Reverse the view, not the field: images, contours and any other
            # data-coordinate overlays stay registered. Physical tick values
            # reverse with the view; colorbars and time order do not.
            if flip_horizontal:
                ax.set_xlim(extent[1], extent[0])
            if flip_vertical:
                ax.set_ylim(extent[3], extent[2])
            if style.show_axis_labels:
                ax.set_xlabel(f'{"zyx"[horizontal]} (mm)')
                if j == 0:
                    ax.set_ylabel(f'{"zyx"[vertical]} (mm)')
            ax.set_title(header, fontsize=style.size('time_size'), pad=style.time_pad_points)
            style_axes(ax, style)
            if j > 0:
                ax.tick_params(labelleft=False)
                ax.yaxis.get_offset_text().set_visible(False)
            axes.append(ax)
        cbar = None
        if style.show_colorbar:
            cax = fig.add_axes([.9, .1, .01, .8])  # locator resolves the actual image box at draw time
            cax.set_axes_locator(ImageColorbarLocator(axes[-1], style))
            cbar = fig.colorbar(image, cax=cax)
            cbar.ax.set_box_aspect(None)
            configure_colorbar(cbar, style, label=label)
        if figure_title:
            xmid = (left+(len(planes)*width+(len(planes)-1)*style.panel_gap_inches)/2)/figure_width
            fig.suptitle(figure_title, x=xmid, y=(figure_height-.04)/figure_height,
                         va='top', fontsize=style.size('title_size'))
        # Small display provenance, not attached to or written into raw arrays.
        fig._tvpsim_font_family = resolve_font_family(style.font_family)
        fig._tvpsim_style = style
        fig._tvpsim_image_axes = axes
        fig._tvpsim_colorbar = cbar
        fig._tvpsim_field = field
        fig._tvpsim_times_s = np.array(times, copy=True)
        fig._tvpsim_display_time_offset_s = float(time_offset_s)
        fig._tvpsim_flip_horizontal = bool(flip_horizontal)
        fig._tvpsim_flip_vertical = bool(flip_vertical)
    return fig


def plot_slice_timeline(result, field='conversion', *, times_s=None, axis='z', index=None,
                        target_mask=None, limits=None, percent=True, show=True, cmap=None,
                        time_offset_s=0., panel_width=None, cmaps=None, field_limits=None,
                        show_light_phase=None, style=None, figure_title=None,
                        field_titles=None, colorbar_label=None, colorbar_labels=None, show_location=False,
                        flip_horizontal=False, flip_vertical=False, ri_model=None,
                        **display_settings):
    """Horizontal slice timeline with shared physical scale and limits.

    Default: Times New Roman (reported serif fallback), time headers only,
    no x/y labels, ticks, grid or descriptive title. Supply ``style`` or direct
    FigureStyle keywords. ``figure_title`` / ``field_titles`` explicitly
    enable a descriptive heading. A colorbar of height 1 matches the image,
    excluding headers/labels. Ticks are the displayed minimum, midpoint and
    maximum only. Concentration labels are mol/m³, temperature is K; labels
    are editable via colorbar_labels or an explicit colorbar_label. Only
    requested 2D planes leave mapped arrays.

    For field='refractive_index', an explicit ``ri_model=RefractiveIndexModel(...)``
    evaluates n=a*X**2+b*X+c from saved fractional conversion planes, even when
    refractive_index.npy already exists. None preserves the saved RI unchanged.
    Wavelength is the relation's label; it does not automatically fit/adjust
    the coefficients or change illumination/kinetics. Other fields ignore ri_model.

    ``flip_horizontal`` mirrors left/right and ``flip_vertical`` mirrors
    top/bottom in the selected display plane (z: XY, y: XZ, x: YZ). Both
    default to False. Physical coordinate axes reverse with the view, so target
    contours and other data-coordinate overlays remain registered. Stored NPY
    fields, interpolation, time order and colorbar direction are unchanged.
    """
    for name, value in (("flip_horizontal", flip_horizontal), ("flip_vertical", flip_vertical)):
        if not isinstance(value, (bool, np.bool_)):
            raise TypeError(f'{name} must be True or False')
    if not np.isfinite(time_offset_s):
        raise ValueError('time_offset_s must be finite')
    if panel_width is not None:
        display_settings['panel_width_inches'] = panel_width
    if show_light_phase is not None:
        display_settings['show_light_phase'] = show_light_phase
    style = resolve_style(style, **display_settings)
    cmap, limits = _field_style(field, cmap=cmap, cmaps=cmaps, limits=limits, field_limits=field_limits)
    times, planes, index, vertical, horizontal, extent = _timeline_data(
        result, field, times_s, axis, index, percent, ri_model)
    fig = _render_planes(result, field, times, planes, index, vertical, horizontal, extent,
        axis=axis, target_mask=target_mask, cmap=cmap, limits=limits, percent=percent,
        style=style, figure_title=figure_title, field_titles=field_titles,
        colorbar_label=colorbar_label, time_offset_s=time_offset_s, show_location=show_location,
        flip_horizontal=flip_horizontal, flip_vertical=flip_vertical, colorbar_labels=colorbar_labels)
    _attach_ri_display_record(fig, result, field, ri_model, axis=axis, index=index)
    if show:
        plt.show()
    return fig


def plot_slice(result, field='conversion', *, time_s=None, snapshot=None, axis='z', index=None,
               target_mask=None, limits=None, percent=True, show=True, cmap=None,
               cmaps=None, field_limits=None, ri_model=None, **kwargs):
    """A single slice with an aspect-matched colorbar.

    A requested time must match a saved time. Automatic limits span all saved
    slices of this field at this location.
    flip_horizontal/flip_vertical and ri_model are forwarded to plot_slice_timeline.
    """
    if snapshot is not None and time_s is not None:
        raise ValueError('Select time_s or snapshot, not both')
    if snapshot is not None:
        if isinstance(snapshot, bool) or int(snapshot) != snapshot or not 0 <= snapshot < len(result.times_s):
            raise IndexError('Invalid snapshot')
        time_s = result.times_s[int(snapshot)]
    if time_s is None:
        time_s = result.times_s[-1]
    cmap, limits = _field_style(field, cmap=cmap, cmaps=cmaps, limits=limits, field_limits=field_limits)
    if limits is None:
        # Plane-by-plane reductions, not a whole-stack conversion/copy.
        k = 'zyx'.index(axis) if axis in ('z', 'y', 'x') else -1
        if k < 0:
            raise ValueError('axis is z, y or x')
        idx = result.grid.shape_zyx[k]//2 if index is None else index
        _timeline_data(result, field, (time_s,), axis, idx, percent, ri_model)  # validate first
        limits = _plane_limits((_display_plane(result, field, i, axis, idx, percent, ri_model)
                                for i in range(len(result.times_s))), None)
    return plot_slice_timeline(result, field, times_s=(time_s,), axis=axis, index=index,
        target_mask=target_mask, limits=limits, percent=percent, show=show, cmap=cmap,
        ri_model=ri_model, **kwargs)


def plot_slice_history(result, field='conversion', *, times_s=None, **kwargs):
    """Plot a horizontal timeline of saved slices."""
    return plot_slice_timeline(result, field, times_s=times_s, **kwargs)


def save_slice_frames(result, directory, field='conversion', *, times_s=None,
                      axis='z', index=None, percent=True, limits=None, field_limits=None,
                      base_name=None, formats=('png', 'svg'), dpi=600, transparent=False,
                      svg_fonttype='path', overwrite=False, ri_model=None, **plot_settings):
    """Export individual frames with one common color range across chosen times.

    Raw fields are never written. Figures are closed after each export. Set
    show_times=False to omit time headers; filenames always retain physical time.
    flip_horizontal/flip_vertical affect every exported image, not the raw fields.
    ri_model uses the same on-demand conversion-to-RI relation as the timeline.
    """
    from pathlib import Path
    if base_name is not None and (not isinstance(base_name, str) or Path(base_name).name != base_name):
        raise ValueError('base_name must be a filename stem, not a directory')
    _, limits = _field_style(field, limits=limits, field_limits=field_limits)
    times, planes, _, _, _, _ = _timeline_data(result, field, times_s, axis, index, percent, ri_model)
    limits = _plane_limits(planes, limits)
    del planes
    plot_settings.pop('show', None)
    paths = []
    for t in times:
        fig = plot_slice_timeline(result, field, times_s=(t,), axis=axis, index=index,
                                  percent=percent, limits=limits, show=False, ri_model=ri_model, **plot_settings)
        try:
            # Positional formatting retains enough digits to disambiguate close times.
            tag = np.format_float_positional(float(t), unique=True, trim='-')
            stem = Path(directory)/f'{base_name or field}_t_{tag}s'
            paths.extend(save_publication_figure(fig, stem, formats=formats, dpi=dpi,
                transparent=transparent, svg_fonttype=svg_fonttype, overwrite=overwrite))
        finally:
            plt.close(fig)
    return paths


def _resin_mask(result):
    mask=getattr(result,'resin_mask',None)
    if mask is not None:return np.asarray(mask,dtype=bool)
    if result.directory is not None and (result.directory/'resin_mask.npy').exists():
        return np.load(result.directory/'resin_mask.npy',allow_pickle=False).astype(bool)
    return np.ones(result.grid.shape_zyx,bool)


def conversion_summary(result,target_mask=None,*,gel_threshold=None):
    """Sparse, full-region means/percentiles; not per-timestep output or a fitted onset."""
    import pandas as pd
    masks={'domain':np.ones(result.grid.shape_zyx,dtype=bool)}
    if target_mask is not None:
        target=np.asarray(target_mask,dtype=bool)
        if target.shape!=result.grid.shape_zyx:raise ValueError('Target shape mismatch')
        masks={'in_part':target,'out_of_part':~target}
    resin=_resin_mask(result);masks={k:v&resin for k,v in masks.items()}
    if gel_threshold is not None and (not np.isfinite(gel_threshold) or not 0<gel_threshold<1):raise ValueError('gel_threshold is a conversion fraction in (0,1)')
    records=[]
    for t,x in zip(result.times_s,result.conversion):
        row={'time_s':float(t)}
        for key,mask in masks.items():
            if mask.any():
                v=x[mask]*100.
                row[key+'_mean_percent']=float(v.mean(dtype=np.float64));row[key+'_p90_percent']=float(np.percentile(v,90))
                if gel_threshold is not None:row[key+'_above_threshold_fraction']=float(np.mean(v>=100.*gel_threshold))
        if gel_threshold is not None and target_mask is not None:
            cured=(np.asarray(x)>=gel_threshold)&resin;inside=masks['in_part'];outside=masks['out_of_part']
            n=int(inside.sum());tp=int((cured&inside).sum());fp=int((cured&outside).sum());fn=n-tp
            row['underprint_volume_over_target']=fn/n if n else np.nan
            row['overprint_volume_over_target']=fp/n if n else np.nan
            row['threshold_iou']=tp/(tp+fp+fn) if tp+fp+fn else np.nan
            row['threshold_conversion']=float(gel_threshold)
        records.append(row)
    return pd.DataFrame(records)


def plot_conversion_trace(result, target_mask=None, *, experimental_onset_s=None,
                          show=True, show_light_stop=True, style=None, figure_title=None,
                          show_legend=True, figsize=(7.2, 4.5),
                          show_axis_labels=True, show_ticks=True, **display_settings):
    """Plot regional conversion statistics at the saved simulation times.

    Line plots keep X/Y labels and numeric ticks by default, even when ``style``
    is shared with axis-free slice images. The explicit ``show_axis_labels`` and
    ``show_ticks`` arguments control this plot only; they do not mutate ``style``
    or affect any slice, timeline or frame export. Font, size, grid and other
    appearance settings still come from ``style`` and ``display_settings``.
    """
    style = resolve_style(style, show_axis_labels=show_axis_labels,
                          show_ticks=show_ticks, **display_settings)
    table = conversion_summary(result, target_mask)
    with style_context(style):
        fig, ax = plt.subplots(figsize=figsize)
        for name in table:
            if name.endswith('_mean_percent'):
                ax.plot(table.time_s, table[name], marker='o',
                        label=name.replace('_mean_percent','').replace('_',' '))
        stop = result.metadata.get('optical_input', {}).get('light_end_s')
        if show_light_stop and stop is not None and stop <= float(result.times_s[-1])+1e-9:
            ax.axvline(stop, linestyle='--', label=f'Projection off ({stop:g} s)')
        if experimental_onset_s is not None:
            ax.axvline(experimental_onset_s, linestyle=':', label='Experimental reference time')
        if style.show_axis_labels:
            ax.set(xlabel='Simulation time (s)', ylabel='Mean C=C conversion (%)')
        if figure_title:
            ax.set_title(figure_title, fontsize=style.size('title_size'))
        if show_legend:
            ax.legend(prop={'family': resolve_font_family(style.font_family), 'size': style.font_size})
        style_axes(ax, style)
        fig.tight_layout()
        fig._tvpsim_font_family = resolve_font_family(style.font_family)
    if show:
        plt.show()
    return fig, table


def conversion_onset_bracket(result,target_mask,*,threshold=.01,quantile=.9):
    """Bracket a conversion threshold crossing between saved states.

    Returns (last_below_s, first_at_or_above_s), or None if not reached. A
    sparse snapshot series supports a bracket, not an exact experimental onset.
    """
    target=np.asarray(target_mask,dtype=bool)
    if target.shape!=result.grid.shape_zyx or not target.any():raise ValueError('A nonempty matching target mask is required')
    if not 0<threshold<1 or not 0<=quantile<=1:raise ValueError('Invalid threshold/quantile')
    for j,x in enumerate(result.conversion):
        if np.quantile(x[target],quantile)>=threshold:
            return (None if j==0 else float(result.times_s[j-1]),float(result.times_s[j]))
    return None
