"""Threshold saved conversion, extract triangle meshes, and render selected times.

Postprocessing only: no solver calls, no modification of input arrays, no
implicit temporal interpolation, no cropping by the design/target mask.
Optional dependencies (scikit-image and VTK) are imported only when used.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
import math
import warnings

import numpy as np

from .types import Grid3D
from .publication import resolve_style, style_context


@dataclass(frozen=True)
class BinaryConversionMesh:
    """Triangle mesh of a binary occupancy; vertices are physical XYZ in mm.

    ``voxel_volume_mm3`` is the occupied voxel count times voxel volume. It is
    not the enclosed volume of the marching-cubes surface, whose corners can
    differ from the stair-step voxel union. Empty masks have empty meshes.
    """
    vertices_xyz_mm: np.ndarray
    faces: np.ndarray
    occupied_voxels: int
    voxel_volume_mm3: float
    touches_domain_boundary: bool
    time_s: float | None = None
    threshold_fraction: float | None = None

    @property
    def empty(self):
        return len(self.faces) == 0

    @property
    def bounds_xyz_mm(self):
        if self.empty:
            return None
        return np.stack((self.vertices_xyz_mm.min(axis=0),
                         self.vertices_xyz_mm.max(axis=0)))


def _threshold(value):
    if isinstance(value, (bool, np.bool_)):
        raise TypeError('threshold_fraction must be a numeric conversion fraction')
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError('threshold_fraction must lie in [0, 1]; 0.10 means 10%')
    return value


def select_conversion_times(result, times_s=None, *, tolerance_s=1e-8):
    """Return actual saved times and indices, preserving the requested order.

    None selects all saved times. Requested times must be unique and increasing and
    each must match exactly one saved timestamp within the absolute tolerance.
    """
    if 'conversion' not in result.fields:
        raise ValueError('Conversion was not saved in this result. Select a result containing conversion.npy.')
    saved = np.asarray(result.times_s, dtype=float)
    if (saved.ndim != 1 or not saved.size or not np.isfinite(saved).all()
            or np.any(np.diff(saved) <= 0)):
        raise ValueError('Saved timestamps must be finite and strictly increasing')
    if not np.isfinite(tolerance_s) or tolerance_s < 0:
        raise ValueError('tolerance_s must be finite and nonnegative')
    requested = saved if times_s is None else np.asarray(times_s, dtype=float)
    if (requested.ndim != 1 or not requested.size or not np.isfinite(requested).all()
            or np.any(np.diff(requested) <= 0)):
        raise ValueError('PLOT_TIMES_S must be finite, nonempty and strictly increasing')
    indices = []
    for t in requested:
        hits = np.flatnonzero(np.isclose(saved, t, rtol=0.0, atol=tolerance_s))
        if len(hits) != 1:
            raise ValueError(f't={t:g} s does not identify one saved conversion state. '
                             f'Available times (s): {saved.tolist()}')
        indices.append(int(hits[0]))
    if len(set(indices)) != len(indices):
        raise ValueError('Two requested times match the same saved state; reduce tolerance or remove duplicates')
    return saved[indices].copy(), np.asarray(indices, dtype=np.int64)


def binarize_conversion(conversion, *, threshold_fraction, resin_mask=None):
    """Return a boolean ZYX map of voxels at or above the conversion threshold.

    Conversion is a fraction. When supplied, the resin mask restricts the
    threshold test to the resin. All disconnected regions and holes are retained.
    """
    threshold = _threshold(threshold_fraction)
    x = np.asanyarray(conversion)
    if x.ndim != 3 or any(n < 1 for n in x.shape) or x.dtype.kind not in 'fiu':
        raise ValueError('conversion must be a nonempty numeric 3D array in ZYX order')
    mask = None if resin_mask is None else np.asanyarray(resin_mask)
    if mask is not None and mask.shape != x.shape:
        raise ValueError('resin_mask must share the conversion grid')
    binary = np.empty(x.shape, dtype=bool)
    # Work a plane at a time: do not allocate another whole-volume float array.
    for k in range(x.shape[0]):
        plane = np.asarray(x[k])
        active = None if mask is None else np.asarray(mask[k], dtype=bool)
        values = plane if active is None else plane[active]
        if values.size and (not np.isfinite(values).all()
                            or values.min() < -1e-6 or values.max() > 1.0+1e-6):
            raise ValueError('Active conversion values must be finite fractions in [0, 1], not percentages')
        np.greater_equal(plane, threshold, out=binary[k])
        if active is not None:
            binary[k] &= active
    return binary


def binary_to_conversion_mesh(binary_zyx, grid: Grid3D, *, time_s=None,
                              threshold_fraction=None):
    """Extract the 0.5 isosurface of a binary occupancy at full voxel resolution.

    Cell-center sampling, an empty exterior layer, and the XYZ/ZYX permutation
    are handled explicitly. Surfaces reaching a box face are closed there;
    ``touches_domain_boundary`` flags this truncation. There is no smoothing,
    hole filling, component removal, target clipping, or automatic decimation.
    The occupied bounding box limits the temporary storage required for meshing.
    """
    if not isinstance(grid, Grid3D):
        raise TypeError('grid must be a Grid3D')
    binary = np.asanyarray(binary_zyx)
    if binary.shape != grid.shape_zyx:
        raise ValueError('Binary map shape must match grid.shape_zyx')
    if binary.dtype != np.bool_:
        if binary.dtype.kind not in 'fiu' or not np.all((binary == 0) | (binary == 1)):
            raise ValueError('Supply a binary 0/1 map, not a continuous conversion field')
        binary = binary.astype(bool)
    if time_s is not None and (not np.isfinite(time_s) or time_s < 0):
        raise ValueError('time_s must be finite and nonnegative')
    threshold = None if threshold_fraction is None else _threshold(threshold_fraction)
    count = int(np.count_nonzero(binary))
    volume = float(count * np.prod(np.asarray(grid.spacing_zyx_m)*1000.0))
    touches = bool(count and (binary[0].any() or binary[-1].any() or
                             binary[:, 0].any() or binary[:, -1].any() or
                             binary[:, :, 0].any() or binary[:, :, -1].any()))
    if not count:
        return BinaryConversionMesh(np.empty((0, 3), float), np.empty((0, 3), np.int32),
                                    0, 0.0, False, time_s, threshold)
    try:
        from skimage.measure import marching_cubes
    except ImportError as exc:
        raise ImportError('3D conversion meshing requires scikit-image. Install TVPSim with '
                          'python -m pip install -e ".[mesh]" (also included in [all]).') from exc
    spans = [np.flatnonzero(np.any(binary, axis=tuple(j for j in range(3) if j != k)))
             for k in range(3)]
    start = np.array([v[0] for v in spans], dtype=int)
    stop = np.array([v[-1]+1 for v in spans], dtype=int)
    crop = binary[tuple(slice(a, b) for a, b in zip(start, stop))]
    padded = np.pad(crop, 1, mode='constant', constant_values=False).astype(np.float32)
    spacing = np.asarray(grid.spacing_zyx_m) * 1000.0
    verts, faces, _, _ = marching_cubes(
        padded, level=0.5, spacing=tuple(spacing), gradient_direction='ascent',
        step_size=1, allow_degenerate=False, method='lewiner',
    )
    # In padded index coordinates: sample 1 is the original first cell centre.
    shift = np.asarray(grid.origin_zyx_m)*1000.0 + (start-0.5)*spacing
    xyz = np.ascontiguousarray((verts.astype(np.float64)+shift)[:, ::-1])
    # Use the right-handed marching-cubes winding (ascent), then reverse
    # it for the ZYX->XYZ permutation; outward XYZ normals have positive volume.
    faces = np.ascontiguousarray(faces[:, ::-1], dtype=np.int32)
    return BinaryConversionMesh(xyz, faces, count, volume, touches, time_s, threshold)


def conversion_mesh_at(result, time_s, *, threshold_fraction, tolerance_s=1e-8):
    """Extract one saved state using its resin mask; never clips by target."""
    times, indices = select_conversion_times(result, (time_s,), tolerance_s=tolerance_s)
    binary = binarize_conversion(result.conversion[indices[0]],
        threshold_fraction=threshold_fraction, resin_mask=getattr(result, 'resin_mask', None))
    return binary_to_conversion_mesh(binary, result.grid, time_s=float(times[0]),
                                     threshold_fraction=threshold_fraction)


def grid_bounds_xyz_mm(grid):
    """2x3 [lower XYZ, upper XYZ] physical cell-edge bounds, in millimetres."""
    lo = np.asarray(grid.origin_zyx_m, dtype=float)*1000.0
    hi = lo+np.asarray(grid.spacing_zyx_m)*np.asarray(grid.shape_zyx)*1000.0
    return np.ascontiguousarray(np.stack((lo, hi))[:, ::-1])


@dataclass(frozen=True)
class MeshRenderStyle:
    """Same camera and world scale for every time; optional geometry smoothing.

    camera_direction_xyz points from the focal point toward the camera.
    view_up_xyz defaults to physical +Y, the TomoPrint cylinder axis. Image
    mirrors affect presentation only, not coordinates or exported meshes.
    """
    resolution_px: tuple = (800, 900)
    camera_direction_xyz: tuple = (1.0, 0.35, 1.5)
    view_up_xyz: tuple = (0.0, 1.0, 0.0)
    camera_roll_deg: float = 0.0
    framing_margin: float = 1.08
    zoom: float = 1.0
    surface_color: object = None  # None uses Matplotlib's first cycle color
    background_color: object = 'white'
    opacity: float = 1.0
    smooth_shading: bool = True
    ambient: float = 0.22
    diffuse: float = 0.72
    specular: float = 0.18
    specular_power: float = 24.0
    geometry_smoothing_iterations: int = 20
    geometry_smoothing_pass_band: float = 0.08
    geometry_feature_angle_deg: float = 120.0
    geometry_boundary_smoothing: bool = True
    geometry_feature_edge_smoothing: bool = False
    show_edges: bool = False
    show_axes: bool = False
    flip_horizontal: bool = False
    flip_vertical: bool = False
    transparent_background: bool = False

    def validate(self):
        if (len(self.resolution_px) != 2 or any(isinstance(n, bool) or int(n) != n
                                               or n < 32 for n in self.resolution_px)):
            raise ValueError('resolution_px must contain integer width/height >= 32')
        for name in ('camera_direction_xyz', 'view_up_xyz'):
            value = np.asarray(getattr(self, name), dtype=float)
            if value.shape != (3,) or not np.isfinite(value).all() or np.linalg.norm(value) == 0:
                raise ValueError(f'{name} must contain three finite nonzero-vector components')
        a, b = np.asarray(self.camera_direction_xyz), np.asarray(self.view_up_xyz)
        if np.linalg.norm(np.cross(a/np.linalg.norm(a), b/np.linalg.norm(b))) < 1e-8:
            raise ValueError('view_up_xyz must not be parallel to camera_direction_xyz')
        if not np.isfinite(self.camera_roll_deg):
            raise ValueError('camera_roll_deg must be finite')
        for name in ('framing_margin', 'zoom', 'specular_power'):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be positive and finite')
        for name in ('opacity', 'ambient', 'diffuse', 'specular'):
            if not np.isfinite(getattr(self, name)) or not 0 <= getattr(self, name) <= 1:
                raise ValueError(f'{name} must lie in [0, 1]')
        if (isinstance(self.geometry_smoothing_iterations, (bool, np.bool_))
                or int(self.geometry_smoothing_iterations) != self.geometry_smoothing_iterations
                or self.geometry_smoothing_iterations < 0):
            raise ValueError('geometry_smoothing_iterations must be an integer >= 0')
        if (not np.isfinite(self.geometry_smoothing_pass_band)
                or not 0.0 < self.geometry_smoothing_pass_band <= 2.0):
            raise ValueError('geometry_smoothing_pass_band must be finite and lie in (0, 2]')
        if (not np.isfinite(self.geometry_feature_angle_deg)
                or not 0.0 < self.geometry_feature_angle_deg <= 180.0):
            raise ValueError('geometry_feature_angle_deg must lie in (0, 180]')
        for name in ('smooth_shading', 'geometry_boundary_smoothing',
                     'geometry_feature_edge_smoothing', 'show_edges', 'show_axes',
                     'flip_horizontal', 'flip_vertical', 'transparent_background'):
            if not isinstance(getattr(self, name), (bool, np.bool_)):
                raise TypeError(f'{name} must be True or False')
        return self


def _vtk_modules():
    try:
        import vtk
        from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy
    except ImportError as exc:
        raise ImportError('Rendered 3D meshes require VTK. Install with '
                          'python -m pip install -e ".[mesh]" (also included in [all]).') from exc
    return vtk, numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy


def _polydata(mesh):
    vtk, numpy_to_vtk, numpy_to_ids, _ = _vtk_modules()
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(np.ascontiguousarray(mesh.vertices_xyz_mm), deep=True))
    cells = vtk.vtkCellArray()
    offsets = np.arange(0, 3*(len(mesh.faces)+1), 3, dtype=np.int64)
    connectivity = np.ascontiguousarray(mesh.faces, dtype=np.int64).ravel()
    cells.SetData(numpy_to_ids(offsets, deep=True), numpy_to_ids(connectivity, deep=True))
    poly = vtk.vtkPolyData()
    poly.SetPoints(points)
    poly.SetPolys(cells)
    return poly


def _maybe_smoothed_polydata(mesh, *, iterations=0, pass_band=0.08,
                             feature_angle_deg=120.0,
                             boundary_smoothing=True,
                             feature_edge_smoothing=False):
    poly = _polydata(mesh)
    iterations = int(iterations)
    if iterations <= 0 or mesh.empty:
        return poly
    vtk, _, _, _ = _vtk_modules()
    smoother = vtk.vtkWindowedSincPolyDataFilter()
    smoother.SetInputData(poly)
    smoother.SetNumberOfIterations(iterations)
    smoother.SetPassBand(float(pass_band))
    smoother.SetFeatureAngle(float(feature_angle_deg))
    smoother.SetBoundarySmoothing(bool(boundary_smoothing))
    smoother.SetFeatureEdgeSmoothing(bool(feature_edge_smoothing))
    smoother.NonManifoldSmoothingOn()
    smoother.NormalizeCoordinatesOn()
    smoother.GenerateErrorScalarsOff()
    smoother.GenerateErrorVectorsOff()
    smoother.Update()
    out = vtk.vtkPolyData()
    out.ShallowCopy(smoother.GetOutput())
    return out


class ConversionMeshRenderer:
    """Reusable offscreen VTK renderer; no CPU/GPU simulation context is used.

    One volume/mesh is processed at a time. Camera bounds are fixed at setup,
    not auto-rescaled to each newly appearing polymerized fragment.
    """
    def __init__(self, bounds_xyz_mm, *, style=None):
        if style is not None and not isinstance(style, MeshRenderStyle):
            raise TypeError('style must be MeshRenderStyle')
        self.style = (style or MeshRenderStyle()).validate()
        bounds = np.asarray(bounds_xyz_mm, dtype=float)
        if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[1] <= bounds[0]):
            raise ValueError('bounds_xyz_mm must be increasing finite 2x3 XYZ bounds')
        vtk, _, _, _ = _vtk_modules()
        import matplotlib as mpl
        from matplotlib.colors import to_rgb
        self.color = to_rgb(self.style.surface_color if self.style.surface_color is not None
                            else mpl.rcParams['axes.prop_cycle'].by_key()['color'][0])
        background = to_rgb(self.style.background_color)
        self.renderer = vtk.vtkRenderer()
        self.renderer.SetBackground(*background)
        self.window = vtk.vtkRenderWindow()
        self.window.SetOffScreenRendering(1)
        self.window.SetAlphaBitPlanes(1)
        self.window.SetMultiSamples(0)
        self.window.SetSize(*map(int, self.style.resolution_px))
        self.window.AddRenderer(self.renderer)
        self.renderer.UseFXAAOn()
        if self.style.opacity < 1.0:
            self.renderer.SetUseDepthPeeling(True)
            self.renderer.SetMaximumNumberOfPeels(100)
            self.renderer.SetOcclusionRatio(0.0)
        centre = bounds.mean(axis=0)
        direction = np.asarray(self.style.camera_direction_xyz, float)
        direction /= np.linalg.norm(direction)
        up = np.asarray(self.style.view_up_xyz, float)
        right = np.cross(up, direction)
        right /= np.linalg.norm(right)
        up = np.cross(direction, right)
        # Account for camera roll when calculating the framing of a rectangular box.
        angle = np.deg2rad(self.style.camera_roll_deg)
        rr = math.cos(angle)*right + math.sin(angle)*up
        uu = -math.sin(angle)*right + math.cos(angle)*up
        corners = np.array(list(product(*zip(bounds[0], bounds[1]))))-centre
        half_w = np.max(np.abs(corners@rr))
        half_h = np.max(np.abs(corners@uu))
        aspect = self.style.resolution_px[0]/self.style.resolution_px[1]
        half_span = max(half_h, half_w/aspect)*self.style.framing_margin/self.style.zoom
        distance = 4*np.linalg.norm(bounds[1]-bounds[0])
        camera = self.renderer.GetActiveCamera()
        camera.SetFocalPoint(*centre)
        camera.SetPosition(*(centre+direction*distance))
        camera.SetViewUp(*up)
        camera.Roll(self.style.camera_roll_deg)
        camera.ParallelProjectionOn()
        camera.SetParallelScale(half_span)
        self.bounds_xyz_mm = bounds.copy()
        self.camera = camera
        self._actor = None
        self.closed = False
        self.device = None
        if self.style.show_axes:
            axes = vtk.vtkCubeAxesActor()
            axes.SetBounds(*bounds.T.ravel())
            axes.SetCamera(camera)
            axes.SetXTitle('X (mm)'); axes.SetYTitle('Y (mm)'); axes.SetZTitle('Z (mm)')
            for i in range(3):
                axes.GetTitleTextProperty(i).SetColor(0, 0, 0)
                axes.GetLabelTextProperty(i).SetColor(0, 0, 0)
            self.renderer.AddActor(axes)
            self._axes = axes
        if self.style.show_axes and (self.style.flip_vertical or self.style.flip_horizontal):
            warnings.warn('Image flips mirror the rendered 3D axes and their text too; '
                          'use camera_roll_deg/view_up_xyz to reorient an axes-on view.', UserWarning)

    def render(self, mesh: BinaryConversionMesh):
        if self.closed:
            raise RuntimeError('Renderer is closed; create another renderer')
        vtk, _, _, vtk_to_numpy = _vtk_modules()
        if self._actor is not None:
            self.renderer.RemoveActor(self._actor)
            self._actor = None
        if not mesh.empty:
            poly = _maybe_smoothed_polydata(
                mesh,
                iterations=self.style.geometry_smoothing_iterations,
                pass_band=self.style.geometry_smoothing_pass_band,
                feature_angle_deg=self.style.geometry_feature_angle_deg,
                boundary_smoothing=self.style.geometry_boundary_smoothing,
                feature_edge_smoothing=self.style.geometry_feature_edge_smoothing,
            )
            normals = vtk.vtkPolyDataNormals()
            normals.SetInputData(poly)
            normals.ConsistencyOn()
            normals.AutoOrientNormalsOn()
            normals.SplittingOff()
            normals.ComputePointNormalsOn()
            normals.ComputeCellNormalsOn()
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputConnection(normals.GetOutputPort())
            mapper.ScalarVisibilityOff()
            actor = vtk.vtkActor()
            actor.SetMapper(mapper)
            prop = actor.GetProperty()
            prop.SetColor(*self.color)
            prop.SetOpacity(self.style.opacity)
            prop.SetAmbient(self.style.ambient)
            prop.SetDiffuse(self.style.diffuse)
            prop.SetSpecular(self.style.specular)
            prop.SetSpecularPower(self.style.specular_power)
            prop.SetEdgeVisibility(self.style.show_edges)
            if self.style.smooth_shading:
                prop.SetInterpolationToPhong()
            else:
                prop.SetInterpolationToFlat()
            self.renderer.AddActor(actor)
            self._actor = actor
        # Do not ResetCamera(): that changes position/zoom from frame to frame.
        self.renderer.ResetCameraClippingRange(*self.bounds_xyz_mm.T.ravel())
        self.window.Render()
        if self.device is None:
            self.device = self.window.GetClassName()
        capture = vtk.vtkWindowToImageFilter()
        capture.SetInput(self.window)
        if self.style.transparent_background:
            capture.SetInputBufferTypeToRGBA()
        else:
            capture.SetInputBufferTypeToRGB()
        capture.ReadFrontBufferOff()
        capture.Modified()
        capture.Update()
        data = capture.GetOutput()
        width, height, _ = data.GetDimensions()
        pixels = vtk_to_numpy(data.GetPointData().GetScalars())
        image = pixels.reshape(height, width, -1)[::-1].copy()
        if self.style.flip_vertical:
            image = image[::-1]
        if self.style.flip_horizontal:
            image = image[:, ::-1]
        return np.ascontiguousarray(image)

    def close(self):
        if not self.closed:
            self.renderer.RemoveAllViewProps()
            self.window.Finalize()
            self._actor = None
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def plot_rendered_mesh_timeline(images, times_s, *, style=None, figure_title=None,
                                empty=None, threshold_percent=None, show=True):
    """Horizontal RGB-render timeline; no scalar colorbar for binary meshes.

    Images retain their raster aspect. Times are actual saved times. Fonts,
    panel dimensions, and title settings follow FigureStyle. To label the
    physical 3D axes, set ``show_axes=True`` in the renderer.
    """
    import matplotlib.pyplot as plt
    times = np.asarray(times_s, dtype=float)
    if times.ndim != 1 or not len(times) or len(images) != len(times):
        raise ValueError('Provide one rendered image per selected time')
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError('Times must be finite and strictly increasing')
    images = [np.asarray(im) for im in images]
    shape = images[0].shape
    if len(shape) != 3 or shape[2] not in (3, 4) or any(im.shape != shape for im in images):
        raise ValueError('All rendered images must share HxWx3/4 shape')
    if empty is None:
        empty = [False]*len(times)
    if len(empty) != len(times):
        raise ValueError('empty must contain one flag per image')
    style = resolve_style(style)
    w = style.panel_width_inches
    h = w*shape[0]/shape[1]
    if style.panel_height_inches is not None and h > style.panel_height_inches:
        h = style.panel_height_inches
        w = h*shape[1]/shape[0]
    pad = 0.06
    header = (style.size('time_size')*1.3+style.time_pad_points)/72.0 if style.show_times else 0.0
    title_h = (style.size('title_size')*1.5/72.0+style.figure_title_pad_inches) if figure_title else 0.0
    fw = 2*pad+len(times)*w+(len(times)-1)*style.panel_gap_inches
    fh = 2*pad+h+header+title_h
    with style_context(style):
        fig = plt.figure(figsize=(fw, fh))
        for j, (image, t, is_empty) in enumerate(zip(images, times, empty)):
            ax = fig.add_axes([(pad+j*(w+style.panel_gap_inches))/fw, pad/fh, w/fw, h/fh])
            ax.imshow(image, interpolation='none')
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(style.show_frame)
                spine.set_linewidth(style.frame_linewidth)
            if style.show_times:
                ax.set_title(style.time_format.format(time=t, simulation_time=t),
                             fontsize=style.size('time_size'), pad=style.time_pad_points)
            if is_empty:
                text = 'No voxels above threshold'
                if threshold_percent is not None:
                    text = f'No voxels at or above {threshold_percent:g}%'
                ax.text(0.5, 0.5, text, ha='center', va='center', transform=ax.transAxes,
                        wrap=True, fontsize=style.font_size)
        if figure_title:
            fig.suptitle(figure_title, y=1-pad/fh, va='top', fontsize=style.size('title_size'))
        fig._tvpsim_times_s = times.copy()
        fig._tvpsim_threshold_percent = threshold_percent
        fig._tvpsim_mesh_rendering = True
    if show:
        plt.show()
    return fig


def save_conversion_mesh(mesh, path, *, overwrite=False,
                         smooth_iterations=0, smooth_pass_band=0.08,
                         smooth_feature_angle_deg=120.0,
                         smooth_boundary=True,
                         smooth_feature_edges=False):
    """Export physical XYZ millimetre vertices as binary STL or VTP.

    Exported coordinates are unaffected by camera orientation or image flips.
    Empty mesh exports are rejected: the caller should keep their blank panel
    and summary row but skip the STL/VTP file explicitly.
    """
    path = Path(path)
    if path.suffix.lower() not in ('.stl', '.vtp'):
        raise ValueError('Mesh extension must be .stl or .vtp')
    if mesh.empty:
        raise ValueError('No above-threshold geometry: cannot export an empty mesh')
    if path.exists() and not overwrite:
        raise FileExistsError(f'{path} exists; set overwrite=True explicitly')
    path.parent.mkdir(parents=True, exist_ok=True)
    vtk, _, _, _ = _vtk_modules()
    writer = vtk.vtkSTLWriter() if path.suffix.lower() == '.stl' else vtk.vtkXMLPolyDataWriter()
    if path.suffix.lower() == '.stl':
        writer.SetFileTypeToBinary()
    else:
        writer.SetDataModeToBinary()
    writer.SetFileName(str(path))
    writer.SetInputData(_maybe_smoothed_polydata(
        mesh,
        iterations=smooth_iterations,
        pass_band=smooth_pass_band,
        feature_angle_deg=smooth_feature_angle_deg,
        boundary_smoothing=smooth_boundary,
        feature_edge_smoothing=smooth_feature_edges,
    ))
    if writer.Write() != 1:
        raise OSError(f'Could not write mesh: {path}')
    return path
