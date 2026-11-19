"""Three-dimensional photopolymerization, light-field I/O, and visualization."""

from .types import (
    Grid3D, FaceBoundary, Boundaries3D, Solver3DConfig, Output3DConfig, VolumeResult,
)
from .light import LightSequence3D, TomoPrintBundle, load_tomoprint_bundle, load_light_array
from .material import configure_material, material_optical_summary
from .solver import simulate_3d, calibrated_material, estimate_3d_storage, exposure_summary
from .output import load_volume_result, resolve_volume_result, load_volume_arrays
from .ri import RefractiveIndexModel, derive_refractive_index
from .plotting import (
    plot_slice, plot_slice_history, plot_slice_timeline, plot_conversion_trace,
    conversion_summary, conversion_onset_bracket, save_slice_frames,
)
from .interval import (
    IntervalSchedule, IntervalHistory, interval_schedule, estimate_interval_storage,
    preflight_interval_output, finalize_interval_history, load_interval_history,
    reconstruct_interval_history, plot_interval_timeline, compare_interval_histories,
)
from .publication import FigureStyle, save_figure, PublicationStyle, save_publication_figure
from .conversion_mesh import (
    BinaryConversionMesh, MeshRenderStyle, ConversionMeshRenderer,
    select_conversion_times, binarize_conversion, binary_to_conversion_mesh,
    conversion_mesh_at, grid_bounds_xyz_mm, plot_rendered_mesh_timeline,
    save_conversion_mesh,
)
