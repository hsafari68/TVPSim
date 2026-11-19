"""Integration tests for selected-species simulation, plotting and optical inputs."""
import ast
from contextlib import closing, redirect_stdout
from dataclasses import asdict
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from matplotlib import pyplot as plt
from matplotlib.figure import Figure
import numpy as np

from tvpsim import Material
from tvpsim.volume import (
    FigureStyle, RefractiveIndexModel, calibrated_material, derive_refractive_index,
    finalize_interval_history, load_interval_history, load_volume_result,
)

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def run_example(filename, **settings):
    """Override editable settings at their assignments, like editing a cell before running it."""
    path = EXAMPLES / filename
    code = ast.parse(path.read_text(encoding="utf-8"), str(path))
    namespace = {"__name__": "__main__", "__file__": str(path)}
    with redirect_stdout(StringIO()), patch.object(plt, "show"):
        for statement in code.body:
            if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
                target = statement.targets[0]
                if isinstance(target, ast.Name) and target.id in settings:
                    namespace[target.id] = settings.pop(target.id)
                    continue
            exec(compile(ast.Module([statement], []), str(path), "exec"), namespace)
    assert not settings, f"Unknown example settings: {tuple(settings)}"
    return namespace


def make_bundle(directory):
    """Create a short TomoPrint light sequence with spatially varying fluence rate."""
    directory.mkdir()
    shape = (2, 3, 4)
    edges = np.arange(9) / 2
    frame = np.linspace(120., 640., np.prod(shape), dtype=np.float32).reshape(shape)
    fields = np.stack([np.roll(frame, i, axis=2) for i in range(len(edges)-1)])
    resin = np.ones(shape, dtype=np.uint8)
    target = resin.copy()
    target[:, :, 2:] = 0
    for name, array in {"dose_4d": fields, "frame_times_s": edges, "frame_durations_s": np.diff(edges),
                        "resin_mask_zyx": resin, "target_mask_zyx": target}.items():
        np.save(directory / (name + ".npy"), array)
    metadata = {
        "producer": "tomoprint", "schema": "tomoprint.tvpsim.temporal.v2", "bundle_status": "complete",
        "axis_order": "frame,z,y,x", "dose_4d_units": "mW/cm^2 local fluence rate",
        "dose_values_are_final": True, "runtime_scaling_required": False, "fluence_scale_factor": 1.,
        "shape_zyx": shape, "dose_export_repeat_mode": "expanded_time_series", "logical_frame_count": len(fields),
        "total_exposure_time_s": edges[-1], "coordinate_units": "mm", "voxel_size_xyz_mm": [.1, .2, .3],
        "bounds_min_xyz_mm": [-.2, -.3, -.3], "bounds_max_xyz_mm": [.2, .3, .3],
    }
    (directory / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return directory


class SelectedSpeciesTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.addCleanup(plt.close, "all")
        self.root = Path(temporary.name)
        self.bundle = make_bundle(self.root / "light")
        self.run = self.root / "selected"

    def execute(self, filename, **settings):
        state = run_example(filename, **settings)
        if "result" in state:
            self.addCleanup(state["result"].close)
        state.pop("bundle", None)  # Release the input light memmap.
        return state

    def test_selected_and_sparse_workflows_use_the_same_460_nm_material(self):
        model = RefractiveIndexModel()
        preset = calibrated_material()
        self.assertEqual((Material().wavelength_nm, preset.wavelength_nm, model.wavelength_nm), (460., 460., 460.))
        self.assertEqual((model.a, model.b, model.c), (-.0177, .0221, 1.5377))
        source = dict(DOSE_BUNDLE_DIR=self.bundle, BACKEND="cpu", LIGHT_STOP_S=1.)
        no_plots = dict(VISUALIZE_FIELDS=("refractive_index",), PLOT_TIMES_S=(.5, 1.),
                        SHOW_CONVERSION_TRACE=False, SAVE_TIMELINES=False, SAVE_FRAMES=False,
                        plot_style=FigureStyle(font_family="DejaVu Sans"))
        selected = self.execute("02_selected_species.py", **source, **no_plots, SAVE_TIMES_S=(.5, 1.),
                                OUTPUT_DIR=self.run, SAVE_FIELDS=("conversion",))
        viewer = self.execute("03_visualize_fields.py", RESULT_DIR=self.run, **no_plots)
        sparse = self.execute("04_sparse_conversion.py", **source, OUTPUT_DIR=self.root / "sparse",
                              INTERVAL_START_S=.5, INTERVAL_END_S=1.)
        for state in (selected, viewer, sparse):
            actual = state["ri_model"]
            self.assertEqual((actual.a, actual.b, actual.c, actual.wavelength_nm),
                             (model.a, model.b, model.c, model.wavelength_nm))
        for destination in (self.run, self.root / "sparse"):
            metadata = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["material"], asdict(preset))
            self.assertEqual(metadata["refractive_index_model"]["wavelength_nm"], 460.)
        np.testing.assert_array_equal(np.load(self.run / "conversion.npy"),
                                      np.load(self.root / "sparse" / "conversion.npy"))

    def test_changing_a_finalized_sparse_relation_keeps_keyframes_and_interpolation_consistent(self):
        root = self.root / "sparse"
        state = self.execute("04_sparse_conversion.py", DOSE_BUNDLE_DIR=self.bundle, OUTPUT_DIR=root,
                             BACKEND="cpu", INTERVAL_START_S=.5, INTERVAL_END_S=2.5, KEYFRAME_STRIDE=4)
        model = RefractiveIndexModel(a=.08, b=.12, c=1.48, wavelength_nm=510.)
        files = ["metadata.json", "interval_manifest.json", "conversion.npy", "refractive_index.npy"]
        original = {name: (root / name).read_bytes() for name in files}
        with closing(load_volume_result(root)) as result:
            index = result["refractive_index"]
            with self.assertRaisesRegex(ValueError, "finalize_interval_history"):
                derive_refractive_index(result, model, overwrite=True)
            self.assertIs(result["refractive_index"], index)
            self.assertEqual(original, {name: (root / name).read_bytes() for name in files})
            finalize_interval_history(result, state["schedule"], model, overwrite=True)
        self.assertEqual(original["conversion.npy"], (root / "conversion.npy").read_bytes())
        with load_interval_history(root) as history:
            self.assertEqual(history.model, model)
            conversion = history.result.conversion
            np.testing.assert_array_equal(history.result["refractive_index"], model.evaluate(conversion))
            mid = float(np.mean(history.times_s[[0, 1]]))
            expected = model.evaluate(.5 * (conversion[0] + conversion[1]))
            np.testing.assert_allclose(history.frame_at(mid), expected, rtol=0., atol=2e-7)

    def test_editable_ri_and_plot_settings_reach_timelines_and_frames(self):
        times = (.5, 3.)
        style = FigureStyle(font_family="DejaVu Sans", show_times=True, time_format="{time:g} s",
                            title_size=13., time_size=9., show_axis_labels=True, panel_width_inches=1.4)
        fields = ("conversion", "refractive_index")
        cmaps = {"conversion": "cividis", "refractive_index": "magma"}
        limits = {"conversion": (0., 92.), "refractive_index": (1.30, 1.65)}
        titles = {"conversion": "Extent of reaction", "refractive_index": "Optical response"}
        labels = {"conversion": "Conversion (%)", "refractive_index": "Index"}
        options = dict(VISUALIZE_FIELDS=fields, PLOT_TIMES_S=times, SHOW_CONVERSION_TRACE=False,
                       SAVE_TIMELINES=True, SAVE_FRAMES=True, FIGURE_FORMATS=("png",), FIGURE_DPI=52,
                       FIELD_CMAPS=cmaps, FIELD_LIMITS=limits, FIELD_TITLES=titles,
                       FIELD_COLORBAR_LABELS=labels, plot_style=style)
        settings = [
            ("02_selected_species.py", dict(DOSE_BUNDLE_DIR=self.bundle, OUTPUT_DIR=self.run,
                                            SAVE_FIELDS=("conversion",), SAVE_TIMES_S=times, BACKEND="cpu"),
             RefractiveIndexModel(a=.09, b=.07, c=1.41, wavelength_nm=490.)),
            ("03_visualize_fields.py", dict(RESULT_DIR=self.run),
             RefractiveIndexModel(a=-.04, b=.13, c=1.35, wavelength_nm=590.)),
        ]
        original_save = Figure.savefig
        for filename, controls, model in settings:
            saved = {}

            def track_export(fig, path, **kwargs):
                original_save(fig, path, **kwargs)
                saved[Path(path)] = fig

            with patch.object(Figure, "savefig", track_export):
                self.execute(filename, **controls, **options, FIGURE_DIR=self.root / filename[:2],
                             RI_A=model.a, RI_B=model.b, RI_C=model.c, RI_WAVELENGTH_NM=model.wavelength_nm)
            conversion = np.load(self.run / "conversion.npy")
            self.assertGreater(conversion[-1].max(), .01)
            derived = (model.a * conversion + model.b) * conversion + model.c
            if filename.startswith("02"):
                stored = np.load(self.run / "refractive_index.npy")
                np.testing.assert_allclose(stored, derived, atol=2e-7, rtol=0.)
                record = json.loads((self.run / "metadata.json").read_text())["refractive_index_model"]
            else:
                np.testing.assert_array_equal(np.load(self.run / "refractive_index.npy"), stored)
                sidecar, = (self.root / "03").glob("*_display.json")
                record = json.loads(sidecar.read_text())["model"]
            for key in ("a", "b", "c", "wavelength_nm"):
                self.assertEqual(record[key], getattr(model, key))

            self.assertEqual(len(saved), len(fields) * (1 + len(times)))
            for path, fig in saved.items():
                self.assertTrue(path.is_file())
                field = next(name for name in fields if path.name.startswith(name + "_"))
                self.assertIn((titles[field], style.title_size), [(title.get_text(), title.get_fontsize())
                                                                  for title in fig.texts])
                axes = [axis for axis in fig.axes if axis.images]
                self.assertEqual(len(axes), 1 if path.parent.name == "frames" else len(times))
                self.assertIn(labels[field], [axis.get_ylabel() for axis in fig.axes])
                for axis in axes:
                    headers = [style.time_format.format(time=t) for t in times]
                    self.assertIn(axis.get_title(), headers)
                    i = headers.index(axis.get_title())
                    self.assertEqual(axis.title.get_fontsize(), style.time_size)
                    self.assertTrue(axis.get_xlabel())
                    image = axis.images[0]
                    self.assertEqual((image.get_cmap().name, image.get_clim()), (cmaps[field], limits[field]))
                    expected = 100. * conversion[i, 1] if field == "conversion" else derived[i, 1]
                    np.testing.assert_allclose(image.get_array(), expected, rtol=1e-6, atol=1e-7)
