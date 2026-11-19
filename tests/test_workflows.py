"""Small CPU tests for the workbook, saved fields, and optical history formats."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from tvpsim import Material, load_ftir
from tvpsim.volume import (
    Grid3D, LightSequence3D, Output3DConfig, RefractiveIndexModel, Solver3DConfig,
    calibrated_material, finalize_interval_history, interval_schedule,
    load_interval_history, load_volume_result, simulate_3d,
)
from tvpsim.volume.output import SnapshotWriter


class CalibrationDataTests(unittest.TestCase):
    def test_bundled_resin_and_workbook(self):
        data = load_ftir(time_column="Time (s)", conversion_column="Conversion (%)")
        self.assertEqual(len(data.times_s), 32)
        self.assertEqual(data.times_s[-1], 124.0)
        self.assertIsInstance(calibrated_material(), Material)

    def test_named_worksheet_in_minutes_and_fraction(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "conversion.xlsx"
            table = pd.DataFrame({"elapsed": [0, 0.5, 1], "X": [0, 0.15, 0.23],
                                  "sigma": [0.01, 0.012, 0.02]})
            table.to_excel(path, sheet_name="Resin B", index=False)
            data = load_ftir(path, sheet_name="Resin B", time_column="elapsed",
                             conversion_column="X", sigma_column="sigma",
                             time_unit="min", conversion_unit="fraction")
            np.testing.assert_array_equal(data.times_s, [0, 30, 60])
            np.testing.assert_allclose(data.conversion, table["X"])
            np.testing.assert_allclose(data.sigma_conversion, table["sigma"])


class VolumeOutputTests(unittest.TestCase):
    def test_sparse_conversion_reopens_with_physical_grid_and_times(self):
        grid = Grid3D((2, 3, 4), (8e-5, 9e-5, 1e-4), (-0.001, 0.002, -0.003))
        frames = np.full((2, *grid.shape_zyx), 15, dtype=np.float32)
        light = LightSequence3D(frames, [0, 0.25, 0.50])
        material = calibrated_material().updated(Z0=0.0)
        settings = Solver3DConfig(backend="cpu", dt_max_s=0.05, verbose=False)
        schedule = interval_schedule(light, start_s=0.1, end_s=0.5,
                                     time_grid="uniform", interval_dt_s=0.1,
                                     keyframe_stride=2)
        model = RefractiveIndexModel()
        with TemporaryDirectory() as directory:
            run = Path(directory) / "optical"
            output = Output3DConfig(times_s=schedule.save_times_s, fields=("conversion",),
                                    directory=run)
            result = simulate_3d(material, light, grid, config=settings, output=output)
            try:
                self.assertEqual(set(result.fields), {"conversion"})
                finalize_interval_history(result, schedule, model)
            finally:
                result.close()
            saved = load_volume_result(run)
            try:
                self.assertEqual(saved.grid, grid)
                np.testing.assert_array_equal(saved.times_s, schedule.save_times_s)
                self.assertGreater(saved.conversion[-1].max(), saved.conversion[0].max())
                xm = 0.5 * (saved.conversion[0] + saved.conversion[1])
            finally:
                saved.close()
            with load_interval_history(run) as history:
                mid = 0.5 * (schedule.save_times_s[0] + schedule.save_times_s[1])
                np.testing.assert_allclose(history.frame_at(mid, "conversion"), xm,
                                           rtol=1e-6, atol=1e-10)
                np.testing.assert_allclose(history.frame_at(mid), model.evaluate(xm),
                                           atol=2e-7, rtol=0)

    def test_concurrent_output_preserves_first_completed_run(self):
        grid = Grid3D((1, 1, 1), (0.001,) * 3)
        with TemporaryDirectory() as directory:
            destination = Path(directory) / "run"
            output = Output3DConfig(times_s=(0.0,), directory=destination)
            first = SnapshotWriter(output, grid, {})
            second = SnapshotWriter(output, grid, {})
            first.write(0, {"conversion": np.array([[[0.25]]])})
            second.write(0, {"conversion": np.array([[[0.75]]])})
            first.finish({}, Material()).close()
            try:
                with self.assertRaises(FileExistsError):
                    second.finish({}, Material())
            finally:
                second.abort("Output is already in use")
            self.assertEqual(np.load(destination / "conversion.npy").item(), 0.25)
