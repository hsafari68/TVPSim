"""Check calibration stages and exports through the public example."""
from contextlib import redirect_stdout
from dataclasses import asdict, replace
from io import StringIO
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tvpsim import (
    CalibrationCase, Experiment, FitParameter, FTIRData, Material, OptimizerConfig,
    SolverConfig, simulate, staged_calibration,
)

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "01_calibrate.py"
BOUNDS = [
    ("initiation_yield", .02, 1.), ("kp_ref", .05, 5000.),
    ("Ap", .10, 8.), ("fc_p", .035, .10), ("At", .15, 40.), ("fc_t", .035, .10),
]


def run_example(directory, *, backend=None, context=None, **settings):
    """Run the example's editor cells in order, applying the selected settings."""
    settings.update(OUTPUT_DIR=directory, SHOW_FIGURE=False, FIGURE_DPI=80, FIGURE_FORMATS=("png",))
    namespace = {"__file__": str(EXAMPLE), "__name__": "__main__"}
    with redirect_stdout(StringIO()):
        for cell in re.split(r"(?m)^# %%[^\n]*\n", EXAMPLE.read_text(encoding="utf-8")):
            exec(compile(cell, str(EXAMPLE), "exec"), namespace)
            namespace.update({key: value for key, value in settings.items() if key in namespace})
            if backend and "SOLVER" in namespace:
                config = namespace["SOLVER"]
                namespace["SOLVER"] = replace(config, backend=backend, gpu_context=context or config.gpu_context)
    return namespace


def record_stage(data, *, material, experiment, parameters, solver, optimizer, stage, **kwargs):
    """Supply distinct stage outputs so a stale initial guess or export is observable."""
    initial = {p.name: p.initial if p.initial is not None else getattr(material, p.name) for p in parameters}
    fitted = {p.name: initial[p.name] + .01 * (p.upper - initial[p.name]) for p in parameters}
    return Mock(stage=stage, material=material.updated(**fitted), parameters=parameters,
                cases=[CalibrationCase(data, experiment)], simulations=[object()], starts=[{"initial": initial}],
                solver=solver, optimizer=optimizer,
                scores={"rmse_percentage_points": .1, "n_observations": len(data.times_s)})


class CalibrationWorkflowTests(unittest.TestCase):
    def test_default_stages_handoff_and_exports(self):
        with TemporaryDirectory() as directory, patch("tvpsim.calibration.calibrate", side_effect=record_stage) as solves, \
                patch("tvpsim.console.print_fit_summary"), patch("tvpsim.simulate") as dense, \
                patch("tvpsim.report.export_excel") as excel, \
                patch("tvpsim.calibration_figure.plot_calibration_figure") as plot, \
                patch("tvpsim.calibration_figure.save_calibration_figure") as save_figure:
            dest = Path(directory)
            state = run_example(dest)
            data, stages, final = state["data"], state["stages"], state["fit"]
            self.assertEqual(len(data.times_s), 32)
            self.assertEqual(data.times_s[-1], 124.)
            np.testing.assert_array_equal(stages[0].cases[0].data.times_s, data.times_s[:7])
            self.assertEqual(solves.call_args_list[0].kwargs["material"], Material(wavelength_nm=460.))
            self.assertEqual(stages[0].cases[0].experiment, Experiment(
                thickness_m=.0005, n_cells=60, irradiance_mW_cm2=10., observation="atr_uniform",
                atr_depth_m=20e-6, optics="dynamic", thermal="transient", initial_temperature_K=295.,
                oxygen_top="no_flux", oxygen_bottom="no_flux", thermal_top="no_flux",
                thermal_bottom="fixed", thermal_bottom_value_K=295.))
            self.assertEqual((final.solver.reaction_tolerance, final.solver.reaction_max_iterations,
                              final.solver.retry_halvings, final.solver.gpu_steps_per_dispatch),
                             (1e-8, 60, 2, 128))
            self.assertEqual([(p.name, p.lower, p.upper) for p in state["FIT_PARAMETERS"]], BOUNDS)
            names = [row[0] for row in BOUNDS]
            self.assertEqual([[p.name for p in s.parameters] for s in stages],
                             [names[:1], names[1:], names, names])
            self.assertEqual([s.optimizer.n_starts for s in stages], [1, 1, 4, 1])
            self.assertEqual([len(s.cases[0].data.times_s) for s in stages], [7, 32, 32, 32])
            self.assertEqual([s.cases[0].experiment.n_cells for s in stages], [60, 60, 60, 150])
            self.assertEqual([s.solver.dt_max_s for s in stages], [.2, .2, .2, .1])
            self.assertEqual((final.solver.backend, final.solver.gpu_context, final.solver.gpu_kernel),
                             ("gpu", "glfw", "parallel"))
            opt = stages[2].optimizer
            self.assertEqual((opt.method, opt.least_squares_method, opt.loss, opt.max_nfev, opt.seed,
                              opt.start_spread, opt.finite_difference_step, opt.ftol, opt.xtol, opt.gtol),
                             ("least_squares", "trf", "linear", 300, 2026, .25, 1e-4, 1e-9, 1e-9, 1e-8))
            for previous, stage, call in zip(stages[:-1], stages[1:], solves.call_args_list[1:]):
                self.assertIs(call.kwargs["material"], previous.material)
                self.assertEqual(stage.starts[0]["initial"],
                                 {p.name: getattr(previous.material, p.name) for p in stage.parameters})
            self.assertIs(final, stages[-1])
            final.save.assert_called_once_with(dest / "calibration.json")
            excel.assert_called_once_with(dest / "calibration.xlsx", final)
            material, times, experiment, solver = dense.call_args.args
            self.assertEqual((material, experiment, solver), (final.material, final.cases[0].experiment, final.solver))
            np.testing.assert_array_equal(times, np.union1d(data.times_s, np.arange(0., 124., .5)))
            self.assertIs(plot.call_args.args[1], final.simulations[0])
            self.assertIs(plot.call_args.kwargs["curve"], dense.return_value)
            self.assertIs(save_figure.call_args.args[0], plot.return_value)

    def test_explicit_guesses_apply_only_to_active_parameters(self):
        material = Material()
        specs = [FitParameter("initiation_yield", .1, 1., initial=.4), FitParameter("kp_ref", 1., 8., initial=1.5)]
        for initial_y in ([0., .01, .02, .04], [0., .04, .06, .10]):
            with self.subTest(curve=initial_y), patch("tvpsim.calibration.calibrate", side_effect=record_stage) as solves:
                _, stages = staged_calibration(
                    FTIRData(np.arange(4), initial_y), material=material, parameters=specs,
                    experiment=Experiment(), solver=SolverConfig(), optimizer=OptimizerConfig(verbose=False))
                self.assertEqual(len(stages), 3 if initial_y[1] < .03 else 2)
                if len(stages) == 3:
                    source, growth, joint = stages
                    self.assertEqual(source.starts[0]["initial"], {"initiation_yield": .4})
                    self.assertEqual(solves.call_args_list[0].kwargs["material"].kp_ref, material.kp_ref)
                    source_initial = source.material.initiation_yield
                else:
                    growth, joint = stages
                    source_initial = .4
                self.assertEqual(growth.starts[0]["initial"], {"kp_ref": 1.5})
                self.assertEqual(joint.starts[0]["initial"],
                                 {"kp_ref": growth.material.kp_ref, "initiation_yield": source_initial})

    def test_custom_workbook_fits_only_selected_parameter(self):
        true_material = Material(kp_ref=5., Z0=0., wavelength_nm=405.)
        experiment = Experiment(n_cells=3, thermal="isothermal")
        solver = SolverConfig(backend="cpu", dt_max_s=.25)
        times = np.arange(0., 5., .5)
        y = simulate(true_material, times, replace(experiment, n_cells=5), replace(solver, dt_max_s=.125))
        with TemporaryDirectory() as directory:
            dest = Path(directory)
            workbook = dest / "resin.xlsx"
            pd.DataFrame({"minutes": times / 60., "fraction": y.observed_conversion}).to_excel(
                workbook, sheet_name="Resin", index=False)
            try:
                state = run_example(
                    dest, DATA_FILE=workbook, SHEET_NAME="Resin", TIME_COLUMN="minutes",
                    CONVERSION_COLUMN="fraction", TIME_UNIT="min", CONVERSION_UNIT="fraction",
                    EXPORT_EXCEL=False, MATERIAL=true_material.updated(kp_ref=3.),
                    EXPERIMENT=experiment, SOLVER=solver, OPTIMIZER=OptimizerConfig(n_starts=1, verbose=False),
                    FIT_PARAMETERS=[FitParameter("kp_ref", 1., 7., initial=2.)], REFINED_CELLS=5, REFINED_DT_S=.125,
                )
            finally:
                plt.close("all")
            final = state["fit"]
            self.assertEqual([len(stage.parameters) for stage in state["stages"]], [1, 1, 1])
            self.assertAlmostEqual(state["stages"][0].starts[0]["initial"]["kp_ref"], 2.)
            self.assertAlmostEqual(final.material.kp_ref, 5., delta=.001)
            fixed = asdict(final.material)
            fixed.pop("kp_ref")
            self.assertEqual(fixed, {k: v for k, v in asdict(true_material).items() if k != "kp_ref"})
            self.assertTrue((dest / "calibration.json").is_file())
            self.assertFalse((dest / "calibration.xlsx").exists())
            self.assertTrue((dest / "calibration_fit.png").is_file())

    @unittest.skipUnless(os.getenv("TVPSIM_FULL_FIT_BACKEND"), "Optional full calibration")
    def test_full_bundled_fit(self):
        """Set TVPSIM_FULL_FIT_BACKEND=cpu or gpu. Set TVPSIM_GPU_CONTEXT=egl for headless GPUs."""
        with TemporaryDirectory() as directory:
            try:
                state = run_example(Path(directory), backend=os.environ["TVPSIM_FULL_FIT_BACKEND"],
                                    context=os.getenv("TVPSIM_GPU_CONTEXT"))
            finally:
                plt.close("all")
            final = state["fit"]
            expected = [.84287, 1.868, 6.0684, .0561575, 16.0151, .0555168]
            np.testing.assert_allclose([getattr(final.material, key) for key, _, _ in BOUNDS],
                                       expected, rtol=5e-4, atol=0.)
            prediction = final.simulations[0].observed_conversion
            exported = pd.read_excel(Path(directory) / "calibration.xlsx", sheet_name="Measurements")
            np.testing.assert_allclose(exported["predicted_percent"], 100. * prediction, atol=1e-10)
            residual = 100. * (prediction - state["data"].conversion)
            self.assertAlmostEqual(np.sqrt(np.mean(residual**2)), .2735, delta=.0005)
            self.assertAlmostEqual(np.max(np.abs(residual)), .7046, delta=.003)
