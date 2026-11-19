"""FTIR calibration and three-dimensional photopolymerization simulation."""
__version__ = "5.0.4"
from .parameters import Material, UNITS, ASSUMPTIONS
from .model import Experiment, LightProfile, SolverConfig, ForwardModel, SimulationResult, simulate, ConvergenceError, optical_profile
from .data import FTIRData, load_ftir, bundled_data_path
from .calibration import FitParameter, OptimizerConfig, CalibrationCase, FitResult, calibrate, staged_calibration, baseline_parameters, minimal_parameters, load_calibration, restore_fit
