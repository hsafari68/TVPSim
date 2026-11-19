from dataclasses import dataclass, field
import numpy as np
from .parameters import Material, pack_material
from .kinetics import HAS_NUMBA, absorption_per_PI, photon_factor, rates, oxygen_diffusivity


@dataclass(frozen=True)
class LightProfile:
    """Piecewise-constant multiplier of incident irradiance, right-continuous.

    Before the first time the multiplier is zero. After the last time it is
    the last value. A shutter stop must be an explicit event with value zero.
    """
    times_s: tuple = (0.0,)
    values: tuple = (1.0,)

    def __post_init__(self):
        t, v = np.asarray(self.times_s), np.asarray(self.values)
        if len(t) != len(v) or len(t) == 0 or np.any(np.diff(t) <= 0):
            raise ValueError("Light event times must be strictly increasing and match values")
        if not np.all(np.isfinite(t)) or np.any(t < 0) or not np.all(np.isfinite(v)) or np.any(v < 0):
            raise ValueError("Light times and multipliers must be finite and nonnegative")

    def at(self, t):
        j = np.searchsorted(self.times_s, t, side="right") - 1
        return 0.0 if j < 0 else float(self.values[j])

    @classmethod
    def constant(cls, start_s=0.0, stop_s=None):
        return cls((start_s,), (1.0,)) if stop_s is None else cls((start_s, stop_s), (1.0, 0.0))


@dataclass(frozen=True)
class Experiment:
    thickness_m: float = 5.0e-4
    n_cells: int = 60
    irradiance_mW_cm2: float = 10.0
    initial_temperature_K: float = 295.0
    light: LightProfile = field(default_factory=LightProfile)
    optics: str = "dynamic"  # evolving PI attenuation; static PI0 is an approximation
    observation: str = "atr_uniform"  # atr_uniform, atr_exponential, transmission
    atr_depth_m: float = 20.0e-6
    atr_penetration_m: float = 1.0e-6  # amplitude 1/e depth; intensity exp(-2x/dp)
    thermal: str = "transient"  # transient, isothermal, adiabatic
    oxygen_top: str = "no_flux"
    oxygen_bottom: str = "no_flux"
    oxygen_top_value: float = 1.02
    oxygen_bottom_value: float = 1.02
    oxygen_top_transfer_m_s: float = 0.0
    oxygen_bottom_transfer_m_s: float = 0.0
    thermal_top: str = "no_flux"
    thermal_bottom: str = "fixed"
    thermal_top_value_K: float = 295.0
    thermal_bottom_value_K: float = 295.0
    thermal_top_h_W_m2_K: float = 0.0
    thermal_bottom_h_W_m2_K: float = 0.0

    def validate(self):
        if self.thickness_m <= 0 or self.n_cells < 2 or int(self.n_cells) != self.n_cells:
            raise ValueError("Positive slab thickness and integer n_cells >= 2 required")
        if self.irradiance_mW_cm2 < 0 or self.initial_temperature_K <= 0:
            raise ValueError("Nonnegative irradiance and positive absolute temperature required")
        if self.optics not in {"static", "dynamic"}:
            raise ValueError("optics must be static or dynamic")
        if self.thermal not in {"transient", "isothermal", "adiabatic"}:
            raise ValueError("Unknown thermal model")
        if self.observation not in {"atr_uniform", "atr_exponential", "transmission"}:
            raise ValueError("Unknown observation model")
        if self.atr_depth_m <= 0 or self.atr_penetration_m <= 0:
            raise ValueError("Positive ATR length scales required")
        for name in ("oxygen_top", "oxygen_bottom", "thermal_top", "thermal_bottom"):
            if getattr(self, name) not in {"no_flux", "fixed", "robin"}:
                raise ValueError(f"Unknown boundary mode: {name}")
        for name in ("oxygen_top_value", "oxygen_bottom_value", "oxygen_top_transfer_m_s", "oxygen_bottom_transfer_m_s", "thermal_top_h_W_m2_K", "thermal_bottom_h_W_m2_K"):
            if getattr(self, name) < 0 or not np.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite and nonnegative")
        for name in ("thickness_m", "irradiance_mW_cm2", "initial_temperature_K", "atr_depth_m", "atr_penetration_m", "thermal_top_value_K", "thermal_bottom_value_K"):
            if not np.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        return self


@dataclass(frozen=True)
class SolverConfig:
    backend: str = "cpu"
    dt_max_s: float = 0.2
    reaction_tolerance: float = 1e-8
    reaction_max_iterations: int = 60
    retry_halvings: int = 2
    gpu_context: str = "glfw"  # egl for headless rendering
    gpu_kernel: str = "auto"  # auto uses the compatible Thomas transport kernel
    gpu_steps_per_dispatch: int = 128  # bounded chunks for display-driver responsiveness
    gpu_profile: bool = False  # collect OpenGL execution timing

    def validate(self):
        if self.backend not in {"cpu", "gpu"} or not np.isfinite(self.dt_max_s) or self.dt_max_s <= 0:
            raise ValueError("backend must be cpu or gpu and dt_max_s positive")
        if not 0 < self.reaction_tolerance < 1 or self.reaction_max_iterations < 1 or self.retry_halvings < 0:
            raise ValueError("Invalid nonlinear solver controls")
        if self.gpu_kernel not in {"auto", "parallel", "compatible"}:
            raise ValueError("gpu_kernel must be auto, parallel or compatible")
        if not 1 <= self.gpu_steps_per_dispatch <= 256 or int(self.gpu_steps_per_dispatch) != self.gpu_steps_per_dispatch:
            raise ValueError("gpu_steps_per_dispatch must be an integer from 1 to 256")
        return self


class ConvergenceError(RuntimeError):
    pass


def observation_weights(experiment):
    e = experiment.validate()
    edges = np.linspace(0, e.thickness_m, e.n_cells + 1)
    if e.observation == "transmission":
        return np.full(e.n_cells, 1.0 / e.n_cells)
    # Distance from bottom diamond surface, exact cell integrals.
    near = e.thickness_m - edges[1:]
    far = e.thickness_m - edges[:-1]
    if e.observation == "atr_uniform":
        w = np.maximum(0.0, np.minimum(far, e.atr_depth_m) - near)
    else:
        a = 2.0 / e.atr_penetration_m
        w = np.exp(-a * near) * (-np.expm1(-a * (far - near)))
    return w / w.sum()


def build_schedule(times, light, dt_max):
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or len(times) == 0 or np.any(np.diff(times) <= 0) or np.any(times < 0) or not np.all(np.isfinite(times)):
        raise ValueError("Output times must be finite, nonnegative, strictly increasing")
    knots = np.unique(np.r_[0.0, times, [t for t in light.times_s if t <= times[-1]]])
    ends, levels, at_step = [], [], {}
    at_step[0.0] = 0
    for a, b in zip(knots[:-1], knots[1:]):
        n = max(1, int(np.ceil((b - a) / dt_max - 1e-12)))
        ends.extend(np.linspace(a, b, n + 1)[1:])
        levels.extend([light.at((a + b) * 0.5)] * n)
        at_step[float(b)] = len(ends)
    return np.asarray(ends), np.asarray(levels), np.asarray([at_step[float(t)] for t in times], dtype=np.int64)


@dataclass
class SimulationResult:
    times_s: np.ndarray
    state: np.ndarray
    observed_conversion: np.ndarray
    volume_conversion: np.ndarray
    z_m: np.ndarray
    material: Material
    experiment: Experiment
    solver: SolverConfig
    diagnostics: dict

    @property
    def conversion(self):
        return 1 - self.state[:, :, 0] / self.material.M0

    def rate_fields(self):
        p = pack_material(self.material)
        shape = self.state.shape[:2]
        kp, kt, kz, D = (np.empty(shape) for _ in range(4))
        for i in range(shape[0]):
            for j in range(shape[1]):
                kp[i, j], kt[i, j], kz[i, j] = rates(self.state[i, j, 0], self.state[i, j, 4], p)
                D[i, j] = oxygen_diffusivity(self.state[i, j, 0], self.state[i, j, 4], self.experiment.initial_temperature_K, p)
        # Each hazard is a reaction rate per radical in s^-1.
        return {"kp": kp, "kt": kt, "kz": kz, "D_oxygen": D,
                "oxygen_hazard": kz * self.state[:, :, 2],
                "propagation_hazard": kp * self.state[:, :, 0],
                "termination_hazard": 2 * kt * self.state[:, :, 3]}


class ForwardModel:
    """Reusable model/context. CPU and GPU perform identical operator splits."""
    def __init__(self, experiment=None, solver=None):
        self.experiment = (experiment or Experiment()).validate()
        self.solver = (solver or SolverConfig()).validate()
        self._gpu = None

    def close(self):
        if self._gpu is not None:
            self._gpu.close()
            self._gpu = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def prepare(self):
        """Initialize the selected backend and return device information."""
        if self.solver.backend == "gpu":
            if self._gpu is None:
                from .gpu import GPUKernel
                self._gpu = GPUKernel(self.solver.gpu_context, self.solver.gpu_kernel,
                                      self.solver.gpu_steps_per_dispatch, self.solver.gpu_profile)
            self._gpu.prepare(self.experiment.n_cells)
            return self._gpu.info.copy()
        return {"engine": "CPU"}

    def run_many(self, materials, times_s):
        """Independent candidates; GPU computes one slab per workgroup.

        Failed candidates are retried with smaller timesteps by run(), using
        the same convergence policy as single-candidate execution.
        """
        from .cpu import pack_experiment
        materials = list(materials)
        if self.solver.backend == "cpu":
            return [self.run(m, times_s) for m in materials]
        if not materials:
            return []
        self.prepare()
        times = np.asarray(times_s, dtype=float)
        ends, levels, output_steps = build_schedule(times, self.experiment.light, self.solver.dt_max_s)
        ps = np.array([pack_material(m) for m in materials])
        es = np.array([pack_experiment(self.experiment, m) for m in materials])
        fields, statuses, errors = self._gpu.run_batch(ps, es, ends, levels, output_steps,
                    self.solver.reaction_tolerance, self.solver.reaction_max_iterations)
        return [self.run(m, times) if status else self._result(m, times, field, ends, 0, error, self._gpu.info.copy())
                for m, field, status, error in zip(materials, fields, statuses, errors)]

    def run(self, material, times_s):
        from .cpu import cpu_run, pack_experiment
        times = np.asarray(times_s, dtype=float)
        p = pack_material(material)
        cfg = pack_experiment(self.experiment, material)
        dt = self.solver.dt_max_s
        for attempt in range(self.solver.retry_halvings + 1):
            ends, levels, output_steps = build_schedule(times, self.experiment.light, dt)
            if self.solver.backend == "cpu":
                fields, status, worst = cpu_run(p, cfg, ends, levels, output_steps,
                                               self.solver.reaction_tolerance, self.solver.reaction_max_iterations)
                extra = {"engine": "Numba CPU" if HAS_NUMBA else "Python CPU"}
            else:
                self.prepare()
                fields, status, worst = self._gpu.run(p, cfg, ends, levels, output_steps,
                                                      self.solver.reaction_tolerance, self.solver.reaction_max_iterations)
                extra = self._gpu.info.copy()
            if status == 0:
                break
            dt *= 0.5
        else:
            detail = self._gpu.failure_description() if self.solver.backend == "gpu" else f"CPU; last attempted dt={dt*2:g} s"
            raise ConvergenceError(f"Local implicit reaction failed at step {status} after "
                                   f"{self.solver.retry_halvings+1} attempts. {detail}")
        return self._result(material, times, fields, ends, attempt, worst, extra)

    def _result(self, material, times, fields, ends, attempt, worst, extra):
        if not np.all(np.isfinite(fields)) or np.min(fields[:, :, :4]) < -1e-10 or np.min(fields[:, :, 4]) <= 0:
            raise ConvergenceError("Nonfinite or nonphysical state returned by solver")
        weights = observation_weights(self.experiment)
        conversion = 1 - fields[:, :, 0] / material.M0
        dz = self.experiment.thickness_m / self.experiment.n_cells
        diag = {"steps": len(ends), "requested_dt_max_s": self.solver.dt_max_s,
                "actual_dt_max_s": float(np.max(np.diff(np.r_[0.0, ends]))) if len(ends) else 0.0,
                "retry_halvings_used": attempt, "max_reaction_residual": float(worst),
                "min_oxygen_mol_m3": float(fields[:, :, 2].min()),
                "max_temperature_K": float(fields[:, :, 4].max()), **extra}
        return SimulationResult(times, fields, conversion @ weights, conversion.mean(axis=1),
                                (np.arange(self.experiment.n_cells) + 0.5) * dz,
                                material, self.experiment, self.solver, diag)


def simulate(material=None, times_s=None, experiment=None, solver=None):
    times_s = np.arange(0, 125, 4) if times_s is None else times_s
    with ForwardModel(experiment, solver) as forward:
        return forward.run(material or Material(), times_s)


def experiment_from_dict(data):
    data = dict(data)
    if "light" in data and isinstance(data["light"], dict):
        data["light"] = LightProfile(tuple(data["light"]["times_s"]), tuple(data["light"]["values"]))
    return Experiment(**data)


def optical_profile(material, experiment, PI=None, *, multiplier=1.0):
    """Cell-mean irradiance and absorbed power in the current optical state.

    For dynamic optics and piecewise-uniform PI the integrated absorbed power
    equals incident minus transmitted power. Static optics is an optional
    small-bleaching approximation, declared explicitly.
    """
    experiment.validate();material.validate()
    pi = np.full(experiment.n_cells,material.PI0) if PI is None else np.asarray(PI,float)
    if pi.shape != (experiment.n_cells,) or np.any(pi<0):
        raise ValueError("PI must be a nonnegative concentration per cell")
    optical_pi = pi if experiment.optics=="dynamic" else np.full_like(pi,material.PI0)
    tau=absorption_per_PI(material)*optical_pi*experiment.thickness_m/experiment.n_cells
    factor=np.divide(-np.expm1(-tau),tau,out=np.ones_like(tau),where=tau>0)
    irradiance=experiment.irradiance_mW_cm2*10*multiplier*np.exp(-np.cumsum(tau)+tau)*factor
    return {"irradiance_W_m2":irradiance,"absorbed_power_W_m3":absorption_per_PI(material)*pi*irradiance,
            "absorbed_photons_mol_m3_s":photon_factor(material)*pi*irradiance,
            "transmitted_W_m2":float(experiment.irradiance_mW_cm2*10*multiplier*np.exp(-tau.sum()))}
