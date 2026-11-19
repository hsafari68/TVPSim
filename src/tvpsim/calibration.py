"""Bounded estimation of material parameters from FTIR conversion measurements."""
from dataclasses import dataclass, asdict, field, replace
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
import json
import time
import numpy as np
from scipy.optimize import least_squares, minimize, differential_evolution
from scipy.sparse.linalg import LinearOperator
from .parameters import Material, PARAMETER_NAMES, UNITS
from . import __version__
from .model import Experiment, SolverConfig, ForwardModel, ConvergenceError, experiment_from_dict
from .data import FTIRData


@dataclass(frozen=True)
class FitParameter:
    name: str
    lower: float
    upper: float
    initial: float | None = None
    transform: str = "log"

    def __post_init__(self):
        if self.name not in PARAMETER_NAMES:
            raise ValueError(f"Unknown material parameter {self.name}")
        if self.transform not in {"log", "linear"} or not np.isfinite([self.lower, self.upper]).all() or self.lower >= self.upper:
            raise ValueError(f"Invalid bounds or transform for {self.name}")
        if self.transform == "log" and self.lower <= 0:
            raise ValueError("Log-transformed parameters need strictly positive lower bounds")

    def encode(self, x):
        return np.log(x) if self.transform == "log" else x

    def decode(self, x):
        return np.exp(x) if self.transform == "log" else x


@dataclass(frozen=True)
class OptimizerConfig:
    method: str = "least_squares"
    least_squares_method: str = "trf"
    loss: str = "linear"
    max_nfev: int = 350
    n_starts: int = 3
    seed: int = 2026
    start_spread: float = 0.55  # encoded-coordinate SD, around supplied starting point
    residual_scale: float = 0.01  # residual scaling when standard deviations are unavailable
    finite_difference_step: float = 1e-4
    ftol: float = 1e-9
    xtol: float = 1e-9
    gtol: float = 1e-8
    verbose: bool = True
    options: dict = field(default_factory=dict)
    progress_every: int = 20
    progress_seconds: float = 2.0
    batch_gpu_jacobian: bool = True
    fuse_gpu_objective_jacobian: bool = True


@dataclass(frozen=True)
class CalibrationCase:
    data: FTIRData
    experiment: Experiment = field(default_factory=Experiment)
    # Shared material parameters are fit across cases; each has its own light,
    # observation, thermal and geometry configuration. Material-specific shared
    # concentrations must genuinely be the same across these cases.


@dataclass
class FitResult:
    material: Material
    parameters: list
    optimizer: OptimizerConfig
    solver: SolverConfig
    cases: list
    simulations: list
    scores: dict
    starts: list
    history: list
    jacobian: np.ndarray
    identifiability: dict
    created_utc: str
    elapsed_s: float
    stage: str = "joint"
    stage_history: list = field(default_factory=list)

    def parameter_table(self):
        import pandas as pd
        specs = {p.name: p for p in self.parameters}
        rows = []
        for name, value in asdict(self.material).items():
            spec = specs.get(name)
            rows.append({"parameter": name, "value": value, "units": UNITS.get(name, "dimensionless"),
                         "role": "fitted" if spec else "fixed",
                         "initial": self.starts[0]["initial"].get(name) if spec else value,
                         "lower": spec.lower if spec else None, "upper": spec.upper if spec else None,
                         "transform": spec.transform if spec else None})
        return pd.DataFrame(rows)

    def to_dict(self):
        return {"schema": "tvpsim.ftir.calibration/1", "package_version": __version__,
                "created_utc": self.created_utc, "stage": self.stage, "stage_history": self.stage_history,
                "material": asdict(self.material), "fit_parameters": [asdict(p) for p in self.parameters],
                "optimizer": asdict(self.optimizer), "solver": asdict(self.solver),
                "scores": self.scores, "starts": self.starts, "history": self.history,
                "jacobian": self.jacobian.tolist(), "identifiability": self.identifiability,
                "elapsed_s": self.elapsed_s,
                "cases": [{"name": c.data.name, "source": c.data.source, "source_sha256": c.data.source_sha256,
                           "columns": c.data.columns, "times_s": c.data.times_s.tolist(), "conversion": c.data.conversion.tolist(),
                           "sigma_conversion": None if c.data.sigma_conversion is None else c.data.sigma_conversion.tolist(),
                           "experiment": asdict(c.experiment), "prediction": s.observed_conversion.tolist(),
                           "solver_diagnostics": s.diagnostics} for c, s in zip(self.cases, self.simulations)],
                "limitations": ["Estimates are conditional on optical input, geometry, oxygen, observation and fixed kinetic anchors.",
                                "One trajectory does not validate transfer to printing or independently identify every microscopic rate."]}

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), indent=2, allow_nan=False)
        staged = None
        try:
            with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as stream:
                staged = Path(stream.name)
                stream.write(payload)
            staged.replace(path)
        finally:
            if staged is not None:
                staged.unlink(missing_ok=True)
        return path


def scores_from_predictions(cases, predictions, n_parameters, loss="linear"):
    y = np.concatenate([c.data.conversion for c in cases])
    pred = np.concatenate(predictions)
    residual = pred - y
    n = len(y)
    rss = float(residual @ residual)
    tss = float(np.sum((y - y.mean()) ** 2))
    # The common unknown Gaussian variance counts as one additional parameter.
    k = n_parameters + 1
    known_sigma = all(c.data.sigma_conversion is not None for c in cases)
    result = {"n_observations": n, "n_fitted_parameters": n_parameters, "rss_conversion_fraction2": rss,
              "rmse_percentage_points": float(np.sqrt(rss / n) * 100),
              "mae_percentage_points": float(np.mean(np.abs(residual)) * 100),
              "max_error_percentage_points": float(np.max(np.abs(residual)) * 100),
              "r_squared": 1 - rss / tss if tss else None,
              "information_criteria_assumption": "Indicative independent Gaussian errors; single-trajectory serial correlation can invalidate rankings."}
    if loss == "linear":
        if known_sigma:
            sigma = np.concatenate([c.data.sigma_conversion for c in cases])
            neg2ll = float(np.sum((residual / sigma)**2 + np.log(2 * np.pi * sigma**2)))
            k = n_parameters
        elif all(c.data.sigma_conversion is None for c in cases):
            neg2ll = n * (np.log(2 * np.pi * max(rss / n, 1e-300)) + 1)
        else:
            neg2ll = None
        if neg2ll is not None:
            result.update(AIC=float(neg2ll + 2*k), BIC=float(neg2ll + k*np.log(n)),
                          AICc=float(neg2ll + 2*k + 2*k*(k+1)/(n-k-1)) if n > k+1 else None)
    # Within each series lag-1 residual correlation; not a hypothesis test.
    correlations = []
    for c, p in zip(cases, predictions):
        r = p - c.data.conversion
        correlations.append(float(np.corrcoef(r[:-1], r[1:])[0, 1]) if len(r) > 3 and np.std(r[:-1]) > 0 and np.std(r[1:]) > 0 else None)
    result["residual_lag1_by_case"] = correlations
    return result


def jacobian_diagnostics(jacobian, parameters, encoded_best, lower, upper):
    _, s, vt = np.linalg.svd(jacobian, full_matrices=False)
    rank = int(np.sum(s > (s[0] * 1e-8 if len(s) and s[0] else 1e-12)))
    condition = float(s[0]/s[-1]) if len(s) and s[-1] > 0 else None
    near = [p.name for p, x, lo, hi in zip(parameters, encoded_best, lower, upper) if min(x-lo, hi-x) < 0.01*(hi-lo)]
    norms = np.sqrt(np.sum(jacobian**2, axis=0))
    normalized = jacobian / np.maximum(norms, 1e-30)
    return {"coordinate_system": "Declared log/linear optimizer coordinates; data residuals only",
            "singular_values": s.tolist(), "numerical_rank": rank,
            "condition_number": condition, "near_bounds": near,
            "column_cosines": (normalized.T @ normalized).tolist(),
            "weakest_direction": dict(zip([p.name for p in parameters], vt[-1].tolist())) if len(s) else {},
            "interpretation": "Local sensitivity only. Profiles and experiment changes are needed; SVD is not proof of global identifiability."}


def calibrate(data=None, *, experiment=None, cases=None, material=None, parameters=None,
              solver=None, optimizer=None, stage="joint", forward_model=None):
    """Estimate shared material parameters from one or more conversion traces.

    Each starting point yields a separate optimization. Uncertainty columns
    give standard-deviation weights; otherwise weights are equal, with a
    common numerical residual scaling that leaves the least-squares optimum
    unchanged. ``options`` is passed to the chosen SciPy optimizer.
    """
    if cases is None:
        if data is None:
            raise ValueError("Provide FTIR data or cases")
        cases = [CalibrationCase(data, experiment or Experiment())]
    if not cases:
        raise ValueError("At least one calibration case is required")
    material = (material or Material()).validate()
    solver = (solver or SolverConfig()).validate()
    optimizer = optimizer or OptimizerConfig()
    parameters = list(baseline_parameters() if parameters is None else parameters)
    if not parameters or len({p.name for p in parameters}) != len(parameters):
        raise ValueError("Nonempty, unique fit parameter list required")
    if optimizer.residual_scale <= 0 or optimizer.n_starts < 1 or optimizer.max_nfev < 1:
        raise ValueError("Positive residual scale and at least one start required")
    if optimizer.method != "least_squares" and optimizer.loss != "linear":
        raise ValueError("Nonlinear loss is supported by least_squares only")
    bounded_methods={"least_squares","Powell","Nelder-Mead","L-BFGS-B","TNC","SLSQP","trust-constr","differential_evolution"}
    if optimizer.method not in bounded_methods:
        raise ValueError(f"Choose a bounded optimizer: {sorted(bounded_methods)}")
    if optimizer.method=="least_squares" and {"loss","method","bounds"}.intersection(optimizer.options):
        raise ValueError("Set loss and least_squares_method on OptimizerConfig; parameter bounds belong to FitParameter")
    if optimizer.progress_every < 1 or optimizer.progress_seconds <= 0:
        raise ValueError("Progress intervals must be positive")
    if optimizer.loss not in {"linear", "soft_l1", "huber", "cauchy", "arctan"}:
        raise ValueError("Choose a supported SciPy loss")
    if optimizer.options.get("f_scale", 1.0) <= 0:
        raise ValueError("f_scale must be positive")
    lo = np.array([p.encode(p.lower) for p in parameters])
    hi = np.array([p.encode(p.upper) for p in parameters])
    x0 = np.array([p.encode(getattr(material, p.name) if p.initial is None else p.initial) for p in parameters])
    if not np.all(np.isfinite(x0)) or np.any(x0 < lo) or np.any(x0 > hi):
        raise ValueError("Initial values must lie within declared bounds")
    relative_diff_step = optimizer.options.get("diff_step",optimizer.finite_difference_step)
    if relative_diff_step is not None:
        relative_diff_step = np.asarray(relative_diff_step,dtype=float)
        if relative_diff_step.shape not in {(),(len(parameters),)} or not np.all(np.isfinite(relative_diff_step)):
            raise ValueError("diff_step must be None, a finite scalar, or one finite value per fit parameter")
        relative_diff_step = np.broadcast_to(relative_diff_step,(len(parameters),))
    if forward_model is not None:
        if len(cases) != 1 or forward_model.experiment != cases[0].experiment or forward_model.solver != solver:
            raise ValueError("A supplied ForwardModel must match the experiment and SolverConfig exactly")
        models = [forward_model]
    else:
        models = [ForwardModel(c.experiment, solver) for c in cases]
    history, starts = [], []
    clock = time.perf_counter()
    optimization_clock = None
    start_clock = None
    current_start = 0
    best_seen, best_rmse = np.inf, None
    start_best_seen, start_best_rmse = np.inf, None
    start_printed = False
    last_print, last_eval = clock, 0
    failed_count = 0
    cached_x, cached_r, cached_sims, cached_jac = None, None, None, None
    accepted_x, accepted_r, accepted_sims = None, None, None
    objective_requests, jacobian_requests = 0, 0
    gpu_batch_requests, gpu_candidate_requests = 0, 0
    fuse_gpu = (solver.backend == "gpu" and optimizer.method == "least_squares"
                and optimizer.batch_gpu_jacobian and optimizer.fuse_gpu_objective_jacobian
                and "jac" not in optimizer.options)

    def decode(x):
        return material.updated(**{p.name: float(p.decode(v)) for p, v in zip(parameters, x)})

    def residuals(simulations):
        return np.concatenate([(s.observed_conversion-c.data.conversion) /
            (c.data.sigma_conversion if c.data.sigma_conversion is not None else optimizer.residual_scale)
            for c, s in zip(cases, simulations)])

    def raw(x):
        nonlocal gpu_batch_requests, gpu_candidate_requests
        m = decode(x)
        if solver.backend == "gpu":
            gpu_batch_requests += len(models)
            gpu_candidate_requests += len(models)
        simulations = [f.run(m, c.data.times_s) for f, c in zip(models, cases)]
        return residuals(simulations), simulations

    def objective_cost(r):
        # Rank starts and record their histories using SciPy's robust objective.
        scale = float(optimizer.options.get("f_scale", 1.0))
        z = (r/scale)**2
        if optimizer.loss == "linear": rho = z
        elif optimizer.loss == "soft_l1": rho = 2*(np.sqrt(1+z)-1)
        elif optimizer.loss == "huber": rho = np.where(z <= 1, z, 2*np.sqrt(z)-1)
        elif optimizer.loss == "cauchy": rho = np.log1p(z)
        else: rho = np.arctan(z)
        return float(0.5*scale**2*np.sum(rho))

    def record(x, r, simulations, failed=None, phase="optimization"):
        nonlocal best_seen, best_rmse, start_best_seen, start_best_rmse, start_printed, last_print, last_eval, failed_count
        cost = objective_cost(r)
        rms = None if failed else scores_from_predictions(cases,
                [v.observed_conversion for v in simulations], len(parameters), optimizer.loss)["rmse_percentage_points"]
        fitting = phase != "final sensitivity"
        if fitting and cost < best_seen and failed is None:
            best_seen, best_rmse = cost, rms
        if fitting and cost < start_best_seen and failed is None:
            start_best_seen, start_best_rmse = cost, rms
        if failed: failed_count += 1
        audit = {} if failed else {"max_step_halvings": max(v.diagnostics["retry_halvings_used"] for v in simulations),
                "max_reaction_residual": max(v.diagnostics["max_reaction_residual"] for v in simulations)}
        history.append({"evaluation": len(history)+1, "start": current_start,
                "elapsed_s": time.perf_counter()-clock, "scaled_half_sse": float(r@r/2),
                "optimization_elapsed_s": 0.0 if optimization_clock is None else time.perf_counter()-optimization_clock,
                "best_scaled_half_sse": min(float(r@r/2), history[-1]["best_scaled_half_sse"]) if history else float(r@r/2),
                "objective_cost": cost, "best_objective_cost": float(best_seen) if np.isfinite(best_seen) else None,
                "rmse_percentage_points": rms, "best_rmse_percentage_points": best_rmse,
                "start_best_rmse_percentage_points": start_best_rmse,
                "failure": failed, "phase": phase, **audit,
                **{p.name: float(p.decode(v)) for p, v in zip(parameters, x)}})
        now = time.perf_counter()
        if fitting and optimizer.verbose and (not start_printed or len(history)-last_eval >= optimizer.progress_every
                                  or now-last_print >= optimizer.progress_seconds):
            error_text = "no successful solve yet" if start_best_rmse is None else f"start best RMSE {start_best_rmse:.4f} pp"
            overall = "" if best_rmse is None else f" | overall best {best_rmse:.4f} pp"
            elapsed = now-(start_clock if start_clock is not None else now)
            print(f"  candidate evaluation {len(history):5d} | {error_text}{overall} | optimization elapsed {elapsed:.1f} s | failed solves {failed_count}", flush=True)
            last_print, last_eval = now, len(history)
            start_printed = True
        if failed and optimizer.verbose and failed_count <= 3:
            print(f"  Solve rejected: {failed}", flush=True)

    def objective(x):
        nonlocal cached_x, cached_r, cached_sims, cached_jac, objective_requests
        nonlocal best_seen, best_rmse, start_best_seen, start_best_rmse, start_printed, last_print, last_eval
        objective_requests += 1
        if fuse_gpu and cached_x is not None and np.array_equal(x, cached_x) and cached_jac is not None and cached_sims is not None:
            # Reuse the residual for the current GPU trial.
            cost = objective_cost(cached_r)
            rms = scores_from_predictions(cases, [s.observed_conversion for s in cached_sims],
                                          len(parameters), optimizer.loss)["rmse_percentage_points"]
            if cost < best_seen: best_seen, best_rmse = cost, rms
            if cost < start_best_seen: start_best_seen, start_best_rmse = cost, rms
            if optimizer.verbose and not start_printed:
                print(f"  Reusing cached GPU residual and derivatives; start best RMSE {rms:.4f} pp.", flush=True)
                start_printed = True
                last_print, last_eval = time.perf_counter(),len(history)
            return cached_r.copy()
        try:
            if fuse_gpu:
                points, deltas = derivative_points(x)
                try:
                    values, simulations = batch_values([x]+points)
                except (ConvergenceError, ValueError, FloatingPointError):
                    # A bad perturbation must not discard a valid base point.
                    independent = [single_value(point,phase="optimization" if i==0 else "fused perturbation")
                                   for i,point in enumerate([x]+points)]
                    values, simulations = [v[0] for v in independent], [v[1] for v in independent]
                else:
                    for i,(point,value,items) in enumerate(zip([x]+points,values,simulations)):
                        record(point,value,items,phase="optimization" if i==0 else "fused perturbation")
                r, sims = values[0], simulations[0]
                cached_jac = np.column_stack([(value-r)/delta for value,delta in zip(values[1:],deltas)])
            else:
                r, sims = raw(x)
                record(x, r, sims)
                cached_jac = None
        except (ConvergenceError, ValueError, FloatingPointError) as error:
            r = np.full(sum(len(c.data.times_s) for c in cases), 1e6)
            record(x, r, [], str(error))
            sims, cached_jac = None, None
        cached_x, cached_r = x.copy(), r.copy()
        cached_sims = sims
        return r

    def single_value(x, *, phase="finite difference", audit=True):
        try:
            r, sims = raw(x)
            if audit: record(x,r,sims,phase=phase)
            return r,sims
        except (ConvergenceError, ValueError, FloatingPointError) as error:
            r = np.full(sum(len(c.data.times_s) for c in cases),1e6)
            if audit: record(x,r,[],str(error),phase=phase)
            return r,None

    def batch_values(points):
        nonlocal gpu_batch_requests, gpu_candidate_requests
        ms = [decode(x) for x in points]
        if solver.backend == "gpu":
            gpu_batch_requests += len(models)
            gpu_candidate_requests += len(models)*len(ms)
        by_case = [f.run_many(ms, c.data.times_s) for f, c in zip(models, cases)]
        all_sims = [[items[i] for items in by_case] for i in range(len(points))]
        return [residuals(items) for items in all_sims], all_sims

    def evaluate_many(points, *, phase="finite difference", audit=True):
        # Independent parameter candidates share a schedule, not state.
        try:
            rr, all_sims = batch_values(points)
            if audit:
                for x, r, sims in zip(points, rr, all_sims): record(x, r, sims, phase=phase)
            return rr
        except (ConvergenceError, ValueError, FloatingPointError):
            # Retry each candidate separately to identify the failed solves.
            return [single_value(x,phase=phase,audit=audit)[0] for x in points]

    def derivative_points(x):
        points, deltas = [], []
        for j in range(len(parameters)):
            # Match SciPy's two-point relative diff_step convention, including
            # the sign of a log coordinate and bound-aware direction changes.
            sign = 1.0 if x[j] >= 0 else -1.0
            delta = (np.sqrt(np.finfo(float).eps)*sign*max(1.0,abs(x[j]))
                     if relative_diff_step is None else relative_diff_step[j]*sign*abs(x[j]))
            if x[j]+delta == x[j]:
                delta = np.sqrt(np.finfo(float).eps)*sign*max(1.0,abs(x[j]))
            if not lo[j] <= x[j]+delta <= hi[j]:
                if lo[j] <= x[j]-delta <= hi[j]: delta = -delta
                else: delta = hi[j]-x[j] if hi[j]-x[j] >= x[j]-lo[j] else lo[j]-x[j]
            point = x.copy();point[j] += delta
            points.append(point);deltas.append(point[j]-x[j])
        return points, deltas

    def batched_jacobian(x):
        nonlocal accepted_x, accepted_r, accepted_sims, jacobian_requests
        jacobian_requests += 1
        base = cached_r if cached_x is not None and np.array_equal(x, cached_x) else objective(x)
        if cached_sims is not None:
            accepted_x, accepted_r, accepted_sims = x.copy(), base.copy(), cached_sims
        if cached_jac is not None and np.array_equal(x, cached_x):
            # SciPy may modify the Jacobian in-place for robust losses.
            return cached_jac.copy()
        points, deltas = derivative_points(x)
        values = evaluate_many(points)
        return np.column_stack([(r-base)/delta for r, delta in zip(values, deltas)])

    random = np.random.default_rng(optimizer.seed)
    best = None
    try:
        if optimizer.verbose:
            print(f"\n{stage}: fit {len(parameters)} parameter(s) to {sum(len(c.data.times_s) for c in cases)} measurements.", flush=True)
            print("  Free parameters: "+", ".join(p.name for p in parameters), flush=True)
            print(f"  {solver.backend.upper()} forward solver; SciPy {optimizer.method}; {optimizer.n_starts} start(s). pp = percentage points.", flush=True)
        # Initialize once, before any optimizer evaluations, and reuse context.
        if solver.backend == "gpu":
            for f in models: info = f.prepare()
            if optimizer.verbose: print("  GPU ready: "+info["renderer"]+"; kernel "+info["gpu_kernel"], flush=True)
        preparation_s = time.perf_counter()-clock
        optimization_clock = time.perf_counter()
        if optimizer.verbose and solver.backend == "gpu":
            print(f"  GPU preparation: {preparation_s:.1f} s; optimization starts now.", flush=True)
        start_margin = np.minimum(1e-8, 0.25 * (hi - lo))
        for j in range(optimizer.n_starts):
            current_start = j+1
            initial = x0 if j==0 else np.clip(x0+random.normal(size=len(x0))*optimizer.start_spread, lo + start_margin, hi - start_margin)
            start_time = time.perf_counter()
            start_clock = start_time
            start_best_seen, start_best_rmse = np.inf, None
            start_printed = False
            last_print, last_eval = start_time, len(history)
            global_phase = None
            if optimizer.verbose: print(f"  Start {j+1}/{optimizer.n_starts}", flush=True)
            if optimizer.method == "least_squares":
                options = dict(method=optimizer.least_squares_method, loss=optimizer.loss,
                    max_nfev=optimizer.max_nfev, ftol=optimizer.ftol, xtol=optimizer.xtol,
                    gtol=optimizer.gtol, diff_step=optimizer.finite_difference_step, x_scale="jac")
                options.update(optimizer.options)
                if not optimizer.verbose: options["verbose"] = 0
                if solver.backend == "gpu" and optimizer.batch_gpu_jacobian and "jac" not in options:
                    options["jac"] = batched_jacobian
                opt = least_squares(objective, initial, bounds=(lo, hi), **options)
            elif optimizer.method == "differential_evolution":
                options = dict(maxiter=optimizer.max_nfev, popsize=8, tol=optimizer.ftol,
                    seed=optimizer.seed+j, polish=False, workers=1)
                options.update(optimizer.options)
                if not optimizer.verbose: options["disp"] = False
                if options.get("workers", 1) != 1:
                    raise ValueError("Parallel DE workers require per-process GPU contexts; use workers=1")
                opt = differential_evolution(lambda x: objective_cost(objective(x)), list(zip(lo,hi)), **options)
                global_phase = {"method": "differential_evolution", "success": bool(opt.success),
                    "message": str(opt.message), "nfev": int(opt.nfev), "nit": int(opt.nit)}
                opt = least_squares(objective, opt.x, bounds=(lo,hi), max_nfev=optimizer.max_nfev,
                    diff_step=optimizer.finite_difference_step, ftol=optimizer.ftol,
                    xtol=optimizer.xtol, gtol=optimizer.gtol, x_scale="jac")
            else:
                options = dict(maxfun=optimizer.max_nfev) if optimizer.method=="TNC" else dict(maxiter=optimizer.max_nfev)
                options.update(optimizer.options)
                if not optimizer.verbose:
                    options.pop("disp", None)
                    options.pop("iprint", None)
                    if optimizer.method == "trust-constr": options["verbose"] = 0
                opt = minimize(lambda x: objective_cost(objective(x)), initial, method=optimizer.method,
                    bounds=list(zip(lo,hi)), options=options)
            if cached_sims is not None and np.array_equal(opt.x, cached_x):
                final_r, sims = cached_r.copy(), cached_sims
            elif accepted_sims is not None and np.array_equal(opt.x, accepted_x):
                final_r, sims = accepted_r.copy(), accepted_sims
            else:
                final_r, sims = raw(opt.x)
                if solver.backend == "gpu": record(opt.x, final_r, sims, phase="start result")
            cost = objective_cost(final_r)
            rms = scores_from_predictions(cases, [v.observed_conversion for v in sims], len(parameters), optimizer.loss)["rmse_percentage_points"]
            starts.append({"start": j+1, "initial": {p.name: float(p.decode(v)) for p,v in zip(parameters,initial)},
                "final": {p.name: float(p.decode(v)) for p,v in zip(parameters,opt.x)},
                "success": bool(opt.success), "status": int(opt.status), "message": str(opt.message),
                "nfev": int(opt.nfev), "njev": int(opt.njev) if getattr(opt,"njev",None) is not None else None,
                "scaled_half_sse": float(final_r@final_r/2), "objective_cost": cost,
                "rmse_percentage_points": rms, "elapsed_s": time.perf_counter()-start_time,
                "global_phase": global_phase})
            if best is None or cost < best[0]:
                best = cost, opt, sims
            if optimizer.verbose:
                print(f"  Finished start {j+1}: RMSE {rms:.4f} pp; {time.perf_counter()-start_time:.1f} s; "+
                      ("converged" if opt.success else "stopped before convergence"), flush=True)
                print("  Stop reason: "+str(opt.message).replace("`", ""), flush=True)
        _, selected, sims = best
        xb = selected.x
        # A linear least-squares solve already has the residual Jacobian at
        # its solution. Robust loss rescales that matrix inside SciPy.
        if optimizer.loss == "linear" and optimizer.method in {"least_squares", "differential_evolution"}:
            jac = selected.jac
            if isinstance(jac, LinearOperator):
                jac = jac.matmat(np.eye(len(parameters)))
            elif hasattr(jac, "toarray"):
                jac = jac.toarray()
            jac = np.asarray(jac)
        else:
            points, deltas = [], []
            for j in range(len(parameters)):
                delta = optimizer.finite_difference_step * max(abs(xb[j]), 1.0)
                a, b = xb.copy(), xb.copy()
                a[j], b[j] = max(lo[j], xb[j] - delta), min(hi[j], xb[j] + delta)
                points.extend([a, b])
                deltas.append(b[j] - a[j])
            rr = evaluate_many(points, phase="final sensitivity", audit=solver.backend == "gpu")
            jac = np.column_stack([(rr[2*j+1] - rr[2*j]) / deltas[j] for j in range(len(parameters))])
        fitted = decode(xb)
        scores = scores_from_predictions(cases,[v.observed_conversion for v in sims],len(parameters),optimizer.loss)
        scores.update(actual_objective_evaluations=len(history), failed_forward_evaluations=failed_count,
                      recorded_forward_candidates=len(history),
                      optimizer_objective_requests=objective_requests, optimizer_jacobian_requests=jacobian_requests,
                      gpu_batch_requests=gpu_batch_requests, gpu_candidate_requests=gpu_candidate_requests,
                      gpu_fused_objective_jacobian=fuse_gpu, preparation_s=preparation_s,
                      all_starts_successful=all(v["success"] for v in starts), selected_start_successful=bool(selected.success))
        return FitResult(fitted,parameters,optimizer,solver,cases,sims,scores,starts,history,jac,
            jacobian_diagnostics(jac,parameters,xb,lo,hi),datetime.now(timezone.utc).isoformat(),time.perf_counter()-clock,stage)
    finally:
        if forward_model is None:
            for f in models: f.close()


def minimal_parameters():
    """Three-parameter comparator with fixed free-volume shape anchors."""
    return [FitParameter("initiation_yield", 0.02, 1.0),
            FitParameter("kp_ref", 0.05, 5000.0), FitParameter("Ap", 0.10, 8.0)]


def baseline_parameters():
    """Six-parameter conditional calibration; absolute kt/kz scales are fixed."""
    return minimal_parameters()+[FitParameter("fc_p",0.035,0.10),
                                 FitParameter("At",0.15,40.0),FitParameter("fc_t",0.035,0.10)]


def staged_calibration(data, *, experiment=None, material=None, parameters=None, solver=None,
                       optimizer=None, early_conversion_threshold=0.03, initialize=True,
                       refined_cells=None, refined_dt_s=None):
    """Initialize the fit, optimize the full trace, and optionally refit on a finer grid.

    The source coefficient is initialized on the leading observations through the
    conversion threshold. At least three such observations are needed. Each
    initialization and the final refinement use one start. The joint fit uses
    the number of starts set by the caller.
    """
    parameters = list(baseline_parameters() if parameters is None else parameters)
    if not parameters or len({p.name for p in parameters}) != len(parameters):
        raise ValueError("Nonempty, unique fit parameter list required")
    if not np.isfinite(early_conversion_threshold) or not 0 <= early_conversion_threshold <= 1:
        raise ValueError("early_conversion_threshold must be a fraction between zero and one")
    if (refined_cells is None) != (refined_dt_s is None):
        raise ValueError("Set both refined_cells and refined_dt_s when enabling grid refinement")
    experiment = experiment or Experiment()
    solver = solver or SolverConfig()
    optimizer = optimizer or OptimizerConfig()
    single_start = replace(optimizer, n_starts=1)
    initial_values = {p.name: p.initial for p in parameters if p.initial is not None}
    current = (material or Material()).validate()
    initial_material = current.updated(**initial_values).validate()
    if any(not p.lower <= getattr(initial_material, p.name) <= p.upper for p in parameters):
        raise ValueError("Initial values must lie within declared bounds")
    if refined_cells is not None:
        refined_experiment = replace(experiment, n_cells=refined_cells).validate()
        refined_solver = replace(solver, dt_max_s=refined_dt_s).validate()

    def fitted_guess(material, parameter):
        value = np.clip(getattr(material, parameter.name), parameter.lower, parameter.upper)
        return replace(parameter, initial=float(value))

    stages = []
    initialized_names = set()
    with ForwardModel(experiment, solver) as forward:
        if initialize:
            above = np.flatnonzero(data.conversion > early_conversion_threshold)
            early_count = int(above[0]) if above.size else len(data.times_s)
            source = [p for p in parameters if p.name == "initiation_yield"]
            if source and early_count >= 3:
                early = data.subset(slice(0, early_count), name="Early FTIR points")
                source_fit = calibrate(
                    early, material=current, experiment=experiment, parameters=source,
                    solver=solver, optimizer=single_start, forward_model=forward,
                    stage="Initialization 1: source from early points",
                )
                stages.append(source_fit)
                current = source_fit.material
                initialized_names.add("initiation_yield")
            elif source and optimizer.verbose:
                print("Skipping source initialization: fewer than three early observations.")
            growth = [p for p in parameters if p.name != "initiation_yield"]
            if growth:
                growth_fit = calibrate(
                    data, material=current, experiment=experiment, parameters=growth,
                    solver=solver, optimizer=single_start, forward_model=forward,
                    stage="Initialization 2: remaining parameters on full curve",
                )
                stages.append(growth_fit)
                current = growth_fit.material
                initialized_names.update(p.name for p in growth)

        # A parameter skipped during initialization keeps its declared starting guess.
        joint_parameters = [
            fitted_guess(current, p) if p.name in initialized_names else p
            for p in parameters
        ]
        final = calibrate(
            data, material=current, experiment=experiment,
            parameters=joint_parameters, solver=solver, optimizer=optimizer,
            forward_model=forward, stage="Joint full-curve calibration",
        )
        stages.append(final)

    if refined_cells is not None:
        final = calibrate(
            data, material=final.material, experiment=refined_experiment,
            parameters=[fitted_guess(final.material, p) for p in parameters], solver=refined_solver,
            optimizer=single_start, stage="Final joint calibration on refined grid",
        )
        stages.append(final)

    final.stage_history = [
        {
            "stage": result.stage,
            "n_observations": result.scores["n_observations"],
            "n_cells": result.cases[0].experiment.n_cells,
            "dt_max_s": result.solver.dt_max_s,
            "fit_parameters": [asdict(p) for p in result.parameters],
            "optimizer": asdict(result.optimizer),
            "starts": result.starts,
            "rmse_percentage_points": result.scores["rmse_percentage_points"],
        }
        for result in stages
    ]
    return final, stages


def load_calibration(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") not in {"tvpsim.ftir.calibration/1", "tvpsim.ftir.calibration/0.4.0"}:
        raise ValueError("Unrecognized calibration schema; explicit migration required")
    return Material(**data["material"]).validate(), data


def restore_fit(path, *, data=None, backend=None, gpu_context=None):
    """Load a saved fit and reproduce the predictions using its recorded settings."""
    material, stored=load_calibration(path)
    cases=[]
    for c in stored["cases"]:
        d=FTIRData(c["times_s"],c["conversion"],c["name"],c["sigma_conversion"],c["source"],c["source_sha256"],c.get("columns", {}))
        cases.append(CalibrationCase(d,experiment_from_dict(c["experiment"])))
    if data is not None:
        if len(cases)!=1 or not np.array_equal(data.times_s,cases[0].data.times_s) or not np.array_equal(data.conversion,cases[0].data.conversion):
            raise ValueError("Saved fit belongs to different FTIR data. Re-run calibration for the new data.")
        a,b=data.sigma_conversion,cases[0].data.sigma_conversion
        if (a is None)!=(b is None) or (a is not None and not np.array_equal(a,b)):
            raise ValueError("Observation uncertainty changed; re-run calibration")
        cases=[CalibrationCase(data,cases[0].experiment)]
    solver=SolverConfig(**stored["solver"])
    if backend is not None or gpu_context is not None:
        from dataclasses import replace
        solver=replace(solver,backend=backend or solver.backend,gpu_context=gpu_context or solver.gpu_context)
    simulations=[]
    for c in cases:
        with ForwardModel(c.experiment,solver) as forward:
            simulations.append(forward.run(material,c.data.times_s))
    for s,c in zip(simulations,stored["cases"]):
        if np.max(abs(s.observed_conversion-np.asarray(c["prediction"])))>2e-7:
            raise RuntimeError("Stored predictions do not reproduce on this installation; check version and backend")
    return FitResult(material,[FitParameter(**p) for p in stored["fit_parameters"]],
                     OptimizerConfig(**{k: v for k, v in stored["optimizer"].items() if k != "check_gpu_derivatives"}),solver,cases,simulations,
                     stored["scores"],stored["starts"],stored["history"],np.asarray(stored["jacobian"]),
                     stored["identifiability"],stored["created_utc"],stored["elapsed_s"],stored["stage"],
                     stored.get("stage_history", []))
