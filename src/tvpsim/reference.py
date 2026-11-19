"""Adaptive method-of-lines solver for the slab using SciPy BDF or Radau."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import lil_matrix
from .parameters import pack_material
from .kinetics import rates, oxygen_diffusivity, absorption_per_PI, photon_factor
from .model import Experiment, SolverConfig, SimulationResult, observation_weights
from .cpu import pack_experiment


def flux_divergence(c, D, dz, modes, values, transfers):
    n = len(c)
    face_flux = np.zeros(n+1)
    denom = D[:-1] + D[1:]
    face_D = np.divide(2*D[:-1]*D[1:], denom, out=np.zeros(n-1), where=denom>0)
    # Positive flux points into increasing z; each internal flux enters one cell
    # and leaves the other with the same coefficient.
    face_flux[1:-1] = -face_D*np.diff(c)/dz
    for side in (0, 1):
        j = 0 if side == 0 else -1
        conductance = 0.0
        if modes[side] == 1:
            conductance = 2*D[j]/dz
        elif modes[side] == 2 and transfers[side] > 0 and D[j] > 0:
            conductance = 1/(1/transfers[side] + dz/(2*D[j]))
        face_flux[j] = conductance*(values[side]-c[j]) * (1 if side == 0 else -1)
    return -np.diff(face_flux)/dz


def mol_reference(material, times_s, experiment=None, *, method="BDF", rtol=2e-8, atol=1e-10):
    e = (experiment or Experiment(n_cells=30)).validate()
    m = material
    times = np.asarray(times_s, float)
    if times.ndim != 1 or times.size == 0 or np.any(np.diff(times) <= 0) or np.any(times < 0) or not np.isfinite(times).all():
        raise ValueError("Strictly increasing finite times required")
    p = pack_material(m)
    cfg = pack_experiment(e, m)
    dz, n = e.thickness_m/e.n_cells, e.n_cells
    weights = observation_weights(e)
    initial = np.tile([m.M0, m.PI0, m.Z0, 0, e.initial_temperature_K], (n, 1)).astype(float)
    z = (np.arange(n)+.5)*dz
    alpha_per_PI, photon = absorption_per_PI(m), photon_factor(m)
    evaluations, steps = 0, 0

    def rhs_with_level(level):
        def rhs(t, flat):
            state = flat.reshape(n, 5)
            d = np.zeros_like(state)
            PIopt = state[:, 1] if e.optics == "dynamic" else np.full(n, m.PI0)
            depth = alpha_per_PI*PIopt*dz
            factor=np.divide(-np.expm1(-depth),depth,out=np.ones_like(depth),where=depth>0)
            intensity = e.irradiance_mW_cm2*10*level*np.exp(-np.cumsum(depth)+depth)*factor
            kp, kt, kz, D = (np.empty(n) for _ in range(4))
            for j in range(n):
                kp[j], kt[j], kz[j] = rates(state[j, 0], state[j, 4], p)
                D[j] = oxygen_diffusivity(state[j, 0], state[j, 4], e.initial_temperature_K, p)
            polymerization = kp*state[:, 0]*state[:, 3]
            quenching = kz*state[:, 2]*state[:, 3]
            kabs = photon*intensity
            d[:, 0] = -polymerization
            d[:, 1] = -m.bleaching_yield*kabs*state[:, 1]
            d[:, 2] = -quenching + flux_divergence(state[:, 2], D, dz, cfg[6:8], cfg[8:10], cfg[10:12])
            d[:, 3] = 2*m.initiation_yield*kabs*state[:, 1] - quenching - 2*kt*state[:, 3]**2
            if e.thermal != "isothermal":
                d[:, 4] = (m.reaction_enthalpy*polymerization + alpha_per_PI*state[:, 1]*intensity)/m.rho_Cp
                if e.thermal == "transient":
                    d[:, 4] += flux_divergence(state[:, 4], np.full(n, cfg[19]), dz, cfg[12:14], cfg[14:16], cfg[16:18])
            return d.ravel()
        return rhs

    sparsity = lil_matrix((n*5, n*5), dtype=int)
    for j in range(n):
        sparsity[5*j:5*j+5, 5*j:5*j+5] = 1
        for neighbor in (j-1, j+1):
            if 0 <= neighbor < n:
                sparsity[5*j+2, 5*neighbor:5*neighbor+5] = 1
                sparsity[5*j+4, 5*neighbor+4] = 1
        if e.optics == "dynamic":
            sparsity[5*j:5*j+5, 1:5*(j+1):5] = 1
    result = np.empty((len(times), n, 5))
    if times[0] == 0:
        result[0] = initial
    knots = np.unique(np.r_[0.0, times[-1], [t for t in e.light.times_s if 0 < t < times[-1]]])
    y = initial.ravel()
    for a, b in zip(knots[:-1], knots[1:]):
        selected = (times > a) & (times <= b)
        sol = solve_ivp(rhs_with_level(e.light.at((a+b)/2)), (a, b), y,
                        method=method, rtol=rtol, atol=atol, dense_output=True,
                        jac_sparsity=sparsity.tocsr() if method in {"BDF", "Radau"} else None)
        if not sol.success:
            raise RuntimeError(f"The {method} integration failed: {sol.message}")
        if selected.any():
            result[selected] = sol.sol(times[selected]).T.reshape(-1, n, 5)
        y = sol.y[:, -1]
        evaluations += sol.nfev
        steps += len(sol.t)-1
    X = 1-result[:, :, 0]/m.M0
    return SimulationResult(times, result, X@weights, X.mean(axis=1), z, m, e,
                            SolverConfig(backend="cpu"), {"engine": f"Independent adaptive MOL {method}",
                                                           "rtol": rtol, "atol": atol, "rhs_evaluations": evaluations, "steps": steps})
