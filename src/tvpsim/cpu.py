"""Conservative 1D transport and converged implicit reaction on the CPU."""
import numpy as np
from .kinetics import njit, reaction_step, diffuse, oxygen_diffusivity, exp64, absorption_per_PI, beer_cell_factor

BOUNDARY = {"no_flux": 0, "fixed": 1, "robin": 2}
THERMAL = {"transient": 0, "isothermal": 1, "adiabatic": 2}


def pack_experiment(e, m):
    return np.array([
        e.n_cells, e.thickness_m / e.n_cells, e.initial_temperature_K,
        e.irradiance_mW_cm2 * 10.0, THERMAL[e.thermal], int(e.optics == "dynamic"),
        BOUNDARY[e.oxygen_top], BOUNDARY[e.oxygen_bottom], e.oxygen_top_value, e.oxygen_bottom_value,
        e.oxygen_top_transfer_m_s, e.oxygen_bottom_transfer_m_s,
        BOUNDARY[e.thermal_top], BOUNDARY[e.thermal_bottom], e.thermal_top_value_K, e.thermal_bottom_value_K,
        e.thermal_top_h_W_m2_K / m.rho_Cp, e.thermal_bottom_h_W_m2_K / m.rho_Cp,
        absorption_per_PI(m), m.thermal_conductivity / m.rho_Cp,
    ], dtype=np.float64)


@njit(cache=True)
def transport(state, half_h, p, e):
    n = state.shape[0]
    D = np.empty(n)
    for j in range(n):
        D[j] = oxygen_diffusivity(state[j, 0], state[j, 4], e[2], p)
    state[:, 2] = diffuse(state[:, 2], D, half_h, e[1], int(e[6]), int(e[7]), e[8], e[9], e[10], e[11])
    if int(e[4]) == 0:
        state[:, 4] = diffuse(state[:, 4], np.full(n, e[19]), half_h, e[1],
                              int(e[12]), int(e[13]), e[14], e[15], e[16], e[17])


@njit(cache=True)
def cpu_run(p, e, step_ends, levels, output_steps, tol, max_iterations):
    n = int(e[0])
    state = np.empty((n, 5))
    for j in range(n):
        state[j] = np.array([p[0], p[1], p[2], 0.0, e[2]])
    outputs = np.empty((len(output_steps), n, 5))
    oi = 0
    if len(output_steps) and output_steps[0] == 0:
        outputs[oi] = state
        oi += 1
    t = 0.0
    worst = 0.0
    intensity = np.empty(n)
    for si in range(len(step_ends)):
        h = step_ends[si] - t
        transport(state, 0.5 * h, p, e)
        optical_depth = 0.0
        for j in range(n):
            PI_optical = state[j, 1] if int(e[5]) else p[1]
            cell_depth = e[18] * PI_optical * e[1]
            intensity[j] = e[3] * levels[si] * exp64(-optical_depth) * beer_cell_factor(cell_depth)
            optical_depth += cell_depth
        error = reaction_step(state, h, intensity, p, int(e[4]), tol, max_iterations)
        if error < 0:
            return outputs, si + 1, worst
        worst = max(worst, error)
        transport(state, 0.5 * h, p, e)
        t = step_ends[si]
        if oi < len(output_steps) and output_steps[oi] == si + 1:
            outputs[oi] = state
            oi += 1
    return outputs, 0, worst
