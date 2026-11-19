"""Scalar photopolymerization kinetics and conservative finite-volume transport."""
import math
import os
import numpy as np
try:
    if os.environ.get("TVPSIM_DISABLE_NUMBA") == "1":
        raise ImportError("Numba explicitly disabled")
    from numba import njit
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda function: function

# Planck constant, speed of light, Avogadro constant and molar gas constant in SI.
H_PLANCK = 6.62607015e-34
C_LIGHT = 299792458.0
N_AVOGADRO = 6.02214076e23
R_GAS = 8.31446261815324
LN2 = 0.693147180559945309417232121458
LN10 = 2.302585092994045684017991454684


@njit(cache=True)
def exp64(x):
    """FP64 exponential; +/-600 saturation matches the portable GLSL function."""
    x = min(600.0, max(-600.0, x))
    return math.exp(x)


@njit(cache=True)
def exp64_portable(x):
    """Range-reduced FP64 exponential used in the GLSL kernels."""
    if x == 0.0:
        return 1.0
    x = min(600.0, max(-600.0, x))
    n = int(math.floor(x / LN2 + 0.5))
    r = x - n * LN2
    result = 1.14707455977297247138516979786821e-11
    result = result*r+1.60590438368216145993923771701549e-10
    result = result*r+2.08767569878680989792100903212014e-9
    result = result*r+2.50521083854417187750521083854417e-8
    result = result*r+2.75573192239858906525573192239859e-7
    result = result*r+2.75573192239858906525573192239859e-6
    result = result*r+2.48015873015873015873015873015873e-5
    result = result*r+1.98412698412698412698412698412698e-4
    result = result*r+1.38888888888888888888888888888889e-3
    result = result*r+8.33333333333333333333333333333333e-3
    result = result*r+4.16666666666666666666666666666667e-2
    result = result*r+1.66666666666666666666666666666667e-1
    result = result*r+0.5
    result = result*r+1.0
    result = result*r+1.0
    # Exact integral powers of two; GLSL constructs the same bit representation.
    return result * (2.0 ** n)


@njit(cache=True)
def beer_cell_factor(tau):
    """Exact cell-mean Beer factor, stable for small optical thickness."""
    if tau < 1e-5:
        return 1-tau/2+tau*tau/6-tau**3/24+tau**4/120
    return (1-exp64(-tau))/tau


@njit(cache=True)
def free_volume(M, T, p):
    X = min(1.0, max(0.0, 1.0 - M / p[0]))
    phi_m = (1.0 - X) / ((1.0 - X) + p[21] / p[22] * X)
    f = (0.025 + p[17] * (T - p[19])) * phi_m
    f += (0.025 + p[18] * (T - p[20])) * (1.0 - phi_m)
    return max(f, 1e-10)


@njit(cache=True)
def rates(M, T, p):
    f = free_volume(M, T, p)
    inverse_delta_T = (1.0 / T - 1.0 / p[16]) / R_GAS
    kp_base = p[3] * exp64(-p[13] * inverse_delta_T)
    kt_base = p[4] * exp64(-p[14] * inverse_delta_T)
    kz = p[5] * exp64(-p[15] * inverse_delta_T)
    inv_fc_p = 1.0 / p[10] + p[13] / (p[8] * R_GAS) * (1.0 / T - 1.0 / p[16])
    inv_fc_t = 1.0 / p[11] + p[14] / (p[9] * R_GAS) * (1.0 / T - 1.0 / p[16])
    kp = kp_base / (1.0 + exp64(p[8] * (1.0 / f - inv_fc_p)))
    a = p[12] * kp * max(M, 0.0) / kt_base + exp64(-p[9] * (1.0 / f - inv_fc_t))
    kt = kt_base * a / (1.0 + a)
    return kp, kt, kz


@njit(cache=True)
def oxygen_diffusivity(M, T, initial_T, p):
    f0 = free_volume(p[0], initial_T, p)
    return p[23] * exp64(-p[24] * (1.0 / free_volume(M, T, p) - 1.0 / f0))


def absorption_per_PI(material):
    # 1 L/(mol cm) = 0.1 m2/mol; alpha = ln(10) epsilon_SI PI.
    return LN10 * 0.1 * material.epsilon_M_cm


def photon_factor(material):
    """(mol photons)/(J) times absorptivity: k_abs = factor * I[W/m2]."""
    return absorption_per_PI(material) * material.wavelength_nm * 1e-9 / (N_AVOGADRO * H_PLANCK * C_LIGHT)


@njit(cache=True)
def radical_oxygen_root(Rn, Zn, source, kp, kt, kz, h):
    # kp is passed to keep the source/rate interface identical in both kernels.
    s = Rn + h * source
    if s == 0.0:
        return 0.0, Zn
    lo = 0.0
    hi = s
    b = 1.0 + h * kz * Zn
    r = 2.0 * s / (b + math.sqrt(b * b + 8.0 * h * kt * s))
    for iteration in range(80):
        d = 1.0 + h * kz * r
        F = r - s + h * kz * r * Zn / d + 2.0 * h * kt * r * r
        if abs(F) <= 2e-13 * max(s, 1e-30):
            break
        if F > 0.0:
            hi = r
        else:
            lo = r
        derivative = 1.0 + h * kz * Zn / (d * d) + 4.0 * h * kt * r
        trial = r - F / derivative
        r = trial if lo < trial < hi else 0.5 * (lo + hi)
    return r, Zn / (1.0 + h * kz * r)


@njit(cache=True)
def reaction_cell(Mn, PIn, Zn, Rn, Tn, h, intensity, p, thermal_mode, tol, max_iterations):
    """Implicit reaction update for one grid cell.

    Returns M, PI, Z, R, T, normalized balance residual. Negative residual
    means nonconvergence; the input state is returned and must not be accepted.
    """
    eps_si = LN10 * 0.1 * p[28]
    kfactor = eps_si * p[29] * 1e-9 / (N_AVOGADRO * H_PLANCK * C_LIGHT)
    kabs = kfactor * intensity
    PI = PIn / (1.0 + h * p[7] * kabs)
    g = 2.0 * p[6] * kabs * PI
    heat = h * eps_si * PI * intensity / p[25] if thermal_mode != 1 else 0.0
    mg, tg = Mn, Tn
    success = False
    for iteration in range(max_iterations):
        kp, kt, kz = rates(mg, tg, p)
        R, Z = radical_oxygen_root(Rn, Zn, g, kp, kt, kz, h)
        M = Mn / (1.0 + h * kp * R)
        T = Tn + p[27] / p[25] * (Mn - M) + heat if thermal_mode != 1 else Tn
        # Evaluate the balance residuals at the candidate state.
        kpc, ktc, kzc = rates(M, T, p)
        errM = abs(M - Mn + h * kpc * M * R) / p[0]
        errR = abs(R - Rn - h * g + h * kzc * R * Z + 2 * h * ktc * R * R) / max(Rn + h * g, 1e-24)
        errZ = abs(Z - Zn + h * kzc * R * Z) / max(Zn, 1e-24)
        error = max(errM, errR, errZ)
        if error < tol:
            success = True
            break
        mg = 0.1 * mg + 0.9 * M
        tg = 0.1 * tg + 0.9 * T
    if not success:
        return Mn, PIn, Zn, Rn, Tn, -1.0
    return M, PI, Z, R, T, error


@njit(cache=True)
def reaction_step(state, h, intensity, p, thermal_mode, tol, max_iterations):
    """Converged local implicit update; state columns M, PI, Z, R, T."""
    worst = 0.0
    for j in range(state.shape[0]):
        M, PI, Z, R, T, error = reaction_cell(
            state[j,0], state[j,1], state[j,2], state[j,3], state[j,4],
            h, intensity[j], p, thermal_mode, tol, max_iterations)
        if error < 0:
            return -(j + 1.0)
        worst = max(worst, error)
        state[j,0] = M
        state[j,1] = PI
        state[j,2] = Z
        state[j,3] = R
        state[j,4] = T
    return worst

@njit(cache=True)
def harmonic(a, b):
    return 2.0 * a * b / (a + b) if a + b > 0.0 else 0.0


@njit(cache=True)
def diffuse(c, diffusivity, h, dz, top_mode, bottom_mode, top_value, bottom_value, top_transfer, bottom_transfer):
    """Backward Euler on cell-centered, conservative, face-flux FV geometry.

    mode 0=no flux, 1=Dirichlet at the FACE, 2=Robin with series film/cell
    resistance. Transfers have units m/s (thermal h/rhoCp).
    """
    n = len(c)
    lower = np.zeros(n)
    diagonal = np.ones(n)
    upper = np.zeros(n)
    rhs = c.copy()
    for j in range(n - 1):
        a = h * harmonic(diffusivity[j], diffusivity[j + 1]) / (dz * dz)
        diagonal[j] += a
        diagonal[j + 1] += a
        upper[j] = -a
        lower[j + 1] = -a
    for side in range(2):
        j = 0 if side == 0 else n - 1
        mode = top_mode if side == 0 else bottom_mode
        value = top_value if side == 0 else bottom_value
        transfer = top_transfer if side == 0 else bottom_transfer
        D = diffusivity[j]
        conductance = 0.0
        if mode == 1:
            conductance = 2.0 * D / dz
        elif mode == 2 and transfer > 0.0 and D > 0.0:
            conductance = 1.0 / (1.0 / transfer + dz / (2.0 * D))
        a = h * conductance / dz
        diagonal[j] += a
        rhs[j] += a * value
    for j in range(1, n):
        v = lower[j] / diagonal[j - 1]
        diagonal[j] -= v * upper[j - 1]
        rhs[j] -= v * rhs[j - 1]
    result = np.empty(n)
    result[n - 1] = rhs[n - 1] / diagonal[n - 1]
    for j in range(n - 2, -1, -1):
        result[j] = (rhs[j] - upper[j] * result[j + 1]) / diagonal[j]
    return result
