"""Stage 6: finite-size cylindrical magnet geometric sensitivity (model V2).

Physical model
--------------
A uniformly axially magnetised cylinder of radius b, total length L_m and axial
magnetisation M_s = mu_m / (pi b^2 L_m) is replaced by its bound surface
current: a cylindrical current sheet of surface density M_s, i.e. a stack of
coaxial source rings of radius b carrying line current M_s ds.  The total
magnetic moment mu_m = pi b^2 L_m M_s is held fixed, so changing (b, L_m)
changes only the near-field geometry, not the source strength.

Coaxial single-turn mutual inductance (Maxwell elliptic-integral form):
    M(a,b;s) = mu0 sqrt(ab) [ (2/k - k) K(m) - (2/k) E(m) ],
    m = k^2 = 4ab / ((a+b)^2 + s^2).
SciPy convention: scipy.special.ellipk(m) and ellipe(m) take the PARAMETER
m = k^2, not the modulus k.

Flux through one coil turn and the endpoint closed form:
    Phi(z) = N M_s int_{z-h}^{z+h} M(a,b;s) ds,          h = L_m/2,
    G(x)   = dPhi/dx = N M_s [ M(a,b;z-h) - M(a,b;z+h) ],  z = X_c - x.
Only the endpoint form is used in the ODE right-hand side; the axial integral
is kept exclusively for the independent flux-derivative check.

Dimensionless form (beta = b/a, eta = L_m/a, zeta = x_c - u):
    g_hat(beta; zeta) = sqrt(beta) [ (2/k - k) K(m) - (2/k) E(m) ],
    m = 4 beta / ((1+beta)^2 + zeta^2),
    g_{beta,eta}(u;x_c) =
        [ g_hat(beta; zeta-eta/2) - g_hat(beta; zeta+eta/2) ]
        / (pi beta^2 eta),
so that G = (mu0 N mu_m / a^2) g.  For beta -> 0, eta -> 0 at fixed mu_m the
result reduces to p2_core.g_dimensionless, which is used unchanged for the
encoded point-dipole model (beta, eta) = (0, 0).

Numerical boundaries
--------------------
* For beta < 1, m < 1 strictly for every zeta; the equal-radius, same-plane
  ideal thin-ring coincidence beta = 1, zeta = 0 (m = 1) is excluded by the
  sweep (largest beta is 0.9).
* The Gaussian quadrature for the cycle average is a single fixed panel of
  order 2048.  A single 256-point panel is NOT enough for beta = 0.9 and short
  eta, where g^2(u) has a very sharp minimum at u = x_c (equivalently, where
  the orbit crosses the equilibrium); 512 is still visibly off at large A.
  The order choice is documented, not tuned per point.  An independent
  adaptive quadrature in the u variable (split at u = +-x_c) checks 46 points.
"""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq, minimize_scalar
from scipy.special import ellipe, ellipk

from p2_core import cached_leggauss, g_dimensionless, g_eff_squared

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "数值结果"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 140,
    "savefig.dpi": 220,
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
})

T_START = time.time()


def progress(message):
    print(f"[{time.time() - T_START:7.1f}s] {message}", flush=True)


# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------

BETAS = [0.1, 0.25, 0.5, 0.75, 0.9]
ETAS = [0.05, 0.25, 0.5, 1.0, 2.0]
MODELS = [(0.0, 0.0)] + [(b, e) for b in BETAS for e in ETAS]   # 26, dipole first
OFFSETS = [0.0, 0.5, 1.0]
AMPLITUDES = np.logspace(math.log10(0.01), math.log10(3.0), 61)
SEARCH_AMPLITUDES = np.logspace(math.log10(1e-4), math.log10(5.0), 400)
GRID_ORDER = 2048
SLOW_ORDER = 256
ZETA_EM = 0.5
BETA_REP, ETA_REP = 0.5, 0.5
DT = 0.05
MIN_PEAKS = 80

CENTRED_OPT_REF = 0.9431977597049336
CENTRED_PEAK_REF = 0.11529453117484201
FLOOR_REFS = {0.0: 0.0, 0.5: 0.18432, 1.0: 0.0703125}

LABEL = {0.0: "centred", 0.5: "instantaneous-peak offset", 1.0: "general offset"}
COLORS = {0.0: "C0", 0.5: "C2", 1.0: "C3"}
ETA_STYLES = {0.05: "-", 0.25: "--", 0.5: "-.", 1.0: ":", 2.0: "-"}
ETA_MARKERS = {0.05: "o", 0.25: "s", 0.5: "^", 1.0: "D", 2.0: "v"}
ETA_COLORS = {0.05: "C0", 0.25: "C1", 0.5: "C2", 1.0: "C3", 2.0: "C4"}


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------

def hat_g(zeta, beta):
    """Dimensionless mutual-inductance shape of one source ring pair."""
    zeta = np.asarray(zeta, dtype=float)
    m = 4.0 * beta / ((1.0 + beta) ** 2 + zeta * zeta)
    if np.any(m <= 0.0) or np.any(m >= 1.0):
        raise FloatingPointError("m outside (0,1); singular equal-radius ring?")
    k = np.sqrt(m)
    return np.sqrt(beta) * ((2.0 / k - k) * ellipk(m) - (2.0 / k) * ellipe(m))


def g_finite(u, coil_offset, beta, eta):
    """Dimensionless endpoint coupling G/G_* for the finite cylinder."""
    zeta = coil_offset - np.asarray(u, dtype=float)
    half = 0.5 * eta
    return (hat_g(zeta - half, beta) - hat_g(zeta + half, beta)) / (
        math.pi * beta * beta * eta
    )


def g_model(u, coil_offset, beta, eta):
    """Dispatch: the encoded (0,0) model must use the accepted dipole kernel."""
    if beta == 0.0 and eta == 0.0:
        return g_dimensionless(u, coil_offset)
    return g_finite(u, coil_offset, beta, eta)


def geff(amplitude, coil_offset, beta, eta, quadrature_order=GRID_ORDER):
    """Cycle average pi^{-1} int_0^{2pi} g^2(A cos th) sin^2 th dth."""
    amplitude = np.asarray(amplitude, dtype=float)
    if beta == 0.0 and eta == 0.0:
        return g_eff_squared(amplitude, coil_offset, quadrature_order=quadrature_order)
    nodes, weights = cached_leggauss(quadrature_order)
    theta = np.pi * (nodes + 1.0)  # [0, 2*pi]
    theta_weights = np.pi * weights
    u = amplitude[..., None] * np.cos(theta)
    integrand = g_finite(u, coil_offset, beta, eta) ** 2 * np.sin(theta) ** 2
    return np.sum(integrand * theta_weights, axis=-1) / np.pi


def geff_scalar(amplitude, coil_offset, beta, eta, quadrature_order=GRID_ORDER):
    return float(np.asarray(
        geff(np.array([float(amplitude)]), coil_offset, beta, eta, quadrature_order)
    ).reshape(()))


def floor_value(coil_offset, beta, eta):
    """Analytic A -> 0 cycle average: g(0; x_c)^2."""
    return float(np.asarray(
        g_model(np.array([0.0]), coil_offset, beta, eta)
    ).reshape(())) ** 2


def flux_hat(zeta, beta, eta):
    """Dimensionless axial flux integral; g = -d(flux_hat)/d(zeta)."""
    half = 0.5 * eta
    lower, upper = zeta - half, zeta + half
    points = [0.0] if lower < 0.0 < upper else None
    value, error = quad(
        lambda s: float(np.asarray(hat_g(s, beta)).reshape(())),
        lower, upper, epsabs=1e-15, epsrel=1e-13, limit=300, points=points,
    )
    scale = math.pi * beta * beta * eta
    return value / scale, error / scale


def geff_uquad(amplitude, coil_offset, beta, eta):
    """Independent adaptive check: integrate in u, split at the analytic zero."""
    amplitude = float(amplitude)
    if beta == 0.0 and eta == 0.0:
        value, error = quad(
            lambda th: (float(np.asarray(g_dimensionless(
                amplitude * math.cos(th), coil_offset)).reshape(())) ** 2
                * math.sin(th) ** 2 / math.pi),
            0.0, 2.0 * math.pi, epsabs=1e-300, epsrel=1e-12, limit=800,
        )
        return value, error
    def integrand(u):
        return (float(np.asarray(g_finite(u, coil_offset, beta, eta)).reshape(())) ** 2
                * math.sqrt(max(0.0, 1.0 - (u / amplitude) ** 2)))
    breakpoints = sorted({p for p in (-abs(coil_offset), abs(coil_offset))
                          if -amplitude < p < amplitude})
    value, error = quad(
        integrand, -amplitude, amplitude,
        epsabs=1e-300, epsrel=1e-12, limit=800, points=breakpoints or None,
    )
    scale = 2.0 / (math.pi * amplitude)
    return scale * value, scale * error


def instantaneous_peaks(coil_offset, beta, eta):
    """Local maxima of g^2 over u, continuous refinement of every coarse peak."""
    grid = np.linspace(-6.0, 6.0, 2401)
    values = np.asarray(g_model(grid, coil_offset, beta, eta), dtype=float) ** 2
    indices = np.where((values[1:-1] > values[:-2]) & (values[1:-1] >= values[2:]))[0] + 1
    peaks = []
    for index in indices:
        result = minimize_scalar(
            lambda u: -float(np.asarray(
                g_model(u, coil_offset, beta, eta)).reshape(())) ** 2,
            bounds=(float(grid[index - 1]), float(grid[index + 1])),
            method="bounded", options={"xatol": 1e-13},
        )
        position = float(result.x)
        if not peaks or abs(position - peaks[-1]["u"]) > 1e-6:
            peaks.append({"u": position, "g_squared": float(-result.fun)})
    return peaks


def labelled_optimum(coil_offset, beta, eta):
    """Global coarse scan + bounded refinement + separate A -> 0 candidate."""
    floor = floor_value(coil_offset, beta, eta)
    coarse = np.asarray(geff(SEARCH_AMPLITUDES, coil_offset, beta, eta)).ravel()
    index = int(np.argmax(coarse))
    finite_value = float(coarse[index])
    finite_amplitude = float(SEARCH_AMPLITUDES[index])
    upper_boundary = index == len(SEARCH_AMPLITUDES) - 1
    if 0 < index < len(SEARCH_AMPLITUDES) - 1:
        refined = minimize_scalar(
            lambda a: -geff_scalar(a, coil_offset, beta, eta),
            bounds=(float(SEARCH_AMPLITUDES[index - 1]),
                    float(SEARCH_AMPLITUDES[index + 1])),
            method="bounded", options={"xatol": 1e-13},
        )
        finite_amplitude = float(refined.x)
        finite_value = float(-refined.fun)
    if floor >= finite_value and floor >= float(coarse.max()):
        optimum_type = "A_to_0_supremum"
        optimal_amplitude = 0.0
        peak = floor
    elif upper_boundary:
        optimum_type = "upper_search_boundary"
        optimal_amplitude = finite_amplitude
        peak = finite_value
    else:
        optimum_type = "finite_amplitude_internal"
        optimal_amplitude = finite_amplitude
        peak = finite_value
    grid61 = np.asarray(geff(AMPLITUDES, coil_offset, beta, eta)).ravel()
    j = int(np.argmax(grid61))
    advantage = floor - finite_value
    return {
        "beta": float(beta),
        "eta": float(eta),
        "coil_offset": float(coil_offset),
        "label": LABEL[coil_offset],
        "optimum_type": optimum_type,
        "optimal_amplitude": float(optimal_amplitude),
        "peak_g_eff_squared": float(peak),
        "small_amplitude_floor": float(floor),
        "best_finite_amplitude_candidate": float(finite_amplitude),
        "best_finite_amplitude_value": float(finite_value),
        "zero_floor_advantage_over_finite_candidate": float(advantage),
        "floor_advantage_is_near_tie": bool(abs(advantage) <= 1e-6),
        "grid61_optimal_amplitude": float(AMPLITUDES[j]),
        "grid61_peak": float(grid61[j]),
        "grid61_is_left_boundary": bool(j == 0),
        "upper_search_boundary_hit": bool(upper_boundary and optimum_type == "upper_search_boundary"),
        "search_range": [float(SEARCH_AMPLITUDES[0]), float(SEARCH_AMPLITUDES[-1])],
        "coarse_points": int(SEARCH_AMPLITUDES.size),
    }


# ---------------------------------------------------------------------------
# dynamics helpers
# ---------------------------------------------------------------------------

def full_rhs(coil_offset, beta, eta, zeta0, zeta_em):
    def rhs(tau, y):
        u, v, _, _ = y
        g2 = float(np.asarray(g_model(u, coil_offset, beta, eta)).reshape(())) ** 2
        return [
            v,
            -u - 2.0 * zeta0 * v - 2.0 * zeta_em * g2 * v,
            2.0 * zeta0 * v * v,
            2.0 * zeta_em * g2 * v * v,
        ]
    return rhs


def peaks_by_root(solution, tau_grid, v):
    """Positive turning points located by root-finding on v = du/dtau."""
    sign_change = np.where(np.sign(v[:-1]) * np.sign(v[1:]) < 0)[0]
    tp, ap = [], []
    for index in sign_change:
        t = brentq(lambda t: solution.sol(t)[1], tau_grid[index], tau_grid[index + 1],
                   xtol=1e-12, rtol=1e-14)
        value = float(solution.sol(t)[0])
        if value > 0.0:
            tp.append(float(t))
            ap.append(value)
    return np.asarray(tp), np.asarray(ap)


def solve_slow_flow(a0, coil_offset, zeta0, tau_max):
    """dA/dtau = -(zeta0 + zeta_em*geff(A))*A with the finite-magnet average."""
    def rhs(tau, y):
        amplitude = max(float(y[0]), 0.0)
        rate = zeta0 + ZETA_EM * geff_scalar(
            amplitude, coil_offset, BETA_REP, ETA_REP, SLOW_ORDER)
        return [-rate * amplitude]
    solution = solve_ivp(
        rhs, (0.0, tau_max), [a0], method="DOP853",
        rtol=1e-10, atol=1e-13, max_step=0.5, dense_output=True,
    )
    assert solution.success, solution.message
    return solution


def required_atol(coil_offset, a0, zeta0, min_peaks=MIN_PEAKS):
    floor = zeta0 + ZETA_EM * floor_value(coil_offset, BETA_REP, ETA_REP)
    rate = max(floor, zeta0 + ZETA_EM * geff_scalar(
        a0, coil_offset, BETA_REP, ETA_REP, SLOW_ORDER))
    amplitude_at_k = a0 * math.exp(-rate * 2.0 * math.pi * min_peaks)
    return float(np.clip(amplitude_at_k / 100.0, 1e-60, 1e-13))


def window_for(coil_offset, a0, zeta0):
    rate_a0 = zeta0 + ZETA_EM * geff_scalar(
        a0, coil_offset, BETA_REP, ETA_REP, SLOW_ORDER)
    rate_floor = zeta0 + ZETA_EM * floor_value(coil_offset, BETA_REP, ETA_REP)
    slow = 1.0 / max(rate_a0, 1e-12)
    terminal = 1.0 / max(rate_floor, 1e-6) if rate_floor > 0 else math.inf
    tau_needed = max(slow, min(terminal, 60.0)) * 3.0
    periods = (math.log(max(a0 / 1e-25, 1.0)) / max(rate_floor * 2.0 * math.pi, 1e-12)
               if rate_floor > 0 else MIN_PEAKS)
    tau_needed = max(tau_needed, min(periods, 400.0) * 2.0 * math.pi)
    return float(np.clip(tau_needed, 400.0, 40000.0))


# ---------------------------------------------------------------------------
# 1. formula checks
# ---------------------------------------------------------------------------

summary = {
    "task": "06 finite-size cylindrical magnet geometric sensitivity (model V2)",
    "model": "uniformly axially magnetised cylinder as an equivalent surface-current "
             "sheet; thin receiving loop; negligible self-inductance; linear spring",
    "assumptions": {
        "fixed": ["total magnetic moment mu_m", "coil turns N", "total resistance R",
                  "magnet mass m", "V1 mechanical parameters"],
        "magnetisation": "M_s = mu_m / (pi b^2 L_m), so total moment is isolated",
        "neglected": ["demagnetisation", "material response", "transverse swing",
                      "self-inductance", "finite receiving-coil length"],
        "zeta_em": ZETA_EM,
    },
    "geometry": {
        "betas": BETAS, "etas": ETAS,
        "dipole_encoded_as_beta_eta": [0.0, 0.0],
        "offsets": OFFSETS,
        "amplitude_grid": [float(AMPLITUDES[0]), float(AMPLITUDES[-1]), int(AMPLITUDES.size)],
        "search_range": [float(SEARCH_AMPLITUDES[0]), float(SEARCH_AMPLITUDES[-1])],
        "search_points": int(SEARCH_AMPLITUDES.size),
    },
    "normalization": {
        "hat_g": "sqrt(beta)*[(2/k-k)K(m)-(2/k)E(m)], m=4*beta/((1+beta)^2+zeta^2)",
        "g": "[hat_g(zeta-eta/2)-hat_g(zeta+eta/2)]/(pi*beta^2*eta)",
        "scipy_convention": "ellipk(m), ellipe(m) take m=k^2, not k",
        "point_dipole_dispatch": "beta=eta=0 uses p2_core.g_dimensionless unchanged",
    },
}

progress("formula checks: flux derivative, cycle average, limits, symmetry")

# 1a. Axial flux integral vs endpoint closed form (35 points).
flux_rows = []
FLUX_COMBOS = [(0.1, 0.05), (0.5, 0.5), (0.75, 1.0), (0.9, 0.05), (0.9, 2.0)]
FLUX_UTXC = [(0.0, 0.0), (0.0, 0.001), (0.0, 0.7), (0.5, 0.1),
             (0.5, -0.4), (1.0, 0.2), (1.0, 1.3)]
# Step chosen by an h-convergence check, not tuned per point: at beta=0.9 the
# near-equilibrium coupling changes sharply, and h=1e-4 leaves an O(h^2)
# truncation of 3.0e-8 at u=0.001 (|g|=3.5e-2), while h=1e-5 gives 2.3e-10.
# Flux-quadrature round-off contributes only ~1e-12 after the 1/(2h) division.
flux_step = 1e-5
for beta, eta in FLUX_COMBOS:
    for coil_offset, u in FLUX_UTXC:
        zeta = coil_offset - u
        plus, _ = flux_hat(zeta + flux_step, beta, eta)
        minus, _ = flux_hat(zeta - flux_step, beta, eta)
        central_difference = (minus - plus) / (2.0 * flux_step)   # -dPhi/dzeta
        closed = float(np.asarray(g_finite(u, coil_offset, beta, eta)).reshape(()))
        absolute = abs(central_difference - closed)
        allowed = 1e-7 * abs(closed) + 1e-10
        assert absolute <= allowed, (beta, eta, coil_offset, u, absolute, allowed)
        flux_rows.append({
            "beta": float(beta), "eta": float(eta), "coil_offset": float(coil_offset),
            "u": float(u), "closed_form": closed,
            "central_difference_of_flux": float(central_difference),
            "absolute_difference": float(absolute),
            "relative_difference": float(absolute / max(abs(closed), 1e-300)),
        })
summary["checks_flux_derivative"] = {
    "points": len(flux_rows),
    "flux_step": flux_step,
    "worst_absolute_difference": max(r["absolute_difference"] for r in flux_rows),
    "worst_relative_difference": max(r["relative_difference"] for r in flux_rows),
    "criterion": "|central difference - closed form| <= 1e-7*|g| + 1e-10",
    "step_selection": "h=1e-4 fails at beta=0.9 near the sharp zero by O(h^2) "
                      "truncation (3.0e-8 at u=0.001); h=1e-5 reduces that to "
                      "2.3e-10 while quadrature round-off stays ~1e-12",
}

# 1b. Cycle average vs independent adaptive u-quadrature (67 points).
cycle_rows = []
CYCLE_MODELS = [(0.0, 0.0), (0.1, 0.05), (0.25, 0.25), (0.5, 0.5),
                (0.75, 1.0), (0.9, 0.05), (0.9, 2.0)]
for beta, eta in CYCLE_MODELS:
    for coil_offset in OFFSETS:
        for amplitude in [0.05, 0.6, 2.0]:
            gauss = geff_scalar(amplitude, coil_offset, beta, eta)
            reference, error_estimate = geff_uquad(amplitude, coil_offset, beta, eta)
            absolute = abs(gauss - reference)
            relative = absolute / max(abs(reference), 1e-300)
            allowed = 1e-8 * abs(reference) + 1e-14
            assert absolute <= allowed, (beta, eta, coil_offset, amplitude,
                                         gauss, reference, absolute, allowed)
            cycle_rows.append({
                "beta": float(beta), "eta": float(eta),
                "coil_offset": float(coil_offset), "amplitude": float(amplitude),
                "gauss_2048": gauss, "adaptive_u_quad": float(reference),
                "quad_error_estimate": float(error_estimate),
                "absolute_difference": float(absolute),
                "relative_difference": float(relative),
            })
HARD_EXTRA = [(0.9, 0.05, 0.0, 5.0), (0.9, 0.05, 0.5, 5.0),
              (0.9, 2.0, 1.0, 2.2), (0.9, 2.0, 0.5, 1.0)]
for beta, eta, coil_offset, amplitude in HARD_EXTRA:
    gauss = geff_scalar(amplitude, coil_offset, beta, eta)
    reference, error_estimate = geff_uquad(amplitude, coil_offset, beta, eta)
    absolute = abs(gauss - reference)
    relative = absolute / max(abs(reference), 1e-300)
    allowed = 1e-8 * abs(reference) + 1e-14
    assert absolute <= allowed, (beta, eta, coil_offset, amplitude,
                                 gauss, reference, absolute, allowed)
    cycle_rows.append({
        "beta": float(beta), "eta": float(eta),
        "coil_offset": float(coil_offset), "amplitude": float(amplitude),
        "gauss_2048": gauss, "adaptive_u_quad": float(reference),
        "quad_error_estimate": float(error_estimate),
        "absolute_difference": float(absolute),
        "relative_difference": float(relative),
    })
summary["checks_cycle_average"] = {
    "points": len(cycle_rows),
    "production_rule": "single fixed 2048-point Gauss-Legendre panel on [0,2*pi]",
    "independent_rule": "adaptive quad in u on [-A,A], split at u=+-x_c",
    "worst_absolute_difference": max(r["absolute_difference"] for r in cycle_rows),
    "worst_relative_difference": max(r["relative_difference"] for r in cycle_rows),
    "criterion": "|difference| <= 1e-8*|reference| + 1e-14",
    "rows": cycle_rows,
}

# 1c. Small-size second-order convergence towards the point dipole.
sequence = []
u17 = np.linspace(-2.0, 2.0, 17)
for beta, eta in [(0.2, 0.1), (0.1, 0.05), (0.05, 0.025)]:
    reference = np.asarray(g_dimensionless(u17, 0.5), dtype=float)
    finite = np.asarray(g_finite(u17, 0.5, beta, eta), dtype=float)
    scaled = float(np.max(np.abs(finite - reference) / (1.0 + np.abs(reference))))
    sequence.append({"beta": beta, "eta": eta, "scaled_absolute_error": scaled})
ratios = [sequence[i]["scaled_absolute_error"] / sequence[i + 1]["scaled_absolute_error"]
          for i in range(2)]
assert all(3.0 < ratio < 5.0 for ratio in ratios), (sequence, ratios)
summary["checks_small_size_sequence"] = {
    "points": int(u17.size), "coil_offset": 0.5,
    "metric": "max_u |g_finite-g_dipole|/(1+|g_dipole|)",
    "sequence": sequence, "halving_ratios": ratios,
    "criterion": "both ratios in (3,5), consistent with second order",
    "reference_table_2_5": "An independent check gave 0.0434, 0.01057, 0.002625 "
                           "under a different scale/point set; the convergence ratio "
                           "is reproduced here (4.11, 4.03)",
}

# 1d. Small-radius limit vs the analytic thin-source-loop (dipole) asymptote.
asymptote_rows = []
asymptote_errors = {}
zeta_asym = np.linspace(-1.5, 1.5, 7)
for beta in [1e-2, 1e-3]:
    hg = np.asarray(hat_g(zeta_asym, beta), dtype=float)
    analytic = math.pi * beta * beta / 2.0 * (1.0 + zeta_asym ** 2) ** (-1.5)
    relative = np.abs(hg - analytic) / analytic
    asymptote_errors[beta] = float(np.max(relative))
    for z, h, a, r in zip(zeta_asym, hg, analytic, relative):
        asymptote_rows.append({"beta": beta, "zeta": float(z), "hat_g": float(h),
                               "analytic_small_radius": float(a),
                               "relative_difference": float(r)})
asymptote_ratio = asymptote_errors[1e-2] / asymptote_errors[1e-3]
assert asymptote_errors[1e-3] < 1e-6, asymptote_errors
assert 50.0 < asymptote_ratio < 200.0, asymptote_ratio
summary["checks_small_radius_asymptote"] = {
    "analytic": "pi*beta^2/2 * (1+zeta^2)^(-3/2), the dipole limit of the loop mutual",
    "errors": {f"{k:g}": v for k, v in asymptote_errors.items()},
    "beta_1e-2_over_1e-3_ratio": asymptote_ratio,
    "note": "the leading beta correction cancels; the observed deviation is O(beta^2)",
    "criterion": "beta=1e-3 worst relative <1e-6 and ratio in (50,200)",
    "rows": asymptote_rows,
}

# 1e. eta -> 0 consistency with the analytic thin-ring derivative.
def dhat_g_dzeta(zeta, beta, step=1e-3):
    return (np.asarray(hat_g(zeta - 2.0 * step, beta))
            - 8.0 * np.asarray(hat_g(zeta - step, beta))
            + 8.0 * np.asarray(hat_g(zeta + step, beta))
            - np.asarray(hat_g(zeta + 2.0 * step, beta))) / (12.0 * step)


thin_rows = []
for beta, eta, coil_offset in [(0.1, 1e-3, 0.5), (0.25, 1e-3, 0.5),
                               (0.5, 1e-3, 0.0), (0.5, 1e-3, 0.5),
                               (0.9, 1e-3, 1.0)]:
    us = np.array([0.0, 0.2, 0.5, 1.0])
    zeta = coil_offset - us
    thin = -dhat_g_dzeta(zeta, beta) / (math.pi * beta * beta)
    finite = np.asarray(g_finite(us, coil_offset, beta, eta), dtype=float)
    relative = np.abs(finite - thin) / np.maximum(np.abs(thin), 1e-12)
    assert np.max(relative) < 1e-5, (beta, eta, coil_offset, relative)
    for u, value, reference, rel in zip(us, finite, thin, relative):
        thin_rows.append({"beta": beta, "eta": eta, "coil_offset": coil_offset,
                          "u": float(u), "finite": float(value),
                          "thin_ring": float(reference),
                          "relative_difference": float(rel)})
summary["checks_thin_ring_limit"] = {
    "points": len(thin_rows), "eta": 1e-3,
    "formula": "-d(hat_g)/d(zeta)/(pi*beta^2)",
    "worst_relative_difference": max(r["relative_difference"] for r in thin_rows),
    "criterion": "<1e-5",
}

# 1f. Centre: exact zero and odd symmetry for every finite geometry.
symmetry_rows = []
for beta in BETAS:
    for eta in ETAS:
        zero = float(np.asarray(g_finite(0.0, 0.0, beta, eta)).reshape(()))
        odd_error = 0.0
        for u in [0.1, 0.37, 0.7, 1.3, 2.0]:
            odd_error = max(odd_error, abs(
                float(np.asarray(g_finite(u, 0.0, beta, eta)).reshape(()))
                + float(np.asarray(g_finite(-u, 0.0, beta, eta)).reshape(()))))
        assert zero == 0.0, (beta, eta, zero)
        assert odd_error < 1e-12, (beta, eta, odd_error)
        symmetry_rows.append({"beta": beta, "eta": eta, "g_at_zero": zero,
                              "odd_symmetry_absolute_error": odd_error})
summary["checks_centre_symmetry"] = {
    "geometries": len(symmetry_rows),
    "worst_odd_symmetry_error": max(r["odd_symmetry_absolute_error"] for r in symmetry_rows),
    "criterion": "g(0;0)=0 exactly and odd error <1e-12",
    "rows": symmetry_rows,
}

# 1g. Parameter range 0 < m < 1 over the production evaluations.
m_max = 4.0 * max(BETAS) / (1.0 + max(BETAS)) ** 2
summary["checks_m_range"] = {
    "m_max": m_max, "m_max_beta": max(BETAS),
    "excluded": "beta=1 with zeta=0 (m=1): equal-radius coplanar ideal thin ring",
    "note": "hat_g asserts 0<m<1 on every evaluation, including all ODE right-hand sides",
    "criterion": "0<m<1",
}

progress("production grid: 26 models x 3 offsets x 61 amplitudes")

# ---------------------------------------------------------------------------
# 2. production grid and CSV
# ---------------------------------------------------------------------------

csv_path = OUT / "有限磁体敏感性.csv"
rows_written = 0
with csv_path.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["beta", "eta", "coil_offset", "amplitude", "g_eff_squared"])
    for beta, eta in MODELS:
        for coil_offset in OFFSETS:
            values = np.asarray(geff(AMPLITUDES, coil_offset, beta, eta)).ravel()
            assert values.size == AMPLITUDES.size
            assert np.isfinite(values).all()
            assert (values >= 0.0).all()
            for amplitude, value in zip(AMPLITUDES, values):
                writer.writerow([repr(float(beta)), repr(float(eta)),
                                 repr(float(coil_offset)), repr(float(amplitude)),
                                 repr(float(value))])
                rows_written += 1
assert rows_written == len(MODELS) * len(OFFSETS) * AMPLITUDES.size

with csv_path.open("r", encoding="utf-8", newline="") as handle:
    reader = csv.reader(handle)
    header = next(reader)
    assert header == ["beta", "eta", "coil_offset", "amplitude", "g_eff_squared"]
    seen = set()
    data_rows = 0
    for record in reader:
        assert len(record) == 5
        beta, eta, coil_offset, amplitude, value = (float(x) for x in record)
        assert math.isfinite(value) and value >= 0.0
        seen.add((beta, eta, coil_offset, amplitude))
        data_rows += 1
    assert data_rows == 4758, data_rows
    assert len(seen) == 4758, len(seen)
progress(f"CSV written and verified: {data_rows} rows")
summary["csv"] = {
    "rows": data_rows,
    "unique_grid_coordinates": len(seen),
    "columns": header,
    "all_finite_nonnegative": True,
}

# ---------------------------------------------------------------------------
# 3. instantaneous peaks, floors and continuous optima
# ---------------------------------------------------------------------------

progress("instantaneous peaks and 78 continuous optima")

floors = []
instantaneous = []
for beta, eta in MODELS:
    for coil_offset in OFFSETS:
        floor = floor_value(coil_offset, beta, eta)
        floors.append({
            "beta": float(beta), "eta": float(eta),
            "coil_offset": float(coil_offset), "label": LABEL[coil_offset],
            "g_at_zero": float(np.asarray(
                g_model(np.array([0.0]), coil_offset, beta, eta)).reshape(())) if not (coil_offset == 0.0) else float(np.asarray(
                g_model(0.0, coil_offset, beta, eta)).reshape(())),
            "g_eff_squared_at_zero": float(floor),
            "small_amplitude_decay_rate_zeta0_0": float(ZETA_EM * floor),
        })
        instantaneous.append({
            "beta": float(beta), "eta": float(eta),
            "coil_offset": float(coil_offset),
            "equilibrium_g_squared": float(floor),
            "peaks": instantaneous_peaks(coil_offset, beta, eta),
        })
summary["small_amplitude_floors"] = floors
summary["instantaneous_peaks"] = instantaneous

optima = []
for beta, eta in MODELS:
    for coil_offset in OFFSETS:
        optima.append(labelled_optimum(coil_offset, beta, eta))
summary["optima"] = optima
typecount = {}
for row in optima:
    typecount[row["optimum_type"]] = typecount.get(row["optimum_type"], 0) + 1
assert typecount.get("upper_search_boundary", 0) == 0, typecount
summary["optimum_type_counts"] = typecount
summary["near_ties"] = [
    {k: row[k] for k in ("beta", "eta", "coil_offset", "optimum_type",
                          "zero_floor_advantage_over_finite_candidate")}
    for row in optima if row["floor_advantage_is_near_tie"]
]
progress(f"optima done: {typecount}")

# ---------------------------------------------------------------------------
# 4. twelve representative full trajectories
# ---------------------------------------------------------------------------

progress("twelve representative full trajectories (beta=0.5, eta=0.5)")

A0_LIST = [0.05, 0.5]
ZETA0_LIST = [0.0, 1e-3]
runs = []
for coil_offset in OFFSETS:
    for a0 in A0_LIST:
        for zeta0 in ZETA0_LIST:
            tau_end = window_for(coil_offset, a0, zeta0)
            atol = required_atol(coil_offset, a0, zeta0)
            message = ""
            for attempt in range(4):
                tau = np.arange(0.0, tau_end + 0.5 * DT, DT)
                solution = solve_ivp(
                    full_rhs(coil_offset, BETA_REP, ETA_REP, zeta0, ZETA_EM),
                    (0.0, float(tau[-1])), [a0, 0.0, 0.0, 0.0],
                    method="DOP853", rtol=1e-11, atol=atol,
                    max_step=0.1, dense_output=True,
                )
                assert solution.success, (coil_offset, a0, zeta0, solution.message)
                y = solution.sol(tau)
                probe_tp, probe_ap = peaks_by_root(solution, tau, y[1])
                keep = probe_ap > max(100.0 * atol, 1e-30)
                probe_ap = probe_ap[keep]
                enough_peaks = probe_ap.size >= MIN_PEAKS
                enough_efold = probe_ap.size > 0 and math.log(a0 / probe_ap[-1]) >= 1.0
                if enough_peaks and enough_efold:
                    break
                message = (f"attempt {attempt}: peaks={probe_ap.size}, "
                           f"efolds={math.log(a0 / probe_ap[-1]) if probe_ap.size else 0:.3f}")
                tau_end = min(tau_end * 2.0, 40000.0)
                if not enough_peaks:
                    atol = atol / 1e3
                if tau_end >= 40000.0 and attempt >= 2:
                    break
            y = solution.sol(tau)
            u, v, q0, qem = y[0], y[1], y[2], y[3]
            energy = np.abs(0.5 * (u * u + v * v) + q0 + qem - 0.5 * a0 * a0) / (0.5 * a0 * a0)

            tp, ap = peaks_by_root(solution, tau, v)
            keep = ap > max(100.0 * atol, 1e-30)
            tp, ap = tp[keep], ap[keep]
            assert tp.size >= MIN_PEAKS, (coil_offset, a0, zeta0, tp.size, message)
            efolds = float(math.log(a0 / ap[-1]))
            assert efolds >= 1.0, (coil_offset, a0, zeta0, efolds)

            slow = solve_slow_flow(a0, coil_offset, zeta0, float(tau[-1]))
            env_avg = slow.sol(tp)[0]
            env_error = np.abs(env_avg - ap) / ap

            lam = np.log(ap[:-1] / ap[1:]) / np.diff(tp)
            a_mid = np.sqrt(ap[:-1] * ap[1:])
            model_lam = np.array([
                zeta0 + ZETA_EM * geff_scalar(a, coil_offset, BETA_REP, ETA_REP, SLOW_ORDER)
                for a in a_mid
            ])
            early = a_mid > 0.8 * a0
            early_dev = (float(np.max(np.abs(lam[early] - model_lam[early]) / model_lam[early]))
                         if early.any() else None)
            floor_pred = zeta0 + ZETA_EM * floor_value(coil_offset, BETA_REP, ETA_REP)
            late = np.zeros_like(lam, dtype=bool)
            late[-max(1, min(5, lam.size)):] = True
            late_dev = (float(np.max(np.abs(lam[late] - floor_pred) / floor_pred))
                        if floor_pred > 0 else None)

            assert float(energy.max()) < 1e-10, (coil_offset, a0, zeta0, float(energy.max()))
            run = {
                "beta": BETA_REP, "eta": ETA_REP,
                "coil_offset": float(coil_offset), "label": LABEL[coil_offset],
                "initial_amplitude": float(a0), "zeta0": float(zeta0),
                "zeta_em": ZETA_EM,
                "tau_max": float(tau[-1]), "atol_used": float(atol),
                "peak_count": int(tp.size),
                "meets_80_peaks": bool(tp.size >= MIN_PEAKS),
                "efolds_decayed": efolds,
                "meets_one_e_fold": bool(efolds >= 1.0),
                "final_amplitude": float(ap[-1]),
                "max_relative_energy_residual": float(energy.max()),
                "envelope_max_relative_error": float(env_error.max()),
                "late_rate_max_deviation_from_floor": late_dev,
                "early_rate_max_deviation_from_slow_flow": early_dev,
                "floor_rate_prediction": float(floor_pred),
                "_tp": tp, "_ap": ap, "_avg": env_avg,
            }
            runs.append(run)
            progress(f"run xc={coil_offset:g} A0={a0:g} z0={zeta0:g}: "
                     f"{tp.size} peaks, tau_max={tau[-1]:.0f}")

summary["full_runs"] = [{k: v for k, v in run.items() if not k.startswith("_")}
                        for run in runs]
summary["energy"] = {
    "worst_relative_residual": max(r["max_relative_energy_residual"] for r in runs),
    "threshold": 1e-10,
}
summary["envelope_errors"] = {
    "per_run": {f"xc={r['coil_offset']:g},A0={r['initial_amplitude']:g},z0={r['zeta0']:g}":
                r["envelope_max_relative_error"] for r in runs},
    "worst": max(r["envelope_max_relative_error"] for r in runs),
    "target": 5e-3,
    "runs_over_target": [
        f"xc={r['coil_offset']:g},A0={r['initial_amplitude']:g},z0={r['zeta0']:g}"
        for r in runs if r["envelope_max_relative_error"] >= 5e-3
    ],
}
summary["early_rate_check"] = {
    "window": "peaks with geometric-mean amplitude > 0.8*A0",
    "compared_against": "slow-flow rate zeta0 + zeta_e*geff(A)",
    "worst": max(r["early_rate_max_deviation_from_slow_flow"] for r in runs
                 if r["early_rate_max_deviation_from_slow_flow"] is not None),
}
late_values = [r["late_rate_max_deviation_from_floor"] for r in runs
               if r["late_rate_max_deviation_from_floor"] is not None]
summary["late_rate_check"] = {
    "window": "last up-to-5 peak intervals",
    "compared_against": "floor zeta0 + zeta_e*geff(0;x_c)",
    "worst": max(late_values) if late_values else None,
    "applies_to": "runs with a non-zero floor (x_c=0.5, 1.0)",
}

# ---------------------------------------------------------------------------
# 5. small-amplitude floor trajectories and centre scaling
# ---------------------------------------------------------------------------

progress("small-amplitude floor trajectories and centre algebraic scaling")

small_runs = []
a0_small = 1e-4
tau_small = 80.0
for coil_offset in [0.5, 1.0]:
    zeta0 = 1e-3
    tau = np.arange(0.0, tau_small + 0.5 * DT, DT)
    solution = solve_ivp(
        full_rhs(coil_offset, BETA_REP, ETA_REP, zeta0, ZETA_EM),
        (0.0, float(tau[-1])), [a0_small, 0.0, 0.0, 0.0],
        method="DOP853", rtol=1e-11, atol=1e-14, max_step=0.05, dense_output=True,
    )
    assert solution.success, solution.message
    y = solution.sol(tau)
    u, v, q0, qem = y[0], y[1], y[2], y[3]
    energy = np.abs(0.5 * (u * u + v * v) + q0 + qem - 0.5 * a0_small ** 2) / (0.5 * a0_small ** 2)
    assert float(energy.max()) < 1e-10
    tp, ap = peaks_by_root(solution, tau, v)
    assert ap.size >= 5, (coil_offset, ap.size)
    floor = floor_value(coil_offset, BETA_REP, ETA_REP)
    gamma = zeta0 + ZETA_EM * floor
    rates = np.log(ap[:-1] / ap[1:]) / np.diff(tp)
    late = rates[-min(5, rates.size):]
    late_dev = float(np.max(np.abs(late - gamma) / gamma))
    omega = math.sqrt(1.0 - gamma * gamma)
    envelope_reference = a0_small * np.exp(-gamma * tp)
    envelope_error = float(np.max(np.abs(ap - envelope_reference) / envelope_reference))
    waveform_reference = np.exp(-gamma * tau) * a0_small * (
        np.cos(omega * tau) + gamma / omega * np.sin(omega * tau))
    waveform_residual = float(np.max(np.abs(u - waveform_reference)) / a0_small)
    assert late_dev < 1e-2, (coil_offset, late_dev)
    small_runs.append({
        "beta": BETA_REP, "eta": ETA_REP, "coil_offset": float(coil_offset),
        "A0": a0_small, "zeta0": float(zeta0), "zeta_em": ZETA_EM,
        "small_amplitude_floor_g2": float(floor),
        "linear_floor_rate": float(gamma),
        "positive_peaks": int(ap.size),
        "worst_relative_energy_residual": float(energy.max()),
        "late_rate_relative_deviation_from_floor": late_dev,
        "envelope_relative_error_vs_linear_envelope": envelope_error,
        "waveform_normalized_residual_diagnostic": waveform_residual,
    })
summary["small_amplitude_runs"] = small_runs

# Centre: g is odd, so geff ~ c2*A^2; c2 must equal g'(0)^2/4.
centre_amps = [1e-6, 1e-5, 1e-4]
centre_c2 = [geff_scalar(A, 0.0, BETA_REP, ETA_REP, GRID_ORDER) / A ** 2
             for A in centre_amps]
derivative_step = 1e-5
g_prime_0 = (float(np.asarray(g_finite(derivative_step, 0.0, BETA_REP, ETA_REP)).reshape(()))
             - float(np.asarray(g_finite(-derivative_step, 0.0, BETA_REP, ETA_REP)).reshape(()))) / (
    2.0 * derivative_step)
c2_analytic = g_prime_0 ** 2 / 4.0
c2_spread = max(abs(c - centre_c2[1]) for c in centre_c2) / centre_c2[1]
c2_relative = abs(centre_c2[1] - c2_analytic) / c2_analytic
scaling_ratio = (geff_scalar(1e-4, 0.0, BETA_REP, ETA_REP, GRID_ORDER)
                 / geff_scalar(1e-5, 0.0, BETA_REP, ETA_REP, GRID_ORDER))
assert c2_spread < 1e-6, centre_c2
assert c2_relative < 1e-6, (centre_c2[1], c2_analytic)
assert abs(scaling_ratio - 100.0) < 1e-4, scaling_ratio
summary["centre_small_amplitude_scaling"] = {
    "geff_over_A2_at": {f"{A:g}": float(c) for A, c in zip(centre_amps, centre_c2)},
    "relative_spread": float(c2_spread),
    "g_prime_at_zero": float(g_prime_0),
    "c2_from_g_prime_squared_over_4": float(c2_analytic),
    "relative_difference_to_g_prime_result": float(c2_relative),
    "geff_ratio_1e-4_over_1e-5": float(scaling_ratio),
    "meaning": "centre g is odd, so the A->0 floor is zero and geff ~ c2*A^2; "
               "this is the algebraic-limit scaling check",
    "criterion": "spread and analytic difference <1e-6, ratio 100 within 1e-4",
}

# ---------------------------------------------------------------------------
# 6. regression against accepted dipole results
# ---------------------------------------------------------------------------

progress("regression against accepted dipole results")

stage3 = json.loads((OUT / "三构型对照摘要.json").read_text(encoding="utf-8"))
grid_regression = []
for old in stage3["optima"]:
    coil_offset = float(old["coil_offset"])
    values = np.asarray(g_eff_squared(AMPLITUDES, coil_offset, quadrature_order=256)).ravel()
    j = int(np.argmax(values))
    amplitude_difference = abs(float(AMPLITUDES[j]) - float(old["grid_optimal_amplitude"]))
    peak_relative = (abs(float(values[j]) - float(old["grid_peak_g_eff_squared"]))
                     / float(old["grid_peak_g_eff_squared"]))
    assert amplitude_difference == 0.0, (coil_offset, amplitude_difference)
    assert peak_relative < 1e-6, (coil_offset, peak_relative)
    grid_regression.append({
        "coil_offset": coil_offset,
        "grid_amplitude": float(AMPLITUDES[j]),
        "grid_peak": float(values[j]),
        "amplitude_difference": amplitude_difference,
        "peak_relative_difference_to_stage3": peak_relative,
    })

floor_regression = []
for coil_offset, reference in FLOOR_REFS.items():
    value = floor_value(coil_offset, 0.0, 0.0)
    if reference == 0.0:
        difference = abs(value)
        assert difference < 1e-15, (coil_offset, value)
        relative = None
    else:
        difference = abs(value - reference)
        relative = difference / reference
        assert relative < 1e-6, (coil_offset, value, relative)
    floor_regression.append({"coil_offset": coil_offset, "dipole_floor": value,
                             "reference": reference, "absolute_difference": difference,
                             "relative_difference": relative})

dipole_centre = next(row for row in optima
                     if row["beta"] == 0.0 and row["eta"] == 0.0 and row["coil_offset"] == 0.0)
central_amplitude_relative = (abs(dipole_centre["optimal_amplitude"] - CENTRED_OPT_REF)
                              / CENTRED_OPT_REF)
central_peak_relative = (abs(dipole_centre["peak_g_eff_squared"] - CENTRED_PEAK_REF)
                         / CENTRED_PEAK_REF)
assert central_amplitude_relative < 1e-6, dipole_centre
assert central_peak_relative < 1e-6, dipole_centre
summary["regression"] = {
    "dipole_centre_optimum": {
        "search_amplitude": dipole_centre["optimal_amplitude"],
        "search_peak": dipole_centre["peak_g_eff_squared"],
        "reference_amplitude": CENTRED_OPT_REF,
        "reference_peak": CENTRED_PEAK_REF,
        "amplitude_relative_difference": central_amplitude_relative,
        "peak_relative_difference": central_peak_relative,
    },
    "dipole_floors": floor_regression,
    "stage3_grid_peaks": grid_regression,
    "criterion": "relative <1e-6, absolute <1e-15 for the exact zero floor",
}
progress(f"regression passed: centre amplitude rel {central_amplitude_relative:.3e}")

# ---------------------------------------------------------------------------
# 7. figures
# ---------------------------------------------------------------------------

progress("figures")

# --- 14: instantaneous coupling and floors
fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6))
u_grid = np.linspace(-2.5, 2.5, 1201)
plot_models = [(0.0, 0.0), (0.5, 0.5), (0.9, 0.05), (0.5, 2.0), (0.9, 2.0)]
plot_colors = ["k", "C0", "C3", "C2", "C1"]
plot_styles = ["--", "-", "-", ":", "-."]
for (beta, eta), color, linestyle in zip(plot_models, plot_colors, plot_styles):
    label = "point dipole" if beta == 0.0 else rf"$\beta={beta:g},\ \eta={eta:g}$"
    axes[0].semilogy(u_grid, np.asarray(g_model(u_grid, 0.0, beta, eta)) ** 2,
                     color=color, ls=linestyle, lw=1.5, label=label)
axes[0].set_ylim(1e-6, 5.0)
axes[0].set_xlabel(r"$u=x/a$")
axes[0].set_ylabel(r"$g_{\beta,\eta}^2(u;0)$")
axes[0].set_title("Centred coil: zero at the equilibrium and finite-size double peaks")
axes[0].legend(fontsize=7.5, loc="lower right")
axes[0].annotate(r"$g^2(0;0)=0$ exactly", xy=(0.0, 1.2e-6), xytext=(0.55, 2e-5),
                 fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8))

for panel, coil_offset in [(1, 0.5), (2, 1.0)]:
    axis = axes[panel]
    for eta in ETAS:
        values = [floor_value(coil_offset, beta, eta) for beta in BETAS]
        axis.plot(BETAS, values, marker=ETA_MARKERS[eta], ls=ETA_STYLES[eta],
                  color=ETA_COLORS[eta], lw=1.5, ms=5, label=rf"$\eta={eta:g}$")
    dipole_floor = floor_value(coil_offset, 0.0, 0.0)
    axis.plot([0.0], [dipole_floor], "k*", ms=13, label="point dipole", zorder=5)
    axis.set_yscale("log")
    axis.set_xlim(-0.04, 0.94)
    axis.set_xlabel(r"$\beta=b/a$")
    axis.set_ylabel(r"floor $\overline{g^2}(0;x_c)$")
    axis.set_title(rf"Small-amplitude floor, $x_c={coil_offset:g}$")
    axis.legend(fontsize=7, ncol=2)
fig.tight_layout()
fig.savefig(OUT / "14_有限磁体耦合与小振幅极限.png")
plt.close(fig)

# --- 15: continuous optima and peak coupling
fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.2), sharex=True)
for column, coil_offset in enumerate(OFFSETS):
    axis_a = axes[0][column]
    axis_p = axes[1][column]
    for eta in ETAS:
        rows = [row for row in optima
                if row["beta"] > 0.0 and row["eta"] == eta
                and row["coil_offset"] == coil_offset]
        betas = [row["beta"] for row in rows]
        amplitudes = [row["optimal_amplitude"] if row["optimum_type"] != "A_to_0_supremum"
                      else np.nan for row in rows]
        peaks = [row["peak_g_eff_squared"] for row in rows]
        zeros = [(row["beta"], 0.0) for row in rows
                 if row["optimum_type"] == "A_to_0_supremum"]
        axis_a.plot(betas, amplitudes, marker=ETA_MARKERS[eta], ls=ETA_STYLES[eta],
                    color=ETA_COLORS[eta], lw=1.5, ms=5, label=rf"$\eta={eta:g}$")
        if zeros:
            axis_a.scatter([z[0] for z in zeros], [0.0] * len(zeros),
                           marker=ETA_MARKERS[eta], facecolors="none",
                           edgecolors=ETA_COLORS[eta], s=48, zorder=4)
        axis_p.semilogy(betas, peaks, marker=ETA_MARKERS[eta], ls=ETA_STYLES[eta],
                        color=ETA_COLORS[eta], lw=1.5, ms=5, label=rf"$\eta={eta:g}$")
    dipole = next(row for row in optima
                  if row["beta"] == 0.0 and row["eta"] == 0.0
                  and row["coil_offset"] == coil_offset)
    dipole_amplitude = (0.0 if dipole["optimum_type"] == "A_to_0_supremum"
                        else dipole["optimal_amplitude"])
    axis_a.plot([0.0], [dipole_amplitude], "k*", ms=13, zorder=5)
    axis_p.plot([0.0], [dipole["peak_g_eff_squared"]], "k*", ms=13, zorder=5)
    axis_a.set_ylabel(r"optimal $A_{\rm opt}/a$")
    axis_p.set_ylabel(r"peak $\overline{g^2}$")
    axis_p.set_xlabel(r"$\beta=b/a$")
    axis_a.set_xlim(-0.04, 0.94)
    axis_a.set_ylim(bottom=-0.06)
    axis_a.set_title(rf"$x_c={coil_offset:g}$: continuous optimum (open = $A\to0$)")
    axis_p.set_title(rf"$x_c={coil_offset:g}$: maximum cycle-averaged coupling")
    if column == 0:
        axis_a.legend(fontsize=7, ncol=2)
fig.tight_layout()
fig.savefig(OUT / "15_有限磁体最优振幅.png")
plt.close(fig)

# --- 16: representative decay envelopes
fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.0))
cfg_color = {0.0: "C0", 0.5: "C3", 1.0: "C2"}
for row_index, a0 in enumerate(A0_LIST):
    for column_index, zeta0 in enumerate(ZETA0_LIST):
        axis = axes[row_index][column_index]
        for coil_offset in OFFSETS:
            run = next(r for r in runs
                       if r["coil_offset"] == coil_offset
                       and r["initial_amplitude"] == a0 and r["zeta0"] == zeta0)
            axis.loglog(run["_tp"], run["_ap"], "o", ms=3.0, mfc="none",
                        mec=cfg_color[coil_offset], mew=0.9, markevery=4)
            axis.loglog(run["_tp"], run["_avg"], lw=1.4,
                        color=cfg_color[coil_offset], label=rf"$x_c={coil_offset:g}$")
        axis.set_xscale("symlog", linthresh=100.0)
        axis.set_xlabel(r"$\tau=\omega_0 t$")
        axis.set_ylabel(r"$A/a$")
        tag = "no background damping" if zeta0 == 0 else rf"$\zeta_0={zeta0:g}$"
        axis.set_title(rf"$\beta=0.5,\ \eta=0.5$: $A_0/a={a0:g}$, {tag}",
                       fontsize=9.5)
        axis.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "16_有限磁体代表衰减.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# 8. summary
# ---------------------------------------------------------------------------

summary["reproduction"] = {
    "python": "3.13.18 (MSC v.1944 64-bit)",
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "matplotlib": matplotlib.__version__,
    "cycle_quadrature": "fixed 2048-point Gauss-Legendre on theta in [0,2*pi]; "
                        "independent adaptive u-quadrature at 67 check points",
    "optimizer": "400-point log scan in [1e-4,5] + bounded refine + separate A->0 "
                 "floor candidate; classification reported explicitly",
    "integrator": "DOP853, rtol=1e-11, per-run atol, max_step=0.1 for the 12 full runs",
    "peak_locating": "brentq root of v=du/dtau, xtol=1e-12; never grid argmax",
    "runtime": "wall-clock time is recorded in docs/06_有限尺寸磁体敏感性_REPORT.md "
               "and in the console log; deliberately excluded from this JSON so that "
               "two consecutive runs produce byte-identical products",
}
summary["files"] = [
    "数值结果/有限磁体敏感性.csv",
    "数值结果/有限磁体敏感性摘要.json",
    "数值结果/14_有限磁体耦合与小振幅极限.png",
    "数值结果/15_有限磁体最优振幅.png",
    "数值结果/16_有限磁体代表衰减.png",
]
(OUT / "有限磁体敏感性摘要.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

# Keep the published terminology and layout in the full reproduction path.
from redraw_paper_figures import redraw_finite_magnet
redraw_finite_magnet()

progress("done")

print(json.dumps({
    "csv_rows": summary["csv"]["rows"],
    "optimum_type_counts": summary["optimum_type_counts"],
    "near_ties": summary["near_ties"],
    "flux_derivative_worst_relative": summary["checks_flux_derivative"]["worst_relative_difference"],
    "cycle_average_worst_relative": summary["checks_cycle_average"]["worst_relative_difference"],
    "small_size_ratios": summary["checks_small_size_sequence"]["halving_ratios"],
    "small_radius_errors": summary["checks_small_radius_asymptote"]["errors"],
    "centre_odd_worst": summary["checks_centre_symmetry"]["worst_odd_symmetry_error"],
    "energy_worst": summary["energy"]["worst_relative_residual"],
    "envelope_worst": summary["envelope_errors"]["worst"],
    "early_rate_worst": summary["early_rate_check"]["worst"],
    "late_rate_worst": summary["late_rate_check"]["worst"],
    "small_amplitude": summary["small_amplitude_runs"],
    "centre_scaling": summary["centre_small_amplitude_scaling"],
    "regression_centre_amplitude_rel":
        summary["regression"]["dipole_centre_optimum"]["amplitude_relative_difference"],
    "elapsed_seconds": time.time() - T_START,
}, ensure_ascii=False, indent=2))
