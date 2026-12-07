"""Stage 4: finite-coil-length geometric sensitivity at fixed N and R.

The axial turn average uses the physical single-loop flux including its 1/2
prefactor.  With f(z)=(1+z^2)^(-3/2), the dimensionless single-loop coupling is
g0=f'/2.  Consequently g_ell=(f(z+ell/2)-f(z-ell/2))/(2*ell), not twice that.

This script deliberately does not modify or reuse CoilModel's finite-length
quadrature: its Legendre weights are not divided by two for an axial average.
The accepted single-loop kernel is used unchanged for ell=0 and regression.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq, minimize_scalar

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

LENGTHS = [0.0, 0.25, 0.5, 1.0, 2.0]
OFFSETS = [0.0, 0.5, 1.0]
AMPLITUDES = np.logspace(math.log10(0.01), math.log10(3.0), 61)
SEARCH_AMPLITUDES = np.logspace(math.log10(1e-4), math.log10(5.0), 400)
ZETA_EM = 0.5
CENTRED_OPT = 0.9431977597049336
CENTRED_PEAK = 0.11529453117484201
LABEL = {0.0: "centred", 0.5: "instantaneous-peak offset", 1.0: "general offset"}
COLORS = {0.0: "C0", 0.5: "C2", 1.0: "C3"}
STYLES = {0.0: "-", 0.25: "--", 0.5: "-.", 1.0: ":", 2.0: "-"}


def flux_shape(z):
    return (1.0 + np.asarray(z, dtype=float) ** 2) ** (-1.5)


def flux_shape_integral(z):
    """Antiderivative of flux_shape: z/sqrt(1+z^2)."""
    z = np.asarray(z, dtype=float)
    return z / np.sqrt(1.0 + z * z)


def g_length(u, coil_offset, coil_length):
    """Per-turn-averaged dimensionless coupling, including the physical 1/2."""
    if coil_length == 0.0:
        return g_dimensionless(u, coil_offset)
    z = np.asarray(u, dtype=float) - coil_offset
    half = 0.5 * coil_length
    return (flux_shape(z + half) - flux_shape(z - half)) / (2.0 * coil_length)


def averaged_flux_shape(u, coil_offset, coil_length):
    """Normalized per-turn flux whose derivative with respect to u is g_length."""
    z = np.asarray(u, dtype=float) - coil_offset
    if coil_length == 0.0:
        return 0.5 * flux_shape(z)
    half = 0.5 * coil_length
    return (flux_shape_integral(z + half) - flux_shape_integral(z - half)) / (2.0 * coil_length)


def geff_length(amplitude, coil_offset, coil_length, quadrature_order=256):
    """Cycle average weighted by sin^2(theta), using the accepted ell=0 kernel."""
    amplitude = np.asarray(amplitude, dtype=float)
    if coil_length == 0.0:
        return g_eff_squared(amplitude, coil_offset, quadrature_order=quadrature_order)
    nodes, weights = cached_leggauss(quadrature_order)
    theta = np.pi * (nodes + 1.0)
    theta_weights = np.pi * weights
    u = amplitude[..., None] * np.cos(theta)
    integrand = g_length(u, coil_offset, coil_length) ** 2 * np.sin(theta) ** 2
    return np.sum(integrand * theta_weights, axis=-1) / np.pi


def geff_scalar(amplitude, coil_offset, coil_length, order=256):
    return float(np.asarray(
        geff_length(np.array([float(amplitude)]), coil_offset, coil_length, order)
    ).reshape(()))


def length_average_quad(u, coil_offset, coil_length):
    """Direct adaptive quadrature of the axial average of the existing g0."""
    value, error = quad(
        lambda s: float(g_dimensionless(u - s, coil_offset)),
        -0.5 * coil_length, 0.5 * coil_length,
        epsabs=2e-14, epsrel=2e-12, limit=300,
    )
    return value / coil_length, error / coil_length


def cycle_average_quad(amplitude, coil_offset, coil_length):
    value, error = quad(
        lambda theta: float(g_length(amplitude * math.cos(theta), coil_offset, coil_length)) ** 2
        * math.sin(theta) ** 2 / math.pi,
        0.0, 2.0 * math.pi, epsabs=2e-13, epsrel=2e-11, limit=400,
    )
    return value, error


def floor_value(coil_offset, coil_length):
    return float(g_length(0.0, coil_offset, coil_length) ** 2)


def instantaneous_peaks(coil_offset, coil_length):
    """Coarse detection followed by continuous bounded refinement of every peak."""
    grid = np.linspace(-4.0, 4.0, 2001)
    values = np.asarray(g_length(grid, coil_offset, coil_length), dtype=float) ** 2
    indices = np.where((values[1:-1] > values[:-2]) & (values[1:-1] >= values[2:]))[0] + 1
    peaks = []
    for index in indices:
        result = minimize_scalar(
            lambda u: -float(g_length(u, coil_offset, coil_length) ** 2),
            bounds=(float(grid[index - 1]), float(grid[index + 1])),
            method="bounded", options={"xatol": 1e-13},
        )
        position = float(result.x)
        if not peaks or abs(position - peaks[-1]["u"]) > 1e-6:
            peaks.append({"u": position, "g_squared": float(-result.fun)})
    return peaks


def optimum(coil_offset, coil_length):
    """Global coarse scan + bounded refinement + the separate A->0 candidate."""
    floor = floor_value(coil_offset, coil_length)
    coarse = np.asarray(geff_length(SEARCH_AMPLITUDES, coil_offset, coil_length, 256)).ravel()
    index = int(np.argmax(coarse))
    finite_value = float(coarse[index])
    finite_amplitude = float(SEARCH_AMPLITUDES[index])
    upper_boundary = index == len(SEARCH_AMPLITUDES) - 1
    if 0 < index < len(SEARCH_AMPLITUDES) - 1:
        refined = minimize_scalar(
            lambda a: -geff_scalar(a, coil_offset, coil_length, 256),
            bounds=(float(SEARCH_AMPLITUDES[index - 1]), float(SEARCH_AMPLITUDES[index + 1])),
            method="bounded", options={"xatol": 1e-13},
        )
        finite_amplitude = float(refined.x)
        finite_value = float(-refined.fun)
    if floor >= finite_value and floor >= float(coarse.max()):
        optimal_amplitude = 0.0
        peak = floor
        kind = "A_to_0_supremum"
    else:
        optimal_amplitude = finite_amplitude
        peak = finite_value
        kind = "upper_search_boundary" if upper_boundary else "finite_amplitude_internal"
    grid61 = np.asarray(geff_length(AMPLITUDES, coil_offset, coil_length, 256)).ravel()
    j = int(np.argmax(grid61))
    return {
        "coil_length": coil_length,
        "coil_offset": coil_offset,
        "label": LABEL[coil_offset],
        "optimum_type": kind,
        "optimal_amplitude": float(optimal_amplitude),
        "peak_g_eff_squared": float(peak),
        "small_amplitude_floor": floor,
        "best_finite_amplitude_candidate": finite_amplitude,
        "best_finite_amplitude_value": finite_value,
        "zero_floor_advantage_over_finite_candidate": float(floor - finite_value),
        "grid61_optimal_amplitude": float(AMPLITUDES[j]),
        "grid61_peak": float(grid61[j]),
        "grid61_is_left_boundary": bool(j == 0),
        "upper_search_boundary_hit": bool(upper_boundary and kind == "upper_search_boundary"),
        "search_range": [float(SEARCH_AMPLITUDES[0]), float(SEARCH_AMPLITUDES[-1])],
        "coarse_points": len(SEARCH_AMPLITUDES),
    }


def full_rhs(coil_offset, coil_length, zeta0, zeta_em):
    def rhs(tau, y):
        u, v, _, _ = y
        g2 = float(g_length(u, coil_offset, coil_length)) ** 2
        return [v, -u - 2.0 * zeta0 * v - 2.0 * zeta_em * g2 * v,
                2.0 * zeta0 * v * v, 2.0 * zeta_em * g2 * v * v]
    return rhs


def peaks_by_root(solution, tau_grid, v):
    """Positive turning points located by root-finding on v = du/dtau (Stage-3 convention)."""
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


def dynamic_checks():
    """Nonlinear energy consistency and the small-amplitude linear floor limit.

    Floor-limit observable: the late-window positive-peak decay rate must approach
    gamma_floor = zeta0 + zeta_em * g_ell^2(0; xc), following the accepted
    Stage-3 late-rate acceptance (relative tolerance 1e-2).

    The full waveform is NOT gated against the single-frequency linear solution:
    for a finite-length coil the averaged coupling has a nonzero slope at u=0, so
    g(u)^2 = g0^2 + 2 g0 g'_0 u + ...; the quadratic perturbation then produces
    an O(A0) waveform distortion about the linearized solution (verified to
    scale 10x per decade in A0). That distortion moves neither the envelope nor
    the decay rate. Its normalized waveform residual is still recorded below as
    a diagnostic instead of being hidden.
    """
    checks = []
    zeta0 = 1e-3

    # (1) Nonlinear energy consistency on a finite-length offset configuration.
    sol = solve_ivp(
        full_rhs(0.5, 1.0, zeta0, ZETA_EM), (0.0, 80.0),
        [0.5, 0.0, 0.0, 0.0], method="DOP853", rtol=1e-11, atol=1e-14,
        max_step=0.05, dense_output=True,
    )
    assert sol.success, sol.message
    tau = np.linspace(0.0, 80.0, 1601)
    u, v, q0, qem = sol.sol(tau)
    e0 = 0.5 * 0.5 ** 2
    energy = np.abs(0.5 * (u * u + v * v) + q0 + qem - e0) / e0
    nonlinear = {
        "kind": "nonlinear_energy_consistency",
        "A0": 0.5, "coil_offset": 0.5, "coil_length": 1.0,
        "worst_relative_energy_residual": float(energy.max()),
    }
    assert nonlinear["worst_relative_energy_residual"] < 1e-10, nonlinear
    checks.append(nonlinear)

    # (2) Small-amplitude linear floor limit across the full length sweep.
    for coil_length in LENGTHS:
        for coil_offset in [0.5, 1.0]:
            a0 = 1e-4
            sol = solve_ivp(
                full_rhs(coil_offset, coil_length, zeta0, ZETA_EM), (0.0, 80.0),
                [a0, 0.0, 0.0, 0.0], method="DOP853", rtol=1e-11, atol=1e-14,
                max_step=0.05, dense_output=True,
            )
            assert sol.success, sol.message
            tau = np.linspace(0.0, 80.0, 1601)
            u, v, q0, qem = sol.sol(tau)
            energy = np.abs(0.5 * (u * u + v * v) + q0 + qem - 0.5 * a0 * a0) / (0.5 * a0 * a0)
            floor = floor_value(coil_offset, coil_length)
            gamma = zeta0 + ZETA_EM * floor
            tp, ap = peaks_by_root(sol, tau, v)
            assert ap.size >= 5, (coil_offset, coil_length, ap.size)
            rates = np.log(ap[:-1] / ap[1:]) / np.diff(tp)
            late = rates[-min(5, rates.size):]
            late_rate_dev = float(np.max(np.abs(late - gamma) / gamma))
            omega = math.sqrt(1.0 - gamma * gamma)
            envelope_reference = a0 * np.exp(-gamma * tp)
            envelope_error = float(np.max(np.abs(ap - envelope_reference) / envelope_reference))
            wave_reference = np.exp(-gamma * tau) * a0 * (
                np.cos(omega * tau) + gamma / omega * np.sin(omega * tau)
            )
            waveform_residual = float(np.max(np.abs(u - wave_reference)) / a0)
            item = {
                "kind": "small_amplitude_linear_floor",
                "A0": a0, "coil_offset": coil_offset, "coil_length": coil_length,
                "worst_relative_energy_residual": float(energy.max()),
                "linear_floor_rate": gamma,
                "small_amplitude_floor_g2": floor,
                "positive_peaks": int(ap.size),
                "late_window_peak_intervals": int(late.size),
                "late_rate_relative_deviation_from_floor": late_rate_dev,
                "envelope_relative_error_vs_linear_envelope": envelope_error,
                "waveform_normalized_residual_diagnostic": waveform_residual,
                "note": "waveform residual is the O(A0) distortion about the linearised "
                        "single-frequency solution; reported but not gated, since the "
                        "floor limit is an envelope/rate statement",
            }
            assert item["worst_relative_energy_residual"] < 1e-10, item
            assert late_rate_dev < 1e-2, item
            checks.append(item)
    return checks


summary = {
    "task": "04 coil-length geometric sensitivity",
    "model": "uniform finite-length coil, point dipole, negligible self-inductance, linear spring",
    "assumptions": {
        "total_turns_N": "fixed",
        "total_resistance_R": "fixed",
        "turn_distribution": "uniform along the coil length; per-turn arithmetic average",
        "meaning": "isolates geometric axial averaging; not a literal coil-manufacturing prescription",
        "zeta_em": ZETA_EM,
    },
    "normalization": {
        "f": "(1+z^2)^(-3/2)",
        "single_loop_g": "f'/2",
        "finite_length_g": "(f(z+ell/2)-f(z-ell/2))/(2*ell)",
        "task_draft_erratum": "an earlier draft omitted both factors 1/2; corrected before production",
        "legacy_CoilModel_note": "finite-length Legendre weights lack the 1/2 axial-average normalization; not used or modified",
    },
    "lengths": LENGTHS,
    "offsets": OFFSETS,
    "amplitude_grid": [float(AMPLITUDES[0]), float(AMPLITUDES[-1]), len(AMPLITUDES)],
}

# 1. Thin-limit, closed-form, flux-derivative and quadrature checks.
thin_rows = []
for xc in OFFSETS:
    for u in [-1.0, -0.3, 0.0, 0.2, 0.75, 1.5]:
        reference = float(g_dimensionless(u, xc))
        value = float(g_length(u, xc, 1e-3))
        thin_rows.append({"u": u, "xc": xc, "reference": reference, "closed": value,
                          "absolute_difference": abs(value - reference)})
thin_worst = max(row["absolute_difference"] / (1.0 + abs(row["reference"])) for row in thin_rows)
assert thin_worst < 1e-5, thin_worst
summary["thin_limit_check"] = {"ell": 1e-3, "points": len(thin_rows),
                                "worst_scaled_absolute_difference": thin_worst,
                                "rows": thin_rows}

# A second-order Taylor check at a generic non-symmetric point.
def thin_error(ell):
    return abs(float(g_length(0.37, 0.2, ell)) - float(g_dimensionless(0.37, 0.2)))
err1, err2 = thin_error(0.01), thin_error(0.005)
ratio = err1 / err2
assert 3.0 < ratio < 5.2, ratio
summary["thin_limit_second_order_check"] = {"ell_pair": [0.01, 0.005],
                                              "error_pair": [err1, err2], "ratio": ratio}

rng = np.random.default_rng(20261201)
quad_rows = []
for _ in range(24):
    u = float(rng.uniform(-1.5, 1.5))
    xc = float(rng.choice(OFFSETS))
    ell = float(rng.choice(LENGTHS[1:]))
    closed = float(g_length(u, xc, ell))
    numerical, error = length_average_quad(u, xc, ell)
    difference = abs(closed - numerical)
    assert difference <= 1e-8 + 1e-8 * abs(closed), (u, xc, ell, closed, numerical)
    quad_rows.append({"u": u, "xc": xc, "ell": ell, "closed": closed,
                      "adaptive_quad": numerical, "absolute_difference": difference})
summary["closed_form_vs_length_quad"] = {
    "points": len(quad_rows),
    "worst_absolute_difference": max(row["absolute_difference"] for row in quad_rows),
    "rows": quad_rows,
}

derivative_rows = []
for ell in LENGTHS[1:]:
    for xc in OFFSETS:
        for u in [-0.7, 0.0, 0.8]:
            h = 1e-5 * (1.0 + abs(u - xc))
            numerical = float((averaged_flux_shape(u + h, xc, ell) - averaged_flux_shape(u - h, xc, ell)) / (2.0 * h))
            closed = float(g_length(u, xc, ell))
            difference = abs(numerical - closed)
            assert difference <= 2e-8 + 2e-8 * abs(closed), (u, xc, ell, difference)
            derivative_rows.append({"u": u, "xc": xc, "ell": ell, "absolute_difference": difference})
summary["flux_derivative_check"] = {"points": len(derivative_rows),
                                     "worst_absolute_difference": max(row["absolute_difference"] for row in derivative_rows)}

symmetry = []
for ell in LENGTHS:
    zero = float(g_length(0.0, 0.0, ell))
    assert zero == 0.0, (ell, zero)
    odd_error = max(abs(float(g_length(u, 0.0, ell)) + float(g_length(-u, 0.0, ell)))
                    for u in [0.1, 0.5, 1.0, 1.7])
    assert odd_error < 1e-14
    symmetry.append({"ell": ell, "g_at_u0_xc0": zero, "odd_symmetry_absolute_error": odd_error})
summary["centre_symmetry"] = symmetry

cycle_rows = []
for ell in LENGTHS:
    for xc in OFFSETS:
        for amplitude in [0.05, 0.5, 1.3]:
            closed = geff_scalar(amplitude, xc, ell, 512)
            numerical, _ = cycle_average_quad(amplitude, xc, ell)
            relative = abs(closed - numerical) / max(abs(numerical), 1e-300)
            assert relative < 1e-8, (ell, xc, amplitude, relative)
            cycle_rows.append({"ell": ell, "xc": xc, "A": amplitude,
                               "closed_gauss_512": closed, "adaptive_quad": numerical,
                               "relative_difference": relative})
summary["cycle_average_quad_check"] = {
    "points": len(cycle_rows),
    "worst_relative_difference": max(row["relative_difference"] for row in cycle_rows),
    "rows": cycle_rows,
}

summary["dynamic_checks"] = dynamic_checks()

# 2. Full 5 x 3 x 61 production grid.
csv_path = OUT / "线圈长度敏感性.csv"
with csv_path.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["coil_length", "coil_offset", "amplitude", "g_eff_squared"])
    for ell in LENGTHS:
        for xc in OFFSETS:
            values = np.asarray(geff_length(AMPLITUDES, xc, ell, 256)).ravel()
            assert np.isfinite(values).all()
            assert (values >= 0.0).all()
            for amplitude, value in zip(AMPLITUDES, values):
                writer.writerow([ell, xc, float(amplitude), float(value)])
summary["csv"] = {"rows": len(LENGTHS) * len(OFFSETS) * len(AMPLITUDES),
                   "columns": ["coil_length", "coil_offset", "amplitude", "g_eff_squared"]}

# 3. Floors, optima and instantaneous peaks.
floors = []
optima = []
instantaneous = []
for ell in LENGTHS:
    for xc in OFFSETS:
        floor = floor_value(xc, ell)
        floors.append({"coil_length": ell, "coil_offset": xc,
                       "g_at_zero": float(g_length(0.0, xc, ell)),
                       "g_eff_squared_at_zero": floor,
                       "small_amplitude_decay_rate_zeta0_0": ZETA_EM * floor})
        optima.append(optimum(xc, ell))
        instantaneous.append({"coil_length": ell, "coil_offset": xc,
                              "peaks": instantaneous_peaks(xc, ell)})
summary["small_amplitude_floors"] = floors
summary["optima"] = optima
summary["instantaneous_peaks"] = instantaneous
assert not any(row["upper_search_boundary_hit"] for row in optima), optima

# 4. Regression against accepted Stage-3 grid and central continuous optimum.
stage3 = json.loads((OUT / "三构型对照摘要.json").read_text(encoding="utf-8"))
regression = []
for old in stage3["optima"]:
    xc = old["coil_offset"]
    values = np.asarray(geff_length(AMPLITUDES, xc, 0.0, 256)).ravel()
    j = int(np.argmax(values))
    amplitude_difference = abs(float(AMPLITUDES[j]) - old["grid_optimal_amplitude"])
    peak_relative = abs(float(values[j]) - old["grid_peak_g_eff_squared"]) / old["grid_peak_g_eff_squared"]
    assert amplitude_difference == 0.0
    assert peak_relative < 1e-12
    regression.append({"xc": xc, "grid_amplitude": float(AMPLITUDES[j]),
                       "peak_relative_difference_to_stage3": peak_relative})
central = next(row for row in optima if row["coil_length"] == 0.0 and row["coil_offset"] == 0.0)
central_amplitude_relative = abs(central["optimal_amplitude"] - CENTRED_OPT) / CENTRED_OPT
central_peak_relative = abs(central["peak_g_eff_squared"] - CENTRED_PEAK) / CENTRED_PEAK
assert central_amplitude_relative < 1e-6, central
assert central_peak_relative < 1e-6, central
summary["stage3_regression"] = {"grid": regression,
                                 "central_amplitude_relative_difference": central_amplitude_relative,
                                 "central_peak_relative_difference": central_peak_relative}

# 5. Figure 12: instantaneous coupling and the small-amplitude limit.
fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))
u_grid = np.linspace(-2.5, 2.5, 1201)
for ell in LENGTHS:
    axes[0].plot(u_grid, np.asarray(g_length(u_grid, 0.0, ell)) ** 2,
                 linestyle=STYLES[ell], lw=1.7, label=rf"$\ell={ell:g}$")
axes[0].set_xlabel(r"$u=x/a$")
axes[0].set_ylabel(r"$g_\ell^2(u;0)$")
axes[0].set_title("Centred coil: length average preserves zero and shifts the double peaks")
axes[0].legend(ncol=2, fontsize=8)
for xc in OFFSETS[1:]:
    values = [floor_value(xc, ell) for ell in LENGTHS]
    axes[1].plot(LENGTHS, values, "o-", color=COLORS[xc], lw=1.8, label=rf"$x_c={xc:g}$")
axes[1].axhline(0.0, color="k", lw=0.8)
axes[1].set_xlabel(r"Coil length $\ell=L/a$")
axes[1].set_ylabel(r"Small-amplitude limit $\overline{g_\ell^2}(0;x_c)$")
axes[1].set_title("Offset-dependent small-amplitude coupling limit")
axes[1].legend()
fig.tight_layout()
fig.savefig(OUT / "12_线圈长度对耦合与小振幅极限.png")
plt.close(fig)

# 6. Figure 13: continuous optima with explicit zero-amplitude classifications.
fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))
for xc in OFFSETS:
    rows = [row for row in optima if row["coil_offset"] == xc]
    x = [row["coil_length"] for row in rows]
    a = [row["optimal_amplitude"] for row in rows]
    peak = [row["peak_g_eff_squared"] for row in rows]
    axes[0].plot(x, a, "o-", color=COLORS[xc], lw=1.8, label=rf"$x_c={xc:g}$")
    axes[1].plot(x, peak, "o-", color=COLORS[xc], lw=1.8, label=rf"$x_c={xc:g}$")
    for row in rows:
        if row["optimum_type"] == "A_to_0_supremum":
            axes[0].annotate(r"$A\to0$", (row["coil_length"], 0.0),
                             xytext=(0, 10), textcoords="offset points",
                             ha="center", fontsize=8, color=COLORS[xc])
axes[0].set_xlabel(r"Coil length $\ell=L/a$")
axes[0].set_ylabel(r"Optimal amplitude $A_{\rm opt}/a$")
axes[0].set_title("Continuous optimum after global scan, refinement and small-amplitude-limit comparison")
axes[0].set_ylim(bottom=-0.03)
axes[0].legend()
axes[1].set_xlabel(r"Coil length $\ell=L/a$")
axes[1].set_ylabel(r"Peak $\overline{g_\ell^2}$")
axes[1].set_title("Maximum cycle-averaged coupling")
axes[1].legend()
fig.tight_layout()
fig.savefig(OUT / "13_线圈长度对最优振幅的影响.png")
plt.close(fig)

summary["reproduction"] = {
    "python": "3.13.18 (MSC v.1944 64-bit)",
    "numpy": np.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
    "cycle_quadrature": "fixed 256-point Gauss-Legendre; 512-point and adaptive-quad cross-checks",
    "optimizer": "400-point log scan + bounded refine + separate A->0 limit candidate",
}
summary["files"] = [
    "数值结果/线圈长度敏感性.csv", "数值结果/线圈长度敏感性摘要.json",
    "数值结果/12_线圈长度对耦合与小振幅极限.png", "数值结果/13_线圈长度对最优振幅的影响.png",
]
(OUT / "线圈长度敏感性摘要.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

print(json.dumps({
    "csv": summary["csv"],
    "thin_limit_worst": thin_worst,
    "thin_second_order_ratio": ratio,
    "length_quad_worst": summary["closed_form_vs_length_quad"]["worst_absolute_difference"],
    "cycle_quad_worst": summary["cycle_average_quad_check"]["worst_relative_difference"],
    "dynamic_checks": summary["dynamic_checks"],
    "optima": optima,
}, ensure_ascii=False, indent=2))
