"""Run and validate the first P2 numerical experiments.

Outputs are written next to the code directory in ../数值结果.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks
from scipy.optimize import minimize_scalar

from p2_core import (
    CoilModel,
    PhysicalOscillator,
    centered_small_amplitude,
    g_dimensionless,
    g_eff_squared,
    linear_dimensionless_solution,
    simulate_averaged_amplitude,
    simulate_dimensionless,
    single_loop_flux,
    single_loop_g,
)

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

summary = {"model": "single-loop point-dipole, negligible self-inductance"}

# 1. Analytical G=dPhi/dx: compare with an independent finite difference.
radius = 0.02
magnetic_moment = 1.0
x_check = np.linspace(-0.08, 0.08, 401)
h = 1e-7
g_fd = (
    single_loop_flux(x_check + h, 0.0, radius, magnetic_moment)
    - single_loop_flux(x_check - h, 0.0, radius, magnetic_moment)
) / (2.0 * h)
g_exact = single_loop_g(x_check, 0.0, radius, magnetic_moment)
g_scale = np.max(np.abs(g_exact))
derivative_error = float(np.max(np.abs(g_fd - g_exact)) / g_scale)
summary["flux_derivative_max_scaled_error"] = derivative_error
assert derivative_error < 2e-8, derivative_error

# 2. Linear damping: independent analytical limiting case.
u0_linear = 0.4
zeta0_linear = 0.02
tau_linear = np.linspace(0.0, 80.0, 2001)
linear_numeric = simulate_dimensionless(
    u0_linear, zeta_em=0.0, zeta0=zeta0_linear,
    tau_max=float(tau_linear[-1]), max_step=0.05
)
linear_error = float(np.max(np.abs(
    linear_numeric.sol(tau_linear)[0]
    - linear_dimensionless_solution(u0_linear, zeta0_linear, tau_linear)
)))
summary["linear_limit_max_absolute_error"] = linear_error
assert linear_error < 2e-8, linear_error

# 3. Position-dependent damping profiles and amplitude-dependent averages.
u = np.linspace(-2.0, 2.0, 1200)
amplitudes = np.logspace(-2.0, 1.0, 300)
offsets = [0.0, 0.5, 1.0]

fig, ax = plt.subplots(figsize=(7.2, 4.4))
for offset in offsets:
    ax.plot(u, g_dimensionless(u, offset) ** 2, label=rf"$X_c/a={offset:g}$")
ax.set(xlabel=r"Magnet displacement $u=x/a$", ylabel=r"Dimensionless damping $g^2(u)$")
ax.legend(title="Coil position")
fig.tight_layout()
fig.savefig(OUT / "01_位置相关阻尼分布.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(7.2, 4.4))
for offset in offsets:
    values = g_eff_squared(amplitudes, offset)
    ax.loglog(amplitudes, values, label=rf"$X_c/a={offset:g}$")
ax.loglog(amplitudes, 9.0 / 16.0 * amplitudes**2, "k--", label=r"Centred small-$A$: $9A^2/16$")
ax.set(xlabel=r"Amplitude $A/a$", ylabel=r"Cycle-averaged $g_{\rm eff}^2(A)$")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "02_振幅相关等效阻尼.png")
plt.close(fig)

small_a = np.array([1e-4, 2e-4, 4e-4])
small_ratio = g_eff_squared(small_a, 0.0) / (9.0 / 16.0 * small_a**2)
summary["centred_small_amplitude_coefficient_ratios"] = small_ratio.tolist()
assert np.max(np.abs(small_ratio - 1.0)) < 1e-5

optimum = minimize_scalar(
    lambda amplitude: -float(g_eff_squared(amplitude, 0.0)),
    bounds=(0.05, 3.0), method="bounded",
    options={"xatol": 1e-10}
)
summary["centred_optimal_amplitude_over_radius"] = float(optimum.x)
summary["centred_optimal_g_eff_squared"] = float(-optimum.fun)

# 4. Centred coil: full nonlinear integration vs averaged and algebraic approximations.
u0 = 0.5
zeta_em = 0.05
tau_max = 600.0
full = simulate_dimensionless(
    u0, zeta_em, coil_offset=0.0, zeta0=0.0,
    tau_max=tau_max, max_step=0.08
)
averaged = simulate_averaged_amplitude(
    u0, zeta_em, coil_offset=0.0, zeta0=0.0, tau_max=tau_max
)
tau = np.linspace(0.0, tau_max, 6001)
y = full.sol(tau)
peaks, _ = find_peaks(y[0], distance=35)
peak_tau = np.concatenate(([0.0], tau[peaks]))
peak_a = np.concatenate(([u0], y[0, peaks]))
peak_averaged = averaged.sol(peak_tau)[0]
peak_algebraic = centered_small_amplitude(u0, zeta_em, peak_tau)
valid = peak_a > 0.03 * u0
relative_averaged_error = np.abs(peak_averaged[valid] - peak_a[valid]) / peak_a[valid]
relative_algebraic_error = np.abs(peak_algebraic[valid] - peak_a[valid]) / peak_a[valid]
summary["decay_valid_peak_count"] = int(np.sum(valid))
summary["averaged_envelope_max_relative_error"] = float(np.max(relative_averaged_error))
summary["algebraic_envelope_max_relative_error"] = float(np.max(relative_algebraic_error))
summary["algebraic_envelope_rms_relative_error"] = float(np.sqrt(np.mean(relative_algebraic_error**2)))

fig, ax = plt.subplots(figsize=(8.0, 4.7))
ax.plot(tau, y[0], color="0.65", lw=0.7, label="Full nonlinear solution $u(\\tau)$")
ax.plot(peak_tau, peak_a, "o-", ms=2.8, lw=1.2, label="Numerical peaks")
ax.plot(peak_tau, peak_averaged, "--", lw=1.5, label="Cycle-averaged envelope")
ax.plot(peak_tau, peak_algebraic, ":", lw=2.0, label=r"$A_0[1+(9/8)\zeta_e A_0^2\tau]^{-1/2}$")
ax.set(xlabel=r"Dimensionless time $\tau=\omega_0t$", ylabel=r"$u=x/a$ or envelope $A/a$")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "03_中心线圈非指数衰减.png")
plt.close(fig)

# 5. Energy consistency: mechanical + background heat + Joule heat = initial energy.
mechanical = 0.5 * (y[1] ** 2 + y[0] ** 2)
initial_energy = 0.5 * u0**2
energy_residual = mechanical + y[2] + y[3] - initial_energy
relative_energy_error = np.abs(energy_residual) / initial_energy
summary["max_relative_energy_residual"] = float(np.max(relative_energy_error))
assert np.max(relative_energy_error) < 2e-8

fig, ax = plt.subplots(figsize=(7.2, 4.4))
ax.semilogy(tau, np.maximum(relative_energy_error, 1e-17))
ax.set(xlabel=r"$\tau$", ylabel=r"$|E_{\rm mech}+Q_0+Q_{\rm em}-E(0)|/E(0)$")
fig.tight_layout()
fig.savefig(OUT / "04_能量一致性检验.png")
plt.close(fig)

# 6. Numerical tolerance independence.
loose = simulate_dimensionless(
    u0, zeta_em, coil_offset=0.0, zeta0=0.0,
    tau_max=tau_max, rtol=1e-7, atol=1e-9, max_step=0.08
)
tolerance_difference = np.max(np.abs(loose.sol(tau)[0] - y[0]))
summary["tolerance_comparison_max_absolute_difference"] = float(tolerance_difference)
assert tolerance_difference < 2e-5

# 7. A genuinely small-amplitude case for the algebraic asymptotic result.
u0_small = 0.05
zeta_em_small = 0.5
tau_max_small = 1000.0
small_full = simulate_dimensionless(
    u0_small, zeta_em_small, coil_offset=0.0, zeta0=0.0,
    tau_max=tau_max_small, max_step=0.08
)
small_averaged = simulate_averaged_amplitude(
    u0_small, zeta_em_small, coil_offset=0.0, zeta0=0.0,
    tau_max=tau_max_small
)
tau_small = np.linspace(0.0, tau_max_small, 5001)
y_small = small_full.sol(tau_small)
peaks_small, _ = find_peaks(y_small[0], distance=25)
small_peak_tau = np.concatenate(([0.0], tau_small[peaks_small]))
small_peak_a = np.concatenate(([u0_small], y_small[0, peaks_small]))
small_peak_avg = small_averaged.sol(small_peak_tau)[0]
small_peak_alg = centered_small_amplitude(u0_small, zeta_em_small, small_peak_tau)
small_valid = small_peak_a > 0.1 * u0_small
summary["small_amplitude_case"] = {
    "u0": u0_small,
    "zeta_em": zeta_em_small,
    "tau_max": tau_max_small,
    "averaged_max_relative_error": float(np.max(np.abs(
        small_peak_avg[small_valid] - small_peak_a[small_valid]
    ) / small_peak_a[small_valid])),
    "algebraic_max_relative_error": float(np.max(np.abs(
        small_peak_alg[small_valid] - small_peak_a[small_valid]
    ) / small_peak_a[small_valid])),
}

fig, ax = plt.subplots(figsize=(7.2, 4.4))
ax.plot(small_peak_tau, small_peak_a, "o-", ms=2.5, lw=1.0, label="Full numerical peaks")
ax.plot(small_peak_tau, small_peak_avg, "--", lw=1.4, label="Cycle-averaged")
ax.plot(small_peak_tau, small_peak_alg, ":", lw=2.0, label="Small-amplitude algebraic")
ax.set(xlabel=r"$\tau$", ylabel=r"$A/a$", title=r"Centred coil, $A_0/a=0.05$")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "03b_小振幅代数衰减验证.png")
plt.close(fig)

# 8. Reproducible peak data.
with (OUT / "中心线圈衰减峰值.csv").open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow(["tau", "A_numerical", "A_cycle_averaged", "A_small_amplitude_algebraic"])
    writer.writerows(zip(peak_tau, peak_a, peak_averaged, peak_algebraic))

summary["parameters"] = {
    "u0": u0,
    "zeta_em": zeta_em,
    "zeta0": 0.0,
    "coil_offset": 0.0,
    "tau_max": tau_max,
    "rtol": 1e-10,
    "atol": 1e-12,
}

with (OUT / "第一批数值验证摘要.json").open("w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

print(json.dumps(summary, ensure_ascii=False, indent=2))
