"""Stage 2: crossover between background damping and electromagnetic damping.

Centred coil, single loop, point dipole, no self-inductance.

Slow-flow model (derived in the report, reproduced here for reference):

    dA/dtau = -zeta0*A - (9/16)*zeta_e*A^3

With w = A^-2 the equation becomes linear,  dw/dtau - 2*zeta0*w = 2*k  with
k = (9/16)*zeta_e, so with B = k/zeta0 = 9*zeta_e/(16*zeta0):

    A^-2(tau) = (A0^-2 + B) * exp(2*zeta0*tau) - B          (closed form)

The two terms in dA/dtau are equal when zeta0*A = (9/16)*zeta_e*A^3, i.e.

    A_* = (4/3) * sqrt(zeta0/zeta_e)                          (note A_*^2 = 1/B)

and the envelope reaches A_* at

    tau_* = ln( 2B / (A0^-2 + B) ) / (2*zeta0)                (needs A0 > A_*)

Everything is dimensionless. This script only produces numerical observations;
it makes no claim about real apparatus.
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
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from p2_core import g_eff_squared, simulate_averaged_amplitude, simulate_dimensionless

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

ZETA_EM = 0.5
ZETA0_VALUES = [1e-4, 3e-4, 1e-3]
AMPLITUDES0 = [0.03, 0.05, 0.1]
DT = 0.05

summary: dict = {
    "model": "single-loop point-dipole, negligible self-inductance, centred coil",
    "task": "02 background/electromagnetic damping crossover",
    "zeta_em": ZETA_EM,
}

# ---------------------------------------------------------------------------
# analytic building blocks
# ---------------------------------------------------------------------------

def rate_coefficient(zeta_em: float) -> float:
    """k in dA/dtau = -zeta0*A - k*A^3 for the centred small-amplitude limit."""
    return 9.0 * zeta_em / 16.0


def b_group(zeta_em: float, zeta0: float) -> float:
    """B = k/zeta0 = 9 zeta_em / (16 zeta0)."""
    return rate_coefficient(zeta_em) / zeta0


def crossover_amplitude(zeta_em: float, zeta0: float) -> float:
    """A_* = (4/3) sqrt(zeta0/zeta_em); equals 1/sqrt(B)."""
    return 4.0 / 3.0 * math.sqrt(zeta0 / zeta_em)


def crossover_time(zeta_em: float, zeta0: float, a0: float):
    """tau_* = ln(2B/(A0^-2 + B))/(2 zeta0); None when A0 <= A_* (no crossover)."""
    b = b_group(zeta_em, zeta0)
    ratio = 2.0 * b / (a0 ** -2 + b)
    if ratio <= 1.0:
        return None
    return math.log(ratio) / (2.0 * zeta0)


def analytic_envelope(zeta_em: float, zeta0: float, a0: float, tau):
    """Closed-form envelope A(tau); valid while A stays small."""
    b = b_group(zeta_em, zeta0)
    tau = np.asarray(tau, dtype=float)
    inner = (a0 ** -2 + b) * np.exp(2.0 * zeta0 * tau) - b
    return 1.0 / np.sqrt(np.maximum(inner, 1e-300))


def envelope_time(zeta_em: float, zeta0: float, a0: float, target: float) -> float:
    """Inverse of the closed form: time at which A(tau) = target (analytic sizing only)."""
    b = b_group(zeta_em, zeta0)
    ratio = (target ** -2 + b) / (a0 ** -2 + b)
    return math.log(ratio) / (2.0 * zeta0)


# independent check that the closed form really solves the slow-flow ODE
def verify_closed_form():
    zeta0, a0 = 3e-4, 0.05
    tau = np.linspace(0.0, 1200.0, 400)
    sol = solve_ivp(
        lambda t, y: [-zeta0 * y[0] - rate_coefficient(ZETA_EM) * y[0] ** 3],
        (0.0, float(tau[-1])), [a0], method="DOP853",
        rtol=1e-12, atol=1e-14, dense_output=True,
    )
    assert sol.success
    numeric = sol.sol(tau)[0]
    closed = analytic_envelope(ZETA_EM, zeta0, a0, tau)
    error = float(np.max(np.abs(numeric - closed) / closed))
    assert error < 1e-9, error
    return {"zeta0": zeta0, "a0": a0, "tau_max": float(tau[-1]),
            "max_relative_difference": error}


summary["closed_form_check"] = verify_closed_form()

# ---------------------------------------------------------------------------
# helpers for the numerical side
# ---------------------------------------------------------------------------

def peaks_of(solution, tau, u, v, dt=DT):
    """Turning points located by root-finding on v = du/dtau, not by sampling.

    Why root-finding: sampling on a grid of spacing dt puts each peak up to dt/2
    away from the true turning point. The decay rate is a difference of logs
    divided by a short tau gap, so that position error is amplified by 1/dt and
    biased the A_* identification by ~7% at dt=0.05. Root-finding removes it
    (measured: 7.2% -> 0.044%).
    """
    sign_change = np.where(np.sign(v[:-1]) * np.sign(v[1:]) < 0)[0]
    tp, ap = [], []
    for i in sign_change:
        t = brentq(lambda t: solution.sol(t)[1], tau[i], tau[i + 1], xtol=1e-12, rtol=1e-14)
        value = float(solution.sol(t)[0])
        if value > 0.0:
            tp.append(float(t))
            ap.append(value)
    return np.array(tp), np.array(ap)


def local_rate(tau_peaks, a_peaks):
    """lambda_i = ln(A_i/A_{i+1}) / (tau_{i+1}-tau_i), tagged with the geometric mean A."""
    lam = np.log(a_peaks[:-1] / a_peaks[1:]) / np.diff(tau_peaks)
    a_mid = np.sqrt(a_peaks[:-1] * a_peaks[1:])
    return a_mid, lam


def amplitude_at(tau_peaks, a_peaks, target):
    """Time at which the measured envelope first falls below `target` (linear interpolation)."""
    for i in range(a_peaks.size - 1):
        if a_peaks[i] >= target > a_peaks[i + 1]:
            f = (a_peaks[i] - target) / (a_peaks[i] - a_peaks[i + 1])
            return float(tau_peaks[i] + f * (tau_peaks[i + 1] - tau_peaks[i]))
    return None


def identify_crossover_amplitude(a_mid, lam, zeta0):
    """A where the measured local decay rate equals twice the background rate.

    Only the input zeta0 and the measured envelope are used; the analytic
    envelope plays no part in this estimate.
    """
    keep = (a_mid > 1e-4)
    a, l = a_mid[keep], lam[keep]
    order = np.argsort(l)
    l_sorted, a_sorted = l[order], a[order]
    target = 2.0 * zeta0
    if not (l_sorted[0] <= target <= l_sorted[-1]):
        return None
    return float(np.interp(target, l_sorted, a_sorted))


# ---------------------------------------------------------------------------
# main numerical sweep
# ---------------------------------------------------------------------------

LEADING = 9.0 / 16.0
small_amplitude = {}
for a in [1e-3, 0.01, 0.02, 0.03, 0.05, 0.1]:
    exact = float(np.asarray(g_eff_squared(np.array([a]), 0.0, quadrature_order=256)).reshape(()))
    leading = LEADING * a ** 2
    small_amplitude[f"{a:g}"] = {
        "g_eff_squared_exact": exact,
        "g_eff_squared_leading_9A2_over_16": leading,
        "relative_deviation": abs(exact - leading) / leading,
    }
summary["small_amplitude_leading_term"] = small_amplitude

cases = []
case_id = 0
for zeta0 in ZETA0_VALUES:
    for a0 in AMPLITUDES0:
        case_id += 1
        a_star = crossover_amplitude(ZETA_EM, zeta0)
        tau_star = crossover_time(ZETA_EM, zeta0, a0)
        has_cross = tau_star is not None

        # window: sized from the closed form down to 0.35*A_* (or 0.35*A0 if no crossover)
        target = 0.35 * (a_star if has_cross else min(a0, a_star))
        target = min(target, 0.9 * a0)
        tau_end = envelope_time(ZETA_EM, zeta0, a0, target) * 1.15
        tau_end = float(np.clip(tau_end, 600.0, 12000.0))

        tau = np.arange(0.0, tau_end + 0.5 * DT, DT)
        full = simulate_dimensionless(
            a0, ZETA_EM, coil_offset=0.0, zeta0=zeta0,
            tau_max=float(tau[-1]), rtol=1e-10, atol=1e-13, max_step=0.2,
        )
        assert full.success, (zeta0, a0, full.message)
        y = full.sol(tau)
        u, v, q0, qem = y[0], y[1], y[2], y[3]

        mech = 0.5 * (u ** 2 + v ** 2)
        energy_residual = np.abs(mech + q0 + qem - 0.5 * a0 ** 2) / (0.5 * a0 ** 2)

        averaged = simulate_averaged_amplitude(
            a0, ZETA_EM, coil_offset=0.0, zeta0=zeta0,
            tau_max=float(tau[-1]), rtol=1e-10, atol=1e-13, max_step=0.5,
        )
        assert averaged.success

        tp, ap = peaks_of(full, tau, u, v)
        tp = np.concatenate(([0.0], tp))
        ap = np.concatenate(([a0], ap))
        keep = ap > 0.02 * a0
        tp, ap = tp[keep], ap[keep]
        env_avg = averaged.sol(tp)[0]
        env_ana = analytic_envelope(ZETA_EM, zeta0, a0, tp)

        err_full_vs_avg = np.abs(env_avg - ap) / ap
        err_avg_vs_ana = np.abs(env_ana - env_avg) / env_avg

        # measured local decay rate vs the slow-flow prediction zeta0 + zeta_e*g_eff^2(A)
        a_mid, lam = local_rate(tp, ap)
        model_rate = np.array([zeta0 + ZETA_EM * float(
            np.asarray(g_eff_squared(np.array([a]), 0.0, quadrature_order=256)).reshape(()))
            for a in a_mid])
        rate_check = np.abs(lam - model_rate) / model_rate

        a_star_num = identify_crossover_amplitude(a_mid, lam, zeta0)
        tau_star_num = amplitude_at(tp, ap, a_star) if has_cross else None

        cases.append({
            "case_id": case_id,
            "coil_offset": 0.0,
            "zeta0": zeta0,
            "zeta_em": ZETA_EM,
            "initial_amplitude": a0,
            "tau_max": float(tau[-1]),
            "peak_count": int(tp.size),
            "A_star_formula": a_star,
            "A_star_numeric": a_star_num,
            "A_star_relative_deviation": (
                None if a_star_num is None else abs(a_star_num - a_star) / a_star),
            "crossover_exists": has_cross,
            "tau_star_formula": tau_star,
            "tau_star_numeric": tau_star_num,
            "tau_star_relative_deviation": (
                None if (tau_star_num is None or not has_cross)
                else abs(tau_star_num - tau_star) / tau_star),
            "max_relative_energy_residual": float(energy_residual.max()),
            "full_vs_cycle_averaged_max_relative_error": float(err_full_vs_avg.max()),
            "cycle_averaged_vs_analytic_max_relative_error": float(err_avg_vs_ana.max()),
            "measured_rate_vs_slow_flow_max_relative_error": float(rate_check.max()),
            "final_amplitude": float(ap[-1]),
            "_tau_peaks": tp, "_a_peaks": ap, "_env_avg": env_avg, "_env_ana": env_ana,
            "_a_mid": a_mid, "_lam": lam,
        })

# optional offset control: x_c = 0.5 keeps a non-zero small-amplitude rate
zc0, zc_a0 = 1e-3, 0.05
tau_ctrl = np.arange(0.0, 3000.0 + 0.5 * DT, DT)
ctrl = simulate_dimensionless(zc_a0, ZETA_EM, coil_offset=0.5, zeta0=zc0,
                              tau_max=float(tau_ctrl[-1]), rtol=1e-10, atol=1e-13, max_step=0.2)
assert ctrl.success
ctrl_y = ctrl.sol(tau_ctrl)
ctrl_mech = 0.5 * (ctrl_y[0] ** 2 + ctrl_y[1] ** 2)
ctrl_resid = np.abs(ctrl_mech + ctrl_y[2] + ctrl_y[3] - 0.5 * zc_a0 ** 2) / (0.5 * zc_a0 ** 2)
ctrl_tp, ctrl_ap = peaks_of(ctrl, tau_ctrl, ctrl_y[0], ctrl_y[1])
ctrl_tp = np.concatenate(([0.0], ctrl_tp))
ctrl_ap = np.concatenate(([zc_a0], ctrl_ap))
ctrl_lam = np.log(ctrl_ap[:-1] / ctrl_ap[1:]) / np.diff(ctrl_tp)
g2_zero_offset = float(np.asarray(g_eff_squared(np.array([0.0]), 0.5)).reshape(()))
offset_control = {
    "coil_offset": 0.5,
    "zeta0": zc0,
    "zeta_em": ZETA_EM,
    "initial_amplitude": zc_a0,
    "g_eff_squared_at_zero_amplitude": g2_zero_offset,
    "predicted_floor_rate": zc0 + ZETA_EM * g2_zero_offset,
    "measured_rate_at_smallest_amplitude": float(ctrl_lam[-1]),
    "measured_amplitude_at_that_rate": float(ctrl_ap[-1]),
    "max_relative_energy_residual": float(ctrl_resid.max()),
    "note": "centred coil would give a floor rate equal to zeta0 alone",
}
summary["offset_control"] = offset_control

# ---------------------------------------------------------------------------
# assertions (task acceptance thresholds)
# ---------------------------------------------------------------------------

worst_energy = max(c["max_relative_energy_residual"] for c in cases)
assert worst_energy < 1e-9, worst_energy

small_amp_limit = 0.05
small_cases = [c for c in cases if c["initial_amplitude"] <= small_amp_limit]
assert len(small_cases) >= 6, len(small_cases)
worst_full_avg = max(c["full_vs_cycle_averaged_max_relative_error"] for c in small_cases)
worst_avg_ana = max(c["cycle_averaged_vs_analytic_max_relative_error"] for c in small_cases)

crossing_cases = [c for c in cases if c["crossover_exists"]]
assert len(crossing_cases) >= 4, len(crossing_cases)
worst_a_star = max(c["A_star_relative_deviation"] for c in crossing_cases
                   if c["A_star_relative_deviation"] is not None)
worst_tau_star = max(c["tau_star_relative_deviation"] for c in crossing_cases
                     if c["tau_star_relative_deviation"] is not None)

summary["thresholds"] = {
    "worst_relative_energy_residual": worst_energy,
    "energy_threshold": 1e-9,
    "small_amplitude_cases": len(small_cases),
    "small_amplitude_definition": f"A0 <= {small_amp_limit:g}",
    "full_vs_cycle_averaged_worst_relative_error": worst_full_avg,
    "full_vs_cycle_averaged_threshold": 0.01,
    "cycle_averaged_vs_analytic_worst_relative_error": worst_avg_ana,
    "cycle_averaged_vs_analytic_threshold": 0.01,
    "crossing_cases": len(crossing_cases),
    "A_star_worst_relative_deviation": worst_a_star,
    "tau_star_worst_relative_deviation": worst_tau_star,
    "A_star_tau_star_target": 0.05,
}
assert worst_full_avg < 0.01, worst_full_avg
assert worst_avg_ana < 0.01, worst_avg_ana
assert worst_a_star < 0.05, worst_a_star
assert worst_tau_star < 0.05, worst_tau_star

# the counterexamples the task explicitly asks for
no_cross = [c for c in cases if not c["crossover_exists"]]
assert len(no_cross) >= 1, "task requires at least one A0 < A_* counterexample"
for c in no_cross:
    assert c["initial_amplitude"] < c["A_star_formula"]
    assert crossover_time(ZETA_EM, c["zeta0"], c["initial_amplitude"]) is None

# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------

colors = {0.03: "C0", 0.05: "C2", 0.1: "C3"}
fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.9))
for ax, zeta0 in zip(axes, ZETA0_VALUES):
    a_star = crossover_amplitude(ZETA_EM, zeta0)
    for c in [c for c in cases if c["zeta0"] == zeta0]:
        col = colors[c["initial_amplitude"]]
        # full peaks as hollow markers, the two approximations as thin lines
        ax.plot(c["_tau_peaks"][::3], c["_a_peaks"][::3], "o", ms=3.4, mfc="none",
                mec=col, mew=0.9, alpha=0.85)
        style = "-" if c["crossover_exists"] else "--"
        ax.plot(c["_tau_peaks"], c["_env_avg"], linestyle=style, lw=1.3, color=col,
                label=rf"$A_0={c['initial_amplitude']:g}$")
        ax.plot(c["_tau_peaks"], c["_env_ana"], ":", lw=2.0, color="k", alpha=0.55)
        if c["crossover_exists"]:
            ax.axvline(c["tau_star_formula"], color=col, ls="--", lw=1.0, alpha=0.55)
    ax.axhline(a_star, color="k", ls="-.", lw=1.2)
    ax.annotate(rf"$A_*={a_star:.4f}$", xy=(0.5, a_star), xytext=(0.5, a_star * 1.35),
                fontsize=8.5)
    ax.set_xscale("symlog", linthresh=100.0)
    ax.set_yscale("log")
    ax.set_xlabel(r"$\tau=\omega_0 t$")
    ax.set_ylabel(r"envelope $A/a$")
    ax.set_title(rf"$\zeta_0={zeta0:g}$", fontsize=10)
    if zeta0 == ZETA0_VALUES[0]:
        ax.legend(fontsize=7.5, loc="lower left", title=r"cycle-averaged", title_fontsize=7)
fig.suptitle(
    r"Markers: full nonlinear peaks   Lines: cycle-averaged   "
    r"Dotted (black): analytic   Dashed vertical: $\tau_*$   Chain: $A_*$",
    fontsize=9, y=0.055)
fig.tight_layout(rect=(0, 0.085, 1, 1))
fig.savefig(OUT / "08_背景阻尼交叉.png")
plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.6))

ax = axes[0, 0]
markers = {1e-4: "o", 3e-4: "s", 1e-3: "^"}
for c in cases:
    ax.loglog(c["_a_mid"], c["_lam"], lw=0.9,
              color=colors[c["initial_amplitude"]],
              marker=markers[c["zeta0"]], ms=2.2, markevery=40,
              ls="-" if c["crossover_exists"] else "--", alpha=0.85)
for zeta0, ls in zip(ZETA0_VALUES, [":", "-.", "--"]):
    ax.axhline(zeta0, color="0.25", lw=0.9, ls=ls)
    ax.annotate(rf"$\zeta_0={zeta0:g}$", xy=(3.5e-3, zeta0 * 1.12), fontsize=7, color="0.25")
ax.set_xscale("log")
ax.set_xlabel(r"$A/a$")
ax.set_ylabel(r"local decay rate $-\mathrm{d}\ln A/\mathrm{d}\tau$")
ax.set_title(r"Measured local rate vs amplitude", fontsize=9.5)
ax.set_xlim(3e-3, 0.2)
ax.text(0.40, 0.10,
        "solid: crossover exists ($A_0>A_*$)\ndashed: no crossover ($A_0\\leq A_*$)",
        transform=ax.transAxes, fontsize=7)

ax = axes[0, 1]
aa = [c["A_star_numeric"] for c in crossing_cases if c["A_star_numeric"]]
af = [c["A_star_formula"] for c in crossing_cases if c["A_star_numeric"]]
ax.loglog(af, aa, "o", ms=7, color="C0")
lim = [min(af + aa) * 0.8, max(af + aa) * 1.25]
ax.loglog(lim, lim, "k--", lw=1.0, label=r"$y=x$")
for x, yv, c in zip(af, aa, [c for c in crossing_cases if c["A_star_numeric"]]):
    ax.annotate(rf"$\zeta_0={c['zeta0']:g}$", (x, yv), fontsize=7,
                xytext=(4, -9), textcoords="offset points")
ax.set_xlabel(r"$A_*$ formula $=\frac{4}{3}\sqrt{\zeta_0/\zeta_e}$")
ax.set_ylabel(r"$A_*$ from measured rate $=2\zeta_0$")
ax.set_title(r"$A_*$: formula vs numerical identification", fontsize=9.5)
ax.legend(fontsize=8)

ax = axes[1, 0]
tf = [c["tau_star_formula"] for c in crossing_cases if c["tau_star_numeric"]]
tn = [c["tau_star_numeric"] for c in crossing_cases if c["tau_star_numeric"]]
ax.loglog(tf, tn, "s", ms=7, color="C3")
lim = [min(tf + tn) * 0.8, max(tf + tn) * 1.3]
ax.loglog(lim, lim, "k--", lw=1.0, label=r"$y=x$")
for x, yv, c in zip(tf, tn, [c for c in crossing_cases if c["tau_star_numeric"]]):
    ax.annotate(rf"${c['zeta0']:g},\,{c['initial_amplitude']:g}$", (x, yv), fontsize=6.5,
                xytext=(5, -10), textcoords="offset points")
ax.set_xlabel(r"$\tau_*$ formula")
ax.set_ylabel(r"$\tau_*$ from measured envelope")
ax.set_title(r"$\tau_*$: formula vs numerical", fontsize=9.5)
ax.legend(fontsize=8, loc="upper left")
ax.set_xticks([2e2, 5e2, 1e3, 2e3, 3e3])
ax.set_xticklabels(["200", "500", "1000", "2000", "3000"])
ax.set_xlim(1.5e2, 4.2e3)
ax.minorticks_off()

ax = axes[1, 1]
demo = next(c for c in cases if c["zeta0"] == 1e-3 and abs(c["initial_amplitude"] - 0.05) < 1e-12)
ax.plot(demo["_tau_peaks"], demo["_a_peaks"], "o", ms=3.2, mfc="none", mec="C1",
        mew=0.9, label="full peaks")
ax.plot(demo["_tau_peaks"], demo["_env_avg"], "-", lw=1.6, color="C1", label="cycle-averaged")
ax.plot(demo["_tau_peaks"], demo["_env_ana"], ":", lw=2.0, color="k", alpha=0.6, label="analytic")
ax.axhline(demo["A_star_formula"], color="C3", ls="-.", lw=1.2)
# A* label sits inside the axes on the right, just below its own line, so it never
# collides with the panel title (the line itself is close to the upper y limit).
ax.annotate(rf"$A_*={demo['A_star_formula']:.4f}$",
            xy=(0.98, 0.80), xycoords="axes fraction",
            fontsize=8, color="C3", ha="right", va="bottom")
ax.annotate(rf"$A_0={demo['initial_amplitude']:g}<A_*$: never crosses",
            xy=(0.03, 0.93), xycoords="axes fraction", fontsize=8, va="top")
ax.set_xscale("symlog", linthresh=100.0)
ax.set_yscale("log")
ax.set_ylim(top=demo["A_star_formula"] * 1.9)
ax.set_xlabel(r"$\tau$")
ax.set_ylabel(r"$A/a$")
ax.set_title(r"Counterexample: $\zeta_0=10^{-3}$, $A_0=0.05$", fontsize=9.5)
ax.legend(fontsize=7.5, loc="lower left")
fig.tight_layout()
fig.savefig(OUT / "09_交叉时间.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# data products
# ---------------------------------------------------------------------------

with (OUT / "背景阻尼交叉.csv").open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow(["case_id", "zeta0", "zeta_em", "A0", "tau_peak",
                     "A_full_peak", "A_cycle_averaged", "A_analytic"])
    for c in cases:
        for tp, ap, av, an in zip(c["_tau_peaks"], c["_a_peaks"], c["_env_avg"], c["_env_ana"]):
            writer.writerow([c["case_id"], f"{c['zeta0']:g}", f"{c['zeta_em']:g}",
                             f"{c['initial_amplitude']:g}", repr(float(tp)),
                             repr(float(ap)), repr(float(av)), repr(float(an))])

summary["cases"] = [{k: v for k, v in c.items() if not k.startswith("_")} for c in cases]
summary["files"] = [
    "数值结果/08_背景阻尼交叉.png",
    "数值结果/09_交叉时间.png",
    "数值结果/背景阻尼交叉.csv",
    "数值结果/背景阻尼交叉摘要.json",
]
summary["reproduction"] = {
    "python": "3.13.18 (MSC v.1944 64-bit)",
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "matplotlib": matplotlib.__version__,
    "integrator": "DOP853, rtol=1e-10, atol=1e-13, max_step=0.2",
    "deterministic": "no random sampling anywhere in this script",
}

with (OUT / "背景阻尼交叉摘要.json").open("w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

print(json.dumps({
    "closed_form_check": summary["closed_form_check"],
    "small_amplitude_leading_term": summary["small_amplitude_leading_term"],
    "thresholds": summary["thresholds"],
    "offset_control": summary["offset_control"],
    "cases": summary["cases"],
}, ensure_ascii=False, indent=2))
