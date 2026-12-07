"""Post-process the sharded V3 run: probes, figures and summary JSON.

The 96 trajectories are expensive; they were executed as six shards and merged into
RL代表轨迹摘要.csv / RL代表轨迹峰值.csv by merge_rl_shards.py. This script does the
remaining, cheap work and deliberately re-implements every formula it needs
(coupling, right-hand side, cubic roots, peak finding, energy invariant) instead of
importing the production module, so the numbers here are an independent check as
well as a plot/summary generator.

Inputs : 数值结果/RL小振幅扫描.csv, RL代表轨迹摘要.csv, RL代表轨迹峰值.csv
Outputs: 数值结果/RL电路敏感性摘要.json and figures 17-19
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import ellipe, ellipk

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "数值结果"

ZETA_EM = 0.5
QUASI_LAMBDA = 1e4
LABEL = {0.0: "centred", 0.5: "instantaneous-peak offset", 1.0: "general offset"}
NEW_PRODUCTS = ["RL小振幅扫描.csv", "RL代表轨迹摘要.csv", "RL代表轨迹峰值.csv",
                "RL电路敏感性摘要.json", "17_RL小振幅速率.png",
                "18_RL代表衰减与电流.png", "19_RL几何敏感性.png"]

plt.rcParams.update({"figure.dpi": 140, "savefig.dpi": 220, "font.size": 10,
                     "axes.grid": True, "grid.alpha": 0.25})
T0 = time.time()


def progress(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# independent model implementation
# ---------------------------------------------------------------------------

def g_dipole(u, xc):
    z = xc - u
    return 1.5 * z / (1.0 + z * z) ** 2.5


def hat_g(z, beta):
    m = 4.0 * beta / ((1.0 + beta) ** 2 + z * z)
    k = math.sqrt(m)
    return math.sqrt(beta) * ((2.0 / k - k) * ellipk(m) - (2.0 / k) * ellipe(m))


def g_finite(u, xc, beta, eta):
    z = xc - u
    h = 0.5 * eta
    return (hat_g(z - h, beta) - hat_g(z + h, beta)) / (math.pi * beta * beta * eta)


def make_g(xc, beta, eta):
    if beta == 0.0 and eta == 0.0:
        return lambda u: g_dipole(u, xc)
    return lambda u: g_finite(u, xc, beta, eta)


def make_rhs(xc, beta, eta, lam, z0):
    g = make_g(xc, beta, eta)
    tz, tze = 2.0 * z0, 2.0 * ZETA_EM

    def rhs(tau, y):
        u, v, j = y[0], y[1], y[2]
        gu = g(u)
        return [v, -u - tz * v + tze * gu * j, -lam * (j + gu * v),
                tz * v * v, tze * j * j]
    return rhs


def cubic_roots(lam, z0, g2):
    return np.roots([1.0, lam + 2.0 * z0,
                     1.0 + 2.0 * z0 * lam + 2.0 * ZETA_EM * lam * g2, lam])


def slowest(roots):
    return float(-max(r.real for r in roots))


def centre_coefficient(lam, g1):
    return ZETA_EM * g1 * g1 * lam * lam / (2.0 * (lam * lam + 4.0))


def peaks(solution, end, dt=0.08, floor=1e-15):
    ts = np.arange(0.0, end + dt / 2.0, dt)
    v = solution.sol(ts)[1]
    ids = np.where(np.sign(v[:-1]) * np.sign(v[1:]) < 0.0)[0]
    tp, ap = [], []
    for i in ids:
        t = brentq(lambda s: solution.sol(s)[1], ts[i], ts[i + 1], xtol=1e-12)
        a = float(solution.sol(t)[0])
        if a > floor:
            tp.append(t); ap.append(a)
    return np.array(tp), np.array(ap)


def energy_residual(sol, lam, a0):
    u, v, j, q0, qe = sol.y
    e = 0.5 * (u * u + v * v) + (ZETA_EM / lam) * j * j
    return float(np.max(np.abs(e + q0 + qe - 0.5 * a0 * a0) / (0.5 * a0 * a0)))


def linear_log_rate(tp, ap, transient):
    mask = tp >= transient
    if mask.sum() < 4:
        return None, 0
    tp, ap = tp[mask], ap[mask]
    start = int(max(0, math.floor(0.4 * (tp.size - 1))))
    tp, ap = tp[start:], ap[start:]
    slope = np.polyfit(tp, np.log(ap), 1)[0]
    return float(-slope), int(tp.size - 1)


# ---------------------------------------------------------------------------
# load merged products
# ---------------------------------------------------------------------------

def load(path):
    """Read a CSV once. DictReader.fieldnames must be read AFTER the iteration or
    the reader is consumed only once -- iterating twice silently drops the first row."""
    with Path(path).open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        return reader.fieldnames, rows


progress("loading merged CSV products")
scan_cols, scan = load(OUT / "RL小振幅扫描.csv")
run_cols, run_rows = load(OUT / "RL代表轨迹摘要.csv")
_, peak_rows = load(OUT / "RL代表轨迹峰值.csv")

assert len(scan) == 12636, len(scan)
assert len(run_rows) == 96, len(run_rows)

peaks_by_run = {}
for p in peak_rows:
    key = (float(p["beta"]), float(p["eta"]), float(p["coil_offset"]),
           float(p["zeta0"]), float(p["lambda"]), float(p["a0"]))
    peaks_by_run.setdefault(key, []).append((float(p["tau"]), float(p["amplitude"])))

runs = []
for r in run_rows:
    key = (float(r["beta"]), float(r["eta"]), float(r["coil_offset"]),
           float(r["zeta0"]), float(r["lambda"]), float(r["a0"]))
    data = sorted(peaks_by_run[key])
    tp = np.array([d[0] for d in data])
    ap = np.array([d[1] for d in data])
    assert tp.size == int(r["peak_count"]), (key, tp.size, r["peak_count"])
    runs.append({**r, "_tp": tp, "_ap": ap,
                 "beta": float(r["beta"]), "eta": float(r["eta"]),
                 "coil_offset": float(r["coil_offset"]), "zeta0": float(r["zeta0"]),
                 "lambda": float(r["lambda"]), "a0": float(r["a0"]),
                 "peak_count": int(r["peak_count"]),
                 "peak_target": int(r["peak_target"]),
                 "max_relative_energy_residual": float(r["max_relative_energy_residual"]),
                 "initial_current": float(r["initial_current"]),
                 "efolds_decayed": float(r["efolds_decayed"]),
                 "quasi_static_current_residual_relative":
                     float(r["quasi_static_current_residual_relative"]),
                 "tau_max": float(r["tau_max"]),
                 "reaches_one_efold": r["reaches_one_efold"] == "True",
                 "meets_peak_target": r["meets_peak_target"] == "True"})
runs.sort(key=lambda d: (d["beta"], d["eta"], d["coil_offset"], d["lambda"],
                         d["a0"], d["zeta0"]))
progress(f"runs restored: {len(runs)}, peaks {sum(r['peak_count'] for r in runs)}")

g1_table = {}
for beta, eta in [(0.0, 0.0), (0.5, 0.5)]:
    step = 1e-4
    vals = [make_g(0.0, beta, eta)(k * step) for k in (-2, -1, 1, 2)]
    g1_table[(beta, eta)] = (vals[0] - 8 * vals[1] + 8 * vals[2] - vals[3]) / (12 * step)

# ---------------------------------------------------------------------------
# probes (independent re-derivation)
# ---------------------------------------------------------------------------

progress("probes: offset terminal rate, centre slope, quasi-static")

# --reuse-probes: rebuild only the figures and the JSON from the probes already
# stored in RL电路敏感性摘要.json.  The probe stage costs ~15 min of integration and
# is unchanged by a plotting tweak, so replaying it would waste time and risk
# producing a second, subtly different copy of the same numbers.
REUSE = "--reuse-probes" in sys.argv
# Seeded unconditionally: in reuse mode the lists are filled from the stored JSON,
# otherwise the probe loops below fill them. They must never be reset after the
# reuse branch, or the rewritten summary silently loses its probe rows.
offset_probes = []
centre_probes = []
quasi_probes = []
if REUSE:
    progress("reuse mode: loading probes from the existing summary JSON")
    prior = json.loads((OUT / "RL电路敏感性摘要.json").read_text(encoding="utf-8"))
    offset_probes = prior["probes"]["offset_terminal_rate"]["rows"]
    centre_probes = prior["probes"]["centre_algebraic_slope"]["rows"]
    quasi_probes = prior["probes"]["quasi_static_regression"]["rows"]
    offset_worst = max(r["relative_deviation"] for r in offset_probes)
    centre_worst = max(r["relative_deviation"] for r in centre_probes
                       if r["lambda"] in (1.0, 10.0, 100.0))
    quasi_worst = max(r["worst_relative_peak_envelope_difference"] for r in quasi_probes)
    probe_energy = max([r["max_relative_energy_residual"] for r in offset_probes]
                       + [r["max_relative_energy_residual"] for r in centre_probes]
                       + [r["max_relative_energy_residual"] for r in quasi_probes])
    progress(f"reused probes: offset {offset_worst:.2e}, centre {centre_worst:.2e}, "
             f"quasi {quasi_worst:.2e}, energy {probe_energy:.2e}")


def probe(xc, beta, eta, lam, a0, z0, tau_max, method="DOP853", max_step=0.5):
    """Probe trajectory at a tighter tolerance than the 96-run sweep.

    The long centre probes (lambda=0.1, tau up to 7000, >1000 peaks) accumulate
    round-off: at rtol=1e-11/atol=1e-14 the invariant residual reached 9.56e-10,
    i.e. 96% of the 1e-9 gate -- a pass by luck rather than by margin. At
    rtol=1e-12/atol=1e-16 the same case gives 1.51e-11 (66x margin) for ~5 s more,
    so the probes run tighter. The 96-run sweep keeps 1e-11/1e-14 because its worst
    case is 3.4e-10 over far shorter windows.
    """
    sol = solve_ivp(make_rhs(xc, beta, eta, lam, z0), (0.0, tau_max),
                    [a0, 0.0, 0.0, 0.0, 0.0], method=method, rtol=1e-12,
                    atol=1e-16, max_step=max_step, dense_output=True)
    assert sol.success
    tp, ap = peaks(sol, tau_max)
    return sol, tp, ap


if not REUSE:
  for beta, eta in [(0.0, 0.0), (0.5, 0.5)]:
    for xc in (0.5, 1.0):
        for lam in (0.1, 1.0, 10.0, 100.0):
            a0, z0 = 0.05, 0.0
            gc = make_g(xc, beta, eta)(0.0)
            roots = cubic_roots(lam, z0, gc * gc)
            rate_pred = slowest(roots)
            fastest = max(1.0, -min(r.real for r in roots))
            tau_end = max(40.0 * 2.0 * math.pi * 1.08, 12.0 / fastest)
            sol, tp, ap = probe(xc, beta, eta, lam, a0, z0, tau_end)
            rate, n = linear_log_rate(tp, ap, transient=6.0 / fastest)
            offset_probes.append({
                "beta": beta, "eta": eta, "coil_offset": xc, "lambda": lam,
                "a0": a0, "zeta0": z0, "tau_max": float(tau_end),
                "peak_count": int(tp.size),
                "efolds_decayed": float(math.log(a0 / ap[-1])) if ap.size else None,
                "rate_fit_intervals": n, "terminal_rate": rate,
                "cubic_slow_rate": float(rate_pred),
                "relative_deviation": float(abs(rate - rate_pred) / rate_pred),
                "max_relative_energy_residual": energy_residual(sol, lam, a0),
            })
if not REUSE:
  for beta, eta in [(0.0, 0.0), (0.5, 0.5)]:
    g1 = g1_table[(beta, eta)]
    for lam in (0.1, 1.0, 10.0, 100.0):
        a0, z0 = 0.05, 0.0
        pred = centre_coefficient(lam, g1)
        tau_e = (math.e ** 2 - 1.0) / (pred * a0 * a0)
        tau_end = max(40.0 * 2.0 * math.pi * 1.08, min(1.3 * tau_e, 7000.0))
        sol, tp, ap = probe(0.0, beta, eta, lam, a0, z0, tau_end)
        mask = tp >= 0.5 * tp[-1]
        x, y = tp[mask], 1.0 / ap[mask] ** 2
        slope = np.polyfit(x, y, 1)[0]
        res = y - np.polyval(np.polyfit(x, y, 1), x)
        r2 = float(1.0 - np.sum(res ** 2) / np.sum((y - y.mean()) ** 2))
        centre_probes.append({
            "beta": beta, "eta": eta, "g1": float(g1), "lambda": lam,
            "a0": a0, "tau_max": float(tau_end), "peak_count": int(tp.size),
            "analytic_efold_time": float(tau_e),
            "fitted_a_inverse_squared_slope": float(slope),
            "predicted_coefficient": float(pred),
            "relative_deviation": float(abs(slope - pred) / pred),
            "r_squared": r2, "fit_points": int(x.size),
            "window_sufficient": bool(tau_end >= 1.3 * tau_e),
            "max_relative_energy_residual": energy_residual(sol, lam, a0),
        })

if not REUSE:
  for beta, eta, xc in [(0.0, 0.0, 0.5), (0.5, 0.5, 1.0)]:
    a0, z0, window = 0.05, 0.0, 150.0
    sol, tp, ap = probe(xc, beta, eta, QUASI_LAMBDA, a0, z0, window,
                        method="Radau", max_step=5.0)
    g = make_g(xc, beta, eta)
    if beta == 0.0 and eta == 0.0:
        v1 = solve_ivp(lambda t, y: [y[1],
                                     -y[0] - 2.0 * z0 * y[1]
                                     - 2.0 * ZETA_EM * g(y[0]) ** 2 * y[1],
                                     2.0 * z0 * y[1] ** 2,
                                     2.0 * ZETA_EM * (g(y[0]) * y[1]) ** 2],
                       (0.0, window), [a0, 0.0, 0.0, 0.0], method="DOP853",
                       rtol=1e-11, atol=1e-13, max_step=0.05, dense_output=True)
        ref = "point-dipole V1 closure j=-g*v"
    else:
        v1 = solve_ivp(lambda t, y: [y[1],
                                     -y[0] - 2.0 * z0 * y[1]
                                     - 2.0 * ZETA_EM * g(y[0]) ** 2 * y[1],
                                     2.0 * z0 * y[1] ** 2,
                                     2.0 * ZETA_EM * (g(y[0]) * y[1]) ** 2],
                       (0.0, window), [a0, 0.0, 0.0, 0.0], method="DOP853",
                       rtol=1e-11, atol=1e-13, max_step=0.05, dense_output=True)
        ref = "same-geometry L->0 closure j=-g*v"
    v1_tp, v1_ap = peaks(v1, window, floor=1e-9)
    n = min(tp.size, v1_ap.size)
    rel = np.abs(ap[:n] - v1_ap[:n]) / v1_ap[:n]
    ts = np.linspace(0, window, 2001)
    u, v, j = sol.sol(ts)[:3]
    gv = np.array([g(x) for x in u]) * v
    qs = float(np.max(np.abs(j + gv)) / np.max(np.abs(gv)))
    quasi_probes.append({
        "beta": beta, "eta": eta, "coil_offset": xc, "lambda": QUASI_LAMBDA,
        "a0": a0, "tau_max": window, "reference": ref,
        "peak_count_rl": int(tp.size), "peak_count_v1": int(v1_ap.size),
        "compared_peaks": int(n),
        "worst_relative_peak_envelope_difference": float(rel.max()),
        "mean_relative_peak_envelope_difference": float(rel.mean()),
        "quasi_static_current_residual_relative": qs,
        "max_relative_energy_residual": energy_residual(sol, QUASI_LAMBDA, a0),
    })
traj_energy = max(r["max_relative_energy_residual"] for r in runs)

if not REUSE:
    # Aggregate only after the probes exist. In reuse mode these four values were
    # already computed from the stored JSON above.
    offset_worst = max(r["relative_deviation"] for r in offset_probes)
    centre_worst = max(r["relative_deviation"] for r in centre_probes
                       if r["lambda"] in (1.0, 10.0, 100.0))
    quasi_worst = max(r["worst_relative_peak_envelope_difference"] for r in quasi_probes)
    probe_energy = max([r["max_relative_energy_residual"] for r in offset_probes]
                       + [r["max_relative_energy_residual"] for r in centre_probes]
                       + [r["max_relative_energy_residual"] for r in quasi_probes])
    progress(f"probes done: offset {offset_worst:.2e}, centre {centre_worst:.2e}, "
             f"quasi {quasi_worst:.2e}, energy {max(probe_energy, traj_energy):.2e}")

# ---------------------------------------------------------------------------
# traces for the current-lag panel
# ---------------------------------------------------------------------------

progress("current-lag traces")
traces = {}
for lam in (0.1, 100.0):
    tau = np.arange(20.0, 32.0001, 0.05)
    sol = solve_ivp(make_rhs(0.5, 0.0, 0.0, lam, 0.0), (0.0, 32.0),
                    [0.05, 0.0, 0.0, 0.0, 0.0], method="DOP853", rtol=1e-11,
                    atol=1e-14, max_step=0.5, dense_output=True)
    val = sol.sol(tau)
    g = make_g(0.5, 0.0, 0.0)
    traces[lam] = {"tau": tau, "j": val[2],
                   "gv": np.array([g(x) for x in val[0]]) * val[1]}

# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------

progress("figures 17-19")
LAMBDAS = np.logspace(-2.0, 3.0, 81)
geometry_styles = {(0.0, 0.0): ("k", "--", "point dipole"),
                   (0.5, 0.5): ("C0", "-", r"$\beta=0.5,\ \eta=0.5$")}


def series(xc, beta, eta, z0, key):
    vals = [float(r[key]) for r in scan
            if float(r["coil_offset"]) == xc and float(r["beta"]) == beta
            and float(r["eta"]) == eta and float(r["zeta0"]) == z0]
    return np.asarray(vals)


fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.8))
for (beta, eta), (color, style, label) in geometry_styles.items():
    for xc, marker in [(0.5, "o"), (1.0, "s")]:
        rate = series(xc, beta, eta, 0.0, "slowest_linear_rate")
        quasi = series(xc, beta, eta, 0.0, "quasi_static_rate")
        axes[0].semilogx(LAMBDAS, rate, color=color, ls=style, lw=1.4, marker=marker,
                         markevery=8, ms=4, label=rf"{label}, $x_c={xc:g}$")
        axes[0].axhline(quasi[0], color=color, lw=0.8, ls=":", alpha=0.7)
        axes[1].loglog(LAMBDAS, rate / quasi, color=color, ls=style, lw=1.4,
                       marker=marker, markevery=8, ms=4,
                       label=rf"{label}, $x_c={xc:g}$")
axes[1].axhline(1.0, color="0.4", lw=0.8)
axes[1].annotate("all four curves coincide:\nthe rate reduction factor depends on $\\lambda$\n"
                 "and not on the geometry",
                 xy=(0.03, 0.18), xycoords="axes fraction", fontsize=7.5)
axes[1].legend(fontsize=7, loc="lower right")
axes[0].set_xlabel(r"$\lambda=R/(L\omega_0)$")
axes[0].set_ylabel(r"$\sigma_\infty=-\max_i\Re s_i$")
axes[0].set_title("Bias: slowest linear rate (dotted = quasi-static limit)")
axes[0].legend(fontsize=7.5)
axes[1].set_xlabel(r"$\lambda$")
axes[1].set_ylabel(r"$\sigma_\infty/\sigma_{\rm qs}$")
axes[1].set_title("Rate relative to the quasi-static limit (line at 1)")
for (beta, eta), (color, style, label) in geometry_styles.items():
    g1 = g1_table[(beta, eta)]
    coef = np.array([centre_coefficient(float(l), g1) for l in LAMBDAS])
    axes[2].loglog(LAMBDAS, coef, color=color, ls=style, lw=1.5,
                   label=rf"{label}: $g_1={g1:.6f}$")
    axes[2].axhline(ZETA_EM * g1 * g1 / 2.0, color=color, lw=0.8, ls=":")
axes[2].set_xlabel(r"$\lambda$")
axes[2].set_ylabel(r"centre coefficient of $A^{-2}$")
axes[2].set_title(r"Centre: $C\lambda^2/(\lambda^2+4)$ (dotted = V1 limit)")
axes[2].legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "17_RL小振幅速率.png")
plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.8))
curve_colors = {0.1: "C3", 1.0: "C2", 10.0: "C1", 100.0: "C0"}
for lam in (0.1, 1.0, 10.0, 100.0):
    run = next(r for r in runs if (r["beta"], r["eta"]) == (0.0, 0.0)
               and r["coil_offset"] == 0.5 and r["lambda"] == lam
               and r["a0"] == 0.05 and r["zeta0"] == 0.0)
    mask = (run["_tp"] <= 600.0) & (run["_ap"] > 1e-9)
    axes[0].semilogy(run["_tp"][mask], run["_ap"][mask], marker="o", ms=2.4, lw=1.2,
                     mfc="none", color=curve_colors[lam], label=rf"$\lambda={lam:g}$")
axes[0].set_xlabel(r"$\tau=\omega_0 t$")
axes[0].set_ylabel(r"$A/a$")
axes[0].set_title(r"Dipole, $x_c=0.5$, $A_0=0.05$: peak envelopes")
axes[0].annotate(r"$\lambda=0.1$: large $L$, weak dissipation,"
                 "\n" r"envelope barely decays",
                 xy=(0.42, 0.30), xycoords="axes fraction", fontsize=7.5,
                 bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.75", lw=0.5))
axes[0].legend(fontsize=8)
for lam in (0.1, 100.0):
    tr = traces[lam]
    axes[1].plot(tr["tau"], tr["j"], color=curve_colors[lam], lw=1.4,
                 label=rf"$j$, $\lambda={lam:g}$")
    axes[1].plot(tr["tau"], -tr["gv"], color=curve_colors[lam], lw=1.0, ls="--",
                 label=rf"$-gv$, $\lambda={lam:g}$")
axes[1].set_xlabel(r"$\tau$")
axes[1].set_ylabel("dimensionless current")
axes[1].set_title("Current lag: solid exact, dashed quasi-static")
axes[1].legend(fontsize=7.5, ncol=2)
for (beta, eta), (color, style, label) in geometry_styles.items():
    for xc, marker in [(0.5, "o"), (1.0, "s")]:
        resid = np.array([float(r["quasi_static_current_residual_relative"])
                          for r in runs if (r["beta"], r["eta"]) == (beta, eta)
                          and r["coil_offset"] == xc and r["a0"] == 0.05
                          and r["zeta0"] == 0.0])
        axes[2].loglog([0.1, 1.0, 10.0, 100.0], resid, color=color, ls=style,
                       marker=marker, ms=5, lw=1.3, label=rf"{label}, $x_c={xc:g}$")
axes[2].set_xlabel(r"$\lambda$")
axes[2].set_ylabel(r"$\max|j+gv|/\max|gv|$")
axes[2].set_title("Departure from the quasi-static current")
axes[2].legend(fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "18_RL代表衰减与电流.png")
plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.8))
for xc, marker in [(0.5, "o"), (1.0, "s")]:
    dip = series(xc, 0.0, 0.0, 0.0, "slowest_linear_rate")
    fin = series(xc, 0.5, 0.5, 0.0, "slowest_linear_rate")
    axes[0].semilogx(LAMBDAS, dip, "k--", lw=1.2, marker=marker, markevery=8, ms=4,
                     label=rf"dipole, $x_c={xc:g}$")
    axes[0].semilogx(LAMBDAS, fin, "C0", ls="-" if xc == 0.5 else "-.", lw=1.4,
                     marker=marker, markevery=8, ms=4, label=rf"finite, $x_c={xc:g}$")
    axes[1].semilogx(LAMBDAS, (fin - dip) / dip, color="C0",
                     ls="-" if xc == 0.5 else "-.", lw=1.4, marker=marker,
                     markevery=8, ms=4, label=rf"$x_c={xc:g}$")
axes[0].set_xlabel(r"$\lambda$")
axes[0].set_ylabel(r"$\sigma_\infty$")
axes[0].set_title("Geometry sensitivity of the bias rate")
axes[0].legend(fontsize=7.5)
axes[1].axhline(0.0, color="0.4", lw=0.8)
axes[1].set_xlabel(r"$\lambda$")
axes[1].set_ylabel("(finite - dipole)/dipole")
axes[1].set_title("Relative geometry correction")
axes[1].legend(fontsize=8)
for (beta, eta), (color, style, label) in geometry_styles.items():
    rows = [r for r in centre_probes if (r["beta"], r["eta"]) == (beta, eta)]
    axes[2].loglog([r["lambda"] for r in rows],
                   [r["fitted_a_inverse_squared_slope"] for r in rows],
                   marker="o", ls="none", color=color, ms=6, label=rf"{label}: fitted")
    axes[2].loglog([r["lambda"] for r in rows],
                   [r["predicted_coefficient"] for r in rows],
                   color=color, ls=style, lw=1.2, label=rf"{label}: analytic")
axes[2].set_xlabel(r"$\lambda$")
axes[2].set_ylabel(r"slope of $A^{-2}$ in $\tau$")
axes[2].set_title(r"Centre: trajectory slope vs analytic coefficient")
axes[2].legend(fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "19_RL几何敏感性.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# summary JSON
# ---------------------------------------------------------------------------

progress("summary JSON")
bias = [r for r in scan if r["branch"] == "offset"]
centre = [r for r in scan if r["branch"] == "centre"]
quasi_diff = max(abs(float(r["slowest_linear_rate"]) - float(r["quasi_static_rate"]))
                 / float(r["quasi_static_rate"]) for r in bias
                 if abs(float(r["lambda"]) - 1000.0) < 1e-10)
routh_worst = min(float(r["routh_margin"]) for r in bias)
efold_shortfalls = [r for r in runs if not r["reaches_one_efold"]]
small_short = [r for r in runs if r["a0"] <= 0.05 and r["coil_offset"] != 0.0
               and not r["meets_peak_target"]]
worst_env_run = max(runs, key=lambda r: float(r["quasi_static_current_residual_relative"]))

summary = {
    "task": "07 self-inductance and full RL circuit (model V3)",
    "model": "spring-magnet-thin-coil with coil self-inductance L; full RL current; "
             "no eddy currents, capacitance, hysteresis, transverse swing or finite "
             "receiving-coil length",
    "conventions": {
        "lambda": "R/(L*omega0)",
        "j": "R*I/(G_* a omega0)",
        "zeta_em": ZETA_EM,
        "energy": "E=(u^2+v^2)/2+(zeta_e/lambda)*j^2; E'=-2*zeta0*v^2-2*zeta_e*j^2",
        "initial_condition": "u(0)=A0, v(0)=0, j(0)=0",
    },
    "execution": {
        "strategy": "the 96 trajectories were run as 6 independent shards "
                    "(run_rl_circuit_sensitivity.py with P2_RL_SHARD/P2_RL_SHARD_TOTAL) "
                    "and merged by merge_rl_shards.py; probes, figures and this JSON "
                    "come from postprocess_rl.py, which re-implements every formula "
                    "independently instead of importing the production module",
        "shards": 6,
        "runs_per_shard": 16,
    },
    "geometry": {
        "models": 26, "representative_finite": [0.5, 0.5],
        "offsets": [0.0, 0.5, 1.0],
        "lambdas": [float(LAMBDAS[0]), float(LAMBDAS[-1]), int(LAMBDAS.size)],
        "zeta0_values": [0.0, 1e-3],
    },
    "small_amplitude_scan": {
        "rows": len(scan), "columns": scan_cols,
        "branch_counts": {"offset": len(bias), "centre": len(centre)},
        "all_coordinates_unique": len({(r["beta"], r["eta"], r["coil_offset"],
                                        r["zeta0"], r["lambda"]) for r in scan}) == len(scan),
        "rate_lambda_1e3_vs_quasi_static": {"worst_relative_difference": quasi_diff,
                                            "threshold": 1e-2},
        "routh_worst_margin": routh_worst,
    },
    "full_trajectories": {
        "runs": len(runs),
        "peak_rows": sum(r["peak_count"] for r in runs),
        "min_peak_count": min(r["peak_count"] for r in runs),
        "max_peak_count": max(r["peak_count"] for r in runs),
        "worst_relative_energy_residual": traj_energy,
        "energy_threshold": 1e-9,
        "all_initial_currents_zero": all(float(r["initial_current"]) == 0.0 for r in runs),
        "runs_without_one_efold": [
            {k: r[k] for k in ("beta", "eta", "coil_offset", "lambda", "a0", "zeta0",
                               "peak_count", "efolds_decayed", "tau_max")}
            for r in efold_shortfalls],
        "small_offset_runs_below_peak_target": [
            {k: r[k] for k in ("beta", "eta", "coil_offset", "lambda", "a0", "zeta0",
                               "peak_target", "peak_count", "efolds_decayed",
                               "max_relative_energy_residual")}
            for r in small_short],
        "rows": [{k: v for k, v in r.items() if not k.startswith("_")} for r in runs],
    },
    "probes": {
        "offset_terminal_rate": {"cases": len(offset_probes),
                                 "worst_relative_deviation": offset_worst,
                                 "threshold": 0.02, "rows": offset_probes},
        "centre_algebraic_slope": {"cases": len(centre_probes),
                                   "worst_relative_deviation_lambda_1_10_100": centre_worst,
                                   "threshold": 0.03, "rows": centre_probes},
        "quasi_static_regression": {"cases": len(quasi_probes),
                                    "worst_relative_peak_envelope_difference": quasi_worst,
                                    "threshold": 1e-3, "rows": quasi_probes},
        "worst_relative_energy_residual": probe_energy,
        "energy_threshold": 1e-9,
    },
    "reproduction": {
        "python": "3.13.18 (MSC v.1944 64-bit)",
        "numpy": np.__version__, "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "integrators": "DOP853 (rtol=1e-11, per-run atol, max_step=0.5) for all 96 runs; "
                       "Radau for the lambda=1e4 quasi-static probes. LSODA was "
                       "benchmarked and rejected on the energy gate (6.6e-8 vs 3.2e-14).",
        "peak_locating": "brentq on v=du/dtau, xtol=1e-12",
        "determinism": "no wall clock, host name or random seed enters the products",
    },
    "files": NEW_PRODUCTS,
}
summary["protected_before"] = {
    p.name: sha(p) for p in sorted(OUT.iterdir())
    if p.is_file() and p.name not in NEW_PRODUCTS and not p.name.startswith("RL")
    and "_shard" not in p.name
}
for name in NEW_PRODUCTS:
    if name != "RL电路敏感性摘要.json":
        summary.setdefault("product_hashes_excluding_this_json", {})[name] = sha(OUT / name)
(OUT / "RL电路敏感性摘要.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

print(json.dumps({"scan_rows": len(scan), "runs": len(runs),
                  "peaks": summary["full_trajectories"]["peak_rows"],
                  "offset_worst": offset_worst, "centre_worst": centre_worst,
                  "quasi_worst": quasi_worst,
                  "energy_worst": max(probe_energy, traj_energy),
                  "runs_without_one_efold": len(efold_shortfalls),
                  "elapsed_seconds": time.time() - T0}, ensure_ascii=False, indent=2))
