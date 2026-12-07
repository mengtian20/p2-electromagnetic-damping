"""Independent Stage-2 numerical acceptance checks.

The producer is rerun for reproducibility, but the scientific checks below do not
import p2_core or run_background_crossover.  They use the raw CSV, a separately
written LSODA right-hand side, adaptive quad, and different crossover
interpolations (log-log for A*, log-amplitude for tau*).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.integrate import quad, solve_ivp

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "数值结果"
CODE = ROOT / "代码"
PY = Path(sys.executable)

BASELINE_FILES = [
    "01_位置相关阻尼分布.png", "02_振幅相关等效阻尼.png",
    "03_中心线圈非指数衰减.png", "03b_小振幅代数衰减验证.png",
    "04_能量一致性检验.png", "中心线圈衰减峰值.csv", "第一批数值验证摘要.json",
]
SCAN_FILES = [
    "05_位置振幅等效阻尼图.png", "06_不同位置最佳振幅.png",
    "07_代表构型衰减对照.png", "位置振幅扫描.csv", "位置振幅扫描摘要.json",
]
STAGE2_FILES = [
    "08_背景阻尼交叉.png", "09_交叉时间.png",
    "背景阻尼交叉.csv", "背景阻尼交叉摘要.json",
]
ALL_FILES = BASELINE_FILES + SCAN_FILES + STAGE2_FILES


def hashes():
    return {name: hashlib.sha256((OUT / name).read_bytes()).hexdigest() for name in ALL_FILES}


def run_producer(name):
    env = os.environ.copy()
    env["PYTHONPYCACHEPREFIX"] = str(Path(os.environ["TEMP"]) / "p2-stage2-acceptance-pycache")
    completed = subprocess.run(
        [str(PY), str(CODE / name)], cwd=CODE, env=env,
        capture_output=True, timeout=600,
    )
    return {
        "script": name,
        "exit_code": completed.returncode,
        "stdout_bytes": len(completed.stdout),
        "stderr_bytes": len(completed.stderr),
        "stderr_tail": completed.stderr.decode("utf-8", errors="replace")[-1000:],
    }


def geff_quad(amplitude, offset=0.0):
    def integrand(theta):
        z = offset - amplitude * math.cos(theta)
        g = 1.5 * z / (1.0 + z * z) ** 2.5
        return g * g * math.sin(theta) ** 2
    value, error = quad(integrand, 0.0, 2.0 * math.pi,
                        epsabs=1e-13, epsrel=2e-11, limit=500)
    return value / math.pi, error / math.pi


def analytic(zeta0, zeta_em, a0, tau):
    k = 9.0 * zeta_em / 16.0
    b = k / zeta0
    w = (a0 ** -2 + b) * math.exp(2.0 * zeta0 * tau) - b
    return 1.0 / math.sqrt(w)


def analytic_derivative_residual(zeta0, zeta_em, a0, tau):
    """Directly substitute the closed form into dA/dtau + zeta0*A + k*A^3."""
    k = 9.0 * zeta_em / 16.0
    b = k / zeta0
    c = a0 ** -2 + b
    e = math.exp(2.0 * zeta0 * tau)
    w = c * e - b
    a = w ** -0.5
    da = -zeta0 * c * e * w ** -1.5
    scale = zeta0 * a + k * a ** 3
    return abs(da + zeta0 * a + k * a ** 3) / scale


def independent_full(zeta0, zeta_em, a0, tau_max, sample_tau):
    """Independently written full nonlinear model; LSODA instead of DOP853."""
    def rhs(tau, y):
        u, v, q0, qem = y
        g2 = 2.25 * u * u / (1.0 + u * u) ** 5
        return [v, -u - 2.0 * zeta0 * v - 2.0 * zeta_em * g2 * v,
                2.0 * zeta0 * v * v, 2.0 * zeta_em * g2 * v * v]

    # LSODA at rtol=1e-10 accumulated a 2.30e-7 energy residual over the long
    # case-5 integration.  Tightening to 1e-12 reduced it to 1.21e-9 and the
    # peak discrepancy to 2.81e-10; use the converged setting for all cases.
    sol = solve_ivp(rhs, (0.0, tau_max), [a0, 0.0, 0.0, 0.0],
                    method="LSODA", rtol=1e-12, atol=1e-14,
                    max_step=0.1, dense_output=True)
    if not sol.success:
        raise RuntimeError(sol.message)
    u, v, q0, qem = sol.sol(sample_tau)
    energy = np.abs(0.5 * (u * u + v * v) + q0 + qem - 0.5 * a0 * a0) / (0.5 * a0 * a0)
    return np.abs(u), energy


before = hashes()
producer_runs = [run_producer("run_background_crossover.py"), run_producer("run_baseline.py")]
after = hashes()
for run in producer_runs:
    assert run["exit_code"] == 0, run
assert before == after, "A pre-existing or Stage-2 artifact changed after rerun"

summary = json.loads((OUT / "背景阻尼交叉摘要.json").read_text(encoding="utf-8"))
with (OUT / "背景阻尼交叉.csv").open("r", encoding="utf-8-sig", newline="") as handle:
    reader = csv.DictReader(handle)
    assert reader.fieldnames == ["case_id", "zeta0", "zeta_em", "A0", "tau_peak",
                                 "A_full_peak", "A_cycle_averaged", "A_analytic"]
    raw_rows = list(reader)
assert len(raw_rows) == 7737, len(raw_rows)

cases_csv = {}
for row in raw_rows:
    cid = int(row["case_id"])
    values = [float(row[key]) for key in ["zeta0", "zeta_em", "A0", "tau_peak",
                                          "A_full_peak", "A_cycle_averaged", "A_analytic"]]
    assert all(math.isfinite(value) for value in values)
    assert values[4] > 0.0 and values[5] > 0.0 and values[6] > 0.0
    cases_csv.setdefault(cid, []).append(values)
assert len(cases_csv) == 9

case_checks = []
quad_checks = []
for key, reported in summary["small_amplitude_leading_term"].items():
    amplitude = float(key)
    measured, quad_error = geff_quad(amplitude)
    relative = abs(measured - reported["g_eff_squared_exact"]) / measured
    assert relative < 1e-8, (amplitude, relative)
    quad_checks.append({"amplitude": amplitude, "quad": measured,
                        "reported": reported["g_eff_squared_exact"],
                        "relative_difference": relative,
                        "quad_absolute_error_estimate": quad_error})

closed_form_worst = 0.0
for cid, rows in cases_csv.items():
    data = np.asarray(rows, dtype=float)
    reported = next(case for case in summary["cases"] if case["case_id"] == cid)
    zeta0, zeta_em, a0 = data[0, :3]
    tau, full, avg, ana_csv = data[:, 3], data[:, 4], data[:, 5], data[:, 6]
    assert len(rows) == reported["peak_count"]
    assert np.all(np.diff(tau) > 0.0)

    ana_independent = np.array([analytic(zeta0, zeta_em, a0, float(t)) for t in tau])
    analytic_csv_difference = float(np.max(np.abs(ana_independent - ana_csv) / ana_csv))
    assert analytic_csv_difference < 2e-12, (cid, analytic_csv_difference)

    full_avg = float(np.max(np.abs(avg - full) / full))
    avg_ana = float(np.max(np.abs(ana_csv - avg) / avg))
    assert math.isclose(full_avg, reported["full_vs_cycle_averaged_max_relative_error"],
                        rel_tol=2e-10, abs_tol=1e-15)
    assert math.isclose(avg_ana, reported["cycle_averaged_vs_analytic_max_relative_error"],
                        rel_tol=2e-10, abs_tol=1e-15)

    k = 9.0 * zeta_em / 16.0
    a_star = (4.0 / 3.0) * math.sqrt(zeta0 / zeta_em)
    b = k / zeta0
    ratio = 2.0 * b / (a0 ** -2 + b)
    has_cross = ratio > 1.0
    tau_star = math.log(ratio) / (2.0 * zeta0) if has_cross else None
    assert has_cross == reported["crossover_exists"]
    assert math.isclose(a_star, reported["A_star_formula"], rel_tol=1e-14)
    if has_cross:
        assert math.isclose(tau_star, reported["tau_star_formula"], rel_tol=1e-13)

    sample_times = [0.0, 0.37 * tau[-1], 0.83 * tau[-1]]
    for sample_tau in sample_times:
        closed_form_worst = max(closed_form_worst,
                                analytic_derivative_residual(zeta0, zeta_em, a0, sample_tau))

    # Independently identify A* using log(lambda)-log(A) interpolation.
    lam = np.log(full[:-1] / full[1:]) / np.diff(tau)
    amid = np.sqrt(full[:-1] * full[1:])
    target = 2.0 * zeta0
    a_star_independent = None
    for index in range(len(lam) - 1):
        l0, l1 = lam[index], lam[index + 1]
        if (l0 - target) * (l1 - target) <= 0.0 and l0 != l1:
            fraction = (math.log(target) - math.log(l0)) / (math.log(l1) - math.log(l0))
            a_star_independent = math.exp(math.log(amid[index]) + fraction *
                                          (math.log(amid[index + 1]) - math.log(amid[index])))
            break
    if has_cross:
        assert a_star_independent is not None, cid
        a_star_deviation = abs(a_star_independent - a_star) / a_star
        assert a_star_deviation < 0.05, (cid, a_star_deviation)
        # A different tau* interpolation: linear in ln(A), not linear in A.
        tau_star_independent = None
        for index in range(len(full) - 1):
            if full[index] >= a_star > full[index + 1]:
                fraction = (math.log(full[index]) - math.log(a_star)) / (
                    math.log(full[index]) - math.log(full[index + 1]))
                tau_star_independent = tau[index] + fraction * (tau[index + 1] - tau[index])
                break
        assert tau_star_independent is not None, cid
        tau_star_deviation = abs(tau_star_independent - tau_star) / tau_star
        assert tau_star_deviation < 0.05, (cid, tau_star_deviation)
    else:
        assert a0 < a_star
        assert float(np.max(lam)) < target
        a_star_deviation = None
        tau_star_deviation = None

    case_checks.append({
        "case_id": cid, "rows": len(rows),
        "full_vs_cycle_averaged_recomputed": full_avg,
        "cycle_averaged_vs_analytic_recomputed": avg_ana,
        "analytic_formula_vs_csv_max_relative_difference": analytic_csv_difference,
        "A_star_independent_loglog": a_star_independent,
        "A_star_formula": a_star,
        "A_star_independent_relative_deviation": a_star_deviation,
        "tau_star_independent_log_amplitude": tau_star_independent if has_cross else None,
        "tau_star_formula": tau_star,
        "tau_star_independent_relative_deviation": tau_star_deviation,
        "reported_A_star_relative_deviation": reported["A_star_relative_deviation"],
        "reported_tau_star_relative_deviation": reported["tau_star_relative_deviation"],
    })

assert closed_form_worst < 2e-12, closed_form_worst

# Three representative full-trajectory checks: small crossing, no crossing, largest A0.
trajectory_checks = []
for cid in [5, 8, 9]:
    data = np.asarray(cases_csv[cid], dtype=float)
    zeta0, zeta_em, a0 = data[0, :3]
    tau, full = data[:, 3], data[:, 4]
    independent_u, energy = independent_full(zeta0, zeta_em, a0, float(tau[-1]), tau)
    relative = np.abs(independent_u - full) / full
    worst = float(np.max(relative))
    worst_energy = float(np.max(energy))
    assert worst < 2e-5, (cid, worst)
    assert worst_energy < 1e-8, (cid, worst_energy)
    trajectory_checks.append({"case_id": cid, "method": "independent RHS + LSODA",
                              "sampled_positive_peaks": len(tau),
                              "worst_relative_peak_difference": worst,
                              "worst_relative_energy_residual": worst_energy})

# Recheck all original baseline thresholds after its independent rerun.
baseline = json.loads((OUT / "第一批数值验证摘要.json").read_text(encoding="utf-8"))
assert baseline["flux_derivative_max_scaled_error"] < 1e-8
assert baseline["linear_limit_max_absolute_error"] < 1e-8
assert baseline["max_relative_energy_residual"] < 1e-10
assert baseline["averaged_envelope_max_relative_error"] < 0.002
assert baseline["small_amplitude_case"]["algebraic_max_relative_error"] < 0.01
assert abs(baseline["centred_optimal_amplitude_over_radius"] - 0.94319776) < 1e-5

small_cases = [case for case in summary["cases"] if case["initial_amplitude"] <= 0.05]
all_worst_full_avg = max(case["full_vs_cycle_averaged_max_relative_error"] for case in summary["cases"])
small_worst_full_avg = max(case["full_vs_cycle_averaged_max_relative_error"] for case in small_cases)
all_worst_avg_ana = max(case["cycle_averaged_vs_analytic_max_relative_error"] for case in summary["cases"])
assert small_worst_full_avg < 0.01
assert all_worst_avg_ana < 0.01

result = {
    "verdict": "PASS",
    "producer_commit_checked": "ba9297b",
    "producer_runs": producer_runs,
    "all_16_result_files_byte_identical_after_rerun": True,
    "csv": {"data_rows": len(raw_rows), "cases": len(cases_csv),
            "all_values_finite": True, "all_amplitudes_positive": True},
    "closed_form_direct_substitution_worst_relative_residual": closed_form_worst,
    "independent_quad_leading_term_checks": quad_checks,
    "case_checks": case_checks,
    "independent_full_trajectory_checks": trajectory_checks,
    "scope_check": {
        "small_cases": len(small_cases),
        "small_case_worst_full_vs_cycle_averaged": small_worst_full_avg,
        "all_9_cases_worst_full_vs_cycle_averaged": all_worst_full_avg,
        "all_9_cases_worst_cycle_averaged_vs_analytic": all_worst_avg_ana,
    },
    "baseline_six_thresholds": "PASS",
    "documentation_caveats": [
        "Positive-to-positive peaks are separated by about 2 pi, not pi as stated in report section 2.2.",
        "The headline 4.456647e-7 full-versus-average error applies only to A0 <= 0.05; all nine cases have worst 2.4231895e-6.",
        "The CSV independently confirms the numerical results; figure caption clipping/overlap is a presentation issue, not a numerical failure.",
    ],
}
(OUT / "阶段2独立复验.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({
    "verdict": result["verdict"],
    "producer_runs": producer_runs,
    "all_16_result_files_byte_identical_after_rerun": True,
    "csv": result["csv"],
    "closed_form_direct_substitution_worst_relative_residual": closed_form_worst,
    "independent_full_trajectory_checks": trajectory_checks,
    "scope_check": result["scope_check"],
    "independent_crossover_worst": {
        "A_star": max(c["A_star_independent_relative_deviation"] for c in case_checks
                      if c["A_star_independent_relative_deviation"] is not None),
        "tau_star": max(c["tau_star_independent_relative_deviation"] for c in case_checks
                        if c["tau_star_independent_relative_deviation"] is not None),
    },
}, ensure_ascii=False, indent=2))
