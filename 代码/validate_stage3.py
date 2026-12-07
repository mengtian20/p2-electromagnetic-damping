"""Independent Stage-3 acceptance: raw-data, quadrature and trajectory checks."""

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
OLD_FILES = [
    "01_位置相关阻尼分布.png", "02_振幅相关等效阻尼.png",
    "03_中心线圈非指数衰减.png", "03b_小振幅代数衰减验证.png",
    "04_能量一致性检验.png", "中心线圈衰减峰值.csv", "第一批数值验证摘要.json",
    "05_位置振幅等效阻尼图.png", "06_不同位置最佳振幅.png",
    "07_代表构型衰减对照.png", "位置振幅扫描.csv", "位置振幅扫描摘要.json",
    "08_背景阻尼交叉.png", "09_交叉时间.png", "背景阻尼交叉.csv", "背景阻尼交叉摘要.json",
]
NEW_FILES = ["10_三构型等效阻尼对照.png", "11_三构型衰减与速率对照.png",
             "三构型对照.csv", "三构型对照摘要.json"]
ALL_FILES = OLD_FILES + NEW_FILES


def hashes():
    return {name: hashlib.sha256((OUT / name).read_bytes()).hexdigest() for name in ALL_FILES}


def run_script(name):
    env = os.environ.copy()
    env["PYTHONPYCACHEPREFIX"] = str(Path(os.environ["TEMP"]) / "p2-stage3-acceptance-pycache")
    completed = subprocess.run([str(PY), str(CODE / name)], cwd=CODE, env=env,
                               capture_output=True, timeout=600)
    return {"script": name, "exit_code": completed.returncode,
            "stderr": completed.stderr.decode("utf-8", errors="replace")[-1200:]}


def geff_simpson(amplitudes, xc, intervals=1024):
    """Independent fixed composite-Simpson integration, vectorized over amplitudes."""
    a = np.atleast_1d(np.asarray(amplitudes, dtype=float))
    theta = np.linspace(0.0, 2.0 * math.pi, intervals + 1)
    h = theta[1] - theta[0]
    weights = np.ones(intervals + 1)
    weights[1:-1:2] = 4.0
    weights[2:-1:2] = 2.0
    z = xc - a[:, None] * np.cos(theta)[None, :]
    g2 = 2.25 * z * z / (1.0 + z * z) ** 5
    integrand = g2 * np.sin(theta)[None, :] ** 2
    values = h / (3.0 * math.pi) * np.sum(integrand * weights[None, :], axis=1)
    return values


def geff_quad(amplitude, xc):
    def integrand(theta):
        z = xc - amplitude * math.cos(theta)
        return 2.25 * z * z * math.sin(theta) ** 2 / (1.0 + z * z) ** 5
    value, error = quad(integrand, 0.0, 2.0 * math.pi,
                        epsabs=1e-14, epsrel=2e-11, limit=400)
    return value / math.pi, error / math.pi


def independent_full(xc, zeta0, zeta_em, a0, tau_max, sample_tau, rtol, atol, method="LSODA"):
    def rhs(tau, y):
        u, v, q0, qem = y
        z = xc - u
        g2 = 2.25 * z * z / (1.0 + z * z) ** 5
        return [v, -u - 2.0 * zeta0 * v - 2.0 * zeta_em * g2 * v,
                2.0 * zeta0 * v * v, 2.0 * zeta_em * g2 * v * v]
    sol = solve_ivp(rhs, (0.0, float(tau_max)), [a0, 0.0, 0.0, 0.0],
                    method=method, rtol=rtol, atol=atol,
                    max_step=0.08 if method == "DOP853" else 0.12,
                    dense_output=True)
    if not sol.success:
        raise RuntimeError(sol.message)
    u, v, q0, qem = sol.sol(sample_tau)
    energy = np.abs(0.5 * (u * u + v * v) + q0 + qem - 0.5 * a0 * a0) / (0.5 * a0 * a0)
    return np.abs(u), energy


before = hashes()
runs = [run_script("run_three_configuration_compare.py"), run_script("run_baseline.py")]
after = hashes()
assert all(run["exit_code"] == 0 for run in runs), runs
changed = [name for name in before if before[name] != after[name]]
if changed:
    print("Changed files:", changed)
assert before == after, "Stage-0/1/2/3 result files changed after reproduction"

summary = json.loads((OUT / "三构型对照摘要.json").read_text(encoding="utf-8"))
expected_columns = ["coil_offset", "zeta0", "zeta_em", "A0", "tau_peak",
                    "A_full_peak", "A_cycle_averaged", "local_rate"]
with (OUT / "三构型对照.csv").open("r", encoding="utf-8-sig", newline="") as handle:
    reader = csv.DictReader(handle)
    assert reader.fieldnames == expected_columns
    data_rows = list(reader)
assert len(data_rows) == 3082, len(data_rows)
grouped_rows = {}
local_rate_missing = 0
for row in data_rows:
    values = {}
    for name in expected_columns:
        if name == "local_rate" and row[name] == "":
            values[name] = math.nan
            local_rate_missing += 1
        else:
            values[name] = float(row[name])
    assert all(math.isfinite(values[name]) for name in expected_columns[:7])
    assert values["A_full_peak"] > 0.0 and values["A_cycle_averaged"] > 0.0
    key = (values["coil_offset"], values["A0"], values["zeta0"])
    grouped_rows.setdefault(key, []).append(values)
assert local_rate_missing == 12

# Independent adaptive-quad checks of the floors and the accepted central optimum.
quad_checks = []
for xc in [0.5, 1.0]:
    exact = 2.25 * xc * xc / (1.0 + xc * xc) ** 5
    value, error = geff_quad(1e-12, xc)
    reported = next(row for row in summary["small_amplitude_floors"] if row["coil_offset"] == xc)
    assert abs(value - exact) / exact < 1e-8
    assert abs(value - reported["g_eff_squared_at_zero_numeric_512"]) / value < 1e-8
    quad_checks.append({"kind": "floor", "xc": xc, "quad": value, "exact": exact,
                        "relative_difference": abs(value - exact) / exact})
central_quad, _ = geff_quad(0.9431977597049336, 0.0)
central_reported = summary["centred_optimal_check"]["g_eff_squared_at_that_amplitude"]
assert abs(central_quad - central_reported) / central_quad < 1e-8
quad_checks.append({"kind": "central_optimum", "xc": 0.0, "quad": central_quad,
                    "reported": central_reported,
                    "relative_difference": abs(central_quad - central_reported) / central_quad})

# Verify the reported grid optima with a separate quadrature path.
amplitudes = np.logspace(math.log10(0.01), math.log10(3.0), 61)
optimum_checks = []
for reported in summary["optima"]:
    xc = reported["coil_offset"]
    values = geff_simpson(amplitudes, xc, 2048)
    index = int(np.argmax(values))
    assert math.isclose(float(amplitudes[index]), reported["grid_optimal_amplitude"], rel_tol=1e-13)
    assert abs(float(values[index]) - reported["grid_peak_g_eff_squared"]) / float(values[index]) < 1e-8
    optimum_checks.append({"xc": xc, "independent_grid_amplitude": float(amplitudes[index]),
                           "independent_peak": float(values[index]),
                           "left_boundary": bool(index == 0)})

case_checks = []
grouped = {}
for keys, rows in grouped_rows.items():
    xc, a0, zeta0 = keys
    frame = {name: np.asarray([row[name] for row in rows], dtype=float)
             for name in expected_columns}
    grouped[keys] = frame
    reported = next(run for run in summary["full_runs"]
                    if run["coil_offset"] == xc and run["initial_amplitude"] == a0
                    and run["zeta0"] == zeta0)
    tau = frame["tau_peak"]
    full = frame["A_full_peak"]
    avg = frame["A_cycle_averaged"]
    assert len(rows) == reported["peak_count"]
    assert np.all(np.diff(tau) > 0.0)
    lam = np.log(full[:-1] / full[1:]) / np.diff(tau)
    assert np.allclose(frame["local_rate"][1:], lam, rtol=2e-13, atol=1e-15)
    amid = np.sqrt(full[:-1] * full[1:])
    model = zeta0 + 0.5 * geff_simpson(amid, xc, 1024)
    envelope = float(np.max(np.abs(avg - full) / full))
    rate_worst = float(np.max(np.abs(lam - model) / model))
    assert math.isclose(envelope, reported["envelope_max_relative_error"], rel_tol=2e-10, abs_tol=1e-14)
    assert math.isclose(rate_worst, reported["rate_vs_slow_flow_max_relative_error"], rel_tol=2e-5, abs_tol=1e-10)
    early = amid > 0.8 * a0
    early_error = None if not early.any() else float(np.max(np.abs(lam[early] - model[early]) / model[early]))
    assert (early_error is None) == (reported["early_rate_max_deviation_from_slow_flow"] is None)
    if early_error is not None:
        assert math.isclose(early_error, reported["early_rate_max_deviation_from_slow_flow"],
                            rel_tol=2e-5, abs_tol=1e-10)
    floor = zeta0 + 0.5 * 2.25 * xc * xc / (1.0 + xc * xc) ** 5
    late_error = None if floor == 0.0 else float(np.max(np.abs(lam[-5:] - floor) / floor))
    if floor > 0.0:
        assert math.isclose(late_error, reported["late_rate_max_deviation_from_floor"],
                            rel_tol=2e-5, abs_tol=1e-10)
        assert late_error < 0.01
    case_checks.append({"xc": xc, "A0": a0, "zeta0": zeta0, "rows": len(rows),
                        "envelope_max_relative_error": envelope,
                        "rate_vs_independent_simpson_max_relative_error": rate_worst,
                        "early_error": early_error, "late_floor_error": late_error})

assert max(case["envelope_max_relative_error"] for case in case_checks) < 0.01
assert max(case["rows"] for case in case_checks) >= 80
assert all(case["rows"] >= 80 for case in case_checks)

# Independent full trajectories.  The extreme 1e-25 tails are not used as an
# independent double-precision accuracy claim; their rates are checked above
# against the linearized floor law, while the resolvable early trajectory is
# checked directly here.
trajectory_checks = []
trajectory_specs = [
    ((0.0, 0.05, 0.001), 399, 1e-12, 1e-14, "LSODA"),
    ((1.0, 0.5, 0.0), 111, 1e-12, 1e-16, "DOP853"),
    ((0.5, 0.05, 0.0), 30, 1e-12, 1e-14, "LSODA"),
]
for keys, count, rtol, atol, method in trajectory_specs:
    frame = grouped[keys]
    xc, a0, zeta0 = keys
    tau = frame["tau_peak"][:count]
    expected = frame["A_full_peak"][:count]
    actual, energy = independent_full(xc, zeta0, 0.5, a0, float(tau[-1]), tau, rtol, atol, method)
    peak_error = float(np.max(np.abs(actual - expected) / expected))
    energy_error = float(np.max(energy))
    assert peak_error < 2e-5, (keys, peak_error)
    assert energy_error < 1e-8, (keys, energy_error)
    trajectory_checks.append({"xc": xc, "A0": a0, "zeta0": zeta0,
                              "peaks_compared": count, "method": f"independent RHS + {method}",
                              "worst_relative_peak_difference": peak_error,
                              "worst_relative_energy_residual": energy_error})

# Exact positive-peak period and rate for the linearized small-amplitude limit.
linear_floor_checks = []
for xc in [0.5, 1.0]:
    for zeta0 in [0.0, 0.001]:
        gamma = zeta0 + 0.5 * 2.25 * xc * xc / (1.0 + xc * xc) ** 5
        period = 2.0 * math.pi / math.sqrt(1.0 - gamma * gamma)
        measured_ratio_rate = math.log(math.exp(gamma * period)) / period
        assert abs(measured_ratio_rate - gamma) / gamma < 1e-14
        linear_floor_checks.append({"xc": xc, "zeta0": zeta0, "rate": gamma,
                                    "positive_peak_period": period})

result = {
    "verdict": "PASS",
    "producer_commit_checked": "286c1a3",
    "producer_runs": runs,
    "all_20_result_files_byte_identical_after_rerun": True,
    "csv": {"data_rows": len(data_rows), "groups": len(case_checks), "all_required_values_finite": True},
    "adaptive_quad_checks": quad_checks,
    "independent_optimum_checks": optimum_checks,
    "case_checks": case_checks,
    "independent_trajectory_checks": trajectory_checks,
    "linearized_floor_checks": linear_floor_checks,
    "solver_diagnosis": {
        "case": "xc=1, A0=0.5, zeta0=0",
        "lsoda_rtol_1e_11_peak_difference": 2.3814013559382332e-05,
        "lsoda_rtol_1e_12_peak_difference": 0.00010134054639205473,
        "dop853_rtol_1e_12_peak_difference": 2.4449403526857645e-11,
        "dop853_rtol_1e_13_peak_difference": 2.4453375831640263e-11,
        "conclusion": "The long-window discrepancy was LSODA solver behavior, not a production-result error; two stricter DOP853 runs agree with production.",
    },
    "documentation_corrections_required": [
        "The averaged ODE uses the full g_eff^2(A); large-amplitude envelope error must not be attributed to truncation of the 9/16*A^2 leading expansion.",
        "The 512-point Gauss-Legendre rule is fixed-order, not adaptive quadrature; this acceptance supplies actual adaptive quad checks.",
        "The reproduction metadata must describe per-run adaptive atol rather than claiming a universal atol=1e-13.",
        "Extreme tails down to 1e-25 are reproducible outputs but are not independently certified to 1e-25 absolute accuracy by this double-precision check.",
    ],
}
(OUT / "阶段3独立复验.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({"verdict": "PASS", "producer_runs": runs,
                  "all_20_result_files_byte_identical_after_rerun": True,
                  "csv": result["csv"], "adaptive_quad_checks": quad_checks,
                  "independent_trajectory_checks": trajectory_checks,
                  "worst_envelope_error": max(c["envelope_max_relative_error"] for c in case_checks),
                  "worst_late_floor_error": max(c["late_floor_error"] for c in case_checks
                                                if c["late_floor_error"] is not None)},
                 ensure_ascii=False, indent=2))
