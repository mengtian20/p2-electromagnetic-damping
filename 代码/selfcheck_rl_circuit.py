"""Independent checks for the V3 full RL circuit production products.

This module intentionally does NOT import run_rl_circuit_sensitivity. It writes
RL电路自检.json only. The production CSV/JSON are read as data, not trusted as
verification code. Every check records actual value, threshold and boolean.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "数值结果"
CHECKS = []


def record(name, actual, threshold, passed, detail=""):
    CHECKS.append({"name": name, "actual": actual, "threshold": threshold,
                   "passed": bool(passed), "detail": detail})


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def g_dipole(u, xc):
    z = xc - u
    return 1.5 * z / (1.0 + z * z) ** 2.5


def roots_companion(lam, z0, g2, ze=0.5):
    # q'=v; v'=-q-2*z0*v+2*ze*g*j; j'=-lam*j-lam*g*v.
    # Set g = +sqrt(g2), because the sign only multiplies both coupling entries.
    gc = math.sqrt(g2)
    matrix = np.array([[0.0, 1.0, 0.0],
                       [-1.0, -2.0 * z0, 2.0 * ze * gc],
                       [0.0, -lam * gc, -lam]])
    return np.linalg.eigvals(matrix)


def rhs(u, v, j, lam, z0, xc, ze=0.5):
    g = g_dipole(u, xc)
    return [v, -u - 2.0 * z0 * v + 2.0 * ze * g * j,
            -lam * (j + g * v), 2.0 * z0 * v * v, 2.0 * ze * j * j]


def independent_rhs(lam, z0, xc):
    return lambda tau, y: rhs(y[0], y[1], y[2], lam, z0, xc)


def positive_peaks(sol, end, dt=0.08, floor=1e-15):
    ts = np.arange(0.0, end + dt / 2.0, dt)
    vel = sol.sol(ts)[1]
    ids = np.where(np.sign(vel[:-1]) * np.sign(vel[1:]) < 0.0)[0]
    tp, ap = [], []
    for i in ids:
        t = brentq(lambda x: sol.sol(x)[1], ts[i], ts[i + 1], xtol=1e-12)
        a = float(sol.sol(t)[0])
        if a > floor:
            tp.append(t); ap.append(a)
    return np.array(tp), np.array(ap)


def energy_residual(sol, lam, a0):
    u, v, j, q0, qe = sol.y
    e = 0.5 * (u * u + v * v) + 0.5 / lam * j * j
    return float(np.max(np.abs(e + q0 + qe - 0.5 * a0 * a0) / (0.5 * a0 * a0)))


def main():
    start = time.monotonic()
    scan_path = OUT / "RL小振幅扫描.csv"
    with scan_path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        scan = list(reader)
    record("small scan exact data rows", len(scan), 12636, len(scan) == 12636)
    keys = [(r["beta"], r["eta"], r["coil_offset"], r["zeta0"], r["lambda"]) for r in scan]
    record("small scan unique coordinates", len(set(keys)), len(scan), len(set(keys)) == len(scan))
    finite = all(math.isfinite(float(r[k])) for r in scan for k in
                 ("beta", "eta", "coil_offset", "zeta0", "lambda", "slowest_linear_rate"))
    record("small scan required fields finite", finite, True, finite)

    bias = [r for r in scan if r["branch"] == "offset"]
    centre = [r for r in scan if r["branch"] == "centre"]
    max_rate_diff = 0.0
    worst_routh = math.inf
    all_stable = True
    for r in bias:
        lam, z0 = float(r["lambda"]), float(r["zeta0"])
        gc = float(r["g_equilibrium"])
        roots = roots_companion(lam, z0, gc * gc)
        sigma = -max(roots.real)
        diff = abs(sigma - float(r["slowest_linear_rate"]))
        max_rate_diff = max(max_rate_diff, diff)
        all_stable &= bool(np.all(roots.real < 0.0) and r["routh_ok"] == "1")
        worst_routh = min(worst_routh, float(r["routh_margin"]))
    record("bias cubic companion-matrix rate difference", max_rate_diff, 1e-10,
           max_rate_diff < 1e-10, f"{len(bias)} offset rows")
    record("bias roots stable and Routh margin positive", {"all_stable": all_stable,
           "worst_margin": worst_routh}, {"all_stable": True, "margin": ">0"}, all_stable and worst_routh > 0)
    record("centre rows use algebraic not bias cubic", len(centre), 26 * 81 * 2,
           len(centre) == 26 * 81 * 2 and all(r["branch"] == "centre" and r["routh_ok"] == "" for r in centre))

    g1_errors = []
    correction_errors = []
    for r in centre:
        lam = float(r["lambda"])
        c = float(r["algebraic_coefficient"])
        v1 = float(r["v1_algebraic_coefficient"])
        factor = float(r["correction_factor"])
        g1_errors.append(abs(float(r["g1_centre"]) + 1.5) if float(r["beta"]) == 0 and float(r["eta"]) == 0 else 0.0)
        correction_errors.append(abs(factor - lam * lam / (lam * lam + 4.0)))
        correction_errors.append(abs(c - v1 * factor) / v1)
    record("centre correction identity and dipole g1", max(correction_errors + g1_errors),
           1e-10, max(correction_errors + g1_errors) < 1e-10)

    quasi_diffs = [abs(float(r["slowest_linear_rate"]) - float(r["quasi_static_rate"]))
                   / float(r["quasi_static_rate"]) for r in bias
                   if abs(float(r["lambda"]) - 1000.0) < 1e-10]
    record("lambda=1000 quasi-static bias rate", max(quasi_diffs), 1e-2, max(quasi_diffs) < 1e-2)

    run_path = OUT / "RL代表轨迹摘要.csv"
    with run_path.open(encoding="utf-8", newline="") as f:
        runs = list(csv.DictReader(f))
    record("trajectory summary exact rows", len(runs), 96, len(runs) == 96)
    run_keys = [(r["beta"], r["eta"], r["coil_offset"], r["zeta0"], r["lambda"], r["a0"]) for r in runs]
    record("trajectory unique coordinates", len(set(run_keys)), 96, len(set(run_keys)) == 96)
    record("all initial currents zero", max(abs(float(r["initial_current"])) for r in runs), 0.0,
           all(float(r["initial_current"]) == 0.0 for r in runs))
    record("96 trajectories finite required fields", all(math.isfinite(float(r[k])) for r in runs for k in
           ("lambda", "a0", "zeta0", "tau_max", "max_relative_energy_residual")), True,
           all(math.isfinite(float(r[k])) for r in runs for k in
               ("lambda", "a0", "zeta0", "tau_max", "max_relative_energy_residual")))

    with (OUT / "RL代表轨迹峰值.csv").open(encoding="utf-8", newline="") as f:
        peak_rows = list(csv.DictReader(f))
    by_run = {}
    for p in peak_rows:
        key = (p["beta"], p["eta"], p["coil_offset"], p["zeta0"], p["lambda"], p["a0"])
        by_run.setdefault(key, []).append(p)
    peak_errors = []
    energy_from_runs = max(float(r["max_relative_energy_residual"]) for r in runs)
    for r in runs:
        key = (r["beta"], r["eta"], r["coil_offset"], r["zeta0"], r["lambda"], r["a0"])
        ps = by_run[key]
        if len(ps) != int(r["peak_count"]):
            peak_errors.append(("count", key, len(ps), r["peak_count"]))
    record("peak CSV count equals trajectory metadata", len(peak_errors), 0, not peak_errors)
    record("peak CSV expected root indices", all(int(p["peak_index"]) == i + 1
           for ps in by_run.values() for i, p in enumerate(ps)), True,
           all(int(p["peak_index"]) == i + 1 for ps in by_run.values() for i, p in enumerate(ps)))

    # Independently integrate two representative non-stiff cases. Do not import
    # the production right hand side; these equations are written afresh above.
    independent = []
    for xc, lam, a0, z0, window, method in [
        (0.5, 10.0, 0.05, 0.0, 500.0, "DOP853"),
        (1.0, 10.0, 0.5, 0.0, 300.0, "DOP853"),
    ]:
        sol = solve_ivp(independent_rhs(lam, z0, xc), (0.0, window),
                        [a0, 0.0, 0.0, 0.0, 0.0], method=method,
                        rtol=1e-12, atol=1e-16, max_step=0.1, dense_output=True)
        assert sol.success
        tp, ap = positive_peaks(sol, window)
        key = ("0.0", "0.0", str(float(xc)), str(float(z0)), str(float(lam)), str(float(a0)))
        ps = by_run[key]
        aa = np.array([float(p["amplitude"]) for p in ps])
        n = min(aa.size, ap.size)
        diff = float(np.max(np.abs(aa[:n] - ap[:n]) / aa[:n]))
        er = energy_residual(sol, lam, a0)
        independent.append({"coil_offset": xc, "lambda": lam, "a0": a0, "zeta0": z0,
                            "method": method, "rtol": 1e-12, "atol": 1e-16,
                            "compared_peaks": n, "peak_relative_difference": diff,
                            "independent_energy_residual": er})
    worst_independent = max(x["peak_relative_difference"] for x in independent)
    record("independent RHS stricter-tolerance peak comparison", worst_independent, 1e-7,
           worst_independent < 1e-7, independent)
    record("independent RHS energy", max(x["independent_energy_residual"] for x in independent),
           1e-9, max(x["independent_energy_residual"] for x in independent) < 1e-9)

    with (OUT / "RL电路敏感性摘要.json").open(encoding="utf-8") as f:
        summary = json.load(f)
    probes = summary["probes"]
    energy = max(energy_from_runs, probes["worst_relative_energy_residual"])
    record("production and probe energy worst", energy, 1e-9, energy < 1e-9)
    record("offset terminal rate target", probes["offset_terminal_rate"]["worst_relative_deviation"],
           0.02, probes["offset_terminal_rate"]["worst_relative_deviation"] < 0.02)
    record("centre algebraic slope target", probes["centre_algebraic_slope"]["worst_relative_deviation_lambda_1_10_100"],
           0.03, probes["centre_algebraic_slope"]["worst_relative_deviation_lambda_1_10_100"] < 0.03)
    record("quasi-static regression target", probes["quasi_static_regression"]["worst_relative_peak_envelope_difference"],
           1e-3, probes["quasi_static_regression"]["worst_relative_peak_envelope_difference"] < 1e-3)

    # Recompute quasi-static current residual from a separate lambda=10000 Radau
    # trajectory. This tests the actual sign and scale, not merely an envelope.
    quasi_ind = []
    for xc, beta in [(0.5, 0.0), (1.0, 0.0)]:
        if beta != 0.0:
            continue
        lam, a0, z0, end = 10000.0, 0.05, 0.0, 150.0
        sol = solve_ivp(independent_rhs(lam, z0, xc), (0.0, end), [a0, 0, 0, 0, 0],
                        method="Radau", rtol=1e-11, atol=1e-14, max_step=5.0, dense_output=True)
        ts = np.linspace(0, end, 1001)
        u, v, j = sol.sol(ts)[:3]
        residual = np.max(np.abs(j + np.array([g_dipole(x, xc) for x in u]) * v))
        scale = np.max(np.abs(np.array([g_dipole(x, xc) for x in u]) * v))
        quasi_ind.append({"coil_offset": xc, "relative_current_residual": float(residual / scale),
                          "energy_residual": energy_residual(sol, lam, a0)})
    record("independent lambda=10000 current residual", max(x["relative_current_residual"] for x in quasi_ind),
           1e-3, max(x["relative_current_residual"] for x in quasi_ind) < 1e-3, quasi_ind)

    required = ["RL小振幅扫描.csv", "RL代表轨迹摘要.csv", "RL代表轨迹峰值.csv",
                "RL电路敏感性摘要.json", "17_RL小振幅速率.png", "18_RL代表衰减与电流.png",
                "19_RL几何敏感性.png"]
    record("required V3 products exist", all((OUT / n).is_file() and (OUT / n).stat().st_size > 0 for n in required),
           True, all((OUT / n).is_file() and (OUT / n).stat().st_size > 0 for n in required))
    result = {"task": "07 V3 independent numerical self-check", "checks": CHECKS,
              "all_pass": all(c["passed"] for c in CHECKS),
              "production_hashes": {n: sha(OUT / n) for n in required},
              "elapsed_seconds": time.monotonic() - start}
    (OUT / "RL电路自检.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"all_pass": result["all_pass"], "checks": len(CHECKS),
                      "failed": [c for c in CHECKS if not c["passed"]],
                      "elapsed_seconds": result["elapsed_seconds"]}, ensure_ascii=False, indent=2))
    if not result["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
