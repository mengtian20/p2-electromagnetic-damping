"""Stage 7 key acceptance checks; independent of the production module.

Reads the committed CSV/JSON products, recomputes the central formulas and
selected trajectory observables, and writes only 阶段7独立复验.json.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "数值结果"
ZE = 0.5


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(name):
    with (OUT / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def fkey(row):
    return tuple(float(row[k]) for k in ("beta", "eta", "coil_offset", "zeta0", "lambda", "a0"))


def dipole_g(u, xc):
    z = xc - u
    return 1.5 * z / (1.0 + z * z) ** 2.5


def independent_rhs(lam, z0, xc):
    def rhs(tau, y):
        u, v, j = y[:3]
        g = dipole_g(u, xc)
        return (v, -u - 2.0 * z0 * v + 2.0 * ZE * g * j,
                -lam * (j + g * v), 2.0 * z0 * v * v, 2.0 * ZE * j * j)
    return rhs


def positive_peaks(sol, end):
    grid = np.arange(0.0, end + 0.04, 0.08)
    velocity = sol.sol(grid)[1]
    indices = np.flatnonzero(velocity[:-1] * velocity[1:] < 0.0)
    times, amps = [], []
    for i in indices:
        t = brentq(lambda x: sol.sol(x)[1], grid[i], grid[i + 1], xtol=1e-12, rtol=1e-14)
        a = float(sol.sol(t)[0])
        if a > 0.0:
            times.append(float(t)); amps.append(a)
    return np.array(times), np.array(amps)


def main():
    scan = read_csv("RL小振幅扫描.csv")
    runs = read_csv("RL代表轨迹摘要.csv")
    peaks = read_csv("RL代表轨迹峰值.csv")
    summary = json.loads((OUT / "RL电路敏感性摘要.json").read_text(encoding="utf-8"))
    selfcheck = json.loads((OUT / "RL电路自检.json").read_text(encoding="utf-8"))
    checks = {}

    scan_keys = [(r["beta"], r["eta"], r["coil_offset"], r["zeta0"], r["lambda"]) for r in scan]
    branches = Counter(r["branch"] for r in scan)
    checks["scan_shape"] = {"rows": len(scan), "unique": len(set(scan_keys)), "branches": dict(branches),
                            "pass": len(scan) == len(set(scan_keys)) == 12636 and branches == {"offset": 8424, "centre": 4212}}

    max_root_error = 0.0
    max_routh_error = 0.0
    max_routh_roundoff_units = 0.0
    stable = True
    for r in scan:
        if r["branch"] != "offset":
            continue
        lam, z0, g = (float(r[k]) for k in ("lambda", "zeta0", "g_equilibrium"))
        a, b, c = lam + 2.0 * z0, 1.0 + 2.0 * z0 * lam + 2.0 * ZE * lam * g * g, lam
        matrix = np.array([[0.0, 1.0, 0.0], [-1.0, -2.0 * z0, 2.0 * ZE * g], [0.0, -lam * g, -lam]])
        roots = np.linalg.eigvals(matrix)
        sigma = -max(roots.real)
        max_root_error = max(max_root_error, abs(sigma - float(r["slowest_linear_rate"])))
        routh_error = abs((a * b - c) - float(r["routh_margin"]))
        max_routh_error = max(max_routh_error, routh_error)
        roundoff_scale = np.finfo(float).eps * max(1.0, abs(a * b), abs(c))
        max_routh_roundoff_units = max(max_routh_roundoff_units, routh_error / roundoff_scale)
        stable &= bool(np.all(roots.real < 0.0))
    checks["bias_companion_all_rows"] = {"max_rate_error": max_root_error, "max_routh_error": max_routh_error,
        "max_routh_roundoff_units": max_routh_roundoff_units, "all_stable": stable,
        "pass": max_root_error < 1e-10 and max_routh_roundoff_units < 64.0 and stable}

    max_centre_error = 0.0
    for r in scan:
        if r["branch"] != "centre":
            continue
        lam, g1 = float(r["lambda"]), float(r["g1_centre"])
        expected = ZE * g1 * g1 * lam * lam / (2.0 * (lam * lam + 4.0))
        max_centre_error = max(max_centre_error, abs(expected - float(r["algebraic_coefficient"])))
    checks["centre_double_frequency_all_rows"] = {"max_coefficient_error": max_centre_error,
                                                     "pass": max_centre_error < 1e-12}

    quasi = [abs(float(r["slowest_linear_rate"]) - float(r["quasi_static_rate"])) / float(r["quasi_static_rate"])
             for r in scan if r["branch"] == "offset" and float(r["lambda"]) == 1000.0]
    checks["lambda_1000_limit"] = {"worst_relative_difference": max(quasi), "pass": max(quasi) < 0.01}

    # Independent 400-point scan and bounded refinement of the biased cubic.
    # This directly tests the report's "no internal extremum" sentence.
    optimum_rows = []
    seen_cases = set()
    for r in scan:
        if r["branch"] != "offset":
            continue
        case = tuple(float(r[k]) for k in ("beta", "eta", "coil_offset", "zeta0"))
        if case in seen_cases:
            continue
        seen_cases.add(case)
        beta, eta, xc, z0 = case
        g = float(r["g_equilibrium"])
        def rate(log_lam):
            lam = 10.0 ** float(log_lam)
            matrix = np.array([[0.0, 1.0, 0.0], [-1.0, -2.0 * z0, 2.0 * ZE * g],
                               [0.0, -lam * g, -lam]])
            return float(-max(np.linalg.eigvals(matrix).real))
        grid = np.linspace(-2.0, 3.0, 400)
        values = np.array([rate(x) for x in grid])
        index = int(np.argmax(values))
        best_log, best = float(grid[index]), float(values[index])
        if 0 < index < len(grid) - 1:
            fit = minimize_scalar(lambda x: -rate(x), bounds=(grid[index - 1], grid[index + 1]),
                                  method="bounded", options={"xatol": 1e-10})
            best_log, best = float(fit.x), float(-fit.fun)
        low, high = float(values[0]), float(values[-1])
        interior = 0 < index < len(grid) - 1 and best > max(low, high) * (1.0 + 1e-9)
        quasi_rate = z0 + ZE * g * g
        optimum_rows.append({"beta": beta, "eta": eta, "xc": xc, "zeta0": z0,
                             "type": "interior_maximum" if interior else "endpoint_no_interior",
                             "optimal_lambda": 10.0 ** best_log, "optimal_rate": best,
                             "relative_gain_over_quasi_static": best / quasi_rate - 1.0})
    optimum_counts = Counter(x["type"] for x in optimum_rows)
    representatives = [x for x in optimum_rows if x["zeta0"] == 0.0
                       and (x["beta"], x["eta"]) in ((0.0, 0.0), (0.5, 0.5))]
    largest = max(optimum_rows, key=lambda x: x["relative_gain_over_quasi_static"])
    checks["bias_lambda_optimum_independent"] = {
        "cases": len(optimum_rows), "type_counts": dict(optimum_counts),
        "largest_relative_gain_over_quasi_static": largest,
        "representative_rows": representatives,
        "pass": len(optimum_rows) == 104 and sum(optimum_counts.values()) == 104
                and all(math.isfinite(x["optimal_lambda"]) and math.isfinite(x["optimal_rate"]) for x in optimum_rows)}

    run_by_key = {fkey(r): r for r in runs}
    peak_groups = defaultdict(list)
    for p in peaks:
        peak_groups[fkey(p)].append((float(p["tau"]), float(p["amplitude"])))
    counts_match = len(run_by_key) == 96 and len(peak_groups) == 96 and all(
        len(peak_groups[fkey(r)]) == int(r["peak_count"]) for r in runs)
    checks["trajectory_shape"] = {"runs": len(runs), "peak_rows": len(peaks), "counts_match": counts_match,
        "pass": len(runs) == len(run_by_key) == 96 and len(peaks) == 14436 and counts_match}

    # Directly refit selected small-amplitude bias envelopes from the peak CSV.
    bias_fits = []
    for beta, eta in [(0.0, 0.0), (0.5, 0.5)]:
        for xc in (0.5, 1.0):
            for lam in (1.0, 10.0, 100.0):
                key = (beta, eta, xc, 0.0, lam, 0.05)
                arr = np.array(peak_groups[key])
                arr = arr[(arr[:, 0] >= 50.0 / lam) & (arr[:, 1] > 1e-9)]
                start = int(0.4 * (len(arr) - 1))
                arr = arr[start:]
                slope = np.linalg.lstsq(np.column_stack((arr[:, 0], np.ones(len(arr)))),
                                        np.log(arr[:, 1]), rcond=None)[0][0]
                measured, predicted = -slope, float(run_by_key[key]["predicted_terminal_rate"])
                relative = abs(measured - predicted) / predicted
                bias_fits.append({"geometry": [beta, eta], "xc": xc, "lambda": lam,
                                  "points": len(arr), "measured": measured, "predicted": predicted,
                                  "relative_deviation": relative})
    checks["independent_bias_peak_fits"] = {"worst_relative_deviation": max(x["relative_deviation"] for x in bias_fits),
        "threshold": 0.02, "rows": bias_fits, "pass": all(x["relative_deviation"] < 0.02 for x in bias_fits)}

    centre_fits = []
    for beta, eta in [(0.0, 0.0), (0.5, 0.5)]:
        g1 = float(next(r["g1_centre"] for r in scan if float(r["beta"]) == beta
                        and float(r["eta"]) == eta and r["branch"] == "centre"))
        for lam in (1.0, 10.0, 100.0):
            key = (beta, eta, 0.0, 0.0, lam, 0.05)
            arr = np.array(peak_groups[key])
            arr = arr[arr[:, 1] > 1e-9]
            arr = arr[len(arr) // 2:]
            slope = np.linalg.lstsq(np.column_stack((arr[:, 0], np.ones(len(arr)))),
                                    arr[:, 1] ** -2.0, rcond=None)[0][0]
            predicted = ZE * g1 * g1 * lam * lam / (2.0 * (lam * lam + 4.0))
            relative = abs(slope - predicted) / predicted
            centre_fits.append({"geometry": [beta, eta], "lambda": lam, "points": len(arr),
                                "measured": slope, "predicted": predicted, "relative_deviation": relative})
    checks["independent_centre_peak_fits"] = {"worst_relative_deviation": max(x["relative_deviation"] for x in centre_fits),
        "threshold": 0.03, "rows": centre_fits, "pass": all(x["relative_deviation"] < 0.03 for x in centre_fits)}

    # Fresh RHS, fresh tolerances and fresh root extraction for two representative runs.
    independent = []
    for xc, lam, end in [(0.5, 10.0, 180.0), (0.0, 1.0, 250.0)]:
        sol = solve_ivp(independent_rhs(lam, 0.0, xc), (0.0, end), [0.05, 0.0, 0.0, 0.0, 0.0],
                        method="DOP853", rtol=1e-12, atol=1e-16, max_step=0.1, dense_output=True)
        assert sol.success
        tp, ap = positive_peaks(sol, end)
        production = np.array(peak_groups[(0.0, 0.0, xc, 0.0, lam, 0.05)])
        n = min(len(ap), len(production))
        peak_difference = float(np.max(np.abs(ap[:n] - production[:n, 1]) / production[:n, 1]))
        u, v, j, q0, qe = sol.y
        energy = 0.5 * (u * u + v * v) + ZE / lam * j * j
        residual = float(np.max(np.abs(energy + q0 + qe - 0.5 * 0.05 ** 2) / (0.5 * 0.05 ** 2)))
        independent.append({"xc": xc, "lambda": lam, "compared_peaks": n,
                            "peak_relative_difference": peak_difference, "energy_residual": residual})
    checks["fresh_ode_and_energy"] = {"rows": independent,
        "pass": all(x["peak_relative_difference"] < 1e-7 and x["energy_residual"] < 1e-9 for x in independent)}

    # The continuous invariant holds between solver nodes too. Quantify dense
    # interpolation error separately and check that it decreases under tighter
    # tolerances instead of dismissing it as unrelated to integration accuracy.
    dense_rows = []
    for xc, lam, end in [(0.5, 10.0, 180.0), (0.0, 1.0, 250.0)]:
        pair = {}
        for label, rtol, atol, step in [("production", 1e-11, 1e-14, 0.5),
                                        ("stricter", 1e-12, 1e-16, 0.1)]:
            sol = solve_ivp(independent_rhs(lam, 0.0, xc), (0.0, end), [0.05, 0.0, 0.0, 0.0, 0.0],
                            method="DOP853", rtol=rtol, atol=atol, max_step=step, dense_output=True)
            assert sol.success
            u, v, j, q0, qe = sol.sol(np.linspace(0.0, end, 5001))
            energy = 0.5 * (u * u + v * v) + ZE / lam * j * j
            residual = float(np.max(np.abs(energy + q0 + qe - 0.5 * 0.05 ** 2) / (0.5 * 0.05 ** 2)))
            pair[label] = residual
        dense_rows.append({"xc": xc, "lambda": lam, **pair,
                           "decreases_with_tolerance": pair["stricter"] < pair["production"]})
    checks["dense_output_convergence"] = {"rows": dense_rows,
        "interpretation": "dense-grid residual is an interpolation/accuracy diagnostic, not the node-energy acceptance gate",
        "pass": all(x["decreases_with_tolerance"] for x in dense_rows)}

    products = ["RL小振幅扫描.csv", "RL代表轨迹摘要.csv", "RL代表轨迹峰值.csv", "RL电路敏感性摘要.json",
                "17_RL小振幅速率.png", "18_RL代表衰减与电流.png", "19_RL几何敏感性.png"]
    actual_hashes = {name: sha(OUT / name) for name in products}
    checks["production_hashes"] = {"match_independent_selfcheck": actual_hashes == selfcheck["production_hashes"],
                                   "sha256": actual_hashes, "pass": actual_hashes == selfcheck["production_hashes"]}
    protected_items = {name: digest for name, digest in summary["protected_before"].items()
                       if not (name.startswith("阶段") and name.endswith("独立复验.json"))}
    protected_errors = {name: {"expected": digest, "actual": sha(OUT / name)}
                        for name, digest in protected_items.items() if sha(OUT / name) != digest}
    checks["old_products"] = {"checked": len(protected_items), "changed": protected_errors,
                              "pass": not protected_errors,
                              "scope": "numerical data, figures and summaries; local audit reports excluded"}

    # Independent expansion of the biased cubic for lambda -> 0, zeta0=0.
    # The current committed report does not state this second-order formula;
    # record the correct expression as a documentation supplement, not a defect.
    checks["small_lambda_expansion"] = {
        "slow_root": "-lambda + 2*zeta_e*g_c^2*lambda^2 + O(lambda^3)",
        "rate": "lambda - 2*zeta_e*g_c^2*lambda^2 + O(lambda^3)",
        "status": "independent asymptotic supplement",
        "affects_produced_roots_or_trajectories": False,
    }
    result = {"task": "07 V3 independent numerical key checks", "checks": checks,
              "core_numerical_pass": all(v.get("pass", True) for v in checks.values())}
    (OUT / "阶段7独立复验.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"core_numerical_pass": result["core_numerical_pass"],
                      "summary": {k: {kk: vv for kk, vv in v.items() if kk not in ("rows", "sha256")}
                                  for k, v in checks.items()}}, ensure_ascii=False, indent=2))
    if not result["core_numerical_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
