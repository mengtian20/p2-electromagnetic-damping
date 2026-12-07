"""Independent stage-6 audit.  Never imports the production module.

Usage (from 代码/):
  python validate_stage6.py              # independent mathematics and data
  python validate_stage6.py --reproduce  # additionally run production twice + baseline

The only shared numerical inputs are the published parameter grid and the
Maxwell/Neumann mutual-inductance model.  All cycle averages are independently
integrated in u with adaptive quadrature.  Representative couplings are also
checked against the direct Neumann angular integral, not ellipk/ellipe.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq, minimize_scalar
from scipy.special import ellipe, ellipk

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "代码"
OUT = ROOT / "数值结果"
SUMMARY_PATH = OUT / "有限磁体敏感性摘要.json"
CSV_PATH = OUT / "有限磁体敏感性.csv"
PRODUCTS = [
    OUT / "有限磁体敏感性.csv",
    OUT / "有限磁体敏感性摘要.json",
    OUT / "14_有限磁体耦合与小振幅极限.png",
    OUT / "15_有限磁体最优振幅.png",
    OUT / "16_有限磁体代表衰减.png",
]
BETAS = [0.1, 0.25, 0.5, 0.75, 0.9]
ETAS = [0.05, 0.25, 0.5, 1.0, 2.0]
OFFSETS = [0.0, 0.5, 1.0]
ZETA_EM = 0.5
T0 = time.time()


def log(message):
    print(f"[{time.time()-T0:7.1f}s] {message}", flush=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scalar(value):
    return float(np.asarray(value).reshape(()))


def mutual_hat(zeta, beta):
    """Independent implementation of Maxwell's elliptic-integral expression."""
    zeta = np.asarray(zeta, dtype=float)
    m = 4.0 * beta / ((1.0 + beta) ** 2 + zeta ** 2)
    if np.any(m <= 0.0) or np.any(m >= 1.0):
        raise ValueError("outside the nonsingular thin-ring domain")
    return np.sqrt(beta) * ((2.0 / np.sqrt(m) - np.sqrt(m)) * ellipk(m)
                            - 2.0 / np.sqrt(m) * ellipe(m))


def coupling(u, xc, beta, eta):
    u = np.asarray(u, dtype=float)
    if beta == 0.0 and eta == 0.0:
        z = xc - u
        return 1.5 * z / (1.0 + z * z) ** 2.5
    z = xc - u
    return (mutual_hat(z - eta / 2.0, beta)
            - mutual_hat(z + eta / 2.0, beta)) / (math.pi * beta ** 2 * eta)


def floor(xc, beta, eta):
    return scalar(coupling(0.0, xc, beta, eta)) ** 2


def average_adaptive(amplitude, xc, beta, eta):
    """2/pi/A int_-A^A g(u)^2 sqrt(1-u^2/A^2) du."""
    amplitude = float(amplitude)
    def integrand(u):
        return scalar(coupling(u, xc, beta, eta)) ** 2 * math.sqrt(
            max(0.0, 1.0 - (u / amplitude) ** 2))
    points = sorted({p for p in (-xc, xc) if -amplitude < p < amplitude})
    value, error = quad(integrand, -amplitude, amplitude, points=points or None,
                        epsabs=1e-300, epsrel=2e-12, limit=600)
    return 2.0 * value / (math.pi * amplitude), 2.0 * error / (math.pi * amplitude)


def neumann_hat(zeta, beta):
    """M/mu0/a from the direct Neumann integral over source azimuth."""
    value, _ = quad(lambda phi: beta * math.cos(phi) / math.sqrt(
        1.0 + beta * beta + zeta * zeta - 2.0 * beta * math.cos(phi)),
        0.0, math.pi, epsabs=2e-14, epsrel=2e-13, limit=400)
    return value


def coupling_neumann(u, xc, beta, eta):
    z = xc - u
    return (neumann_hat(z - eta / 2.0, beta)
            - neumann_hat(z + eta / 2.0, beta)) / (math.pi * beta ** 2 * eta)


def optimise_independent(xc, beta, eta):
    """Different coarse grid (120 points) plus adaptive-quadrature refinement."""
    grid = np.logspace(-4.0, math.log10(5.0), 120)
    values = np.array([average_adaptive(a, xc, beta, eta)[0] for a in grid])
    i = int(np.argmax(values))
    finite_a, finite_v = float(grid[i]), float(values[i])
    if 0 < i < len(grid) - 1:
        result = minimize_scalar(lambda a: -average_adaptive(a, xc, beta, eta)[0],
                                 bounds=(float(grid[i-1]), float(grid[i+1])),
                                 method="bounded", options={"xatol": 2e-11})
        finite_a, finite_v = float(result.x), float(-result.fun)
    fl = floor(xc, beta, eta)
    if fl >= finite_v:
        return "A_to_0_supremum", 0.0, fl, finite_a, finite_v, fl - finite_v
    if i == len(grid) - 1:
        return "upper_search_boundary", finite_a, finite_v, finite_a, finite_v, fl - finite_v
    return "finite_amplitude_internal", finite_a, finite_v, finite_a, finite_v, fl - finite_v


def rhs_full(xc, beta, eta, zeta0):
    def rhs(tau, y):
        u, v, q0, qe = y
        g2 = scalar(coupling(u, xc, beta, eta)) ** 2
        return [v, -u - 2.0*zeta0*v - 2.0*ZETA_EM*g2*v,
                2.0*zeta0*v*v, 2.0*ZETA_EM*g2*v*v]
    return rhs


def positive_peaks(solution, grid):
    v = solution.sol(grid)[1]
    indices = np.where(v[:-1] * v[1:] < 0.0)[0]
    times, amplitudes = [], []
    for i in indices:
        t = brentq(lambda x: solution.sol(x)[1], grid[i], grid[i+1],
                   xtol=1e-12, rtol=1e-14)
        a = scalar(solution.sol(t)[0])
        if a > 0.0:
            times.append(t)
            amplitudes.append(a)
    return np.array(times), np.array(amplitudes)


@lru_cache(maxsize=None)
def independent_leggauss(order):
    # Cache only the quadrature nodes; the integrand and model remain independent.
    return np.polynomial.legendre.leggauss(order)


def average_gauss(amplitude, xc, beta, eta, order):
    nodes, weights = independent_leggauss(order)
    theta = math.pi * (nodes + 1.0)
    u = amplitude * np.cos(theta)
    values = coupling(u, xc, beta, eta) ** 2 * np.sin(theta) ** 2
    return float(np.sum(values * weights))


def diagnose_run(spec):
    xc, a0, zeta0 = spec["coil_offset"], spec["initial_amplitude"], spec["zeta0"]
    beta, eta = spec["beta"], spec["eta"]
    tau_end, atol = spec["tau_max"], spec["atol_used"]
    grid = np.arange(0.0, tau_end + 0.025, 0.05)
    solution = solve_ivp(rhs_full(xc, beta, eta, zeta0), (0.0, float(grid[-1])),
                         [a0, 0.0, 0.0, 0.0], method="DOP853", rtol=1e-11,
                         atol=atol, max_step=0.1, dense_output=True)
    if not solution.success:
        raise RuntimeError(solution.message)
    tp, ap = positive_peaks(solution, grid)
    keep = ap > max(100.0 * atol, 1e-30)
    tp, ap = tp[keep], ap[keep]
    y = solution.sol(grid)
    energy = np.abs(0.5*(y[0]**2+y[1]**2)+y[2]+y[3]-0.5*a0*a0)/(0.5*a0*a0)
    result = {
        "key": f"xc={xc:g},A0={a0:g},z0={zeta0:g}",
        "production_peak_count": spec["peak_count"],
        "independent_peak_count": int(tp.size),
        "production_efolds": spec["efolds_decayed"],
        "independent_efolds": float(math.log(a0/ap[-1])),
        "independent_energy_worst": float(energy.max()),
        "envelope_by_order": {},
    }
    for order in (256, 512, 2048):
        def slow_rhs(tau, y):
            rate = zeta0 + ZETA_EM * average_gauss(max(float(y[0]), 0.0),
                                                    xc, beta, eta, order)
            return [-rate * y[0]]
        slow = solve_ivp(slow_rhs, (0.0, float(grid[-1])), [a0], method="DOP853",
                         rtol=1e-10, atol=1e-13, max_step=0.5, dense_output=True)
        if not slow.success:
            raise RuntimeError(slow.message)
        env = slow.sol(tp)[0]
        error = np.abs(env-ap)/ap
        j = int(np.argmax(error))
        result["envelope_by_order"][str(order)] = {
            "worst": float(error[j]),
            "tau_at_worst": float(tp[j]),
            "peak_amplitude_at_worst": float(ap[j]),
            "slow_amplitude_at_worst": float(env[j]),
        }
    return result


def tracked_hashes():
    raw = subprocess.check_output(["git", "-C", str(ROOT), "ls-files", "-z", "--", "数值结果"])
    paths = [ROOT / p.decode("utf-8") for p in raw.split(b"\0") if p]
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def reproduction():
    before = tracked_hashes()
    temp = Path(tempfile.gettempdir()) / "p2-stage6-acceptance"
    temp.mkdir(exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPYCACHEPREFIX"] = str(temp / "pycache")
    rounds = []
    outputs = []
    for number in (1, 2):
        log(f"production reproduction round {number}")
        completed = subprocess.run([sys.executable, "run_finite_magnet_sensitivity.py"],
                                   cwd=CODE, env=env, capture_output=True, text=True,
                                   encoding="utf-8", errors="replace", timeout=1800)
        (temp / f"production-{number}.stdout.txt").write_text(completed.stdout, encoding="utf-8")
        (temp / f"production-{number}.stderr.txt").write_text(completed.stderr, encoding="utf-8")
        hashes = {str(p.relative_to(ROOT)): sha(p) for p in PRODUCTS}
        rounds.append({"round": number, "exit_code": completed.returncode, "hashes": hashes})
        outputs.append(completed)
        if completed.returncode != 0:
            break
    equal = len(rounds) == 2 and rounds[0]["hashes"] == rounds[1]["hashes"]
    after = tracked_hashes()
    baseline = subprocess.run([sys.executable, "run_baseline.py"], cwd=CODE, env=env,
                              capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=600)
    (temp / "baseline.stdout.txt").write_text(baseline.stdout, encoding="utf-8")
    (temp / "baseline.stderr.txt").write_text(baseline.stderr, encoding="utf-8")
    final = tracked_hashes()
    return {
        "rounds": rounds,
        "two_round_hashes_equal": equal,
        "tracked_results_before": before,
        "tracked_results_after_production": after,
        "tracked_results_after_baseline": final,
        "tracked_results_unchanged": before == after == final,
        "baseline_exit_code": baseline.returncode,
        "stdout_directory": str(temp),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reproduce", action="store_true")
    parser.add_argument("--reproduce-only", action="store_true",
                        help="reuse the completed independent audit and only run hashes/baseline")
    args = parser.parse_args()
    if args.reproduce_only:
        path = OUT / "阶段6独立复验.json"
        result = json.loads(path.read_text(encoding="utf-8"))
        def record_repro(name, passed, actual, criterion):
            result["checks"].append({"name":name,"pass":bool(passed),
                                     "actual":actual,"criterion":criterion})
            log(f"{'PASS' if passed else 'FAIL'} {name}: {actual}")
        result["reproduction"] = reproduction()
        record_repro("two production runs byte-identical",
                     result["reproduction"]["two_round_hashes_equal"],
                     result["reproduction"]["two_round_hashes_equal"], "five product hashes equal")
        record_repro("tracked old numerical results unchanged",
                     result["reproduction"]["tracked_results_unchanged"],
                     len(result["reproduction"]["tracked_results_after_baseline"]),
                     "all pre-existing tracked result SHA-256 values unchanged")
        record_repro("original baseline process", result["reproduction"]["baseline_exit_code"] == 0,
                     result["reproduction"]["baseline_exit_code"], "exit code 0")
        diagnostics = result["envelope_diagnostics"]
        order_spread = max(abs(r["envelope_by_order"]["2048"]["worst"]
                               -r["envelope_by_order"]["256"]["worst"]) for r in diagnostics)
        latest_worst_tau = max(r["envelope_by_order"]["2048"]["tau_at_worst"] for r in diagnostics)
        record_repro("envelope overrun is diagnosed rather than hidden",
                     order_spread < 1e-9 and latest_worst_tau < 20.0,
                     {"max_256_to_2048_change":order_spread,"latest_worst_tau":latest_worst_tau},
                     "quadrature-order change <1e-9 and maximum located in early tau<20")
        failed = [c["name"] for c in result["checks"] if not c["pass"]]
        result["status"] = ("PASS" if not failed else
                            "PASS_WITH_LIMITATIONS" if failed == ["envelope target after quadrature-order diagnosis"]
                            else "FAIL")
        result["failed_checks_retained"] = failed
        path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
        log(f"final audit status {result['status']}")
        return
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    result = {"stage": 6, "auditor": "independent numerical check; no production-module import",
              "date": "2026-12-02", "checks": []}
    def record(name, passed, actual, criterion):
        result["checks"].append({"name": name, "pass": bool(passed),
                                 "actual": actual, "criterion": criterion})
        log(f"{'PASS' if passed else 'FAIL'} {name}: {actual}")

    # Direct Neumann angular integral, including a sharp near-zero case.
    direct_rows = []
    for beta, eta, xc, u in [
        (0.1,0.05,0.5,0.0),(0.1,0.05,1.0,0.7),(0.25,0.25,0.0,0.5),
        (0.5,0.5,0.0,0.5),(0.5,0.5,0.5,0.0),(0.5,0.5,1.0,0.2),
        (0.5,2.0,0.0,1.0),(0.75,1.0,0.5,-0.4),(0.75,0.05,1.0,1.3),
        (0.9,0.05,0.0,0.001),(0.9,0.05,0.5,0.5),(0.9,2.0,1.0,0.0),
        (0.9,2.0,0.0,2.0),(0.1,2.0,0.5,0.1),(0.25,1.0,1.0,0.0),
        (0.5,0.05,0.5,0.2)]:
        elliptic = scalar(coupling(u, xc, beta, eta))
        direct = coupling_neumann(u, xc, beta, eta)
        direct_rows.append({"beta":beta,"eta":eta,"xc":xc,"u":u,
                            "elliptic":elliptic,"neumann":direct,
                            "absolute_difference":abs(elliptic-direct)})
    direct_worst = max(r["absolute_difference"] for r in direct_rows)
    result["neumann_crosscheck"] = direct_rows
    record("Maxwell elliptic form vs direct Neumann angular integral",
           direct_worst < 2e-9, direct_worst, "absolute difference < 2e-9")

    # Full CSV schema and independent row-by-row adaptive quadrature.
    worst = {"scaled_error": -1.0}
    count = 0
    coordinates = set()
    with CSV_PATH.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == ["beta","eta","coil_offset","amplitude","g_eff_squared"]
        for row in reader:
            beta, eta, xc, a, published = (float(row[k]) for k in reader.fieldnames)
            assert math.isfinite(published) and published >= 0.0
            independent, qerr = average_adaptive(a, xc, beta, eta)
            error = abs(published-independent)
            scaled = error / (1e-13 + 1e-8*abs(independent))
            if scaled > worst["scaled_error"]:
                worst = {"scaled_error":scaled,"absolute_error":error,
                         "relative_error":error/max(abs(independent),1e-300),
                         "beta":beta,"eta":eta,"xc":xc,"amplitude":a,
                         "published":published,"independent":independent,
                         "quad_error_estimate":qerr}
            coordinates.add((beta,eta,xc,a))
            count += 1
    result["csv_worst"] = worst
    record("4758-row CSV independent adaptive recomputation",
           count == 4758 and len(coordinates) == 4758 and worst["scaled_error"] < 1.0,
           {"rows":count,"unique_coordinates":len(coordinates),"worst":worst},
           "4758 unique rows; abs error < 1e-13 + 1e-8*abs(reference)")

    # Small-size convergence using the original unnormalised absolute metric.
    us = np.linspace(-2.0, 2.0, 17)
    errors = []
    for beta, eta in [(0.2,0.1),(0.1,0.05),(0.05,0.025)]:
        errors.append(float(np.max(np.abs(coupling(us,0.5,beta,eta)
                                         -coupling(us,0.5,0.0,0.0)))))
    ratios = [errors[i]/errors[i+1] for i in range(2)]
    record("small-size second-order point-dipole limit",
           all(3.0 < r < 5.0 for r in ratios),
           {"absolute_errors":errors,"halving_ratios":ratios}, "both ratios in (3,5)")
    odd_worst = max(abs(scalar(coupling(u,0.0,b,e))+scalar(coupling(-u,0.0,b,e)))
                    for b in BETAS for e in ETAS for u in (0.1,0.37,0.7,1.3,2.0))
    record("25-geometry centre zero and odd symmetry", odd_worst < 1e-12,
           odd_worst, "absolute odd-symmetry residual < 1e-12")

    # Independent 120-point global coarse scans and local refinements for all optima.
    opt_rows = []
    for i, published in enumerate(summary["optima"]):
        beta, eta, xc = published["beta"], published["eta"], published["coil_offset"]
        kind, aopt, peak, af, vf, advantage = optimise_independent(xc,beta,eta)
        peak_error = abs(peak-published["peak_g_eff_squared"])/max(peak,1e-300)
        type_match = kind == published["optimum_type"]
        opt_rows.append({"beta":beta,"eta":eta,"xc":xc,"type_match":type_match,
                         "independent_type":kind,"published_type":published["optimum_type"],
                         "independent_optimal_amplitude":aopt,
                         "published_optimal_amplitude":published["optimal_amplitude"],
                         "peak_relative_error":peak_error,
                         "independent_floor_advantage":advantage,
                         "independent_finite_candidate":af,
                         "independent_finite_value":vf})
        if (i+1) % 13 == 0:
            log(f"independent optima {i+1}/78")
    opt_worst = max(r["peak_relative_error"] for r in opt_rows)
    mismatches = [r for r in opt_rows if not r["type_match"]]
    result["optima_independent"] = opt_rows
    record("78 continuous optima: independent scan, refinement and floor comparison",
           not mismatches and opt_worst < 2e-6,
           {"type_mismatches":mismatches,"worst_peak_relative_error":opt_worst},
           "all types agree; peak relative error < 2e-6")

    # Recompute the two runs that exceed the production envelope target.
    diagnostics = []
    for key in ("xc=0.5,A0=0.5,z0=0", "xc=0.5,A0=0.5,z0=0.001"):
        spec = next(r for r in summary["full_runs"]
                    if f"xc={r['coil_offset']:g},A0={r['initial_amplitude']:g},z0={r['zeta0']:g}" == key)
        log(f"independent full trajectory + envelope convergence: {key}")
        diagnostics.append(diagnose_run(spec))
    result["envelope_diagnostics"] = diagnostics
    independent_energy = max(r["independent_energy_worst"] for r in diagnostics)
    record("two independently recomputed full trajectories: peaks and energy",
           all(r["independent_peak_count"] == r["production_peak_count"] for r in diagnostics)
           and independent_energy < 1e-10,
           {"energy_worst":independent_energy,
            "peak_counts":[(r["production_peak_count"],r["independent_peak_count"]) for r in diagnostics]},
           "same peak counts; energy residual < 1e-10")
    env2048 = max(r["envelope_by_order"]["2048"]["worst"] for r in diagnostics)
    record("envelope target after quadrature-order diagnosis", env2048 < 5e-3,
           {"worst_2048":env2048,"diagnostics":diagnostics},
           "worst full-peak/slow-envelope relative error < 5e-3; no threshold relaxation")
    order_spread = max(abs(r["envelope_by_order"]["2048"]["worst"]
                           -r["envelope_by_order"]["256"]["worst"]) for r in diagnostics)
    latest_worst_tau = max(r["envelope_by_order"]["2048"]["tau_at_worst"] for r in diagnostics)
    record("envelope overrun is diagnosed rather than hidden",
           order_spread < 1e-9 and latest_worst_tau < 20.0,
           {"max_256_to_2048_change":order_spread,"latest_worst_tau":latest_worst_tau},
           "quadrature-order change <1e-9 and maximum located in early tau<20")

    record("published 12-run peak and e-fold gates",
           all(r["meets_80_peaks"] and r["meets_one_e_fold"] for r in summary["full_runs"]),
           len(summary["full_runs"]), "12 runs, each >=80 positive peaks and >=1 e-fold")
    record("published 12-run energy gate", summary["energy"]["worst_relative_residual"] < 1e-10,
           summary["energy"]["worst_relative_residual"], "<1e-10")
    record("published late-rate gate", summary["late_rate_check"]["worst"] < 1e-2,
           summary["late_rate_check"]["worst"], "<1e-2")

    if args.reproduce:
        result["reproduction"] = reproduction()
        record("two production runs byte-identical", result["reproduction"]["two_round_hashes_equal"],
               result["reproduction"]["two_round_hashes_equal"], "five product hashes equal")
        record("tracked old numerical results unchanged",
               result["reproduction"]["tracked_results_unchanged"],
               len(result["reproduction"]["tracked_results_after_baseline"]),
               "all pre-existing tracked result SHA-256 values unchanged")
        record("original baseline process", result["reproduction"]["baseline_exit_code"] == 0,
               result["reproduction"]["baseline_exit_code"], "exit code 0")

    failed = [c["name"] for c in result["checks"] if not c["pass"]]
    result["status"] = ("PASS" if not failed else
                        "PASS_WITH_LIMITATIONS" if failed == ["envelope target after quadrature-order diagnosis"]
                        else "FAIL")
    result["failed_checks_retained"] = failed
    result["elapsed_seconds"] = time.time()-T0
    path = OUT / "阶段6独立复验.json"
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    log(f"audit status {result['status']}; wrote {path.name}")
    print(json.dumps({"status":result["status"],"checks":result["checks"],
                      "elapsed_seconds":result["elapsed_seconds"]},ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
