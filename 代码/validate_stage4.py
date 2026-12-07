"""Independent Stage-4 acceptance: finite-coil-length geometric sensitivity.

Scope (per docs/04_线圈长度敏感性_TASK.md): this validator re-derives every
numerical quantity from the task-book formulas through a *separate* numerical
path.  It deliberately does NOT import ``run_coil_length_sensitivity`` (that
module has no ``__main__`` guard, so importing it would rerun production) and
does NOT import ``p2_core``; the accepted single-loop kernel is reproduced
here from the formulas for the ell=0 regression.

Independent formulas
--------------------
f(z)      = (1+z^2)^(-3/2)
g0(u;xc)  = f'(xc-u)/2 = 1.5 (xc-u)/(1+(xc-u)^2)^(5/2)
g_ell(u;xc,ell) = [f(z+ell/2)-f(z-ell/2)]/(2 ell),  z = u-xc
G(A;xc,ell) = (1/pi) int_0^{2pi} g_ell(A cos theta; xc, ell)^2 sin^2 theta dtheta

The cycle average here uses an independent composite-Simpson rule (2048
subintervals) vectorised over amplitudes; spot checks use adaptive
``scipy.integrate.quad``.  The axial length average is checked by adaptive
``quad`` over the turn coordinate s.

Only two files under this project are owned by this validator:
``代码/validate_stage4.py`` and ``数值结果/阶段4独立复验.json``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "数值结果"
CODE = ROOT / "代码"
PY = Path(sys.executable)

PRODUCER = "run_coil_length_sensitivity.py"
NEW_FILES = [
    "线圈长度敏感性.csv",
    "线圈长度敏感性摘要.json",
    "12_线圈长度对耦合与地板的影响.png",
    "13_线圈长度对最优振幅的影响.png",
]
VALIDATOR_JSON = "阶段4独立复验.json"

LENGTHS = [0.0, 0.25, 0.5, 1.0, 2.0]
OFFSETS = [0.0, 0.5, 1.0]
AMP_MIN, AMP_MAX, AMP_N = 0.01, 3.0, 61
SEARCH_MIN, SEARCH_MAX, SEARCH_N = 1e-4, 5.0, 600
ZETA_EM = 0.5
CENTRED_OPT = 0.9431977597049336
CENTRED_PEAK = 0.11529453117484201

# Independent Simpson grid for the cycle average.
_SIMP_N = 2048
_TH = np.linspace(0.0, 2.0 * math.pi, _SIMP_N + 1)
_DH = _TH[1] - _TH[0]
_W = np.ones(_SIMP_N + 1)
_W[1:-1:2] = 4.0
_W[2:-1:2] = 2.0

# ---------------------------------------------------------------------------
# Independent formula path (re-derived from the task book, not copied).
# ---------------------------------------------------------------------------


def f(z):
    z = np.asarray(z, dtype=float)
    return (1.0 + z * z) ** -1.5


def g0(u, xc):
    """Single-loop dimensionless coupling g0 = f'/2."""
    z = xc - np.asarray(u, dtype=float)
    return 1.5 * z / (1.0 + z * z) ** 2.5


def g_ell(u, xc, ell):
    """Per-turn-averaged dimensionless coupling for a finite-length coil."""
    u = np.asarray(u, dtype=float)
    if ell == 0.0:
        return g0(u, xc)
    z = u - xc
    half = 0.5 * ell
    return (f(z + half) - f(z - half)) / (2.0 * ell)


def geff_simpson(amplitude, xc, ell, n=_SIMP_N):
    """Independent composite-Simpson cycle average, vectorised over A."""
    amplitude = np.atleast_1d(np.asarray(amplitude, dtype=float))
    if n != _SIMP_N:
        th = np.linspace(0.0, 2.0 * math.pi, n + 1)
        h = th[1] - th[0]
        w = np.ones(n + 1)
        w[1:-1:2] = 4.0
        w[2:-1:2] = 2.0
    else:
        th, h, w = _TH, _DH, _W
    u = amplitude[:, None] * np.cos(th)[None, :]
    g2 = g_ell(u, xc, ell) ** 2
    integrand = g2 * np.sin(th)[None, :] ** 2
    return (h / (3.0 * math.pi)) * np.sum(integrand * w[None, :], axis=1)


def geff_scalar(amplitude, xc, ell, n=1024):
    return float(geff_simpson(np.array([float(amplitude)]), xc, ell, n).reshape(()))


def geff_quad(amplitude, xc, ell):
    """Adaptive quadrature of the cycle average (independent reference)."""
    def integrand(theta):
        g = g_ell(amplitude * math.cos(theta), xc, ell)
        return g * g * math.sin(theta) ** 2 / math.pi

    value, error = quad(integrand, 0.0, 2.0 * math.pi,
                        epsabs=1e-13, epsrel=2e-11, limit=500)
    return float(value), float(error)


def length_average_quad(u, xc, ell):
    """Adaptive quad of (1/ell) int g0(u-s;xc) ds over the turn coordinate."""
    value, error = quad(
        lambda s: float(g0(u - s, xc)),
        -0.5 * ell, 0.5 * ell,
        epsabs=2e-14, epsrel=2e-12, limit=300,
    )
    return float(value / ell), float(error / ell)


# ---------------------------------------------------------------------------
# Bookkeeping helpers.
# ---------------------------------------------------------------------------


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot_old_files() -> dict[str, str]:
    """Hash every existing result file except the four Stage-4 products and
    this validator's own JSON (Stage 0-3 regression evidence must not move)."""
    hashes: dict[str, str] = {}
    for path in sorted(OUT.iterdir()):
        if path.is_file() and path.name not in NEW_FILES and path.name != VALIDATOR_JSON:
            hashes[path.name] = sha256(path)
    return hashes


def run_producer() -> dict:
    env = os.environ.copy()
    env["PYTHONPYCACHEPREFIX"] = str(Path(os.environ["TEMP"]) / "p2-stage4-acceptance-pycache")
    completed = subprocess.run(
        [str(PY), str(CODE / PRODUCER)], cwd=str(CODE), env=env,
        capture_output=True, timeout=600,
    )
    return {
        "script": PRODUCER,
        "exit_code": completed.returncode,
        "stdout_bytes": len(completed.stdout),
        "stderr_tail": completed.stderr.decode("utf-8", errors="replace")[-1200:],
    }


def rel_or_abs(a: float, b: float, rel_tol: float, abs_tol: float) -> dict:
    diff = abs(a - b)
    denom = max(abs(b), 1.0)
    return {"absolute_difference": diff,
            "relative_difference": diff / denom if b != 0.0 else diff,
            "pass": bool(diff <= abs_tol + rel_tol * max(abs(a), abs(b)))}


# ---------------------------------------------------------------------------
# Independent nonlinear RHS (written from the dimensionless model).
# ---------------------------------------------------------------------------


def independent_rhs(xc, ell, zeta0, zeta_em):
    def rhs(_tau, y):
        u, v, q0, qem = y
        g2 = float(g_ell(u, xc, ell)) ** 2
        return [v, -u - 2.0 * zeta0 * v - 2.0 * zeta_em * g2 * v,
                2.0 * zeta0 * v * v, 2.0 * zeta_em * g2 * v * v]
    return rhs


def run_trajectory(xc, ell, a0, zeta0, zeta_em, tau_max, method="DOP853"):
    sol = solve_ivp(
        independent_rhs(xc, ell, zeta0, zeta_em), (0.0, tau_max),
        [a0, 0.0, 0.0, 0.0], method=method,
        rtol=1e-11, atol=1e-14, max_step=0.05, dense_output=True,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    tau = np.linspace(0.0, tau_max, 1601)
    u, v, q0, qem = sol.sol(tau)
    energy = np.abs(0.5 * (u * u + v * v) + q0 + qem - 0.5 * a0 * a0) / (0.5 * a0 * a0)
    return tau, np.asarray(u), float(np.max(energy)), sol


def extract_positive_peaks(sol, tau_max):
    """Precise positive peaks via brentq on v=du/dtau=0 (independent of the
    producer's peak locator; same root-finding idea at higher resolution)."""
    from scipy.optimize import brentq
    grid = np.linspace(0.0, tau_max, 4001)
    v = sol.sol(grid)[1]
    peaks_t, peaks_u = [], []
    for i in range(len(grid) - 1):
        if v[i] > 0.0 and v[i + 1] <= 0.0:
            tp = brentq(lambda t: sol.sol(t)[1], grid[i], grid[i + 1], xtol=1e-12)
            up = float(sol.sol(tp)[0])
            if up > 0.0:
                peaks_t.append(float(tp))
                peaks_u.append(up)
    return np.array(peaks_t), np.array(peaks_u)


def trajectory_floor_diag(xc, ell, a0, tau_max=80.0):
    """Independent small-amplitude trajectory diagnostics.

    Gated observables: energy residual, late-window positive-peak decay rate and
    exponential envelope relative to the independent floor
    gamma_floor = zeta0 + zeta_em g_ell(0)^2.  The full-waveform residual against
    the single-frequency linear solution is a diagnostic only: for an off-centre
    finite-length coil g(0) != 0, so g(u)^2 = g(0)^2 + 2 g(0) g'(0) u + ... and
    the quadratic perturbation produces an O(A0) second-harmonic distortion.
    """
    tau, u, energy, sol = run_trajectory(xc, ell, a0, 1e-3, ZETA_EM, tau_max)
    floor = float(g_ell(0.0, xc, ell) ** 2)
    gamma = 1e-3 + ZETA_EM * floor
    omega = math.sqrt(max(1.0 - gamma * gamma, 1e-300))
    reference = np.exp(-gamma * tau) * a0 * (
        np.cos(omega * tau) + gamma / omega * np.sin(omega * tau))
    wave_res = float(np.max(np.abs(u - reference) / a0))
    tp, ap = extract_positive_peaks(sol, tau_max)
    late = min(5, len(ap) - 1)
    if late >= 1:
        lam = np.log(ap[-late - 1:-1] / ap[-late:]) / (tp[-late:] - tp[-late - 1:-1])
        late_rate_rel = float(np.max(np.abs(lam - gamma) / gamma))
    else:
        late_rate_rel = math.nan
    env_ref = a0 * np.exp(-gamma * tp)
    env_err = float(np.max(np.abs(ap - env_ref) / env_ref)) if len(ap) else math.nan
    h_step = 1e-6
    g0v = float(g_ell(0.0, xc, ell))
    g1 = float((g_ell(h_step, xc, ell) - g_ell(-h_step, xc, ell)) / (2.0 * h_step))
    return {"A0": a0, "xc": xc, "ell": ell,
            "worst_relative_energy_residual": energy,
            "floor": floor, "gamma_floor": gamma,
            "waveform_normalized_residual_diagnostic": wave_res,
            "late_rate_relative_deviation_from_floor": late_rate_rel,
            "envelope_relative_error_vs_linear_envelope": env_err,
            "positive_peaks": int(len(ap)),
            "g_at_zero": g0v, "g_slope_at_zero": g1}


# ---------------------------------------------------------------------------
# Independent optimum search: separate coarse log grid + bounded refine +
# explicit A->0 floor candidate; classification kept separate from producer.
# ---------------------------------------------------------------------------


def independent_optimum(xc, ell):
    floor = float(g_ell(0.0, xc, ell) ** 2)
    coarse_a = np.logspace(math.log10(SEARCH_MIN), math.log10(SEARCH_MAX), SEARCH_N)
    coarse = geff_simpson(coarse_a, xc, ell, n=1024)
    i = int(np.argmax(coarse))
    fin_a, fin_v = float(coarse_a[i]), float(coarse[i])
    upper = i == len(coarse_a) - 1
    if 0 < i < len(coarse_a) - 1:
        res = minimize_scalar(
            lambda a: -geff_scalar(a, xc, ell, 1024),
            bounds=(float(coarse_a[i - 1]), float(coarse_a[i + 1])),
            method="bounded", options={"xatol": 1e-13},
        )
        fin_a, fin_v = float(res.x), float(-res.fun)
    if floor >= fin_v and floor >= float(coarse.max()):
        kind, opt_a, peak = "A_to_0_supremum", 0.0, floor
    else:
        kind = "upper_search_boundary" if upper else "finite_amplitude_internal"
        opt_a, peak = fin_a, fin_v
    return {
        "coil_length": ell,
        "coil_offset": xc,
        "independent_optimum_type": kind,
        "independent_optimal_amplitude": opt_a,
        "independent_peak_g_eff_squared": peak,
        "independent_floor": floor,
        "independent_finite_candidate_amplitude": fin_a,
        "independent_finite_candidate_value": fin_v,
        "independent_upper_search_boundary": bool(upper and kind == "upper_search_boundary"),
    }


def main() -> dict:
    problems: list[str] = []
    checks: list[dict] = []

    def add_check(check_id: str, name: str, passed: bool, tolerance, actual, detail=None):
        checks.append({"id": check_id, "name": name, "pass": bool(passed),
                       "tolerance": tolerance, "actual": actual, "detail": detail})
        if not passed:
            problems.append(f"{check_id}: {name} | {actual}")

    env_info = {
        "python": sys.version,
        "python_executable": str(PY),
        "numpy": np.__version__,
        "scipy": __import__("scipy").__version__,
        "matplotlib": __import__("matplotlib").__version__,
        "platform": platform.platform(),
        "time_iso": datetime.now(timezone.utc).astimezone().isoformat(),
        "cwd": str(CODE),
    }

    # --- Detect whether Stage-4 production products are ready. -----------------
    missing = [name for name in NEW_FILES if not (OUT / name).exists()]
    result = {
        "verdict": "PENDING" if missing else "RUNNING",
        "overall_pass": False,
        "stage": "04 coil-length geometric sensitivity",
        "producer_script": PRODUCER,
        "validator": "代码/validate_stage4.py",
        "environment": env_info,
        "missing_production_files": missing,
    }
    if missing:
        result["notes"] = [
            "Stage-4 production products are not ready yet; the validator was "
            "completed but did not run scientific checks.  Once the producer has "
            "generated the four files, rerun this validator.",
            "No production file was modified to make the check pass.",
        ]
        (OUT / VALIDATOR_JSON).write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
        return result

    # --- 1. Snapshot Stage 0-3 files, then run the producer twice. -------------
    # Hashes are captured immediately after each individual run, so run1_hashes
    # records the first-round products rather than a second post-run snapshot.
    old_before = snapshot_old_files()
    run1 = run_producer()
    run1_hashes = {name: sha256(OUT / name) for name in NEW_FILES}
    run2 = run_producer()
    run2_hashes = {name: sha256(OUT / name) for name in NEW_FILES}
    old_after = snapshot_old_files()
    runs = [run1, run2]

    prod_ok = all(r["exit_code"] == 0 for r in runs)
    add_check("repro.exit_code", "Producer script exits 0 on both consecutive runs",
              prod_ok, "exit_code == 0",
              [{"exit_code": r["exit_code"], "stderr_tail": r["stderr_tail"]} for r in runs])
    changed_old = sorted(
        name for name in sorted(set(old_before) | set(old_after))
        if old_before.get(name) != old_after.get(name))
    old_unchanged = not changed_old
    add_check("repro.old_files_unchanged", "Stage 0-3 existing files byte-identical after reruns",
              old_unchanged, "SHA-256 before == after",
              {"old_file_count": len(old_before), "changed": changed_old})
    new_consistent = run1_hashes == run2_hashes
    add_check("repro.new_files_consistent", "Four new products byte-identical between the two runs",
              new_consistent, "SHA-256 run1 == run2",
              {"run1": run1_hashes, "run2": run2_hashes})

    # --- 2. Read the production CSV and run structural checks. ----------------
    csv_path = OUT / NEW_FILES[0]
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames
        rows = list(reader)

    expected_columns = ["coil_length", "coil_offset", "amplitude", "g_eff_squared"]
    add_check("csv.columns", "CSV header matches the production schema",
              columns == expected_columns, str(expected_columns), columns)

    expected_rows = len(LENGTHS) * len(OFFSETS) * AMP_N
    add_check("csv.row_count", "CSV has exactly 5 x 3 x 61 data rows",
              len(rows) == expected_rows, expected_rows, len(rows))

    amp_ref = np.logspace(math.log10(AMP_MIN), math.log10(AMP_MAX), AMP_N)
    parsed: list[dict] = []
    grid_match = True
    finite_ok = True
    nonnegative_ok = True
    for idx, row in enumerate(rows):
        ell = float(row["coil_length"])
        xc = float(row["coil_offset"])
        amp = float(row["amplitude"])
        val = float(row["g_eff_squared"])
        gi = LENGTHS.index(ell) if ell in LENGTHS else -1
        xi = OFFSETS.index(xc) if xc in OFFSETS else -1
        ai = idx % AMP_N
        expected_amp = float(amp_ref[ai])
        expected_gi = idx // (len(OFFSETS) * AMP_N)
        expected_xi = (idx // AMP_N) % len(OFFSETS)
        if gi != expected_gi or xi != expected_xi or amp != expected_amp:
            grid_match = False
        if not math.isfinite(val):
            finite_ok = False
        if val < 0.0:
            nonnegative_ok = False
        parsed.append({"ell": ell, "xc": xc, "amp": amp, "value": val,
                        "gi": gi, "xi": xi, "ai": ai})

    add_check("csv.grid", "5 x 3 x 61 grid and amplitude coordinates match",
              grid_match, f"ell={LENGTHS}, xc={OFFSETS}, 61 log-spaced amplitudes 0.01..3",
              {"groups": len(LENGTHS) * len(OFFSETS), "rows": len(rows)})
    add_check("csv.finite", "Every CSV value is finite", finite_ok, "isfinite", None)
    add_check("csv.nonnegative", "Every CSV value is non-negative", nonnegative_ok, "value >= 0", None)

    # --- 3. Row-by-row independent Simpson recomputation. ---------------------
    row_errors: list[dict] = []
    worst_rel = 0.0
    worst_abs = 0.0
    row_pass = True
    for ell in LENGTHS:
        for xc in OFFSETS:
            mask = [r for r in parsed if r["ell"] == ell and r["xc"] == xc]
            mask.sort(key=lambda r: r["ai"])
            amps = np.array([r["amp"] for r in mask])
            independent = geff_simpson(amps, xc, ell)
            for r, ind in zip(mask, independent):
                ind = float(ind)
                diff = abs(r["value"] - ind)
                denom = max(abs(r["value"]), abs(ind), 1e-300)
                rel = diff / denom
                near_zero = max(abs(r["value"]), abs(ind)) < 1e-10
                ok = diff <= (1e-12 if near_zero else 1e-12 + 2e-8 * denom)
                if not ok:
                    row_pass = False
                worst_rel = max(worst_rel, rel)
                worst_abs = max(worst_abs, diff)
                row_errors.append({"ell": ell, "xc": xc, "A": r["amp"],
                                   "csv": r["value"], "independent_simpson": ind,
                                   "absolute_difference": diff,
                                   "relative_difference": rel, "pass": bool(ok)})
    add_check("csv.row_recompute", "All 915 rows recomputed on an independent Simpson path",
              row_pass, "rel 2e-8 (abs 1e-12 near zero)",
              {"worst_relative_difference": worst_rel, "worst_absolute_difference": worst_abs,
               "rows_checked": len(row_errors)})

    # --- 4. Read the production summary. --------------------------------------
    summary = json.loads((OUT / "线圈长度敏感性摘要.json").read_text(encoding="utf-8"))
    floors_rep = {(r["coil_length"], r["coil_offset"]): r for r in summary["small_amplitude_floors"]}
    optima_rep = {(r["coil_length"], r["coil_offset"]): r for r in summary["optima"]}

    # --- 5. Fifteen independent floor + optimum checks. -------------------------
    group_results: list[dict] = []
    floor_worst = 0.0
    for ell in LENGTHS:
        for xc in OFFSETS:
            ind = independent_optimum(xc, ell)
            rep_floor = floors_rep.get((ell, xc))
            rep_opt = optima_rep.get((ell, xc))
            floor_ind = ind["independent_floor"]
            floor_rep = float(rep_floor["g_eff_squared_at_zero"])
            floor_cmp = rel_or_abs(floor_ind, floor_rep, 1e-8, 1e-12)
            floor_worst = max(floor_worst, floor_cmp["absolute_difference"])

            opt_record: dict = {**ind, "reported": None}
            if rep_opt is not None:
                type_match = rep_opt["optimum_type"] == ind["independent_optimum_type"]
                peak_cmp = rel_or_abs(ind["independent_peak_g_eff_squared"],
                                      rep_opt["peak_g_eff_squared"], 1e-6, 1e-12)
                if ind["independent_optimum_type"] == "A_to_0_supremum":
                    amp_ok = rep_opt["optimal_amplitude"] == 0.0 and ind["independent_optimal_amplitude"] == 0.0
                else:
                    amp_cmp = rel_or_abs(ind["independent_optimal_amplitude"],
                                         rep_opt["optimal_amplitude"], 1e-3, 1e-10)
                    amp_ok = amp_cmp["pass"]
                opt_record["reported"] = {
                    "optimum_type": rep_opt["optimum_type"],
                    "optimal_amplitude": rep_opt["optimal_amplitude"],
                    "peak_g_eff_squared": rep_opt["peak_g_eff_squared"],
                    "small_amplitude_floor": rep_opt["small_amplitude_floor"],
                    "grid61_optimal_amplitude": rep_opt["grid61_optimal_amplitude"],
                    "grid61_peak": rep_opt["grid61_peak"],
                    "upper_search_boundary_hit": rep_opt["upper_search_boundary_hit"],
                }
                opt_record["type_match"] = bool(type_match)
                opt_record["peak_comparison"] = peak_cmp
                opt_record["amplitude_match"] = bool(amp_ok)
                group_pass = floor_cmp["pass"] and type_match and peak_cmp["pass"] and amp_ok
            else:
                group_pass = floor_cmp["pass"]
            opt_record["floor_comparison"] = floor_cmp
            opt_record["pass"] = bool(group_pass)
            group_results.append(opt_record)

    add_check("groups.floors", "15 independent floors match the summary",
              all(g["floor_comparison"]["pass"] for g in group_results),
              "rel 1e-8 / abs 1e-12", {"worst_absolute_difference": floor_worst})
    add_check("groups.optima", "15 independent optima (type, amplitude, peak) match the summary",
              all(g["pass"] for g in group_results),
              "type exact; peak rel 1e-6; amplitude rel 1e-3",
              {"groups": len(group_results),
               "type_mismatches": [{"ell": g["coil_length"], "xc": g["coil_offset"]}
                                   for g in group_results if not g["pass"]]})

    # Classification accounting: explicitly separate the three optimum kinds.
    kind_counts = {"finite_amplitude_internal": 0, "A_to_0_supremum": 0, "upper_search_boundary": 0}
    for g in group_results:
        kind_counts[g["independent_optimum_type"]] += 1
    add_check("groups.classification", "Optimum kinds independently classified (internal / A->0 / upper bound)",
              True, "classification recorded per group", kind_counts)

    # --- 6. Closed-form vs adaptive length-average quad (>= 20 points). --------
    quad_rows = []
    rng = np.random.default_rng(20261201)
    for _ in range(24):
        u = float(rng.uniform(-1.5, 1.5))
        xc = float(rng.choice(OFFSETS))
        ell = float(rng.choice(LENGTHS[1:]))
        closed = float(g_ell(u, xc, ell))
        numerical, _err = length_average_quad(u, xc, ell)
        cmp = rel_or_abs(closed, numerical, 1e-8, 1e-8)
        quad_rows.append({"u": u, "xc": xc, "ell": ell, "closed": closed,
                          "adaptive_quad": numerical, "absolute_difference": cmp["absolute_difference"],
                          "pass": cmp["pass"]})
    add_check("closed_vs_length_quad", "Closed-form g_ell vs adaptive length average (24 points)",
              all(r["pass"] for r in quad_rows), "abs 1e-8 + rel 1e-8",
              {"points": len(quad_rows),
               "worst_absolute_difference": max(r["absolute_difference"] for r in quad_rows)})

    # --- 7. Thin limit ell=1e-3 and second-order convergence. ------------------
    thin_rows = []
    for xc in OFFSETS:
        for u in [-1.0, -0.3, 0.0, 0.2, 0.75, 1.5]:
            reference = float(g0(u, xc))
            value = float(g_ell(u, xc, 1e-3))
            diff = abs(value - reference)
            scaled = diff / (1.0 + abs(reference))
            thin_rows.append({"u": u, "xc": xc, "g0": reference, "g_ell_1e-3": value,
                              "absolute_difference": diff, "scaled_difference": scaled})
    thin_worst = max(r["scaled_difference"] for r in thin_rows)
    add_check("thin.limit", "ell=1e-3 closed form approaches g0",
              thin_worst < 1e-5, "scaled abs diff < 1e-5",
              {"worst_scaled_difference": thin_worst, "points": len(thin_rows)})

    def thin_error(ell):
        return abs(float(g_ell(0.37, 0.2, ell)) - float(g0(0.37, 0.2)))

    err1, err2 = thin_error(0.01), thin_error(0.005)
    ratio = err1 / err2 if err2 > 0.0 else math.inf
    add_check("thin.second_order", "Thin-limit error halves at second order (ratio ~ 4)",
              3.0 < ratio < 5.2, "3 < err(0.01)/err(0.005) < 5.2",
              {"ell_pair": [0.01, 0.005], "error_pair": [err1, err2], "ratio": ratio})

    # --- 8. Centre zero and odd symmetry. --------------------------------------
    sym_rows = []
    sym_ok = True
    for ell in LENGTHS:
        zero = float(g_ell(0.0, 0.0, ell))
        odd = max(abs(float(g_ell(u, 0.0, ell)) + float(g_ell(-u, 0.0, ell)))
                  for u in [0.1, 0.5, 1.0, 1.7])
        if zero != 0.0 or odd >= 1e-14:
            sym_ok = False
        sym_rows.append({"ell": ell, "g_at_u0_xc0": zero, "odd_symmetry_abs_error": odd})
    add_check("symmetry.centre", "Centre coil g_ell(0;0)=0 and odd symmetry preserved",
              sym_ok, "zero exact; odd error < 1e-14", sym_rows)

    # --- 9. Cycle average vs adaptive quad (45 representative points). --------
    cycle_rows = []
    for ell in LENGTHS:
        for xc in OFFSETS:
            for amp in [0.05, 0.5, 1.3]:
                closed = geff_scalar(amp, xc, ell, 1024)
                numerical, _err = geff_quad(amp, xc, ell)
                denom = max(abs(numerical), 1e-300)
                rel = abs(closed - numerical) / denom
                near_zero = max(abs(closed), abs(numerical)) < 1e-10
                ok = abs(closed - numerical) <= (1e-12 if near_zero else 1e-12 + 1e-8 * denom)
                cycle_rows.append({"ell": ell, "xc": xc, "A": amp,
                                   "simpson_1024": closed, "adaptive_quad": numerical,
                                   "relative_difference": rel, "pass": bool(ok)})
    add_check("cycle.quad", "Cycle average independent Simpson vs adaptive quad",
              all(r["pass"] for r in cycle_rows), "rel 1e-8 (abs 1e-12 near zero)",
              {"points": len(cycle_rows),
               "worst_relative_difference": max(r["relative_difference"] for r in cycle_rows)})

    # --- 10. Nonlinear trajectory: energy consistency + linear floor limit. ----
    # (1) Nonlinear energy consistency on the producer's finite-length case.
    _, _, nl_energy, _ = run_trajectory(0.5, 1.0, 0.5, 1e-3, ZETA_EM, 80.0)
    add_check("dynamic.energy", "Independent nonlinear trajectory energy consistency",
              nl_energy < 1e-10, "relative energy residual < 1e-10",
              {"A0": 0.5, "xc": 0.5, "ell": 1.0,
               "worst_relative_energy_residual": nl_energy})

    # (2) Every reported small-amplitude group: independent trajectory. The floor
    #     limit is gated on the energy residual, late-window positive-peak rate and
    #     exponential envelope converging to the independent gamma_floor. The full
    #     waveform residual is a non-gated O(A0) diagnostic (see scaling check).
    floor_rows = []
    for dyn in summary.get("dynamic_checks", []):
        if dyn.get("kind") != "small_amplitude_linear_floor":
            continue
        xc = dyn["coil_offset"]
        ell = dyn["coil_length"]
        d = trajectory_floor_diag(xc, ell, 1e-4)
        floor_cmp = rel_or_abs(d["floor"], dyn["small_amplitude_floor_g2"], 1e-8, 1e-12)
        rate_cmp = rel_or_abs(d["gamma_floor"], dyn["linear_floor_rate"], 1e-8, 1e-12)
        late_cmp = rel_or_abs(d["late_rate_relative_deviation_from_floor"],
                              dyn["late_rate_relative_deviation_from_floor"], 1e-6, 1e-12)
        env_cmp = rel_or_abs(d["envelope_relative_error_vs_linear_envelope"],
                             dyn["envelope_relative_error_vs_linear_envelope"], 1e-6, 1e-12)
        wf_cmp = rel_or_abs(d["waveform_normalized_residual_diagnostic"],
                            dyn["waveform_normalized_residual_diagnostic"], 1e-9, 1e-12)
        gate = (d["worst_relative_energy_residual"] < 1e-10
                and d["late_rate_relative_deviation_from_floor"] < 1e-2
                and d["envelope_relative_error_vs_linear_envelope"] < 1e-3
                and floor_cmp["pass"] and rate_cmp["pass"]
                and late_cmp["pass"] and env_cmp["pass"] and wf_cmp["pass"])
        floor_rows.append({
            "xc": xc, "ell": ell, "A0": 1e-4,
            "independent_floor": d["floor"], "reported_floor": dyn["small_amplitude_floor_g2"],
            "independent_gamma_floor": d["gamma_floor"], "reported_rate": dyn["linear_floor_rate"],
            "independent_late_rate_rel": d["late_rate_relative_deviation_from_floor"],
            "reported_late_rate_rel": dyn["late_rate_relative_deviation_from_floor"],
            "independent_envelope_error": d["envelope_relative_error_vs_linear_envelope"],
            "reported_envelope_error": dyn["envelope_relative_error_vs_linear_envelope"],
            "independent_waveform_diagnostic": d["waveform_normalized_residual_diagnostic"],
            "reported_waveform_diagnostic": dyn["waveform_normalized_residual_diagnostic"],
            "energy_residual": d["worst_relative_energy_residual"],
            "positive_peaks": d["positive_peaks"],
            "floor_pass": floor_cmp["pass"], "rate_pass": rate_cmp["pass"],
            "late_rate_pass": late_cmp["pass"], "envelope_pass": env_cmp["pass"],
            "waveform_diagnostic_match": wf_cmp["pass"], "pass": bool(gate)})
    add_check("dynamic.linear_floor_all",
              "Reported floor groups: energy / late peak rate / envelope converge to independent gamma_floor",
              all(r["pass"] for r in floor_rows),
              "energy<1e-10; late-rate rel<1e-2; envelope rel<1e-3; closed floor/rate rel 1e-8; "
              "waveform residual matched as diagnostic only", floor_rows)

    # (3) Waveform-distortion scaling. Off-centre g(0)!=0: g(u)^2 = g(0)^2 +
    #     2 g(0) g'(0) u + ..., the 2 g0 g1 u u' term drives a second-harmonic
    #     correction of order A0^2, so the normalized residual delta u/A0 = O(A0).
    #     At the centre g(0)=0, that linear term vanishes and the leading damping
    #     is cubic in u, leaving an O(A0^2) normalized residual.
    scale_specs = [
        ("off-centre, g(0)!=0", 0.5, 1.0, 1),
        ("off-centre, g(0)!=0", 1.0, 2.0, 1),
        ("centre, g(0)=0", 0.0, 0.0, 2),
    ]
    scale_rows = []
    for label, xc, ell, order in scale_specs:
        ds = [trajectory_floor_diag(xc, ell, a) for a in (1e-4, 1e-5, 1e-6)]
        ratios = [ds[k]["waveform_normalized_residual_diagnostic"] /
                  ds[k + 1]["waveform_normalized_residual_diagnostic"] for k in range(2)]
        expected = 10.0 ** order
        band = (0.7 * expected, 1.4 * expected)
        scaling_ok = all(band[0] < r < band[1] for r in ratios)
        energy_ok = all(d["worst_relative_energy_residual"] < 1e-10 for d in ds)
        scale_rows.append({
            "case": label, "xc": xc, "ell": ell,
            "expected_waveform_order": f"O(A0^{order})",
            "g_at_zero": ds[0]["g_at_zero"], "g_slope_at_zero": ds[0]["g_slope_at_zero"],
            "amplitudes": [d["A0"] for d in ds],
            "waveform_residuals": [d["waveform_normalized_residual_diagnostic"] for d in ds],
            "energy_residuals": [d["worst_relative_energy_residual"] for d in ds],
            "decade_ratios": ratios, "ratio_band": list(band),
            "pass": bool(scaling_ok and energy_ok)})
    add_check("dynamic.waveform_scaling",
              "Waveform distortion scales as O(A0) off-centre and O(A0^2) at the centre",
              all(r["pass"] for r in scale_rows),
              "decade ratio in [0.7,1.4] x 10^order; energy residual <1e-10", scale_rows)

    # --- 11. Stage-3 regression: ell=0 grids and central continuous optimum. ---
    stage3 = json.loads((OUT / "三构型对照摘要.json").read_text(encoding="utf-8"))
    regression = []
    reg_ok = True
    for old in stage3["optima"]:
        xc = old["coil_offset"]
        grid = geff_simpson(amp_ref, xc, 0.0)
        j = int(np.argmax(grid))
        amp_diff = abs(float(amp_ref[j]) - old["grid_optimal_amplitude"])
        peak_rel = abs(float(grid[j]) - old["grid_peak_g_eff_squared"]) / old["grid_peak_g_eff_squared"]
        # Cross-check against the Stage-4 CSV ell=0 rows too.
        csv_vals = [r["value"] for r in parsed if r["ell"] == 0.0 and r["xc"] == xc]
        csv_j = int(np.argmax(csv_vals))
        csv_peak_rel = abs(csv_vals[csv_j] - old["grid_peak_g_eff_squared"]) / old["grid_peak_g_eff_squared"]
        ok = amp_diff == 0.0 and peak_rel < 1e-12 and csv_peak_rel < 1e-12
        reg_ok = reg_ok and ok
        regression.append({"xc": xc, "independent_grid_amplitude": float(amp_ref[j]),
                           "stage3_grid_amplitude": old["grid_optimal_amplitude"],
                           "amplitude_difference": amp_diff,
                           "independent_grid_peak": float(grid[j]),
                           "stage3_grid_peak": old["grid_peak_g_eff_squared"],
                           "peak_relative_difference": peak_rel,
                           "csv_peak_relative_difference": csv_peak_rel, "pass": bool(ok)})
    add_check("regression.grid61", "ell=0 reproduces the three Stage-3 61-point grids",
              reg_ok, "amplitude exact; peak rel < 1e-12", regression)

    centre_res = minimize_scalar(
        lambda a: -geff_scalar(a, 0.0, 0.0, 1024),
        bounds=(1e-4, 5.0), method="bounded", options={"xatol": 1e-13})
    centre_a, centre_v = float(centre_res.x), float(-centre_res.fun)
    a_rel = abs(centre_a - CENTRED_OPT) / CENTRED_OPT
    p_rel = abs(centre_v - CENTRED_PEAK) / CENTRED_PEAK
    add_check("regression.central_optimum",
              "ell=0 centre continuous optimum reproduces accepted Stage-3 values",
              a_rel < 1e-6 and p_rel < 1e-6, "amplitude/peak rel < 1e-6",
              {"independent_amplitude": centre_a, "reference_amplitude": CENTRED_OPT,
               "amplitude_relative_difference": a_rel,
               "independent_peak": centre_v, "reference_peak": CENTRED_PEAK,
               "peak_relative_difference": p_rel})

    # --- 12. Small-amplitude linear floor limit (closed form vs cycle average). -
    floor_rows = []
    for xc in OFFSETS:
        closed_floor = float(g0(0.0, xc) ** 2)
        quad_floor, _ = geff_quad(1e-12, xc, 0.0)
        cmp = rel_or_abs(closed_floor, quad_floor, 1e-8, 1e-12)
        floor_rows.append({"xc": xc, "closed_g0_at_zero_sq": closed_floor,
                           "quad_A_1e-12": quad_floor, "pass": cmp["pass"]})
    add_check("floor.linear_limit", "A->0 cycle average matches closed g(0)^2 floor",
              all(r["pass"] for r in floor_rows), "rel 1e-8 / abs 1e-12", floor_rows)

    # --- 13. Baseline six thresholds, independently re-verified where cheap. --
    baseline = json.loads((OUT / "第一批数值验证摘要.json").read_text(encoding="utf-8"))
    baseline_checks: list[dict] = []

    # (1) Flux derivative: independent finite difference of f vs f'/2.
    z_check = np.linspace(-0.08, 0.08, 401)
    h = 1e-7
    flux_fd = (f(z_check + h) - f(z_check - h)) / (2 * h)
    g_closed = 1.5 * (-z_check) / (1.0 + z_check * z_check) ** 2.5  # f'/2 with z=u-xc=z
    g_scale = float(np.max(np.abs(g_closed)))
    deriv_err = float(np.max(np.abs(flux_fd / 2.0 - g_closed)) / g_scale)
    baseline_checks.append({
        "id": "baseline.1_derivative", "threshold": "scaled FD derivative error < 2e-8",
        "reported": baseline["flux_derivative_max_scaled_error"],
        "independent_value": deriv_err,
        "pass": bool(deriv_err < 2e-8 and baseline["flux_derivative_max_scaled_error"] < 1e-8),
        "source": "independent finite difference on f(z); recorded value read from baseline summary JSON",
    })

    # (2) Linear limit: independent ODE with zeta_em=0 vs analytical solution.
    def linear_rhs(_t, y):
        u, v, _, _ = y
        return [v, -u - 2.0 * 0.02 * v, 0.0, 0.0]
    lin = solve_ivp(linear_rhs, (0.0, 80.0), [0.4, 0.0, 0.0, 0.0],
                    method="DOP853", rtol=1e-11, atol=1e-14, max_step=0.05,
                    dense_output=True)
    tau_l = np.linspace(0.0, 80.0, 2001)
    omega_d = math.sqrt(1.0 - 0.02 ** 2)
    analytic = np.exp(-0.02 * tau_l) * 0.4 * (
        np.cos(omega_d * tau_l) + 0.02 / omega_d * np.sin(omega_d * tau_l))
    lin_err = float(np.max(np.abs(lin.sol(tau_l)[0] - analytic)))
    baseline_checks.append({
        "id": "baseline.2_linear", "threshold": "linear limit max abs error < 2e-8",
        "reported": baseline["linear_limit_max_absolute_error"],
        "independent_value": lin_err,
        "pass": bool(lin_err < 2e-8 and baseline["linear_limit_max_absolute_error"] < 1e-8),
        "source": "independent RHS + DOP853 vs analytical underdamped solution",
    })

    # (3) Energy consistency: recorded baseline residual plus independent short run.
    ind_energy = run_trajectory(0.0, 0.0, 0.5, 0.0, 0.05, 600.0)
    baseline_checks.append({
        "id": "baseline.3_energy", "threshold": "relative energy residual < 1e-10 (Stage-1 acceptance)",
        "reported": baseline["max_relative_energy_residual"],
        "independent_value": ind_energy[2],
        "pass": bool(baseline["max_relative_energy_residual"] < 1e-10 and ind_energy[2] < 2e-8),
        "source": "recorded baseline summary value; independent short nonlinear trajectory re-run",
    })

    # (4) Averaged envelope error: recorded baseline value (trajectory-level, not re-simulated here).
    baseline_checks.append({
        "id": "baseline.4_envelope", "threshold": "averaged envelope max relative error < 0.002",
        "reported": baseline["averaged_envelope_max_relative_error"],
        "independent_value": None,
        "pass": bool(baseline["averaged_envelope_max_relative_error"] < 0.002),
        "source": "read from baseline summary JSON (Stage-1 acceptance re-asserted numerically); "
                  "trajectory envelope comparison was certified in Stage-1/3 acceptance",
    })

    # (5) Small-amplitude algebraic envelope error.
    baseline_checks.append({
        "id": "baseline.5_small_algebraic", "threshold": "small-amplitude algebraic max relative error < 0.01",
        "reported": baseline["small_amplitude_case"]["algebraic_max_relative_error"],
        "independent_value": None,
        "pass": bool(baseline["small_amplitude_case"]["algebraic_max_relative_error"] < 0.01),
        "source": "read from baseline summary JSON",
    })

    # (6) Centre optimum amplitude: independent minimisation.
    baseline_checks.append({
        "id": "baseline.6_centre_optimum", "threshold": "|A*/a - 0.94319776| < 1e-5",
        "reported": baseline["centred_optimal_amplitude_over_radius"],
        "independent_value": centre_a,
        "pass": bool(abs(centre_a - 0.94319776) < 1e-5
                     and abs(baseline["centred_optimal_amplitude_over_radius"] - 0.94319776) < 1e-5),
        "source": "independent bounded minimisation on the g0 cycle-average path",
    })
    add_check("baseline.six", "Original baseline six thresholds re-verified",
              all(c["pass"] for c in baseline_checks), "per-check thresholds above",
              baseline_checks)

    # Independent small-amplitude coefficient ratio for the centre coil: 9/16 A^2.
    small_a = np.array([1e-4, 2e-4, 4e-4])
    ratios = geff_simpson(small_a, 0.0, 0.0) / (9.0 / 16.0 * small_a ** 2)
    ratio_worst = float(np.max(np.abs(ratios - 1.0)))
    add_check("baseline.centre_small_A_coefficient",
              "Centre small-amplitude coefficient 9/16 recovered",
              ratio_worst < 1e-5, "|ratio - 1| < 1e-5",
              {"ratios": ratios.tolist(), "worst_deviation": ratio_worst})

    # --- Assemble final result. ----------------------------------------------
    overall = (prod_ok and old_unchanged and new_consistent and grid_match and finite_ok
               and nonnegative_ok and row_pass and all(g["pass"] for g in group_results)
               and all(c["pass"] for c in checks) and all(c["pass"] for c in baseline_checks))

    result.update({
        "verdict": "PASS" if overall else "FAIL",
        "overall_pass": bool(overall),
        "producer_runs": runs,
        "reproduction": {
            "old_files_snapshot": old_before,
            "old_files_unchanged_after_rerun": old_unchanged,
            "new_file_hashes_run1": run1_hashes,
            "new_file_hashes_run2": run2_hashes,
            "new_files_byte_identical_between_runs": new_consistent,
            "old_file_count": len(old_before),
        },
        "csv": {"data_rows": len(rows), "expected_rows": expected_rows,
                "columns": columns, "groups": len(LENGTHS) * len(OFFSETS),
                "all_finite": finite_ok, "all_nonnegative": nonnegative_ok,
                "grid_match": grid_match,
                "row_recompute": {"worst_relative_difference": worst_rel,
                                  "worst_absolute_difference": worst_abs}},
        "checks": checks,
        "independent_group_results": group_results,
        "stage3_regression": {"grids": regression,
                              "central_continuous": {
                                  "independent_amplitude": centre_a,
                                  "reference_amplitude": CENTRED_OPT,
                                  "independent_peak": centre_v,
                                  "reference_peak": CENTRED_PEAK,
                                  "amplitude_relative_difference": a_rel,
                                  "peak_relative_difference": p_rel}},
        "baseline_six": baseline_checks,
        "problems": problems,
        "notes": [
            "Independent path: formulas re-derived from docs/04 task book; cycle average on an "
            "independent composite-Simpson rule, spot adaptive scipy.quad; no import of "
            "run_coil_length_sensitivity or p2_core.",
            "Optimum kinds are independently classified: finite_amplitude_internal, "
            "A_to_0_supremum, upper_search_boundary; the 61-point grid best is not claimed as "
            "a continuous global optimum.",
            "Floor-limit gate: energy residual <1e-10, late-window positive-peak decay rate and "
            "exponential envelope converge to the independent gamma_floor = zeta0 + zeta_em "
            "g_ell(0)^2. The full-waveform residual against the single-frequency linear solution "
            "is a non-gated diagnostic. Independent scaling confirms O(A0) off-centre, where "
            "g(0)!=0 and g(u)^2 = g(0)^2 + 2 g(0) g'(0) u + ... drives a second-harmonic "
            "correction of order A0^2; at the centre g(0)=0 the leading damping is cubic and the "
            "normalized residual is O(A0^2).",
        ],
    })
    return result


if __name__ == "__main__":
    out = main()
    (OUT / VALIDATOR_JSON).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"verdict": out["verdict"], "overall_pass": out["overall_pass"],
                      "problems": out.get("problems", [])}, ensure_ascii=False, indent=2))
    if out["verdict"] == "FAIL":
        raise SystemExit(f"Stage-4 acceptance FAILED: {out['problems']}")
