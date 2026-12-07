"""Independent Stage-1 numerical acceptance runner.

Uses subprocess to rerun the producer scripts, checks working-file hashes, reads the
CSV independently, and uses scipy.integrate.quad rather than the producer's Gauss-
Legendre implementation for sampled cycle averages.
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
from scipy.integrate import quad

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


def hashes(names):
    return {
        name: hashlib.sha256((OUT / name).read_bytes()).hexdigest()
        for name in names
    }


def run_script(name):
    env = os.environ.copy()
    env["PYTHONPYCACHEPREFIX"] = str(Path(os.environ["TEMP"]) / "p2-stage1-acceptance-pycache")
    result = subprocess.run([str(PY), str(CODE / name)], cwd=CODE, env=env, capture_output=True)
    return {
        "script": name,
        "exit_code": result.returncode,
        "stdout_bytes": len(result.stdout),
        "stderr_bytes": len(result.stderr),
        "stderr_tail": result.stderr.decode("utf-8", errors="replace")[-1000:],
    }


def geff_quad(amplitude, offset):
    def integrand(theta):
        z = offset - amplitude * math.cos(theta)
        g = 1.5 * z / (1.0 + z * z) ** 2.5
        return g * g * math.sin(theta) ** 2
    value, error = quad(integrand, 0.0, 2.0 * math.pi, epsrel=2e-11, epsabs=1e-13, limit=500)
    return value / math.pi, error / math.pi


before = hashes(BASELINE_FILES + SCAN_FILES)
scan_run = run_script("run_position_amplitude_scan.py")
baseline_run = run_script("run_baseline.py")
after = hashes(BASELINE_FILES + SCAN_FILES)
assert scan_run["exit_code"] == 0, scan_run
assert baseline_run["exit_code"] == 0, baseline_run
assert before == after, "One or more result files changed after independent rerun"

with (OUT / "位置振幅扫描.csv").open("r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    assert reader.fieldnames == ["coil_offset", "amplitude", "g_eff_squared"]
    rows = list(reader)
assert len(rows) == 549, len(rows)
values = np.array([[float(r["coil_offset"]), float(r["amplitude"]), float(r["g_eff_squared"])] for r in rows])
assert np.isfinite(values).all()
assert (values[:, 2] >= 0).all()

lookup = {(float(r["coil_offset"]), float(r["amplitude"])): float(r["g_eff_squared"]) for r in rows}
samples = []
for offset in [0.0, 0.25, 0.5, 1.0, 2.0]:
    for target in [0.01, 0.1, 0.943197759965525, 3.0]:
        matching = [a for xc, a in lookup if xc == offset]
        amplitude = min(matching, key=lambda a: abs(math.log(a / target)))
        expected = lookup[(offset, amplitude)]
        measured, quad_error = geff_quad(amplitude, offset)
        relative = abs(measured - expected) / abs(expected)
        samples.append({
            "coil_offset": offset, "amplitude": amplitude,
            "csv": expected, "independent_quad": measured,
            "relative_difference": relative, "quad_absolute_error_estimate": quad_error,
        })
worst_quad = max(s["relative_difference"] for s in samples)
assert worst_quad < 1e-8, worst_quad

summary = json.loads((OUT / "位置振幅扫描摘要.json").read_text(encoding="utf-8"))
assert summary["grid"]["points"] == 549
assert summary["grid"]["nan_count"] == 0
assert summary["quadrature_order_check"]["max_relative_difference_128_vs_512"] < 1e-8
centre = next(o for o in summary["optima"] if o["coil_offset"] == 0.0)
assert abs(centre["optimal_amplitude"] - 0.943197759965525) < 1e-5
assert abs(centre["optimal_g_eff_squared"] - 0.11529453117484201) / 0.11529453117484201 < 1e-8
half = next(o for o in summary["optima"] if o["coil_offset"] == 0.5)
assert half["is_boundary_maximum"] and half["optimal_amplitude"] == 0.0
assert summary["full_integration"]["worst_relative_energy_residual"] < 1e-9
assert summary["envelope_comparison"]["runs_with_comparison"] >= 6
assert summary["small_amplitude_benchmark"]["algebraic_max_relative_error"] < 0.01
for offset in [2.0, 3.0]:
    row = next(o for o in summary["optima"] if o["coil_offset"] == offset)
    assert not row["optimum_inside_scan_window"]

baseline = json.loads((OUT / "第一批数值验证摘要.json").read_text(encoding="utf-8"))
assert baseline["flux_derivative_max_scaled_error"] < 1e-8
assert baseline["linear_limit_max_absolute_error"] < 1e-8
assert baseline["max_relative_energy_residual"] < 1e-10
assert baseline["averaged_envelope_max_relative_error"] < 0.002
assert baseline["small_amplitude_case"]["algebraic_max_relative_error"] < 0.01
assert abs(baseline["centred_optimal_amplitude_over_radius"] - 0.94319776) < 1e-5

result = {
    "verdict": "PASS",
    "producer_runs": [scan_run, baseline_run],
    "all_12_result_files_byte_identical": True,
    "csv_data_rows": len(rows),
    "csv_all_finite_nonnegative": True,
    "independent_quad_samples": len(samples),
    "independent_quad_worst_relative_difference": worst_quad,
    "producer_grid_order_max_relative_difference": summary["quadrature_order_check"]["max_relative_difference_128_vs_512"],
    "worst_full_integration_energy_residual": summary["full_integration"]["worst_relative_energy_residual"],
    "worst_averaged_envelope_relative_error": summary["envelope_comparison"]["worst_averaged_envelope_max_relative_error"],
    "small_amplitude_algebraic_error": summary["small_amplitude_benchmark"]["algebraic_max_relative_error"],
    "centre_optimum": centre,
    "classification_caveat": "R2 comparisons describe the selected finite envelope windows only; they are not proofs of asymptotic laws.",
    "quad_samples": samples,
}
(OUT / "阶段1独立复验.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in result.items() if k != "quad_samples"}, ensure_ascii=False, indent=2))
