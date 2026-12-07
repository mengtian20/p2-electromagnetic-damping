"""Merge the sharded V3 trajectory runs written by run_rl_circuit_sensitivity.py.

Each shard writes RL代表轨迹摘要_shard{i}of{N}.csv and
RL代表轨迹峰值_shard{i}of{N}.csv with a deterministic subset of the six
(geometry, x_c) groups. This script concatenates them in canonical order, asserts
that the union is exactly the expected 96 runs with unique coordinates, and writes
the two production CSVs. It does not integrate anything and does not re-run physics.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "数值结果"

RUN_KEYS = ("beta", "eta", "coil_offset", "zeta0", "lambda", "a0")
PEAK_KEYS = ("beta", "eta", "coil_offset", "zeta0", "lambda", "a0", "peak_index")


def read(path):
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


def main(total):
    run_rows, peak_rows = [], []
    run_header = peak_header = None
    for index in range(total):
        rp = OUT / f"RL代表轨迹摘要_shard{index}of{total}.csv"
        pp = OUT / f"RL代表轨迹峰值_shard{index}of{total}.csv"
        if not rp.is_file() or not pp.is_file():
            raise SystemExit(f"missing shard {index}: {rp.name} / {pp.name}")
        h, rows = read(rp)
        run_header = run_header or h
        if h != run_header:
            raise SystemExit(f"shard {index} run header differs")
        run_rows += rows
        h2, rows2 = read(pp)
        peak_header = peak_header or h2
        if h2 != peak_header:
            raise SystemExit(f"shard {index} peak header differs")
        peak_rows += rows2

    def key_r(r):
        return (float(r["beta"]), float(r["eta"]), float(r["coil_offset"]),
                float(r["zeta0"]), float(r["lambda"]), float(r["a0"]))

    def key_p(r):
        return key_r(r) + (int(r["peak_index"]),)

    run_rows.sort(key=key_r)
    peak_rows.sort(key=key_p)

    if len(run_rows) != 96:
        raise SystemExit(f"merged run count {len(run_rows)} != 96")
    if len({key_r(r) for r in run_rows}) != 96:
        raise SystemExit("duplicate run coordinates after merge")
    if len({key_p(p) for p in peak_rows}) != len(peak_rows):
        raise SystemExit("duplicate peak rows after merge")

    counts = {key_r(r): int(r["peak_count"]) for r in run_rows}
    seen = {}
    for p in peak_rows:
        seen[key_r(p)] = seen.get(key_r(p), 0) + 1
    bad = [(k, counts[k], seen.get(k, 0)) for k in counts if seen.get(k, 0) != counts[k]]
    if bad:
        raise SystemExit(f"peak counts disagree with metadata: {bad[:5]}")

    with (OUT / "RL代表轨迹摘要.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(run_header)
        for r in run_rows:
            writer.writerow([r[h] for h in run_header])
    with (OUT / "RL代表轨迹峰值.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(peak_header)
        for p in peak_rows:
            writer.writerow([p[h] for h in peak_header])

    print(json.dumps({"merged_runs": len(run_rows), "merged_peaks": len(peak_rows),
                      "shards": total}, ensure_ascii=False))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 6)
