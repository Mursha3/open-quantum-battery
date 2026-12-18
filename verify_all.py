"""
One-command reproducibility verifier for the Open Quantum Battery project (Rounds 1–6).

Runs:
  1. All 6 unittest suites (`test_validator.py` .. `test_validator_round6.py`).
  2. CSV integrity checks across `experiments.csv` .. `experiments_round6.csv`
     (non-empty, validated == True, First-Law error < 1e-5 on R4–R6, Spohn Sigma >= -1e-6 on R5–R6).
  3. Presence & non-zero size check for required reports, figures, and repository metadata files.

Designed to complete in under 60 seconds. Exits 0 only if every check passes.
"""

from __future__ import annotations

import csv
import os
import sys
import time
import unittest

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

TEST_MODULES = [
    "test_validator",
    "test_validator_round2",
    "test_validator_round3",
    "test_validator_round4",
    "test_validator_round5",
    "test_validator_round6",
]

CSV_SPECS = [
    ("experiments.csv", False, False),
    ("experiments_round2.csv", False, False),
    ("experiments_round3.csv", False, False),
    ("experiments_round4.csv", True, False),
    ("experiments_round5.csv", True, True),
    ("experiments_round6.csv", True, True),
]

REQUIRED_FILES = [
    "README.md",
    "LICENSE",
    "CITATION.cff",
    "requirements.txt",
    "REPORT.md",
    "REPORT_ROUND2.md",
    "REPORT_ROUND3.md",
    "REPORT_ROUND4.md",
    "REPORT_ROUND5.md",
    "REPORT_ROUND6.md",
    "best_vs_baseline.png",
    "scaling_quantum_advantage.png",
    "robustness_comparison.png",
    "phase_diagram_robustness.png",
    "leaky_dfs_stabilization.png",
    "dicke_battery_scaling.png",
    "r4_switching_and_me_audit.png",
    "r4_gap_imperfections.png",
    "r4_scaling_topologies.png",
    "r5_finite_T_and_1f_noise.png",
    "r5_full_cycle_eta_RT.png",
    "r5_pareto_crossover.png",
    "r6_fair_discharge_and_rtn.png",
]


def main() -> int:
    t0 = time.perf_counter()
    os.chdir(PROJECT_DIR)
    ok_all = True

    print("=== 1/3 Unit Test Suites (Rounds 1–6) ===")
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for mod in TEST_MODULES:
        suite.addTests(loader.loadTestsFromName(mod))
    runner = unittest.TextTestRunner(verbosity=1)
    res = runner.run(suite)
    if not res.wasSuccessful():
        ok_all = False
    print(f"Unit tests: {res.testsRun} run, {len(res.failures)} failures, {len(res.errors)} errors")

    print("\n=== 2/3 Experiment CSV Integrity Audit ===")
    for fname, check_fl, check_sig in CSV_SPECS:
        path = os.path.join(PROJECT_DIR, fname)
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            print(f"  [FAIL] {fname}: missing or empty")
            ok_all = False
            continue
        with open(path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            print(f"  [FAIL] {fname}: 0 data rows")
            ok_all = False
            continue
        bad_val = sum(1 for r in rows if r.get("validated") != "True")
        msg = f"  [{'OK' if bad_val == 0 else 'FAIL'}] {fname:24s}: {len(rows):3d} rows, unvalidated={bad_val}"
        if bad_val > 0:
            ok_all = False
        if check_fl:
            max_fl = max(float(r["first_law_err"]) for r in rows)
            msg += f", max_first_law_err={max_fl:.2e}"
            if max_fl >= 1e-5:
                ok_all = False
                msg += " [FAIL]"
        if check_sig:
            vals = [float(r["Sigma_second_law"]) for r in rows if r.get("Sigma_second_law", "") != ""]
            min_sig = min(vals) if vals else 0.0
            msg += f", min_Sigma={min_sig:.4f}"
            if min_sig < -1e-6:
                ok_all = False
                msg += " [FAIL]"
        print(msg)

    print("\n=== 3/3 Required Files Check ===")
    missing = []
    for rel in REQUIRED_FILES:
        p = os.path.join(PROJECT_DIR, rel)
        if not os.path.exists(p) or os.path.getsize(p) == 0:
            missing.append(rel)
    if missing:
        ok_all = False
        print(f"  [FAIL] Missing or empty files: {missing}")
    else:
        print(f"  [OK] All {len(REQUIRED_FILES)} required reports, figures, and repository files present.")

    elapsed = time.perf_counter() - t0
    print(f"\nElapsed: {elapsed:.2f}s | Overall status: {'PASS' if ok_all else 'FAIL'}")
    if elapsed >= 60.0:
        print("  [WARN] Verification exceeded 60s target.")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
