"""
evaluation/run_all.py
---------------------
Chay toan bo evaluation pipeline cua Ni 3 (Son).
Nhanh feat/evaluation — CN 22/11

Thu tu:
  1. compute_all_metrics.py   — tinh metrics v2, 3 seeds x 2 models x 6 datasets
  2. error_analysis.py        — phan tich sai so, xuat error_list_for_ni1.csv
  3. inference_pipeline.py    — demo luong xu ly (TeencodeNormalizer -> pyvi -> PhoBERT)
"""

import os
import subprocess
import sys

BASE = os.path.dirname(os.path.abspath(__file__))

SCRIPTS = [
    os.path.join(BASE, "01_metrics", "compute_all_metrics.py"),
    os.path.join(BASE, "02_error_analysis", "error_analysis.py"),
    os.path.join(BASE, "03_inference_pipeline", "inference_pipeline.py"),
]

if __name__ == "__main__":
    print("=" * 65)
    print("  RUN ALL — Evaluation Pipeline (Ni 3 / Son)")
    print("=" * 65)
    for script in SCRIPTS:
        print(f"\n>>> Chay: {os.path.basename(script)}")
        print("-" * 50)
        result = subprocess.run(
            [sys.executable, script],
            capture_output=False,
        )
        if result.returncode != 0:
            print(f"  [ERROR] Script {script} ket thuc voi ma loi {result.returncode}")
        else:
            print(f"  [OK] {os.path.basename(script)} hoan thanh.")

    print("\n" + "=" * 65)
    print("  HOAN THANH TOAN BO EVALUATION!")
    print("  Ket qua:")
    print("    evaluation/01_metrics/     <- metrics, charts")
    print("    evaluation/02_error_analysis/ <- error lists, charts")
    print("    evaluation/03_inference_pipeline/ <- pipeline demo")
    print("=" * 65)
