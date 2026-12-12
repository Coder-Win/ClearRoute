"""Master runner for Module 6: Reliability & Factor Analysis (+ Journal Addendum)."""

import subprocess
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent

SCRIPTS = [
    "conformal_calibration.py",
    "reliability_gate.py",
    "treeshap_analysis.py",
    "traditional_hbdm_baseline.py",
    "iowa_transfer_eval.py",
    "reliability_addendum.py",
]


def main() -> None:
    for script in SCRIPTS:
        script_path = SRC_DIR / script
        print(f"\n>>> Running {script}")
        result = subprocess.run([sys.executable, str(script_path)], check=False)
        if result.returncode != 0:
            raise SystemExit(f"[ERROR] {script} exited with code {result.returncode}")


if __name__ == "__main__":
    main()