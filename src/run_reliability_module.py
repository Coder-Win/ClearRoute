"""Run module in dependency order."""
import subprocess, sys
from pathlib import Path
root=Path(__file__).resolve().parent
for name in ["conformal_calibration.py","reliability_gate.py","treeshap_analysis.py","traditional_hbdm_baseline.py","iowa_transfer_eval.py"]:
    print(f"\n>>> Running {name}")
    subprocess.run([sys.executable,str(root/name)],check=True)
