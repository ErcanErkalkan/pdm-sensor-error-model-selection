"""Run from anywhere. Default 2 workers. Use --workers 6 on a workstation."""

import argparse, subprocess, os, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

p = argparse.ArgumentParser()
p.add_argument("--workers", type=int, default=2)
p.add_argument("--prepared", action="store_true")
args = p.parse_args()
os.chdir(Path(__file__).resolve().parent)
os.environ.update(
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    NUMEXPR_NUM_THREADS="1",
)


def launch(cmd):
    subprocess.run([sys.executable, *cmd], check=True)


if not args.prepared:
    launch(["prepare.py"])
    launch(["hydraulic.py"])
jobs = [
    ["experiment.py", ds, str(f)]
    for ds, fs in [
        ("TIME", [3, 4]),
        ("BAL", range(1, 6)),
        ("AI", range(1, 6)),
        ("RIG", range(1, 6)),
    ]
    for f in fs
]
with ThreadPoolExecutor(args.workers) as pool:
    list(pool.map(launch, jobs))
for script in [
    "analyze.py",
    "threshold_check.py",
    "supplement.py",
    "figures.py",
    "graphical.py",
    "verify.py",
]:
    launch([script])
