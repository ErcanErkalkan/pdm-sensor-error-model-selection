"""End-to-end rebuild. Reports-only mode uses the supplied, integrity-checked ledgers."""

import argparse, hashlib, os, shutil, subprocess, sys
from pathlib import Path

root = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument(
    "--reports-only",
    action="store_true",
    help="Check distributed files, redraw the exhibits and recompile from the saved CSVs",
)
p.add_argument("--no-tex", action="store_true")
p.add_argument("--workers", type=int, default=2)
args = p.parse_args()
if sys.flags.optimize or os.environ.get("PYTHONOPTIMIZE"):
    raise RuntimeError("Keep assertions enabled.")


def launch(*cmd, cwd=root):
    subprocess.run(cmd, cwd=cwd, check=True)


if args.reports_only:
    for line in (root / "MANIFEST.sha256").read_text().splitlines():
        expected, rel = line.split("  ", 1)
        if rel.startswith(("results/", "code/", "data/")) or rel.endswith(
            (".tex", ".bib")
        ):
            with (root / rel).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError("Input differs from V4 release: " + rel)
    print("Release table and source integrity verified.", flush=True)
    for item in ["figures.py", "graphical.py"]:
        launch(sys.executable, "code/" + item)
else:
    if args.workers < 1:
        p.error("Set --workers to a positive integer")
    (root / "checks").mkdir(exist_ok=True)
    launch(sys.executable, "code/run.py", "--workers", str(args.workers))
launch(sys.executable, "code/check_claims.py")
if not args.no_tex:
    paper = root / "paper"
    if shutil.which("tectonic"):
        launch(
            "tectonic",
            "--keep-logs",
            "--keep-intermediates",
            "main_measurement.tex",
            cwd=paper,
        )
    else:
        latex = [
            "pdflatex",
            "-interaction=nonstopmode",
            "-halt-on-error",
            "main_measurement.tex",
        ]
        launch(*latex, cwd=paper)
        launch("bibtex", "main_measurement", cwd=paper)
        for _ in range(2):
            launch(*latex, cwd=paper)
    log = (paper / "main_measurement.log").read_text(errors="replace")
    blg = (paper / "main_measurement.blg").read_text(errors="replace")
    if any(
        x in log
        for x in [
            "undefined references",
            "undefined citations",
            "Overfull",
            "multiply defined",
            "Missing character:",
        ]
    ) or any(x in blg for x in ["Warning--", "error message"]):
        raise ValueError("Inspect TeX logs.")
    print("Built", paper / "main_measurement.pdf")
