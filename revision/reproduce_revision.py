"""Run reconstructed revision; full baseline runs in an isolated copy."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import importlib.metadata

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--relu", action="store_true", help="Run additional ReLU LOSO grid")
    parser.add_argument("--core", action="store_true", help="Also regenerate baseline core in isolated copy")
    parser.add_argument("--full", action="store_true", help="Also regenerate all original experiments in isolated copy")
    args = parser.parse_args()
    env = dict(os.environ, MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    run_root = ROOT / "results" / "revision" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_root.mkdir(parents=True)
    versions = {name: importlib.metadata.version(name) for name in
        ("numpy", "scipy", "pandas", "scikit-learn", "cvxpy", "osqp", "control", "pytest")}
    info = dict(python=sys.version, platform=platform.platform(), machine=platform.machine(),
                versions=versions, status="RUNNING", configuration=vars(args))
    def save():
        (run_root / "environment.json").write_text(json.dumps(info, indent=2) + "\n")
    save()
    print("Run directory:", run_root, flush=True)

    def run(name, commands, cwd=ROOT):
        with (run_root / (name + ".log")).open("w") as fh:
            proc = subprocess.Popen([sys.executable, *commands], cwd=cwd, env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, bufsize=1)
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="", flush=True)
                fh.write(line)
            status = proc.wait()
            if status:
                raise subprocess.CalledProcessError(status, commands)

    try:
        run("tests", ["-m", "pytest", "-q"])
        run("observer", ["-m", "revision.verify_observer", "--out", str(run_root / "observer.json")])
        run("preview", ["-m", "revision.preview_demo", "--out", str(run_root / "preview.json")])
        run("grouped", ["-m", "revision.compare_ml_grouped", "--out", str(run_root / "grouped")]
            + (["--relu"] if args.relu else []))
        if args.core or args.full:
            copy = run_root / "baseline_reproduction"
            copy.mkdir()
            for name in ("src", "experiments", "data", "tests", "revision"):
                shutil.copytree(ROOT / name, copy / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            shutil.copy2(ROOT / "reproduce.py", copy / "reproduce.py")
            run("baseline", ["reproduce.py"] + (["--full"] if args.full else []), cwd=copy)
        info["status"] = "PASS"
    except BaseException:
        info["status"] = "FAILED"
        raise
    finally:
        save()
    print("Reconstructed revision PASS:", run_root)


if __name__ == "__main__":
    main()
