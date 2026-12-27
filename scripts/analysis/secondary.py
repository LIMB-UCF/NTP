"""Evaluate decision deadlines, first-spike transfer and perturbations for the standard runs."""

import argparse
from pathlib import Path
import subprocess
import sys

import pandas as pd

from .summarize_secondary import GRID


def main():
    """Run the specified analyses sequentially on one device and summarize the saved outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--authorize-test", required=True, action="store_true")
    parser.add_argument("--only", choices=["deadlines","transfer","perturbations"])
    args = parser.parse_args()
    frame = pd.read_csv("results/summaries/repeated.csv")
    if len(frame) != 40 or frame.duplicated(["model","input_duration","seed"]).any():
        parser.error("Expected the 40 standard results")
    frame["path"] = [str(Path("results/runs")/rid) for rid in frame.run_id]
    base = [sys.executable, "-m"]
    flags = ["--authorize-test", "--device", args.device, "--runs"]
    if args.only in (None, "deadlines"):
        subprocess.run(base+["scripts.analysis.latency"]+flags+list(frame.path)+["--eligible-only"],check=True)
    if args.only in (None, "transfer"):
        full = frame.loc[frame.input_duration == "full","path"]
        subprocess.run(base+["scripts.analysis.first_spike_eval"]+flags+list(full),check=True)
    if args.only in (None, "perturbations"):
        paths = frame.loc[frame.seed == 0,"path"]
        for mode, amounts in GRID.items():
            for value in amounts:
                for seed in range(3):
                    subprocess.run(base+["scripts.analysis.perturbation_analysis"]+flags+list(paths)+[
                        "--mode",mode,"--magnitude",str(value),"--noise-seed",str(seed)],check=True)
    subprocess.run(base+["scripts.analysis.summarize_secondary"],check=True)


if __name__ == "__main__":
    main()
