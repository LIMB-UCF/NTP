"""Write resolved training lists for validation searches and the four frozen experiments."""

import argparse
from pathlib import Path
import json

from ntp.config import Config
from ntp.experiments.jobs import expand
from ntp.data.storage import atomic_json


def main():
    """Expand each study design and optionally produce a list for each individual job."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selected", type=Path, default=Path("experiments/selected.json"))
    parser.add_argument("--output", type=Path, default=Path("jobs"))
    parser.add_argument("--parts", action="store_true")
    parser.add_argument("--reported-holdouts",action="store_true",
                        help="Also write the 215 completed holdout configurations for the reported subset.")
    args = parser.parse_args()
    folder = Path("experiments")
    selected = json.loads(args.selected.read_text())
    if set(selected) != {f"{m}:{d}" for m in ("snn","tsnn","ann","gru") for d in ("full","first_spike")}:
        parser.error("Specify all eight selected configurations")
    searches = json.loads((folder/"validation.json").read_text())
    plans = {name: [Config.from_dict(c).to_dict() for c in cases] for name,cases in searches.items()}
    for name, spec in (("repeated","repeated_seeds"),("holdout","holdout"),
                       ("combinations","combination_holdout"),("widths","width_ablation")):
        plans[name] = expand(json.loads((folder/(spec+".json")).read_text()),selected)
    for name, jobs in plans.items():
        target = args.output/name
        atomic_json(target/"all.json", jobs)
        if name == "holdout" and args.reported_holdouts:
            completed = [j for j in jobs if not (j["model"] == "gru" and j["input_duration"] == "full"
                         and j["seed"] == 2 and j["split"].endswith("holdout_pseudo_force-1.5_seed-2.npz"))]
            if len(completed) != 215:
                raise ValueError("The reported subset requires the original 216-job study design")
            atomic_json(target/"reported.json", completed)
            print("Reported holdouts exclude the failed full GRU seed 2 at 1.5 Δmm")
        if args.parts:
            for i, job in enumerate(jobs,1):
                atomic_json(target/f"part-{i}.json",[job])
        print(name,len(jobs))


if __name__ == "__main__":
    main()
