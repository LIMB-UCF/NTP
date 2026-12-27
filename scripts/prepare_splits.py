"""Create the five standard splits and three seeds of each contact holdout."""

import argparse
from pathlib import Path

from ntp.constants import PSEUDO_FORCES, SPEEDS
from ntp.data.splits import create_split, save
from ntp.data.storage import Packed


def partitions():
    """Yield each file stem, random seed, holdout variable and value in the study."""
    for seed in range(5):
        yield f"standard_seed-{seed}", seed, "standard", None
    for seed in range(3):
        for key, values in (("speed", SPEEDS), ("pseudo_force", PSEUDO_FORCES), ("combination", range(5))):
            for value in values:
                yield f"holdout_{key}-{value}_seed-{seed}", seed, key, value


def main():
    """Save the trial indices and their source fingerprint without replacing existing splits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/spikes.npz")
    parser.add_argument("--out", type=Path, default=Path("data/splits"))
    args = parser.parse_args()
    data = Packed(args.data)
    for name, seed, key, value in partitions():
        part = create_split(data, seed, key, value)
        save(data, args.out/(name+".npz"), part, seed, key, value)
        print(name, {k: len(v) for k,v in part.items()})


if __name__ == "__main__":
    main()
