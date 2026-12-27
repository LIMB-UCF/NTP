"""Build the paper and supplement tables from completed experiments without loading checkpoints."""

import argparse
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler, normalize
from threadpoolctl import threadpool_limits

from . import comparisons, eligibility_holdouts, holdout_coverage, holdout_summary


def read_metadata(path):
    """Read trial identities, conditions and timing without loading the spike matrix."""
    fields = ("sample_ids", "texture_codes", "labels", "speeds", "pseudo_forces",
              "trial_numbers", "lengths", "first_spike_eligible", "first_spike_cutoffs")
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key] for key in fields}


def example(processed, spikes, tables):
    """Extract the three illustrated recordings and their one-based spike times."""
    from ntp.data.storage import Packed

    raw, enc = Packed(processed, "processed"), Packed(spikes)
    if not np.array_equal(raw.sample_ids, enc.sample_ids) or str(enc.source_sha256) != raw.digest:
        raise ValueError("The analog and encoded archives do not match")
    signals, events = [], []
    for speed, force in [(20, 0.), (20, 1.5), (40, 1.5)]:
        i, = np.flatnonzero((raw.texture_codes == "032") & (raw.trial_numbers == 1)
                            & (raw.speeds == speed) & (raw.pseudo_forces == force))
        sl = raw.trial(i)
        frame = pd.DataFrame(raw.signals[sl], columns=[f"taxel_{j}" for j in range(1, 10)])
        signals.append(frame.assign(speed=speed, pseudo_force=force, timestamp_s=raw.timestamps[sl]))
        t, taxel = np.nonzero(enc.spikes[enc.trial(i)])
        events.append(pd.DataFrame(dict(speed=speed, pseudo_force=force, timestep_ms=t+1,
                      taxel=taxel+1, trial_length_ms=enc.lengths[i], first_spike_cutoff_ms=enc.first_spike_cutoffs[i])))
    pd.concat(signals).to_csv(tables/"example_signals.csv", index=False)
    pd.concat(events).to_csv(tables/"example_spikes.csv", index=False)


def eligibility(meta, tables):
    """Summarize eligibility by texture and the duration distributions by speed."""
    mask = meta["first_spike_eligible"]
    f = pd.DataFrame(dict(texture=meta["texture_codes"], eligible=mask))
    counts = f.groupby("texture").eligible.agg(eligible="sum", requested="size", coverage="mean")
    counts.to_csv(tables/"eligibility_texture.csv")
    rows = []
    for speed in np.unique(meta["speeds"]):
        group = meta["speeds"] == speed
        for duration, times in (("first_spike", meta["first_spike_cutoffs"][group & mask]),
                                ("full", meta["lengths"][group])):
            rows.append([speed, duration, *np.percentile(times, [50, 25, 75])])
    pd.DataFrame(rows, columns=["speed","input_duration","median","q25","q75"]).to_csv(
        tables/"duration_by_speed.csv", index=False)


def confusions(root, standard, meta, tables):
    """Rank directed errors with ties and pool both directions of the 014 and 015 confusion."""
    codes = np.unique(meta["texture_codes"])
    totals, waves, errors = [], [], []
    matches = {}
    for (model, duration), group in standard.groupby(["model","input_duration"]):
        matrix = np.zeros((len(codes), len(codes)), dtype=int)
        for row in group.itertuples():
            data = comparisons.load_prediction(root, row.run_id)
            ids = data["indices"]
            keep = meta["first_spike_eligible"][ids]
            indices = ids[keep]
            np.testing.assert_array_equal(indices, matches.setdefault(row.seed, indices))
            actual = meta["labels"][indices]
            pred = data["predictions"][keep]
            np.add.at(matrix, (actual, pred), 1)
            errors.append([model, duration, row.seed, len(actual), int((actual != pred).sum())])
        denom = matrix.sum(axis=1)
        np.fill_diagonal(matrix, 0)
        cutoff = max(1, np.sort(matrix.ravel())[-3])
        for i, j in zip(*np.where(matrix >= cutoff)):
            totals.append([model,duration,codes[i],codes[j],matrix[i,j],denom[i],100*matrix[i,j]/denom[i]])
        i,j = [list(codes).index(c) for c in ("014","015")]
        n, k = denom[i]+denom[j], matrix[i,j]+matrix[j,i]
        waves.append([model,duration,k,n,100*k/n])
    base = ["model","input_duration"]
    score = ["errors","evaluations","error_pct"]
    pd.DataFrame(totals,columns=base+["actual","predicted"]+score).sort_values(
        base+["errors"], ascending=[True,True,False]).to_csv(tables/"directed_errors.csv",index=False)
    pd.DataFrame(waves,columns=base+score).to_csv(tables/"wave_errors.csv",index=False)
    pd.DataFrame(errors,columns=base+["seed","n","errors"]).to_csv(tables/"errors_by_seed.csv",index=False)


def embeddings(root, standard, meta, tables, refit):
    """Join seed-zero projections to their trial identities or refit them from saved scores."""
    rows = []
    for r in standard.query("seed == 0").sort_values(["model","input_duration"]).itertuples():
        data = comparisons.load_prediction(root, r.run_id)
        ids = data["indices"]
        if refit:
            features = normalize(StandardScaler().fit_transform(data["scores"]))
            xy = TSNE(random_state=0, init="pca", learning_rate="auto", perplexity=30).fit_transform(features)
        else:
            with np.load(root/"embeddings"/(r.run_id+".npz")) as cached:
                np.testing.assert_array_equal(meta["sample_ids"][ids], cached["sample_ids"])
                xy = cached["embedding"]
        f = pd.DataFrame({k:meta[k][ids] for k in ("texture_codes","speeds","pseudo_forces")})
        rows.append(f.assign(model=r.model,input_duration=r.input_duration,x=xy[:,0],y=xy[:,1]))
    pd.concat(rows).to_csv(tables/"tsne_embeddings.csv", index=False)


def main():
    """Collect reported experiments and derive per-seed results using the saved run identifiers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--tables", type=Path, default=Path("results/tables"))
    parser.add_argument("--spikes", type=Path, default=Path("data/spikes.npz"))
    parser.add_argument("--processed", type=Path)
    parser.add_argument("--tsne", choices=["skip","saved","fit"], default="skip")
    args = parser.parse_args()
    root, tables = args.results, args.tables
    sources = root/"summaries"
    if tables.resolve() in (sources.resolve(), (sources/"secondary").resolve()):
        parser.error("Choose an output directory separate from the original summaries")
    tables.mkdir(parents=True,exist_ok=True)
    meta = read_metadata(args.spikes)
    for name in ("windows","ann_confirmation","ann_lr","gru_tuning","repeated","holdout","combinations","widths"):
        copyfile(sources/(name+".csv"), tables/(name+".csv"))
    for name in ("prefix_curves","prefix_thresholds","first_spike_transfer","perturbations"):
        copyfile(sources/"secondary"/(name+".csv"), tables/(name+".csv"))
    for name in ("repeated_validation.csv","first_spike.json","load_cell.csv","dataset.json"):
        if (sources/name).is_file():
            copyfile(sources/name, tables/name)
    standard = pd.read_csv(tables/"repeated.csv")
    if len(standard) != 40 or standard.duplicated(["model","input_duration","seed"]).any():
        raise ValueError("Expected 40 unique standard runs")
    curves = []
    for row in standard.itertuples():
        history = pd.read_csv(root/"runs"/row.run_id/"history.csv")
        curves.append(history.assign(model=row.model, input_duration=row.input_duration, seed=row.seed))
    pd.concat(curves).to_csv(tables/"learning_curves.csv",index=False)
    if args.processed:
        example(args.processed,args.spikes,tables)
    eligibility(meta,tables)
    holdout_coverage.summarize(args.spikes,tables)
    holdout_summary.summarize(tables)
    eligibility_holdouts.summarize(root,tables,args.spikes)
    confusions(root,standard,meta,tables)
    pairs, workload = comparisons.matched_statistics(root,standard,meta)
    pairs.to_csv(tables/"paired_accuracy.csv",index=False)
    workload.to_csv(tables/"matched_workload.csv",index=False)
    comparisons.standard_summary(tables)
    comparisons.generalization_summary(tables)
    comparisons.workload_summary(tables)
    comparisons.secondary_summaries(tables)
    with threadpool_limits(limits=1):
        if args.tsne != "skip":
            embeddings(root,standard,meta,tables,args.tsne == "fit")
        probes = comparisons.probe_statistics(root,standard,meta)
    probes.to_csv(tables/"matched_probes.csv",index=False)
    comparisons.probe_summary(tables)
    print(f"Saved paper tables in {tables}")


if __name__ == "__main__":
    main()
