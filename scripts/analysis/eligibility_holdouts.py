"""Summarize full-input predictions by first-spike eligibility and pseudo-force."""
from pathlib import Path
from .comparisons import prediction_path
import numpy as np
import pandas as pd


def summarize(archive, tables, metadata):
    """Reproduce both reported populations and isolate the remaining test trials."""
    runs = pd.read_csv(tables / "holdout.csv")
    with np.load(metadata) as meta:
        labels = meta["labels"]
        eligible = meta["first_spike_eligible"].astype(bool)
        texture = meta['texture_codes']
        code = np.unique(texture)
        np.testing.assert_array_equal(code[labels], texture)
        levels = meta["pseudo_forces"]
    rows, errors = [], []
    use = runs.query("split_kind == 'pseudo_force' and input_duration == 'full'")
    for row in use.itertuples():
        with np.load(prediction_path(archive,row.run_id)) as pred:
            idx = pred["indices"]
            predictions = pred['predictions']
            correct = predictions == labels[idx]
        mask = eligible[idx]
        np.testing.assert_array_equal(np.sort(idx), np.flatnonzero(levels == row.holdout_value))
        np.testing.assert_allclose([100 * correct.mean(), 100 * correct[mask].mean()],
                                   [row.accuracy, row.eligible_accuracy])
        for actual in np.unique(texture[idx][~mask]):
            group = (~mask) & (texture[idx] == actual)
            errors.append([row.model, row.holdout_value, row.seed, actual, group.sum(),
                           (~correct[group]).sum(), *[(code[predictions[group]] == target).sum()
                                                      for target in code]])
        for name, values in [('eligible', correct[mask]), ('ineligible', correct[~mask]), ('all', correct)]:
            rows.append([row.model, row.holdout_value, row.seed, name, len(values), int(values.sum()), 100 * values.mean()])
    df = pd.DataFrame(rows, columns=['model','pseudo_force','seed','group','n','correct','accuracy'])
    stats = df.groupby(['pseudo_force','group','model'])['accuracy'].agg(['mean','std','size'])
    for (force, group, model), n in stats["size"].items():
        if n != 3 and not (model == "gru" and force == 1.5 and n == 2):
            raise ValueError(f"Missing predictions for {model}, {force}, {group}")
    df.to_csv(tables / 'eligibility_holdouts.csv',index=False)
    details = pd.DataFrame(errors, columns=['model','pseudo_force','seed','texture','n','errors',
                                             *[f'pred_{target}' for target in code]])
    details.to_csv(tables / 'ineligible_predictions.csv', index=False)
    flat = details.query("texture == '000' and pseudo_force in [0, 1.5]").copy()
    keys = ["model","pseudo_force","seed"]
    totals = details.groupby(keys).errors.sum().rename("ineligible_errors")
    flat = flat.join(totals,on=keys)
    flat.to_csv(tables/"flat_by_seed.csv", index=False)
    grouped = flat.groupby(["model","pseudo_force"])[["n","errors","ineligible_errors"]].sum()
    grouped["flat_error_pct"] = 100*grouped.errors/grouped.n
    grouped["share_of_errors_pct"] = 100*grouped.errors/grouped.ineligible_errors
    grouped.to_csv(tables/"flat_summary.csv")
