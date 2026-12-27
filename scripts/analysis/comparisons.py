"""Compare eligible trials, classifier workloads and contact decoding across architectures."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, SplineTransformer, normalize
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits


MODELS = ["snn","tsnn","ann","gru"]
DURATIONS = ["full","first_spike"]

def prediction_path(root,run):
    """Locate test predictions in a training directory or a compact results archive."""
    folder=root/"runs"/run
    return folder/"test.npz" if (folder/"test.npz").exists() else folder/"predictions.npz"

def load_prediction(root, run):
    """Read one compact saved test prediction artifact."""
    with np.load(prediction_path(root,run), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def matched_statistics(root, standard, meta):
    """Calculate paired prediction differences and matched per-trial workload statistics."""
    rows, workload = [], []
    for seed in sorted(standard.seed.unique()):
        for model in MODELS:
            subset = standard[(standard.seed == seed) & (standard.model == model)]
            full, fs = [load_prediction(root, subset[subset.input_duration == d].iloc[0].run_id)
                        for d in DURATIONS]
            mask = meta["first_spike_eligible"][full["indices"]]
            ids = full["indices"][mask]
            if not np.array_equal(ids, fs["indices"]):
                raise ValueError(f"Matched test indices differ: {model}, {seed}")
            y = meta["labels"][ids]
            a, b = full["predictions"][mask] == y, fs["predictions"] == y
            rows.append(dict(model=model, seed=seed, n=len(y),
                full_accuracy=100*a.mean(), fs_accuracy=100*b.mean(),
                difference_pp=100*(b.astype(float)-a).mean(),
                both_correct=int((a & b).sum()), full_only=int((a & ~b).sum()),
                fs_only=int((b & ~a).sum()), both_wrong=int((~a & ~b).sum())))
            for duration, data, idx in (("full", full, mask), ("first_spike", fs, slice(None))):
                record = dict(model=model, input_duration=duration, seed=seed, n=len(y))
                for k in ("effective_duration_ms", "dense_classifier_macs", "valid_dense_macs",
                          "event_synaptic_accumulations", "event_input_dense_macs",
                          "lif_valid_updates", "encoder_updates_effective", "input_spikes"):
                    if k in data:
                        record[k] = float(data[k][idx].mean())
                workload.append(record)
    return pd.DataFrame(rows), pd.DataFrame(workload)


def probe_statistics(root, standard, meta):
    """Run matched stratified probes and exploratory nonlinear duration-only controls."""
    rows = []
    for seed in sorted(standard.seed.unique()):
        selected = standard[standard.seed == seed]
        fs = load_prediction(root, selected[selected.input_duration == "first_spike"].iloc[0].run_id)
        ids = fs["indices"]
        for target in ("speeds", "pseudo_forces"):
            y = np.unique(meta[target][ids], return_inverse=True)[1]
            strata = np.array([f"{a}:{b}" for a, b in zip(meta["labels"][ids], y)])
            folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(ids, strata))
            for duration in DURATIONS:
                dur = meta["lengths" if duration == "full" else "first_spike_cutoffs"][ids, None]
                probe_inputs = [
                    ("duration_linear", dur, make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
                    ("duration_log", np.log(dur), make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
                    ("duration_tree", dur, DecisionTreeClassifier(max_depth=4, min_samples_leaf=40,
                        class_weight="balanced", random_state=0)),
                    ("duration_spline", dur, make_pipeline(SplineTransformer(n_knots=6, degree=3),
                        StandardScaler(), LogisticRegression(max_iter=2000))),
                ]
                for rep, x, estimator in probe_inputs:
                    values = 100*cross_val_score(estimator, x, y, cv=folds, scoring="balanced_accuracy")
                    rows.append(dict(seed=seed, model="duration_only", input_duration=duration,
                        target=target, representation=rep, n=len(ids), mean=values.mean(),
                        fold_sd=values.std(ddof=1), **{f"fold_{i+1}": v for i,v in enumerate(values)}))
                for model in MODELS:
                    run = selected[(selected.model == model) & (selected.input_duration == duration)].iloc[0].run_id
                    data = load_prediction(root, run)
                    mask = meta["first_spike_eligible"][data["indices"]]
                    if not np.array_equal(data["indices"][mask], ids):
                        raise ValueError(f"Probe trial order mismatch: {run}")
                    scores = data["scores"][mask]
                    inputs = [("raw_scores", scores), ("l2_normalized", normalize(scores))]
                    if model == "tsnn":
                        inputs.append(("mean_spike_rate", scores/dur))
                    for rep, x in inputs:
                        values = 100*cross_val_score(make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=2000)), x, y, cv=folds, scoring="balanced_accuracy")
                        rows.append(dict(seed=seed, model=model, input_duration=duration,
                            target=target, representation=rep, n=len(ids), mean=values.mean(),
                            fold_sd=values.std(ddof=1), **{f"fold_{i+1}": v for i,v in enumerate(values)}))
    return pd.DataFrame(rows)


def standard_summary(tables):
    """Report matched, conditional, and all-requested standard accuracy."""
    r=pd.read_csv(tables/"repeated.csv")
    r["all_requested_accuracy"]=r.accuracy*r.coverage
    r["coverage_percent"]=100*r.coverage
    metrics=["accuracy","eligible_accuracy","all_requested_accuracy","coverage_percent","parameters"]
    g=r.groupby(["model","input_duration"])[metrics].agg(["mean","std","count"])
    g.columns=["_".join(x) for x in g.columns]
    g.reset_index().to_csv(tables/"standard_results_summary.csv",index=False)


def generalization_summary(tables):
    """Aggregate successful seeds per held-out level, then weight levels equally."""
    h=pd.read_csv(tables/"holdout.csv")
    h["region"]=np.where(((h.split_kind=="speed")&h.holdout_value.isin([20,100]))|
                         ((h.split_kind=="pseudo_force")&h.holdout_value.isin([0,1.5])),
                         "extreme","interior")
    c=pd.read_csv(tables/"combinations.csv").assign(region="combination")
    r=pd.concat([h,c],ignore_index=True)
    r["all_requested_accuracy"]=r.accuracy*r.coverage
    keys=["model","input_duration","region","split_kind","holdout_value"]
    values=["accuracy","eligible_accuracy","all_requested_accuracy","coverage"]
    s=r.groupby(keys)[values].agg(["mean","std","count"])
    s.columns=["_".join(x) for x in s.columns]
    s=s.reset_index()
    s.to_csv(tables/"generalization_cells.csv",index=False)
    g=s.groupby(["model","input_duration","region"]).agg(
        matched_accuracy=("eligible_accuracy_mean","mean"),
        minimum_cell_mean=("eligible_accuracy_mean","min"),
        maximum_cell_mean=("eligible_accuracy_mean","max"),
        all_requested_accuracy=("all_requested_accuracy_mean","mean"),
        cells=("holdout_value","count"),
        successful_runs=("eligible_accuracy_count","sum")).reset_index()
    g.to_csv(tables/"generalization_summary.csv",index=False)


def probe_summary(tables):
    """Report seed-level mean balanced accuracy and sample SD for all probes."""
    f=pd.read_csv(tables/"matched_probes.csv")
    g=f.groupby(["target","model","input_duration","representation"])["mean"].agg(["mean","std","count"])
    g.reset_index().to_csv(tables/"decoding_summary.csv",index=False)


def workload_summary(tables):
    """Summarize matched operation counts and separate whole-pipeline estimates."""
    f=pd.read_csv(tables/"matched_workload.csv")
    keys=["model","input_duration"]
    cols=[c for c in f.columns if c not in keys+["seed","n"]]
    g=f.groupby(keys)[cols].agg(["mean","std"])
    g.columns=["_".join(x) for x in g.columns]
    g.reset_index().to_csv(tables/"matched_workload_summary.csv",index=False)
    r=pd.read_csv(tables/"repeated.csv")
    categories=["resample_arithmetic_full","resample_arithmetic_effective","encoder_updates_full",
        "encoder_updates_effective","encoder_multiplies_full","encoder_adds_full",
        "encoder_threshold_comparisons_full","encoder_multiplies_effective","encoder_adds_effective",
        "encoder_threshold_comparisons_effective","rate_prefix_adds","rate_window_subtracts",
        "rate_window_divides","dense_classifier_macs","valid_dense_macs","dense_bias_adds",
        "event_input_dense_macs","event_synaptic_accumulations","lif_valid_updates","activation_updates",
        "gru_valid_hidden_updates","gru_sigmoid_evaluations","gru_tanh_evaluations","gru_gate_multiplies",
        "gru_gate_adds","output_aggregation_adds","output_aggregation_divides",
        "throughput_samples_per_second"]
    throughput = r.groupby(keys).agg(
        trials_per_second=("throughput_samples_per_second","mean"),
        trials_per_second_sd=("throughput_samples_per_second","std"),
        ms_per_trial=("throughput_amortized_ms_per_sample","mean"),
        ms_per_trial_sd=("throughput_amortized_ms_per_sample","std"),
        min_microbatch=("throughput_actual_microbatch_min","min"),
        max_microbatch=("throughput_actual_microbatch_max","max"))
    throughput.to_csv(tables/"throughput.csv")
    g=r.groupby(keys)[categories].agg(["mean","std"])
    g.columns=["_".join(x) for x in g.columns]
    g.reset_index().to_csv(tables/"pipeline_workload_summary.csv",index=False)


def secondary_summaries(tables):
    """Locate crossings of the mean eligible curve and summarize transfer and perturbation effects."""
    keys = ["model", "input_duration"]
    curves = pd.read_csv(tables/"prefix_curves.csv").query("population == 'fs_eligible'")
    grid = curves.pivot(index=keys+["deadline_ms"], columns="seed", values="accuracy_with_abstention")
    if grid.shape[1] != 5 or grid.isna().any().any():
        raise ValueError("Each deadline needs all five standard seeds")
    mean = grid.mean(axis=1).rename("accuracy").reset_index()
    rows = []
    for key, frame in mean.groupby(keys):
        rows.append([*key, *[frame.loc[frame.accuracy >= t, "deadline_ms"].min() for t in (90,95,99)]])
    pd.DataFrame(rows, columns=keys+["first_90_ms","first_95_ms","first_99_ms"]).to_csv(
        tables/"deadline_crossings.csv",index=False)
    transfer = pd.read_csv(tables/"first_spike_transfer.csv")
    transfer.groupby("model")[["full_trained_full_eligible_accuracy","full_trained_fs_accuracy",
                               "fs_trained_fs_accuracy","fs_training_advantage_pp"]].agg(
        ["mean","std","count"]).to_csv(tables/"transfer_summary.csv")
    noise = pd.read_csv(tables/"perturbations.csv")
    noise.groupby(keys+["mode","magnitude"]).common_accuracy_change_pp.agg(
        ["mean","min","max","count"]).to_csv(tables/"perturbation_summary.csv")
