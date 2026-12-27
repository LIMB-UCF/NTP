# Reproducing the experiments

These commands describe a new study run. Recreating the plots from the distributed tables requires no training. Use Bash from the project root and separate environments for training and for the pinned figure packages.

## Training environment

The reported training used Python 3.10, PyTorch 2.6.0 with CUDA 12.4, snnTorch 0.9.4, NumPy 2.2.6, pandas 2.2.2 and scikit-learn 1.7.2. Install a CUDA-enabled build of PyTorch with compatible Triton support before installing the package. The frozen spiking configurations require the fused CUDA backend. In a dedicated training environment run

```bash
python -m pip install -e .
```

Source files under `ntp/`, the split, training settings and dataset fingerprint determine the run ID. Keep the training checkout unchanged across training, resumption and evaluation. Earlier results can be read by their recorded IDs using the table commands below. Code changes result in new run IDs. Variations in hardware and library versions may also affect numerical results.

## Prepare the full data

Start from the segmented CSV tree described in [the data guide](../data/README.md). Skip the first two commands if the matching packed archives already exist. Window caches are built on demand.

```bash
python -m scripts.pack_processed
python -m scripts.encode_dataset
python -m scripts.analysis.dataset_summary
python -m scripts.analysis.first_spike_stats
python -m scripts.analysis.load_cell_stats
python -m scripts.prepare_splits
python -m scripts.prepare_jobs --parts --reported-holdouts
```

The full study has 42,000 trials and 32,368 FS-eligible trials. Standard splits use 80/10/10 within each texture, speed and pseudo-force combination. Each held-out condition supplies the test trials, and the remaining combinations use a 90/10 training/validation split. Pair fold assignment is the sum of the zero-based speed and pseudo-force indices modulo five. Five standard seeds and three seeds for 14 holdouts give 47 split files. A seed changes both split assignment and training initialization.

## Experiment lists

| List | Configurations | Purpose |
|---|---:|---|
| windows | 80 | Rate-window validation for the SNN and ANN |
| ann_lr | 6 | ANN learning rates at the initial validation-selected windows |
| ann_confirmation | 40 | Repeat ANN window selection at the selected learning rate |
| gru_tuning | 12 | GRU learning rate and gradient clipping |
| repeated | 40 | Eight selected configurations across five seeds |
| holdout | 216 | Five speeds and four pseudo-forces across three seeds |
| combinations | 120 | Five sets of speed–pseudo-force pairs across three seeds |
| widths | 32 | Four capacities at seed 0 |

The 546 entries can reuse identical training configurations. The validation lists record the candidate settings evaluated during the original searches. Replaying the lists preserves the original search sequence. A new adaptive search may select different downstream candidates. The released settings in `experiments/selected.json` reproduce the reported design. Validation accuracy determines selection, with lower validation loss breaking ties. The full SNN uses 100 ms windows and the FS-SNN uses 50 ms windows, both at 60% overlap. The tSNN uses no rate windows.

## Train and evaluate

The following Bash function starts each configuration in a fresh process. This releases GPU allocations between runs. It returns on failure. Repeating the command skips completed runs and resumes available checkpoints. Choose a single device or assign disjoint part ranges to different workers.

```bash
train_ntp_parts() {
    local group="$1" first="$2" last="$3" part
    for ((part=first; part<=last; part++)); do
        python -m scripts.run_jobs --jobs "jobs/$group/part-$part.json" --device cuda:0 --resume || return 1
    done
}
```

To reproduce the validation searches, run the following block. When numerical settings have already been frozen, these searches are needed only for their validation results and figures.

```bash
(
    set -e
    train_ntp_parts windows 1 80
    train_ntp_parts ann_lr 1 6
    train_ntp_parts ann_confirmation 1 40
    train_ntp_parts gru_tuning 1 12
    for group in windows ann_lr ann_confirmation gru_tuning; do
        python -m scripts.aggregate_results --jobs "jobs/$group/all.json" --partition validation --output "results/summaries/$group.csv"
    done
    python -m scripts.select_configs --jobs jobs/windows/all.json --previous experiments/selected.json --output results/window_selection.json
    python -m scripts.select_configs --jobs jobs/ann_confirmation/all.json jobs/gru_tuning/all.json --previous results/window_selection.json --output results/reselected.json
)
```

The commands above leave the frozen experiment lists intact. The tSNN settings are fixed. The last command replaces the initial ANN window choice with the confirmation result. For a new experiment using the reselected settings, generate new lists with `python -m scripts.prepare_jobs --parts --selected results/reselected.json` before training the final models.

```bash
train_ntp_parts repeated 1 40
train_ntp_parts holdout 1 216
train_ntp_parts combinations 1 120
train_ntp_parts widths 1 32
```

The original full-input GRU at seed 2 with 1.5 Δmm withheld failed on repeated attempts. This is part 189 in the original design. All 216 planned jobs remain in the main list. If the same failure recurs, preserve the failure record and run `train_ntp_parts holdout 190 216`. Use the explicit `reported.json` list only when reproducing the published subset of 215 completed holdouts. A successful new run belongs in the full list. Report each new failure separately. The original missing value is never assigned a score.

After freezing configurations, evaluate the intended test partitions. Use the default full list for a complete new run. For the reported incomplete subset, replace the first assignment with `holdout_list=jobs/holdout/reported.json`.

```bash
holdout_list=jobs/holdout/all.json
(
    set -e
    for group in repeated holdout combinations widths; do
        listing="jobs/$group/all.json"
        if [ "$group" = holdout ]; then listing="$holdout_list"; fi
        python -m scripts.evaluate_jobs --jobs "$listing" --partition test --authorize-test --device cuda:0
        python -m scripts.aggregate_results --jobs "$listing" --partition test --output "results/summaries/$group.csv"
        python -m scripts.aggregate_results --jobs "$listing" --partition validation --output "results/summaries/${group}_validation.csv"
    done
    python -m scripts.analysis.secondary --device cuda:0 --authorize-test
)
```

Secondary evaluation uses all standard runs for eligible deadline curves, full-input runs for FS transfer and seed-0 networks for three draws of each perturbation. Use `--only deadlines`, `--only transfer` or `--only perturbations` to run one component. The summary command reads all available components. Holdout summaries keep speeds and pseudo-forces separate. A missing seed invalidates the across-seed SD of that grouped endpoint comparison.

## Build the tables and figures

Use the CPU environment in the [README](../README.md). These commands read the summary files, histories and saved predictions by run ID. They require the complete experiment outputs. The table builder reads the trial metadata from the spike archive and extracts the three example traces when given the analog archive.

```bash
python -m scripts.analysis.paper_tables --processed data/processed.npz --tsne fit
python -m scripts.analysis.contact_transfer
python -m scripts.analysis.plot_paper --tables results/tables --output results/regenerated
```

For an earlier training checkout, pass `--results ../NTP/results --spikes ../NTP/data/spikes.npz` to both analysis commands and replace the processed path with `../NTP/data/processed.npz`. Outputs stay under the current checkout. The first command accepts `--tsne saved` when embeddings exist under the results directory as `embeddings/<run_id>.npz`, or `--tsne skip` to omit projections. For exact figure layout use the distributed plot inputs. See [the table guide](figures.md) for the mapping.
