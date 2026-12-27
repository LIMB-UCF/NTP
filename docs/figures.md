# Guide to the numerical results

## Figures

Run `python -m scripts.analysis.plot_paper` at the repository root. Each output is a PDF under `results/figures/`. The plotting inputs contain only the fields used by the figures. They include three representative voltage traces with their encoded events, the two-dimensional coordinates and condition labels of the seed-0 projections, and derived measurements. Trial identifiers, predictions, checkpoint files and the full recordings are excluded.

| Figure | Output PDF | CSV inputs under paper/tables |
|---|---|---|
| 2 | 02_encoding_example | example_signals, example_spikes |
| 4 | 04_first_spike_evidence | eligibility_texture, duration_by_speed |
| 5 | 05_decision_deadline_spiking | prefix_curves |
| 6 | 06_tsne_spiking | tsne_embeddings |
| 7 | 07_contact_condition_decoding_spiking | matched_probes |
| S1 | S1_windows | windows, ann_confirmation |
| S2 | S2_validation | learning_curves |
| S3 | S3_width | widths |
| S4 | S4_deadlines | prefix_curves |
| S5 | S5_perturbations | perturbations |
| S6 | S6_tsne | tsne_embeddings |
| S7 | S7_decoding | matched_probes |

Figure 2 shows texture 032, trial 1 at (20 mm/s, 0.0 Δmm), (20 mm/s, 1.5 Δmm) and (40 mm/s, 1.5 Δmm). The example spike times use one-based indices. The first-spike (FS) criterion requires a response from all nine channels. The full-input and FS curves in Figures 5 and S4 use the same eligible test trials within each seed. A missing prediction by a deadline contributes zero correct responses. The deadline axis measures available encoded input.

The projection coordinates preserve the plotted layout. Recomputing a t-SNE fit can change that layout. The quantitative probes use 21 output scores per trial before projection. L2 normalization rescales a nonzero score vector to unit length, retaining direction while removing its magnitude.

## Tables from complete results

The [experiment guide](experiments.md) explains how to produce these CSVs in `results/tables/`. Configuration settings, means, sample SDs and individual seed values remain numeric for separate typesetting. The files below support the results in the paper and the supplement. The plot inputs alone cannot reproduce the complete tables.

| Supplement | Numerical source | Interpretation |
|---|---|---|
| S1 | load_cell.csv, holdout_coverage_duration.csv | Load-cell trial means in arbitrary units and distributions of eligible cutoff times |
| S2–S3 | experiments/selected.json, repeated_validation.csv, windows.csv, ann_lr.csv, ann_confirmation.csv, gru_tuning.csv | Validation results and selected settings |
| S4–S5 | repeated.csv, standard_results_summary.csv, paired_accuracy.csv | Texture and type accuracy on the indicated populations |
| S6 | first_spike_transfer.csv, transfer_summary.csv, deadline_crossings.csv | Matched input comparisons and first crossings on the five-seed mean curve |
| S7–S12 | holdout.csv, combinations.csv, generalization_cells.csv, holdout_by_variable.csv, holdout_coverage_duration.csv, eligibility_holdouts.csv | Individual conditions, endpoints, pairs, coverage and conditional accuracy |
| S13 | perturbation_summary.csv | Change on trials eligible under both conditions, three perturbation draws at model seed 0 |
| S14–S17 | matched_workload_summary.csv, pipeline_workload_summary.csv, repeated.csv | Operation counts and input preparation |
| S18 | throughput.csv | Prepared-input throughput from the original repeated evaluations |
| S19 | matched_probes.csv, decoding_summary.csv | Five-fold balanced accuracy on matched eligible trials |
| S20 | contact_transfer_seeds.csv, contact_transfer_summary.csv | Balanced trials on 14 textures with familiar or withheld textures for the decoder |
| S21 | directed_errors.csv, wave_errors.csv, errors_by_seed.csv | Most frequent directed errors including third-place ties, plus the 014/015 pair |
| S22 | flat_by_seed.csv, flat_summary.csv, ineligible_predictions.csv | Predictions on the flat control by seed and endpoint |

For S19, the fold assignment attempts to balance combinations of texture and the decoding target. Some rare combinations have fewer than five observations. The corresponding stratification warning means those combinations cannot occur in every fold. S20 instead selects five eligible trials per texture, speed and pseudo-force cell in each seed. Decoder folds occur after texture classifier training. Withholding a texture from the decoder leaves the original classifier unchanged.
