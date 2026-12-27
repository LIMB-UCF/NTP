# Neuromorphic Tactile Perception of Controlled 3D-Printed Textures Using Rate and Temporal Spike Codes

This repository accompanies a study of how spiking networks recognize tactile textures from a nine-taxel array. It compares firing-rate windows with millisecond spike sequences, using either the complete interaction or the activity up to the first spike of the last responding taxel. The ANN and GRU provide non-spiking comparisons.

## Reproduce figures

The plotting script uses saved measurements and t-SNE coordinates in `paper/tables/` and runs on a CPU. From the repository root, run the following commands to recreate the plotting environment and generate the figures.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-figures.txt
python -m scripts.analysis.plot_paper
```

The script writes 12 PDFs to `results/figures/`. Their filenames follow the numbering in the paper (Figures 2 and 4–7) and supplement (Figures S1–S7). Figures 1 and 3 are separate illustrations. The [figure and table guide](docs/figures.md) lists the inputs for each plot. To use a different set of tables, add `--tables PATH` to the plotting command.

## Work with the recordings

The [data guide](data/README.md) describes the 420-trial representative sample, recording format, timing and historical channel mappings. Upon publication, we will make the [full dataset of 42,000 trials](https://zenodo.org/records/23630316) available on Zenodo.

The [experiment guide](docs/experiments.md) covers training on the complete dataset, configuration selection on validation data, test evaluation and the additional analyses.

## Repository structure

| Directory | Contents |
|---|---|
| `data/sample/processed` | One representative trial per texture, speed and pseudo-force combination |
| `ntp/data`, `ntp/encoding` | Trial archives, splits, first-spike eligibility, window construction and spike encoding |
| `ntp/models`, `ntp/training` | Classifier definitions, training, early stopping and checkpoint handling |
| `ntp/evaluation`, `ntp/experiments` | Evaluation, operation counts, deadlines, job expansion and selection |
| `experiments` | Validation candidates, selected settings and experiment designs |
| `scripts` | Commands for processing data, training and evaluating models |
| `scripts/analysis` | Trial statistics, prediction analyses, contact decoding and figures |
| `paper/tables` | Saved numerical inputs for the figures in the paper and supplement |

Training writes to `results/runs/`. Generated jobs, caches, model parameters and local outputs stay outside version control. Rerunning the plots reads the saved figure inputs without modifying them.
