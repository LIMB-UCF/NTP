# Trial data

This repository includes [420 representative recordings](sample/processed/), one for each combination of texture, sliding speed and pseudo-force. See the [data availability statement](../README.md#work-with-the-recordings) for the full dataset.

## Recording format

Each processed CSV stores one segmented interaction. The first nine columns are baseline-corrected taxel voltages. Column 10 is the baseline-corrected load-cell signal in arbitrary units. Column 11 is time in seconds. There is no header. Keep all eleven columns in their original order.

A filename such as `Data[Texture(032)][Speed(1200)][Force(1.5)][Trial(1)].csv` identifies texture 032, a sliding speed of 20 mm/s, a pseudo-force of 1.5 Δmm and trial 1. Divide the filename speed by 60 to obtain mm/s. The historical field named Force represents a displacement. The 420 conditions cover 21 textures, five speeds and four pseudo-forces.

## Representative recordings

The sample contains trial 1 for each condition. To encode it separately from the full dataset, run the following commands from the repository root.

```bash
python3 -m scripts.pack_processed --source data/sample/processed --expected-trials 1 --output data/example/processed.npz
python3 -m scripts.encode_dataset --source data/example/processed.npz --output data/example/spikes.npz
python3 -m scripts.analysis.dataset_summary --processed data/example/processed.npz --spikes data/example/spikes.npz --output results/example.json
```

## Full dataset

The study used 100 trials per condition, for a total of 42,000 trials. Training, validation and testing require multiple trials per condition. Keep the complete recordings in `data/processed/` or use matching `data/processed.npz` and `data/spikes.npz` archives. The [experiment guide](../docs/experiments.md) describes how to prepare the splits and run the models.

## Acquisition and channel identity

The analysis begins with segmented CSV files. Preserve their channel order. The archived raw preprocessing routine in `scripts/process_raw.py` uses the texture folder to select a channel permutation. It retains the order for 002–005, transposes and shifts the other grids, and swaps the first two rows additionally for 000, 033, 034 and 035. It also removes outliers, subtracts a baseline and selects a speed-specific contact interval.

Use `python3 -m scripts.process_raw --historical --raw_root raw --processed_root data/reconstruction` only for historical reconstruction from original raw recordings. Use an empty destination. Applying this routine to the segmented CSV files would process them twice. A future blind acquisition requires a channel map established from the hardware independently of texture identity. Session and sensor identifiers are unavailable for these trials. Sensor effects and texture effects may therefore be confounded.

For each retained trial, the recording rate is (N − 1)/(last timestamp − first timestamp). The encoder retains the first reading at each distinct timestamp, linearly interpolates each taxel to a nominal 1 kHz grid and uses a 1 ms update step. A first-spike cutoff exists when all nine taxels have fired. A permutation of the same nine channels leaves this cutoff unchanged.
