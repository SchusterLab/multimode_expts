# Spec: data set stages, from the populations to the AGP

Status: built for the sequential-ensemble AGP scans, 2026-12-08 (guan + Claude). MBR: proposal in
`docs/qsim/mbr_dataset_stages.md`. HamTomo: later, when its analysis is in modules. Record:
`docs/log/2026-12-08_dataset-stages.md`.

## Why

Any person or agent must be able to see, for any data set, the chain from the rawest sensible
data to the result, with what each processing step did. The data set note in the vault
(`docs/dataset_notes.md`) is the place to look. So the code must give:

- one top-level HDF5 per data set that holds every stage, with its errors;
- one ordered list of stages, each a function in `fitting/` (`theory/` for the closed system);
- one figure per stage, which shows the input and the output of the step on the same axes,
  measured and theory together;
- one tool that writes the figures on the note.

## Rules

1. **The top-level HDF5 holds everything for every stage figure, with errors.** The layers below
   it are needed only to analyze again with new settings of the lower steps (decoding, herald,
   bootstrap). Load a data set with `vault_datasets.load(key)`; nothing else.
2. **Rebuild from the lowest layer that has what the change needs.** For the ensembles that is
   the HDF5 of each W (single-shot labels), not the job files.
3. **One code path.** The rebuild uses the same `analyze()` and stacking as the save at
   measurement time, so both give the same schema.
4. **In place, with the old file kept.** A top-level file made by analysis is written again
   under its own name; the old file moves to `<experiment>/assembled_data_old_<YYYYMMDD>/`. The
   manifest, the W files and the job files are not changed. The note keeps its key and manifest.
   This is an exception to the AGENTS.md default ("new files, not overwrite") for analysis
   files only.
5. **Provenance in the HDF5 attributes:** `code_version` (a rebuild refuses a checkout with
   changes), `analysis` with the settings and `analysis.stages` (stage settings, the W files it
   was made from), `rebuilt` (date and tool).
6. **Write rule.** Read from the first data root (slab, fast over the VPN). Write into every root
   whose experiment folder has the file, the live root (pippin) first. Writing only to slab
   would not work: the nightly backup copies every file that differs from pippin to slab, so
   pippin's old file would replace the new one.

## Stages of a sequential-ensemble AGP scan

Class `CentralBosonAGPSequentialEnsembleDisorderScan` (`experiments/qsim/agp_sequential_ensemble.py`).
`analyze()` with parts: each W is analyzed (300 bootstrap draws of whole realizations and the
calibration), stacked, then `analyze_stages()`. From the scan file alone: `analyze_stages()` only.

| # | Stage | Measured | Theory | Function |
|---|---|---|---|---|
| 1 | Populations | `n_mean` (raw), `n_mean_corrected`, `n_err` (W, state, t, mode); `herald_acceptance` | `n_theory` | `ensemble_populations` |
| 2 | Correlation | `C1`, `C1_corrected`, `C1_err` (W, d, t); `C_metric` (W, t, 2, 2) | `C1_theory`, `C_metric_theory` | `ensemble_agp_metric`, `ensemble_metric_prediction` |
| 3 | Background | fit A exp(-rt), t >= start, of every C1 and metric trace and of each draw: `*_bg_*`, `*_background`, `*_connected`, `*_connected_err` | `*_theory_dc` (infinite-time average), `*_theory_connected` | `fitting/qsim/agp_stages.background_stage`, `ensemble_metric_dc` |
| 4 | Spectrum | `S_C1`, `S_C1_connected` (+ `_err`) on `spectrum_f_khz` | `S_C1_theory`, `S_C1_theory_connected` | `spectrum_stage` |
| 5 | AGP(mu) | `agp_curve`, `agp_curve_connected` (+ `_err`) on `mu_grid_khz` | `agp_curve_theory` (infinite time), `agp_curve_theory_sampled` (+ `_connected`; same kernel, same grid) | `kernel_stage` |
| 6 | Against W | `agp`, `agp_connected`, `agp_metric`, `agp_metric_connected` (+ `_err`, `_scaled`) at `agp_mu` | `agp_theory`, `agp_theory_window`, `agp_metric_theory`, `agp_metric_theory_window` | `kernel_stage` |

Errors. The scan file keeps the bootstrap draws of the calibrated correlations (`C1_samples`
(W, draw, d, t), `C_metric_samples` (W, draw, t, 2, 2), float32, NaN-padded where a W has fewer
valid draws). The kernel and the spectrum are linear, so they are applied to each draw; the
background is fitted again on each draw. The error is the standard deviation over the draws. So a
new cutoff, window or background start from the file alone has errors too. Not kept: draws of the
5x5 local metric (about 100 MB per scan); its errors exist only at the saved cutoffs.

The one background fit. Before 2026-12-08 there were three: `subtract_background` (family 1),
`background_subtracted_metric` (metric, W level) and `subtract_dc` (C1, scan level). The stages
use `background_stage` for C1 and the metric alike. The other two remain for their callers
(notebooks, the W-level `analyze(background_start_us=...)`); new code uses the stage.

## Figures

`experiments/qsim/agp_stage_figures.py`: `stage_figures(scan)` gives `[(stage, caption, figure)]`
for the stages that have data. One meaning per color in every figure: blue is the output of the
stage (band: one bootstrap standard error), gray its input, orange the closed system (dotted:
input, solid: output), red dashed the background fit. Populations use the mode colors of
`fitting.plot_style`.

`tools/dataset_notes.py figures <key>` loads the data set by key, draws the figures, saves them as
`Lab/datasets/<project>/figures/<key>__<n>_<stage>.png` and writes a block in the note body
between `%% stage figures: start ... %%` and `%% stage figures: end %%`, under `## Stages`. Only
that block is written again; the properties `figures_code` and `figures_date` say which code made
them (`experiments/vault_figures.py`).

## Rebuild

`tools/rebuild_ensemble_scans.py [keys] [--dry-run]`: for each ensemble scan note, each W from its
HDF5, `analyze(mu=<saved cutoffs>, bootstrap_samples=300, seed=0)`, stack, stages with the saved
background start (a part without one takes the settings of its `part_of` scan), then the write
rule above. `--dry-run` prints the largest change of the central values against the old file.

## Not done

- Family 1 (`CentralBosonAGPDisorderScan`) has its stages (`agp_display._stages`) but not this
  schema or these figures. Its file is complete (rule 1), so it needs only the recipes.
- MBR and HamTomo (see the status line).
- The save at measurement time runs the stages without a background start (stage 3 is empty)
  until someone chooses the start; the rebuild then fills it.
