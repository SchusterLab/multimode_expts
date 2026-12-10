# 2026-12-08: data set stages for the sequential-ensemble AGP scans

guan with Claude, branch `theory`. Spec: `docs/qsim/dataset_stages.md`. guan approved the
design in the session and the overnight run (rebuild, writes to pippin and slab, figures in the
vault) before going to sleep.

## Decisions (guan, in the session)

- The figure tool and the rebuild run on the laptop. Data loads through `locate()` (slab first,
  over the VPN; pippin second). No new loader.
- The nightly pippin -> slabnas backup runs again since 12-02 over Tailscale (the `STATUS.md`
  note "paused" was out of date; fixed in `1d303b2`).
- Family 1 (`CentralBosonAGPDisorderScan`) is solved: its scan HDF5 holds the analysis inputs.
  Family 2 (sequential ensembles) was not: its scan HDF5 started at C1 and all AGP errors were
  NaN (re-integrated with `bootstrap_samples=0`).
- Heralding is a preparation herald (a TLS affects the Fock preparation), not a post-selection:
  a post-selection on the final photon number would break the in-sector physics.
- The stages A1-A6 and the write rule of the spec. A top-level analysis file is written again in
  place, the old one kept in `assembled_data_old_<date>/` (exception added to AGENTS.md).

## Built

- `fitting/qsim/agp_stages.py`: the stages after the correlation (background fit, spectrum,
  kernel), each applied to every bootstrap draw. The errors are the spread over the draws.
  Known-truth tests in `tests/test_agp_stages.py`, with mutation checks.
- `fitting/qsim/agp_metric.py`: `ensemble_agp_metric` also returns the draws `C1_samples` and
  `C_metric_samples`.
- `theory/qsim/agp_ensemble.py`: `ensemble_populations` and `ensemble_metric_dc`.
- `CentralBosonAGPSequentialEnsembleDisorderScan`: the scan file holds the populations, the
  draws (float32) and every stage with errors and theory. `analyze()` from the file alone runs
  the stages again (new cutoffs, window or background start) without the single-shot labels.
- `experiments/qsim/agp_stage_figures.py`: one figure per stage. Colors: blue = the stage
  output, gray = its input, orange = theory, red dashed = fit.
- `experiments/vault_figures.py` and `tools/dataset_notes.py figures <key>`: write the PNGs to
  `Lab/datasets/<project>/figures/` and a generated block under `## Stages` in the note.
- `tools/rebuild_ensemble_scans.py`: rebuild from the per-W HDF5 files (300 draws, seed 0, the
  saved cutoffs, the saved Kerr). `--stages-only` runs only the stages again from a file that
  the tool made.

## Run (night of 12-08 to 12-09)

All 9 ensemble scans were rebuilt and written to pippin and to slab. The central values (C1,
C_metric, agp, agp_metric) are the same as in the old files to about 1e-15. The AGP errors are
now finite everywhere (before: NaN everywhere). The old files are in
`agp_sequential_disorder_ensemble/assembled_data_old_20261208/` (2 scans) and
`assembled_data_old_20261209/` (7 scans; the run went past midnight), on both roots.

| Scan key | W | MB |
|---|---|---|
| `agp_flow_at_Kerr_28KHz_20261120_series1` | 9 | 33.0 |
| `agp_flow_at_Kerr_28KHz_20261121_longer_series1` | 4 | 29.2 |
| `agp_flow_at_Kerr_3KHz_20261118_series1` | 12 | 44.0 |
| `agp_sequential_disorder_ensemble_herald_seed20261116` | 5 | 17.8 |
| `..._addendum_Kerr_3kHz_high_detuning_herald_seed20261116` | 2 | 7.2 |
| `..._addendum_Kerr_3kHz_higher_detuning_herald_seed20261116` | 2 | 7.2 |
| `agp_flow_reanalysis_20261118_series1` | 10 | 35.5 |
| `..._addendum_Kerr_28kHz_pilot_detuning_add_herald_seed20261116` | 7 | 24.9 |
| `..._addendum_Kerr_28kHz_pilot_detuning_herald_seed20261116` | 2 | 7.2 |

Stage figures are on all 9 notes in `Lab/datasets/AGP/`. The 3 scans with a saved background
start have 6 figures; the other 6 have no background stage (5 figures).

## Found

- Background fit on the draws: in the 3 kHz scan, some draws of the off-diagonal metric
  correlation (KW) fitted a background that decays before the fit window (rate x start from 5
  to 110). Its amplitude was then an extrapolation (up to 1e75), and the bootstrap error of the
  connected stage was 1e74. Fix (`8c7a1b9`): a fit is valid only if rate x start <= 3. The
  stages of the 3 background scans were written again with `--stages-only`. After the fix, the
  largest connected-stage error is 0.05. Some KW entries have a valid fit on only about half of
  the draws (`C_metric_bg_valid_fraction`, min 0.51): the off-diagonal background is not well
  set by these data.
- Theory Kerr: some W files had the Kerr set by hand for the theory (-28 or -3 kHz), not the
  recorded value. The rebuild uses the saved analysis Kerr of each W (`theory_kerr_mhz`). The
  theory AGP is still about 0.3% different from the old scan files. Probably the old scan theory
  used the recorded Kerr. Not checked further.
- The old W files of the 3 kHz scans have only the mean `coupling_mhz`. The rebuild takes the
  couplings per mode from the old scan file (checked against the mean), and records the W values
  in `analysis.stages.couplings_from_scan_file_khz`.
- `subtract_dc` and `background_subtracted_metric` (old paths to the connected AGP) are replaced
  by the background stage. They are not deleted yet.
- `tests/test_agp_ensemble.py::test_notebook_plans_multiple_directions_with_the_same_patterns`
  fails (IndexError) also without these changes. Not fixed.

## MBR (agent, in a worktree; merged as `4149c19`)

All 25 MBR notes existed already (made 12-04): 20 in `Lab/datasets/MBR/`, 5 in
`Lab/datasets/HamTomo/` (status `bad`). No note was written. Every MBR kind loads from its
top-level file in 0.4-1.4 s. A stage proposal is in `docs/qsim/mbr_dataset_stages.md`; record
`docs/log/2026-12-08_mbr-dataset-notes.md`. Found: `vault_datasets.manifest_properties` hangs on
`JOB-A+JOB-B` phase pairs (so do not run `refresh` on MBR notes); 27 errors and 1 failure in the
MBR tests come from `tools/migrate_mbr_jobs.py`, which calls `save()` without a name (known).

## Open (guan)

- The MBR questions in `docs/log/2026-12-08_mbr-dataset-notes.md` (status mapping, missing or
  renamed properties, Floquet config differences between the YAML and the job files).
- Theory Kerr: the set point by hand (-28 / -3 kHz) or the recorded value?
- When to delete `assembled_data_old_20261208/` and `..._20261209/`.
- Delete `mbr_datasets.yaml`?
- Remove the agent worktree branch `worktree-agent-a540061f9f2378dee` and its symlink
  `.claude/worktrees/qick`.
- Delete `subtract_dc` and `background_subtracted_metric`?
