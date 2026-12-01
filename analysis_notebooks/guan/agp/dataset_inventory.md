# AGP data set inventory (2026-12-01)

A list of the AGP scan manifests on pippin (`C:\experiments`) and slab that `analysis_notebooks/datasets/agp_scans.yaml` does not list yet. It comes from the manifests only (`list_scans` and a YAML read). The purpose and caveats of each run must come from the vault day files. When an entry is in the registry, remove it here.

All scans are N = 3. "Jobs" is the number of job IDs in the scan and its child experiments. "Part of" means that all of the scan's jobs are also in that other scan.

## Registered (11 scans, 10-17 to 11-07)

`agp_k44_first_scan`: `s7_fine`, `s7_coarse`, `s7_ultrafine`, `kerr`, `kerr_w0`. `261027AGPlowKerr`: `s7_high_w`, `261105_S5_direction5`, `261105_coarse_dir5`, `261106_Storage_directions0/5/7`. These folders are on slab only. The time-stamp manifests in their `assembled_data` on slab are the old copies from before 2026-11-03; ignore them.

## Not registered: fixed pattern, `261111AGPlowKerr` (class `CentralBosonAGPDisorderScan`)

Cycles 0-796 by 4 (200 points) for all. The current in the name is the flux bias, which sets the Kerr; the Kerr values are not in the manifests.

| Scan | Dir | W (kHz) | Jobs | Job range | Part of |
|---|---|---|---|---|---|
| `261106_Storage_directions4` | S4 | 0-50 (9) | 135 | 1112-00029 .. 1112-00163 | |
| `261112_..._at_25e-3mA5` | S5 | 0-40 (14, dense 9-13) | 210 | 1112-00272 .. 1112-00517 | |
| `261112_..._at_25e-3mA7` | S7 | 0-40 (16, dense 13-18) | 240 | 1112-00519 .. 1113-00096 | |
| `261112_..._at_25e-3mA0` | M1 | 0-110 (16, dense 54-63) | 80 | 1113-00097 .. 1113-00176 | |
| `261113_..._highW_at_0p25mA5` | S5 | 60-200 (8) | 120 | 1113-00177 .. 1113-00471 | |
| `261113_..._highW_at_0p25mA7` | S7 | 60-200 (8) | 120 | 1113-00472 .. 1113-00593 | |
| `261113_..._highW_at_0p25mA0` | M1 | 120-200 (6) | 30 | 1113-00594 .. 1113-00623 | |
| `261114_..._at_45e-3mA_herald0` | M1 | 0-200 (20, dense 31-37) | 100 | 1114-00021 .. 1114-00120 | |
| `261114_..._at_45e-3mA_herald2_all` | S2 | 0-120 (16) | 240 | 1114-00121 .. 1114-00378 | |
| `261114_..._at_45e-3mA_herald2` | S2 | 33-120 (5) | 75 | 1114-00304 .. 1114-00378 | `herald2_all` |
| `261114_..._at_45e-3mA_herald5` | S5 | 0-110 (17, dense 15-20) | 255 | 1114-00379 .. 1115-00227 | |
| `261114_..._at_45e-3mA_herald1` | S1 | 0-120 (16, dense 13-16) | 240 | 1115-00228 .. 1115-00467 | |
| `261114_..._at_45e-3mA_herald4` | S4 | 0-110 (17) | 255 | 1115-00468 .. 1116-00182 | |

`...` is `Storage_and_Kerr_directions`. Job IDs are `JOB-2026<MMDD-NNNNN>`. `herald2_all` note: W 0-26 before a stop (confusion matrix JOB-20261114-00015), W 33-120 after (JOB-20261114-00298).

## Not registered: random-pattern ensembles (classes only on `main`, not on `theory`)

`agp_disorder_ensemble` (class `CentralBosonAGPEnsembleDisorderScan`, readout from M1):

| Scan | Dirs | W (kHz) | Cycles | Jobs | Job range |
|---|---|---|---|---|---|
| `n3_direction0_seed20261116` | M1 | 0, 10, 20, 30 | 0-796 (200) | 20 | 1116-00249 .. 1116-00268 |

`agp_sequential_disorder_ensemble` (class `CentralBosonAGPSequentialEnsembleDisorderScan`, heralded sequential readout, 500 Gaussian patterns, seed 20261116). The `agp_flow_*` scans combine the per-run scans; use those and mark the runs below them as parts.

| Scan | Kerr | Dirs | W (kHz) | Cycles | Jobs | Job range | Part of |
|---|---|---|---|---|---|---|---|
| `agp_flow_at_Kerr_3KHz_20261118_series1` | 3 kHz | M1, S1, S2, S4, S5 | 0-120 (12) | 0-796 (200) | 420 | 1116-00273 .. 1118-00153 | |
| `agp_flow_reanalysis_20261118_series1` | 3 kHz | same | 0-90 (10) | 0-796 (200) | 350 | 1116-00273 .. 1118-00072 | `..._3KHz_...` |
| `..._herald_seed20261116` | 3 kHz | same | 0-40 (5) | 0-796 (200) | 175 | 1116-00273 .. 1117-00171 | both above |
| `..._addendum_Kerr_3kHz_high_detuning_herald_...` | 3 kHz | same | 80, 90 (scan); children also 55-70 | 0-796 (200) | 70 | 1118-00003 .. 1118-00072 | both above |
| `..._addendum_Kerr_3kHz_higher_detuning_herald_...` | 3 kHz | same | 100, 120 | 0-796 (200) | 70 | 1118-00077 .. 1118-00153 | `..._3KHz_...` |
| `agp_flow_at_Kerr_28KHz_20261120_series1` | 28 kHz | M1, S4, S5, S6, S7 | 0-120 (9) | 0-796 (200) | 315 | 1119-00191 .. 1120-00105 | |
| `..._addendum_Kerr_28kHz_pilot_detuning_herald_...` | 28 kHz | same | 55, 65 | 0-796 (200) | 70 | 1119-00191 .. 1119-00260 | `..._28KHz_20261120_...` |
| `..._addendum_Kerr_28kHz_pilot_detuning_add_herald_...` | 28 kHz | same | 0-120 (7) | 0-796 (200) | 245 | 1119-00261 .. 1120-00105 | `..._28KHz_20261120_...` |
| `agp_flow_at_Kerr_28KHz_20261121_longer_series1` | 28 kHz | same | 0, 20, 40, 60 | 0-1596 (400) | 140 | 1120-00161 .. 1121-00079 | |

`...` is `agp_sequential_disorder_ensemble`. The Kerr value comes from the scan name only.

## Not assembled

- `261105AGPSequential` (pippin): 7 raw files, 11-12 and 11-13 (sequential readout and confusion matrices). Probably readout tests, not a data set.
- `agp_sequential_disorder_ensemble/data`: 10 jobs from 11-25 to 12-01 (5 `FockPopulationSequentialHeraldExperiment`, 3 heralded confusion matrices). No scan manifest yet.
- `261023_agp_layers_check` (slab): one time-stamp scan from 10-23, the layer check of the code. Not physics.
