# AGP data set inventory (2026-12-01)

A list of the AGP scan manifests on pippin (`C:\experiments`) and slab that `analysis_notebooks/datasets/agp_scans.yaml` does not list. Since 2026-12-01 all of them, and the 11 registered scans, have a data set note in `<vault>/Lab/datasets/AGP/` (`docs/dataset_notes.md`; written by `tools/migrate_agp_dataset_notes_20261201.py`). The notes are now the record; this file goes when `load_scan` reads the notes.

Sources: the manifests (`list_scans` and a YAML read); the hardware config version in the first and last job file of each scan, and the coupler bias (`yoko_coupler.current`) in that version; jonginn's notes in the vault: `Jonginn/000000 Separate Lab Notebook/20261001 AGP/` (`20261112 AGP 0.25mA.md`, `20261111 AGP 0.45 mA.md`, `20261111 AaRecalibration and CONFIG VAULT.md`, `20261123 Second Manipulate Calibration.md`) and `Jonginn/0000002 weekely summary/2026/11/`. The day files `Jonginn/AGP/2026/11/*.md` are automatic job logs only.

All scans are N = 3. "Jobs" is the number of job IDs in the scan and its child experiments. "Part of" means that all of the scan's jobs are also in that other scan. Job IDs are written `MMDD-NNNNN` for `JOB-2026MMDD-NNNNN`.

## The two bias points

| Coupler bias | Self-Kerr of M1 | Kerr measurement | g | Usable storages |
|---|---|---|---|---|
| 0.25 mA | 28 kHz | JOB-20261111-00195 (`261015_calibration_after_recooldown`), not in the vault log | | S4-S7 |
| 0.45 mA | 3 kHz | JOB-20261114-00014 (`261113_kerr_measurement`), after the 11-13 autocalibration | 19.7 kHz | S1, S2, S4, S5, S7 (S3 and S6 not usable, 11-11 chevrons) |

The file names are wrong about the bias: `at_25e-3mA` is 0.25 mA (the configs say 0.00025 A) and `at_45e-3mA` is 0.45 mA (0.00045 A). A 0.4 mA set point was calibrated on 11-13 (Kerr 4 kHz, target was 6 kHz); no AGP data was taken there.

## Registered (11 scans, 10-17 to 11-07)

`agp_k44_first_scan`: `s7_fine`, `s7_coarse`, `s7_ultrafine`, `kerr`, `kerr_w0`. `261027AGPlowKerr`: `s7_high_w`, `261105_S5_direction5`, `261105_coarse_dir5`, `261106_Storage_directions0/5/7`. These folders are on slab only. The time-stamp manifests in their `assembled_data` on slab are the old copies from before 2026-11-03; ignore them.

## Not registered: one fixed pattern, `261111AGPlowKerr` (class `CentralBosonAGPDisorderScan`)

Cycles 0-796 by 4 (200 points) for all. `...` is `Storage_and_Kerr_directions`.

| Scan | Bias | Dir | W (kHz) | Jobs | Job range | HW config | Part of |
|---|---|---|---|---|---|---|---|
| `261106_Storage_directions4` | 0.25 | S4 | 0-50 (9) | 135 | 1112-00029 .. 00163 | 1112-00014 | |
| `261112_..._at_25e-3mA5` | 0.25 | S5 | 0-40 (14, dense 9-13) | 210 | 1112-00272 .. 00517 | 1112-00051 | |
| `261112_..._at_25e-3mA7` | 0.25 | S7 | 0-40 (16, dense 13-18) | 240 | 1112-00519 .. 1113-00096 | 1112-00051 | |
| `261112_..._at_25e-3mA0` | 0.25 | M1 | 0-110 (16, dense 54-63) | 80 | 1113-00097 .. 00176 | 1112-00051 | |
| `261113_..._highW_at_0p25mA5` | 0.25 | S5 | 60-200 (8) | 120 | 1113-00177 .. 00471 | 1112-00051 | |
| `261113_..._highW_at_0p25mA7` | 0.25 | S7 | 60-200 (8) | 120 | 1113-00472 .. 00593 | 1112-00051 | |
| `261113_..._highW_at_0p25mA0` | 0.25 | M1 | 120-200 (6) | 30 | 1113-00594 .. 00623 | 1112-00051 | |
| `261114_..._at_45e-3mA_herald0` | 0.45 | M1 | 0-200 (20, dense 31-37) | 100 | 1114-00021 .. 00120 | 1114-00006 | |
| `261114_..._at_45e-3mA_herald2_all` | 0.45 | S2 | 0-120 (16) | 240 | 1114-00121 .. 00378 | 1114-00006 / -00007 | |
| `261114_..._at_45e-3mA_herald2` | 0.45 | S2 | 33-120 (5) | 75 | 1114-00304 .. 00378 | 1114-00007 | `herald2_all` |
| `261114_..._at_45e-3mA_herald5` | 0.45 | S5 | 0-110 (17, dense 15-20) | 255 | 1114-00379 .. 1115-00227 | 1114-00007 | |
| `261114_..._at_45e-3mA_herald1` | 0.45 | S1 | 0-120 (16, dense 13-16) | 240 | 1115-00228 .. 00467 | 1114-00007 | |
| `261114_..._at_45e-3mA_herald4` | 0.45 | S4 | 0-110 (17) | 255 | 1115-00468 .. 1116-00182 | 1114-00007 | |

What the notes say:

- `261106_Storage_directions4` (11-12, overnight): the first run after the move to 0.25 mA. Same W points as the 11-06 series, so the name repeats `261106`; it is not part of that series. Multiparity fidelity was lower than before, but the confusion correction worked. Recalibrated after this run.
- `261112_*` and `261113_*highW*` (11-12 to 11-13): one data set at 0.25 mA, S5, S7 and M1 (Kerr). The `highW` scans are the addendum at high W, with the same config, so join them with the low-W scans of the same direction. A finer W grid for M1 than in the 11-06 run. jonginn: "still a difference between meas and theory"; the spectra agree well.
- `261114_*_herald*` (11-14 to 11-16): 0.45 mA, the first heralded runs (guan's post-selection), 500 reps, 88-90 % of shots kept. Calibration JOB-20261114-00015, herald walk check JOB-20261114-00016 to 00020. On 11-14 at 14:21 a Windows Store update stopped the server. M1 and S2 W 0-26 were done before the stop, with HW config 1114-00006. S2 W 33-120 and the other directions were done after, with 1114-00007 and calibration JOB-20261114-00298. `herald2_all` joins the two S2 parts; register it and mark `herald2` as superseded. An incomplete S2 W = 33 (JOB-20261114-00286 to 00295) is not in any scan.

## Not registered: ensembles of random patterns (classes only on `main`, not on `theory`)

The disorder patterns are a table in FPGA memory (at most about 1000 per program; vault note `0000001 MISC/20261116 QICK DMEM.md`). There is one shot for each pattern, time and Fock state.

`agp_disorder_ensemble` (class `CentralBosonAGPEnsembleDisorderScan`):

| Scan | Bias | Dirs | W (kHz) | Cycles | Jobs | Job range | HW config |
|---|---|---|---|---|---|---|---|
| `n3_direction0_seed20261116` | 0.45 | M1 | 0, 10, 20, 30 | 0-796 (200) | 20 | 1116-00249 .. 00268 | 1116-00030 |

The 11-16 pilot of the pattern table: heralded (its jobs have `herald_keep` and `kept_fraction`), 500 patterns (in the job files, not in the manifest), one direction. It is a test of the method.

`agp_sequential_disorder_ensemble` (class `CentralBosonAGPSequentialEnsembleDisorderScan`): heralded sequential readout; all directions share the same 500 patterns (seed 20261116). The readout calibration for the 3 kHz series is JOB-20261116-00270; the three-photon diagonal falls from about 0.73 at M1 to 0.58 at S5. `...` is `agp_sequential_disorder_ensemble`.

| Scan | Bias (Kerr) | Dirs | W (kHz) | Cycles | Jobs | Job range | HW config | Part of |
|---|---|---|---|---|---|---|---|---|
| `agp_flow_at_Kerr_3KHz_20261118_series1` | 0.45 (3 kHz) | M1, S1, S2, S4, S5 | 0-120 (12) | 0-796 (200) | 420 | 1116-00273 .. 1118-00153 | 1116-00031, 1118-00001, 1118-00003 | |
| `agp_flow_reanalysis_20261118_series1` | 0.45 (3 kHz) | same | 0-90 (10) | 0-796 (200) | 350 | 1116-00273 .. 1118-00072 | | `..._3KHz_...` |
| `..._herald_seed20261116` | 0.45 (3 kHz) | same | 0-40 (5) | 0-796 (200) | 175 | 1116-00273 .. 1117-00171 | 1116-00031 | both above |
| `..._addendum_Kerr_3kHz_high_detuning_herald_...` | 0.45 (3 kHz) | same | 80, 90 (scan); children also 55, 65, 70 | 0-796 (200) | 70 | 1118-00003 .. 00072 | 1118-00001 | both above |
| `..._addendum_Kerr_3kHz_higher_detuning_herald_...` | 0.45 (3 kHz) | same | 100, 120 | 0-796 (200) | 70 | 1118-00077 .. 00153 | 1118-00003 | `..._3KHz_...` |
| `agp_flow_at_Kerr_28KHz_20261120_series1` | 0.25 (28 kHz) | M1, S4, S5, S6, S7 | 0-120 (9) | 0-796 (200) | 315 | 1119-00191 .. 1120-00105 | 1119-00033 | |
| `..._addendum_Kerr_28kHz_pilot_detuning_herald_...` | 0.25 (28 kHz) | same | 55, 65 | 0-796 (200) | 70 | 1119-00191 .. 00260 | 1119-00033 | `..._28KHz_20261120_...` |
| `..._addendum_Kerr_28kHz_pilot_detuning_add_herald_...` | 0.25 (28 kHz) | same | 0-120 (7) | 0-796 (200) | 245 | 1119-00261 .. 1120-00105 | 1119-00033 | `..._28KHz_20261120_...` |
| `agp_flow_at_Kerr_28KHz_20261121_longer_series1` | 0.25 (28 kHz) | same | 0, 20, 40, 60 | 0-1596 (400) | 140 | 1120-00161 .. 1121-00079 | 1120-00022 | |

What the notes say:

- 3 kHz series. `herald_seed20261116` is the overnight run of 11-16 to 11-17 (W 0-40); the weekly summary of 11-17 shows its AGP, spectra and the first metric and flow plots. The 11-17 addendum was planned for W 55, 65, 70, 75, 85 and stopped on a Pyro connection error; it has W 55, 65, 70, 80, 90. `higher_detuning` adds W 100 and 120 on 11-18. `agp_flow_reanalysis_20261118` (W 0-90) was made before the fix for the missing background subtraction (jonginn's commit `fc3d801`, 11-18); `agp_flow_at_Kerr_3KHz_20261118` (W 0-120) was made after it. Register the 3 kHz scan and mark `reanalysis` as superseded. jonginn: the flow "does not bend as the theory suggests", and a positive offset in G_WW drives the direction.
- 28 kHz series (11-19 to 11-21). The two `pilot_detuning` scans join into `agp_flow_at_Kerr_28KHz_20261120`. `longer_series1` uses twice the time window (1596 cycles) for a finer spectrum; W = 100 failed, the others are complete. The error bars of the DC background subtraction were added on 11-25 for this scan (notebook `agp_flow_reanalysis` in jonginn's analysis notebooks).
- From 11-19, jonginn calls the measured quantity the fidelity susceptibility, not the AGP (the diagonal terms only add to f = 0, where the weight is zero).
- Where the program stands: on 11-20, guan's go/no-go test was to find the low-frequency power law of the spectral function; there are only about 5 frequency points below g = 20 kHz. On 11-23, jonginn paused the AGP measurements and moved to the M2 calibration.

## Not assembled

- `261105AGPSequential` (pippin): 7 raw files from 11-12 and 11-13, the sequential readout tests (the 0.4 mA test of 11-13 is among them). Not a data set.
- `agp_sequential_disorder_ensemble/data`: 10 jobs from 11-25 to 12-01 (5 `FockPopulationSequentialHeraldExperiment`, 3 heralded confusion matrices). They are after the pause of 11-23, so probably calibration checks; the notes do not name them.
- `261023_agp_layers_check` (slab): one time-stamp scan from 10-23, the layer check of the code. Not physics.

## Data sets to register (proposal)

| Key | Bias | What |
|---|---|---|
| `0p25mA_s4` | 0.25 | `261106_Storage_directions4` |
| `0p25mA_s5`, `0p25mA_s7`, `0p25mA_m1` | 0.25 | `261112_*` with its `261113_*highW*` addendum (two manifests per key) |
| `0p45mA_herald_m1`, `_s1`, `_s2`, `_s4`, `_s5` | 0.45 | `261114_*_herald0/1/2_all/4/5` |
| `ens_pilot_m1` | 0.45 | `n3_direction0_seed20261116` |
| `seq_ens_k3` | 0.45 | `agp_flow_at_Kerr_3KHz_20261118_series1` |
| `seq_ens_k28` | 0.25 | `agp_flow_at_Kerr_28KHz_20261120_series1` |
| `seq_ens_k28_long` | 0.25 | `agp_flow_at_Kerr_28KHz_20261121_longer_series1` |

The registry has one manifest per key now, so the `highW` addendum needs either a second manifest field or a joined scan file. The ensemble keys need the ensemble classes (on `main`) in `load_scan`.
