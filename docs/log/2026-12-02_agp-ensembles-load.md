# 2026-12-02: load the heralded AGP ensembles by their note keys

guan with Claude, branch `theory`.

## Done

- `experiments/vault_datasets.load(key, jobs=False)`: the data set of a note key or alias, as an
  object of the class that its manifest names (`dataset_class`). From the assembled HDF5 by
  default (`from_h5file`), from the job files with `jobs=True`. `agp.load_scan` is unchanged: it
  loads `CentralBosonAGPDisorderScan` only.
- Arrays-only loads (`fock_population.assembled_from_h5file`) and the full
  `CentralBosonAGPDisorderScan.from_h5file` keep the HDF5 attributes as `attrs`
  (`assembled_data.decoded_attrs` reads the JSON ones). `assembled_data.contents(data)` gives a
  table of key, shape, dtype and the small values.
- Tests in `tests/test_vault_datasets.py`. Mutation checks: with the class fixed to
  `CentralBosonAGPDisorderScan`, or with `jobs` ignored, the load test fails.
- Notebook `analysis_notebooks/guan/agp/agp_ensembles.py` (paired `.ipynb`, not tracked): the
  three heralded sequential ensembles (k3 `agp_flow_at_Kerr_3KHz_20261118_series1`, k28
  `agp_flow_at_Kerr_28KHz_20261120_series1`, k28_long
  `agp_flow_at_Kerr_28KHz_20261121_longer_series1`) by key; the notes, the array shapes, the small
  arrays and the attributes. Run in a kernel of the Lab server on port 8888 (Mac).

## Found

- The saved ensemble HDF5s have no analysis inputs and no job IDs: the load gives the saved arrays
  only (`children` is empty), so `analyze()` needs `jobs=True` (all job files).
- The saved analysis has `bootstrap_samples` 0 ("Central estimates; new-cutoff errors not
  recomputed"): `agp_err`, `agp_metric_err` and `agp_metric_local_err` are all NaN in the three
  files. `C1_err` is there.
- `background_start_us` is 30 us for k3 and 10 us for k28 and k28_long.
- Axes: W, direction (5), cycle (200; 400 for k28_long), mu (7: 5.915-70 kHz), pattern (500),
  storage mode (4). `herald_acceptance` is (W, 35, cycle): 35 is the sector dimension. The
  metric axes are (K, W), unit kHz^-2; the local axes are the modes 0, 4, 5, 6, 7.
- A load over SMB from the Mac takes 10-45 s for 1-2 MB; most of it is the HDF5 read
  (variable over Tailscale).

## The by-hand workflow, and the ensembles analyze from the W files (later the same day)

guan's intended use of the vault: browse, copy the path of the top-level HDF5,
`Class.from_h5file(DATA_DIR / fname)`, `analyze()`, and go down through the manifest when needed.
Walked by hand on real files from the Mac:

- AGP disorder scans (`s7_fine`): load 1.5 s, `analyze()` works (the parts come from the saved
  inputs).
- MBR assembled classes: no `from_h5file` (`AssembledExperiment` has none; gap A).
- Sequential ensembles: the top-level HDF5 holds results only (display only), with all AGP
  errors NaN. They come from a re-integration of the saved correlations (`analyze_correlations`,
  `bootstrap_samples` 0). The HDF5 of each W (22-47 MB) holds the single-shot labels
  (`readout_labels`, `herald_keep`), the recorded values and the original analysis with 300
  bootstrap samples (finite errors).
- From the Mac, a W file copies at about 2-4 Mbit/s, and h5py on the SMB mount fails when it
  closes a 47 MB file ("Bad file descriptor"); a local copy loads.

Built: `CentralBosonAGPSequentialEnsembleExperiment.from_h5file` gives a W whose `analyze()`
reads `frozen_inputs` (`POPULATION_KEYS`, `RECORDED_KEYS`) instead of the job files. A scan is
`CentralBosonAGPSequentialEnsembleDisorderScan([W.from_h5file(f) for f in its W files])`. Test:
the same analysis, errors too, with the job files deleted; mutation checks (no recorded values,
no calibration counts) fail it.

Real check: the 28 kHz W = 20 kHz file (`..._pilot_detuning_add_herald_seed20261116_W20kHz.h5`),
analyzed again with its saved settings (300 samples, seed 0): 80 s on the Mac. Central values
equal the saved ones to 1e-15; the bootstrap errors to 1e-4 relative (same seed; the cause of the
small difference is not found; the file was saved with `bd587da+dirty`).

Not done: the top-level scans with errors. That needs the W files analyzed again (80 s per W on
the Mac, 25 W for the three scans) and a new saved scan, a batch job for pippin.
