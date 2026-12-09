Status: proposal, 2026-12-08 (Claude, for guan's review)

# MBR data sets: loads from the top-level HDF5, and a stage list per kind

Two parts. Part 1 records what the top-level HDF5 of each MBR kind holds, and if `analyze()` and
`display()` work from it alone (gap A of `docs/log/2026-12-02_agp-ensembles-load.md`). Part 2
proposes, for each kind, the ordered processing stages from the rawest data to the result, and the
figure of each stage. Nothing in part 2 is built. Record: `docs/log/2026-12-08_mbr-dataset-notes.md`.

The rule for part 2 (guan): start from as raw as makes sense; include every important processing
stage, and show clearly what each stage did, so that the figures make an auditable chain of
claims; compare with theory where that is easy.

## Part 1: the top-level HDF5 alone

`AssembledExperiment.from_h5file(path)` (2026-12-08) is the generic load. It gives the saved arrays
(`data`), the decoded attributes (`attrs`), and from the manifest beside the file the `job_ids`,
`notes` and `parameters` (each parameter also as an attribute). It never opens a job file.
`vault_datasets.load(key)` now uses it for the MBR classes. `children` is empty, so each class's
own `analyze()` stops at `_check_children()`.

Checked on 2026-12-08 from the Mac, data on the NAS over SMB, one data set per kind. "Recomputed"
means: a script made the value from the top-level arrays alone, and it agreed with the saved
value (`np.allclose`).

| Kind | Data set | `from_h5file` | `from_manifest` | `analyze()` | `display()` |
|---|---|---|---|---|---|
| spectrum | `july_N1` | 0.9 s | 2.2 s | no: needs the jobs | no: needs `data.reconstruction`, `data.spectrum` |
| disorder | `august_disorder` | 0.4 s | 30.2 s | no: needs the parts | no: calls `analyze()` |
| disorder_pairs | `sep05_pairs_K3p6_g30` | 0.6 s | not timed | no: needs the parts | no: calls `analyze()` |
| orthogonality | `september_N3_orthogonality` | 1.2 s | 6.5 s | no: needs the jobs | no: needs 2 derived keys |
| propagator | `august_N1_propagator` | 0.4 s | not timed | no: needs the parts | **yes** |
| stark_cal | `september_N3` | 1.4 s | 8.0 s | no: needs the jobs | no: draws one panel per job |

Not timed: `from_manifest` of the large sets (`sep10_full_K3p6_g29p2` has 630 job files, more than
90 s). The small sets load in seconds also from the job files, so gap A matters for the ensembles.

What each top-level file has, and what is missing:

- **spectrum.** It has `acquired_A` (as acquired) and `A` (after the phase frame), `cycles`,
  `time_us`, `occupations`, `detunings`, `couplings_MHz`, `energy_MHz`, `measured_local`,
  `measured`, and the attributes `floquet_cycle_us`, `physical_kerr_MHz`, `photon_number`,
  `phase_frame`, `cycle_branches`, `mode_labels`. That is enough for the spectrum and the theory in
  the saved frame: `fitting.qsim.mbr_spectrum.analyze_spectrum` on the saved `A` gave the saved
  `measured_local` again, and `MBRSpectrumExperiment.display_result` worked. Missing for another
  phase frame: the correction played on each job (`final_analyzer_phase_per_cycle_deg`, its sign;
  in the job configs) and the calibration set (which has its own HDF5). Missing for shot
  subsampling and the readout refit: the shots (job files only). Not saved but cheap to
  recompute: `theory_local`, `energies_MHz`, the LDOS weights.
- **disorder, disorder_pairs.** It has per realization `detunings`, `levels_MHz` (Matrix Pencil
  poles, NaN padded), `theory_levels_MHz`, `measured_gap_ratios`, `theory_gap_ratios`, and the
  pooled means in the attributes; `trace_U`, `sff`, `time_us` only for a complete basis. The
  pooled statistics are recomputed from the ratio arrays (`mbr_disorder.pooled_statistics`), so
  `display()` could work through a small adapter. Missing for `display_levels`: the FFT
  resolution of each part (the match tolerance). `analyze()` needs each part's `A`: the part's own
  Spectrum HDF5 has it (an assembled file, not job files), in the saved frame. The ensembles were
  analyzed in the manual-Kerr frame (`analyze_diagonal_disorder`), which needs the played
  correction from the job configs.
- **orthogonality.** It has `raw_matrix`, `matrix`, `analysis_phase_per_cycle_deg`,
  `normalized_power`, `column_leakage`, `couplings_MHz`, and `cycle`, `floquet_cycle_us`,
  `mode_labels`. These are all the inputs of `analyze()`; `normalized_power` is recomputed from
  `matrix`. `display()` needs only `offdiagonal_normalized_power` and `diagonal_amplitude`, which
  come from `matrix`.
- **propagator.** It has `cycles`, `raw_matrices`, `matrices`, `occupations`. `display()` works
  (it shows |M_q|). This set has no calibration, so it has no tomography. With a calibration, the
  tomography needs the calibration set's `complex_returns`, which its HDF5 has.
- **stark_cal.** It has `complex_returns`, `physical_cycles`, `phase_mod180`, `phase_error`,
  `couplings_MHz`, and `floquet_cycle_us`, `physical_kerr_MHz`. The phase fit is recomputed
  (`mbr_phase.fit_closed_cycle_phase` gave `phase_mod180` and `phase_error` again).
  `phase_correction()` works when `data.hardware` is made again from these values.

Proposal (not built): give each MBR class its own `from_h5file`, as the AGP classes have. It
rebuilds `data` in the form that `analyze()` leaves (recompute the cheap parts: theory, derived
keys, pooled statistics), so `display()` and the stage figures below work from the top-level file.
For the ensembles, rebuild each part from its own Spectrum HDF5, not from the job files. Save the
played correction per occupation in the spectrum HDF5 (one small array), so that every phase
frame works without the job files.

## Part 2: stages per kind

Each stage names its input, what it does, its figure, and the function that does it now. "New"
means that no function shows it now. A figure shows the data before and after the step on the
same axes where the step changes the data, and theory where theory is easy.

### Common front end: one job

All MBR jobs (`MBRTimeTraceExperiment`, `MBRStarkCalExperiment`, `MBROrthoColumnExperiment`)
measure four Ramsey phase pairs (preparation 0/180, analyzer 0/90) at each sweep point.

| Stage | What it does | Figure | Function now |
|---|---|---|---|
| J0 conversion (data before 2026-10 only) | Joins the two analyzer-phase jobs and the time chunks of one trace into one file; writes `derived_params` from the versioned configs | the chunks and phase jobs of one trace on one time axis, seams marked | `tools/migrate_mbr_jobs.py` (`merge_pair_jobs`); new figure |
| J1 readout | `Pe = (avgi - Ig) / (Ie - Ig)` per point and Ramsey phase | the 4 `Pe` traces against the sweep, with 0 and 1 marked; with the optional refit, before and after | `analyze()` of each job class; `experiments.qsim.readout_refit.refit_readout`; new figure |
| J2 quadratures | `Q0 = Pe(0,0) - Pe(180,0)`, `Q90 = Pe(0,90) - Pe(180,90)`, `A = Q0 - i Q90` | Re A, Im A, \|A\| against the sweep, and the IQ path | `MBRTimeTraceExperiment.display`, `MBROrthoColumnExperiment.display`, left panel of `MBRStarkCalExperiment.display` |

### stark_cal: `MBRCalibrationSetExperiment`

| Stage | What it does | Figure | Function now |
|---|---|---|---|
| C1 | J0 to J2 per occupation; sweep = cycle pairs, `physical_cycles = 2 * pairs` | IQ path per occupation | `MBRStarkCalExperiment.display` |
| C2 point cut | Drops points with \|A\| below 0.1 of the median | \|A\|/\|A(0)\| against cycles, dropped points marked | `mbr_phase.fit_closed_cycle_phase` (`valid_mask`); lower left panel (cut not marked) |
| C3 phase fit | Unwraps the phase and fits a line: phase per cycle, mod 180 | phase against cycles, measured and fit, residuals | right panel of `MBRStarkCalExperiment.display` |
| C4 summary | All occupations | phase mod 180 +/- error per occupation; theory: the M1 self-Kerr phase that `build_phase_correction` removes, on the same axis | summary of `MBRCalibrationSetExperiment.display`; theory overlay new |
| C5 correction | Branch choice and Kerr removal: the analyzer correction per occupation | correction per occupation, for the branches in use | `phase_correction`, `mbr_phase.build_phase_correction`; new figure |

### spectrum: `MBRSpectrumExperiment`

Input: one diagonal time trace per occupation, and the calibration set (stark_cal chain).

| Stage | What it does | Figure | Function now |
|---|---|---|---|
| S1 stack | J0 to J2 per occupation: the acquired `A[row, cycle]` | Re, Im, \|A\| against cycles, all rows in one grid | `reconstruction()`; `MBRTimeTraceSetExperiment.display` shows \|A\| only, for another class; new figure |
| S2 phase frame | `as_acquired`: the 180 deg/cycle branch only. `manual_kerr`: undoes the played correction, applies the correction at another Kerr | per row, the unwrapped phase of `A` before and after, with the played and the target slopes; theory: the phase of `theory_A` | `fitting.qsim.mbr_reconstruction.postprocess_reconstruction`; new figure |
| S2b Kerr choice (if fitted) | Scans the M1 self-Kerr for the best measured-theory peak overlap | score against Kerr, per row and the mean | `self_kerr_scan` (`fit_self_kerr`) |
| S3 time axis, normalization | `t = cycle * T_cycle` (T from `derived_params`); `A / A(0)` | Re A/A(0) against t, measured and theory `theory_A` on the same axes, per row | `analyze_spectrum` computes `theory_A`; no display; new figure |
| S4 local FFT | FFT per row, divided by \|A(0)\|; theory FFT scaled to the measured peak | measured and theory local spectra (map and per row) | `display_result` (top), `display_occupation` (middle) |
| S5 sum, LDOS | Sum over rows; exact LDOS weights | measured sum and theory sum; LDOS sticks | `display_result` (bottom), `display_local_density_of_states` |
| S6 poles | Matrix Pencil (or another pole fitter) on `A` | measured trace and fit per row; FFT with poles; poles against theory levels | `analyze_matrix_pencil_occupation`, `display_matrix_pencil`, `display_matrix_pencil_occupation`, `display_poles` |
| S7 level statistics (complete basis only) | Peaks, multiplicities, gap ratios; SFF; coherent-trace FFT | measured DOS with peaks against exact H; gap ratios with Poisson and GOE; SFF measured and theory | `display_level_statistics`, `display_sff`, `display_coherent_trace` |

`display_peak_finders` (raw and smoothed `find_peaks`) is a side figure. It is not a stage.

### disorder: `MBRDisorderEnsembleExperiment` (parts are spectra)

| Stage | What it does | Figure | Function now |
|---|---|---|---|
| D0 the disorder | Draws the detuning pattern of each realization (seed, strength, norm or RMS) | onsite detuning per mode and realization; its RMS and norm | `plan_diagonal_disorder`, `mbr_disorder.disorder_direction`; new figure |
| D1 to D6 per part | The spectrum chain S1 to S6 in the manual-Kerr frame of the plan | as S1 to S6, one realization at a time | `analyze_diagonal_disorder`, the part's methods |
| D7 match | Poles against the part's theory levels, within 1.5 FFT bins | poles and levels with match lines; counts of missing and spurious | `display_levels`, `mbr_disorder.match_levels` |
| D8 gap ratios | Cuts `edge_fraction` of the levels at each edge; adjacent-gap ratios | per realization, measured against theory ratios | `mbr_disorder.adjacent_gap_ratios`; new figure |
| D9 pool | Pools over realizations | histogram with theory, Poisson, GOE; realization means | `display()` panels 1 and 2 |
| D10 SFF (complete basis only) | Tr U(t) and the form factor over realizations | SFF measured; theory from each part's `theory_A` on the same axes | `display()` panel 3, `mbr_disorder.trace_and_form_factor`; theory overlay new |

### disorder_pairs: the same class, the old section 7-2 data

As disorder, with these differences:

- J0 matters: each pair can be in two time chunks (cycles 0-398 and 400-466 for
  `sep07_pairs_K52p3_g29p2`). The conversion joined them (one trace of 234 points, step 2). The J0
  figure shows the seam.
- The pulse played no Stark correction. The analysis-side correction of the old notebook is only in
  `converted_from.source_notes` of each file. S2 must show which correction the analysis applies.
- The parts hold the theory-selected diagonal pairs only, a subset of the 35 states (for example
  14 in `sep07_pairs_K52p3_g29p2`, first realization), so the spectra are projected. There is no
  SFF (D10).
- The off-diagonal pairs (`offdiag_manifests`, `MBRTimeTraceSetExperiment`) are not in the chain.
  They have no encoder pad.

### orthogonality: `MBROrthogonalityExperiment`

| Stage | What it does | Figure | Function now |
|---|---|---|---|
| O1 columns | J0 to J2 per initial occupation; sweep = decoders | \|A\| per decoder and the IQ points, per column | `MBROrthoColumnExperiment.display` |
| O2 raw matrix | Stacks the columns: `M_raw[decoder, encoder]` | \|M_raw\| and its phase | `display()` panel 1 shows \|M\| after O3 |
| O3 analysis correction (q > 0, converted jobs only) | `M = M_raw * exp(-i q * correction)`; at q = 0 nothing changes | phase of M_raw and of M, the difference | `analyze()`; new figure |
| O4 normalization | `\|M_ji\|^2 / (\|M_ii\| \|M_jj\|)`; column leakage | off-diagonal map; leakage per column; theory: the identity | `display()` panels 2 and 3; leakage plot new |

### propagator: `MBRHamTomoExperiment` (parts are orthogonality matrices)

| Stage | What it does | Figure | Function now |
|---|---|---|---|
| P1 parts | The orthogonality chain at each depth q | as O1 to O4 per q | the part's methods |
| P2 stack | M_q over q | \|M_q\| per q | `display()` without a calibration |
| P3 endpoint normalization | Divides by the q = 0 self-returns of the calibration set | \|M_q\| before and after, per q | `fitting.qsim.mbr_propagator.analyze_propagator_dynamics`; `display()` shows only after |
| P4 spectrum | GEVP of M_q against M_0; finite difference with [0, q, 2q]; shared-step fit | eigenvalues on the unit circle; eigenfrequencies, raw and corrected; theory | `analyze_shared_step`, `display_shared_step` |

Theory for P4: `analyze_shared_step` has the N = 1 star spectrum written by hand. Proposal: take
the levels from `theory.qsim.central_boson.fixed_n_hamiltonian` (couplings, detunings and Kerr of
the set), as the spectrum chain does; then N > 1 has theory too.

## Duplicated or ad-hoc logic

1. J1 and J2 are the same ten lines in three job classes (`MBRTimeTraceExperiment.analyze`,
   `MBRStarkCalExperiment.analyze`, `MBROrthoColumnExperiment.analyze`). One function would give
   one J1/J2 figure for all kinds.
2. Four normalizations by the first point: `reconstruction()` (`A_norm`, complex),
   `postprocess_reconstruction` (complex, diagonal rows only), `analyze_spectrum`
   (`fft_normalization`, the magnitude \|A(0)\| only), and `trace_and_form_factor` (uses `A_norm`).
   They differ in the phase of A(0). Check that each is the intended one.
3. The theory spectrum is scaled to the measured peak in `analyze_spectrum` and again per row in
   `display_occupation`. The comparison is of shape only. An absolute comparison (both normalized
   by \|A(0)\|) is possible in S3, in the time domain.
4. Peak finding in two places: `display_peak_finders` (`find_peaks` and a Savitzky-Golay filter,
   fixed `height` and `prominence`, `plt.show()` inside) and
   `fitting.qsim.level_statistics.analyze_level_statistics` (its own prominence rules).
5. `self_kerr_scan` (in `experiments/qsim/mbr_spectrum.py`) is an estimator that also prints,
   plots and calls `display_occupations`, and it changes `spectroscopy_expt.data`. By the repo
   rule, the scan goes to `fitting/`, and the plot to a display method.
6. The fixed-N Hamiltonian is built in `analyze_spectrum`, again in
   `MBRDisorderEnsembleExperiment._analyze_part` (for `theory_kerr_MHz`), and by hand for N = 1 in
   `analyze_shared_step`.
7. `endpoint_calibration` (`mbr_ham_tomo.py`) analyzes the calibration jobs again and reads
   `saved_parameters`. `MBRCalibrationSetExperiment.analyze` already gives the same
   `complex_returns` and hardware.
8. Side effects of display: `MBRSpectrumExperiment.display()` also draws the level statistics;
   `MBRCalibrationSetExperiment.display()` draws the job grid but returns only the summary figure;
   the ensemble `display()` runs `analyze()` if needed.
9. The saved top-level files keep the result of each stage only in part (see part 1). For the
   chain, each stage needs its input in the file, or a file one level down that has it.

## Choices for guan

- The figures of a stage: in a display method of the class (the repo pattern), or in one
  `display_stages()` per class that draws the chain in order. The second makes the chain easy to
  put in a vault note.
- J0 and J1 need the job files. Proposal: draw them for one or two example rows per data set, not
  for every job, so that the chain stays short and the load stays fast.
- For the theory overlay in S3 and D10: the Hamiltonian of the analysis frame (its Kerr), as now.
