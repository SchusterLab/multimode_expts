# 2026-12-17: fitting contract (stream A), equivalence record

Code facts only. The contract and the estimator list: `docs/labdev/fitting-contract.md`.

## Trust verdicts on the stored runs

Method: `equivalence_dump.py` runs `tools/trust_replay.estimate` on every run of `tests/data/trust_rules/runs.json` and `autocal_runs.json`, once with the `fitting/` and `tools/` of labdev c8808e3 first on `sys.path` (old) and once with this branch (new); `equivalence_compare.py` compares the verdicts and the key values (files in `2026-12-17_fitting-contract/`, output `equivalence.txt`).

Result: 0 verdict changes in 72 runs. The values that moved by more than 1e-3 (relative):

- Length Rabi (12 autocal runs): depth and snr. The old fit had a free decay origin x0, which only rescales the amplitude, so "the amplitude" was the value at an arbitrary x0. The new fit fixes x0 at the first point, so depth = 2|amp at the scan start| / |Ie - Ig|. Largest moves: c554t 0.96 -> 0.87, c3tf8.8 0.93 -> 1.01, ccc63 0.88 -> 0.87; the refused shallow swaps stay refused (cr9wd 0.48, c8bht unchanged, cbj9d 0.34, cc75h 0.54 refused for its sampling). freq_err moves by at most 2 %.
- Ramsey and displacement Ramsey: decay values of 1e6-1e8 us (not resolved; a flat direction of the fit) move inside that range. Frequencies and their errors agree to 6e-4.
- Resonator ccy4h: f0 error 0.033 -> 0.041 MHz (a hanger fit with Qi ~1e8, nearly degenerate); f0 unchanged.
- Amplitude Rabi: snr by 0.1 % (the same amplitude definition change); pi gains unchanged.

Two fit-level details had to match scipy for the hanger runs: Levenberg-Marquardt without bounds with scipy's own difference step and evaluation limit, and skipping starts that do not converge (curve_fit raises for them). Without these, cexy2, c657v and ccy4h lost their centre error and cx2tv changed its verdict.

## autocal T1: one model

`t1_autocal_old_vs_new.py` fits the stored T1 runs with autocal's old `fitexp` (4 parameters, free time offset) and the new `fit_t1` (3 parameters), each with autocal's check: c5g5v 214.9 us both (ok both), cy5qj.4 22.4 us both on its I channel (not ok both; the stored autocal verdict of that run came from its Q channel, which the fixture does not hold). Figure: `2026-12-17_fitting-contract/t1_autocal_old_vs_new.png`.

## Error bars

`tests/test_fit_contract.py`: the pull (fit - truth) / error over 40 noise seeds has a spread of 0.7-1.4 for T1, amplitude and length Rabi, Ramsey, Lorentzian, error amplification, and for the binomial single-shot errors. The hanger f0 error is conservative (spread 0.67); scipy's curve_fit started at the truth gives the same 0.67, so it is the linearised error of that model, not the code. Mutation check: scaling the leastsq errors by 0.5 fails 6 of these tests.

## Notebook program pin regenerated (multiphoton_calibration)

`tests/data/notebook_asm_golden/multiphoton_calibration__preload_current.txt.gz` was regenerated. On mock data the error-amplification product of cell 17 is constant. The old `fitgaussian` returned its start values for it (centre = the first scan point), and the notebook wrote that as the "fitted" broadband frequency. `fit_error_amplification` refuses constant data ("y is constant (no signal)") and gives NaN, so the notebook stops at `int(NaN)` in cells 17 and 27 (and 18, 28 that use their results). The pin now lists those cells as failing on mock data and no longer holds the cell 17 gain-scan programs (the same ErrorAmplificationProgram as cell 15, which stays pinned) and 2 of the 4 cell-27 qsim programs. The other groups are unchanged; the floquet notebooks' pins did not change.
