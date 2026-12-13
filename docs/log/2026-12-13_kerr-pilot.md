# 2026-12-13 Kerr pilot: cavity-Ramsey Kerr estimator (theory/ + fitting/)

Branch `labdev-guan/kerr-pilot` (from `origin/labdev` @ ea64396). Author: Claude, for guan. First step of
the labdev-native refactor; the template for the next estimator steps.

## What was done

- `theory/cavity_kerr.py` (numpy only): `kerr_ramsey_p0` (P(vacuum) of the displacement cavity Ramsey with
  Kerr, exact in the Fock basis, H/h = D n + (K/2) n(n-1)), `rigid_ramsey_p0` (its K = 0 closed form),
  `kerr_ramsey_p0_dephased` (all Fock phases random), `poisson_cutoff` (n_max for a 1e-12 Poisson tail).
- `fitting/cavity_kerr.py`: `fit_kerr_ramsey(traces, rf, gain_to_alpha)`: one global least-squares fit of
  K, alpha scale, D, phi0, decay and per-trace offset/contrast to a gain sweep. Flat result dict with
  `_err` pairs, never raises (`ok=False` + `reason`). No labdev import.
- `tools/kerr_fixture.py`: `traces_from_runs(job_codes)` reads labdev runs (read only); its `__main__`
  writes `tests/data/cavity_kerr/cavity_ramsey_runs.json` (22 runs, 3 sets, with provenance).
- `tests/test_cavity_kerr.py`: model identities, synthetic recovery and pull calibration, the bias of the
  old rigid-blob + linear-fit method, failure cases, real-data pins from the fixture.
- Not changed yet (next step): `CavityRamseyGainSweepFitting`, `experiments/qsim/kerr.py`,
  `experiments/qsim/cavity_ramsey_flux_excursion.py`, mmlab.

## Decisions (Claude; for guan to review)

- Weights: per-trace noise from the MAD of second differences, so `chi2_red` is a real test. The scratch
  `kerrfit.py` weighted by std(y); that stays as `weights="std"` only to reproduce its numbers.
- A free phase offset per drive frequency other than the reference (`phase_per_drive=True`, default).
  Reason: the sign-check traces (drive moved) want a phase offset proportional to the drive offset (the
  pulses have a length), and without it the K of one set depended on which sign-check trace was kept.
- The dephased term is `sum_n p_n^2` (phase average), not the sample mean of P0 over the scan.
- `ok` also needs K resolved: one standard error of K must give at most 1 rad of Kerr phase over the
  window at the largest |alpha|^2, and no other refined minimum may fit within delta chi2 < 9. A small K
  that is well measured is ok; K need not differ from 0.

## Found

- The scratch `kerrfit.py` multiplies P0 by an extra e^{-|alpha|^2}. It is constant per trace and the free
  contrast absorbs it, so its K values are not affected.
- Two of the three reference numbers in the handover note come from fits that left out one sign-check
  trace (found by refitting; the note does not say so). The tests pin both the reference fit (same traces
  and options) and the default fit on all traces.
- Start values: the top-N grid points of the cost often sat in one basin. The starts are now the local
  minima of the cost profile over K; at small |alpha| two K minima can fit equally well, which the
  ambiguity test reports.
