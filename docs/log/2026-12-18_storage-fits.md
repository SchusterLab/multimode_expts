# 2026-12-18: storage, Floquet and walk estimators on the fitting contract (stream I), equivalence record

Code facts only. The contract and the estimator list: `docs/labdev/fitting-contract.md`. Branch `labdev-guan/storage-fits` (from labdev 693ae77).

## Data

`tools/trust_fetch.py storage` (labdev read only) cached every stored autocal run of the storage, storage_rabi, Floquet and acceptance phases of bf5: 419 runs, 12-11 to 12-14, branches flux-0.15mA (82), main (63), flux-0.45mA (85), flux-0.40mA (189). `tools/storage_fixture.py` wrote:

- `tests/data/storage_fits/runs.json.gz` (0.9 MB): per run the arrays the step reads (signals to 6 digits, scan axes to 10), the readout levels, the expt values, the stored run record, the swap table row at the run's start, and `pinned`: the decision of labdev 693ae77 (ok, value of the first change, window move).
- `tests/data/storage_fits/tables.json`: per branch the storage and Floquet tables at the first and last run, M1 f_ge, the calibrated swap frequencies and the spectroscopy lines.

The stored EA products reproduce from the stored rows and the run's levels on all 238 EA runs.

## Equivalence (`2026-12-18_storage-fits/storage_equivalence.py`, `compare.py`, output `equivalence.txt`)

Method: `tools/storage_replay.evaluate` runs the autocal step's own `evaluate` closure on each stored run (a stand-in station with the run's table row, a stand-in Experiment with the stored arrays). It ran once with `experiments/`, `fitting/`, `theory/` of a `git archive` of 693ae77 first on `sys.path` (`decisions_693ae77.json`) and once with this branch (`decisions_new.json`).

Result: 0 decision changes in 419 runs (ok and window move), 0 value changes except the storage chevron f0: 8 of the 12 accepted chevrons move by 0.2 to 4.8 kHz (the row fit of the contract fixes the decay origin at the first length; the old row fit had a free origin and free start phases). Figure panel (a).

The pins in `tests/test_storage_fits.py` hold this on every run (chevron f0 within 5 kHz, all other values to 1e-9).

Not a change, but a fix with no stored case: the mirror-centre fallback of the coarse frequency step (finding 17). The old rule passed rows of pure noise whose mirror centre fell in the middle of the window (their product is dark almost everywhere, so the baseline test passes). The new rule needs a mirror quality >= 0.75. The stored scans that used the fallback with a dark baseline have 0.79 to 0.98 (cb93b 0.79, cgb5v 0.95, cf5hb.5 0.98), the stored noise scans 0.40 to 0.50, synthetic noise rows 0.1 to 0.4 (panel (b)). So cgb5v (R^2 0.16, the case of finding 17) still passes, by its symmetric pattern; the fit quality the fallback needs is the quality of the mirror fit, not of the Gaussian it replaces.

Behaviour added, no stored case: when a storage chevron fails only because of its window (f0 at or past an edge, or the rate minimum not bracketed) and the rate fit is good, the step moves the window centre to f0 and repeats once (finding 4). None of the 7 refused stored chevrons qualifies (their rate fits are bad or have fewer than 3 rows).

## The storage row rule

The ladder chevron counts a row only with one period in the length scan (stream F; a drift of noise fits as a slow sine). A slow storage swap (0.40 mA M1-S6, pi 7.4 to 14.7 us in 4.9 or 9.8 us scans) has 0.56 to 0.75 period in its resonant rows, which are its cleanest rows (R^2 0.98 to 0.99). With the ladder rule cc4hh and c7mqr.2 are refused (4 rows; autocal accepted them, and the length Rabis after them confirm pi). `chevron.STORAGE_FIT` counts rows from half a period and with 0.15 of the largest contrast: all 19 stored verdicts are kept. The storage check adds the start level of the resonance row, rows on both sides of f0, and a row step of at most 1.5 rates (the accepted maps: 0.27 to 1.05).

## Seed rules (`theory/storage_seeds.py`, `tests/test_storage_seeds.py`)

On the stored tables of the three bias points:

| Rule | Test | Result |
|---|---|---|
| M1-Sj = M2-Sj + median offset of the known modes (finding 5) | leave one out, each calibrated mode | 0.15 mA: -0.67 to +1.11 MHz; 0.40 mA: -1.32 to +0.53; 0.45 mA (S1-S3): -0.91 to +1.27. Offsets 166.0 / 176.1 / 177.3 MHz. S7 at 0.40 mA from S1-S6: 0.2 MHz off (the stored seed was 22 MHz off) |
| another bias as the reference | 0.15 mA table, leave one out | 0.40 mA: -0.83 to +1.26 MHz; 0.45 mA: -1.54 to +2.02 |
| M1 shift only (no mode known) | swap = f_S - f_M1 | 0.15 -> 0.40 mA: 0.0 to +1.9 MHz; 0.40 -> 0.45 mA: -0.26 to +0.72 |
| shift model, rate linear in gain (finding 15) | 0.40 mA M1-S6 | pi 14.71 us at 1500 -> 7.41 at 3000 (1 %); f(2987) = 1247.42 MHz (EA 1247.4218); f(7336) about 1249.8 MHz, above the window of cdk79 (1246.52-1247.72) |
| chevron window 6 rates in 11 rows, lengths to 1.5 periods (finding 16) | S4 pi 1.68 us: 1.79 MHz; S6 at 3000: 0.40 MHz | step 0.6 rate |
| length Rabi window 3 pi (finding 12) | S5 pi 2.49 us: 7.5 us, 40 points per period | |
| Floquet gain: g_s pi_s / (N (L + 3 sigma)) (finding 14) | calibrated 0.15 mA Floquet gains | S1, S3, S4, S5, S7 within 0.5 %; S6 +3.1 %; S2 +23 % (its stored pi may belong to another pulse) |
| Floquet frequency: shift model through the gain-1000 line and the swap (finding 14) | calibrated 0.15 mA Floquet frequencies | S4 +1, S5 +8, S6 +17, S7 +13 kHz |

Figure panels (c) and (d).

## Finding 14: what scan finds a Floquet start at a new bias

The failed 0.40 mA start: ch66y (the coarse frequency scans of S1-S5, 0.8 MHz each, 7 rows) and c2rva (S4 gain scans up to 49 000 wide). Their gains are what the gain rule above gives (S4: 6185 vs 6180). Their frequencies were the storage frequency minus the 0.15 mA Floquet offset (S4: 878.40 MHz); the shift model with the 0.40 mA spectroscopy line (at gain 3000, 878.66 to 879.03 MHz over three runs) puts S4 between 878.7 and 879.0 MHz. In no row of ch66y does P_e pass 0.85 anywhere in the window; the off-resonant level is 0.6 to 0.7 (at 0.15 mA the rows read about 0 off resonance and 1 at the peak). So the rows do not show the swap at all, and the frequency cannot be read from them; the dips near storage - 0.4 MHz (S3, S4, S5) are where the seed put the window centre.

Proposal for stream J (a `floquet.<row>.locate` node before the EA steps):

1. Seed: gain from `floquet_gain` (calibrated swap gain and pi of the same bias), frequency from `floquet_freq` with a spectroscopy line at gain <= 1000 (the 0.15 mA lines were at 1000; the 0.40 mA lines at 3000 scatter by 0.37 MHz). If no such line: the shift model through the chevron f0 at two gains (`fit_shift`).
2. Scan: a Floquet chevron at the seeded gain (`FloquetChevronExperiment`, ported: detuning x Floquet pulse length, pi_frac pulses played), detuning +-0.4 MHz around the seed, fitted with `fitting.chevron.fit_chevron` (`STORAGE_FIT`, `AUTOCAL_STORAGE`). f0 is the Floquet frequency; the rate on resonance (per us of pulse) against the target 1 / (2 pi_frac L_eff) corrects the gain (rate linear in gain). The rows must start at the photon-in-M1 level and reach the dark level; if they do not (as in ch66y), the step stops with a readout or preparation reason instead of scanning further.
3. Then the existing EA steps with their 0.1 MHz and 25 % windows.

Device time this needs (not run): one chevron per mode, about 21 detunings x 30 lengths at 100 reps. `FloquetChevronExperiment.analyze` still fits each row with the positional `fitdecaysin`; the node should call `fit_chevron` on its arrays.

## Experiments

`SidebandGeneralExperiment` (1D: `assess_length_rabi`; 2D: `fit_chevron` with `STORAGE_FIT` and `TRUST_STORAGE`), `FluxSpectroscopyF0g1Experiment` (`assess_lorentzian` on all points), `SidebandStarkAmplificationExperiment` (periodic product fit, `check_stark_phase` with `STARK_TRUST`), `ErrorAmplificationExperiment` (`check_error_amplification` with `error_amplification.TRUST`), `SidebandT1GeneralExperiment` (`assess_t1`), `QsimCavityT2Experiment` (`assess_ramsey`) now have trust rules; their display() reads the named results (`fitting/display.py`). `tools/trust_replay.estimate` knows them. Of these classes only ErrorAmplification has stored `mmlab.jobs:run` runs (8, not in a fixture).

## Deleted

`experiments/autocal/_storage.chevron_fit`, `_fit_row`, `sym_center`, `sharp_peak` (now `fitting.storage.mirror_center`, `sharp_peak`), `_util.ea_fit`, `_walk.walk_metrics`, `walk_verdict`, `window_us`, `LIMITS` (now `fitting.walk`), `_floquet.MIN_AMP`, `MIN_SNR`; `fitting/fit_utils.py` (its readers use `fitting.oscillation`); `LengthRabiFitting` (its readers, cells of guan's `multiphoton_calibration_v2 guan.py`, `qsim_wigner.py` and jonginn's `Autocalibrate.py`, `single_qubit_manualcalibrate.py`, `Multiphoton_Debugging_notebook.py`, now call `fit_length_rabi`; those cells read `results['pi_length']`, which LengthRabiFitting never wrote, so they were already broken).

## Tests

`tests/test_storage_fits.py` (33) and `tests/test_storage_seeds.py` (13): known truth and the pull spread over 40 seeds (storage chevron f0, swap EA centre), the failure reasons, never raising, the pins on all 419 runs, the Experiments' trust rules. Mutation checks (each restored; stale bytecode cleared): the one-period row rule for storage fails 2 tests; no mirror-quality limit fails 1; an inverted start level fails 2; the walk fidelity without the square root fails 1; RAMP_FACTOR 0 fails 1; the wrong sign of the M1 shift fails 2; the Floquet rule without the peak test fails 1; no bracket test fails 1; no product baseline fails the EA pins.
