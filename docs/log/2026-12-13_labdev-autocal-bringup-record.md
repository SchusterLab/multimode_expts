# Autocal night plan on labdev (bf5): ready state, job plan, 0.45 mA plan (2026-12-11)

## What is ready

- Branch `labdev-autocal-night` (pushed, head `958c0e2`) = `origin/labdev` + merge of `origin/main` (clean) + one commit.
- `mmlab/autocal.py`: phases `floquet` and `acceptance` added; `storage_mode` takes a list (`4,5,6,7`) and sets the modes of storage, floquet and acceptance; `walk_n` (default 3); the job runs through `experiments.autocal.supervise` (recovery rules, skip of a storage / Floquet mode with values kept, as on main; `recover=false` for a plain run); Floquet phase-matrix steps get the v2 port of `SidebandStarkAmplificationProgram` as `ExptProgram`; `ladder_bare_frame` is replaced by main's `ladder_frame` (default `rest`). Result has `recoveries` and `skipped`.
- Every class of the 124-step plan has a v2 port (`port_status` empty of errors).
- One fix in `experiments/autocal/_ladder.py`: the ladder amplitude Rabi default scan reached gain 33350 (> 32766). v1 accepted it, the v2 port refuses it. The scan now stops at full scale (73 points instead of 75).
- Tests, separate venv `~/.venvs/labdev-mm` (Python 3.12, qick slab-0.2.450.1, labdev requirements): `tests/labdev` + `tests/test_autocal*.py`: 545 passed, 13 skipped, 50 s. Repo uv env (qick v1): `tests/test_autocal*.py` 33 passed, 9 skipped.
- Whole plan on the mock soc (`LabdevStation.offline`, checks forced to pass so every step runs; reps 2, sweep_npts 2): all 137 steps (124 with an experiment) build, compile and acquire: readout+qubit 12/12, ladder to |3> 46/46, manipulate 5/5, storage S4-S7 32/32, floquet 16 EA + 24 phase pairs, acceptance 2/2. Script: `/private/tmp/claude-502/s/043953499141/scratchpad/whole.py` (scratch; the same check is in `test_floquet_and_acceptance_run_on_mock` for one mode + one pair).
- Not tested: the real checks on real data (mock data is zeros), timing on v2, the coupler source on bf5 (offline station says "no source on this simulated setup").

## Decision: node by node, one job per phase / rung / mode

Not one 3-hour job. About 13 jobs, each a few to ~35 min (v1 estimate, 3.2 h total). Reasons: the labdev queue is FIFO one job at a time and shared with Dave's agent; each job's write-back moves only `flux-0.15mA`, so the next job starts from the values that passed; after each job we read the result (recoveries, skips) and decide. Inside a job supervise still handles the routine recoveries.

| # | job args (all with `--config flux-0.15mA coupler_A=0.00015 ladder_top=3 storage_mode=4,5,6,7`) | steps | v1 est. |
|---|---|---|---|
| 1 | `ladder=readout,qubit` | 12 | 13 min |
| 2 | `ladder=ladder stop_at=ladder.f0-g1.<last>` (rung 0) | 13 | 24 min |
| 3 | `ladder=ladder start_at=ladder.g1-e1.<first> stop_at=ladder.f1-g2.<last>` | 12 | 23 min |
| 4 | rung 2 (g2-e2 .. f2-g3) | 12 | 23 min |
| 5 | `ladder=manipulate` | 5 | 15 min |
| 6-9 | `ladder=storage steps=storage.M1-S4.*` (then S5, S6, S7) | 7 each | 11 min each |
| 10 | `ladder=floquet steps=floquet.M1-*` | 16 | 10 min |
| 11 | `ladder=floquet steps=floquet.phase_coarse.*` | 12 | 18 min |
| 12 | `ladder=floquet steps=floquet.phase_fine.*` | 12 | 18 min |
| 13 | `ladder=acceptance` | 2 | 6 min |

(Use `steps=ladder.g0-e0.*,ladder.e0-f0.*,ladder.f0-g1.*` etc. for the rungs; simpler than start_at/stop_at names.)

## First device job (only after the user says go)

From a checkout at `958c0e2` (submit takes HEAD of the cwd repo):

```bash
labdev config branch bf5 flux-0.15mA main
```

```bash
labdev submit bf5 mmlab.autocal:autocal --config flux-0.15mA --wait ladder=readout,qubit coupler_A=0.00015 ladder_top=3 storage_mode=4,5,6,7
```

Check before: `labdev check bf5`; the engine env has qick 0.2.450.1 and can fetch branch `labdev-autocal-night` (job_repos). Open question: the `main` config at bf5 is the start values. Is it close to last night's 0.15 mA cold branch (`261210-0.15mA-cold`: HW-20261211-00059, M1-20261211-00035, FL-20261211-00058)? If not, a `--values FILE.yaml` seed from that v1 branch (as `seed_sections`) would save the cold-start recoveries. Known v2 issue: qick GAUSS_BUG (1.34x Gaussian amplitude) affects every Gaussian pi gain; the ladder amprabi steps recalibrate the gains, but storage/Floquet use flat-top pulses (check).

## 0.45 mA plan (not run; needs the user's decision)

It is a cold start (vault note open item 5): no 0.45 mA calibration exists for the ladder sidebands, the storage swaps or the Floquet pulses.

1. Coupler (corrected 2026-12-12): v2 does what the v1 worker did. Every mmlab job ramps the coupler yoko to its own config's `hw.yoko_coupler.current` (or `expt.coupler_current`) before each experiment (`LabdevStation.set_coupler_for`; autocal calls it before every step). `avoid_yoko` is only for a wedged yoko. Dave's agent's jobs on 12-12 set 0.15 mA from `main` this way. So the bias points do not interfere: each job sets its own. Only `avoid_yoko` jobs measure at whatever is left. No time slot is needed, only the right value on the branch. Set `hw.yoko_coupler.current: 0.00045` on `flux-0.45mA` itself (autocal's `coupler_A` sets it only in memory for that job).
2. Config: `labdev config branch bf5 flux-0.45mA flux-0.15mA` (start from the 0.15 mA result), `coupler_A=0.00045` on every job.
3. What moves with flux: the f0-g1 and f-g sideband frequencies (flux-dependent, no seed table: open item 5); storage swap frequencies and gains (and L6: frequency moves with gain on every mode); M1 frequency, chi, Kerr; the Floquet pulses. The qubit and readout should move little.
4. Order: readout+qubit; then the f0-g1 chevron or a wide f0-g1 scan first (the seed may be MHz off); the ladder rung by rung with `overrides` that widen the first scans; storage with the wide weak-spec step (cold-start node) per mode; then Floquet and the walk. Expect more stops; each stop is a finding for the design.
5. Time: about 3.2 h at the v1 estimate, likely 1.5-2x for a cold start.

## 2026-12-12 afternoon: f0g1 vs flux map and rough Kerr per bias

- f0g1 map (9 chunk jobs cn2kf..cszp3, flux-0.15mA, coupler −1..1 mA step 0.05, gain 2500, 2 µs, 250 reps): line in every row (9-22σ). Minimum 1967.7 MHz at −0.21 mA, maximum 2005.1 MHz at +0.76 mA, period ≈ 1.95 mA. The map reads ~1.9 MHz above the chevron value at 0.15 mA (probe power). Data: scratch `map_chunks.npz`.
- Branches (from flux-0.15mA, coupler value + f0g1 seed from the map): `flux-m0.21mA`, `flux-0.45mA`, `flux-0.76mA`. Three junk branches with spaces in the name (zsh word-split error, e.g. `flux-0.45 0.00045 1998.4mA`) exist; no delete in the CLI.
- Rough Kerr K = Δge + Δef − Δsb (rung 0 → 1, table values after the n1 map). 0.15 mA: −43 kHz (EA values without n1 map: −59). 0.45 mA: −30 kHz (EA values: −16). The f1-g2 n1-map centres spread 28 kHz at 0.45, so K is ±~20 kHz; drive Stark shifts enter directly. Not below 5 kHz, so no 0.45 bring-up yet.
- 0.45 mA issues: f1-g2 qspec too weak (SNR 2.8); f0-g1 qspec read +3.5 MHz above the chevron; the f1-g2 EA rows lose contrast from N ≈ 7, so the default EA (N up to 22) fails; short EA (N 1-8, 300 reps) works. v2 first-point bump in EA scans (8/16 sideband scans): fixed by `ea_product` in `experiments/autocal/_util.py` (commit 950fcdd).
- CLI: `labdev config set` hangs when stdin is open (use `</dev/null`); `--wait` can drop ("central closed the connection") while the job runs: poll `jobs.status` instead (scratch `onejob.sh`, `kerr2.sh`).

## 2026-12-12 evening: M1 Kerr from displacement cavity Ramsey (replaces the ladder estimate)

Method: `mmlab.jobs:run` with `single_qubit.t2_cavity_displacement:CavityDisplacementRamseyExperiment` (v2 port existed; no new code). Displace M1 (Gaussian σ 50 ns on `man`), wait t (0.05-5 µs, 125 pts), same displacement with phase 360·rf·t (rf 1.0 MHz), slow photon-selective π_ge (8 µs), read. 300 reps, relax 2.5 ms, one job per gain (~1.5 min each). Gains 224-969 (|α| 0.3-1.3 with gain_to_alpha 0.0013423 from the v2 manipulate step), plus a sign check at drive +100 kHz.

Measured (per-trace fit, model `c + a·exp(-b(1-cos(2πft+φ)))·e^{-t/τ}`; f is a measured quantity, |α|² is from the nominal gain_to_alpha):

| bias | job | gain | drive MHz | f_osc kHz |
|---|---|---|---|---|
| 0.15 | cw7w7 | 373 | 4992.659 | 1102.62 ± 1.68 |
| 0.15 | crb4d | 224 | 4992.559 | 999.66 ± 2.33 |
| 0.15 | crac7 | 373 | 4992.559 | 1002.39 ± 1.69 |
| 0.15 | cytx8 | 522 | 4992.559 | 1003.23 ± 2.03 |
| 0.15 | c54g6 | 671 | 4992.559 | 1012.07 ± 2.27 |
| 0.15 | c62yj | 820 | 4992.559 | 1025.01 ± 2.21 |
| 0.15 | c87nz | 969 | 4992.559 | 1041.94 ± 2.74 |
| 0.45 | c8rt6 | 373 | 4980.04 | 750.62 ± 1.42 |
| 0.45 | cvq4v | 373 | 4980.39 | 1103.59 ± 1.44 |
| 0.45 | cc9dh | 224 | 4980.29 | 1003.00 ± 2.53 |
| 0.45 | c93zn | 373 | 4980.29 | 1000.40 ± 1.42 |
| 0.45 | c5aat | 522 | 4980.29 | 1000.12 ± 1.09 |
| 0.45 | crgg9 | 671 | 4980.29 | 1003.01 ± 0.77 |
| 0.45 | c35gp | 820 | 4980.29 | 1002.50 ± 0.60 |
| 0.45 | c42e8 | 969 | 4980.29 | 1003.53 ± 0.53 |

Sign: drive +100 kHz → f_osc +100.2 (0.15) / +103.2 (0.45) kHz, so f_osc = rf − (f_M1 − f_drive) − (Kerr term).

Model result (global fit of all traces of one bias with the exact Fock-basis evolution of a coherent state, H/h = Δ n + (K/2) n(n−1), so K = f(1→2) − f(0→1), same convention as `manipulate.kerr`; free: K, α scale s, Δ, phase, decay, per-trace offset/contrast; scratch `kerrfit.py`, figures `kerr015.png`, `kerr045.png`):

- 0.15 mA: K = −50.6 ± 0.6 kHz, s = 0.996 ± 0.005 (v1 config value −46.4 kHz). τ 123 µs.
- 0.45 mA: K = −1.7 ± 0.5 kHz, s = 0.898 ± 0.009. No visible decay. f_M1 = 4980.288 MHz (drive 4980.29 − 1.7 kHz).
- Errors are statistical (fit covariance × reduced χ²). The 0.45 sensitivity is limited by the 5 µs window (Kerr phase ≤ 0.08 rad); a longer window would tighten it. A linear fit of f_osc vs |α|² underestimates |K| at small α (the n=0↔1 beat dominates); do not use it.
- The ladder K (−43 / −30 kHz) was wrong at 0.45 by ~30 kHz.

Bring-up at 0.45 mA started (user's instruction: go if |K| < ~5 kHz): branch `flux-0.45mA` with M1 f_ge 4980.2883 and M1-S4..S7 swap/Floquet frequencies shifted by −12.2717 MHz (the M1 move; assumes storage modes do not move). Chain: manipulate, storage S4-S7, Floquet ×3, acceptance (scratch `bringup.sh`, logs `jobs/bu_*.log`). Rung 2 not run yet.

### 0.45 mA bring-up, first results

- Manipulate (c928y) passed: f_M1 4980.2746 MHz (cavity-Ramsey fit 4980.288), gain_to_alpha 0.0012415 = 0.925 × the 0.15 value (independent of the Kerr fit's α scale 0.898), revival_time 1.554 µs.
- Storage swaps are f_S − f_M1 (storage above M1): when M1 moved −12.27 MHz the swaps moved +12.27. My first seed shift had the wrong sign (−12.27): S4 spec at 856 ± 16 MHz found nothing at gain 1000 (cvg59) and 3000 (c5and). A wide scan 820-900 MHz at gain 6000 (cyx6d) shows the S4 line at ~880 MHz (expected 868.66 + 12.27 = 880.93). Seeds now old + 12.2717 for M1-S4..S7 in both CSVs.
- The S4 line at 0.45 is weaker than at 0.15 (dip ~2.5 units at gain 6000 vs ~4 at gain 1000): the parametric swap rate likely follows the coupler's df/dΦ, about half at 0.45. Storage spec now runs at gain 3000 (override). The swap gains may need more than the ±30 % the EA scans allow.
- S4 swap calibration at 0.45 mA, stopped (needs a 2D map or a length Rabi). Jobs c7xwr, c67mv, c9jfk, c22vn:
  - spec at gain 3000 passed on retry (weak line ~880.9); EA freq coarse "passed" at 880.974 by fallback (flat data).
  - EA freq wide/coarse at gain 8987 from 881.45 (c9jfk): sharp product dip at 881.31 MHz (all rows to g) with side dips at 880.5 and 882.15 (symmetric, ±0.82 MHz): resonance ~881.31 with a pulse area far from π. S4 freq now 881.31 on the branch (gain still 8987).
  - EA gain 4500-13380 at 881.31 (c22vn, 150 reps, rows 0-12 pulses): photon returns for gain 4700-5300 and 6500-9500, lost near 5700 and 10600; no π-gain peak. The 0.15 S4 pass (ccsh3) had a clean peak at ~8040. Possible cause: the swap Stark shift moves the resonance with gain, so a 1D gain scan at a fixed frequency is off resonance for most gains.
  - Next (not done): a frequency × length (or frequency × gain) map of M1-S4 at gain ~9000, as in the notebook chevron (cells 123-125), to get the resonance and the swap rate together. S5-S7, Floquet and acceptance not started.

## 0.45 mA storage swaps, round 2 (2026-12-12, jobs cnw86 cv4ws ca98a cdf6c ch9vv)

All five jobs ended ok=false. These are measurements; the pass/fail comes from the autocal checks.

- S1 (cnw86): spec 352.25, EA freq coarse 351.878 (R² 0.80, SNR 8.1). EA gain failed twice (R² 0.53/0.69, x0 3537/3581, near the low end of the 3403–4587 window). Saved: freq 351.878, gain stayed 4003. I reseeded the gain to 3560 by hand (branch @9f92ae72b4fb) for a rerun.
- S3 (cv4ws): EA freq 700.4916 → fine 700.5043 → fine2 700.5004 → 700.5011; gain 6061 → 6052 → 5950. The convergence check failed: gain moved 1.68 % (tol 0.5 %), freq 3.9 kHz (tol 1.5 kHz). Saved: freq 700.5011, gain 5950. Usable.
- S5 (ca98a): wide EA found no clear peak; coarse R² 0.25; gain failed (SNR 1.6). Saved freq 1057.163 is not trustworthy.
- S6 (cdf6c): wide EA no clear peak; coarse 1248.954 (R² 0.76); gain failed twice (R² 0.30/0.47). Saved freq 1248.972 is weak.
- S7 (ch9vv): spectroscopy failed twice; fit x0 1443–1449, at or past the window edge (seed 1426.94). The line is probably about 16–22 MHz above the seed.

Usable now: S2 (524.488, 3876) and S3 (700.501, 5950). Rerun S1 and S6 with EA reps 300 (job chain b11z3qhav).

## Round 3 (S1 cxr5z, S6 c9x3c; both ok=false)

- S1: freq coarse 351.885 (R² 0.76) agrees with the last run. The EA gain scan (3026–4062, seed 3560) failed again with its fit at the low edge, x0 3183 (R² 0.34, amp 0.15). The gain optimum may be below 3000. Next: one wide gain scan, 1000–5000 in steps of 100 (override on storage.M1-S1.ea_gain).
- S6: EA gain passed at 8280 (R² 0.70). The fine freq scan showed nothing (R² 0.07, SNR 0.8). Not usable.
- S7: storage freq seed moved from 1426.94 to 1446.0 (branch @1191756da7f6), after the spectroscopy fits at 1443–1449.

## Round 4 (S1 cg2az wide gain, S7 c7qdn; both ok=false)

- S1: freq coarse 351.885 again (third time). Wide EA gain 1000–5000 (run 11757): the fit "passed" at x0 1464 (R² 0.82), but the product falls steadily from 1.0 at 1100 to 0.26 at 5000, with no peak. Even-N rows also return the state when the swap does nothing, so a high product at low gain proves nothing. The 1464 value was saved by the step; I reverted it to 4003 (branch @1476904ada33). S1 gain: unknown.
- S7: spec 1448.94, EA coarse 1449.159 (R² 0.85, SNR 11.4); saved freq 1449.005. EA gain 7785–10523 failed twice, with the fit at the low edge (8068, R² 0.30/0.32): the same pattern as S1.
- So the EA gain scan cannot tell "no swap" from "π swap" when no clear π peak is in the window. A swap length Rabi at a fixed gain (sideband_general with an M1 photon pre/post pulse) would measure the π time directly. Not run yet.
- Status at 0.45 mA: usable S2 (524.488/3876), S3 (700.501/5950). Good freq, gain unknown: S1 (351.885), S7 (1449.005). Weak: S5, S6. S4 stopped earlier.

## Round 5: swap length Rabi (new step storage_rabi, commit 1ca67d2; job cbj9d)

- S1 at gain 4003 (run 11937): a clean oscillation from 0.02 to 3 µs, first minimum at π = 1.111 µs (SNR 5.6). Applied pi 1.111, h_pi 0.556. S1 swaps. At the earlier bias the π time at this gain was 0.70 µs, so the swap is about 1.6× slower here.
- S7 at gain 9159 (runs 11938–11940, the step's retries widened the scan): a full-contrast oscillation faster than the 0.05 µs sampling (aliased), decaying over ~10 µs. Not like the swap (old π 1.29 µs at this gain). Not used; cause unknown.
- Next: S1 EA refinement with the new π (sm_1d), then length Rabi on S5 and S6 (rabi_56).

## Round 5 results (cb93b S1 EA with π 1.111; c22nj S5 length Rabi)

- S1: EA freq coarse 351.965 (R² 0.91, SNR 14.4), applied. The EA gain failed four times (windows 3403–4587, 2219–5771, 2104–2844), with fits at 3440 / 2475 / 2261 / 3527 and R² 0.17–0.86. The EA gain scan is not reliable for S1 at this bias. S1 counts as usable on the length Rabi: freq 351.965, gain 4003, π 1.111 µs.
- S5: length Rabi at gain 8972, SNR 1.1 / 2.2, no oscillation. Not usable. The job stopped there, so S6 runs alone (rabi_6).

## S6 length Rabi (c498k) and status at 0.45 mA (2026-12-13)

- S6 at gain 8280 (runs 11950/11951): SNR 1.7 / 1.1. The signal stays near the "photon in M1" level (~2.5) with ±0.3 noise and no oscillation. S5 (11948/11949) looks the same. Compare S1, which swings 2.7 → −0.5. So the photon does not leave M1. Two possible causes: the swap frequency is wrong (S5/S6 frequencies came from weak EA fits; the strong spectroscopy lines sit 0.8 MHz lower, at 1056.36 / 1248.12) or the coupling is too weak. Not tested.
- Final at 0.45 mA: usable S1 (351.965 / 4003, π 1.111 µs from the length Rabi), S2 (524.488 / 3876), S3 (700.501 / 5950). Not usable: S4, S5, S6, S7. Floquet and acceptance not run (they need 4 modes).

## 0.40 mA bring-up (user's choice, 2026-12-13)

- Branch `flux-0.40mA` from `flux-0.45mA` (@60e1e08c3bbb, then the seeds, now @f2fe2f9221c5). Coupler 0.0004 A.
- Seeds: the f0g1 map (map_chunks.npz) peaks at 1999.0 (0.40) and 2000.25 (0.45), so −1.25 MHz on all fn-gn+1 frequencies ([1997.4346, 1996.9024, 1996.024, 1997.3]). M1 moved −12.28 MHz for +12.55 MHz of f0g1 between 0.15 and 0.45, so M1 is seeded +1.22 MHz (4981.4946) and every M1-S1..S7 swap −1.22 MHz in both CSVs (written and verified byte for byte).
- Chain (bu040.sh): readout+qubit, rung 0, rung 1, f1-g2 (short EA), manipulate. Then the cavity-Ramsey Kerr (needs f_M1), then storage with length Rabi where the EA gain scan fails.
- cq8k7 readout+qubit: ok. cq29e rung 0: g0-e0 and e0-f0 all ok (ge π 6878 by EA, ef π 5628). f0-g1: qspec 2000.81 (SNR 7.7, again ~3.5 MHz above the chevron), chevron best 1997.312 (seed 1997.435), lenrabi π 0.519 µs. The default f0-g1 EA freq failed twice: x0 1997.2395 / 1997.2404 (consistent), R² 0.73 / 0.26. Resumed with a short EA (N 1–8, 300 reps), as for f1-g2 at 0.45 (bu040b.sh).
- bu040b: c54mm (f0-g1 short EA, n1 map, lenrabi_final), chvt5 (rung 1), c3tf8 (f1-g2, seed f0g1−0.53+2.5, short EA), cz3pt (manipulate): all ok. fn-gn+1 now [1997.3178, 1996.7792, …]. Manipulate: f_M1 4981.6027 (parity_freq 4981.6993, then the cavity Ramsey), revival 1.506 µs, gain_to_alpha 0.0012250, single shot with active reset fid 0.986.
- Cavity-Ramsey Kerr at 0.40 started: drive 4981.60, rf 1.0 MHz, gains 224–969, plus a sign check at 4981.70 / 373 (scratch dispkerr.sh, tag k040).

### Cavity-Ramsey Kerr at 0.40 mA (measured, rf 1.0 MHz, 125 points 0.05–5.01 µs, 300 reps)

| job | gain | drive MHz | f_osc kHz |
|---|---|---|---|
| c4ryg | 373 | 4981.70 (sign check) | 1124.72 ± 1.28 |
| c6z2d | 224 | 4981.60 | 1023.59 ± 2.31 |
| c8dt2 | 373 | 4981.60 | 1020.91 ± 1.37 |
| c2g2g | 522 | 4981.60 | 1022.94 ± 1.03 |
| c25kw | 671 | 4981.60 | 1024.25 ± 0.70 |
| cnz5d | 820 | 4981.60 | 1024.35 ± 0.74 |
| c4eb2 | 969 | 4981.60 | 1025.31 ± 0.56 |

Model (global Fock fit, kerrfit.py, gain_to_alpha 0.00122498): **K = −3.92 ± 0.49 kHz** (statistical), α scale 1.001 ± 0.009, f_M1 − f_drive = −22.0 ± 0.5 kHz → f_M1 = 4981.578 MHz (the branch has 4981.6027 from the manipulate phase). Linear slope 2.37 ± 0.81 kHz per |α|² (underestimates |K|). Summary of K: 0.15 mA −50.6 ± 0.6, 0.40 mA −3.9 ± 0.5, 0.45 mA −1.7 ± 0.5 kHz.
