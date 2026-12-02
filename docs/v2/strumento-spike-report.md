Status: current, 2026-10-30. Result of the first conversion spike; the plan is
`docs/v2/migration-plan.md`.

# tProc V2 + Strumento: conversion spike

Five real experiments of the last weeks were converted to tProc V2 on top of Strumento, on a new
foundation (package `multimode/`). Everything ran offline: real V2 assembly (Strumento's mock
with the board's V2 `dump_cfg()`), toy shots. No board, no job server.

## Verdicts

| Experiment (V1 user, source) | V1 code for it | New | Verdict |
|---|---|---|---|
| f_n-g_(n+1) length Rabi (jonginn, `multiphoton_calibration_v2_jonginn.ipynb`) | cell ~107 lines + `length_rabi_f0g1_general.py` 268 + MM_base | 1-line call; class 95 lines incl. plot and toy | **Done.** Length sweep is a tProc loop |
| M1-Sx swap error amplification (seb, autocal `storage.*.ea_*`) | `_ea_kw` 15 + `error_amplification.py` 520 | 1-line call; class 116 | **Done.** 2N swaps as a hardware repeat or unrolled; gain or freq |
| Hold-time decay of \|f,n> (guan, `yoko450ua_calibration.py` cells 5, 8: Histogram jobs as a sweep) | 21 jobs + ~35 lines of classification in the cell + `single_shot.py` 299 | 1-line call; class 141 | **Done.** References and tests in one experiment; every shot kept; a uniform hold grid is one program per preparation |
| Multiparity confusion matrix (jonginn, guan) | `multiparity_confusion_matrix.py` 94 + `multiparity.py` 297 + `qsim_base.py` 1287 | 1-line call; class 87 + gate 20 | **Done.** On-board branch picks the second Ramsey phase |
| Floquet train with phase ledger (core of FockPopulation / MBR) | `floquet_train.py` 779 + `floquet_phase_frame.py` 85 + `floquet_register_bank.py` 173 + `floquet_timing.py` 326 | class 104 | **Done with a Strumento change** (named-repeat sweeps, below). Without it: about 250 cycles at most (wave memory) |

The full AGP/MBR experiments (disorder detunings, loading several storage modes, dark-mode
readout) are not converted. They compose the ledger above with gates that exist now.

"Done" means: compiles to V2, keeps every read, recovers the toy model's truth through its own
analysis, writes HDF5 and proposes a typed calibration update. It does not mean it was run on
the device.

## Does the one-line promise hold?

For the call, yes: each cell above is one line plus an optional plot. Not because of Strumento
alone. Three things deliver it:

1. **Strumento** gives the pulse IR (`Seq`, `Pulse`, `Sweep`, `Loop`, `Branch`, `Repeat`), the
   compiler to V2, the mock and the realized sweep axes. The V1 Program bodies (register math,
   `set_pulse_registers`, `sync_all`) disappear entirely.
2. **Our gate layer** (`multimode/gates.py`, 368 lines): `dev.ladder.f_state(2)`,
   `dev.swap("M1-S4", "hpi")`, `dev.swap.floquet(...)`, `dev.reset.full(man=True, herald=True)`,
   `dev.man1.multiparity()`, `dev.readout.measure(lane)`. This replaces `prepulse_creator2`, the
   7-row arrays, `active_reset` and `multi_parity_readout`. The cqed pack of Strumento is not
   used: its ladder routes every rung to the sideband line, its reset is ge only, and it has no
   swap table.
3. **Our experiment base** (`multimode/experiment.py`): typed `Params` with defaults (no
   defaults dict in the notebook), `prep=` (any `Seq`), every read kept by lane, host axes,
   HDF5 with params + device model + compiled program + versions, and `CalUpdate` proposals that
   nothing applies until someone accepts them.

A converted experiment is `Params` + `body()` + `analyze()` + `proposed_updates()`: 30 to 60
lines; plot and toy model add about 30.

## Foundation (package `multimode/`, 2015 lines in total)

- `device.py`: the typed device model (Pydantic, `extra="forbid"`): scalars, units in the
  names, one place for each quantity (f0-g1 only in `ladder.fg[0]`), placeholders dropped at
  conversion, `scratch` for new parameters, `provenance` per path, `schema_version` +
  `MIGRATIONS`. `load_v1_version(HW, M1, FL)` converts V1 config versions (read-only).
- `pack.py`: model -> Strumento `Device` (wiring, elements, `dev.<name>` namespaces).
- `gates.py`, `experiment.py`: above. `analysis.py`: classification and three fits.
- `toy.py`: `ToySoc`, real assembly + toy shots from each experiment's `toy_model`.
- Tests: `pixi run -e v2 pytest tests/v2` (20 tests); skipped in the default env.
- Demo: `measurement_notebooks/v2_spike/strumento_demo.py`.
- Env: `pixi run -e v2 ...` (qick 0.2.418, Strumento editable from `C:\python\strumento`). The
  default env is unchanged in content; its local qick moved into a `v1` feature.

## Found on the way (V2 and firmware facts)

1. **Sweep steps are integer generator cycles, rounded down.** A 19.8 ns step plays as 17.5 ns;
   a length sweep asked to end at 1.2 us ended at 1.06 us (12 % short). Strumento reports the
   played axis, so fits are right, but the request is silently off. `gates.time_grid` snaps the
   request to whole cycles.
2. **V2 flat-top halves need >= 3 fabric cycles.** The Floquet swaps (2 ns ramp sigma) cannot be
   V2 flat-tops; they play as one sampled envelope (`Arb`). V1 had the same limit
   (`preload_flattop`).
3. **Wave memory has 1024 entries.** Each distinct pulse (a new phase) takes one. An unrolled
   train of 4 Floquet steps runs out at about 250 cycles; the error is `integer2bin: number 1024
   is bigger than 1023`.
4. **qick V2 can step a pulse parameter in a plain hardware loop** (`close_loop` increments wave
   sweeps on that loop's name and restores them after). Strumento could not say it: a `Sweep`
   could only bind to an acquisition `Loop`.
5. Strumento gaussians are always 4 sigma long; V1 f0-g1 and flux ramps were 6 sigma. Flat-top
   lengths need recalibration on V2 anyway.

## Strumento changes and requests

Made and tested (clone `C:\python\strumento`, branch `feat/named-repeat-sweeps`, 3 files,
+42 lines, `tests/core/test_named_repeat.py`): `Seq.repeat(body, n, name="cycle")` makes a
named repeat; `Sweep(..., on="cycle")` in its body steps on every pass, with no acquisition axis.
The Floquet train is 114 instructions for 1 to 800 cycles (unrolled: 8 per cycle, plus 4 pulses
per cycle). Ready to propose as a PR.

To request (or contribute):

1. Per-shot data from the board in the Runner, by read: our `ShotRunner` (20 lines, uses
   `get_raw()`) and a lane name on `Measure`.
2. Warn when a time sweep's realized step differs from the requested one (fact 1).
3. `n_sigma` on `Gaussian` / `FlatTop`; automatic `Arb` fallback for short flat-top ramps
   (fact 2); a clear error for wave-memory overflow (fact 3).
4. One gain unit at the user API (now int codes in YAML, fractions as scalar overrides, int
   codes in sweeps).
5. Core reads `calib.readout.relax_delay` / `trig_offset` by name from any pack: make it a
   declared protocol.
6. Windows: 51 of 3065 tests fail on Windows. 30 are the `mcp` extra (SDK 2.x installed); the
   rest: CRLF in task-record files, Windows paths in regexes, `/tmp` paths, signals.
7. Brad's ledger item BUG-20260918-07 (V2 pi gain about 2x V1) compares to a pre-warm-up V1
   value; a same-day comparison is needed.

## Not done, and risks

- **No device run.** Gains, readout phase and threshold are V1 values. The branch settle time
  (0.1 us, from V1 `wait_after_readout`) must be measured on V2.
- **No integration** with the station, the job server or config versioning yet: the device
  model is converted on the fly from V1 versions; experiments have `run()`, not the slab
  `go()` the worker calls.
- **No pulse-level comparison with V1** (the planned pulse-event tool).
- The toy model knows nothing about the compiled pulses: it checks plumbing and analysis, not
  physics. The Floquet ledger is checked only for compiling and its per-cycle arithmetic.
- The Strumento change and Brad's 3 earlier changes live only in our clone until Brad takes them.
