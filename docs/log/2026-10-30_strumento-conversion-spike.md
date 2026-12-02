# 2026-10-30: Strumento conversion spike

Claude, working alone on guan's request ("convert a few real experiments, fix the smells, design
a better foundation, give a verdict"). Report: `docs/v2/strumento-spike-report.md`.

## Done

- v2 pixi env (`pixi run -e v2`): qick 0.2.418 from PyPI, Strumento editable from
  `C:\python\strumento`. A path qick in the default feature was the only qick pixi saw in every
  env, so the local V1 qick moved to a `v1` feature (`default = { features = ["v1"] }`).
- Strumento: the GitHub repo answered 404 (guan: it was public the day before). Cloned Brad's WSL
  checkout (`efc06f3`, 0.1.0); branch `lab-wip` adds Brad's 3 changes of 2026-10-22 as one
  commit. Its suite on Windows: 3014 passed, 51 failed (30 `mcp` extra; the rest are Windows
  issues, listed in the report), none in compiler, program or mock.
- Package `multimode/` and `tests/v2/` (20 tests), demo notebook, V2 soccfg added as
  `configs/soccfg_snapshot_v2.json` (Brad's `soccfg_lab_v2.json`).
- Converted: f_n-g_(n+1) length Rabi, swap error amplification, |f,n> hold populations,
  multiparity confusion matrix, Floquet train. All recover the toy truth.
- Strumento branch `feat/named-repeat-sweeps`: named `Repeat` as a sweep axis without an
  acquisition dimension; new test file (4 tests); no regressions.

## Decisions (Claude, for guan to confirm)

- Strumento core only, not the cqed pack: the cqed ladder sends every rung to the sideband
  line, reset is ge only, no swap table, schema not extensible without changing the package.
- Gains are DAC int codes everywhere in our API.
- Experiments propose `CalUpdate`s; nothing changes the device model until it is applied.
- Every read is kept by lane; analysis reads lanes.

## Found

- V2 time sweeps round the step down to whole cycles (12 % short axis in the first try).
- V2 flat-top halves need >= 3 fabric cycles; the Floquet swaps play as `Arb`.
- Wave memory (1024 entries) ends unrolled Floquet trains at about 250 cycles.
- V1 suite on this branch (`-m "not slow"`, without `tests/v2`): 1559 passed, 6 failed. The 6
  fail on `main` too: the 3 known `test_matrix_pencil_regression` cases, and 3 AGP tests
  (`test_agp_experiment.py` x2, `test_agp_disorder_scan.py`, e.g. `KeyError: 'agp_list'`), new
  on `main` since the last STATUS update.
- Strumento suite with the named-repeat change (without `tests/test_mcp.py`): 3010 passed, 23
  failed, the same Windows / `mcp` failures as before the change.
