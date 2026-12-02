# 2026-10-29: start of the tProc V2 / Strumento migration

guan + Claude. Plan: `docs/v2/migration-plan.md`.

## Done

- Read Brad's status message and three surveys: Strumento 0.1.0 (public repo and Brad's WSL
  worktree with the git-excluded `Experiments/`, `Bugs/`, lab `device.yaml`), Brad's device file
  and soccfg against our configs, and our experiment and infra inventory.
- Read Brad's changes after 0.1.0 (not pushed): they look correct (see the plan).
- Made branch `v2` from `main` in worktree `C:\python\multimode_expts_guan` (was `guan`; `guan`
  had no commits of its own). `pyproject.toml` and `pixi.lock` are the same on both, so the
  pixi env stays. The `configs\versions` junction stays.
- Wrote the plan, the status file `docs/status/v2_migration.md`, and this log.

## Decisions (guan)

- One ADC on V1 and V2; `cavity_out` is dormant.
- No action on the soccfg snapshot overwrite or on the two board locks: we rely on the time
  sharing. DAC ch 6 is not connected, so its port change has no effect.
- Migration day is sequential: V1 suite, manual hardware/firmware change, V2 suite, compare.
  V1 and V2 code need not work in one checkout.
- Migration is also the time to fix old mistakes (fitting modules, config archive location,
  absolute paths).
- Same repo, branch `v2` from `main`, this worktree.
- Bootstrap from Brad's WSL worktree (the runners are shared for work on this device).

## Found

- Strumento has no frames or phase tracking, no storage/coupler/reset calibration fields, ge
  active reset only, no per-shot hardware path in the package, WSL only, no HDF5.
- The old V2 docs (`docs/v2/`, July) still hold: no runtime register math; feedback and the 3
  long-pulse experiments are the only real port work.
- Brad's open item BUG-20260918-07 (V2 gaussian gain about 2× V1) compares to an old V1 value.
- There is no V1 ASM golden for the core single-qubit Programs. The tests have ASM goldens for
  qsim and the multiphoton/Floquet/Kerr notebooks, mock acquisition tests and analysis baselines.
