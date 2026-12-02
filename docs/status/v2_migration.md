# Where things stand: tProc V2 and Strumento migration

**Last updated: 2026-10-30** (conversion spike). Branch `v2` (from `main` on 2026-10-29),
worktree `C:\python\multimode_expts_guan`. Plan: `docs/v2/migration-plan.md`. Spike result:
`docs/v2/strumento-spike-report.md`. This file is overwritten at the end of each work session on
this theme. Cross-theme items are in `docs/STATUS.md`.

## State

- **v2 pixi env**: `pixi run -e v2 ...` (qick 0.2.418 as on the board; Strumento editable from
  `C:\python\strumento`, a clone of Brad's WSL checkout because the GitHub repo is not public).
  The default env keeps the local V1 qick (now in a `v1` feature; content unchanged).
- **Package `multimode/`** (prototype): typed device model converted from V1 config versions,
  Strumento device + gates, experiment base, toy soc, 5 converted experiments. Tests:
  `pixi run -e v2 pytest tests/v2`. Demo: `measurement_notebooks/v2_spike/strumento_demo.py`.
- **Strumento clone** `C:\python\strumento`: branch `lab-wip` = 0.1.0 + Brad's 3 changes of
  2026-10-22; branch `feat/named-repeat-sweeps` = our change for phase-stepping hardware loops
  (needed by the Floquet train).

## What is next

1. guan: try the demo; decide whether the foundation (device model, gates, experiment base)
   is the direction. Decide on the open decisions of the plan (now 1 and 4 are mostly
   answered by the spike: our typed model is the source; HDF5 only).
2. Send Brad the change and the requests (report, "Strumento changes and requests").
3. Integration: an adapter so the job server worker can run a `multimode` experiment; the device
   model in config versioning; the pulse-event comparison with V1.
4. First device run in Brad's V2 slot: readout + qubit basics, the same-day gain comparison,
   the branch settle time.

## Docs

| Doc | Status |
|---|---|
| `docs/v2/migration-plan.md` | current (draft) |
| `docs/v2/strumento-spike-report.md` | current |
| `docs/v2/v2-port-summary.md` | valid |
| `docs/v2/spec-20260716-...-first-principles.md`, `docs/v2/review-20260718-...` | requirement list only |
