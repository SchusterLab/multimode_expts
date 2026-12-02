Status: draft, 2026-10-29. Replaces the "build our own package" part of
`spec-20260716-183446-qicklab-tproc-v2-first-principles.md`: we use Strumento (Harmoniqs)
instead. That spec and its review (`review-20260718-qicklab-spec-stress-test.md`) stay as a list
of requirements. `v2-port-summary.md` stays valid (no V1 feature that V2 cannot do).

# Migration to tProc V2 and Strumento: plan

## Goal

Move all measurement code from QICK tProc V1 to tProc V2, with Strumento as the pulse and
program layer. At the same time, remove the old mistakes: `MM_base`, the 7-row pulse descriptor,
the fitting modules, the config archive under a git-ignored repo folder, the hard-coded absolute
paths. When we are done, most experiments are a few lines.

## Migration day (the end point)

1. On V1 firmware, run the full target list (below) with the V1 code. Record the fitted values.
2. Change the hardware and firmware to V2. This needs manual steps. We do not change back and
   forth often.
3. On V2 firmware, run the same target list with the new code. Before this day, every target
   must run in one go on the V2 mock.
4. A script compares the fitted values of step 1 and step 3, with tolerances that we set before
   the day.

V1 and V2 code do not need to work in the same checkout. The V1 code stays on `main` until
migration day; the new code is on `v2`.

## Repo and branch

- One repo, branch `v2` from `main` (2026-10-29), worktree `C:\python\multimode_expts_guan`
  (the pixi env and the `configs\versions` junction stay).
- Merge `main` into `v2` often (at least once a week), because V1 work continues on `main`.
  To keep these merges easy, put new code in new paths where this is practical. Rewrites of
  shared infra are allowed on `v2`.
- The V2 qick version (the board has 0.2.418; Strumento needs >= 0.2.367; our env has 0.2.291)
  goes in a separate pixi environment until migration day.

## Structure (proposed, see open decisions)

| Layer | Owner |
|---|---|
| Wiring, pulses and gates, `Seq`, compile to V2, V2 mock, simulator | Strumento (core + cqed pack) |
| Device model | our versioned configs; a generator writes Strumento's `device.yaml` |
| Experiment lifecycle (`go()`, acquire, save, fit, display) | ours, the slab `Experiment` contract that the worker uses |
| Station, job server, config versioning, HDF5, vault | ours; config archive and paths change (cleanup list) |
| Fitting | ours, rewritten (cleanup list) |

## Inputs from Strumento

- Public repo: `github.com/harmoniqs/strumento` (0.1.0, 2026-10-21). For bootstrap, use Brad's
  WSL worktree `/home/slab/harmoniqs/strumento` (Ubuntu). These are not in the public repo
  (`.git/info/exclude`): `Experiments/Runners/` (about 60 runners, `RUNNER_TEMPLATE.md`,
  `runner_template.py`, `_checks.py`), `Bugs/` (bug ledger, calibration ledgers),
  `devices/lab_multimode/device.yaml` and `devices/_fixtures/soccfg_lab_v2.json`.
- Brad's changes after 0.1.0, not pushed on 2026-10-29, read and correct: the Kerr value now goes
  to the mode in `compose_elements`; `fock_cavity_t1` and `fock_cavity_t2_ramsey` report the mean
  f population; `number_splitting` now uses `displacement_alpha`.
- Runner modes: no flag (compile and preflight against the live soccfg), `--mock` (real V2
  assembly, zero IQ), `--sim` (simple per-experiment models), `--arm` (real acquire).

## Known firmware and code differences

- Readout: one ADC on V1 and V2 in use. `cavity_out` (second ADC) is dormant; V2 firmware has no
  second readout.
- DAC ch 6 goes to a different port on V2. It is not connected now.
- The tProc clock and the readout DAC sample rate differ between V1 and V2. Convert every value
  that is set in cycles (for example `trig_offset`).
- Gaussian gain codes do not transfer 1:1 between V1 and V2; flat-top codes look close to 1:1.
  Measure the factor on V1 and V2 on the same day. Brad's open item BUG-20260918-07 compares to
  an old V1 value; tell him.
- `station.write_soccfg_snapshot_if_changed` writes over the V1 snapshot if a station connects
  while V2 is loaded. The two stacks have different board locks. Decision (2026-10-29): no
  change; we rely on the time sharing (Brad works while we sleep).

## Gaps in Strumento 0.1.0 for our device

- No frames or phase tracking (qsim/Floquet needs them; check against
  `experiments/qsim/floquet_phase_frame.py`).
- No calibration fields for storage modes, coupler swaps, idle phases, cross-talk, active reset;
  the schema is strict (`extra="forbid"`).
- Active reset for ge only (we also use ef and storage resets).
- No per-shot data in the package hardware path (the runners use `get_raw()`).
- No DC flux source control (Yoko); this stays ours.
- Runs only in WSL / Linux; not tested on Windows.
- Data is npz/jsonl/TOML, not HDF5.

## Target list (draft)

Core chain (autocal and the `*_autocalibrate_v2` notebooks): resonator spectroscopy, single shot
with active reset, qubit ge and ef spectroscopy, Ramsey, amplitude and length Rabi, T1, error
amplification (pi, sidebands, swaps), f0g1 spectroscopy and length Rabi, parity (delay, freq,
gain), cavity Ramsey and T1, sideband swaps, Wigner and 1-qubit state tomography, multiparity
confusion matrix. Tier b (to decide): qsim/MBR/Floquet, AGP/Fock population, transduction.

Not ported (proposal): `dual_rail/`, the RB code, most of `qubit_cavity/` (not Wigner), the 3
long-pulse Stark experiments, `sequential_experiment*.py`, `qsim/deprecated/`, about 50 classes
with no use since 2026-09.

## Cleanup on `v2`

- Remove `MM_base`, `MM_rb_base`, `MM_dual_rail_base` and the V1 Program bodies.
- Rewrite the fitting modules.
- Move the config archive out of the repo folder; name its location with an env var.
- Replace hard-coded absolute paths with a few env vars.
- Fix the flat `experiments` namespace lookup in autocal (3 classes have more than one
  definition).

## Phases

| Phase | Work | Done when |
|---|---|---|
| A | V2 pixi env; Strumento tests on Windows; target list; pulse-event comparison tool (V1 ASM and V2 compiled program to one list of pulse events); prototype `AmplitudeRabiExperiment` on Strumento in our `go()`/HDF5 shell; one new runner for Brad (storage-swap error amplification M1-S1); same-day gain test | prototype runs on the V2 mock and its pulse events match V1 |
| B | Port the core chain; mock and sim tests; pulse-event diff against V1 | the core chain runs in one go on the mock |
| C | Close the gaps with Brad; port tier b | the target list runs on the mock |
| D | Short runs of the new code on the V2 board in Brad's time slot | each target ran once on hardware |
| Migration day | see above | all targets in tolerance |

## Open decisions

1. Source of truth for the device model: our configs + generator (proposal), or `device.yaml`.
2. The 7-row pulse list and `prepulse_creator2` strings: keep a translator (transduction and
   autocal make them), or change the callers to gates.
3. Tier b scope for migration day.
4. Data: HDF5 only, with the Strumento version and the sequence in the metadata (proposal), or
   also Strumento's task records.
5. Env var names and the new location of the config archive.

## Feedback for Brad (collect here, send in one message)

- BUG-20260918-07 compares to an old V1 gain; the same-day test will give the real factor.
- The board locks of the two stacks do not see each other (no action for now).
- Three meanings of gain (YAML int code, scalar fraction, `Sweep` in int codes).
- Calibration history in long YAML comments, not in the calibration store.
- The strict schema needs a package change for each new field; we need storage, coupler and
  reset fields.
- Frames, per-shot hardware path, ef/storage reset, Windows support.
