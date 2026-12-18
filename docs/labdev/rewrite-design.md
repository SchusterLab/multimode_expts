Status: draft (2026-12-11). Design for replacing the inherited v1 code under `mmlab/` with a small shared library. No code is changed yet. Builds on `docs/labdev/port.md` (the port as it is), `docs/v2/spec-20260716-183446-qicklab-tproc-v2-first-principles.md` (the qicklab spec, July) and `docs/v2/review-20260718-qicklab-spec-stress-test.md` (its review). Where this doc and the qicklab spec disagree, this doc is newer, because labdev now settles the questions the spec left open.

# Rewrite design: one line in, physics out

## 0. Summary

Goal: most experiments are a short timeline description on a device model, for example `Ramsey(target="q", wait=sweep(0, 20, 101), detuning=1.0)`. The library builds the tProc v2 program, runs it as a labdev job, saves one labdev run, fits, checks, and proposes value changes. A calibration graph is a set of such nodes. Each node declares which configuration keys it reads and writes.

What changes from the port on branch `labdev`:

- The configuration becomes native labdev values: flat keys per target (`q`, `M1`, `S4`, `M1-S4`), physical units, no positional lists. A mapping layer gives the old v1 cfg shape to the ports that are not yet replaced.
- A new core (`mmlab/core/`) has four parts: device model, pulse library, timeline (with frames, sweeps, loops and feedback), readout and analysis. It does not import `experiments/`, `slab/` or `job_server/`.
- Nodes replace ports one at a time (strangler pattern). Each step deletes the port module it replaces. `MM_base`, `prepulse_creator2` and the v1 experiment classes are deleted when the v1 worker on pippin stops.
- labdev supplies the queue, the data files, the configuration versions, live data and Python sweeps. We do not build any of these again. The calibration graph runner is ours (labdev has none).

## 1. Where we are (inventory, branch `labdev`, 2026-12-11)

### 1.1 What `MMProgramV2` inherits

`mmlab/base.py` defines `MMProgramV2(AveragerProgramV2, MM_base)`. `experiments/MM_base.py` is 3084 lines: one mixin class (~60 methods), the module functions for the multiphoton table, `prepulse_creator2` (~320 lines), and the three v1 program bases. `MMProgramV2` (975 lines) rewrites the methods that emitted v1 instructions and inherits the rest unchanged: gate tables, state preparation, parity strings, swap names, reset bookkeeping, dual-rail tables. 128 ported Program classes and 128 Experiment classes sit on top (14k lines under `mmlab/experiments/`); each Experiment subclasses its v1 class for `analyze()`/`display()`.

The helpers that became bedrock APIs, with use counts outside the defining file (`grep -w`, files / lines; v1 = `experiments/`, port = `mmlab/` without `base.py`):

| Helper | What it does | v1 files / lines | port files / lines |
|---|---|---|---|
| `custom_pulse` | plays a 7-row table `[[freq],[gain],[len],[phase],[ch],[shape],[sigma]]` | 77 / 316 | 73 / 219 |
| `active_reset` (+ `get_active_reset_params`) | feedback reset of qubit, M1, storage, coupler | 83 / 320 (58 / 100) | 62 / 156 (47 / 57) |
| `get_prepulse_creator` | string gate list -> 7-row table, by `eval(f"creator.{name}(...)")` | 66 / 230 | 45 / 108 |
| `collect_shots` | single shots | 62 / 120 | 38 / 63 |
| `MM_base_initialize` (+ `parse_config`) | declares generators, adds envelopes, copies ~50 cfg values to `self` | 54 / 56 | 84 / 100 |
| `measure_wrapper` | readout with v1 timing | 43 / 49 | 40 / 76 |
| `f_ge_reg` etc. | pre-converted values on `self` | 47 / 117 | 2 / 2 |
| `man_reset` | M1 reset | 28 / 50 | 7 / 9 |
| `prep_man_photon`, `prep_man_fock_state`, `prep_storage_cardinal`, `prep_dual_rail_state` | state preparation tables | 31 / 48 | 23 / 39 |
| `get_parity_str`, `play_parity_pulse`, `joint_parity_active_reset` | parity | 22 / 31 | 22 / 36 |
| `lane_layout` | where each reset readout lands in the shot array | 10 / 37 | 4 / 13 |
| `post_selection_measure` | herald readout | 8 / 11 | 8 / 11 |
| `register_long_pulse`, `custom_pulse_with_preloaded_wfm` | long pulses, preloaded waveforms | 7 / 15 | 5 / 12 |
| `cfg.device.storage._ds_storage` / `_ds_floquet` | swap datasets hidden on the cfg | 19 / 34 | 20 / 27 |

So the shared surface is small (about 15 operations), but each is reached through untyped tables and through attributes that `parse_config` puts on `self`.

### 1.2 More than one source of truth

| Fact | Places |
|---|---|
| The multiphoton ladder (`gn-en`, `en-fn`, `fn-gn+1`) | `device.multiphoton` in the hardware YAML (live, 21 files read it) and `configs/multiphoton_config.yml` (loaded into `self.multiphoton_cfg` by both bases, read by nothing). labdev stores both: `mm.hardware.device.multiphoton.*` and the dead `mm.multiphoton.*` (100 leaves). |
| Qubit ge frequency | `device.qubit.f_ge` (3562.611 in `configs/hardware_config.yml`) and `device.multiphoton.pi['gn-en'].frequency[0]` (3562.589), set by different autocal steps; `self.f_ge`, `self.f_ge_reg` copies. |
| M1-S*j* swaps | `man1_storage_swap_dataset.csv` (one row per mode) through `StorageManSwapDataset`; `prepulse_creator2.storage`; `man_stor_swap`; `compound_storage_gate`. In labdev the CSV is one text value (`mm.storage_swap_csv`), so its history is per file, not per mode. |
| Floquet pulses and the phase matrix | `floquet_storage_swap_dataset.csv` (also one text value, `mm.floquet_swap_csv`), plus 1D/2D variants in `configs/`. |
| Optimal-control pulses | `device.optimal_control` in the hardware YAML plus `.npz` files, read by `custom_pulse(waveform_preload=)`. |
| Pulse tables (prepulse creators) | `prepulse_creator2` + `get_prepulse_creator`, `prep_man_photon`, `multiphoton_prep`, `prep_*`, `MM_dual_rail_base.prepulse_str_for_random_ram_state`, `MM_rb_base`; in the port also `_coupler.prepulse`, `qsim_base._play_table`, `play_v1_role_table`, `play_coded_table`. |
| Channel numbers in a table | Three conventions for row 4: generator index (`custom_pulse`); line code 1 flux_low, 2 qubit, 3 flux_high, 4 storage, 5 sideband, 6 manipulate (`pulse_probe_spectroscopy_prepulse`, `cavity2qubit`, `phase_sweep`); and the same with 4 and 6 swapped (`active_reset_single_shot`). See `mmlab/experiments/single_qubit/_v1_small.py`, `_coded_pulses.py`. |
| Channel lookup | `parse_config` (14 attributes), `channel_table` (0 callers, disagrees with the others), `prepulse_creator2.channel_assign` (by the letters in the transition name), hard-coded gens 2 and 1 in `prepulse_creator2.qubit`/`.buffer`, the line codes above, and 378 direct `hw.soc.dacs.<role>.ch` reads in 76 files. The port adds `mmlab/hw.py` (v1 index -> port -> v2 index) and `MMProgramV2._ch`. |
| Dataset readers | `experiments/dataset.py` (`MMDataset` and two subclasses, pandas), `load_dr_ac_stark_rates`, `load_dr_jp_phase_matrix`. `mmlab/config.py` writes the CSV text from labdev to temporary files so these classes can read them, and patches a pandas 3 dtype problem. |

### 1.3 `experiments/__init__.py` and how `mmlab.jobs:run` avoids part of it

`experiments/__init__.py` imports every module in every subpackage and copies every class onto the package (`experiments.<Name>`). When two modules define the same class name, the last one imported wins, and the order is the directory listing order of the OS (`PulseProbeSpectroscopyExperiment` differs between Linux and Windows; `mmlab/autocal.py` `BARE_NAMES` works around it). One module that fails to import breaks every import. Measured: `import experiments.dataset` takes 2.2 s and loads 194 `experiments.*` modules.

`mmlab.jobs:run` takes `experiment=module:Class` and imports exactly `mmlab.experiments.<module>`; `mmlab/experiments/__init__.py` is empty. This removes the name ambiguity. It does not remove the cost or the fragility: every port imports `experiments.MM_base` and its v1 module, which runs `experiments/__init__.py`. The new core must not import `experiments` at all (a test will check this).

### 1.4 The configuration as stored today

`mmlab/config.py` stores four v1 formats as labdev values under target `""`: `mm.hardware.*` (the hardware YAML, one value per leaf: 151 leaves, many of them one-element lists indexed by qubit), `mm.multiphoton.*` (dead, see 1.2), and two CSV text blobs (`mm.storage_swap_csv`, `mm.floquet_swap_csv`). The v2 wiring is `mm_hw` in the setup description. Units are v1: gains in DAC units on the v1 scale, `trig_offset` in v1 tProc cycles, lengths in us. A job writes back with `ctx.set_param("mm.hardware.device.<path>", value)`.

labdev's native model (qubit-measurement `engine`, `labdev/config.py`, `labdev/schema.sql`, `DESIGN.md`): a configuration version is an immutable document `{target: {key: value}}` with a parent, the job and run that made it, and a note. A target is the thing measured (`q0`); `""` holds setup-wide values; `@setup` holds the physical setup and only people write it. Keys are flat dotted paths (`qubit.f_ge`, `readout.freq`). A job reads `ctx.device()`, writes `ctx.set_param(key, value, target=)`, and the worker stores a new version at job end; the pointer (`main`, a branch, a label) moves only if nobody moved it meanwhile. Values given with a job (`--values`, `--set`) become a pinned version that moves no pointer. DESIGN.md asks for "dicts by name ... never positional lists" and says experiment defaults (reps, spans) are not configuration. qmeas stores gains as v2 fractions (`qubit.pi_gain: 0.05`), lengths in us, frequencies in MHz.

`board_side/qexp.py` is Dave's generic program: a JSON cfg with a readout block and a list of `pulse` / `delay` / `measure` items, all sweeps on one hardware loop. It has const, gauss and chirp envelopes, overlapping pulses (`at`), mid-sequence readouts, decimated and weighted readout. It has no feedback, no flat_top or arbitrary envelope, no second loop, one readout channel. DESIGN.md:2683-2699 records that a generic cfg program was rejected for multimode because "their sequences are too varied", and that `mmlab` subclassing v1 was chosen so that the analysis and its ownership stay with us.

### 1.5 What the port taught

- 25 flags keep v1 timing bugs (`docs/labdev/v1-clock-bugs.md`): waits converted with a generator clock and played on the tProc clock (7.1% short), lengths in tProc cycles written to generator registers (7.7% long). Cause: unit conversion spread across experiment code. The new core converts only in the compiler.
- The same DAC number drives 1.34x harder on the v2 image (ge pi 6930 vs 9263, `port.md`). So a v1 gain is not a v2 gain, and the "one store in v1 units for both" rule of the port is only a bridge.
- Feedback timing, envelope memory (65536 samples per generator), the longer Floquet cycle on v2, and the one dynamic readout are device facts the core must hold in one place.
- `MMProgramV2.LIVE` (a module global that patches `finish_round`) works but duplicates `ctx.sweep`/`ctx.live`.

### 1.6 The qicklab spec and its review

The July spec (with Aaron) already designs most of the core: the device model in device language over a wiring layer, typed pulse factories computed from calibration (no string keys, no `eval`), a `Seq` builder, physical units with conversion in the compiler, the escape hatch to raw qick at every level, and `MockQickSocV2`. The review adds frames (phase tracking), a frame-aware `repeat`, two tiers of sweeps (affine hardware sweeps and Python outer loops), feedback as a node, collection-first elements, and a migration path for a lab that cannot stop. This doc adopts all of that. What is new since July:

- labdev settles the open decisions D9 (versioning: labdev's immutable versions and pointers) and D14 (jobs: labdev jobs from pushed commits). The spec's separate package, Pydantic job blob, `BranchManager` and job-server integration are no longer needed.
- A working port exists. It is the reference for equivalence tests, and it keeps the device running while nodes replace it.
- The AutoCal note gives the node contract: reads, writes, scan, check, failure reason, recovery rule.

## 2. Goals and non-goals

Goals:

1. A new experiment is a timeline of named operations on named elements plus a sweep, in a few lines. No channel numbers, no register units, no copied cfg values.
2. Every physical value has one key in one target. A node can say exactly what it reads and writes, and the runner checks it.
3. The device keeps running during the move. Each step is a pushed commit that labdev can run, and each step deletes code.
4. Every part except the compiler can be tested without qick and without the board.

Non-goals (for now): a second device type, a separate pip package, our own queue or data store, closed-loop optimal control (the `from_solution` import of the qicklab spec stays as designed but comes late), changing analysis code that works (it moves to `fitting/` and `theory/` by the existing repo rules, not in this rewrite).

## 3. The core model

Package `mmlab/core/`. Only `compile.py` and `mock.py` import qick. Nothing imports `experiments`, `slab` or `job_server`.

```
mmlab/core/
  device.py     elements, transitions, lines; Device.from_values(ctx.device(), setup)       (pure)
  keys.py       the native key schema per target: name, unit, type, validator              (pure)
  legacy.py     native values <-> v1 cfg AttrDict (+ swap datasets), during the migration  (pure)
  pulses.py     Pulse, Frame, Envelope; the pulse library (factories from calibration)     (pure)
  timeline.py   Timeline IR: play, wait, parallel, measure, branch, repeat, sweep, raw     (pure)
  compile.py    Timeline -> AveragerProgramV2; units, envelopes, frames, feedback timing   (qick)
  readout.py    readout kinds, discrimination, shot layout (replaces lane_layout)          (pure)
  run.py        acquire through labdev (ctx.sweep for outer loops, live data), save a run (labdev ctx)
  node.py       calibration node contract; graph runner; recovery rules                    (pure + ctx)
  sim.py        a small physics model that answers a Timeline (tests)                      (pure)
  mock.py       MockQickSocV2 (moved from mmlab/mock.py)                                   (qick)
```

### 3.1 Device model

Elements, by name, collection-first: `q` (the transmon with its readout), `M1`, `M2` (manipulate modes), `S1`..`S7` (storage modes), `coupler`. Pairs are named `M1-S4`. Each element knows its transitions (`q.ge`, `q.ef`, `M1.ladder("g1-e1")`, `M1.sideband(n)` for f*n*-g*n+1*, `M1-S4.swap`, `M1-S4.floquet`) and the line that drives each transition. Lines come from the wiring in `@setup` (`mm_hw` today): `qubit`, `sideband`, `flux_low`, `flux_high`, `manipulate`, `storage`, `readout`. The low/high coupler choice by frequency is a wiring rule, not code. No experiment and no table ever holds a generator number; `channel_table`, `channel_assign`, the three line-code conventions and the 378 `hw.soc.dacs` reads go away.

The device model also holds the device facts from 1.5: clocks per generator (from the soccfg snapshot), envelope memory, feedback settle time, the one dynamic readout, gain limits per line from the setup.

### 3.2 Pulse library

A pulse is computed from calibration when it is used: `dev.q.ge.pi()`, `dev.q.ge.hpi(phase=90)`, `dev.M1.sideband(0).pi()`, `dev.M1_S4.swap.pi()`, `dev.M1_S4.floquet.pulse(frac=1/40)`, `dev.M1.displace(alpha=0.38)`. Every factory takes keyword overrides for every physical field (`freq`, `gain`, `length`, `sigma`, `phase`), and any override can be a sweep. Displacements take alpha, not gain (AutoCal L9). Composites return timelines: `dev.parity("M1")`, `dev.prep_fock("M1", 3)`, `dev.prep_storage("S4", "+x")`, `dev.active_reset(qubit=True, M1=True)`. The library replaces `prepulse_creator2`, the `prep_*` methods and `custom_pulse` tables. One table form stays as an input for the migration: a list of gate names (`[("q.ef", "pi"), ("M1.sideband0", "pi"), ("M1-S4.swap", "pi")]`), checked against the library, never `eval`.

Each factory records the keys it read. This is how a node's reads are checked (3.5).

### 3.3 Timeline

The timeline is a small, JSON-serialisable IR (like a qexp cfg, but with the missing parts):

- `play(pulse)`, `wait(t)`, `parallel(...)` (pulses that start together on different lines), `measure(kind)`;
- frames: each transition has a frame; a pulse plays in its frame; `wait` advances frames at their detuning; frame coupling (a swap on A shifts the phase of B by a stored constant, the Floquet phase matrix, the idling phases, the dual-rail AC Stark rates) is data in the device model, applied by the compiler. Ramsey phase, parity Stark phase and virtual Z are then correct by construction (review B1.1);
- `repeat(n, body)`: a periodic body (Trotter/Floquet trains) compiles to a hardware loop with affine phases, so program size does not grow with depth (review B1.2);
- sweeps, two tiers: `sweep(start, stop, n)` on any numeric field compiles to `add_loop` + `QickSweep1D`; several fields can share one axis (Ramsey wait and phase); a list sweep or a sweep of a peripheral (coupler current, JPA pump) is an outer Python loop through `ctx.sweep` (review B1.3);
- `branch(read, if_e=...)`: the feedback primitive (read, conditional pulse), with the settle time from the device model; the four reset and herald routines of `MM_base` become library composites on it (review B1.4);
- `raw(fn)`: the escape hatch, a function that gets the live `AveragerProgramV2`.

Compile target: `AveragerProgramV2` directly, not qexp. Reasons: we need feedback, flat_top and arbitrary envelopes, nested loops and preloaded waveforms, which qexp has not got. We reuse its good ideas: shared envelopes per line and shape, `at` for overlap, a compile golden file per experiment (`tests/qexp_golden.json` in qubit-measurement). The compiler reports what it chose (envelope memory per generator, which phases are hardware sweeps, the feedback timing), so the output is inspectable (review B1.5).

An experiment is then a function from parameters to a timeline plus an estimator:

```python
def ramsey(dev, wait, detuning, target="q", transition="ge"):
    t = dev[target][transition]
    return Timeline(
        dev.active_reset(),
        play(t.hpi()),
        wait(wait),                       # the frame runs at `detuning`: the phase follows the wait
        play(t.hpi()),
        measure("q"),
        frames={t: detuning},
    ), fits.ramsey
```

Submitted as `labdev submit bf5 mmlab.jobs:x name=ramsey wait=0:20:101 detuning=1.0` (one line in), it saves one run with the arrays, the fit, the figure and the proposed changes (physics out).

### 3.4 Readout and analysis

`readout.py` holds the readout kinds (averaged IQ, single shot with rotation and threshold, heralded, multiparity sequential readout with its confusion matrix) and the shot layout, replacing `lane_layout`, `active_reset_read_num` and the per-experiment reshaping. Estimators live in `fitting/` (repo rule) and return `dict(ok, params, errors, snr)` as `qmeas/fits.py` does, so labdev's trust flag and our checks use one convention. The v1 `analyze()`/`display()` code stays usable: a node can wrap an old estimator until it is moved.

### 3.5 Calibration nodes

```python
@node(reads=["q:qubit.f_ge", "q:pulses.hpi_ge.*", "q:readout.*", "q:active_reset.*"],
      writes=["q:qubit.f_ge"])
def ge_ramsey(dev, detuning=1.0, step=0.1, n=101):
    tl, fit = ramsey(dev, wait=sweep(0, step * (n - 1), n), detuning=detuning)
    return Scan(tl, fit, check=checks.ramsey(detuning), propose=lambda p: {"q:qubit.f_ge": ...})
```

The contract (from the AutoCal note, section 2.1 and 3):

- `reads` and `writes` are native keys (`target:key`, `*` allowed). The runner gives the node a view of the values that refuses keys outside `reads`, and refuses a proposal outside `writes`. The pulse library's key record (3.2) is compared with `reads`, so a stale declaration fails in a test, not on the device.
- A check returns `Verdict(ok, reason, info)`. `reason` is an enum (`EDGE`, `NOISE`, `OUT_OF_BAND`, `CHANGE_TOO_LARGE`, `NOT_CONVERGED`, `JOB_ERROR`, ...), never a text match. Recovery rules (`recentre`, `widen`, `locate`, `more reps`, `restart`, `skip`, `stop`) are chosen by reason, each with its own try count.
- A skip undoes all writes of its group (one mode), not a part of them (AutoCal section 3).
- Seeds are rules on other keys (rung 1 = rung 0 + chi; AutoCal L2), so they are nodes with reads and writes and no scan.
- Tolerances and checks relative to a model are parameters of the node, measured from repeats (L3, L7).

The graph is derived from the declarations: an edge goes from a node that writes a key to each node that reads it. The runner can then run independent branches (the storages after f0-g1) and, after a failure or a change, re-run only the nodes below it. It runs as one labdev job with one labdev run per node, writing each accepted value with `ctx.set_param` (the run that set it is recorded by labdev). Checkpoints: labdev stores a version only at job end; we need a version per phase that does not move `main` (AutoCal section 3: "a stop never loses work"). Until labdev has a checkpoint call (question for Dave), the runner submits one job per phase, pinned and chained with `after_job`.

## 4. Native configuration keys

Rules: one key per physical value; scalars, not one-element lists; names stay the lab's (`f_ge`, `pulses.pi_ge.gain`, as DESIGN.md asks); MHz, us, degrees; gains as the v2 fraction of full scale (as qmeas), because a v1 DAC number is not a v2 gain anyway (1.5) and the fraction removes the conversion; `trig_offset_us`, not cycles. Experiment defaults (reps, spans) are not keys. The schema is in `keys.py` with unit and validator per key.

| Target | Keys | From today |
|---|---|---|
| `q` | `qubit.f_ge`, `qubit.f_ef`, `qubit.T1`, `qubit.T1_ef`, `qubit.T2r`; `pulses.{pi_ge,hpi_ge,pi_ef,hpi_ef}.{gain,sigma}`; `readout.{frequency,gain,phase,length,trig_offset_us,threshold,relax_delay}`; `readout.confusion.{plain,reset,active_reset}`; `active_reset.{ge,ef}.{gain,sigma,length}`, `active_reset.relax_delay` | `mm.hardware.device.qubit.*`, `.readout.*`, `.active_reset.*` |
| `M1`, `M2` | `freq`, `chi_ge`, `chi_ef`, `kerr`, `revival_time`, `revival_stark_shift`, `gain_to_alpha`, `alpha_scale`, `displace_sigma`; `ladder.<g1-e1 \| e1-f1 \| f0-g1 \| ...>.<pi \| hpi>.{freq,gain,sigma,length,ramp_sigma}` | `device.manipulate.*` (lists by mode), `device.multiphoton.*` (lists by photon number) |
| `S1`..`S7` | `freq`, `idling_freq`, `idling_phase.<S*k*>` | `device.storage.idling_*` (lists and matrix) |
| `M1-S1`..`M1-S7` | `swap.{freq,gain,pi,hpi,ramp_sigma}`; `floquet.{pi_frac,freq,gain,length,ramp_sigma}`; `floquet.phase_from.<M1-S*k*>` | rows of `mm.storage_swap_csv` and `mm.floquet_swap_csv` |
| `""` | `coupler.current` (the operating point); `relax` defaults only if they are device facts | `hw.yoko_coupler.current` |
| `@setup` | wiring (`mm_hw`), limits, instruments | unchanged (people only) |

The ge frequency is stored once (`q:qubit.f_ge`); the ladder rung `g0-e0` reads it unless it has its own calibrated value (driven frame, AutoCal L1). `mm.multiphoton.*` is not carried over. Optimal-control pulses: the waveform files stay artifacts with a content hash; the keys hold the scale and the hash (open question 4).

**Mapping layer (`legacy.py`).** One table, as data: `(native target:key, v1 path or CSV cell, transform)`. Two functions:

- `to_v1(values) -> AttrDict`: the v1 cfg shape that `mmlab.jobs.make` builds today, with `_ds_storage` / `_ds_floquet` dataset objects filled from the pair targets (in memory, no temporary CSV files), and gains converted to v1 DAC units for the inherited code (v2 fraction x 32766, the port's own rule).
- `from_v1(changed_leaves, dataset_changes) -> [(target, key, value)]`: what `mmlab.jobs.run` and `mmlab/autocal.py` write back today, translated.

Tests: for each pinned config set, `to_v1(from_files(set))` equals the v1 cfg the port builds now (gains to the DAC unit), and `from_v1` of every leaf lands on exactly one key. Then `mmlab.jobs:run`, `mmlab/autocal.py` and `mmlab/sequential.py` read and write through it, and the ports do not notice.

## 5. Migration order (the device keeps running)

Each step is one or more pushed commits on a branch from `labdev`, tested offline and on the sim engine before a device slot. `main` and the v1 worker are not touched until step 8. "Deleted" means deleted on the labdev line.

| Step | What | Deleted |
|---|---|---|
| 0 | This doc agreed. New features go into the core, only fixes into ports. | — |
| 1 | `keys.py`, `device.py`, `legacy.py` with the round-trip tests. A migration job writes the native keys from the current `mm.*` values into a new version; a person moves `main` after a diff. | `mm.multiphoton.*` from the seed |
| 2 | `mmlab.jobs:run`, `autocal`, `sequential` read and write through `legacy.py`. The store holds only native keys. | `mm.*` values (the last version that has them gets a label), `config.from_values`, the CSV text values, the temporary-file dataset path, the pandas workaround |
| 3 | `pulses.py`, `timeline.py`, `compile.py`, `readout.py`, `run.py`; `mock.py` moves into the core. First nodes: single shot, ge spec, ge Ramsey, ge amp Rabi, T1, then the same for ef. Each is checked against its port on the mock (equivalence, section 6) and then on the device against the port's result in the same slot. | per node: the port module (`mmlab/experiments/single_qubit/...`); `MMProgramV2.LIVE` once no port uses it |
| 4 | `node.py`: the graph runner, reasons, rules, checkpoints. The readout and qubit phase runs as nodes. | the readout/qubit part of `mmlab/autocal.py` (its reuse of `experiments/autocal` for those steps) |
| 5 | Ladder, sidebands, M1 nodes (frames, `branch`, parity, active reset composites). | ports of the f0g1, parity, cavity and M1 experiments; `prep_man_photon`/`multiphoton_prep` callers in the port |
| 6 | Storage swaps (with the gain-frequency co-scan, AutoCal L6), Floquet (`repeat`), phase matrix, readout calibration, the walk as acceptance node. | the rest of `mmlab/autocal.py`; storage and Floquet ports; `register_long_pulse` port path if `repeat` covers it |
| 7 | The data-taking experiments: qsim/MBR/AGP, dual rail, Wigner, RB (a structure sweep is a new timeline per point, through `ctx.sweep`). Old estimators are moved to `fitting/` where a node needs them. | the remaining ports, `mmlab/base.py`, `mmlab/dual_rail_base.py`, `mmlab/hw.py` v1 translation, `mmlab/floquet_timing.py` (the compiler reports timing) |
| 8 | When the group stops the v1 worker on pippin (a people decision): `main` takes the labdev line. | `experiments/MM_base.py`, `MM_rb_base.py`, `MM_dual_rail_base.py`, `prepulse_creator2`, `experiments/__init__.py` import-all, the v1 Program/Experiment classes (analysis that is still used is in `fitting/`/`theory/` by then), `experiments/dataset.py`, `job_server/`, the config-version archive tools, `configs/*.csv`, `multiphoton_config.yml` |

Inside each step, nodes move in autocal order, so each node's inputs are calibrated by nodes that have already moved. A port and its node can run side by side; the node is trusted when it agrees with the port on the device (same slot, same values) within the node's own repeat spread.

## 6. Testing without the device

1. Pure tests (no qick): keys and validators, `legacy.py` round trip on every pinned config set, the device model and wiring rules, frame arithmetic (Ramsey phase, phase matrix, idling phase), the graph (edges from declarations, re-run sets, undo of a skipped group), recovery rule choice per reason. A test fails if anything under `mmlab/core` imports `experiments`, `slab` or `job_server`.
2. Compile tests: every node's timeline compiles with `MockQickSocV2` against `configs/soccfg_snapshot_v2.json` (resource checks, envelope memory, loop limits, the 16-bit length field). A golden file per experiment records the compiled pulse list (line, time, freq, gain, length, phase), as qubit-measurement does with `tests/qexp_golden.json`, so a change in the compiler shows as a diff.
3. Equivalence with the port: the same values, the port's program and the node's program on the mock, compared pulse by pulse in physical units (after `to_v1` gain conversion). Differences must be the listed v1 clock flags or listed deviations. This is how each port is retired safely.
4. Physics simulation with known truth: `sim.py` answers a timeline directly (it knows the pulses, so it does not decode assembly): qubit populations with T1/T2, detuning, a pulse amplitude error, readout IQ blobs, optional Stark shift and Kerr, as `qmeas/sim.py` does for qexp cfgs. It plugs into `MockQickSocV2.respond`. Every estimator and node check gets synthetic tests with known truth, including the failure cases (peak at the edge, low SNR, a side lobe) that must give the right reason enum (repo rule: synthetic ground-truth tests).
5. labdev sim engine: setups with `backend: sim` run the real job path (clean checkout, `ctx.save`, `set_param`, version at job end, `after_job` chains), as `tests/labdev/e2e_labdev*.py` do now. A graph run on the sim engine must end with the true values in a new version, and a forced failure must leave the passed values in a pinned version.
6. Device: Brad's v2 slots, a node next to its port in the same slot, then the qubit phase as a graph.

## 7. qmeas and labdev: reuse, do not rebuild

| Need | Reuse | Build |
|---|---|---|
| Queue, clean checkouts, data files (HDF5 with cfg, commit, result), run records, figures | labdev worker and `ctx.save` | nothing |
| Configuration versions, history per value, pointers, pinned values | labdev config (`ctx.device`, `ctx.set_param`, `config log/diff/label`) | only `keys.py` (our schema) and `legacy.py` (temporary) |
| Python outer loops, live data | `ctx.sweep`, `ctx.live` | nothing; remove `MMProgramV2.LIVE` |
| Instruments with limits (Yokogawas, pump) | labdev drivers through the station | nothing new |
| Fit result convention | `qmeas/fits.py` `dict(ok, params, errors, snr)` and labdev's `ok` trust flag | estimators in `fitting/` |
| Generic program | qexp ideas (JSON sequence, shared envelopes, `at`, golden compile file) | `timeline.py` + `compile.py`, because qexp has no feedback, flat_top, arb envelopes or nested loops |
| Simulator | `qmeas/sim.py` model pieces (hanger, Bloch, T1/T2, Stark, Kerr) | `sim.py` that answers a timeline |
| Single-qubit tune-up | `qmeas.experiments` (res_spec, single_shot, amp_rabi, ramsey, t1, tof, weights) as the reference and, where key names agree, run directly on BF5 for the `q` target | our nodes for everything with modes |
| Calibration graph | nothing exists in labdev or qmeas | `node.py`; offer it to labdev later |
| Mock of the board for programs | `MockQickSocV2` (ours); labdev's `FakeSoc` models RF cards, not programs | move into the core |

To make the qmeas reuse real, the `q` target keys should match qmeas where the meaning is the same (`readout.freq` vs our `readout.frequency`, `qubit.pi_gain` vs `pulses.pi_ge.gain`). Choosing one spelling is a decision with Dave (open question 1). Longer term, if `timeline.py` proves itself, it is a candidate to become labdev's layer-1 sequence description (a superset of the qexp cfg), so Dave's experiments and ours share it. That is for later and needs Dave's agreement.

## 8. Open questions

1. Key spelling for the `q` target: the lab's names (as DESIGN.md says: `f_ge`, `pulses.pi_ge.gain`, `readout.frequency`) or qmeas's (`readout.freq`, `qubit.pi_gain`)? (guan, Dave)
2. Gains: v2 fraction (proposed) or v2 DAC integers? Either way not the v1 numbers. (guan)
3. A labdev call to store a version in the middle of a job without moving the pointer (`ctx.checkpoint(note)`), for per-phase checkpoints of a graph run. (Dave)
4. Optimal-control waveforms: files in the repository with a hash in the keys, or labdev artifacts? (guan, Dave)
5. Targets for a second device or sample: DESIGN.md proposes device values per named sample, not per setup. Our targets (`q`, `M1`, ...) should then be prefixed by the sample or live under it. (Dave)
6. Validity context (coupler current, cooldown) is open in labdev too (DESIGN.md:166). Until it exists, `"":coupler.current` plus a label per operating point (`0.15mA`) is the proposal.
7. When to stop the v1 worker (step 8) is a decision of the group, not of this design.
