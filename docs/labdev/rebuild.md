# The labdev-native rebuild: vision and plan

Status: agreed with guan 2026-12-17. Owner: guan (overseer session). This note is the north star for the work on the labdev line after the port. The detailed core design is `docs/labdev/rewrite-design.md` (design session, 12-11); this note adopts it, records the decisions that the draft left open, and sets the order. Where the two disagree, this note wins.

## 1. Where we are

The port works: every notebook-used experiment runs on tProc v2 through labdev, autocal runs as a graph on the device (0.15 mA and 0.40 mA calibrated), runs get a trust verdict for 12 classes, and the suite is green. But the port is a bridge. It keeps the v1 shape:

| v1 habit | Size on `labdev` (12-17) |
|---|---|
| Fit parameters by position (`p[2]`, `popt[3]`) | 925 lines in 87 files; 16.8k lines in `fitting/` |
| Untyped config (`AttrDict`), values copied onto `self` by `parse_config` | 1583 lines in 317 files |
| 7-row pulse tables, string gate lists through `eval`, 3 channel-number conventions | `experiments/MM_base.py` 3084 lines; 151 ported experiment modules |
| Four config files stored as blobs (hardware YAML, multiphoton YAML, two CSVs) | `mm.hardware.*` 151 leaves of one-element lists; `mm.multiphoton.*` dead; CSV text values |
| v1 orchestration: 2D data as a flat list of 1D jobs; sequential classes; assembled files | `mmlab/sequential.py`, `experiments/assembled_data.py` |

## 2. The target

One line in, physics out. A calibration or measurement is a short timeline on a typed device model, plus a pure estimator, plus a check. labdev does the queue, the data, the config versions and the live data. We write the physics.

```python
@node(reads=["q:qubit.f_ge", "q:qubit.pi_ge.*", "q:readout.*"], writes=["q:qubit.f_ge"])
def ge_ramsey(dev, detuning=1.0, wait=sweep(0, 10, 101)):
    t = dev.q.ge
    tl = Timeline(dev.active_reset(), play(t.hpi()), delay(wait), play(t.hpi()), measure(dev.q))
    return Scan(tl, fit=fits.ramsey, check=checks.ramsey(detuning),
                propose=lambda r: {"q:qubit.f_ge": t.freq + detuning - r["freq"]})
```

The language server knows every name in that block. No channel numbers, no register units, no copied cfg values, no index into a parameter list.

## 3. Decisions

1. **Fitting contract.** Every estimator is a pure function in `fitting/<theme>.py`: arrays in, a flat dict out with `ok`, `reason`, named physics values and `<name>_err` pairs (labdev indexes every float into its `quantities` table). Fits use lmfit models with named parameters (lmfit is already a dependency). Estimators never raise on bad data and never import labdev. A check is separate from a fit: it reads the fit dict and the data shape (start level, sampling, the fit on the visible feature), as the trust rules do. The v1 `*Fitting` classes and the port's `analyze()` become thin calls; position-indexed fit code is deleted theme by theme.
2. **Typed device model and native keys.** A key schema (`mmlab/core/keys.py`, pydantic) with unit and validator per key; targets by name (`q`, `M1`, `M2`, `S1`..`S7`, `M1-S1`..); scalars, not one-element lists; MHz, us, degrees; gains as the v2 fraction of full scale. Key spelling: qmeas names where the meaning is the same (`readout.freq`, `readout.gain`, `qubit.f_ge`, `qubit.pi_gain` ...), so that qmeas experiments can run on bf5's qubit; our own names for multimode keys. A `Device` object (frozen, typed) is built from `ctx.device()`. `AttrDict` exists only inside `legacy.py`, which builds the v1 cfg for the ports that are not yet replaced (round-trip tests on every pinned config set and on the calibrated branches).
3. **Config versioning.** labdev's config store is the only versioning. The v1 system (the four files, `job_server/config_versioning.py`, `experiments/branch_manager.py`, the config-version archive) is retired on the labdev line: `mmlab` does not import it today. The four blobs become native keys: `mm.multiphoton.*` is dropped (dead), the CSV rows become pair targets (`M1-S4: swap.*, floquet.*`), so each value has its own history and a CLI `config set` edits one value. Bias points stay as one config branch per coupler current.
4. **Station.** No station object in the new core. A job gets `ctx` (labdev: instruments with limits, values, save, sweep, live) and builds a `Device`; the board is `ctx`'s QICK instrument. `LabdevStation` stays only as the adapter for ports and goes with them; `experiments/station.py` (`MultimodeStation`) is v1-only.
5. **Orchestration.** A peripheral or structure sweep is `ctx.sweep` (one job, one run, raw data kept on cancel, live preview) or `run_grid`; dependent jobs are chained with `after_job`; a calibration is a graph of nodes with declared reads and writes. The graph comes from the declarations (an edge from the node that writes a key to each node that reads it). Multi-run data sets are a list of run codes plus an analysis attached with `client.attach`.
6. **Sequencer.** `mmlab/core/`: `pulses.py` (Pulse, Frame, envelopes; factories from calibration), `timeline.py` (play, delay, parallel, measure, branch, repeat, sweep, raw), `compile.py` (Timeline -> `AveragerProgramV2`; all unit conversion here), `readout.py`, `run.py` (through labdev ctx), `node.py`, `sim.py`, `mock.py`. Only `compile.py` and `mock.py` import qick; nothing in the core imports `experiments`, `slab` or `job_server` (a test checks this).
7. **Scope order.** Qubit only (readout, qubit spectroscopy, Rabi, Ramsey, T1, echo, single shot, active reset; ge then ef), then M1 (ladder, sidebands, parity, displacement, Kerr), then storage (swaps, Floquet, phase matrix). Each phase ends with its autocal phase running as new-core nodes on bf5, agreeing with the port within the repeat spread, and the replaced port modules deleted.

## 4. Work streams (phase 1: qubit only)

| Stream | Delivers | Depends on |
|---|---|---|
| A. Fitting contract | `fitting/contract.py` (lmfit model -> result dict), qubit estimators on it (resonator, Lorentzian, amp and length Rabi, Ramsey, T1, echo, single shot, error amplification); the trust estimators and autocal's checks use them; one T1 model | nothing |
| B. Keys and device | `keys.py`, `device.py` (q target, readout, active reset; M1/storage keys passed through), `legacy.py` with round-trip tests; a migration job that writes native keys into a new config branch | nothing |
| C. Sequencer | `pulses.py`, `timeline.py`, `compile.py`, `readout.py`, `run.py`, `sim.py`; qubit experiments as timelines; equivalence with the ports on the mock; then on bf5 | B's `Device` API (C starts on explicit `Pulse` values) |
| D. Nodes (after A-C) | `node.py`; autocal's readout and qubit phases as nodes; the port modules deleted | A, B, C |

Shared interfaces (agreed before the streams start):

- `Pulse(line: str, freq: float [MHz], gain: float [fraction of full scale], length: float [us], envelope: Envelope, phase: float [deg])`, frozen dataclass; any numeric field may be a `Sweep`. `line` is a wiring name (`qubit`, `readout`, `sideband`, `manipulate`, `storage`, `flux_low`, `flux_high`), never a generator number.
- `Device.q.ge.pi(**overrides) -> Pulse`, `.hpi(phase=...)`, `Device.q.readout -> Readout`; each factory records the keys it read.
- Estimator: `fit_<thing>(x, y, **known) -> dict(ok, reason, <name>, <name>_err, ..., snr, chi2_red)`.

## 5. Rules for this work

- Branches `labdev-guan/<stream>-<step>` from `labdev`; merged by PR when complete and green; each merge deletes the code it replaces.
- Tests: synthetic ground truth with known answers, real-data pins from stored runs, mutation checks; equivalence with the port before a port is deleted.
- Device: bf5 is ours for this work (guan 12-17). Device jobs use config branch `rebuild-0.40mA` (forked from `flux-0.40mA`); one job at a time; never load firmware. Records in the labdev notebook `bf5`.
