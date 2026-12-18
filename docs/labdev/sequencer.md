Status: current (2026-12-17). The sequencer core (rebuild stream C, phase 1: qubit only). Plan: `docs/labdev/rebuild.md` decision 6; design: `docs/labdev/rewrite-design.md` 3.3, 3.4, 6.

# The sequencer: experiments as timelines

An experiment is a short timeline on the typed device model, compiled to a tProc v2 program, run as one labdev job that stores one run.

```python
q = Device.from_ctx(ctx).q
tl = Timeline(play(q.ge.hpi(), "q.ge"), delay(Sweep(0.01, 10.01, 101, "wait")), play(q.ge.hpi(), "q.ge"),
              delay(0.025), measure(q.readout), delay(q.readout.relax_delay), frames={"q.ge": 1.0})
```

```
labdev submit bf5 mmlab.qubit:run name=ramsey wait=0.01:10.01:101 detuning=1.0 coupler_A=0.0004 --config rebuild-native-0.40mA
```

## The parts

| Module | What |
|---|---|
| `mmlab/core/timeline.py` | The IR: `play`, `delay`, `parallel`, `measure`, `branch` (feedback), `repeat`, `vz`, `raw`; frames; sweeps on named axes; JSON. `lower()` gives the flat steps that the compiler and the simulator both read. Pure. |
| `mmlab/core/compile.py` | Timeline -> `AveragerProgramV2` (qick 0.2.450). The only place that knows generator numbers and clocks. Reports what it chose. `schedule(prog)` lists what any v2 program plays, in physical units. |
| `mmlab/core/readout.py` | `Readout` (what `measure` and `branch` take; `dev.q.readout` builds it), `ShotLayout` (reads by name; replaces `lane_layout`), `Discriminator`. Pure. |
| `mmlab/core/run.py` | `Scan` (timeline + coordinates + estimator), `acquire`, `run(ctx, scan)`: one `ctx.save` per experiment (arrays, result, timeline JSON, compile report, figure). No station object. |
| `mmlab/core/sim.py` | A qutrit with T1/T2, detuning, amplitude error and dispersive IQ blobs that answers a lowered timeline. Plugs into the mock board. Pure. |
| `mmlab/core/mock.py` | The mock board for qick 0.2.450 programs, with the drivers' resource checks; imports nothing from `experiments`. |
| `mmlab/qubit.py` | The qubit experiments (below) and the job entry `mmlab.qubit:run`. |

Rules the compiler holds in one place:

- Timing: each step starts when the previous one has ended on every line and readout (v1's `sync_all` after each step). A delay right after a step merges into that sync, so the wait is rounded to tProc cycles once.
- Units: MHz, us, degrees and gain fractions go to qick as they are. Swept waits snap to whole tProc cycles, and the frame phases follow the snapped step. Swept pulse lengths snap to whole generator cycles (qick truncates the step: 0.02 us on a 399.36 MHz generator would play 7 cycles, 12 % short). Swept frequencies and gains: qick rounds the step. The scan's x is always the played value (`report["swept"]`, `report["axes"]`).
- Frames: a frame starts at its first pulse. From then on, each delay advances its phase by 360 x detuning x t. Pulse lengths do not advance it.
- Envelopes: one per (line, shape, sigma, length), shared. A flat-top ramp is 4 sigma on the qubit and readout lines and 6 sigma on the flux, sideband and manipulate lines (as v1). The envelope memory is checked while the program is built.
- Feedback: `wait_auto(settle)`, `delay_auto(settle + margin)`, read I, jump over the body when I < threshold x window cycles. Settle and margin come from `q:active_reset.*` through `branch(..., settle=, margin=)`; the compiler default is 0.20 / 0.0 us (bf5 2026-12-11).

## The qubit experiments

| Function | Port it replaces | Estimator (fitting/) |
|---|---|---|
| `resonator_spectroscopy` | `single_qubit/resonator_spectroscopy.py` | `spectroscopy.fit_resonator` on abs(z) |
| `qubit_spectroscopy` (ge, ef) | `pulse_probe_spectroscopy.py`, `pulse_probe_ef_spectroscopy.py` | `spectroscopy.fit_lorentzian` |
| `amplitude_rabi` (ge, ef) | `amplitude_rabi.py` | `rabi.fit_amplitude_rabi` |
| `length_rabi` (gauss: one timeline per length; const: hardware sweep) | `length_rabi.py` (deleted) | `rabi.fit_length_rabi` |
| `ramsey` (ge, ef; optional active reset) | `t2_ramsey.py` | `ramsey.fit_ramsey`; `delta` = f_qubit - f_pulse |
| `t1` (ge, ef) | `t1.py` | `decay.fit_t1` |
| `echo` (CP, CPMG, num_pi) | `t2_echo.py` (deleted) | `decay.fit_t1` (detuning 0) or `ramsey.fit_echo` |
| `single_shot` (optional active reset, heralded) | `single_shot.py` | `single_shot.assess_single_shot` |
| `active_reset` (composite on `branch`) | `MMProgramV2.active_reset` (qubit part) | - |
| `error_amplification` (pi, hpi; gain or frequency) | `error_amplification.py` | `error_amplification.ea_product` + `fit_error_amplification` |

The 1D estimators get the trace projected on its principal axis in the IQ plane (`mmlab.qubit.signal(data, read)`), so a fit does not depend on the readout phase (the ef T1 moves along Q).

Each experiment except resonator spectroscopy takes `relax=` (us, the wait after the readout). The default is `q:readout.relax_delay`. Example: autocal ran ge spectroscopy and the fine Ramsey at 250 us and ef spectroscopy at 500 us, while the native branch has 2500 us. The scan's `meta["relax"]` records the wait that was used. Resonator spectroscopy keeps its own `relax=50.0`.

## Ports: deleted or kept

Deleted: `mmlab/experiments/single_qubit/length_rabi.py` and `t2_echo.py`. Only their tests used them. Their schedules on the pinned config are frozen in `tests/data/sequencer_port_frozen.json`, and the equivalence tests compare the timelines with those rows.

Kept until stream D (autocal on timelines), because autocal or other ports still import them:

| Port | Used by |
|---|---|
| `single_shot.py` | autocal (readout steps), other ports (`active_reset_single_shot`, the cavity experiments) |
| `pulse_probe_spectroscopy.py`, `pulse_probe_ef_spectroscopy.py` | autocal qubit and ladder steps |
| `t2_ramsey.py` | autocal Ramsey steps |
| `amplitude_rabi.py` | autocal amplitude Rabi steps |
| `t1.py` | autocal T1 steps |
| `error_amplification.py` | autocal ladder and storage steps |
| `resonator_spectroscopy.py` | `flux_sweep`, `sequential_experiment` |
| `active_reset_single_shot.py` | not replaced: a different experiment (reset fidelity per stage, man and storage reset) |

## Deviations from the ports (each checked exactly in `tests/labdev/test_sequencer_equivalence.py`)

- v1 clock bugs are not reproduced (`docs/labdev/v1-clock-bugs.md`): the Ramsey wait is the labelled one. The port's default `ramsey_v1_wait_clock=True` plays it 7.1 % short; with the flag off the two programs are equal except for the phase below.
- Ramsey and echo phase: the second pi/2 gets 360 x detuning x (all waits since the first pi/2) and follows the snapped step. The port used 360 x detuning x step x k. This is a constant phase offset of the fringe plus less than 0.2 % on its frequency.
- No zero-gain phase-reset pulses at the start of a shot (v1 `reset_and_sync`). No effect for a qubit that starts in g.
- ef spectroscopy: the readout uses the calibrated phase (the port kept v1's phase 0).
- ef T1: the closing pi_ge ends before the readout starts (the port started both together).
- Resonator spectroscopy: one program with a hardware frequency sweep (the port ran one program per point). The readout config is sent before every readout. qick rounds the step: point k is less than 2 kHz from nominal; x is the played frequency.
- Single shot: one program, g and e interleaved shot by shot (the port ran two programs). The g shot plays a zero-gain pi, so with active reset its readout comes one pi length later.
- Amplitude Rabi ef: the test pulse uses the ef pi sigma by default; autocal's `amprabi_pre` used the ge sigma (equal on bf5 today, 0.035 us).

## On the device (bf5, rebuild-0.40mA / rebuild-native-0.40mA, coupler 0.4 mA)

Each pair: the port (`mmlab.jobs:run`) and the timeline (`mmlab.qubit:run`) in the same slot, analysed again with the same estimator. Run codes are labdev runs.

DEVICE_TABLE

## Tests

- `tests/test_core_timeline.py`, `tests/test_core_readout.py`, `tests/test_core_imports.py`: pure (frames against hand-worked numbers, sweeps, JSON, shot layout; only `compile.py` and `mock.py` import qick).
- `tests/labdev/test_sequencer_equivalence.py`: every experiment against its port (or the port's frozen schedule), pulse by pulse, with the deviations above checked exactly.
- `tests/labdev/test_sequencer_sim.py`: known truth through the whole path (timeline -> compile -> mock board -> sim -> estimator), the no-signal failure case, and the job entry on a fake ctx.
- `tests/labdev/test_sequencer_golden.py`: compiled pulse lists pinned in `tests/data/sequencer_golden.json` (regenerate with `tests/labdev/sequencer_golden.py`, review the diff).
