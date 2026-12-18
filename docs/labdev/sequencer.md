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

Pass 1 (2026-12-17, both on rebuild-0.40mA, readout phase about 100 deg off) and pass 2 (port on rebuild-0.40mA, timeline on rebuild-native-0.40mA after the readout recalibration `cex3n`; the active-reset pairs both on native). Errors are the fit's 1 sigma.

| Experiment | Pass 1 port / timeline (runs) | Pass 1 result | Pass 2 port / timeline (runs) | Pass 2 result | Agree |
|---|---|---|---|---|---|
| single shot | `cs2tq` / `ckp9c` | F 0.957 / 0.960 | `ca64h` / `c8473` | F 0.955 / 0.956; timeline angle 0.4 deg after recalibration | yes |
| qubit spec ge (MHz) | `c6d2b` / `cpba9` | 3562.986(14) / 3563.002(13) | `cwn7g` / `cd4dt` | 3562.952(17) / 3563.012(15) | yes (spread 60 kHz on a 300 kHz line; Ramsey below is the precise check) |
| Ramsey ge (delta, kHz; T2*, us) | `c3ggj` / `c4wfm` | -21.7(5) / -21.0(6); 86(24) / 102(37) | `ch6xq` / `c2hjf` | -24.6(5) / -25.3(6); 129(53) / 107(46) | yes |
| amplitude Rabi ge (pi gain) | `chs8x` / `c9kmw` | 0.21003 / 0.21007 | `c6v5d` / `c9fjq` | 0.21044 / 0.21017 | yes (0.13 %) |
| T1 (us) | `cw67b` / `czz8g` | 347(15) / 329(12) | `c6cny` / `ctf8e` | 353(17) / 366(20) | yes |
| qubit spec ef (MHz) | `ct79w` / `cb3wv` | 3419.569(25) / 3419.584(22) | `csw85` / `cdkt2` | 3419.610(27) / 3419.540(27) | yes (spread 70 kHz on a 340-400 kHz line) |
| Ramsey ef (delta, kHz; T2, us) | `cc8a5` / `cg3my` | -9.8(2) / -14.5(9); 36(2) / 24(1.4) | `cc9h4` / `crn9v` | -13.1(6) / -13.4(10); 28(1.3) / 26(1.8) | yes in pass 2; pass 1 was a device fluctuation (same program, equivalence test) |
| amplitude Rabi ef (pi gain) | `c6dna` / `cs26k` | 0.17208 / 0.17193 | `cx5r3` / `c4xf2` | 0.17244 / 0.17348 | yes (0.1 %, 0.6 %) |
| T1 ef (us) | `cyj2t` / `c2jw2` | 112(12) / 95(10) | `c7dv9` / `c6by4` | 97(10) / 103(13) | yes |
| echo (T2E, us) | `c7k7d` / `chdr9` | 211(17) / 190(16) | `cse8j` / `cer44` | 198(18) / 245(20) | yes (the sign of the difference changes between passes) |
| length Rabi (pi length, us) | `cs9p4` / `c4vke` | 0.03584 / 0.03549 | `c82az` / `chnn3` | 0.03564 / 0.03565 | yes |
| resonator spec (MHz) | `cfkm5` / `cztt6` | 750.158(6) / 750.147(3) | `cx8cx` / `cxww6` | 750.153(8) / 750.143(4) | yes; the timeline is 10 kHz lower in both passes (1.1 to 1.6 sigma; open) |
| error amplification ge pi (gain) | `czb4f` / `c5k3v` | 0.20975(6) / 0.21069(7) | `c2rja` / `cqa8f` | 0.21029(2) / 0.21037(6) | yes in pass 2 (0.04 %); pass 1 used the stale Ig/Ie on the timeline side |
| single shot, active reset | `c9tbt` / `c2wd6` | both fail: stale readout phase | `cg974` / `ckh2w` | F 0.982(2) / 0.980(2); herald kept 0.992 / 0.991 | yes |
| Ramsey ge, active reset (delta, kHz) | - | - | `c6dde` / `chx6q` | -25.8(6) / -26.0(6); T2* 94(32) / 103(41) | yes |

## Tests

- `tests/test_core_timeline.py`, `tests/test_core_readout.py`, `tests/test_core_imports.py`: pure (frames against hand-worked numbers, sweeps, JSON, shot layout; only `compile.py` and `mock.py` import qick).
- `tests/labdev/test_sequencer_equivalence.py`: every experiment against its port (or the port's frozen schedule), pulse by pulse, with the deviations above checked exactly.
- `tests/labdev/test_sequencer_sim.py`: known truth through the whole path (timeline -> compile -> mock board -> sim -> estimator), the no-signal failure case, and the job entry on a fake ctx.
- `tests/labdev/test_sequencer_golden.py`: compiled pulse lists pinned in `tests/data/sequencer_golden.json` (regenerate with `tests/labdev/sequencer_golden.py`, review the diff).
