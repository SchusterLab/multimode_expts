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

Stream G (12-18, with autocal's ladder and manipulate phases) deleted `t2_ramsey.py`, `t1.py` and `pulse_probe_ef_spectroscopy.py`: after the readout, qubit, ladder and manipulate phases became node graphs nothing imported them. Their schedules on the pinned config are frozen in `tests/data/m1_port_frozen.json` (made at the parent of the deleting commit); `tests/labdev/test_sequencer_equivalence.py` compares the timelines with those rows. The port-only test of the v1 Ramsey clock (`ramsey_v1_wait_clock`) went with the port.

Kept, with the reason:

| Port | Used by |
|---|---|
| `single_shot.py` | other ports (`active_reset_single_shot`, `dual_rail_base`, qsim readout calibration, `_rb`, `single_shot_gain_sweep`, `readout_efficiency`), `mmlab/sequential.py` |
| `pulse_probe_spectroscopy.py` | replaced by `mmlab.qubit.qubit_spectroscopy`; kept as the bare-name case of `mmlab.autocal.port_class` (`BARE_NAMES`, three ports define the class name) and for `mmlab.jobs:run` by name; goes with the next port clean-up |
| `amplitude_rabi.py` | replaced by `mmlab.qubit.amplitude_rabi`; kept as the test port of the `mmlab.jobs` machinery (`test_mmlab_core`, `test_mmlab_live`, `e2e_labdev`, the `mmlab/jobs.py` example) |
| `error_amplification.py` | autocal storage and Floquet phases |
| `resonator_spectroscopy.py` | `flux_sweep`, `mmlab/sequential.py` |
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

## M1 (phase 2, stream E, 2026-12-17)

The manipulate mode M1 on the same core. `mmlab/m1.py` holds the experiments; the device model gives the pulses (`docs/labdev/keys.md`, "Reading values in code"):

```python
dev = Device.from_ctx(ctx)
dev.M1.ladder("e1-f1").pi()        # a qubit rung with one photon in M1 (qubit line, its own frequency)
dev.M1.sideband(0).pi()            # f0-g1 (sideband line, flat_top)
dev.M1.displace(0.5, phase=90)     # |alpha| = 0.5: gain = alpha / M1:gain_to_alpha
dev.prep_fock("M1", 2)             # the ladder pi pulses, v1 table gaps (10 ns before and after each)
dev.parity("M1", second_phase=180) # pi/2, M1:revival_time, pi/2 at 180 deg
```

```
labdev submit bf5 mmlab.m1:run name=rung_ramsey transition=g1-e1 wait=0.01:3.71:75 detuning=0.2 coupler_A=0.0004 --config rebuild-native-0.40mA
```

Frames. The qubit frequency with n photons in M1 is the ladder rung (`dev.qubit_freq("ge", n)`; f_ge + n chi_ge where the rung is not calibrated) and M1's own n -> n+1 frequency is freq + n kerr (`dev.M1.freq_at(n)`). Every pulse is built at the frequency of the frame it plays in, so the compiler needs no frame coupling for M1; a timeline frame (detuning per frame) works as for the qubit (`frames={"M1": 3.0}` in the cavity Ramsey). Frame coupling in the compiler (a pulse on one element shifting the phase of another) waits for the storage phase (Floquet phase matrix).

| Function | Port it replaces (autocal step) | Estimator | Value |
|---|---|---|---|
| `rung_ramsey` | `t2_ramsey` with `ramsey_pre` (`ladder.<rung>.ramsey`) | `fitting.ramsey` | `delta` -> `M1:ladder.<rung>.pi.freq` |
| `rung_amplitude_rabi` | `amplitude_rabi` with `amprabi_pre` (`ladder.<rung>.amprabi`) | `fitting.rabi.fit_amplitude_rabi` | `pi_gain` |
| `error_amplification` (rungs, sidebands; gain or frequency) | `error_amplification`, pulse type multiphoton (`ladder.*.ea_*`) | `fitting.error_amplification` (product; final e for a sideband) | `best` |
| `sideband_spectroscopy` | `pulse_probe_f0g1_spectroscopy` with `sideband_pre` (`ladder.<sb>.qspec`) | `fitting.spectroscopy.fit_lorentzian` | `freq` |
| `sideband_length_rabi` | `length_rabi_f0g1_general` (`ladder.<sb>.lenrabi`) | `fitting.rabi.fit_length_rabi` | `pi_length` |
| `sideband_chevron` (frequency x length, one program) | the same port through SweepRunner (`ladder.<sb>.chevron`) | `fitting.chevron.fit_chevron` (row rates, generalised Rabi: f0) | `freq` |
| `n1_map` (frequency x length, one program) | `error_amplification_2d` (`ladder.<sb>.n1_map`) | `fitting.error_amplification.fit_n1_map` | `freq` |
| `parity_delay` | `parity_delay` (`manipulate.revival_time`) | `fitting.parity.fit_parity_revival` | `revival_time` |
| `parity_frequency` | `parity_freq` (`manipulate.parity_freq`) | `fitting.spectroscopy.fit_lorentzian` | `freq` -> `M1:freq` |
| `cavity_ramsey` | `t2_cavity` with `user_defined_pulse` (`manipulate.cavity_ramsey`) | `fitting.ramsey` | `delta` -> `M1:freq`; `decay` (M1 T2) |
| `cavity_kerr` (alpha x wait, one program) | `t2_cavity_displacement` gain sweep | `fitting.cavity_kerr.assess_kerr_ramsey` | `kerr` |
| `parity_gain` (both parity signs in one program) | `parity_gain` with `pulse_correction` (`manipulate.gain_to_alpha`) | `fitting.parity.fit_vacuum_width` | `gain_to_alpha`, `alpha_scale` |
| `m1_t1` | `t1_cavity_mode` (manipulate, fock 1, map readout) | `fitting.decay.fit_t1` | `T1` |

The M1 estimators are stream F's (`docs/labdev/fitting-contract.md`), wrapped in `mmlab/m1.py`.

Deviations from the ports (each checked exactly in `tests/labdev/test_m1_equivalence.py`):

- The parity wait. `M1:revival_time` is the time from the end of the first pi/2 to the start of the second, and that is what `dev.parity` plays. The ParityDelay and ParityFreq ports played the v1 table (`get_parity_str` through `custom_pulse`), which adds 30 ns of gaps to the wait; the ParityGain port (`play_parity_pulse`) did not. So a revival time measured by the port's parity delay is 30 ns shorter than the native one; the native parity delay measures the native meaning.
- Hardware sweeps where the port ran one program per point: parity delay (wait), parity frequency (frequency), the length Rabi (plateau), the chevron (frequency and plateau), the N = 1 map (frequency and plateau), parity gain (both signs). x is the played value (qick rounds a swept frequency's step: 35 Hz on the manipulate line, 1.5 Hz on the sideband line).
- Rung Ramsey: the pi/2 gain is the rung's pi gain / 2 (the port: v1 integer division of the DAC gain, at most 1.5e-5 lower); frame phases as the qubit Ramsey.
- Small gaps: the parity delay's first pi/2 is 10 ns closer to the preparation and its readout 10 ns closer to the second pi/2; the parity frequency's readout 10 ns closer; parity gain's parity herald (active reset) plays `dev.parity` (no table gaps).
- Displacements are given in alpha (gain = alpha / gain_to_alpha, not rounded to a DAC integer); an overridden sigma keeps alpha (the gain follows the area).
- The sideband ramps use the ladder's sigma (`M1:ladder.f<n>-g<n+1>.pi.sigma`); the f0-g1 length Rabi port used `"":manipulate.ramp_sigma` (0.005 us in both on every stored set).

Tests: `tests/labdev/test_m1_equivalence.py` (22 cases against the ports), `tests/labdev/test_m1_golden.py` (`tests/data/m1_golden.json`), `tests/labdev/test_m1_sim.py` (known truth on `mmlab.core.sim.CavityModel`: qutrit x Fock with chi, Kerr, sideband, displacement, photon loss; two no-signal cases; the job entry), `tests/test_core_sim_cavity.py` (the cavity model against physics worked by hand).

### On the device (bf5, coupler 0.4 mA)

Each pair: the port (`mmlab.jobs:run`, config `rebuild-0.40mA`) and the timeline (`mmlab.m1:run`, config `rebuild-native-0.40mA`) back to back, one job at a time. The port's data is analysed again with the timeline's estimator. No configuration was written. Errors are the fit's 1 sigma. Notebook `bf5`: `N20261217-d05bac` (pass 1), `N20261217-f28d17` (pass 2).

- `rebuild-0.40mA` has a stale readout (phase about 100 deg off). So the port gets the readout phase, threshold and Ig/Ie of `rebuild-native-0.40mA` as `device_overrides`. Pass 1 rung Ramsey and rung amplitude Rabi ran before this change; their estimators use the principal axis and do not depend on the phase. The pass 1 error amplification pairs ran again with the overrides.
- Parity revival: the port's x is shifted by +30 ns (its table gaps), so both columns give the wait between the pi/2 pulses (see the deviations above).
- gain_to_alpha: the port's value is its own fit (the port has no trust rule), scaled by 32766. alpha_scale (parity contrast): port 0.918, timeline 0.895 (pass 1).

| Experiment | Pass 1 port / timeline (runs) | Pass 1 | Pass 2 port / timeline (runs) | Pass 2 |
|---|---|---|---|---|
| rung Ramsey g1-e1: delta (kHz) | `cgvb7` / `czw24` | -28.6 (5.1) / -20.1 (3.3) | `cy8mz` / `cm4kd` | -25.3 (3.3) / -26.6 (5.6) |
| rung amplitude Rabi g1-e1: pi gain | `cpb8n` / `cxn6e` | 0.2075 (0.0020) / 0.2087 (0.0019) | `cm9w8` / `che7q` | 0.2075 (0.0022) / 0.2065 (0.0022) |
| error amplification g1-e1: pi gain | `c6b4t` / `cp5n2` | 0.20931 (0.00004) / 0.20916 (0.00008) | `cmd7a` / `csm7m` | 0.20918 (0.00005) / 0.20932 (0.00003) |
| error amplification f0-g1: frequency (MHz) | `cak9w` / `cd3p8` | 1997.2566 (0.0004) / 1997.2572 (0.0003) | `c3ebr` / `c26m9` | 1997.2705 (0.0002) / 1997.2695 (0.0004) |
| f1-g2 spectroscopy (MHz) | `c5tr5` / `ch6m8` | 2000.26 (0.05) / 2000.23 (0.01) | `c22e9` / `cff34` | 2000.22 (0.007) / 2000.22 (0.008) |
| f0-g1 length Rabi: pi length (us) | `chb3z` / `cykk8` | 0.5366 (0.0038) / 0.5435 (0.0052) | `cgb83` / `cpap7` | 0.5268 (0.0039) / 0.5363 (0.0049) |
| N = 1 map f0-g1 (MHz) | `cc75n` / `ccwv3` | 1997.318 (0.003) / 1997.310 (0.013) | `c9wv7` / `cprb3` | 1997.325 (0.0002) / 1997.330 (0.006) |
| parity revival (us) | `cnp77` / `cx9nf` | 1.429 (0.004) / 1.419 (0.004) | `c3sx5` / `c77yp` | 1.404 (0.004) / 1.413 (0.004) |
| parity frequency: M1 (MHz) | `cdn7d` / `c6zsp` | 4981.66 (0.11) / 4981.65 (0.12) | `ct32g` / `crqh8` | 4981.64 (0.11) / 4981.58 (0.10) |
| cavity Ramsey: delta (kHz) | `c4ghv` / `cd7xm` | -34 (12) / -39 (11) | `cqgf3` / `c5fkc` | -28 (12) / -35 (12) |
| gain_to_alpha (alpha per unit gain) | `czv2e` / `cc9q8` | 40.16 / 39.99 (0.29) | `c57th` / `cx2gd` | 40.08 / 40.91 (0.32) |
| M1 T1 (us) | `cx24e` / `c6n9w` | 253 (11) / 252 (13) | `c6mwm` / `c2eeb` | 249 (12) / 245 (9) |

The pairs agree within about 2.5 sigma of the fits. Notes:

- f1-g2 spectroscopy reads about 3.5 MHz above the stored `M1:ladder.f1-g2.pi.freq` (1996.78 MHz) in both programs. This is autocal procedure finding 4 (`docs/status/autocal.md`): the sideband qubit spectroscopy reads about 3.5 MHz above the chevron. It is not a timeline defect.
- f0-g1 length Rabi: the timeline's pi length is 1.3 % (pass 1) and 1.8 % (pass 2) longer (1.1 and 1.5 sigma; 1.8 sigma together). No program convention explains it. The two compiled programs are the same pulse by pulse on the mock. Both use a flat_top with 6 sideband cycles of ramp on each side (sigma 0.005 us, 3 sigma per ramp). The swept value is the plateau only, in both programs, and the same ramp sigma, gain and frequency come from the two config branches. On v2 the tProc and the generators all run at 399.36 MHz, so the v1 clock flags do not apply to this port (`length_rabi_f0g1_general` has none). The only difference is the rounding of the plateau to whole cycles. The sweep asked for start 3/430.08 us and step 0.045 us. The port rounds each point (played = labelled within 0.5 cycle, 1.25 ns) and reports the labelled length. The timeline sweeps 3 + 18 k cycles (step 0.045072 us) and reports the played length. A noise-free fit with each convention gives pi lengths 0.03 % apart. The timeline's convention (x = the played plateau) is the right one physically, but the effect is negligible. The gap comes from the fitted phase, not the Rabi rate. The rates agree: 0.9127 / 0.9135 MHz (pass 1) and 0.9112 / 0.9052 MHz (pass 2, 1 sigma). The phases are -86.3 / -88.7 deg and -82.8 / -84.8 deg. The pi length comes from the phase and the rate together, so a 2 deg phase difference moves it by about 6 ns. The ramps add an area of about 12.5 ns (phase about -86 deg). Take this as fit noise in the phase, and watch it in stream G. The timeline's SNR is lower (10.2 and 10.9, against 14.2 and 13.7 for the port at the same reps); stream G can check why.
- Parity revival: both columns are biased early. On `rebuild-native-0.40mA` the parity pi/2 pulses played at `q:qubit.f_ge` 21 kHz above the qubit, so the fringe ran at |chi| + 0.021 MHz. On resonance the native revival is 1.53 to 1.54 us (stream G, `docs/labdev/nodes.md`).
- gain_to_alpha: pass 2 differs by 2 % (2.6 sigma of the timeline's fit); pass 1 by 0.4 %. Open.
- Error amplification: the fits are very precise, so small gaps are 1.7 to 2.4 sigma: 0.07 % in the g1-e1 pi gain, 1 kHz in the f0-g1 frequency. The 14 kHz f0-g1 step between passes is the same on both sides (device drift).
- Pass 1 f1-g2 spectroscopy port: the fit's SNR is 3.3 (the trust rule wants 5); pass 2 is good.

### Ports: deleted or kept after stream G

Stream G (12-18) deleted `error_amplification_2d.py`, `length_rabi_f0g1_general.py`, `parity_delay.py` and `parity_gain.py` (and `t2_ramsey.py`, above): only autocal's old ladder and manipulate phases ran them. Their schedules are frozen in `tests/data/m1_port_frozen.json`; `tests/labdev/test_m1_equivalence.py` compares the timelines with those rows, with the same deviations.

| Port | Kept because |
|---|---|
| `amplitude_rabi.py`, `error_amplification.py` | see above (the `mmlab.jobs` test port; autocal storage and Floquet) |
| `pulse_probe_f0g1_spectroscopy.py`, `parity_freq.py` | `mmlab/sequential.py` (the M1 flux sweeps `manipulate_spectroscopy_dc_flux_sweep`, `manipulate_dc_flux_sweep`) |
| `t2_cavity.py` | `t2_cavity_mod.py`, `t2_cavity_mode.py` |
| `t1_cavity_mode.py` | not replaced in full (storage modes, parity readout, fock 2) |
| `t2_cavity_displacement.py` | not replaced in full (qubit-in-e traces for chi, single-gain variants) |

## Storage (phase 3, stream H, 2026-12-18)

The storage modes S1..S7 through M1 on the same core. `mmlab/storage.py` holds the experiments; the device model gives the pulses and the frames (`docs/labdev/keys.md`, "The storage keys"):

```python
dev = Device.from_ctx(ctx)
dev["M1-S4"].swap.pi()              # the M1-S4 swap: flat_top on a flux line (< 1800 MHz: flux_low), plateau swap.pi
dev["M1-S4"].swap.hpi(phase=90)     # the half swap
dev["M1-S4"].floquet.pulse()        # the calibrated Floquet pulse (a pi / pi_frac swap, preload_flattop)
dev.prep_storage("S4", "+x")        # a storage state through M1 (ge pi/2, e-f pi, f0-g1, swap; table gaps)
dev.floquet_frames([4, 5, 6, 7])    # {"frames": ..., "couplings": ...}: the phase matrix for Timeline(...)
dev.storage_frames([4, 5])          # the storage idling frames (idling_freq) and idling phases
```

```
labdev submit bf5 mmlab.storage:run name=storage_chevron stor=4 freq=878.21:879.41:11 length=0.02:4.92:50 coupler_A=0.0004 --config rebuild-storage-0.40mA
```

Frame coupling. A pulse in one frame can shift the phase of others: `Timeline(..., couplings={"M1-S5": {"M1-S4": 1.35}})` adds 1.35 deg to frame M1-S4 after each play in frame M1-S5. `timeline.lower` applies it, so the compiler and the simulator get the same phases, and a Floquet train is played against the phase ledger by construction (v1 kept the ledger by hand in each program, `experiments/qsim/floquet_phase_frame.py`). Two families of frames, as v1 had two ledgers: the Floquet frames (one per pair; a Floquet pulse on B shifts A by `M1-S<A>:floquet.phase_from.M1-S<B>`, no self term) and the storage frames (one per storage; detuning `S<k>:idling_freq`; a swap in frame S<j> shifts S<k> by `S<k>:idling_phase.S<j>`, the diagonal too). A coupling may be a Sweep: the Stark amplification scans the candidate matrix entry as a coupling.

Hardware repeats. `repeat(n, *body, hw=True)` compiles to a tProc loop inside the shot (`open_loop` / `close_loop`). Each frame phase in the body must advance by the same amount in every pass; pulse k then plays at phase0 + k x advance, a qick sweep on that loop. The program does not grow with the depth (a 640-pulse Floquet train compiles to the same size as an 80-pulse one). `schedule()` unrolls such loops, so the equivalence tests compare them pulse by pulse with the ports' unrolled trains. A body holds plays, constant delays and virtual Z only; a frame whose advance per pass is swept may not be played in the body (it may be after it: the Stark amplification's B pairs).

| Function | Port it replaces (autocal step) | Estimator | Value |
|---|---|---|---|
| `storage_spectroscopy` | `rf_flux_spectroscopy_f0g1` with `stor_spec_pre` (`storage.<row>.spec`) | `fitting.spectroscopy.fit_lorentzian` | `freq` (the weak line: seeds the chevron window) |
| `storage_chevron` (frequency x length, one program) | `sideband_general` through SweepRunner (`storage.<row>.chevron`) | `fitting.chevron.fit_chevron` (STORAGE_FIT) + `check_chevron` (AUTOCAL_STORAGE) | `freq` = f0, `pi_length` |
| `storage_length_rabi` | `sideband_general` (`storage.<row>.len_rabi`) | `fitting.rabi.fit_length_rabi` + `check_rabi` (SWAP_AUTOCAL) | `pi_length` -> `M1-S<k>:swap.pi` |
| `storage_error_amplification` (frequency, gain; `fine=`) | `error_amplification`, pulse type storage (`storage.<row>.ea_*`) | `fitting.storage.fit_swap_ea` + `check_swap_ea` (SWAP_EA_AUTOCAL) on the product scaled to e | `best` (the checked value), `recentre` |
| `floquet_error_amplification` (frequency, gain) | `error_amplification`, pulse type floquet (`floquet.<row>.ea_*`) | `fit_error_amplification` + `fitting.storage.check_floquet_ea` (FLOQUET_EA_AUTOCAL) | `best`, `recentre` |
| `stark_amplification` (phase as a hardware sweep) | `SidebandStarkAmplification` (`floquet.phase_*`) | `fit_error_amplification(periodic=True)` on the product scaled to g + `check_stark_phase` (STARK_AUTOCAL coarse/fine) | `phase_from` -> `M1-S<A>:floquet.phase_from.M1-S<B>` |
| `storage_t1` | none in autocal (`t1_cavity_mode` has a storage path) | `fitting.decay.fit_t1` | `T1` |
| `active_reset_full`, `man_dump` (composites) | `MMProgramV2.active_reset` with man and storage reset | - | - |

The estimators are stream I's (`docs/labdev/fitting-contract.md`, storage), wrapped for a Scan in `mmlab/storage.py`. The 1D and 2D storage signals are the principal axis of the IQ trace, signed to follow I (the photon-in-M1 level high), so the start-high checks hold for any readout phase.

Deviations from the ports (each checked exactly in `tests/labdev/test_storage_equivalence.py`; the full active reset with the M1 dump at the chi-dressed offsets and the storage dumps is equal pulse by pulse):

- Hardware sweeps where the port ran one program per point: the spectroscopy frequency, the chevron (frequency and plateau), the length Rabi plateau, the Stark amplification phase (one program per B pulse count). x is the played value (qick rounds a swept frequency's step: the last spectroscopy point is up to 80 Hz from nominal).
- Flux spectroscopy: the probe is the labelled length. The port's default (`flux_v1_length_clock`) played it 7.7 % longer (v1 tProc cycles on a v2 generator).
- The f0-g1 pulse of the 'man' gate uses its ladder sigma (`M1:ladder.f0-g1.pi.sigma`; v1: `"":manipulate.ramp_sigma`; 0.005 us in both on every stored set).
- Floquet pulses go on the flux line of the swap rule (below 1800 MHz flux_low; v1's error-amplification gate used 1000 MHz, the qsim programs 1800). Both roles are generator 1 on bf5, so the programs are the same.
- `swap.ramp_sigma` (new, optional) wins over `"":storage.ramp_sigma` when set; no stored set has it.

Tests: `tests/labdev/test_storage_equivalence.py` (8 cases against the ports), `tests/labdev/test_storage_golden.py` (`tests/data/storage_golden.json`), `tests/labdev/test_storage_sim.py` (known truth on `mmlab.core.sim.StorageModel`: beam splitters through M1 with a gain-shifted resonance and the Stark phase of other rows; the phase matrix entry of the model is its Stark phase minus the walk of the storage's drive frame during the other pulse; no-signal cases; the job entry), `tests/test_core_sim_storage.py` (the model against physics worked by hand), `tests/labdev/test_storage_core.py` (hardware repeat = unrolled train; preload_flattop), `tests/test_core_timeline.py` (couplings and hardware repeats against hand-worked phases).

### Storage on the device (bf5, 2026-12-18)

Port (the v1 Experiment through `mmlab.jobs:run`, re-fitted with the estimators above) against timeline (`mmlab.storage:run`), back to back, M1-S4. Two passes per bias. Each cell: run codes port / timeline, then the values, port / timeline. The errors are the fit errors. The pass-to-pass scatter is larger than the fit error for the peak fits (a few points per peak), so compare the offsets with the scatter.

0.40 mA, branch `rebuild-storage-0.40mA` (from `rebuild-native-0.40mA`, keys migrated by c46br). The port ran on `rebuild-0.40mA` with the native readout as `device_overrides` (phase 149.7857, threshold -2.85884, Ig -7.69214, Ie 1.30245). These passes ran the code before stream I's estimators (58ad9ef); the port data were re-fitted with the same estimators as the timeline.

| Experiment | Pass 1 | Pass 2 |
|---|---|---|
| spectroscopy, freq (MHz) | c67re / ccf6d: 878.8616(46) / 878.8795(69) | cfew7 / cc7sc: 878.8584(40) / 878.8690(57) |
| chevron, f0 (MHz) | cf7kz / c2s7c: 878.8116(15) / 878.8100(21) | c27py / c6dbj: 878.8141(18) / 878.8078(21) |
| length Rabi, swap.pi (us) | c2q85 / cxnz9: 1.6736(67) (not ok: starts 30 deg from an extremum) / 1.6853(90) | cbmy2 / c228s: 1.6791(59) / 1.6680(96) |
| error amplification, freq (MHz) | c8nwb / cvb35: 878.81243(17) / 878.81273(13) | cepy2 / c7vxh: 878.81249(18) / 878.81317(7) |
| error amplification, gain | cbts5 / cv2q4: 0.29563(17) / 0.29568(12) | cf6g9 / cez4n: 0.29557(20) / 0.29546(15) |

0.15 mA, branch `rebuild-storage-0.15mA` (from `flux-0.15mA`, keys migrated by c4tr2). Before the pairs: readout node ccs7z and the qubit graph ct2n6 on the branch (both ok; one echo scan was too short, the longer one was ok), and the timeline length Rabi cpn4b: swap.pi 1.1445(79) us (stored 1.1505). Both sides ran 7ce4f19 (stream I's estimators) on the same branch. Stored values: floquet.freq 868.35027 MHz, floquet.gain 0.11976, pi_frac 40, phase_from.M1-S5 1.349 deg.

| Experiment | Pass 1 | Pass 2 |
|---|---|---|
| Floquet error amplification, freq (MHz) | cgke8 / cj6cm: 868.35043(8) / 868.34982(9) | cz8pf / ctaz4: 868.35030(10) / 868.34984(12) |
| Floquet error amplification, gain | ckeq5 / c789z: 0.12077(4) / 0.12065(6) | c92pg / ctyd7: 0.12072(3) / 0.12060(4) |
| Stark amplification S4 <- S5, phase_from (deg, coarse) | c3yy2 / cwtd3: 1.398(24) / 1.438(20) | c7txg / c25rh: 1.420(25) / 1.453(18) |

What the passes show:

- All values agree within the scan resolution. The 0.40 mA error amplification and chevron agree within 1 to 3 fit errors; the spectroscopy (the weak line, a seed for the chevron window) differs by 10 to 18 kHz on a line some 100 kHz wide.
- At 0.15 mA the three Floquet pairs have a small offset of the same sign in both passes: frequency -0.5 kHz (the scan step is 2 kHz, the product peak about 10 kHz wide), gain -0.0001 (0.1 %), phase +0.04 deg (the peak is about 3 deg wide). The x axes are equal to the Hz, and the programs are equal pulse by pulse in `tests/labdev/test_storage_equivalence.py`. The remaining difference is the order of the points: the timeline sweeps them inside one program, the port runs one program per point. The offsets are below what the autocal checks resolve; I did not chase them further.
- A coupler bias change (0.40 to 0.15 mA, yoko write) takes 5.1 s.

### Ports kept

No storage port is deleted yet. Each still has a caller that is outside this stream:

- `experiments/single_qubit/rf_flux_spectroscopy_f0g1.py`, `experiments/single_qubit/sideband_general.py`, `experiments/single_qubit/error_amplification.py`, `experiments/qsim/sideband_stark.py`: the autocal storage and Floquet phases call them by class name (`experiments/autocal/_storage.py`, `experiments/autocal/_floquet.py`). The storage nodes (stream J) replace these calls; delete the ports after that.
- `sideband_general` is also the cavity port of `mmlab/jobs.py` (docs and `tests/labdev/test_port_cavity.py`), and `rf_flux_spectroscopy_f0g1` the flux spectroscopy of `mmlab/sequential.py`.
- `error_amplification` is also the reference of the qubit and M1 equivalence tests (`tests/labdev/test_sequencer_equivalence.py`, `test_m1_equivalence.py`, `test_port_coherence.py`) and the base of `error_amplification_2d.py`.
- `sideband_stark` is the base of `experiments/qsim/sideband_stark_shift_cal.py` and of other qsim programs.
- guan's and jonginn's notebooks (`measurement_notebooks/guan/`, `measurement_notebooks/jonginn/`) import all four.

Not ported: the acceptance walk and its readout calibration (multiparity sequential readout). They need an IR extension: a branch on a stored earlier readout with an else path. That goes with the storage nodes or a follow-up.
