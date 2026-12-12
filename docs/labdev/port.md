Status: current (2026-12-11). Design and rules of the tProc v2 / labdev port on branch `labdev`.

# The multimode experiments on tProc v2 and labdev

Branch `labdev` ports the BF5 multimode experiments from tProc v1 (qick 0.2.291, `axis_tproc64x32_x8`) to tProc v2
(qick 0.2.450, the newest release, `qick_processor` revision 27 on the BF5 v2 image `qick_216_rfbv2.bit`) and runs
them through labdev (SchusterLab/qubit-measurement, branch `engine`): labdev owns the instruments, the queue, the
configuration store and the data; this repository supplies the experiments as a labdev job repository.

It builds on branch `v2` (guan, 2026-10-29): its survey `docs/v2/v2-port-summary.md` (95% of programs are plain
sweeps; the work is ~8 feedback routines and 3 long-pulse experiments) and its v2 image description. It does not use
Strumento (not public; labdev and the newest qick do not need it).

## Why a parallel package

`mmlab/` sits beside `experiments/`. A port subclasses the v1 Experiment of the same name and replaces only the QICK
program and `acquire()`; `analyze()` and `display()` are inherited. So:
- `main` keeps running on pippin (v1, the worker) until the v2 path is trusted; nothing in `experiments/` changes;
- changes to analysis on `main` reach the v2 path by a merge, without conflicts;
- calibrations stay in one store, in v1 units, read by both (gains in DAC units, see below).

## Layout

| Path | What |
|---|---|
| `mmlab/hw.py` | v1 -> v2 wiring by physical port; gain and trigger-offset units |
| `mmlab/config.py` | the multimode cfg (hw, device, datasets) from the four config files or from labdev values |
| `mmlab/base.py` | `MMProgramV2` = `AveragerProgramV2` + `MM_base`: the v2 base program |
| `mmlab/mock.py` | `MockQickSocV2`: qick 0.2.450's soc calls stubbed, resource checks kept |
| `mmlab/experiments/<theme>/<module>.py` | ports, same module and class names as in `experiments/` |
| `mmlab/station.py`, `mmlab/jobs.py` | labdev: a station on labdev's instruments, job entry points |
| `mmlab/sequential.py` | v1's sequential sweeps (JPA, coupler, RB depth) on the station's sources |
| `configs/soccfg_snapshot_v2.json` | the BF5 v2 image description (from branch `v2`, 2026-12-01) |
| `tests/labdev/` | offline tests: translation, compile, mock acquisition |

## Porting rules

| v1 | v2 (`MMProgramV2`) |
|---|---|
| `class P(MMAveragerProgram / MMRAveragerProgram / MMNDAveragerProgram / AveragerProgram / RAveragerProgram)` | `class P(MMProgramV2)` |
| `__init__` copying reps/rounds into cfg | delete: the base reads `cfg.expt.reps` (and `rounds` in `acquire_iq`) |
| `initialize()` + `self.MM_base_initialize()` | `_initialize(self, cfg)` + `self.MM_base_initialize()` |
| `body()` | `_body(self, cfg)` |
| `update()` with `mathi` on a register | `self.add_loop("x", n)` in `_initialize`, `QickSweep1D("x", start, stop)` on the parameter |
| gain sweep in DAC units | `self.gsweep("x", start_dac, stop_dac, ch)` |
| `add_gauss(ch, name, sigma=us2cycles(s), length=...)` | `self._gauss_env(ch, s_us, mult)` -> envelope name; or `add_gauss(..., sigma=s_us, length=...)` (us) |
| `set_pulse_registers(...)` + `pulse(ch)` / `setup_and_pulse` | `self.add_pulse(ch, name, style, freq=MHz, phase=deg, gain=self.g(dac, ch), ...)` once, `self.pulse(ch, name, t=0)` |
| `freq2reg`, `deg2reg`, `us2cycles` for pulse parameters | none: MHz, degrees, us |
| `sync_all(self.us2cycles(t))` | `self.delay_auto(t)` |
| `sync_all()` | `self.delay_auto()` |
| `measure_wrapper()` | `self.measure_wrapper()` (same timing: 10 cycles, readout, wait, relax_delay) |
| `measure(...)` + `wait_all` + `read` + `condj` + pi + `label` | `self._readout(q)` + `self._conditional_pi_ge(label)` (or `_read_and_branch`) |
| `prog.acquire(soc, readouts_per_experiment=n, ...)` -> `xpts, avgi, avgq` | `prog.acquire_iq(soc, progress=...)` -> `avgi, avgq` (per readout, `(n_reads, *loops)`); x points computed by the Experiment |
| `prog.collect_shots()` (`di_buf`) | `prog.collect_shots()` -> I, Q `(*loops incl. reps, n_reads)` |
| `self.im[self.cfg.aliases.soc]` | unchanged: the station puts the v2 soc there |

Experiment ports keep `self.data` keys and shapes, so the v1 `analyze()`/`display()` work unchanged. Where an
Experiment's own `acquire()` does more than run the program (a Python loop over points, a calibration first), port
that logic as it is.

Methods of `MM_base` that only build pulse tables or read datasets are inherited unchanged (gate tables, state
preparation, `get_parity_str`, swaps, reset bookkeeping). Those that emitted v1 instructions are rewritten in
`mmlab/base.py`. Waveform features (2026-12-11), v1 names and signatures: `custom_pulse(waveform_preload=)` with
`load_opt_ctrl_pulse` (inline optimal-control I/Q, scaled as v1: not normalised, Q negated),
`custom_pulse_with_preloaded_wfm` (gate tables; `expt.preloaded_pulses` / `use_arb_waveform` raise: v1 could not run
them), `add_preloaded_flat_top`, `register_long_pulse` / `play_long_pulse(_rise/_const/_fall)` (rise, const chunks of
at most 65000 cycles at gain // 2, fall, back to back). Envelopes are shared per line and shape; an overflow of a
generator's envelope memory (65536 samples = 10.3 us on gens 0-7, 16384 on gen 8) raises `EnvelopeMemoryError` while
the program is built, naming the pulses. Their docstrings list the deviations. Ported: `play_parity_pulse`,
`play_joint_parity_pulse`, `joint_parity_active_reset` (as v1, the readout starts with the second pi/2;
`expt.jp_sync_before_readout=True` waits for it), `slow_ge_pulse_active_reset`.

## Units and wiring (mmlab/hw.py)

- **Channels by port.** v1 gen/readout indices -> DAC/ADC name in the v1 description -> index on that port in the v2
  description. BF5: gens 0-5 keep their indices (DACs 20-23, 30, 31). `storage_in` (v1 gen 6, mux4 on DAC 00) has no
  port on the v2 image: unmapped, any use fails with the reason. Both v1 readouts (`readout`, `cavity_out`: PFB
  channels on ADC 20) land on the single dynamic readout of ADC 20.
- **Gains** stay in DAC units everywhere (configs, datasets, sweep starts and steps). `gain_v2 = gain_dac / 32766`.
  Exact at the register: v1 writes the integer, v2 writes `fraction * maxv` for arb, const and flat_top (both halve the
  flat_top plateau internally). Exception: qick 0.2.450 makes a flat_top pulse's ramp gain even, so an odd DAC gain
  plays its ramps one unit lower than v1 (e.g. 8175 -> 8174); the plateau is the same.
- **Trigger offset**: v1 `device.readout.trig_offset` is v1 tProc cycles (430.08 MHz); v2 uses us
  (`trig_offset_us` wins when present). The v2 tProc runs at 399.36 MHz, so cycles must not be carried over.
- **Feedback threshold**: v1 compared the accumulated I with `threshold * readout length in readout cycles`; so does v2.
- `prepulse_creator2.qubit()` and `.buffer()` hard-code gens 2 and 1 (v1 indices). They equal the v2 indices on this
  image; `tests/labdev` pins that.

## Timing equivalences

- `custom_pulse`: each pulse 10 ns after the previous one ends, as v1 (sync before arb/flat_top pulses and after every
  pulse; none after an opt_cont pulse on the qubit line). A zero-gain const row is a wait.
- Feedback: v1 played the conditional pi "as soon as the read returned" (late, after a 0.10 us wait). v2 schedules
  against a reference time, so the base waits for the readout data (`wait_auto(settle)`), moves the reference past
  the readout end (`delay_auto(settle + margin)`), then branches. settle 0.10 us (v1), margin 0.10 us; both can be set
  per job (`feedback_settle_us`, `feedback_margin_us`).

## Known deviations

- Amplitude Rabi, `pulse_type='flat_top'`: v1 wrote the swept register to ramp and plateau gains, so the ramps were at
  half the plateau. v2 keeps them matched. Same plateau amplitude for `start=0`.
- `preload_flattop` envelopes are built with qick 0.2.450's `gauss` helper. v1 kept qick 0.2.291's (its
  "GAUSS_BUG" behaviour); if the two differ, the ramps differ slightly.
- The phases of the pulse table passed to `custom_pulse` are no longer modified in place.
- Gate-based prepulse (`custom_pulse_with_preloaded_wfm`): kept from v1, every qubit gauss row plays the pi_ge envelope
  (pi_ge sigma) and every flux flat_top row the `device.manipulate.ramp_sigma` ramp, whatever the row's sigma; gen
  numbers are read by role (gen 3 -> flux_high). Not v1: f0-g1 / `man` flat_top rows play custom_pulse's envelope (v1
  asked for a `pi_f0g1` envelope no code adds, so the default HistogramPrepulse table failed on v1).
- Ramsey (v1 bug, kept by default): v1 converted the wait with `us2cycles(t, gen_ch=qubit)` (399.36 MHz generator
  cycles) and waited that many 430.08 MHz tProc cycles, so the played wait was 7.1% shorter than `xpts` while the phase
  advance used the labelled step: fitted detuning x0.93, T2 ~7.7% long; zero detuning unaffected. The port plays v1's
  wait unless `expt.ramsey_v1_wait_clock=False`. Fix on `main` first (drop `gen_ch`), then flip the v2 default.
- Same v1 clock bug elsewhere (kept by default, a flag plays the requested length): v1 wrote pulse lengths in tProc
  cycles into generator registers, ~7.7% long: `man_f0g1_ramsey`'s const excursion (`kerr_v1_length_clock`), both
  flux pulses in `flux_amplitude_calibration` and `Qsimf0g1Sepctroscopy` (`flux_v1_length_clock`).
- Swept waits are snapped to the nearest v2 tProc cycle (2.504 ns; v1 2.325 ns); a step under half a cycle raises.
- Shots: v2 runs reps outermost; ports return shots in v1's flat order so the v1 shot analysis reads them unchanged.
- Each port's docstring lists its own deviations, including v1 behaviour kept although it looks wrong.

## Sequential sweeps (mmlab/sequential.py)

v1's sequential experiments run one Experiment many times while they step an instrument or a parameter. The
notebooks use two of them: `histogram_sweep_class` (JPA current, and pump power x JPA current) and `MM_DualRailRB`
(RB depth). Both are ported, with the seven coupler-current sweeps of `sequential_experiment.py` (no notebook calls
those, but they are the only v1 code that steps the coupler). The rest of `sequential_experiment.py` is not ported.

- Job: `bin/labdev submit bf5 mmlab.jobs:sequential --wait name=histogram_jpa_current_sweep jpa_current_start=-5
  jpa_current_stop=-4 jpa_current_step=0.05 reps=1000`. The parameters are merged over the sweep's section of
  `configs/experiment_config.yml` (or `exp_param_file`), as the notebooks set `loaded[sweep]`.
- The sources are the station's (`yoko_coupler`, `yoko_jpa`, `jpa_pump`, labdev drivers); no instrument is built
  by address. The Experiments are the v2 ports. v1's sweep loops, data keys and files are kept.
- Limits: the whole sweep is checked before the first write: every point, plus where v1 starts (coupler 0) and
  ends (0.32 mA or 0). The checks use the setup's `max_abs_level.current` and slew for the Yokogawas, the pump's
  `max_power`, and v1's own bounds (JPA -10..10 mA, pump -15..-5 dBm). If the setup gives the JPA flux no limit
  (BF5 today), every JPA sweep is refused before anything is written.
- labdev runs: one per file v1 writes. That is one run per histogram current sweep (one per pump power in the
  2D sweep), and one run per point for the RB and coupler sweeps. A sweep stopped by an error keeps the runs it
  stored.
- Deviations are listed in the module docstring. The main ones: the ramp rate is the setup's slew, not v1's
  sweeprate. The order is mode, output, level (the pump: power, then output). The histogram and RB sweeps set the
  coupler first, as the worker does before a job (`avoid_yoko`). v1's 30 mA stop is replaced by the check up front.
  Two coupler sweeps (cavity_t1_*) cannot run on v1 or v2 (3-element f0g1_param).
- Tests: `tests/labdev/test_mmlab_sequential.py` (labdev's simulated GS200 and SC5511A on the mock soc).

## Measured on BF5, 2026-12-11 (v2l, labdev setup bf5; runs in labdev's bf5 notebook)

Coupler left where the multimode worker set it (`avoid_yoko`: labdev could not reach the Yokogawas). Calibration
values: the live v1 set of 12-10 (CFG-HW-20261210-00071, M1-20261210-00018, FL-20261208-00250), passed per job; the
seed in labdev (pinned set of 2026-09-08) is stale and must be replaced.
- Board: soccfg equals `configs/soccfg_snapshot_v2.json` (board_info cr9by).
- Time of flight: the readout pulse arrives 0.47 us after the trigger (cgeb2).
- Qubit frequency: as v1's (spectroscopy cp72b 3563.0; Ramsey cq2x6 +0.4 kHz from 3563.023); waits are right on v2
  (Ramsey cc6mh: 1.0004 MHz fringes for 1.0 MHz set). T2* 284 +/- 25 us (cq2x6), T1 about 250 us (cqp3n, loose).
- Gains (item 2): v2 drives harder at the same DAC value. ge pi 6930 vs v1 9263 (chpc3, 1.34x), ef pi 5666 vs
  7628 (cc3cr, 1.346x). Both fit v2 output = 1.466 x v1 times sinc(f/fs_v2) / sinc(f/fs_v1) (fs 6389.76 vs
  6881.28 Msps; the v2 image's DACs are in VOP mode, run at DAC_AVTT 2.5 V). Predicted: 1.46 at 750 MHz (readout),
  1.43 at 1986 MHz. Readout used 2300 / 1.34 = 1720 (c83eg: F 0.86 without reset).
- Readout phase for branching: 317.5 deg (I axis along g-e, e at higher I; c23nz), threshold -2.671.
- Active reset (item 3): works (cjyf5: F 0.986 with herald). The settle time after the readout is what matters:
  0.05 us e kept 52 %, 0.10 us 83-90 %, 0.15-0.20 us 98-99 %; the margin has no effect. Defaults now settle 0.20,
  margin 0 (0631488).
- f0g1 (man 1): line at 1989.95 MHz (cq4en), 3.7 MHz above 12-10; swap 0.263 us at gain 5594 (c3ajf), 2.7x v1's
  rate per gain. Not comparable until the coupler is at its calibrated current: the sideband lines' gain factor is
  still open.

## Bring-up on labdev, 2026-12-11/12 (engine on pippin-meas; record: labdev notebook bf5)

What was changed on the shared setup, all reversible (`labdev config log bf5`, `config move` to undo):
- 2026-12-11: engine moved from DESKTOP-GONKTN3 to pippin-meas; both SC5511As now on pippin's USB, driven
  through the vendor DLL (jpa_pump 10001E48, max_power 0 dBm, Dave; readout_lo 10003495, 8.8 GHz +13 dBm, not
  written). JPA flux (.149): current mode, voltage limit 1 V (line reads 50 ohm), left at 0 mA.
- 2026-12-11: JPA search without and with pump (8.049 GHz, -16..-2 dBm, +-10 mA): no resonance, no gain; set
  aside (Dave). Runs cke7c, c8m3f, c5cgn, cz3f8, cy4f2, cm65c.
- 2026-12-11: autocal readout (cd758) and qubit (cbw8r, cy5qj) on tProc v2 wrote the readout phase/threshold,
  f_ge, ge/ef gains, T1s to configuration main; single shot F 0.951. f_ef set by hand to 3419.576 from a
  0-20 us ef Ramsey (c8ea8): ef_spec at SNR 6.6 was 84 kHz low and ef_ramsey's 0-80 us window is long for
  T2*_ef ~28 us.
- 2026-12-11/12: ladder g0-e0, e0-f0 (c6vg2, c8whj): g0-e0 error amplification centres 330 kHz above the
  Ramsey f_ge (3563.35 vs 3563.02) with either gain; e0-f0 agrees with its Ramsey. f0g1 qspec
  stopped at SNR 4.97 with the line at 1989.75 (v1 1986.22).
- 2026-12-12: g-e settled by two Ramseys (cyww8 at 3563.02 gives the set 0.500 MHz fringe, crra8 at 3563.35
  gives 0.815): v2 error amplification reads g-e ~330 kHz high (g0-e0 and g1-e1), cause open; multiphoton
  gn-en frequencies set by hand (g0-e0 3563.0197, g1-e1 3562.681). f0g1: weak-drive line 1989.78, at the
  working gain 8000 1986.13 (v1 1986.22): the 3.6 MHz is the drive's own shift; swap 0.491 us (v1 0.504).
  Ladder done to f1-g2 (c2mqj, c95a2) after scaling the photon-1..3 g-e/e-f gains by 0.745.
- 2026-12-12: v2/v1 drive per line, measured: qubit 1.34, manipulate 1.41 (gain_to_alpha 0.000982 ->
  0.001387, cng7g), M1-S4 flux swap 1.13 (gain 9034 -> 7966), f0g1 sideband 1.0. Use these to rescale the
  remaining v1 gains (other storage modes, floquet swaps).
- 2026-12-12: manipulate (c247a, cyhn2, cng7g): revival 1.342 us, parity freq 4992.517, active-reset single
  shot F 0.986; cavity Ramsey needs displacement gain 500 on v2 (1500 gives |alpha| ~2, revival peaks).
- 2026-12-12: storage M1-S4 (cp84v..csqh6): 868.35 MHz +-0.015 at gain 7966, pi 1.1505 us; the coarse step's
  product-peak fit was wrong (868.14), its symmetry centre right; the fine frequency pattern has little
  contrast on v2 (r2 0.08-0.5) while the gain pattern is clean. Open.

## To measure on the device before trusting v2 results (with the v2 image, Brad's mornings)

1. Readout: time of flight (trigger offset in us), the readout phase and the threshold (`single_shot`); the dynamic
   readout's IQ offset and scale differ from the v1 PFB readout, so v1 thresholds are not valid.
2. Gains: one same-day amplitude Rabi on v1 and v2 (pi gain); expected equal at the register.
3. Feedback latency: the shortest `feedback_margin_us` for which active reset still works; then fix the default.
4. Multiparity readout: the second pi/2's phase is chosen at run time by copying a waveform-memory entry
   (`read_wmem`/`write_wmem`) after the first read; check it against v1 on the device.
5. Floquet: (a) `pulse_with_phase` (phase written into the waveform registers before the port write) gives the
   intended phases; (b) calibrate `mmlab/floquet_timing.py`'s cost model (assumed 10 ns per instruction, +20 ns per
   taken jump; qick 0.2.450 publishes no timing); (c) THE FLOQUET CYCLE IS LONGER on v2 (+3.0% at sync 1, +3.2% at
   sync 2, +1.0% at sync 10 on the pinned config: v1's 53.5 ns slot is 21.36 v2 ticks), so per-cycle quantities
   (couplings from pi_frac and the cycle time, StarkCal's phase per cycle) must be re-measured; v2 jobs record
   `prog.floquet_cycle_us` (experiments/floquet_timing.py knows only v1 clocks).
6. Whether the tProc runs ahead into the next shot as on v1 (AveragerProgramV2's end-of-shot `wait_auto`, final_wait).
7. Nyquist zones and filters on the lines whose generator moved sampling rate (v1 gens 4, 5 at 6881.28 Msps; v2 at
   6389.76 Msps): the readout DAC (31) is one of them.

## Hardware questions (only a person can answer)

- `storage_in` (Dave 2026-12-11: fix it): the v2 image has no DAC 00, but gens 6, 7, 8 (DACs 32, 33, 10, full speed) are
  unused. Moving the storage_in cable from DAC 00 to DAC 32 makes it v2 gen 6 (`to_v2(..., wiring=...)`). v1 has no
  generator on DAC 32, so the move ends storage_in on the v1 image. The other way is a v2 image built with DAC 00.
- Front end: no QICK box under software control (the daemon starts a plain `QickSoc`; no card settings anywhere).
  The board is a bare ZCU216 eval board (soccfg `board: ZCU216`, no `extra_description`; labdev's QickBox driver
  finds no daughter cards). The v2 image `qick_216_rfbv2.bit` is an RF-board build (slab-qick, yap #2261), but the
  daemon runs it as a plain `QickSoc`, as the v2 slot always has; whether an RF board is physically attached is not
  known (someone at the rack). Dave 2026-12-11: note it, stay compatible for now, upgrade later.
- Compatibility as run today (v2l): the same image and the same plain `QickSoc` as the team's v2 slot, with qick
  slab-0.2.450.1 instead of 0.2.418; DAC_AVTT kept at 2.5 V as both older libraries leave it (`tools/board`
  keep_avtt: 0.2.450 would raise it to 3.0 V through /dev/gpiochip2, which this PYNQ 2.7 board lacks). Check after
  every switch: `mmlab.jobs:board_info` (soccfg against `configs/soccfg_snapshot_v2.json`, `differences` empty).
- Later (Dave: "later we should upgrade"): a board image with current PYNQ (3.x), so qick manages DAC_AVTT itself
  and the RF-board image can run as intended (3.0 V, and the RF board's own soc class if one is fitted), or a QICK
  box; the v1 image must then not run at 3.0 V (20 mA mode). Until then v2 programs run at 2.5 V.
- `cavity_out` (checked 2026-12-11, no firmware need): no transduction experiment reads it. `fock_decoder` reads only
  `readout` (measure_wrapper, active reset), and `process_tomo` runs the 1-mode Wigner, which reads only `readout`;
  channel_model, decoder, estimators and sequences build no program. In all of v1 only cavity_spectroscopy (ported:
  the one dynamic readout) and t1_ring_down (v1 cannot run) read `cavity_out`, and never at the same time as
  `readout`. So no experiment needs two simultaneous reads; the one v2 readout is enough.
- Who may run the v2 image when: today Brad's mornings (`mm-infra board fw v2`), the worker stops. labdev must not load
  firmware on this board until that is agreed.

## Plan

1. Foundation (done): wiring, base, mock, amplitude Rabi, tests.
2. Single-qubit tune-up (done, offline): single shot, resonator and qubit spectroscopy, T1, Ramsey, echo, error amplification,
   parity delay, f0g1 length Rabi and spectroscopy.
3. labdev (done, sim only): station, job entries, BF5 setup description with the peripherals (QICK box, two Yokogawa GS200, the
   SignalCore JPA pump, the fridge from the fleet monitor). Sim runs only until the board questions are settled.
4. The qsim/MBR family. Done offline: `qsim_base` (QsimProgram / QsimRProgram / QsimExperiment, v1 hook order kept),
   `play_parity_pulse`, the Floquet chevron, `floquet_train.FloquetProgram` (phases written at run time per pulse,
   `MMProgramV2.pulse_with_phase`; software and hardware cycle loops), `mbr_ramsey` (MBRRamseyProgram, MBRJobExperiment,
   `encoder_pads_us` from the compiled v2 programs), `mmlab/floquet_timing.py`. MBR job experiments (TimeTrace, OrthoColumn, StarkCal, storage swap
   phase cal, sideband Stark shift cal) and the v2 `mbr_campaign` planner; Fock population (plain, heralded, sequential,
   disorder ensemble), dark mode encoding / scramble, Floquet displacement Kerr. The heralded AGP measurements:
   HeraldedConfusionMatrixExperiment, the sequential confusion matrices (plain and heralded), the heralded sequential
   population and disorder-ensemble jobs, fock_population_2d, dark_mode_t1, and v2 entry points of the AGP assembly
   (`agp_ensemble`, `agp_sequential_ensemble`: v1's classes with `child_class` re-pointed to the v2 jobs);
   tests/labdev/test_port_agp.py runs the heralded sequential ensemble flow on the mock. Done offline (2026-12-11): 14 small
   `core_pulses` subclasses (sideband amp Rabi, Kerr, Floquet gain chevron, cavity T2, ...).
   Done offline (2026-12-11): 1-mode Wigner and process tomography (`qubit_cavity/single_mode_wigner_tomography`; the
   inline optimal-control path is stubbed), 1-qubit state tomography, dual-rail single shot, `mmlab/dual_rail_base.py`,
   and `dual_rail/`: parity phase, both sandboxes, T1, Ramsey, fidelity checks (tests/labdev/test_port_wigner_dualrail.py).
   Done offline (2026-12-11): cavity and sideband single-qubit experiments (pulse cavity probe readout, t1/t2 cavity
   and cavity mode, t2_cavity_mod, sideband general and sideband T1, length Rabi and length Rabi general, single shot
   with prepulse, displace pulse probe, displacement-enhanced sideband; tests/labdev/test_port_cavity.py). Skipped
   because v1 cannot run: amplitude_rabi_general, qubit_cavity/amplitude_rabi_f0g1. Done offline (2026-12-11):
   preloaded and optimal-control waveforms and long pulses in the base (above), and the port paths that waited for
   them: the gate-based prepulse of single shot with prepulse, the inline I/Q-table paths of 1-mode Wigner and 1-qubit
   state tomography, the cavity Ramsey replay of an opt_cont pulse (tests/labdev/test_mmlab_waveforms.py). Done offline
   (2026-12-11): the remaining single-qubit modules (tests/labdev/test_port_single_qubit_rest.py): the coupler T1,
   pulse probe, Ramsey/CPMG, length and amplitude Rabi; flux_sweep (power and current sweeps, the current through the
   station's coupler source; FluxSweepExperiment stubbed: QDAC voltage); RB (rb_BSgate, rb_BSgate_postselection[_storage],
   rb_ziqian); cavity spectroscopy, phase sweeps, parity_measurement_temp, active-reset single shot, fast reset test;
   the Stark Ramseys and f0g1 Stark spectroscopy (base long pulse), CPMG, displacement Ramsey, AC Stark, ND
   spectroscopy, DAC code toggle, single-shot gain sweep; amplitude Rabi ef / f0g1 general, RF flux modulation, DRAG
   calibration, cavity2qubit, prepulse spectroscopy, ToF calibration. Skipped: normalize (a helper), single_shot_old (old
   copy), t1/t2_fluxonium (unused), ramsey_ef and rf_flux_spectroscopy (superseded), and because v1 cannot run:
   rb_BSgate_check_target, rb_BSgate_ramsey, rbam, t1_ring_down, square_pulse. Each module's docstring lists its
   deviations; the new v1-clock flags: t1_coupler_v1_wait_clock, ramsey_v1_wait_clock (coupler Ramsey, CPMG),
   acstark_v1_offset_clock, f0g1_v1_length_clock, rf_v1_length_clock, c2q_v1_length_clock, drag_v1_delta.
   Done offline (2026-12-11): the remaining qubit_cavity modules and transduction (tests/labdev/test_port_cavity_rest.py):
   displacement amplitude calibration, ECD, ECD readout spectroscopy (segments that drive the qubit or cavity raise:
   v1 calls an undefined add_gauss_ecd_specific1), demolition readout, small-chi calibration, photon-resolved pulse
   probe, out-and-back, cat Wigner tomography (optpulse raises: v1 calls an undefined add_opt_pulse),
   transduction/fock_decoder. transduction/process_tomo has no program (it queues the ported 1-mode Wigner); the other
   transduction modules are analysis only. Several of these read config keys the BF5 config lacks (device.QM,
   pi_ge_middle, cycles_add_to_Q): v1 failed there; the ports raise naming the key, and read device.QM only where it
   is used. Skipped: qubit_cavity_opt (v1 cannot run: add_opt_pulse is undefined), ecd_backup and test_opt* (no
   notebook uses them). New v1-clock flags: disp_cal_v1_ratio_clock, ecd_v1_length_clock, small_chi_v1_sigma_clock,
   oab_v1_length_clock.
5. On the device, in a v2 slot, the measurements above.
   Done offline (2026-12-11): the remaining qsim programs (sideband scramble, cooling, coupler Rabi freq sweep, f-state
   hold, flux excursion debugging, cavity Ramsey flux excursion, sideband amplitude sweep, sideband Ramsey / chevron,
   multiparity, multiparity confusion matrix, qsim_base_wigner, diagnose_blob), v2 entry points of the MBR / AGP
   data-set modules (mbr_calibration_set, mbr_spectrum, mbr_orthogonality, mbr_ham_tomo, mbr_time_trace_set,
   mbr_disorder_ensemble, agp, agp_sequential, readout_calibration), the remaining qubit_cavity modules and the
   transduction Fock decoder, and the sequential sweep helpers (`mmlab/sequential.py`). Every experiment the notebooks
   use now has a v2 port or a stated reason for none. v1 clock bugs: docs/labdev/v1-clock-bugs.md.
