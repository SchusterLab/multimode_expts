Status: current (2026-12-17). The native configuration keys of BF5 and their map to the v1 cfg. Code: `mmlab/core/keys.py` (schema), `mmlab/core/device.py` (typed device), `mmlab/legacy.py` (v1 map), `mmlab/migrate.py` (migration job). Plan: `docs/labdev/rebuild.md` decisions 2 and 3.

# Native configuration keys

## What changes

The v1 line keeps the calibration in four files: the hardware YAML, the multiphoton YAML and two CSV tables (M1-storage swaps, Floquet swaps). The port stored them in labdev as they were: 363 values under target `""` (`mm.hardware.*`, one value per YAML leaf, most of them one-element lists; `mm.multiphoton.*`; each CSV as one text value).

A native configuration holds one key per physical value, on the target it belongs to:

| target | what | example keys |
|---|---|---|
| `q` | the transmon and its readout | `qubit.f_ge`, `qubit.pi_gain`, `readout.freq`, `readout.trig_offset` |
| `M1`, `M2` | manipulate modes | `freq`, `kerr`, `gain_to_alpha`, `ladder.f0-g1.pi.freq` |
| `S1`..`S7` | storage modes | `idling_freq`, `idling_phase.S4` |
| `M1-S1`, ... | a row of a v1 swap table | `swap.freq`, `swap.gain`, `floquet.phase_from.M1-S2` |
| `M1+M2` | the v1 `multiphoton_joint` tables | `joint.ge.pi.freq.0,1` |
| `""` | the whole setup | `coupler.current`, `manipulate.ramp_sigma`, `mmlab.schema` |

So `labdev config log bf5 flux-0.40mA` shows the history of one value (`M1-S4 swap.freq`), not of a whole CSV text, and `labdev config set bf5 BRANCH q qubit.pi_gain 0.21` changes one value.

Rules:

- One key per physical value. Scalars, not one-element lists.
- Units: MHz, us, degrees. Gains are the fraction of full scale that tProc v2 takes (-1..1). The v1 DAC number divided by 32766 is that fraction exactly at the register (`mmlab/hw.py`), so the conversion is a rescale, not a physical model. A v1 DAC number is not the same drive on the v2 image (1.34x on the qubit line, `docs/labdev/device_model.md`): the gains in a configuration are the ones calibrated on v2.
- Spelling: qubit-measurement's qmeas names where the meaning is the same (`qubit.f_ge`, `qubit.f_ef`, `qubit.T1`, `qubit.pi_gain`, `qubit.pi_sigma`, `readout.freq`, `readout.gain`, `readout.length`, `readout.trig_offset`, `readout.threshold`). Our own names for the rest. qmeas's `qubit.pi_length` is a constant pulse at `qubit.pi_length_gain`, a different pulse: it is not used, so a qmeas experiment that needs it stops with "not calibrated" instead of playing the wrong pulse.
- Experiment defaults (reps, spans) are not keys.
- A configuration with native keys has `"":mmlab.schema = mmlab-native-1`. The old `mm.*` values in it are null.

## Reading values in code

```python
from mmlab.core.device import Device
dev = Device.from_ctx(ctx)            # or Device.from_values(values, wiring)
p = dev.q.ge.pi()                     # Pulse(line="qubit", freq=f_ge, gain=pi_gain, gauss sigma, 4 sigma long)
p.reads                               # ("q:qubit.f_ge", "q:qubit.pi_gain", "q:qubit.pi_sigma", "q:qubit.pi_shape")
dev.q.ge.hpi(phase=90); dev.q.ef.pi(gain=Sweep(0, 0.5, 51))
dev.q.readout.pulse(); dev.q.readout.threshold
dev.q.active_reset                    # readout, threshold, pi_ge, pi_ef, settle/margin/wait (us)
dev.get("M1-S4", "swap.freq")         # any other target, validated
dev.M1.ladder("e1-f1").pi()           # an M1 photon-ladder rung (qubit line); dev.M1.sideband(0).pi() (sideband line)
dev.M1.displace(0.5, phase=90)        # alpha -> gain = alpha / M1:gain_to_alpha
dev.prep_fock("M1", 2); dev.parity("M1", second_phase=180)    # composites: Timelines
dev.qubit_freq("ge", n=2); dev.M1.freq_at(2)                   # the chi and Kerr frames as data
```

The M1 keys (phase 2, 2026-12-17): the ladder, chi, Kerr, parity timing and displacement keys are native (MHz, us, gain fractions; `gain_to_alpha` is |alpha| per unit gain). The key shape did not change in phase 2, so no branch needed a new migration. Two meanings are now fixed by the device model: `M1:revival_time` is the wait from the end of the first qubit pi/2 to the start of the second (the v1 ParityDelay and ParityFreq programs added 30 ns of table gaps around it; v1 play_parity_pulse did not), and a ladder frequency of 0 means "not calibrated" (`NotCalibrated`). The f0-g1 pulse is still stored twice: `M1:ladder.f0-g1.pi.*` (read by `dev.M1.sideband(0)`) and the M1 row of the v1 swap table, `M1:swap.*` (read by the ports' `man` gate). The two differ on old config sets, so merging them would break the exact round trip; the M1 row goes when the storage phase replaces the `man` gate.

`Device.from_values` checks every value against the schema (a bad value is an error; an unknown key is listed in `dev.unknown`, or refused with `strict=True`). A factory records the keys it read; an overridden field is not read and not recorded. `line` is a wiring role (`mm_hw`: qubit, readout, sideband, manipulate_in, storage_in, flux_low, flux_high), never a generator number.

The storage keys (phase 3, 2026-12-18). The pair targets `M1-S<k>` hold the swap (`swap.freq`, `swap.gain`, `swap.pi`, `swap.hpi`; `swap.ramp_sigma` is new and optional: not set, the swap ramps use `"":storage.ramp_sigma` as v1 did for every row) and the Floquet pulse (`floquet.*`, with the phase matrix `floquet.phase_from.<row>`). The storage targets `S<k>` hold `idling_freq`, `idling_phase.S<j>` and the new optional `freq`. The swap-table polynomials were v1 pass-through in DAC units; they are now native, in the gain fraction, under new names (`swap.rate_poly_<g|e>`, `swap.freq_poly_<g|e>`, `swap.poly_range_<g|e>`). A branch that was made native before this change holds the old names: `mmlab.migrate:storage_keys` moves them (run it only on a `rebuild-storage-*` branch). `Device.from_values` lists the old names in `dev.unknown` until then; only a v1 QEC notebook reads them. How the device model uses the storage keys: `docs/labdev/sequencer.md`, "Storage".

## The ports: `mmlab/legacy.py`

The ports still take the v1 cfg. `LabdevStation.from_ctx` sees `mmlab.schema` and builds that cfg with `legacy.to_v1(values, mm_hw)`: the same tree `mmlab/config.py` builds from `mm.*`, with the two swap datasets held in memory (no CSV file). After a port or an autocal step, `LabdevStation.calibration_writes` compares the calibration before and after (`legacy.native`) and writes the native keys that changed. On a configuration in the v1 form both work as before.

The map, v1 to native (all of it is in `mmlab/legacy.py`, as tables):

| v1 | native |
|---|---|
| `device.qubit.f_ge` etc. `[x]` | `q:qubit.f_ge` `x` |
| `device.qubit.pulses.<p>.{gain, sigma, length, type, frequency}` | `q:qubit.<p'>_{gain, sigma, flat, shape, freq}`; `<p'>` is pi, hpi, pi_ef, hpi_ef, pi_broadband, slow_pi, very_slow_pi, very_slow_hpi for pi_ge, hpi_ge, pi_ef, hpi_ef, pi_ge_broadband, slow_pi_ge, very_slow_pi_ge, very_slow_hpi_ge |
| `device.readout.{frequency, gain, phase, readout_length, trig_offset, threshold, Ig, Ie, relax_delay}` | `q:readout.{freq, gain, phase, length, trig_offset, threshold, Ig, Ie, relax_delay}`; trig_offset in us = v1 cycles / 430.08 |
| `device.readout.confusion_matrix_{without_reset, with_reset, with_active_reset}` | `q:readout.confusion.{plain, reset, active_reset}` |
| `device.active_reset.*` | `q:active_reset.*` (v1 pass-through; read by nothing) |
| `device.manipulate.<f>[i]` | `M<i+1>:<f>` (`f_ge` is `freq`; `gain_to_alpha` x 32766) |
| `device.manipulate.ramp_sigma`, `device.storage.ramp_sigma` | `"":manipulate.ramp_sigma`, `"":storage.ramp_sigma` |
| `device.storage.idling_freq[i]`, `idling_phase[i][j]` | `S<i+1>:idling_freq`, `S<i+1>:idling_phase.S<j+1>` |
| `device.multiphoton.<pi, hpi>.<gn-en, en-fn, fn-gn+1>.<field>[n]` | `M1:ladder.<g<n>-e<n>, e<n>-f<n>, f<n>-g<n+1>>.<pi, hpi>.<field'>` (frequency is freq, type is shape) |
| `device.multiphoton_joint.<w>.pi.<field>.<n1,n2>` | `M1+M2:joint.<w>.pi.<field'>.<n1,n2>` |
| `device.optimal_control.<family>.<name>.{filename, frequency, gain, phase}` | `"":optimal_control.<family>.<name>.{file, freq, gain, phase}` (gain list as fractions) |
| `hw.yoko_coupler.current` | `"":coupler.current` (A) |
| `aliases.soc`, `data_management.*`, `device.multiphoton_config.file` | `"":v1.*` (v1 pass-through) |
| `hw.soc.*` | not a value: the wiring is the setup's `mm_hw` |
| swap table row `R`, column `freq (MHz)`, `precision (MHz)`, `pi (mus)`, `h_pi (mus)`, `gain (DAC units)`, `dr_ac_stark_rate` | `R:swap.{freq, precision, pi, hpi, gain, dr_ac_stark_rate}` |
| swap table `bs_rate_coeffs_<s>`, `freq_coeffs_<s>`, `gain_range_<s>` (JSON; s = g, e) | `R:swap.rate_poly_<s>`, `R:swap.freq_poly_<s>` (polynomials in the gain fraction: coefficient of power p x 32766**p), `R:swap.poly_range_<s>` (fractions) |
| swap table `joint_parity` `[freq, gain, length, wait]` | `R:joint_parity.{freq, gain, length, wait}` |
| swap table `dr_jp_phase` `{pair: deg}` | `R:swap.dr_jp_phase.<pair>` |
| Floquet table row `R`: `pi_frac`, `freq (MHz)`, `gain (DAC units)`, `len (mus)`, `ramp_sigma (mus)`, `phase_from_<R2> (deg)`, `gauss_n_sigma`, `waveform`, `gauss_sigma (mus)` | `R:floquet.{pi_frac, freq, gain, length, ramp_sigma, phase_from.<R2>, gauss_n_sigma, waveform, gauss_sigma}` |

Not carried over: `mm.multiphoton.*` (the multiphoton YAML: `MMProgramV2.multiphoton_cfg` and `LabdevStation.multimode_cfg` were set from it and read by nothing; both are removed, and nothing on the labdev line reads the YAML), the tables' `last_update` column (labdev's value history replaces it; read by nothing), empty cells.

Exactness. `tests/test_legacy.py` checks `to_v1(native(x)) == x` for every leaf and every table cell, on both pinned config sets and on the three bias branches (`flux-0.15mA`, `flux-0.40mA`, `flux-0.45mA`, stored in `tests/data/labdev_config`), and that each v1 value lands on exactly one key and comes back from it. Gains and trigger offsets go back by the exact inverse: a v1 integer comes back as that integer; a non-integer comes back as the float with the same native value (the original, except for float pairs that the division cannot tell apart, which the register cannot tell apart either).

## Moving a branch to native keys

```
labdev config branch bf5 rebuild-native-0.40mA rebuild-0.40mA
labdev submit bf5 mmlab.migrate:native --config rebuild-native-0.40mA --wait      # dry_run=true to look first
```

The job converts, checks that the ports would get exactly the same cfg (it refuses otherwise), writes the native keys, sets every `mm.*` value to null (labdev has no delete; a port on an old commit then fails loudly instead of reading stale values) and saves one run that lists what it did. It touches no instrument. `uv run python -m mmlab.migrate FILE.json` does the same check offline on a stored document.

## Adding a key

1. Add a `K(...)` line to the right list in `mmlab/core/keys.py` (unit, type, range, a short doc; `qmeas=True` if qmeas uses the same name for the same thing).
2. If the key replaces a v1 value, add its row to the tables in `mmlab/legacy.py` (`SIMPLE`, `BY_MODE`, ...) so both directions know it; `tests/test_legacy.py` then checks it on real data. A key with no v1 value (as `active_reset.settle`) goes in `_NATIVE_ONLY` there.
3. If code reads it through `Device`, add it to the factory and to its test in `tests/test_core_device.py`.
4. Regenerate the tables below: `uv run python -c "from mmlab.core import keys; print(keys.markdown_tables())"` (a test fails while they differ).

## The schema

### `q` (the qubit and its readout)

| key | unit | type | notes |
|---|---|---|---|
| `qubit.f_ge` | MHz | number | g-e transition frequency; qmeas name |
| `qubit.f_ef` | MHz | number | e-f transition frequency; qmeas name |
| `qubit.T1` | us | number | g-e energy relaxation time; range [0.0, ]; qmeas name |
| `qubit.T1_ef` | us | number | e-f energy relaxation time; range [0.0, ] |
| `qubit.T2r` | us | number | g-e Ramsey dephasing time T2*; range [0.0, ]; qmeas name |
| `qubit.T2e` | us | number | g-e Hahn echo time T2E; range [0.0, ]; qmeas name |
| `qubit.ramp_sigma` | us | number | v1 device.qubit.ramp_sigma (read only by deprecated v1 experiments); range [0.0, ] |
| `qubit.ramp_sigma_num` | 1 | number | v1 device.qubit.ramp_sigma_num (ramp length in sigmas; deprecated v1 experiments) |
| `qubit.pi_gain` | fs | number | g-e pi pulse: gain; range [-1.0, 1.0]; qmeas name |
| `qubit.pi_sigma` | us | number | g-e pi pulse: Gaussian sigma (gauss: the pulse is 4 sigma long; flat_top: the ramp sigma); range [0.0, ]; qmeas name |
| `qubit.pi_flat` | us | number | g-e pi pulse: flat part of a flat_top pulse (v1 `length`; 0 for gauss); range [0.0, ] |
| `qubit.pi_shape` | - | str | g-e pi pulse: envelope; one of gauss, flat_top, const |
| `qubit.hpi_gain` | fs | number | g-e pi/2 pulse: gain; range [-1.0, 1.0] |
| `qubit.hpi_sigma` | us | number | g-e pi/2 pulse: Gaussian sigma (gauss: the pulse is 4 sigma long; flat_top: the ramp sigma); range [0.0, ] |
| `qubit.hpi_flat` | us | number | g-e pi/2 pulse: flat part of a flat_top pulse (v1 `length`; 0 for gauss); range [0.0, ] |
| `qubit.hpi_shape` | - | str | g-e pi/2 pulse: envelope; one of gauss, flat_top, const |
| `qubit.pi_ef_gain` | fs | number | e-f pi pulse: gain; range [-1.0, 1.0] |
| `qubit.pi_ef_sigma` | us | number | e-f pi pulse: Gaussian sigma (gauss: the pulse is 4 sigma long; flat_top: the ramp sigma); range [0.0, ] |
| `qubit.pi_ef_flat` | us | number | e-f pi pulse: flat part of a flat_top pulse (v1 `length`; 0 for gauss); range [0.0, ] |
| `qubit.pi_ef_shape` | - | str | e-f pi pulse: envelope; one of gauss, flat_top, const |
| `qubit.hpi_ef_gain` | fs | number | e-f pi/2 pulse: gain; range [-1.0, 1.0] |
| `qubit.hpi_ef_sigma` | us | number | e-f pi/2 pulse: Gaussian sigma (gauss: the pulse is 4 sigma long; flat_top: the ramp sigma); range [0.0, ] |
| `qubit.hpi_ef_flat` | us | number | e-f pi/2 pulse: flat part of a flat_top pulse (v1 `length`; 0 for gauss); range [0.0, ] |
| `qubit.hpi_ef_shape` | - | str | e-f pi/2 pulse: envelope; one of gauss, flat_top, const |
| `qubit.pi_broadband_gain` | fs | number | short (broadband) g-e pi pulse: gain; range [-1.0, 1.0] |
| `qubit.pi_broadband_sigma` | us | number | short (broadband) g-e pi pulse: Gaussian sigma (gauss: the pulse is 4 sigma long; flat_top: the ramp sigma); range [0.0, ] |
| `qubit.pi_broadband_flat` | us | number | short (broadband) g-e pi pulse: flat part of a flat_top pulse (v1 `length`; 0 for gauss); range [0.0, ] |
| `qubit.pi_broadband_shape` | - | str | short (broadband) g-e pi pulse: envelope; one of gauss, flat_top, const |
| `qubit.pi_broadband_freq` | MHz | number | short (broadband) g-e pi pulse: frequency (its own, not f_ge) |
| `qubit.slow_pi_gain` | fs | number | slow g-e pi pulse: gain; range [-1.0, 1.0] |
| `qubit.slow_pi_sigma` | us | number | slow g-e pi pulse: Gaussian sigma (gauss: the pulse is 4 sigma long; flat_top: the ramp sigma); range [0.0, ] |
| `qubit.slow_pi_flat` | us | number | slow g-e pi pulse: flat part of a flat_top pulse (v1 `length`; 0 for gauss); range [0.0, ] |
| `qubit.slow_pi_shape` | - | str | slow g-e pi pulse: envelope; one of gauss, flat_top, const |
| `qubit.very_slow_pi_gain` | fs | number | very slow g-e pi pulse: gain; range [-1.0, 1.0] |
| `qubit.very_slow_pi_sigma` | us | number | very slow g-e pi pulse: Gaussian sigma (gauss: the pulse is 4 sigma long; flat_top: the ramp sigma); range [0.0, ] |
| `qubit.very_slow_pi_flat` | us | number | very slow g-e pi pulse: flat part of a flat_top pulse (v1 `length`; 0 for gauss); range [0.0, ] |
| `qubit.very_slow_pi_shape` | - | str | very slow g-e pi pulse: envelope; one of gauss, flat_top, const |
| `qubit.very_slow_hpi_gain` | fs | number | very slow g-e pi/2 pulse: gain; range [-1.0, 1.0] |
| `qubit.very_slow_hpi_sigma` | us | number | very slow g-e pi/2 pulse: Gaussian sigma (gauss: the pulse is 4 sigma long; flat_top: the ramp sigma); range [0.0, ] |
| `qubit.very_slow_hpi_flat` | us | number | very slow g-e pi/2 pulse: flat part of a flat_top pulse (v1 `length`; 0 for gauss); range [0.0, ] |
| `qubit.very_slow_hpi_shape` | - | str | very slow g-e pi/2 pulse: envelope; one of gauss, flat_top, const |
| `readout.freq` | MHz | number | readout tone at the board (the generator frequency; on BF5 the LO makes RF = 8800 - freq); qmeas name |
| `readout.gain` | fs | number | readout tone gain; range [-1.0, 1.0]; qmeas name |
| `readout.phase` | deg | number | phase of the readout tone (v1 readout.phase; rotates the IQ plane in hardware) |
| `readout.length` | us | number | readout window and tone length; range [0.0, ]; qmeas name |
| `readout.trig_offset` | us | number | ADC trigger offset after the tone starts (v1: tProc v1 cycles / 430.08); range [0.0, ]; qmeas name |
| `readout.threshold` | ADU | number | single-shot threshold on I (per sample, after the readout phase); qmeas name |
| `readout.threshold_list` | v1 | list | v1 readout.threshold_list (per readout, per lane); **v1 pass-through** |
| `readout.Ig` | ADU | number | mean I of g (single shot) |
| `readout.Ie` | ADU | number | mean I of e (single shot) |
| `readout.relax_delay` | us | number | wait between shots; range [0.0, ] |
| `readout.confusion.plain` | 1 | list | confusion matrix [P(g|g), P(e|g), P(g|e), P(e|e)], no reset |
| `readout.confusion.reset` | 1 | list | confusion matrix with reset |
| `readout.confusion.active_reset` | 1 | list | confusion matrix with active reset |
| `readout.confusion.sequential` | 1 | list | confusion matrices of the sequential multiparity readout, C[prepared n][measured n][read step] (n mod 4; acceptance node readout_calibration, mmlab/calib/acceptance.py) |
| `readout.confusion.sequential_modes` | 1 | list | the read modes of readout.confusion.sequential in step order (0: M1, k: S<k>) |
| `readout.man1_drive_list` | v1 | list | v1 readout.man1_drive_list; **v1 pass-through** |
| `readout.man2_drive_list` | v1 | list | v1 readout.man2_drive_list; **v1 pass-through** |
| `active_reset.settle` | us | number | wait from the end of a readout to the feedback decision (MMProgramV2 FEEDBACK_SETTLE_US); range [0.0, ]; default 0.2 |
| `active_reset.margin` | us | number | extra wait after the settle time (FEEDBACK_MARGIN_US); range [0.0, ]; default 0.0 |
| `active_reset.wait` | us | number | wait after each conditional pulse (FEEDBACK_WAIT_FIN_US); range [0.0, ]; default 2.0 |
| `active_reset.qubit_ge` | v1 | list | v1 device.active_reset.qubit_ge (read by nothing); **v1 pass-through** |
| `active_reset.qubit_ef` | v1 | list | v1 device.active_reset.qubit_ef (read by nothing); **v1 pass-through** |
| `active_reset.M_lossy` | v1 | list | v1 device.active_reset.M_lossy (read by nothing); **v1 pass-through** |
| `active_reset.relax_delay` | us | number | v1 device.active_reset.relax_delay (read by nothing); range [0.0, ]; **v1 pass-through** |

### `M1`, `M2` (manipulate modes)

| key | unit | type | notes |
|---|---|---|---|
| `freq` | MHz | number | mode frequency, empty mode, qubit in g (v1 device.manipulate.f_ge); the displacement drive |
| `chi_ge` | MHz | number | shift of the qubit g-e frequency per photon in this mode (g<n>-e<n> = g0-e0 + n chi_ge) |
| `chi_ef` | MHz | number | shift of the qubit e-f frequency per photon in this mode |
| `kerr` | MHz | number | self-Kerr: shift of the mode's n -> n+1 frequency per photon (f_n = freq + n kerr) |
| `alpha_scale` | 1 | number | parity contrast: vacuum parity at zero displacement (fit of the gain-to-alpha scan; Wigner parity is divided by it) |
| `displace_sigma` | us | number | displacement pulse: Gaussian sigma (4 sigma long); range [0.0, ] |
| `freq_to_alpha` | v1 | number | v1 device.manipulate.freq_to_alpha (read only by the out_and_back port); **v1 pass-through** |
| `gain_to_alpha` | alpha/fs | number | displacement |alpha| per unit gain of the displace_sigma Gaussian at freq (v1 per DAC unit x 32766); range [0.0, ] |
| `revival_stark_shift` | MHz | number | qubit Stark shift during the fast parity wait (phase of its second pi/2) |
| `revival_time` | us | number | parity wait: from the end of the first qubit pi/2 to the start of the second (q:qubit.hpi_*, played at q:qubit.f_ge); v1 ParityDelay/ParityFreq values are 30 ns shorter; it holds only with f_ge on the qubit (a pulse detuned by d moves the one-photon fringe from |chi| to |chi| + d); range [0.0, ] |
| `revival_time_fast` | us | number | fast parity wait (pi/2 pulses: M1 ladder g0-e0 hpi); range [0.0, ] |
| `ladder.<transition>.<pi|hpi>.freq` | MHz | number | M1 photon ladder: drive frequency of the pulse (transition g<n>-e<n>, e<n>-f<n> on the qubit line, f<n>-g<n+1> on the sideband line; v1 device.multiphoton); 0: not calibrated; range [0.0, ] |
| `ladder.<transition>.<pi|hpi>.gain` | fs | number | M1 photon ladder: gain; range [-1.0, 1.0] |
| `ladder.<transition>.<pi|hpi>.length` | us | number | M1 photon ladder: flat part of a flat_top (0 for gauss: the pulse is 4 sigma long); range [0.0, ] |
| `ladder.<transition>.<pi|hpi>.sigma` | us | number | M1 photon ladder: Gaussian sigma (flat_top: the ramp sigma); range [0.0, ] |
| `ladder.<transition>.<pi|hpi>.shape` | - | str | M1 photon ladder: envelope; one of gauss, flat_top, const |
| `swap.*`, `joint_parity.*`, `floquet.*` | | | the keys of a swap-dataset row (below) |

### `S1`..`S7` (storage modes)

| key | unit | type | notes |
|---|---|---|---|
| `freq` | MHz | number | storage mode frequency (no v1 value; the swap M1-S<k> is at |freq - M1:freq|) |
| `idling_freq` | MHz | number | frame rate of this storage while it idles (v1 device.storage.idling_freq): its phase advances by 360 x idling_freq x t |
| `idling_phase.<mode>` | deg | number | phase this storage takes from one swap on M1-<mode> (v1 device.storage.idling_phase[this][<mode>]; the diagonal: from its own swap) |

### `M1+M2` (joint M1/M2 tables)

| key | unit | type | notes |
|---|---|---|---|
| `joint.<what>.pi.freq.<n1,n2>` | MHz | number | v1 device.multiphoton_joint.<what>.pi.frequency['n1,n2'] |
| `joint.<what>.pi.gain.<n1,n2>` | fs | number | v1 multiphoton_joint gain; range [-1.0, 1.0] |
| `joint.<what>.pi.length.<n1,n2>` | us | number | v1 multiphoton_joint length; range [0.0, ] |
| `joint.<what>.pi.sigma.<n1,n2>` | us | number | v1 multiphoton_joint sigma; range [0.0, ] |
| `joint.<what>.pi.shape.<n1,n2>` | - | str | v1 multiphoton_joint envelope; one of gauss, flat_top, const |

### swap-dataset rows (`M1-S1`.., `M2-S1`.., `M1-D2`, `M1-C`, ...; the rows `M1`, `M2` are on the mode targets)

| key | unit | type | notes |
|---|---|---|---|
| `swap.freq` | MHz | number | swap (sideband) frequency; v1 swap dataset `freq (MHz)` |
| `swap.precision` | MHz | number | v1 swap dataset `precision (MHz)` |
| `swap.pi` | us | number | full-swap length (the flat part of the flat_top; v1 rows use -1 for not set); v1 `pi (mus)` |
| `swap.hpi` | us | number | half-swap length (flat part); v1 `h_pi (mus)` |
| `swap.gain` | fs | number | swap gain; v1 `gain (DAC units)`; range [-1.0, 1.0] |
| `swap.ramp_sigma` | us | number | ramp sigma of the swap's flat_top; not set: "":storage.ramp_sigma (what v1 used for every row; no v1 column); range [0.0, ] |
| `swap.line_freq` | MHz | number | the weak-drive line of this swap (storage spectroscopy node, mmlab/calib/storage.py): with swap.line_gain one point of the shift model f(g) = f0 + a g^2 that seeds the swap at another gain and the Floquet frequency (no v1 column) |
| `swap.line_gain` | fs | number | the drive gain of swap.line_freq (no v1 column); range [-1.0, 1.0] |
| `swap.rate_poly_g` | MHz | list | beam-splitter rate vs gain, qubit in g: polynomial in the gain fraction (np.polyval order: highest power first); the v1 column held it in DAC units, coefficient of power p x 32766**p here (v1 `bs_rate_coeffs_g`) |
| `swap.rate_poly_e` | MHz | list | the same, qubit in e (v1 `bs_rate_coeffs_e`) |
| `swap.freq_poly_g` | MHz | list | swap frequency vs gain, qubit in g: polynomial in the gain fraction (np.polyval order: highest power first); the v1 column held it in DAC units, coefficient of power p x 32766**p here (v1 `freq_coeffs_g`) |
| `swap.freq_poly_e` | MHz | list | the same, qubit in e (v1 `freq_coeffs_e`) |
| `swap.poly_range_g` | fs | list | [min, max] gain (fraction) over which the polynomials were fitted, qubit in g (v1 `gain_range_g`, DAC units / 32766) |
| `swap.poly_range_e` | fs | list | the same, qubit in e (v1 `gain_range_e`) |
| `swap.dr_ac_stark_rate` | MHz | number | dual-rail pair idle rotation rate |
| `swap.dr_jp_phase.<pair>` | deg | number | dual-rail phase this pair takes when a joint parity is measured on <pair> |
| `joint_parity.freq` | MHz | number | joint parity pulse: beam-splitter frequency |
| `joint_parity.gain` | fs | number | joint parity pulse: gain; range [-1.0, 1.0] |
| `joint_parity.length` | us | number | joint parity pulse: length (2 x the swap pi); range [0.0, ] |
| `joint_parity.wait` | us | number | joint parity pulse: wait after the pulse; range [0.0, ] |
| `floquet.pi_frac` | 1 | number | Floquet: number of Floquet pulses per full swap (the calibrated pulse is a pi/pi_frac swap); range [1.0, ] |
| `floquet.freq` | MHz | number | Floquet pulse frequency |
| `floquet.gain` | fs | number | Floquet pulse gain; range [-1.0, 1.0] |
| `floquet.length` | us | number | Floquet pulse length (flat part); v1 `len (mus)`; range [0.0, ] |
| `floquet.ramp_sigma` | us | number | Floquet pulse ramp sigma (preload_flattop rows; v1 flat_top rows used "":manipulate.ramp_sigma); range [0.0, ] |
| `floquet.phase_from.<row>` | deg | number | phase this mode takes from a Floquet pulse on <row> (the phase matrix; the device model applies it as frame coupling) |
| `floquet.gauss_n_sigma` | 1 | number | Floquet gauss waveform: length in sigmas |
| `floquet.waveform` | - | str | Floquet waveform kind (v1 `waveform`); one of flat_top, preload_flattop, gauss, gaussian, arb |
| `floquet.gauss_sigma` | us | number | Floquet gauss waveform: sigma (-1: not used) |

### `""` (the whole setup)

| key | unit | type | notes |
|---|---|---|---|
| `mmlab.schema` | - | str | 'mmlab-native-1' in a configuration that holds native keys; one of mmlab-native-1 |
| `coupler.current` | A | number | coupler flux bias (Yokogawa current); the operating point of the branch; range [-0.005, 0.005] |
| `manipulate.ramp_sigma` | us | number | ramp sigma of flat_top pulses on the flux lines (v1 device.manipulate.ramp_sigma); range [0.0, ] |
| `storage.ramp_sigma` | us | number | ramp sigma of the joint-parity flux pulse (v1 device.storage.ramp_sigma); range [0.0, ] |
| `optimal_control.<family>.<name>.file` | - | str | optimal-control waveform file (.npz) |
| `optimal_control.<family>.<name>.freq` | v1 | list | [qubit, manipulate] frequencies, MHz; **v1 pass-through** |
| `optimal_control.<family>.<name>.gain` | v1 | list | [qubit, manipulate] gains, fraction of full scale; **v1 pass-through** |
| `optimal_control.<family>.<name>.phase` | v1 | list | [qubit, manipulate] phases, deg; **v1 pass-through** |
| `v1.aliases.soc` | - | str | v1 aliases.soc: the name the v1 code gives the QICK box; **v1 pass-through** |
| `v1.data_management.<what>` | - | str | v1 data_management.*; **v1 pass-through** |
| `v1.multiphoton_config.file` | - | str | v1 device.multiphoton_config.file; **v1 pass-through** |
