Status: current (2026-12-11). Times that tProc v1 code on `main` converts with the wrong clock, found while porting to
tProc v2 (branch `labdev`, `mmlab/`). Nothing on `main` was changed.

# Waits and pulse lengths converted with the wrong clock (tProc v1 code on `main`)

## What happens

On the BF5 v1 image the tProc runs at 430.08 MHz and the generators at 399.36 MHz (gens 0-3) or 430.08 MHz (gens
4-5). `us2cycles(t, gen_ch=ch)` gives cycles of that generator's clock; `us2cycles(t)` gives tProc cycles. Several
experiments use one where the other is meant:

- **Waits too short (about 7.1%):** a wait converted with `gen_ch=` (399.36 MHz cycles) and then used in `sync()`, which
  counts tProc cycles (430.08 MHz). Played wait = round(t x 399.36) / 430.08 us, i.e. 0.929 t.
- **Pulses too long (about 7.7%):** a length converted in tProc cycles (430.08 MHz) and written to a generator's length
  register, which counts generator cycles (399.36 MHz). Played length = 1.077 x the labelled length. The same for a
  Gaussian sigma or a ramp.

## Where (v1 module on `main`; the v2 port's flag)

The ports play v1's timing by default, so results stay comparable; the flag set to `False` plays the labelled time.

| v1 module | What is off | Flag in the port |
|---|---|---|
| `single_qubit/t2_ramsey.py` (RamseyExperiment, used 5x in autocal) | wait 7.1% short | `ramsey_v1_wait_clock` |
| `single_qubit/t2_ramsey_cpmg.py` | wait 7.1% short | `ramsey_v1_wait_clock` |
| `single_qubit/ramsey_coupler.py` (Ramsey and CPMG) | wait 7.1% short | `ramsey_v1_wait_clock` |
| `single_qubit/t1_coupler.py` | wait 7.1% short | `t1_coupler_v1_wait_clock` |
| `single_qubit/parity_gain.py`, `parity_freq.py` (autocal) | `const_pulse` length 7.7% long | `const_v1_length_clock` |
| `single_qubit/rf_flux_spectroscopy_f0g1.py` (autocal) | flux pulse length 7.7% long | `flux_v1_length_clock` |
| `single_qubit/length_rabi_general.py` | plateau and ramp sigma 7.7% long | `v1_length_clock` |
| `single_qubit/amplitude_rabi_f0g1_general.py` | f0g1 length 7.7% long | `f0g1_v1_length_clock` |
| `single_qubit/rf_flux_modulation_general.py` | length 7.7% long | `rf_v1_length_clock` |
| `single_qubit/cavity2qubit.py` | length 7.7% long | `c2q_v1_length_clock` |
| `single_qubit/acstarkshift_spectroscopy.py` | probe offset on the wrong clock | `acstark_v1_offset_clock` |
| `qsim/man_f0g1_ramsey.py`, `qsim/flux_excursion_transition_debugging.py` | const excursion 7.7% long | `kerr_v1_length_clock` |
| `qsim/flux_amplitude_calibration.py` (and `Qsimf0g1Sepctroscopy`) | both flux pulses 7.7% long | `flux_v1_length_clock` |
| `qubit_cavity/displacement_enhanced_sideband.py` | plateau and ramp 7.7% long | `v1_length_clock` |
| `qubit_cavity/ecd.py`, `ecd_read_spec.py` | segment widths, f0g1 ramp 7.7% long | `ecd_v1_length_clock` |
| `qubit_cavity/small_chi_calibration.py` | displacement sigma 7.7% long | `small_chi_v1_sigma_clock` |
| `qubit_cavity/out_and_back.py` | flat-top length and ramp 7.7% long | `oab_v1_length_clock` |
| `qubit_cavity/displace_amplitude_calibration.py` | gain ratio computed with a length 7.1% shorter than played | `disp_cal_v1_ratio_clock` |

Not a clock but similar: `single_qubit/dragpulse_calibration.py` passes a frequency-register value as the DRAG
`delta`, so (if qick 0.2.291 reads it in MHz, as assumed) the pulse is effectively a plain Gaussian (`drag_v1_delta`).

## What it does to results

- **Ramsey (and coupler Ramsey, CPMG):** the phase advance uses the labelled step while the wait is 7.1% shorter, so
  the fitted detuning comes out x0.93 and T2 about 7.7% too long. Zero detuning is unaffected, so frequency
  calibration still converges.
- **T1 coupler:** the fitted T1 is about 7.7% too long.
- **Pulse lengths:** a calibrated pi length, swap length or displacement is the *played* one (1.077 x the number
  in the config). Calibrations stay self-consistent as long as the same code plays them; a number copied between an
  affected and an unaffected experiment is off by 7.7%.

## Fixing on `main`

For a wait: drop `gen_ch=` where the result goes to `sync()`/`synci()`. For a length: convert with
`gen_ch=<the generator>` where the result goes to a pulse register. Then re-check the calibrations those experiments
produce. Once `main` is fixed, the v2 flags' defaults flip to `False`.
