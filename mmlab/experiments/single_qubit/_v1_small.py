"""Helpers for the small single-qubit ports (amplitude_rabi_ef, amplitude_rabi_f0g1_general, cavity2qubit,
dragpulse_calibration, pulse_probe_spectroscopy_prepulse, rf_flux_modulation_general, rfsoc_tof_calibration).

measure_v1: v1 `measure(pulse_ch, adcs, adc_trig_offset, wait=True, syncdelay=relax_delay)` after the caller's own sync
(no 10-cycle sync, unlike measure_wrapper).

v1_role_ch / play_v1_role_table: the old pre_sweep_pulse convention of v1 pulse_probe_spectroscopy_prepulse and
cavity2qubit, whose row 4 is a line code (1 flux_low, 2 qubit, 3 flux_high, 4 storage_in, 5 sideband, 6 manipulate_in),
not a generator index as in MM_base.custom_pulse.
"""
from __future__ import annotations

from mmlab import hw as HW

ROLE_CODES = {1: "flux_low", 2: "qubit", 3: "flux_high", 4: "storage_in", 5: "sideband", 6: "manipulate_in"}


def measure_v1(prog, q: int = 0):
    prog._readout(q)
    prog.wait_auto()
    prog.delay_auto(float(prog.cfg.device.readout.relax_delay[q]))


def v1_role_ch(prog, code, allowed=None) -> int:
    """Generator of a v1 line code. `allowed`: the codes the v1 program maps (others failed there)."""
    code = int(code)
    if code not in ROLE_CODES or (allowed is not None and code not in allowed):
        raise ValueError(f"pre_sweep_pulse line code {code}: v1 maps only {sorted(allowed or ROLE_CODES)} here")
    ch = prog._ch(prog.cfg.hw.soc.dacs[ROLE_CODES[code]].ch)
    if ch is None:
        prog._unmapped(ROLE_CODES[code])
    return int(ch)


def play_v1_role_table(prog, table, prefix="pre", allowed=None, shapes=True):
    """Play a v1 line-code table [[freq], [gain DAC], [length us], [phase deg], [code], [shape], [sigma us]]: each row
    at t='auto' on its line. shapes=True (pulse_probe_spectroscopy_prepulse): 'gaussian' (4 sigma), 'flat_top' (4-sigma
    ramps), else const; a sync after every row. shapes=False (cavity2qubit): const only, no sync."""
    for j in range(len(table[0])):
        ch = v1_role_ch(prog, table[4][j], allowed)
        freq, gain, length, phase = float(table[0][j]), table[1][j], float(table[2][j]), float(table[3][j])
        name = prog._name(f"{prefix}{ch}")
        shape = table[5][j] if shapes else "const"
        if shape == "gaussian":
            prog.add_pulse(ch=ch, name=name, style="arb", envelope=prog._gauss_env(ch, float(table[6][j]), 4),
                           freq=freq, phase=phase, gain=prog.g(gain, ch))
        elif shape == "flat_top":
            prog.add_pulse(ch=ch, name=name, style="flat_top", envelope=prog._gauss_env(ch, float(table[6][j]), 4),
                           freq=freq, phase=phase, gain=prog.g(gain, ch), length=length)
        else:
            prog.add_pulse(ch=ch, name=name, style="const", freq=freq, phase=phase, gain=prog.g(gain, ch),
                           length=length)
        prog.pulse(ch=ch, name=name, t="auto")
        if shapes:
            prog.delay_auto()


def v1_tproc_us(cycles) -> float:
    """A v1 tProc-cycle count (430.08 MHz) in us."""
    return float(cycles) / HW.V1_TPROC_MHZ
