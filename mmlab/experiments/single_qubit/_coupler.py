"""Helpers shared by the coupler ports (t1_coupler, pulse_probe_coupler_spectroscopy, ramsey_coupler,
length_rabi_coupler, amplitude_rabi_coupler). The pulse-parameter lookup (`_resolve_pulse_params`,
`_validate_pulse_type`) is v1's own, imported from experiments/single_qubit/ramsey_coupler.py: pure Python.

readout_swap: v1's coupler-state-selective readout table, g0-e0 pi, e0-f0 pi, f0-g{man_no} pi, e0-f0 pi (multiphoton
gates), with the optional expt.f0g1_freq override of the f0-g{man_no} pi frequency (v1 writes it into
device.multiphoton['pi']['fn-gn+1'].frequency[0] while the table is built, then restores it).

v1_wait_us: v1 wrote coupler waits as us2cycles(t, gen_ch=manipulate) (cycles of the 399.36 MHz generator clock) and
waited that many 430.08 MHz tProc cycles (`sync`), so the played wait was round(t * 399.36) / 430.08 us, 7.1 % shorter
than labelled (the Ramsey bug of docs/labdev/port.md). With v1_clock it returns that played wait, else t.

finish: v1's `sync_all(us2cycles(0.05))` + `measure(wait=True, syncdelay=relax_delay)` at the end of every coupler body.
"""
from __future__ import annotations

from experiments.single_qubit.ramsey_coupler import _resolve_pulse_params, _validate_pulse_type  # noqa: F401
from mmlab import hw as HW
from mmlab.experiments.single_qubit._sweeps import v1_sync_us

INIT_SYNC_US = 200 / HW.V1_TPROC_MHZ     # v1 sync_all(200) / synci(200), v1 tProc cycles


def readout_swap(prog) -> list:
    cfg = prog.cfg
    man_no = int(cfg.expt.get("man_mode_no", 1))
    seq = [["multiphoton", "g0-e0", "pi", 0], ["multiphoton", "e0-f0", "pi", 0],
           ["multiphoton", f"f0-g{man_no}", "pi", 0], ["multiphoton", "e0-f0", "pi", 0]]
    override = cfg.expt.get("f0g1_freq", None)
    if override is None:
        return prog.get_prepulse_creator(seq).pulse.tolist()
    entry = cfg.device.multiphoton["pi"]["fn-gn+1"]
    saved = entry["frequency"][0]
    entry["frequency"][0] = float(override)
    try:
        return prog.get_prepulse_creator(seq).pulse.tolist()
    finally:
        entry["frequency"][0] = saved


def v1_wait_us(prog, t_us: float, ch: int, v1_clock: bool = True) -> float:
    if not v1_clock:
        return float(t_us)
    return prog.us2cycles(float(t_us), gen_ch=ch) / HW.V1_TPROC_MHZ


def finish(prog, q: int = 0):
    prog.delay_auto(v1_sync_us(0.05))
    prog._readout(q)
    prog.wait_auto()
    prog.delay_auto(float(prog.cfg.device.readout.relax_delay[q]))


def prepulse(prog, cfg):
    """v1: custom_pulse(cfg, cfg.expt.pre_sweep_pulse) when expt.prepulse; the table as given (no gate_based path)."""
    if cfg.expt.get("prepulse", False):
        prog.custom_pulse(cfg, cfg.expt.pre_sweep_pulse, prefix="pre_")
