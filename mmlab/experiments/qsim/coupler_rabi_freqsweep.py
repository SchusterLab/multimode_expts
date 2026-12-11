"""Coupler-drive Rabi chevrons with a hardware frequency sweep, on tProc v2. v1: experiments/qsim/coupler_rabi_freqsweep.py
(the module docstring there has the physics; display and save_data are inherited).

CouplerRabiFreqsweepProgram: a flat_top on the manipulate line (gain `gain` DAC, plateau `flat_length` us, ramps a
6-sigma Gaussian of `ramp_sigma` us, phase 0), its frequency the hardware loop "freq":
QickSweep1D("freq", freq_start, freq_stop) over freq_expts points (v1: an NDAverager sweep of the frequency register);
then a sync, the ge -> ef -> f0g1 (M1) pi chain through custom_pulse (prefix 'post_'), 50 ns, measure_wrapper. The
pulse is played only when flat_length or ramp_sigma is at least one generator cycle (v1).
AmplitudeRabiCouplerFreqsweepExperiment / LengthRabiCouplerFreqsweepExperiment: v1's Python loop over the outer axis
(gain, or plateau length: start + step * k), one program per point; data as v1: xpts the frequencies (freq_expts,),
ypts the outer axis, avgi/avgq/amps/phases (outer, freq).

Deviations from v1 (and v1 behaviour kept although it looks wrong)
-----------------------------------------------------------------
* Frequency sweep: v1 stepped the frequency register by its own rounded step; qick 0.2.450 steps the swept value by
  (stop - start) / (n - 1) in its frequency units. They agree to a frequency LSB per point times the point index.
  xpts are np.linspace(freq_start, freq_stop, freq_expts) (v1's sweep points).
* v1's acquire expanded scalar cfg entries into per-qubit lists (_broadcast_device_cfg); the pinned / labdev cfg has
  lists already, so the port does not.
* A ramp_sigma under one generator cycle with flat_length > 0 raises (v1 asked qick for a zero-length Gaussian).
* Kept from v1: no active reset, no pre-selection; the gain sweep values are rounded to integers (int(round(gain))),
  the length values are not; the readout is the last (only) read; rounds as cfg.expt.rounds (default 1).
"""
from __future__ import annotations

import numpy as np
from qick.asm_v2 import QickSweep1D
from tqdm import tqdm

from experiments.qsim import coupler_rabi_freqsweep as _v1
from mmlab.base import MMProgramV2
from slab import AttrDict


class CouplerRabiFreqsweepProgram(MMProgramV2):
    LOOP = "freq"

    def _initialize(self, cfg):
        self.MM_base_initialize()
        cfg = AttrDict(self.cfg)
        q = cfg.expt.qubits[0]
        self.post_pulse = self.get_prepulse_creator(
            [["qubit", "ge", "pi", 0], ["qubit", "ef", "pi", 0], ["man", "M1", "pi", 0]]).pulse.tolist()
        man_ch = self._ch(self.man_ch[q])
        if man_ch is None:
            self._unmapped("manipulate")
        self.man_ch_used = man_ch
        gain = int(cfg.expt.gain)
        flat_length_us = float(cfg.expt.flat_length)
        ramp_sigma_us = float(cfg.expt.ramp_sigma)
        self.ramp_sigma_cycles = self.us2cycles(ramp_sigma_us, gen_ch=man_ch)
        self.flat_length_cycles = self.us2cycles(flat_length_us, gen_ch=man_ch)
        n = int(cfg.expt.freq_expts)
        self.add_loop(self.LOOP, n)
        self.play_drive = self.flat_length_cycles > 0 or self.ramp_sigma_cycles > 0
        if self.play_drive:
            if self.ramp_sigma_cycles < 1:
                raise ValueError(f"ramp_sigma {ramp_sigma_us} us is under one generator cycle: v1 asked qick for a "
                                 "zero-length Gaussian ramp")
            freq = (QickSweep1D(self.LOOP, float(cfg.expt.freq_start), float(cfg.expt.freq_stop)) if n > 1
                    else float(cfg.expt.freq_start))
            self.add_pulse(ch=man_ch, name="chevron_drive", style="flat_top",
                           envelope=self._gauss_env(man_ch, ramp_sigma_us, 6), freq=freq, phase=0,
                           gain=self.g(gain, man_ch), length=flat_length_us)
        self.delay_auto(0.2)

    def _body(self, cfg):
        if self.play_drive:
            self.pulse(ch=self.man_ch_used, name="chevron_drive", t="auto")
            self.delay_auto()
        self.custom_pulse(cfg, self.post_pulse, prefix="post_")
        self.delay_auto(0.05)
        self.measure_wrapper()

    def freq_points(self):
        e = self.cfg.expt
        return np.linspace(float(e.freq_start), float(e.freq_stop), int(e.freq_expts))


def _run_freq_line(soccfg, im, cfg, progress=False):
    """Build the program with the current cfg and run one hardware frequency sweep -> (freqs MHz, avgi, avgq)."""
    prog = CouplerRabiFreqsweepProgram(soccfg=soccfg, cfg=cfg)
    avgi, avgq = prog.acquire_iq(im[cfg.aliases.soc], progress=progress)
    return prog.freq_points(), np.asarray(avgi[0][-1]).reshape(-1), np.asarray(avgq[0][-1]).reshape(-1)


def _outer_loop(self, key, values, cast, progress):
    avgi_2d, avgq_2d, freq_pts = [], [], None
    for value in tqdm(values, disable=not progress):
        self.cfg.expt[key] = cast(value)
        f, avgi_line, avgq_line = _run_freq_line(self.soccfg, self.im, self.cfg, progress=False)
        if freq_pts is None:
            freq_pts = f
        avgi_2d.append(avgi_line)
        avgq_2d.append(avgq_line)
    avgi, avgq = np.asarray(avgi_2d), np.asarray(avgq_2d)
    self.data = {"xpts": freq_pts, "ypts": values, "avgi": avgi, "avgq": avgq,
                 "amps": np.abs(avgi + 1j * avgq), "phases": np.angle(avgi + 1j * avgq)}
    return self.data


class AmplitudeRabiCouplerFreqsweepExperiment(_v1.AmplitudeRabiCouplerFreqsweepExperiment):
    """Inner axis: frequency (hardware); outer: gain (Python loop). v1 docstring."""

    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        gains = e.start + e.step * np.arange(e.expts)
        return _outer_loop(self, "gain", gains, lambda g: int(round(g)), progress)


class LengthRabiCouplerFreqsweepExperiment(_v1.LengthRabiCouplerFreqsweepExperiment):
    """Inner axis: frequency (hardware); outer: plateau length in us (Python loop). v1 docstring."""

    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        lengths = e.start + e.step * np.arange(e.expts)
        return _outer_loop(self, "flat_length", lengths, float, progress)
