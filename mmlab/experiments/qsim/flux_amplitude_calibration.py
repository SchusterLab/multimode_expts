"""f0-g1 spectroscopy with optional flux modulation on tProc v2. v1: experiments/qsim/flux_amplitude_calibration.py
(no Experiment class in v1: run it with QsimExperiment(program=FluxDriveF0g1SpectroscopyProgram), sweeping freq and
flux_drive_gain; the boundary fits stay in the notebook).

initialize(): the QsimProgram template's; with modulate_flux_at_init a periodic const pulse on flux_low (flux_freq
MHz, phase 0, flux_drive_gain DAC); a wait of 10 v1 tProc cycles.
core_pulses(): sync; table [qubit ge pi, qubit ef pi] (prep_man_photon(1)[0:2], prefix 'Load_Manipulate'); sync;
with modulate_flux_at_core a const pulse on flux_low (flux_freq MHz, flux_deg deg, flux_drive_gain DAC) and, at the
same time, the f0-g1 probe on the sideband line (freq MHz, gain DAC, length us), both at t='auto'; sync; 0.05 us.

Deviations from v1 (and v1 behaviour kept although it looks wrong)
-----------------------------------------------------------------
* Those of mmlab/experiments/qsim/qsim_base.py and custom_pulse (mmlab/base.py). The 10-cycle wait is
  10 / 430.08 MHz = 23.3 ns, rounded to the v2 tick.
* Kept from v1 (v1 clock bug): both flux pulses were written as `length=us2cycles(length)` without gen_ch, i.e. v1
  tProc cycles (430.08 MHz) in the flux generator's length register (399.36 MHz cycles): they played
  round(length * 430.08) / 399.36 us, 7.7% longer than the probe (whose length used gen_ch). The port plays v1's
  lengths unless `expt.flux_v1_length_clock=False` (then `length`).
* Kept from v1: the periodic pulse plays once in initialize; the template's reset_and_sync at the start of every shot
  plays a zero-gain const pulse on flux_low, which replaces the periodic pulse (on v1 as here: a generator plays its
  newest pulse). Whether that is wanted is a question for the notebook's owner; the port does not change it.
"""
from __future__ import annotations

from mmlab import hw as HW
from mmlab.experiments.qsim._v1_clock import v1_length_on_gen_us
from mmlab.experiments.qsim.qsim_base import QsimProgram


class FluxDriveF0g1SpectroscopyProgram(QsimProgram):
    INIT_FLAG = "modulate_flux_at_init"
    CORE_FLAG = "modulate_flux_at_core"

    def _flux_pulse(self, name, phase_deg, periodic=False):
        e = self.cfg.expt
        ch = self._ch(self.flux_low_ch[self.qubits[0]])
        length = v1_length_on_gen_us(self, e.length, ch, e.get("flux_v1_length_clock", True))
        kw = dict(mode="periodic") if periodic else {}
        self.add_pulse(ch=ch, name=name, style="const", freq=e.flux_freq, phase=float(phase_deg) % 360,
                       gain=self.g(e.flux_drive_gain, ch), length=length, **kw)
        self.pulse(ch=ch, name=name, t="auto")

    def initialize(self):
        super().initialize()
        if self.cfg.expt.get(self.INIT_FLAG, False):
            self._flux_pulse("flux_modulation_periodic", 0, periodic=True)
        self.delay_auto(10 / HW.V1_TPROC_MHZ)

    def core_pulses(self):
        e = self.cfg.expt
        q = self.qubits[0]
        self.delay_auto()
        load_f = self.get_prepulse_creator(self.prep_man_photon(1)[0:2:1]).pulse.tolist()
        self.custom_pulse(self.cfg, load_f, prefix="Load_Manipulate")
        self.delay_auto()
        if self.CORE_FLAG and e.get(self.CORE_FLAG, False):
            if e.get("debug", False):
                print(f"modulate at core, phase deg = {e.get('flux_deg', 0)}")
            self._flux_pulse("flux_modulation", e.get("flux_deg", 0))
        ch = self._ch(self.f0g1_ch[q])
        self.add_pulse(ch=ch, name="f0g1_probe", style="const", freq=e.freq, phase=0, gain=self.g(e.gain, ch),
                       length=e.length)
        self.pulse(ch=ch, name="f0g1_probe", t="auto")
        self.delay_auto()
        self.delay_auto(0.05)
