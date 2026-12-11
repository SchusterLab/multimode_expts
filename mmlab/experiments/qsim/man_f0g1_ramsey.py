"""f0-g1 Ramsey across a flux excursion on tProc v2. v1: experiments/qsim/man_f0g1_ramsey.py (no Experiment class in
v1: run it with mmlab.experiments.qsim.qsim_base.QsimExperiment(program=ManF0g1FluxExcursionRamseyProgram)).

core_pulses(), on the QsimProgram template, as v1: sync; table [qubit ge pi, qubit ef pi, M1 pi/2] (prefix
'Prep_and_Manipulate_half_pi'); sync; sync; the "Kerr" excursion on flux_low: a flat_top row through custom_pulse
(kerr_freq MHz, kerr_gain DAC, kerr_length us, ramp sigma 0.005 us; use_flat_top True, the default) or one const
pulse with phase reset (use_flat_top False); sync; with postpulse False the closing table [M1 pi/2 at the virtual
Ramsey phase, qubit ef pi] (prefix 'Manipulate_half_pi'); sync. Virtual Ramsey phase (do_virtual_ramsey):
(virtual_ramsey_freq * kerr_length_us * 360) mod 360 on the closing M1 pi/2.

Deviations from v1 (and v1 behaviour kept although it looks wrong)
-----------------------------------------------------------------
* Those of mmlab/experiments/qsim/qsim_base.py and custom_pulse (mmlab/base.py).
* Kept from v1 (v1 clock bug): the const excursion (use_flat_top False, use_clock False) was written as
  `length=us2cycles(kerr_length)` without gen_ch, i.e. tProc cycles (430.08 MHz) in the flux generator's length
  register (399.36 MHz cycles): it played round(kerr_length * 430.08) / 399.36 us, 7.7% longer than kerr_length,
  while the virtual Ramsey phase used kerr_length. The port plays v1's length unless
  `expt.kerr_v1_length_clock=False` (then kerr_length).
* Kept from v1: with use_clock True, kerr_length is a count of generator cycles: the const pulse plays
  max(kerr_length, 3) generator cycles (same 399.36 MHz on v1 and v2), but the virtual Ramsey phase converts
  kerr_length with the v1 tProc clock (kerr_length / 430.08 MHz) and without the max(., 3), as v1 did.
* Kept from v1: the closing table plays only when postpulse is False; with postpulse True the template's postpulse
  (M1 -> qubit) follows the excursion directly. The flat_top excursion row is on hw.soc.dacs.flux_low.ch[0].
* v1 printed debug lines when expt.debug was set; v2 prints the same information.
"""
from __future__ import annotations

from mmlab import hw as HW
from mmlab.experiments.qsim._v1_clock import v1_length_on_gen_us
from mmlab.experiments.qsim.qsim_base import QsimProgram


class ManF0g1FluxExcursionRamseyProgram(QsimProgram):
    def core_pulses(self):
        e = self.cfg.expt
        debug = e.get("debug", False)
        self.delay_auto()

        prep = [['qubit', 'ge', 'pi', 0], ['qubit', 'ef', 'pi', 0], ['man', 'M1', 'hpi', 0]]
        closing = [['man', 'M1', 'hpi', 0], ['qubit', 'ef', 'pi', 0]]
        if e.get("do_virtual_ramsey", False):
            kerr_length = e.kerr_length if not e.get("use_clock", False) else e.kerr_length / HW.V1_TPROC_MHZ
            closing[0][3] = (e.virtual_ramsey_freq * kerr_length * 360) % 360
            if debug:
                print(f"Applying virtual ramsey phase shift of {closing[0][3]} degrees")
        flux_ch = self._ch(self.cfg.hw.soc.dacs.flux_low.ch[0])
        kerr_pulse = [[e.kerr_freq], [e.kerr_gain], [e.kerr_length], [0], [flux_ch], ['flat_top'], [0.005]]

        self.custom_pulse(self.cfg, self.get_prepulse_creator(prep).pulse.tolist(), prefix="Prep_and_Manipulate_half_pi")
        self.delay_auto()
        self.delay_auto()
        if e.get("use_flat_top", True):
            self.custom_pulse(self.cfg, kerr_pulse, prefix='KerrEng_')
        else:
            if not e.get("use_clock", False):
                length = v1_length_on_gen_us(self, e.kerr_length, flux_ch, e.get("kerr_v1_length_clock", True))
            else:
                length = self.cycles2us(max(int(e.kerr_length), 3), gen_ch=flux_ch)
            self.add_pulse(ch=flux_ch, name="KerrEng_const", style="const", freq=e.kerr_freq, phase=0,
                           gain=self.g(e.kerr_gain, flux_ch), length=length, phrst=1)
            self.pulse(ch=flux_ch, name="KerrEng_const", t="auto")
        self.delay_auto()
        if not e.get("postpulse", True):
            if debug:
                print("playing man_hpi_seq")
            self.custom_pulse(self.cfg, self.get_prepulse_creator(closing).pulse.tolist(), prefix="Manipulate_half_pi")
            self.delay_auto()
