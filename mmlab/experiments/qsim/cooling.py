"""Cooling programs on tProc v2. v1: experiments/qsim/cooling.py (no Experiment class; run with QsimExperiment,
`program=...`, as the examples at the end of the v1 module).

* CoolingSpectroscopyProgram: the template; initialize() declares the flux line (v1 gen 1 below cooling_freq 4000 MHz,
  nqz 1; else v1 gen 4, nqz 2) and the charge line (v1 gen 3, nqz 2) and a 6-sigma Gaussian ramp (expt.ramp_sigma,
  default 0.005 us) on each; core_pulses plays a flat_top on the charge line (charge_freq, charge_gain, plateau
  cooling_length) and one on the flux line (cooling_freq, cooling_gain, plateau cooling_length), both at t='auto' on
  their lines, then a 10 ns sync.
* CoolingProbeProgram / CoolingF0g1CalProgram (on _CoolingBase): v1's methods, borrowed unchanged (pure tables through
  custom_pulse and sync_all): ge, ef, bare f0g1, M1-C swap, ge, ef; the modified f0g1 (f0g1_mod_freq / _gain /
  _length on the sideband line, flat_top with device.manipulate.ramp_sigma); [the const probe on flux_low, the
  modified f0g1 again]. prepulse and postpulse False, as v1's examples.

Deviations from v1 (and v1 behaviour kept although it looks wrong)
-----------------------------------------------------------------
* Those of mmlab/experiments/qsim/qsim_base.py and custom_pulse (mmlab/base.py).
* CoolingSpectroscopyProgram hard-codes v1 generator numbers (1, 4, 3). They are translated by port to the v2 image
  (v1 gen -> DAC -> v2 gen; on BF5 gens 0-5 keep their numbers). Kept from v1: the v1 comments call gen 4 "flux high"
  and gen 3 "man drive"; in the configs gen 3 is manipulate_in and flux_high is gen 1, and gen 4 has no role. The port
  plays where v1 played, whatever the names. As v1, the two lines are declared again with v1's Nyquist zones, which
  replace the config's for this program.
* The ramp envelopes are declared in us (6 sigma; sigma rounded by qick 0.2.450), as everywhere in mmlab.
"""
from __future__ import annotations

from experiments.qsim import cooling as _v1
from mmlab import hw as HW
from mmlab.experiments.qsim.qsim_base import QsimProgram


def _v1_gen_on_v2(soccfg_v2, ch_v1: int) -> int:
    """The v2 generator on the DAC of v1 generator `ch_v1` (by port, mmlab/hw.py)."""
    v1 = HW.load_soccfg(HW.V1_SNAPSHOT)
    port = HW.port_of_gen(v1, int(ch_v1))
    g = HW.gen_on_port(soccfg_v2, port)
    if g is None:
        raise HW.Unmapped(f"v1 gen {ch_v1} (DAC {port}) has no generator on this firmware image")
    return g


class CoolingSpectroscopyProgram(QsimProgram):
    FLUX_CHANNEL_LOW = 1      # v1 generator numbers (v1 comments: flux low drive)
    FLUX_CHANNEL_HIGH = 4     # (v1 comment: flux high drive)
    CHARGE_CHANNEL = 3        # (v1 comment: man drive)

    def initialize(self):
        e = self.cfg.expt
        v1_flux = self.FLUX_CHANNEL_LOW if e.cooling_freq < 4000 else self.FLUX_CHANNEL_HIGH
        self.FLUX_NQZ = 1 if e.cooling_freq < 4000 else 2
        self.FLUX_CHANNEL = _v1_gen_on_v2(self.soccfg, v1_flux)
        self.CHARGE_GEN = _v1_gen_on_v2(self.soccfg, self.CHARGE_CHANNEL)
        super().initialize()
        self.declare_gen(ch=self.FLUX_CHANNEL, nqz=self.FLUX_NQZ)
        self.declare_gen(ch=self.CHARGE_GEN, nqz=2)
        ramp_sigma = float(e.get("ramp_sigma", 0.005))
        self.cooling_charge_env = self._gauss_env(self.CHARGE_GEN, ramp_sigma, 6)
        self.cooling_flux_env = self._gauss_env(self.FLUX_CHANNEL, ramp_sigma, 6)

    def core_pulses(self):
        e = self.cfg.expt
        self.add_pulse(ch=self.FLUX_CHANNEL, name="cooling_flux", style="flat_top", envelope=self.cooling_flux_env,
                       freq=e.cooling_freq, phase=0, gain=self.g(e.cooling_gain, self.FLUX_CHANNEL),
                       length=float(e.cooling_length))
        self.add_pulse(ch=self.CHARGE_GEN, name="cooling_charge", style="flat_top", envelope=self.cooling_charge_env,
                       freq=e.charge_freq, phase=0, gain=self.g(e.charge_gain, self.CHARGE_GEN),
                       length=float(e.cooling_length))
        self.pulse(ch=self.CHARGE_GEN, name="cooling_charge", t="auto")
        self.pulse(ch=self.FLUX_CHANNEL, name="cooling_flux", t="auto")
        self.delay_auto(0.01)


class _CoolingBase(QsimProgram):
    """v1's shared building blocks (v1 docstring: the f0g1_mod_* keys)."""

    _play_prep_chain = _v1._CoolingBase._play_prep_chain
    _f0g1_mod_pulse = _v1._CoolingBase._f0g1_mod_pulse


class CoolingProbeProgram(_CoolingBase):
    """ge, ef, bare f0g1, M1-C, ge, ef, modified f0g1, probe (const, flux_low), modified f0g1, readout (v1)."""

    core_pulses = _v1.CoolingProbeProgram.core_pulses


class CoolingF0g1CalProgram(_CoolingBase):
    """The probe sequence up to the first modified f0g1, then readout (v1)."""

    core_pulses = _v1.CoolingF0g1CalProgram.core_pulses
