"""Cavity T1 (f0-g1 swap in, wait, swap out) on tProc v2. v1: experiments/single_qubit/t1_cavity.py (analysis and
display inherited). v1 prints "This experiment is very broken and needs an update" when it compiles; the port plays
what v1 plays, paths v1 cannot run raise.

Sweep: the wait, `start` + `step` * k us (one hardware loop); v1 counted it in tProc cycles (430.08 MHz,
us2cycles without gen_ch on a sync), so there is no clock error; the step is snapped to the 399.36 MHz v2 tProc
(mmlab _sweeps.wait_sweep). xpts stay the nominal start + step * k as in v1.

Sequence as v1 (no phase reset, no active reset):
  [f0g1_prep: ge pi, sync, ef pi, sync, f0-g1 flat_top on the sideband line, sync],
  [cavity_prepulse[0]: const pulse on the manipulate line, freq device.manipulate.f_ge[cavity - 1], gain
   cavity_prepulse[1], length cavity_prepulse[2] us; 50 ns],
  wait, [f0g1_prep: the f0-g1 pulse again, sync], 50 ns, readout, relax_delay.
f0-g1 pulse: with f0g1_prep, expt.f0g1_param = [freq MHz, gain DAC, length us, sigma us]; v1 used the multiphoton
'fn-gn+1' pi parameters only when f0g1_prep was off (and then never played them). Ramps: Gaussian, 4 sigma (as v1's
waveform, not the 6-sigma sideband ramps of custom_pulse).

Paths v1 cannot run (they raise here with the reason):
  * resolved_pi: v1 plays registers it never sets (f_ge_resolved, pi_resolved_qubit);
  * f0g1_prep with a 3-element f0g1_param (configs/experiment_config.yml has [freq, gain, length]): v1 reads
    f0g1_param[3] (sigma), IndexError;
  * cavity_prepulse[0] with cavity not 1 or 2: no manipulate frequency (v1 AttributeError).
Deviations: v1 is a plain RAveragerProgram that declared only the readout, qubit and manipulate lines; here every line
is declared by the base. v1 acquire() reduced the config lists to the qubit's scalars; the v2 base indexes the lists.
normalize=True (v1 normalize_calib runs v1 programs) is not ported.
"""
from __future__ import annotations

import numpy as np

from experiments.single_qubit.t1_cavity import T1CavityExperiment as _V1Experiment
from mmlab import hw as HW
from mmlab.base import MMProgramV2
from mmlab.experiments.single_qubit._sweeps import wait_sweep


class T1CavityProgram(MMProgramV2):
    def _initialize(self, cfg):
        e = cfg.expt
        if "qubits" not in e:
            e.qubits = [e.qubit]
        self.MM_base_initialize()
        if e.get("resolved_pi"):
            raise NotImplementedError("resolved_pi: v1 plays registers it never sets (f_ge_resolved, "
                                      "pi_resolved_qubit); it cannot run")
        self.add_loop("wait", int(e.expts))
        self.wait = wait_sweep(self, "wait", float(e.start), float(e.step), int(e.expts))

        sch, mch = self._ch(self.f0g1_ch), self._ch(self.man_ch)
        if e.get("f0g1_prep"):
            if len(e.f0g1_param) < 4:
                raise ValueError("f0g1_param must be [freq, gain, length, sigma]: v1 reads f0g1_param[3] (IndexError "
                                 "with the 3-element default of experiment_config.yml)")
            f, gain, length, sigma = (float(x) for x in e.f0g1_param[:4])
        else:
            p = cfg.device.multiphoton.pi["fn-gn+1"]
            f, gain, length, sigma = (float(p[k][0]) for k in ("frequency", "gain", "length", "sigma"))
        self.add_pulse(ch=sch, name="f0g1_pi_test", style="flat_top", envelope=self._gauss_env(sch, sigma, 4),
                       freq=f, phase=0, gain=self.g(gain, sch), length=length)

        if e.cavity_prepulse[0]:
            if e.cavity not in (1, 2):
                raise ValueError(f"cavity_prepulse with cavity={e.cavity}: v1 sets the manipulate frequency only for "
                                 "cavity 1 or 2")
            self.add_pulse(ch=mch, name="cavity_prepulse", style="const",
                           freq=float(cfg.device.manipulate.f_ge[e.cavity - 1]), phase=0,
                           gain=self.g(e.cavity_prepulse[1], mch), length=float(e.cavity_prepulse[2]))
        self.delay_auto(200 / HW.V1_TPROC_MHZ)                            # v1 sync_all(200)

    def _body(self, cfg):
        e, q = cfg.expt, self.qubits[0]
        qch, sch = self._ch(self.qubit_chs), self._ch(self.f0g1_ch)
        if e.f0g1_prep:
            self.pulse(ch=qch, name="pi_qubit_ge", t=0)
            self.delay_auto()
            self.pulse(ch=qch, name="pi_qubit_ef", t=0)
            self.delay_auto()
            self.pulse(ch=sch, name="f0g1_pi_test", t=0)
            self.delay_auto()
        if e.cavity_prepulse[0]:
            self.pulse(ch=self._ch(self.man_ch), name="cavity_prepulse", t=0)
            self.delay_auto(0.05)
        self.delay(self.wait, tag="wait")
        if e.f0g1_prep:
            self.pulse(ch=sch, name="f0g1_pi_test", t=0)
            self.delay_auto()
        self.delay_auto(0.05)
        self._readout(q)
        self.wait_auto()
        self.delay_auto(float(cfg.device.readout.relax_delay[q]))


class T1CavityExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        if e.get("normalize"):
            raise NotImplementedError("normalize=True runs the v1 normalize_calib programs; not ported")
        prog = T1CavityProgram(soccfg=self.soccfg, cfg=self.cfg)
        self.prog = prog
        avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc], progress=progress)
        avgi, avgq = avgi[0][0], avgq[0][0]
        self.data = dict(xpts=e.start + e.step * np.arange(e.expts), avgi=avgi, avgq=avgq,
                         amps=np.abs(avgi + 1j * avgq), phases=np.angle(avgi + 1j * avgq))
        return self.data
