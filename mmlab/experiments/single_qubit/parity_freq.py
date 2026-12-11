"""Parity vs manipulate drive frequency on tProc v2. v1: experiments/single_qubit/parity_freq.py (analyze and display
inherited).

Sweep: the frequency of one pulse on the manipulate line, np.arange(start, stop, step) MHz, one program per point in a
Python loop, as v1. Sequence as v1: reset_and_sync, [prepulse], the manipulate pulse at phase 0, sync, the parity
pulse table get_parity_str(man_mode_no, second_phase=0, fast=parity_fast) through custom_pulse, measure_wrapper.
  * displace = (True, sigma_us, gain_dac): a Gaussian, 4 sigma long, gain displace[2];
  * const_pulse = (True, length_us): a const pulse with gain `start` (see below).

Deviations from v1 and v1 behaviour kept:
  * const_pulse: v1 used `cfg.expt.start` (the start FREQUENCY, e.g. 4960) as the DAC gain of the pulse. Kept (looks
    wrong); and its length was us2cycles(length) without gen_ch, i.e. v1 tProc cycles in the generator's length
    register, ~7.7 % long. Kept by default; `expt.const_v1_length_clock=False` plays the labelled length.
  * displace and const_pulse both on: v1 set the const registers last, so the const pulse played. Kept. Neither on:
    v1 played whatever the manipulate registers held; the port raises.
  * single_shot=True: v1 ran histograms and then failed with a NameError (ParityGainProgram is not imported in the v1
    module); the port raises before acquiring.
  * avgi/avgq are read 0 (v1 avgi[0][0]); the program has no active reset, so it is the only read.
"""
from __future__ import annotations

import numpy as np
from tqdm import tqdm

from experiments.single_qubit.parity_freq import ParityFreqExperiment as _V1Experiment
from mmlab import hw as HW
from mmlab.base import MMProgramV2
from mmlab.experiments.qsim._v1_clock import v1_length_on_gen_us

INIT_SYNC_US = 200 / HW.V1_TPROC_MHZ     # v1 sync_all(200)


class ParityFreqProgram(MMProgramV2):
    def _initialize(self, cfg):
        self.MM_base_initialize()
        e = cfg.expt
        mch = self._ch(self.man_ch)
        f_cav = float(e.cav_freq)
        displace = e.get("displace") or (False,)
        const = e.get("const_pulse") or (False,)
        if const[0]:                              # v1: the const registers were set last and won
            length = v1_length_on_gen_us(self, float(const[1]), mch, e.get("const_v1_length_clock", True))
            self.add_pulse(ch=mch, name="cav", style="const", freq=f_cav, phase=0, gain=self.g(e.start, mch),
                           length=length)
        elif displace[0]:
            env = self._gauss_env(mch, float(displace[1]), 4)
            self.add_pulse(ch=mch, name="cav", style="arb", envelope=env, freq=f_cav, phase=0,
                           gain=self.g(displace[2], mch))
        else:
            raise ValueError("ParityFreq: set displace=(True, sigma_us, gain) or const_pulse=(True, length_us); v1 "
                             "played whatever the manipulate registers held")
        self.parity_pulse_for_custom_pulse = self.get_parity_str(
            man_mode_no=e.get("man_mode_no", 1), return_pulse=True, second_phase=0, fast=e.get("parity_fast", False))
        self.delay_auto(INIT_SYNC_US)

    def _body(self, cfg):
        e = cfg.expt
        self.reset_and_sync()
        if e.prepulse:
            self.custom_pulse(cfg, e.pre_sweep_pulse, prefix="pre")
        self.pulse(ch=self._ch(self.man_ch), name="cav", t=0)
        self.delay_auto()
        self.custom_pulse(cfg, self.parity_pulse_for_custom_pulse, prefix="Parity")
        self.measure_wrapper()


class ParityFreqExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        if e.get("single_shot"):
            raise NotImplementedError("single_shot=True: v1 failed with a NameError (ParityGainProgram not imported)")
        x_pts = np.arange(e.start, e.stop, e.step)
        data = {"xpts": [], "avgi": [], "avgq": [], "amps": [], "phases": []}
        soc = self.im[self.cfg.aliases.soc]
        for freq in tqdm(x_pts, disable=not progress):
            e.cav_freq = float(freq)
            prog = ParityFreqProgram(soccfg=self.soccfg, cfg=self.cfg)
            self.prog = prog
            avgi, avgq = prog.acquire_iq(soc)
            avgi, avgq = avgi[0][0], avgq[0][0]
            data["xpts"].append(freq)
            data["avgi"].append(avgi)
            data["avgq"].append(avgq)
            data["amps"].append(np.abs(avgi + 1j * avgq))
            data["phases"].append(np.angle(avgi + 1j * avgq))
        self.data = data
        return data
