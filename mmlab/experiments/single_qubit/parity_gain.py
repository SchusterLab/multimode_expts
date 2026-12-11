"""Parity vs displacement gain on tProc v2. v1: experiments/single_qubit/parity_gain.py (analyze and display inherited).

Sweep: the gain of one pulse on the manipulate line, `start` + `step` * k (DAC units) for k < `expts`, as one hardware
loop (v1: a gain register stepped in update()). The pulse is at device.manipulate.f_ge[manipulate - 1], phase 0:
  * displace = (True, sigma_us, ...): a Gaussian, 4 sigma long;
  * const_pulse = (True, length_us): a const pulse.
Sequence as v1: reset_and_sync, [active reset], [prepulse], the manipulate pulse, sync, play_parity_pulse(mode index 0,
second phase `phase_second_pulse`, `parity_fast`), measure_wrapper. With pulse_correction=True a second program runs
with the second parity pi/2 at phase 0 and its data are appended (v1).

Deviations from v1 and v1 behaviour kept:
  * v1 const_pulse length: written as us2cycles(length) without gen_ch, i.e. v1 tProc cycles (430.08 MHz) in the
    generator's length register, so the played pulse was ~7.7 % longer than `const_pulse[1]`. Kept by default;
    `expt.const_v1_length_clock=False` plays the labelled length (fix on `main` first, then flip the default).
  * displace and const_pulse both on: v1 set the const registers last, so the const pulse played (with the
    "displace" waveform unused). Kept. Neither on: v1 played whatever the manipulate registers held (the phase-reset
    pulse of reset_and_sync, with the swept gain); the port raises instead.
  * pulse_correction without pre-selection takes avgi[0][0] of the second run (the FIRST read), as v1 does; with
    active reset and no pre-selection that is a reset read, not the measurement. Kept (looks wrong).
  * single_shot=True runs MM_dual_rail_base.run_single_shot (v1 programs): not ported, raises.
  * v1 printed the manipulate frequency and the gain step; not reproduced.
  * Shots: v2 runs reps outermost; idata/qdata are returned in v1's flat (expts, reps, reads) order (rounds=1).
"""
from __future__ import annotations

import numpy as np

from experiments.MM_base import MM_base
from experiments.single_qubit.parity_gain import ParityGainExperiment as _V1Experiment
from fitting.fit_display_classes import GeneralFitting
from mmlab import hw as HW
from mmlab.base import MMProgramV2
from mmlab.experiments.qsim._v1_clock import v1_length_on_gen_us
from mmlab.experiments.single_qubit._sweeps import v1_shot_order

INIT_SYNC_US = 200 / HW.V1_TPROC_MHZ     # v1 sync_all(200)


class ParityGainProgram(MMProgramV2):
    _pre_selection_filtering = True

    def _initialize(self, cfg):
        self.MM_base_initialize()
        e = cfg.expt
        mch = self._ch(self.man_ch)
        f_cav = float(cfg.device.manipulate.f_ge[int(e.manipulate) - 1])
        n = int(e.expts)
        self.add_loop("gain", n)
        gain = self.gsweep("gain", e.start, e.start + e.step * (n - 1), mch)
        displace = e.get("displace") or (False,)
        const = e.get("const_pulse") or (False,)
        if const[0]:                              # v1: the const registers were set last and won
            length = v1_length_on_gen_us(self, float(const[1]), mch, e.get("const_v1_length_clock", True))
            self.add_pulse(ch=mch, name="cav", style="const", freq=f_cav, phase=0, gain=gain, length=length)
        elif displace[0]:
            env = self._gauss_env(mch, float(displace[1]), 4)
            self.add_pulse(ch=mch, name="cav", style="arb", envelope=env, freq=f_cav, phase=0, gain=gain)
        else:
            raise ValueError("ParityGain: set displace=(True, sigma_us) or const_pulse=(True, length_us); v1 played "
                             "whatever the manipulate registers held")
        self.delay_auto(INIT_SYNC_US)

    def _body(self, cfg):
        e = cfg.expt
        self.reset_and_sync()
        if e.active_reset:
            self.active_reset(**MM_base.get_active_reset_params(cfg))
        if e.prepulse:
            self.custom_pulse(cfg, e.pre_sweep_pulse, prefix="Prepulse")
        self.pulse(ch=self._ch(self.man_ch), name="cav", t=0)
        self.delay_auto()
        self.play_parity_pulse(0, second_phase=e.phase_second_pulse, fast=e.parity_fast)
        self.measure_wrapper()


class ParityGainExperiment(_V1Experiment):
    def _run(self, read_num, last_read=True):
        e = self.cfg.expt
        prog = ParityGainProgram(soccfg=self.soccfg, cfg=self.cfg)
        self.prog = prog
        avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc])
        I, Q = prog.collect_shots()
        idata, qdata = v1_shot_order(I), v1_shot_order(Q)
        if e.active_reset and e.get("pre_selection_reset", False):
            rounds, reps, expts = int(e.rounds), int(e.reps), int(e.expts)
            shape = lambda d: np.reshape(np.transpose(np.reshape(d, (rounds, expts, reps, read_num)), (1, 0, 2, 3)),
                                         (expts, rounds * reps * read_num))
            Ir, Qr = shape(idata), shape(qdata)
            threshold = self.cfg.device.readout.threshold[e.qubits[0]]
            pts = [GeneralFitting.filter_shots_per_point(Ir[k], Qr[k], read_num, threshold=threshold, pre_selection=True)
                   for k in range(expts)]
            ai, aq = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
        else:
            k = -1 if last_read else 0            # v1: the pulse-correction run takes read 0
            ai, aq = avgi[0][k], avgq[0][k]
        xpts = e.start + e.step * np.arange(e.expts)
        return xpts, ai, aq, idata, qdata

    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        if e.get("single_shot"):
            raise NotImplementedError("single_shot=True runs MM_dual_rail_base.run_single_shot (v1 programs); not ported")
        read_num = 1
        if e.active_reset:
            read_num += MMProgramV2.active_reset_read_num(**MM_base.get_active_reset_params(self.cfg))
        self.pulse_correction = e.get("pulse_correction", False)
        e.parity_fast = e.get("parity_fast", False)
        e.phase_second_pulse = 180
        xpts, avgi, avgq, idata, qdata = self._run(read_num)
        data = dict(idata=idata, qdata=qdata, xpts=xpts, avgi=avgi, avgq=avgq, amps=np.abs(avgi + 1j * avgq),
                    phases=np.angle(avgi + 1j * avgq))
        if self.pulse_correction:
            e.phase_second_pulse = 0
            x2, ai, aq, i2, q2 = self._run(read_num, last_read=False)
            data["xpts"] = np.append(data["xpts"], x2)
            data["avgi"] = np.append(data["avgi"], ai)
            data["avgq"] = np.append(data["avgq"], aq)
            data["amps"] = np.append(data["amps"], np.abs(ai + 1j * aq))
            data["phases"] = np.append(data["phases"], np.angle(ai + 1j * aq))
            data["idata"] = np.append(data["idata"], i2)
            data["qdata"] = np.append(data["qdata"], q2)
        self.data = data
        return data
