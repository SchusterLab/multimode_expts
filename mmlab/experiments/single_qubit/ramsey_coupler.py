"""Coupler Ramsey / CPMG on tProc v2. v1: experiments/single_qubit/ramsey_coupler.py (analysis, display and save_data
inherited; the v1 helpers _resolve_pulse_params / _validate_pulse_type are used as they are).

Sequence as v1: phase reset (reset_and_sync), [active reset (get_active_reset_params)], sync, [prepulse:
expt.pre_sweep_pulse as given], coupler pi/2 on the manipulate line (phase 0), sync, wait; with `echoes` = N >= 1, CPMG:
end waits tau/(2N), inter-pi waits tau/N, each pi (phase 90) after 0.01 us; then 0.01 us, the second pi/2 with phase
360 * ramsey_freq * step * k, sync, coupler-state-selective readout swap (g0-e0, e0-f0, f0-g{man_no}, e0-f0 pi;
expt.f0g1_freq overrides the f0-g pi frequency), 0.05 us, readout, relax_delay. Pulse type 'const' (default) or
'gauss' (4 sigma); parameters from expt overrides, else device.coupler.pulses.hpi / .pi with v1's fallbacks
(gain x0.5 / x2). Waits and the phase are QickSweep1D on the one loop "wait". Data: xpts (nominal start + step * k, as
v1), avgi, avgq, amps, phases (last read).

v1 wait clock (kept by default, report): v1 wrote each wait register (tau, or tau/(2N) and tau/N, start and step
converted separately) with us2cycles(t, gen_ch=manipulate) (399.36 MHz generator cycles) and `sync` waited that many
430.08 MHz tProc cycles, so the played waits were 7.1 % shorter than labelled while the phase advanced with the
labelled step: fitted detuning x0.93 and T2 ~7.7 % long, as the qubit Ramsey (docs/labdev/port.md). The port plays
v1's waits (expt.ramsey_v1_wait_clock, default True, the qubit Ramsey's flag; False plays the labelled waits). Each
step is then snapped to the 2.504 ns v2 cycle.

Other deviations: advance_phase is ignored, as in v1 (v1 set it, then overwrote the phase register with the swept
phase). v1 built the phase step as deg2reg(360 * |ramsey_freq| * step) added or subtracted per point (wrapping mod
360); here the swept phase is 360 * ramsey_freq * step * k, the same angle. v1's update() synced 0.01 us between
points (outside the shot): dropped. v1 printed register numbers and pulse parameters at compile time: not here.
"""
from __future__ import annotations

import numpy as np
from qick.asm_v2 import QickSweep1D

from experiments.MM_base import MM_base
from experiments.single_qubit.ramsey_coupler import RamseyCouplerExperiment as _V1Experiment
from mmlab.base import MMProgramV2
from mmlab.experiments.single_qubit import _coupler as C
from mmlab.experiments.single_qubit._sweeps import v1_sync_us, wait_sweep


class RamseyCouplerProgram(MMProgramV2):
    def _add(self, name, ptype, freq, gain, size, phase):
        mch = self._ch(self.man_ch)
        if ptype == "gauss":
            self.add_pulse(ch=mch, name=name, style="arb", envelope=self._gauss_env(mch, float(size), 4), freq=freq,
                           phase=phase, gain=self.g(int(gain), mch))
        else:
            self.add_pulse(ch=mch, name=name, style="const", freq=freq, phase=phase, gain=self.g(int(gain), mch),
                           length=float(size))

    def _initialize(self, cfg):
        self.MM_base_initialize()
        e, mch = cfg.expt, self._ch(self.man_ch)
        self.num_echoes = N = int(e.get("echoes", 0))
        self.swap_pulse = C.readout_swap(self)
        ptype = e.get("pulse_type", "const")
        C._validate_pulse_type(ptype)
        self.pulse_type = ptype
        size_key = "sigma" if ptype == "gauss" else "length"
        freq, size, gain = C._resolve_pulse_params(cfg, names=("freq", size_key, "gain"), pulse_kind="hpi")
        freq = float(freq)
        n, step = int(e.expts), float(e.step)
        self.add_loop("wait", n)
        self._add("coupler_pi2", ptype, freq, gain, size, 0)
        self._add("coupler_pi2_2", ptype, freq, gain, size,
                  QickSweep1D("wait", 0, 360 * float(e.ramsey_freq) * step * (n - 1)))
        if N >= 1:
            pi_size, pi_gain = C._resolve_pulse_params(cfg, names=(size_key, "gain"), pulse_kind="pi")
            self._add("coupler_pi_echo", ptype, freq, pi_gain, pi_size, 90)
        v1c = bool(e.get("ramsey_v1_wait_clock", True))

        def sweep(div):
            return wait_sweep(self, "wait", C.v1_wait_us(self, float(e.start) / div, mch, v1c),
                              C.v1_wait_us(self, step / div, mch, v1c), n)
        if N >= 1:
            self.wait_end, self.wait_mid = sweep(2 * N), sweep(N)
        else:
            self.wait_end = self.wait_mid = sweep(1)
        self.delay_auto(C.INIT_SYNC_US)

    def _body(self, cfg):
        e, q, mch = cfg.expt, self.qubits[0], self._ch(self.man_ch)
        self.reset_and_sync()
        if e.get("active_reset", False):
            self.active_reset(**MM_base.get_active_reset_params(cfg))
        self.delay_auto()
        C.prepulse(self, cfg)
        self.pulse(ch=mch, name="coupler_pi2", t=0)
        self.delay_auto()
        self.delay(self.wait_end, tag="wait")
        for k in range(self.num_echoes):
            self.delay_auto(v1_sync_us(0.01))
            self.pulse(ch=mch, name="coupler_pi_echo", t=0)
            self.delay_auto()
            last = k == self.num_echoes - 1
            self.delay(self.wait_end if last else self.wait_mid, tag=f"wait_echo{k}")
            self.delay_auto()
        self.delay_auto(v1_sync_us(0.01))
        self.pulse(ch=mch, name="coupler_pi2_2", t=0)
        self.delay_auto()
        self.custom_pulse(cfg, self.swap_pulse, prefix="swap_")
        C.finish(self, q)


class RamseyCouplerExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        C._validate_pulse_type(e.get("pulse_type", "const"))
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        prog = RamseyCouplerProgram(soccfg=self.soccfg, cfg=self.cfg)
        self.prog = prog
        avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc], progress=progress)
        avgi, avgq = avgi[0][-1], avgq[0][-1]
        self.data = dict(xpts=e.start + e.step * np.arange(e.expts), avgi=avgi, avgq=avgq,
                         amps=np.abs(avgi + 1j * avgq), phases=np.angle(avgi + 1j * avgq))
        return self.data
