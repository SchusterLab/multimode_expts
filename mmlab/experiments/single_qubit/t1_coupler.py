"""Coupler T1 on tProc v2. v1: experiments/single_qubit/t1_coupler.py (analysis and display inherited).

Sequence as v1: [active reset (get_active_reset_params)], sync, [prepulse: expt.pre_sweep_pulse as given], the coupler
pi on the manipulate line (const of `length`, or Gaussian of `sigma`, 4 sigma; freq / gain / length / sigma / type
from expt overrides, else device.coupler.pulses.pi_ge, type default 'const'), sync, wait (one hardware loop), 0.05 us,
coupler-state-selective readout swap (g0-e0, e0-f0, f0-g{man_no}, e0-f0 pi; expt.f0g1_freq overrides the f0-g pi
frequency), 0.05 us, readout, relax_delay. Data: xpts (nominal start + step * k, as v1), avgi, avgq, amps, phases
(last read).

v1 wait clock (kept by default, report): v1 wrote the wait register with us2cycles(t, gen_ch=manipulate) (399.36 MHz
generator cycles) and `sync` waited that many 430.08 MHz tProc cycles, so the played wait was 7.1 % shorter than xpts
and the fitted T1 is 7.1 % long. The port plays v1's wait (expt.t1_coupler_v1_wait_clock, default True; False plays
the labelled wait). Fix on `main` first, then flip the default. The step is then snapped to the 2.504 ns v2 cycle.

Other deviations: v1's update() also synced 0.01 us between sweep points (outside the shot): no equivalent, dropped.
v1 printed the pulse parameters at compile time: not here. v1 is an MMRAveragerProgram; reps run outermost here.
"""
from __future__ import annotations

import numpy as np

from experiments.MM_base import MM_base
from experiments.single_qubit.t1_coupler import T1CouplerExperiment as _V1Experiment
from mmlab.base import MMProgramV2
from mmlab.experiments.single_qubit import _coupler as C
from mmlab.experiments.single_qubit._sweeps import v1_sync_us, wait_sweep


def coupler_pi_ge(cfg) -> tuple[str, dict]:
    """v1's parameter resolution for the coupler pi: expt override, else device.coupler.pulses.pi_ge[...][0]."""
    try:
        pi_cfg = cfg.device.coupler.pulses.pi_ge
    except (AttributeError, KeyError):
        pi_cfg = None

    def pick(name):
        if name in cfg.expt and cfg.expt[name] is not None:
            return cfg.expt[name]
        if pi_cfg is None:
            raise KeyError(f"t1_coupler: '{name}' missing. Either pass cfg.expt.{name}, or add "
                           "device.coupler.pulses.pi_ge to the hardware config.")
        return pi_cfg[name][0]

    if cfg.expt.get("pulse_type") is not None:
        ptype = cfg.expt["pulse_type"]
    elif pi_cfg is not None and "type" in pi_cfg:
        ptype = pi_cfg["type"][0]
    else:
        ptype = "const"
    C._validate_pulse_type(ptype)
    p = dict(freq=float(pick("freq")), gain=int(pick("gain")))
    p["length" if ptype == "const" else "sigma"] = float(pick("length" if ptype == "const" else "sigma"))
    return ptype, p


class T1CouplerProgram(MMProgramV2):
    def _initialize(self, cfg):
        self.MM_base_initialize()
        e = cfg.expt
        mch = self._ch(self.man_ch)
        self.swap_pulse = C.readout_swap(self)
        self.pulse_type, p = coupler_pi_ge(cfg)
        if self.pulse_type == "gauss":
            self.add_pulse(ch=mch, name="coupler_pi", style="arb", envelope=self._gauss_env(mch, p["sigma"], 4),
                           freq=p["freq"], phase=0, gain=self.g(p["gain"], mch))
        else:
            self.add_pulse(ch=mch, name="coupler_pi", style="const", freq=p["freq"], phase=0,
                           gain=self.g(p["gain"], mch), length=p["length"])
        n, v1c = int(e.expts), bool(e.get("t1_coupler_v1_wait_clock", True))
        self.add_loop("wait", n)
        self.wait = wait_sweep(self, "wait", C.v1_wait_us(self, e.start, mch, v1c), C.v1_wait_us(self, e.step, mch, v1c), n)
        self.delay_auto(C.INIT_SYNC_US)

    def _body(self, cfg):
        e, q, mch = cfg.expt, self.qubits[0], self._ch(self.man_ch)
        if e.get("active_reset", False):
            self.active_reset(**MM_base.get_active_reset_params(cfg))
        self.delay_auto()
        C.prepulse(self, cfg)
        self.pulse(ch=mch, name="coupler_pi", t=0)
        self.delay_auto()
        self.delay(self.wait, tag="wait")
        self.delay_auto(v1_sync_us(0.05))
        self.custom_pulse(cfg, self.swap_pulse, prefix="swap_")
        C.finish(self, q)


class T1CouplerExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        C._validate_pulse_type(e.get("pulse_type", "const"))
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        prog = T1CouplerProgram(soccfg=self.soccfg, cfg=self.cfg)
        self.prog = prog
        avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc], progress=progress)
        avgi, avgq = avgi[0][-1], avgq[0][-1]
        self.data = dict(xpts=e.start + e.step * np.arange(e.expts), avgi=avgi, avgq=avgq,
                         amps=np.abs(avgi + 1j * avgq), phases=np.angle(avgi + 1j * avgq))
        return self.data
