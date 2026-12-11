"""Cavity displacement Ramsey on tProc v2. v1: experiments/single_qubit/t2_cavity_displacement.py (analyze and display
inherited).

Ported: CavityDisplacementRamseyProgram, CavityDisplacementRamseyExperiment, CavityDisplacementGainSweepExperiment.

Sequence as v1: reset_and_sync, [active reset], [prepulse], [prep_e_first: ge pi table], the displacement on line
`channel` ('f0g1', 'flux_low', 'qubit', 'flux_high', 'man'; 'storage' has no port on the v2 image and fails) at
disp_freq, gain disp_gain: Gaussian of sigma disp_sigma (4 sigma) if disp_length is 0, else flat_top (plateau
disp_length, 4-sigma Gaussian ramps); 10 ns, sync, the swept wait, sync, 10 ns, the same displacement again with the
Ramsey phase, 10 ns, sync, [postpulse], the slow ge pi (device.qubit.pulses.slow_pi_ge: its type, sigma and length at
f_ge) played right after the sync, measure_wrapper.

Sweep (one hardware loop "pt"): the wait in v1 tProc cycles (us2cycles without gen_ch: no clock error), start and step
each rounded to v1 cycles, the step then snapped to the nearest 2.504 ns v2 cycle (mmlab _sweeps.wait_sweep). The
second displacement's phase is k * s * (360 * |ramsey_freq| * step mod 360), s the sign of ramsey_freq, as v1's
register arithmetic. xpts are the nominal start + step * k, as v1.

Kept from v1 although it looks wrong: the gain sweep reads the FIRST read of each program (avgi[0][0]), which with
active_reset is a reset read, not the measurement (the single Ramsey reads the last). The slow pi's type is used as
the qick pulse style, as v1: 'arb' (4-sigma Gaussian, `length` ignored), 'flat_top' or 'const'; other types raise
(v1's qick rejected them).
Deviations: v1's update() added 10 ns syncs between shots: dropped. Reps run outermost (v2); idata/qdata are returned in
v1's flat (expts, reps, reads) order. The gain sweep deep-copies cfg per gain as v1 (the dataset objects are shared,
not copied).
"""
from __future__ import annotations

from copy import deepcopy

import numpy as np
from qick.asm_v2 import QickSweep1D
from tqdm import tqdm

from slab import AttrDict
from experiments.MM_base import MM_base
from experiments.single_qubit.t2_cavity_displacement import (
    CavityDisplacementGainSweepExperiment as _V1GainSweep, CavityDisplacementRamseyExperiment as _V1Experiment)
from mmlab.base import MMProgramV2
from mmlab.hw import V1_TPROC_MHZ
from mmlab.experiments.single_qubit._sweeps import v1_shot_order, v1_sync_us, wait_sweep

CHANNEL_MAP = {"f0g1": "f0g1_ch", "flux_low": "flux_low_ch", "qubit": "qubit_chs", "flux_high": "flux_high_ch",
               "man": "man_ch", "storage": "storage_ch"}


def _v1c(t_us: float) -> float:
    return round(float(t_us) * V1_TPROC_MHZ) / V1_TPROC_MHZ


class CavityDisplacementRamseyProgram(MMProgramV2):
    def _initialize(self, cfg):
        self.MM_base_initialize()
        e, q = cfg.expt, self.qubits[0]
        if e.channel not in CHANNEL_MAP:
            raise ValueError(f"Unknown channel '{e.channel}'. Use one of: {list(CHANNEL_MAP.keys())}")
        ch = self._ch(getattr(self, CHANNEL_MAP[e.channel]))
        if ch is None:
            self._unmapped(e.channel)
        self.disp_ch = ch = int(ch)
        n = int(e.expts)
        self.add_loop("pt", n)
        self.wait = wait_sweep(self, "pt", _v1c(e.start), _v1c(e.step), n)
        step_deg = 360 * abs(float(e.ramsey_freq)) * float(e.step)
        sign = 1 if e.ramsey_freq >= 0 else -1
        step_eff = sign * (step_deg % 360)
        phase2 = QickSweep1D("pt", 0, step_eff * (n - 1)) if n > 1 else 0.0
        env = self._gauss_env(ch, float(e.disp_sigma), 4)
        disp_length = float(e.get("disp_length", 0))
        self.disp_flat = self.us2cycles(disp_length, gen_ch=ch) > 0       # v1: disp_length in gen cycles == 0
        for name, ph in (("disp_1", 0.0), ("disp_2", phase2)):
            if self.disp_flat:
                self.add_pulse(ch=ch, name=name, style="flat_top", envelope=env, freq=float(e.disp_freq), phase=ph,
                               gain=self.g(e.disp_gain, ch), length=disp_length)
            else:
                self.add_pulse(ch=ch, name=name, style="arb", envelope=env, freq=float(e.disp_freq), phase=ph,
                               gain=self.g(e.disp_gain, ch))
        sp = cfg.device.qubit.pulses.slow_pi_ge
        qch = self._ch(self.qubit_chs)
        senv = self._gauss_env(qch, float(sp.sigma[q]), 4)
        style = str(sp.type[q])
        if style not in ("arb", "flat_top", "const"):
            raise ValueError(f"slow_pi_ge type {style!r}: v1 passes it to setup_and_pulse as the pulse style, which "
                             "takes only 'arb', 'flat_top' or 'const'")
        if style == "arb":
            self.add_pulse(ch=qch, name="slow_pi_ge", style="arb", envelope=senv, freq=float(cfg.device.qubit.f_ge[q]),
                           phase=0, gain=self.g(sp.gain[q], qch))
        elif style == "flat_top":
            self.add_pulse(ch=qch, name="slow_pi_ge", style="flat_top", envelope=senv,
                           freq=float(cfg.device.qubit.f_ge[q]), phase=0, gain=self.g(sp.gain[q], qch),
                           length=float(sp.length[q]))
        else:
            self.add_pulse(ch=qch, name="slow_pi_ge", style="const", freq=float(cfg.device.qubit.f_ge[q]), phase=0,
                           gain=self.g(sp.gain[q], qch), length=float(sp.length[q]))
        self.delay_auto(200 / V1_TPROC_MHZ)                                   # v1 sync_all(200)

    def _table(self, cfg, key, prefix):
        e = cfg.expt
        pulses = self.get_prepulse_creator(e[key]).pulse.tolist() if e.get("gate_based", True) else e[key]
        self.custom_pulse(cfg, pulses, prefix=prefix)

    def _body(self, cfg):
        e = cfg.expt
        gap = v1_sync_us(0.01)
        self.reset_and_sync()
        if e.get("active_reset", False):
            self.active_reset(**MM_base.get_active_reset_params(cfg))
        if e.get("prepulse", False):
            self._table(cfg, "pre_sweep_pulse", "pre_")
        if e.get("prep_e_first", False):
            self.custom_pulse(cfg, self.get_prepulse_creator([["qubit", "ge", "pi", 0]]).pulse.tolist(),
                              prefix="prep_e_")
        self.pulse(ch=self.disp_ch, name="disp_1", t="auto")
        self.delay_auto(gap)
        self.delay_auto()
        self.delay(self.wait, tag="wait")
        self.delay_auto()
        self.delay_auto(gap)
        self.pulse(ch=self.disp_ch, name="disp_2", t=0)
        self.delay_auto(gap)
        self.delay_auto()
        if e.get("postpulse", False):
            self._table(cfg, "post_sweep_pulse", "post_")
        self.pulse(ch=self._ch(self.qubit_chs), name="slow_pi_ge", t="auto")
        self.measure_wrapper()


def _run(soccfg, cfg, soc, progress=False):
    prog = CavityDisplacementRamseyProgram(soccfg=soccfg, cfg=cfg)
    avgi, avgq = prog.acquire_iq(soc, progress=progress)
    return prog, avgi, avgq


class CavityDisplacementRamseyExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        e = self.cfg.expt
        prog, avgi, avgq = _run(self.soccfg, self.cfg, self.im[self.cfg.aliases.soc], progress)
        self.prog = prog
        avgi, avgq = avgi[0][-1], avgq[0][-1]
        I, Q = prog.collect_shots()
        self.data = dict(xpts=e.start + e.step * np.arange(e.expts), avgi=avgi, avgq=avgq,
                         amps=np.abs(avgi + 1j * avgq), phases=np.angle(avgi + 1j * avgq),
                         idata=v1_shot_order(I), qdata=v1_shot_order(Q))
        return self.data


def _copy_cfg(cfg):
    """deepcopy as v1, but share the dataset objects (they hold file handles / caches)."""
    st = cfg.device.storage
    keep = {k: st[k] for k in list(st.keys()) if str(k).startswith("_")}
    c = AttrDict(deepcopy({k: v for k, v in cfg.items() if k != "device"}))
    dev = deepcopy({k: v for k, v in cfg.device.items() if k != "storage"})
    dev["storage"] = deepcopy({k: v for k, v in st.items() if not str(k).startswith("_")})
    c.device = AttrDict(dev)
    c.device.storage.update(keep)
    return c


class CavityDisplacementGainSweepExperiment(_V1GainSweep):
    def acquire(self, progress=False, debug=False):
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        e = self.cfg.expt
        gains = np.array([e.gain_start + i * e.gain_step for i in range(e.gain_expts)])
        n = int(e.expts)
        shape = (len(gains), n)
        data = {"gain_list": gains, "xpts": np.zeros(shape)}
        for s in ("g", "e"):
            for k in ("avgi", "avgq", "amps", "phases"):
                data[f"{s}_{k}"] = np.zeros(shape)
        soc = self.im[self.cfg.aliases.soc]
        xpts = e.start + e.step * np.arange(n)
        for i, gain in enumerate(tqdm(gains, disable=not progress)):
            c = _copy_cfg(self.cfg)
            c.expt.disp_gain, c.expt.prep_e_first = int(gain), False
            states = ["g"] + (["e"] if e.get("do_g_and_e", False) else [])
            for s in states:
                c.expt.prep_e_first = s == "e"
                prog, avgi, avgq = _run(self.soccfg, c, soc)
                self.prog = prog
                ai, aq = avgi[0][0], avgq[0][0]                 # v1: the first read (see docstring)
                if s == "g":
                    data["xpts"][i] = xpts
                data[f"{s}_avgi"][i], data[f"{s}_avgq"][i] = ai, aq
                data[f"{s}_amps"][i], data[f"{s}_phases"][i] = np.abs(ai + 1j * aq), np.angle(ai + 1j * aq)
        self.data = data
        return data
