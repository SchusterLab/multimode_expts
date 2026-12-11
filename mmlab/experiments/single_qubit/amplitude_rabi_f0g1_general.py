"""f0-g1 sideband amplitude Rabi on tProc v2. v1: experiments/single_qubit/amplitude_rabi_f0g1_general.py (analysis and
display inherited).

Sweep: the gain of the sideband pulse, `start` + `step` * k (DAC units, cast to int as v1), one program per point in a
Python loop, as v1. Sideband pulse: flat_top on the `sideband` line at `freq`, Gaussian ramps of `ramp_sigma` (6 sigma
long), plateau `length`, phase 0. Sequence as v1: phase reset, [active reset], [prepulse], sync, [pi_ge, sync],
[pi_ef, sync], (2 err_amp_reps + 1) x (sideband pulse, sync) if length > 0, [pi_ef_after: ef pi, sync],
[swap_lossy: man_reset(check_man_reset[1]), sync], 0.05 us, readout (v1 measure(): no 10-cycle sync), relax_delay.
Data as v1: xpts, avgi, avgq (last read); idata / qdata (every read of every shot, v1 order) only with active_reset or
check_man_reset[0].

v1 clock bug (kept by default, report): v1 wrote the plateau length and the ramp sigma with us2cycles() without
gen_ch, i.e. in 430.08 MHz tProc cycles, into the sideband generator's registers, which count its 399.36 MHz fabric
cycles: plateau and ramps played ~7.7 % longer than `length` / `ramp_sigma`. The port plays v1's lengths unless
`expt.f0g1_v1_length_clock=False` (mmlab/experiments/qsim/_v1_clock.py). v1's freq2reg(freq) without gen_ch used
gen 0, which is the sideband line: no frequency error.
Kept from v1 although it looks wrong: v1's analyze(fit=True) reads data['amps'], which acquire() never makes (KeyError;
v1's own comment: "don't use, haven't adapted from length rabi"); with check_man_reset[0] v1 told acquire() there was one
read per shot even with active reset (its averages were then mixed across reads); here avgi/avgq are the last read.
Not ported (raise): use_arb_waveform (v1 calls add_flat_top_gauss, which neither qick nor MM_base defines);
normalize=True (v1 normalize_calib runs v1 programs).
Deviations: MMProgramV2 (declares all lines, readout length without v1's +1 cycle); reps run outermost (v2), shots
returned in v1 order.
"""
from __future__ import annotations

import numpy as np
from tqdm import tqdm

from experiments.MM_base import MM_base
from experiments.single_qubit.amplitude_rabi_f0g1_general import AmplitudeRabiGeneralF0g1Experiment as _V1Experiment
from mmlab.base import MMProgramV2
from mmlab.experiments.qsim._v1_clock import v1_length_on_gen_us
from mmlab.experiments.single_qubit._v1_small import measure_v1


class AmplitudeRabiF0g1GeneralProgram(MMProgramV2):
    def _initialize(self, cfg):
        e = cfg.expt
        if e.get("use_arb_waveform"):
            raise NotImplementedError("use_arb_waveform: v1 calls add_flat_top_gauss, which neither qick nor MM_base "
                                      "defines; it cannot run")
        self.MM_base_initialize()
        ch = self._ch(self.f0g1_ch)
        v1 = bool(e.get("f0g1_v1_length_clock", True))
        self.sb_sigma_us = v1_length_on_gen_us(self, float(e.ramp_sigma), ch, v1)
        self.sb_length_us = v1_length_on_gen_us(self, float(e.length), ch, v1)
        self.has_sb = float(e.length) > 0
        if self.has_sb:
            self.add_pulse(ch=ch, name="pi_test", style="flat_top", envelope=self._gauss_env(ch, self.sb_sigma_us, 6),
                           freq=float(e.freq), phase=0, gain=self.g(int(e.amp_placeholder), ch),
                           length=self.sb_length_us)

    def _body(self, cfg):
        e, qch, sch = cfg.expt, self._ch(self.qubit_chs), self._ch(self.f0g1_ch)
        self.reset_and_sync()
        if e.active_reset:
            self.active_reset(**MM_base.get_active_reset_params(cfg))
        if e.prepulse:
            self.custom_pulse(cfg, e.pre_sweep_pulse, prefix="prepulse")
        self.delay_auto()
        if e.pi_ge_before:
            self.pulse(ch=qch, name="pi_qubit_ge", t=0)
            self.delay_auto()
        if e.pi_ef_before:
            self.pulse(ch=qch, name="pi_qubit_ef", t=0)
            self.delay_auto()
        for _ in range(2 * int(e.err_amp_reps) + 1):
            if self.has_sb:
                self.pulse(ch=sch, name="pi_test", t=0)
                self.delay_auto()
        if e.pi_ef_after:
            self.pulse(ch=qch, name="pi_qubit_ef", t=0)
            self.delay_auto()
        if e.swap_lossy:
            self.man_reset(man_idx=e.check_man_reset[1])
            self.delay_auto()
        self.delay_auto(0.05)
        measure_v1(self, self.qubits[0])


class AmplitudeRabiGeneralF0g1Experiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        if e.get("normalize"):
            raise NotImplementedError("normalize=True runs the v1 normalize_calib programs; not ported")
        amps = e.start + e.step * np.arange(e.expts)
        data = {"xpts": [], "idata": [], "qdata": [], "avgi": [], "avgq": []}
        for a in tqdm(amps, disable=not progress):
            e.amp_placeholder = int(a)
            prog = AmplitudeRabiF0g1GeneralProgram(soccfg=self.soccfg, cfg=self.cfg)
            self.prog = prog
            avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc])
            data["xpts"].append(a)
            data["avgi"].append(avgi[0][-1])
            data["avgq"].append(avgq[0][-1])
            if e.active_reset or e.check_man_reset[0]:
                i_shots, q_shots = prog.collect_shots()
                data["idata"].append(i_shots.ravel())
                data["qdata"].append(q_shots.ravel())
        for k, v in data.items():
            data[k] = np.array(v)
        self.data = data
        return data
