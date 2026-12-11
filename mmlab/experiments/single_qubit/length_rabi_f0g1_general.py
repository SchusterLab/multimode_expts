"""f0-g1 sideband length Rabi on tProc v2. v1: experiments/single_qubit/length_rabi_f0g1_general.py (analysis and
display inherited).

Sweep: the flat-top length of the sideband pulse (`sideband` line, freq `freq`, gain `gain` in DAC units, ramp sigma
device.manipulate.ramp_sigma), `start` + `step` * k (us), one program per point in a Python loop, as in v1.
Same sequence: phase reset, [active reset], [prepulse], [pi_ge], [pi_ef], (2 err_amp_reps + 1) sideband pulses,
[pi_ge_after], [man reset], 0.05 us, measure.
As in v1 (kept, looks wrong): `pi_ge_after` plays the ef pi pulse, not the ge one; `pi_ef_after` is not used.
Not ported: normalize=True (v1 normalize_calib runs v1 programs); v1's acquire() expanding scalar cfg entries into
per-qubit lists (the pinned / labdev cfg has lists already).
"""
from __future__ import annotations

import numpy as np
from tqdm import tqdm

from experiments.MM_base import MM_base
from experiments.single_qubit.length_rabi_f0g1_general import LengthRabiGeneralF0g1Experiment as _V1Experiment
from mmlab.base import MMProgramV2


class LengthRabiF0g1GeneralProgram(MMProgramV2):
    def _initialize(self, cfg):
        self.MM_base_initialize()
        e = cfg.expt
        self.drive_freq = e.freq
        self.test_pulse_str = [[self.drive_freq], [e.gain], [e.length_placeholder], [0],
                               [self._ch(self.f0g1_ch)], ["flat_top"], [cfg.device.manipulate.ramp_sigma]]

    def _body(self, cfg):
        e, qch = cfg.expt, self._ch(self.qubit_chs)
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
        for _ in range(2 * e.err_amp_reps + 1):
            if e.length_placeholder > 0:
                self.custom_pulse(cfg, self.test_pulse_str, prefix="pi_test_ramp")
                self.delay_auto()
        if e.pi_ge_after:
            self.pulse(ch=qch, name="pi_qubit_ef", t=0)     # v1 plays pi_ef here
            self.delay_auto()
        if e.swap_lossy:
            self.man_reset(man_idx=e.check_man_reset[1])
            self.delay_auto()
        self.delay_auto(0.05)
        self.measure_wrapper()


class LengthRabiGeneralF0g1Experiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        if e.normalize:
            raise NotImplementedError("normalize=True runs the v1 normalize_calib programs; not ported")
        lengths = e.start + e.step * np.arange(e.expts)
        data = {"xpts": [], "idata": [], "qdata": [], "avgi": [], "avgq": []}
        for length in tqdm(lengths, disable=not progress):
            e.length_placeholder = float(length)
            prog = LengthRabiF0g1GeneralProgram(soccfg=self.soccfg, cfg=self.cfg)
            self.prog = prog
            avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc])
            data["xpts"].append(length)
            data["avgi"].append(avgi[0][-1])      # readout 0, last read (after any reset lanes)
            data["avgq"].append(avgq[0][-1])
            if e.active_reset or e.check_man_reset[0]:
                i_shots, q_shots = prog.collect_shots()
                data["idata"].append(i_shots.ravel())    # v1 di_buf order: shot by shot, reads within a shot
                data["qdata"].append(q_shots.ravel())
        for k, a in data.items():
            data[k] = np.array(a)
        self.data = data
        return data
