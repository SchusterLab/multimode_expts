"""Single-shot fidelity against readout gain on tProc v2. v1: experiments/single_qubit/single_shot_gain_sweep.py
(analyze, display, save_data inherited).

Ported: SingleShotGainSweepExperiment. As v1, a Python loop over gains = linspace(gain_start, gain_stop, gain_npts):
device.readout.gain = [int(gain)], then the single-shot histogram programs (g, [e unless check_e=False], [f with
check_f]) and the v1 Histogram analysis per point (fids[0], thresholds[0], angle; contrast = median(Ie_rot or Ie) -
median(Ig_rot or Ig)). The programs are mmlab single_shot's v2 HistogramProgram (same sequence as v1); shots are flat
per read in time order, as v1's collect_shots. expt.readout_freq / readout_length override the readout first, as v1.

Kept from v1: cfg.copy() is shallow, so every state's program is built from the same cfg.expt (pulse_e / pulse_f are
set just before each program is built, as v1); after acquire, cfg.expt keeps the last state's flags and
device.readout.gain the last gain, as v1.
Deviations: none intended. v1 thresholds are not valid on the v2 readout (docs/labdev/port.md, item 1): this is the
experiment that measures them.
"""
from __future__ import annotations

import numpy as np
from tqdm import tqdm

from slab import AttrDict
from experiments.MM_base import MM_base
from experiments.single_qubit.single_shot_gain_sweep import SingleShotGainSweepExperiment as _V1Experiment
from fitting.fit_display_classes import Histogram
from mmlab.experiments.single_qubit.single_shot import HistogramProgram


class SingleShotGainSweepExperiment(_V1Experiment):
    def _shots(self, cfg):
        prog = HistogramProgram(soccfg=self.soccfg, cfg=cfg)
        prog.acquire_iq(self.im[self.cfg.aliases.soc])
        return prog, prog.collect_shots()

    def acquire(self, progress=False, debug=False):
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        e = self.cfg.expt
        if hasattr(e, "readout_freq"):
            self.cfg.device.readout.frequency = [e.readout_freq]
        if hasattr(e, "readout_length"):
            self.cfg.device.readout.readout_length = [e.readout_length]
        read_num = 1
        if e.active_reset:
            read_num += MM_base.active_reset_read_num(**MM_base.get_active_reset_params(self.cfg))
        gains = np.linspace(e.gain_start, e.gain_stop, e.gain_npts)
        print(f"[GainSweep] gains array: {gains}")
        check_e, check_f = e.get("check_e", True), e.get("check_f", False)
        data = {"xpts": [], "fids": [], "contrast": [], "thresholds": [], "angle": []}
        for gain in tqdm(gains, disable=not progress, desc="Gain sweep"):
            self.cfg.device.readout.gain = [int(gain)]
            shot = {}
            states = [("g", False, False)] + ([("e", True, False)] if check_e else []) + \
                     ([("f", True, True)] if check_f else [])
            for s, pe, pf in states:
                cfg = AttrDict(self.cfg.copy())
                cfg.expt.pulse_e, cfg.expt.pulse_f = pe, pf
                prog, (shot[f"I{s}"], shot[f"Q{s}"]) = self._shots(cfg)
            self.prog = prog
            hist = Histogram(data=shot, verbose=False, config=self.cfg, readout_per_round=read_num)
            hist.analyze(plot=False)
            contrast = np.median(shot.get("Ie_rot", shot.get("Ie", [0]))) - \
                np.median(shot.get("Ig_rot", shot.get("Ig", [0])))
            data["xpts"].append(gain)
            data["fids"].append(hist.results["fids"][0])
            data["contrast"].append(contrast)
            data["thresholds"].append(hist.results["thresholds"][0])
            data["angle"].append(hist.results["angle"])
        self.data = {k: np.array(v) for k, v in data.items()}
        return self.data
