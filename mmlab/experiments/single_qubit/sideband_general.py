"""Sideband (RF flux) length Rabi on tProc v2. v1: experiments/single_qubit/sideband_general.py (analysis and display
inherited).

Sweep: the flat-top length of the flux pulse, `start` + `step` * k (us), one program per point in a Python loop, as
v1. Flux pulse: through custom_pulse (as v1), on flux_low or flux_high (`flux_drive[0]` 'low' / 'high'), freq
`flux_drive[1]` (or `freq`), gain `flux_drive[2]` (or `gain`), phase 0, ramps device.storage.ramp_sigma (6 sigma on
the flux lines, as v1's custom_pulse); not played for a length <= 0.
Sequence as v1: reset_and_sync, [active reset], [prepulse], [flux pulse], sync, [postpulse], 50 ns, measure_wrapper.
`update_post_pulse_phase` = [True, f]: before each point the phase of the last post_sweep_pulse row is set to
length * f * 360 deg (v1 writes it into cfg.expt.post_sweep_pulse, kept).

Kept from v1: `freq` / `gain` in expt overwrite cfg.expt.flux_drive[1] / [2] in place (v1 analysis reads
flux_drive[2]); amps is the mean of |I + iQ| over every shot and every read of the point (reset reads included),
not |avgi + i avgq|; idata/qdata are kept only with active_reset.
Deviations: v1 acquire() expanded scalar cfg entries into per-qubit lists; the pinned / labdev cfg has lists already.
"""
from __future__ import annotations

import numpy as np
from tqdm import tqdm

from experiments.MM_base import MM_base
from experiments.single_qubit.sideband_general import SidebandGeneralExperiment as _V1Experiment
from mmlab.base import MMProgramV2


class SidebandGeneralProgram(MMProgramV2):
    def _initialize(self, cfg):
        self.MM_base_initialize()
        e, q = cfg.expt, self.qubits[0]
        side = e.flux_drive[0]
        if side == "low":
            rf_ch = cfg.hw.soc.dacs.flux_low.ch
        elif side == "high":
            rf_ch = cfg.hw.soc.dacs.flux_high.ch
        else:
            raise ValueError(f"Invalid flux drive option {side}. Must be 'low' or 'high'.")
        if "freq" in e:
            e.flux_drive[1] = e.freq
        if "gain" in e:
            e.flux_drive[2] = e.gain
        self.test_pulse_str = [[e.flux_drive[1]], [e.flux_drive[2]], [e.length_placeholder], [0], [rf_ch[q]],
                               ["flat_top"], [cfg.device.storage.ramp_sigma]]

    def _body(self, cfg):
        e = cfg.expt
        self.reset_and_sync()
        if e.active_reset:
            self.active_reset(**MM_base.get_active_reset_params(cfg))
        if e.prepulse:
            self.custom_pulse(cfg, e.pre_sweep_pulse, prefix="pre")
        if e.length_placeholder > 0:
            self.custom_pulse(cfg, self.test_pulse_str, prefix="flux")
        self.delay_auto()
        if e.postpulse:
            self.custom_pulse(cfg, e.post_sweep_pulse, prefix="post")
        self.delay_auto(0.05)
        self.measure_wrapper()


class SidebandGeneralExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        lengths = e.start + e.step * np.arange(e.expts)
        data = {"xpts": [], "idata": [], "qdata": [], "avgi": [], "avgq": [], "amps": []}
        for length in tqdm(lengths, disable=not progress):
            if e.update_post_pulse_phase[0]:
                e.post_sweep_pulse[3][-1] = length * e.update_post_pulse_phase[1] * 360
            e.length_placeholder = float(length)
            prog = SidebandGeneralProgram(soccfg=self.soccfg, cfg=self.cfg)
            self.prog = prog
            avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc])
            i_shots, q_shots = prog.collect_shots()
            idata, qdata = i_shots.ravel(), q_shots.ravel()     # v1 di_buf order: shot by shot, reads within a shot
            data["xpts"].append(length)
            data["avgi"].append(avgi[0][-1])                    # readout 0, last read (after any reset lanes)
            data["avgq"].append(avgq[0][-1])
            data["amps"].append(np.mean(np.abs(idata + 1j * qdata)))
            if e.active_reset:
                data["idata"].append(idata)
                data["qdata"].append(qdata)
        for k, a in data.items():
            data[k] = np.array(a)
        self.data = data
        return data
