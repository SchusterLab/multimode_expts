"""Flux-driven sideband amplitude sweep on tProc v2. v1: experiments/qsim/sideband_amplitude_sweep.py (analyze and
display inherited).

SidebandAmplitudeSweepProgram: reset_and_sync, [active reset], [prepulse: pre_sweep_pulse, a raw table], the flux
pulse through custom_pulse (prefix 'flux': flux_drive[1] MHz, or `freq`; gain `gain` DAC; plateau flux_drive[3] us,
or `length`; phase 0; flux_low or flux_high by flux_drive[0] 'low' / 'high'; flat_top with device.storage.ramp_sigma,
6 sigma on the flux lines), sync, [postpulse: post_sweep_pulse], 50 ns, measure_wrapper.
SidebandAmplitudeSweepExperiment.acquire: as v1, one program per gain start + step * k (Python loop); per point
avgi/avgq of the last read (after any active-reset lanes), amps the mean |I + iQ| over every shot and read; with
update_post_pulse_phase = [True, f] the phase of the last post_sweep_pulse row is set to length * f * 360 deg first.

Deviations from v1 (and v1 behaviour kept although it looks wrong)
-----------------------------------------------------------------
* v1's acquire expanded scalar cfg entries into per-qubit lists; the pinned / labdev cfg has lists already.
* Kept from v1: `freq` / `length` in expt overwrite cfg.expt.flux_drive[1] / [3] in place; amps is the mean of
  |I + iQ| over every shot and read of the point (reset reads included), not |avgi + i avgq|; idata/qdata are kept
  only with active_reset; update_post_pulse_phase reads cfg.expt.length (KeyError without it, as v1's
  AttributeError) and is required in cfg.expt; the flux pulse is played even at gain 0.
* Kept from v1: display() plots the gains times 1000 as "ns" (v1 copied the length-Rabi plot) and labels the figure
  with flux_drive[2], which this experiment does not set.
"""
from __future__ import annotations

import numpy as np
from tqdm import tqdm

from experiments.MM_base import MM_base
from experiments.qsim import sideband_amplitude_sweep as _v1
from mmlab.base import MMProgramV2


class SidebandAmplitudeSweepProgram(MMProgramV2):
    def _initialize(self, cfg):
        e, q = self.cfg.expt, self.cfg.expt.qubits[0]
        self.MM_base_initialize()
        side = e.flux_drive[0]
        if side == "low":
            self.rf_ch = self.cfg.hw.soc.dacs.flux_low.ch
        elif side == "high":
            self.rf_ch = self.cfg.hw.soc.dacs.flux_high.ch
        else:
            raise ValueError(f"Invalid flux drive option {side}. Must be 'low' or 'high'.")
        if "freq" in e:
            e.flux_drive[1] = e.freq
        if "length" in e:
            e.flux_drive[3] = e.length
        self.test_pulse_str = [[e.flux_drive[1]], [e.gain], [e.flux_drive[3]], [0], [self.rf_ch[q]], ["flat_top"],
                               [self.cfg.device.storage.ramp_sigma]]

    def _body(self, cfg):
        e = self.cfg.expt
        self.reset_and_sync()
        if e.active_reset:
            self.active_reset(**MM_base.get_active_reset_params(self.cfg))
        if e.prepulse:
            self.custom_pulse(self.cfg, e.pre_sweep_pulse, prefix="pre")
        self.custom_pulse(self.cfg, self.test_pulse_str, prefix="flux")
        self.delay_auto()
        if e.postpulse:
            self.custom_pulse(self.cfg, e.post_sweep_pulse, prefix="post")
        self.delay_auto(0.05)
        self.measure_wrapper()


class SidebandAmplitudeSweepExperiment(_v1.SidebandAmplitudeSweepExperiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        gains = e["start"] + e["step"] * np.arange(e["expts"])
        data = {"xpts": [], "idata": [], "qdata": [], "avgi": [], "avgq": [], "amps": []}
        for gain in tqdm(gains, disable=not progress):
            if e.update_post_pulse_phase[0]:
                e.post_sweep_pulse[3][-1] = e.length * e.update_post_pulse_phase[1] * 360
            e.gain = gain
            prog = SidebandAmplitudeSweepProgram(soccfg=self.soccfg, cfg=self.cfg)
            self.prog = prog
            avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc])
            i_shots, q_shots = prog.collect_shots()
            idata, qdata = i_shots.ravel(), q_shots.ravel()     # v1 di_buf order: shot by shot, reads within a shot
            data["xpts"].append(gain)
            data["avgi"].append(avgi[0][-1])
            data["avgq"].append(avgq[0][-1])
            data["amps"].append(np.mean(np.abs(idata + 1j * qdata)))
            if e.active_reset:
                data["idata"].append(idata)
                data["qdata"].append(qdata)
        for k, a in data.items():
            data[k] = np.array(a)
        self.data = data
        return data
