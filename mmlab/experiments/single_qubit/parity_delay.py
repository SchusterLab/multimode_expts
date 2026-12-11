"""Parity delay on tProc v2. v1: experiments/single_qubit/parity_delay.py (analysis and display inherited).

Sweep: the wait between the two qubit pi/2 pulses, `start` + `step` * k (us), one program per point in a Python loop,
as in v1. Same sequence: phase reset, [active reset], 0.2 us, [prepulse], parity pulse, measure.
  * parity_fast: hpi (gn-en, fast), a zero-gain const pulse of the wait length, hpi at 180 deg plus the AC-Stark phase
    of the wait, back to back on the qubit line (t='auto', as v1's setup_and_pulse).
  * otherwise: get_parity_str() (mode 1, second phase 0, as v1) with its wait replaced, through custom_pulse.
Not ported: v1's acquire() expanded scalar cfg entries into per-qubit lists; the pinned / labdev cfg has lists already.
"""
from __future__ import annotations

import numpy as np
from tqdm import tqdm

from experiments.MM_base import MM_base
from experiments.single_qubit.parity_delay import ParityDelayExperiment as _V1Experiment
from fitting.fit_display_classes import GeneralFitting
from mmlab.base import MMProgramV2


class ParityDelayProgram(MMProgramV2):
    _pre_selection_filtering = True

    def _initialize(self, cfg):
        self.MM_base_initialize()
        e = cfg.expt
        if e.parity_fast:
            qch = self._ch(self.qubit_chs)
            wait = float(e.length_placeholder)
            mode_index = e.get("man_mode_no", self.qubits[0] + 1) - 1
            stark = cfg.device.manipulate.revival_stark_shift[mode_index]
            theta_2 = (180 + wait * 2 * np.pi * stark * 180 / np.pi) % 360
            env = self._gauss_env(qch, self.hpi_ge_sigma_fast_us, 4)
            self.add_pulse(ch=qch, name="parity_wait", style="const", freq=self.f_ge_hpi_fast, phase=0, gain=0,
                           length=wait)
            self.add_pulse(ch=qch, name="parity_hpi_2", style="arb", envelope=env, freq=self.f_ge_hpi_fast,
                           phase=theta_2, gain=self.g(self.hpi_ge_gain_fast, qch))

    def _body(self, cfg):
        e = cfg.expt
        self.reset_and_sync()
        if e.active_reset:
            self.active_reset(**MM_base.get_active_reset_params(cfg))
        self.delay_auto(0.2)
        if e.prepulse:
            pre = self.get_prepulse_creator(e.pre_sweep_pulse).pulse.tolist() if e.gate_based else e.pre_sweep_pulse
            self.custom_pulse(cfg, pre, prefix="pre_")
        if e.parity_fast:
            qch = self._ch(self.qubit_chs)
            self.pulse(ch=qch, name="hpi_qubit_ge_fast", t=0)
            self.pulse(ch=qch, name="parity_wait", t="auto")
            self.pulse(ch=qch, name="parity_hpi_2", t="auto")
        else:
            parity_str = self.get_parity_str()
            parity_str[1][1] = e.length_placeholder
            self.custom_pulse(cfg, self.get_prepulse_creator(parity_str).pulse.tolist(), prefix="parity")
        self.measure_wrapper()


class ParityDelayExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        lengths = e.start + e.step * np.arange(e.expts)
        data = {"xpts": [], "avgi": [], "avgq": [], "amps": [], "phases": [], "idata": [], "qdata": []}
        for length in tqdm(lengths, disable=not progress):
            e.length_placeholder = float(length)
            prog = ParityDelayProgram(soccfg=self.soccfg, cfg=self.cfg)
            self.prog = prog
            avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc])
            i_shots, q_shots = prog.collect_shots()
            read_num = i_shots.shape[-1]
            idata, qdata = i_shots.ravel(), q_shots.ravel()     # v1 di_buf order: shot by shot, reads within a shot
            data["idata"].append(idata)
            data["qdata"].append(qdata)
            if e.active_reset and e.get("pre_selection_reset", False):
                avgi_val, avgq_val = GeneralFitting.filter_shots_per_point(
                    idata, qdata, read_num, threshold=self.cfg.device.readout.threshold[e.qubits[0]], pre_selection=True)
            else:
                avgi_val, avgq_val = avgi[0][-1], avgq[0][-1]
            data["xpts"].append(length)
            data["avgi"].append(avgi_val)
            data["avgq"].append(avgq_val)
            data["amps"].append(np.abs(avgi_val + 1j * avgq_val))
            data["phases"].append(np.angle(avgi_val + 1j * avgq_val))
        self.data = data
        return data
