"""Sideband T1 (prepulse, idle, postpulse) on tProc v2. v1: experiments/single_qubit/sideband_t1_general.py (analysis
and display inherited).

Sweep: the idle time between prepulse and postpulse, `start` + `step` * k (us), one program per point in a Python
loop, as v1; not played for a time <= 0. v1 waited sync_all(us2cycles(t)), tProc cycles (430.08 MHz), so there is no
clock error; v2 waits t rounded to its own 399.36 MHz cycle.
Sequence as v1: [active reset], [prepulse, sync], [idle], [postpulse, sync], sync, 50 ns, readout, relax_delay.
No phase reset (v1 has none).

Deviations: v1's initialize() did not call MM_base_initialize (it set up the lines and pulses itself, including
unused pi_test_ramp / pi_qubit_ef waveforms); here the base declares every line and the standard pulses. v1
acquire() expanded scalar cfg entries into per-qubit lists; the pinned / labdev cfg has lists already.
"""
from __future__ import annotations

import numpy as np
from tqdm import tqdm

from experiments.MM_base import MM_base
from experiments.single_qubit.sideband_t1_general import SidebandT1GeneralExperiment as _V1Experiment
from mmlab.base import MMProgramV2


class SidebandT1GeneralProgram(MMProgramV2):
    def _initialize(self, cfg):
        self.MM_base_initialize()

    def _body(self, cfg):
        e, q = cfg.expt, self.qubits[0]
        if e.active_reset:
            self.active_reset(**MM_base.get_active_reset_params(cfg))
        if e.prepulse:
            self.custom_pulse(cfg, e.pre_sweep_pulse, prefix="pre")
            self.delay_auto()
        if e.length_placeholder > 0:
            self.delay_auto(float(e.length_placeholder))
        if e.postpulse:
            self.custom_pulse(cfg, e.post_sweep_pulse, prefix="post")
            self.delay_auto()
        self.delay_auto(0.05)
        self._readout(q)
        self.wait_auto()
        self.delay_auto(float(cfg.device.readout.relax_delay[q]))


class SidebandT1GeneralExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        lengths = e.start + e.step * np.arange(e.expts)
        data = {"xpts": [], "avgi": [], "avgq": [], "amps": [], "phases": []}
        for length in tqdm(lengths, disable=not progress):
            e.length_placeholder = float(length)
            prog = SidebandT1GeneralProgram(soccfg=self.soccfg, cfg=self.cfg)
            self.prog = prog
            avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc])
            avgi, avgq = avgi[0][-1], avgq[0][-1]           # readout 0, last read (after any reset lanes)
            data["xpts"].append(length)
            data["avgi"].append(avgi)
            data["avgq"].append(avgq)
            data["amps"].append(np.abs(avgi + 1j * avgq))
            data["phases"].append(np.angle(avgi + 1j * avgq))
        for k, a in data.items():
            data[k] = np.array(a)
        self.data = data
        return data
