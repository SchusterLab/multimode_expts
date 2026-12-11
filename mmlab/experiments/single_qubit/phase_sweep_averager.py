"""Phase sweep, one program per phase, on tProc v2. v1: experiments/single_qubit/phase_sweep_averager.py (analyze and
display inherited).

Sweep: phase_update = phase_start + phase_step * k for k < expts, one program per point (a Python loop, as v1).
Sequence as v1: phase reset, [prepulse], [phase reset again if post_prepulse_reset], ge pi/2 (phase 0), [ef pi if
piEF] back to back, [mid_sweep_pulse x reps_middlepulse], [ef pi if piEF], ge pi/2 at phase
180 + phase_update + zz_phase * reps_middlepulse (the zz term only with middlepulse), sync, [postpulse], 5 v1 tProc
cycles, readout, relax_delay. Frequencies f_ge_idle / f_ef_idle, pulses as in the phase_sweep port (same helpers, same
v1 line codes for the tables).

Kept from v1 although it looks wrong: as phase_sweep (pulses at t='auto' with no sync before, so a mid pulse on
another line overlaps the opening pi/2; f_ge_idle / f_ef_idle required). xpts are the phase_update values; the
inherited display labels them "Wait Time [us]" (v1).
Deviations: as phase_sweep (storage line not phase-reset, base reset timing, readout window without the extra cycle,
all lines declared). normalize=True is not ported.
"""
from __future__ import annotations

import numpy as np
from tqdm import tqdm

from experiments.single_qubit.phase_sweep_averager import PhaseSweepAveragerExperiment as _V1Experiment
from mmlab import hw as HW
from mmlab.experiments.single_qubit._coded_pulses import PHASE_SWEEP_CODES, play_coded_table
from mmlab.experiments.single_qubit.phase_sweep import PhaseSweepBase


class PhaseSweepAveragerProgram(PhaseSweepBase):
    def _initialize(self, cfg):
        self.MM_base_initialize()
        e = cfg.expt
        self._declare_phase_sweep_pulses(cfg)
        vz = float(e.zz_phase) * int(e.reps_middlepulse) if e.middlepulse else 0.0
        self.final_phase = 180 + float(e.phase_update) + vz
        self._closing_hpi(cfg, "hpi_qubit_final", self.final_phase % 360)
        self.delay_auto(200 / HW.V1_TPROC_MHZ)                        # v1 sync_all(200)

    def _body(self, cfg):
        e, qch = cfg.expt, self._ch(self.qubit_chs)
        self.reset_and_sync()
        if e.prepulse:
            play_coded_table(self, e.pre_sweep_pulse, PHASE_SWEEP_CODES, "pre_")
        if e.post_prepulse_reset:
            self.reset_and_sync()
        self.pulse(ch=qch, name="hpi_qubit", t="auto")
        if e.piEF:
            self.pulse(ch=qch, name="pief_qubit", t="auto")
        if e.middlepulse:
            for i in range(int(e.reps_middlepulse)):
                play_coded_table(self, e.mid_sweep_pulse, PHASE_SWEEP_CODES, f"mid{i}_")
        if e.piEF:
            self.pulse(ch=qch, name="pief_qubit", t="auto")
        self.pulse(ch=qch, name="hpi_qubit_final", t="auto")
        self.delay_auto()
        if e.postpulse:
            play_coded_table(self, e.post_sweep_pulse, PHASE_SWEEP_CODES, "post_")
        self._measure_v1(cfg)


class PhaseSweepAveragerExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        if e.get("normalize"):
            raise NotImplementedError("normalize=True runs the v1 normalize_calib programs; not ported")
        data = {"xpts": [], "avgi": [], "avgq": [], "amps": [], "phases": []}
        for phase_update in tqdm(e.phase_start + e.phase_step * np.arange(e.expts), disable=not progress):
            e.phase_update = float(phase_update)
            prog = PhaseSweepAveragerProgram(soccfg=self.soccfg, cfg=self.cfg)
            self.prog = prog
            avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc])
            avgi, avgq = avgi[0][0], avgq[0][0]
            data["xpts"].append(phase_update)
            data["avgi"].append(avgi)
            data["avgq"].append(avgq)
            data["amps"].append(np.abs(avgi + 1j * avgq))
            data["phases"].append(np.angle(avgi + 1j * avgq))
        self.data = {k: np.array(a) for k, a in data.items()}
        return self.data
