"""Pulse-probe qubit spectroscopy, the NDAverager variant, on tProc v2. v1:
experiments/single_qubit/pulse_probe_spectroscopy_nd.py (analyze and display inherited).

Ported: PulseProbeSpectroscopyNDProgram, PulseProbeSpectroscopyNDExperiment. In v1 this was the cross-check of
MMNDAveragerProgram against the MMRAveragerProgram version; on v2 both are the same hardware loop, so the port is the
same program as mmlab pulse_probe_spectroscopy without its prepulse and without v1's synci(200) (this one has
sync_all(0.2 us)).

Sweep: the probe frequency, `start` + `step` * k MHz (one loop). Probe: flat_top on the qubit line, Gaussian ramps of
`sigma` (4 sigma), plateau `length`, gain `gain` (DAC). Sequence as v1: probe, measure_wrapper. No prepulse, no
active reset (v1 has neither). xpts = start + step * k (v1: the ND sweep's points, the same values).
Deviations: none intended. Reps run outermost (v2).
"""
from __future__ import annotations

import numpy as np
from qick.asm_v2 import QickSweep1D

from experiments.single_qubit.pulse_probe_spectroscopy_nd import PulseProbeSpectroscopyNDExperiment as _V1Experiment
from mmlab.base import MMProgramV2
from mmlab.experiments.single_qubit._sweeps import v1_sync_us


class PulseProbeSpectroscopyNDProgram(MMProgramV2):
    def _initialize(self, cfg):
        self.MM_base_initialize()
        e, qch = cfg.expt, self._ch(self.qubit_chs)
        n = int(e.expts)
        self.add_loop("freq", n)
        self.add_pulse(ch=qch, name="probe_nd", style="flat_top", envelope=self._gauss_env(qch, float(e.sigma), 4),
                       freq=QickSweep1D("freq", float(e.start), float(e.start) + float(e.step) * (n - 1)), phase=0,
                       gain=self.g(e.gain, qch), length=float(e.length))
        self.delay_auto(v1_sync_us(0.2))                                        # v1 sync_all(us2cycles(0.2))

    def _body(self, cfg):
        self.pulse(ch=self._ch(self.qubit_chs), name="probe_nd", t=0)
        self.measure_wrapper()


class PulseProbeSpectroscopyNDExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        e = self.cfg.expt
        prog = PulseProbeSpectroscopyNDProgram(soccfg=self.soccfg, cfg=self.cfg)
        self.prog = prog
        avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc], progress=progress)
        avgi, avgq = np.asarray(avgi[0][-1]), np.asarray(avgq[0][-1])
        xpts = float(e.start) + float(e.step) * np.arange(int(e.expts))
        self.data = {"xpts": xpts, "avgi": avgi, "avgq": avgq, "amps": np.abs(avgi + 1j * avgq),
                     "phases": np.angle(avgi + 1j * avgq)}
        return self.data
