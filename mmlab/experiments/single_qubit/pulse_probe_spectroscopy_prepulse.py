"""Pulse-probe (qubit) spectroscopy after a prepulse table, tProc v2. v1:
experiments/single_qubit/pulse_probe_spectroscopy_prepulse.py (analysis and display inherited).

Ported: PulseProbePrePulseSpectroscopyProgram, PulseProbePrePulseSpectroscopyExperiment. Not ported:
PulseProbeVoltSweepSpectroscopyExperiment (drives a `dc_instr` given to its constructor; which instrument is not
known, and peripherals must go through the station), as for pulse_probe_spectroscopy.

Sweep: the probe frequency, `start` + `step` * k (MHz), one hardware loop (v1: a frequency register).
Probe: flat_top on the qubit line, 4-sigma Gaussian ramps of `sigma`, plateau `length`, gain `gain` (DAC), phase 0.
Sequence as v1: sync, [prepulse rows, each followed by a sync], probe, 0.05 us, readout (v1 measure(): no 10-cycle
sync), relax_delay. The prepulse table uses the OLD line codes (row 4: 1 flux_low, 2 qubit, 3 flux_high, 4 storage_in,
5 sideband, 6 manipulate_in), not generator indices as MM_base.custom_pulse: shapes 'gaussian' (4 sigma),
'flat_top' (4-sigma ramps, also on the flux / sideband / manipulate lines, where custom_pulse uses 6), else const.

Not ported (raise): ECD_prepulse (v1 uses an undefined index `ii` and add_gauss_ecd_specific, which nothing defines: it
cannot run); wait_qubit (v1 reads device.qubit.cycles_add_to_R, which no config has); storage_in rows (no port on the
v2 image). Deviations: MMProgramV2 (declares every line; readout length without v1's +1 cycle); v1's acquire()
reduced the config lists to the qubit's scalars, the v2 base indexes the lists itself.
"""
from __future__ import annotations

import numpy as np
from qick.asm_v2 import QickSweep1D

from experiments.single_qubit.pulse_probe_spectroscopy_prepulse import (
    PulseProbePrePulseSpectroscopyExperiment as _V1Experiment)
from mmlab import hw as HW
from mmlab.base import MMProgramV2
from mmlab.experiments.single_qubit._v1_small import measure_v1, play_v1_role_table


class PulseProbePrePulseSpectroscopyProgram(MMProgramV2):
    def _initialize(self, cfg):
        e = cfg.expt
        if "qubits" not in e:
            e.qubits = [e.get("qubit", 0)]
        if e.get("ECD_prepulse"):
            raise NotImplementedError("ECD_prepulse: v1 uses an undefined index and add_gauss_ecd_specific; it cannot run")
        if e.get("wait_qubit"):
            raise ValueError("wait_qubit: v1 waits device.qubit.cycles_add_to_R, which no config has")
        self.MM_base_initialize()
        qch = self._ch(self.qubit_chs)
        self.add_loop("freq", int(e.expts))
        self.add_pulse(ch=qch, name="probe", style="flat_top", envelope=self._gauss_env(qch, float(e.sigma), 4),
                       freq=QickSweep1D("freq", e.start, e.start + e.step * (e.expts - 1)), phase=0,
                       gain=self.g(e.gain, qch), length=float(e.length))
        self.delay_auto(200 / HW.V1_TPROC_MHZ)            # v1 synci(200)

    def _body(self, cfg):
        e = cfg.expt
        self.delay_auto()
        if e.prepulse:
            play_v1_role_table(self, e.pre_sweep_pulse, prefix="pre", shapes=True)
        self.pulse(ch=self._ch(self.qubit_chs), name="probe", t=0)
        self.delay_auto(0.05)
        measure_v1(self, self.qubits[0])


class PulseProbePrePulseSpectroscopyExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        prog = PulseProbePrePulseSpectroscopyProgram(soccfg=self.soccfg, cfg=self.cfg)
        self.prog = prog
        avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc], progress=progress)
        avgi, avgq = avgi[0][0], avgq[0][0]
        self.data = dict(xpts=e.start + e.step * np.arange(e.expts), avgi=avgi, avgq=avgq,
                         amps=np.abs(avgi + 1j * avgq), phases=np.angle(avgi + 1j * avgq))
        return self.data
