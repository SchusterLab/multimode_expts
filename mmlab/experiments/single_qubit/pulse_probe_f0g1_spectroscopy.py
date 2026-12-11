"""f0-g1 pulse-probe spectroscopy on tProc v2. v1: experiments/single_qubit/pulse_probe_f0g1_spectroscopy.py (analysis
and display inherited).

Sweep: the frequency of a const probe on the `sideband` line (gain `gain` DAC units, length `length` us),
`start` + `step` * k MHz for k < `expts`, as one hardware loop. Same sequence as v1: [prepulse], [qubit_f: pi_ge then
pi_ef back to back on the qubit line], the probe, 0.05 us, readout, relax_delay (v1 measure(): no 10-cycle sync).
As in v1 (kept, looks wrong): with qubit_f the probe is not synced after the qubit pulses; it starts with pi_ge.
active_reset=True is refused: the v1 program never plays it (v1 only counted its reads, which then did not match).
Not ported: PulseProbeEFPowerSweepSpectroscopyExperiment (runs the ef program) and
PulseProbeF0g1SpectroscopyFluxSweepExperiment (Yokogawa sweep).
"""
from __future__ import annotations

import numpy as np
from qick.asm_v2 import QickSweep1D

from experiments.single_qubit.pulse_probe_f0g1_spectroscopy import PulseProbeF0g1SpectroscopyExperiment as _V1Experiment
from mmlab.base import MMProgramV2


class PulseProbeF0g1SpectroscopyProgram(MMProgramV2):
    def _initialize(self, cfg):
        self.MM_base_initialize()
        e = cfg.expt
        self.add_loop("freq", int(e.expts))
        self.add_pulse(ch=self._ch(self.f0g1_ch), name="f0g1_probe", style="const",
                       freq=QickSweep1D("freq", e.start, e.start + e.step * (e.expts - 1)), phase=0,
                       gain=self.g(e.gain, self._ch(self.f0g1_ch)), length=float(e.length))

    def _body(self, cfg):
        e, q, qch = cfg.expt, self.qubits[0], self._ch(self.qubit_chs)
        self.delay_auto()
        if e.prepulse:
            self.custom_pulse(cfg, e.pre_sweep_pulse, prefix="pre_ar_")
        if e.qubit_f:
            self.pulse(ch=qch, name="pi_qubit_ge", t=0)
            self.pulse(ch=qch, name="pi_qubit_ef", t="auto")
        self.pulse(ch=self._ch(self.f0g1_ch), name="f0g1_probe", t=0)
        self.delay_auto(0.05)
        self._readout(q)
        self.wait_auto()
        self.delay_auto(float(cfg.device.readout.relax_delay[q]))


class PulseProbeF0g1SpectroscopyExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        if e.get("active_reset", False):
            raise NotImplementedError("active_reset: the v1 program has no active reset (only the read count)")
        prog = PulseProbeF0g1SpectroscopyProgram(soccfg=self.soccfg, cfg=self.cfg)
        self.prog = prog
        avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc], progress=progress)
        avgi, avgq = avgi[0][-1], avgq[0][-1]
        xpts = e.start + e.step * np.arange(e.expts)
        self.data = dict(xpts=xpts, avgi=avgi, avgq=avgq, amps=np.abs(avgi + 1j * avgq), phases=np.angle(avgi + 1j * avgq))
        return self.data
