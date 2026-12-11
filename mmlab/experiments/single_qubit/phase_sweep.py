"""Phase sweep (ge-ef Ramsey-type phase calibration) on tProc v2. v1: experiments/single_qubit/phase_sweep.py (analyze
and display inherited).

Sweep: the phase of the closing ge pi/2, start + step * k + advance_qubit_phase (degrees) for k < expts, one hardware
loop (v1: a phase register stepped in update(), with advance_qubit_phase added or subtracted by its sign: the same sum).
Sequence as v1: phase reset of the drive lines, [prepulse], ge pi/2 (phase 0) and ef pi back to back on the qubit line,
[mid_sweep_pulse x reps_middlepulse], ef pi and ge pi/2 (swept phase) back to back, sync, [postpulse], 5 v1 tProc
cycles, readout, relax_delay. Qubit frequencies are device.qubit.f_ge_idle / f_ef_idle (v1); pulses: hpi_ge and
pi_ef sigma (4 sigma) and gains. The pre/mid/post tables use v1's line codes (1 flux_low, 2 qubit, 3 flux_high,
4 storage, 5 sideband, 6 manipulate) and v1's own pulse loop (mmlab/experiments/single_qubit/_coded_pulses.py).

Kept from v1 although it looks wrong:
  * the pulses play at t='auto' on their own line with no sync before them: a mid pulse on another line than the qubit
    starts with the opening ge pi/2 (unless a prepulse moved the reference), not after the ef pi;
  * device.qubit.f_ge_idle / f_ef_idle are required; no BF5 config has them (v1 failed with a KeyError): a ValueError
    here, not a fall back to f_ge.
Deviations: the phase reset does not touch the storage line (no port on the v2 image) and waits 10 v2 cycles (base
reset_and_sync); the readout window has no extra cycle (v1 +1); the program declares every line (MM_base_initialize).
normalize=True (v1 normalize_calib runs v1 programs) is not ported. Reps run outermost (v2).
"""
from __future__ import annotations

import numpy as np
from qick.asm_v2 import QickSweep1D

from experiments.single_qubit.phase_sweep import PhaseSweepExperiment as _V1Experiment
from mmlab import hw as HW
from mmlab.base import MMProgramV2
from mmlab.experiments.single_qubit._coded_pulses import PHASE_SWEEP_CODES, play_coded_table


def idle_freqs(cfg, q):
    qb = cfg.device.qubit
    if "f_ge_idle" not in qb or "f_ef_idle" not in qb:
        raise ValueError("device.qubit.f_ge_idle / f_ef_idle are not in this config; the v1 program needs them "
                         "(v1 failed with a KeyError). Add them to the config rather than guessing them.")
    return float(qb.f_ge_idle[q]), float(qb.f_ef_idle[q])


class PhaseSweepBase(MMProgramV2):
    """The pulses shared by the two phase-sweep programs."""

    def _declare_phase_sweep_pulses(self, cfg):
        q, qch = self.qubits[0], self._ch(self.qubit_chs)
        f_ge, f_ef = idle_freqs(cfg, q)
        p = cfg.device.qubit.pulses
        self.ps_f_ge, self.ps_f_ef = f_ge, f_ef
        self.hpi_env = self._gauss_env(qch, float(p.hpi_ge.sigma[q]), 4)
        self.pief_env = self._gauss_env(qch, float(p.pi_ef.sigma[q]), 4)
        self.add_pulse(ch=qch, name="hpi_qubit", style="arb", envelope=self.hpi_env, freq=f_ge, phase=0,
                       gain=self.g(p.hpi_ge.gain[q], qch))
        self.add_pulse(ch=qch, name="pief_qubit", style="arb", envelope=self.pief_env, freq=f_ef, phase=0,
                       gain=self.g(p.pi_ef.gain[q], qch))

    def _closing_hpi(self, cfg, name, phase):
        q, qch = self.qubits[0], self._ch(self.qubit_chs)
        p = cfg.device.qubit.pulses
        self.add_pulse(ch=qch, name=name, style="arb", envelope=self.hpi_env, freq=self.ps_f_ge, phase=phase,
                       gain=self.g(p.hpi_ge.gain[q], qch))

    def _measure_v1(self, cfg):
        """v1: sync_all(5) (v1 tProc cycles), measure(wait=True, syncdelay=relax_delay)."""
        q = self.qubits[0]
        self.delay_auto(5 / HW.V1_TPROC_MHZ)
        self._readout(q)
        self.wait_auto()
        self.delay_auto(float(cfg.device.readout.relax_delay[q]))


class PhaseSweepProgram(PhaseSweepBase):
    def _initialize(self, cfg):
        self.MM_base_initialize()
        e = cfg.expt
        self._declare_phase_sweep_pulses(cfg)
        n, adv = int(e.expts), float(e.advance_qubit_phase)
        self.add_loop("phase", n)
        start = float(e.start) + adv
        self._closing_hpi(cfg, "hpi_qubit_swept", QickSweep1D("phase", start, start + float(e.step) * (n - 1)))
        self.delay_auto(200 / HW.V1_TPROC_MHZ)                        # v1 sync_all(200)

    def _body(self, cfg):
        e, qch = cfg.expt, self._ch(self.qubit_chs)
        self.reset_and_sync()
        if e.prepulse:
            play_coded_table(self, e.pre_sweep_pulse, PHASE_SWEEP_CODES, "pre_")
        self.pulse(ch=qch, name="hpi_qubit", t="auto")
        self.pulse(ch=qch, name="pief_qubit", t="auto")
        if e.middlepulse:
            for i in range(int(e.reps_middlepulse)):
                play_coded_table(self, e.mid_sweep_pulse, PHASE_SWEEP_CODES, f"mid{i}_")
        self.pulse(ch=qch, name="pief_qubit", t="auto")
        self.pulse(ch=qch, name="hpi_qubit_swept", t="auto")
        self.delay_auto()
        if e.postpulse:
            play_coded_table(self, e.post_sweep_pulse, PHASE_SWEEP_CODES, "post_")
        self._measure_v1(cfg)


class PhaseSweepExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        if e.get("normalize"):
            raise NotImplementedError("normalize=True runs the v1 normalize_calib programs; not ported")
        prog = PhaseSweepProgram(soccfg=self.soccfg, cfg=self.cfg)
        self.prog = prog
        avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc], progress=progress)
        avgi, avgq = avgi[0][0], avgq[0][0]
        xpts = e.start + e.step * np.arange(e.expts)
        self.data = dict(xpts=xpts, avgi=avgi, avgq=avgq, amps=np.abs(avgi + 1j * avgq),
                         phases=np.angle(avgi + 1j * avgq))
        return self.data
