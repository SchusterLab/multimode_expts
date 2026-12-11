"""Floquet off-diagonal phase calibration on tProc v2. v1: experiments/qsim/floquet_offdiag_phasecal.py
(FloquetPhaseCalExperiment: analysis inherited).

core_pulses(), on the QsimProgram template, as v1: pi_frac(row) / 2 pulses of row stor_row (an M1-S pi/2); sync;
pi_frac(idle) pulses of row stor_idle; sync; one pulse of row stor_col with plateau `length` (us); sync; the
stor_idle pulses again; sync; pi_frac(row) / 2 pulses of stor_row at phase `advance_phase` (deg); sync. Pulses of a
group play back to back on their line (t='auto', v1 setup_and_pulse).

Deviations from v1 (and v1 behaviour kept although it looks wrong)
-----------------------------------------------------------------
* Those of mmlab/experiments/qsim/qsim_base.py.
* Kept from v1: v1 changed the m1s_kwargs dicts in place, so when stor_col equals stor_idle the second idle group
  plays with the column's `length`, and when stor_col equals stor_row the closing row pulses do too. The port keeps
  one dict per row and changes it in the same order.
* Kept from v1: `length` is set on the column row, so a gauss or preload_flattop column row is refused (v1 qick
  refused `length` on an arb pulse; tests/program_asm_golden.py pins floquet_phase_cal as raising). The pi_frac of
  stor_row must be even (assert, as v1).
"""
from __future__ import annotations

from experiments.qsim.floquet_offdiag_phasecal import FloquetPhaseCalExperiment as _V1Experiment
from mmlab.experiments.qsim.qsim_base import QsimExperiment, QsimProgram


class FloquetPhaseCalProgram(QsimProgram):
    def _group(self, kw, n, tag):
        if n:
            name = self.add_m1s_pulse(kw, name=self._name(f"phasecal_{tag}"))
            for _ in range(n):
                self.pulse(ch=kw["ch"], name=name, t="auto")
        self.delay_auto()

    def core_pulses(self):
        e = self.cfg.expt
        row, col, idle = e.stor_row - 1, e.stor_col - 1, e.stor_idle - 1
        kws = {i: dict(self.m1s_kwargs[i]) for i in {row, col, idle}}     # one dict per row, shared as in v1
        pi_fracs = self.m1s_pi_fracs[row]
        assert pi_fracs % 2 == 0, f'tryna do pi/2 pulse out of pi/{pi_fracs}, not a good idea'

        self._group(kws[row], pi_fracs // 2, "row")
        self._group(kws[idle], self.m1s_pi_fracs[idle], "idle")
        kws[col]["length"] = e.length
        self._group(kws[col], 1, "col")
        self._group(kws[idle], self.m1s_pi_fracs[idle], "idle")
        kws[row]["phase"] = float(e.advance_phase) % 360
        self._group(kws[row], pi_fracs // 2, "row")


class FloquetPhaseCalExperiment(QsimExperiment, _V1Experiment):
    default_program = FloquetPhaseCalProgram
