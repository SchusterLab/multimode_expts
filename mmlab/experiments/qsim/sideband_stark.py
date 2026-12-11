"""Sideband Stark (Ramsey on a Floquet row) and its error amplification on tProc v2.
v1: experiments/qsim/sideband_stark.py (SidebandStarkExperiment, SidebandStarkAmplificationExperiment: analysis and
display inherited).

SidebandStarkProgram.core_pulses: the Floquet row of init_stor at frequency + `detune` (MHz), played at t='auto';
a wait of `wait` us after all lines are idle; the same pulse at phase `advance_phase` (deg); 0.1 us.

SidebandStarkAmplificationProgram.core_pulses: pi_frac(A) / 2 pulses of row stor_A (phase 0); a sync; n_pulse pairs
of row stor_B at phases 0 and 180 (v1 wrote the phase register to 0 / 180 after each pulse); a sync; pi_frac(A) / 2
pulses of row stor_A at phase 2 * n_pulse * advance_phase; a sync. Between Floquet pulses: scramble_sync_cycles v1
tProc cycles when set (or the legacy branch, below), else none (back to back on the line, t='auto', as v1).

Deviations from v1 (and v1 behaviour kept although it looks wrong)
-----------------------------------------------------------------
* Those of mmlab/experiments/qsim/qsim_base.py.
* scramble_sync_cycles is in v1 tProc cycles (430.08 MHz): delay_auto(n / 430.08 MHz), rounded to the v2 tick.
* Phases: v1 used deg2reg without gen_ch (gen 0) for advance_phase; gens 0-3 have the same 32-bit phase register, so
  the degrees are the same. v2 declares each phase as its own pulse (B at 0 and at 180, A at 0 and at the advanced
  phase) instead of writing the phase register between pulses.
* v1 printed "[WARNING] NO GAP between floquet pulses" at every pulse without a gap; v2 prints it once per train.
* Kept from v1: use_legacy_branch with include_10cycles_buffer and no scramble_sync_cycles called sync_all(None),
  which failed (TypeError); v2 raises ValueError there.
* Kept from v1: the Stark program's pulses play the row's own waveform and length (no override), so every row type
  runs; SidebandStarkAmplificationProgram's B pulses alternate 0 / 180 starting at 0 whatever n_pulse is.
"""
from __future__ import annotations

from experiments.qsim.sideband_stark import SidebandStarkAmplificationExperiment as _V1Amplification
from experiments.qsim.sideband_stark import SidebandStarkExperiment as _V1Experiment
from mmlab import hw as HW
from mmlab.experiments.qsim.qsim_base import QsimExperiment, QsimProgram


class SidebandStarkProgram(QsimProgram):
    def core_pulses(self):
        e = self.cfg.expt
        kw = dict(self.m1s_kwargs[e.init_stor - 1])
        kw["freq"] = kw["freq"] + e.detune
        first = self.add_m1s_pulse(kw, name="sideband_stark_1")
        self.pulse(ch=kw["ch"], name=first, t="auto")
        self.delay_auto(float(e.wait))
        kw["phase"] = float(e.advance_phase) % 360
        second = self.add_m1s_pulse(kw, name="sideband_stark_2")
        self.pulse(ch=kw["ch"], name=second, t="auto")
        self.delay_auto(0.1)


class SidebandStarkExperiment(QsimExperiment, _V1Experiment):
    default_program = SidebandStarkProgram


class SidebandStarkAmplificationProgram(QsimProgram):
    def _gap(self, sync_on: bool, warned: list):
        scs = self.cfg.expt.get("scramble_sync_cycles", None)
        if scs is not None:
            self.delay_auto(int(scs) / HW.V1_TPROC_MHZ)
        elif sync_on:
            raise ValueError("use_legacy_branch with include_10cycles_buffer needs scramble_sync_cycles "
                             "(v1 called sync_all(None) and failed)")
        elif not warned:
            print("[WARNING] NO GAP between floquet pulses")
            warned.append(True)

    def core_pulses(self):
        e = self.cfg.expt
        legacy = e.get("use_legacy_branch", False)
        pi_sync = legacy and e.get("include_10cycles_buffer", False)
        hpi_sync = pi_sync and e.get("include_10cycles_buffer_in_pi_half", False)
        i_a, i_b = e.stor_A - 1, e.stor_B - 1
        kw_a, kw_b = dict(self.m1s_kwargs[i_a]), dict(self.m1s_kwargs[i_b])
        n_b, frac_a = int(e.n_pulse), self.m1s_pi_fracs[i_a]

        a0 = self.add_m1s_pulse(kw_a, name="stark_amp_A")
        warned = []
        for _ in range(frac_a // 2):
            self.pulse(ch=kw_a["ch"], name=a0, t="auto")
            self._gap(hpi_sync, warned)
        self.delay_auto()

        b = [self.add_m1s_pulse(dict(kw_b, phase=ph), name=f"stark_amp_B{ph}") for ph in (0, 180)] if n_b else []
        warned = []
        for _ in range(n_b):
            for j in range(2):
                self.pulse(ch=kw_b["ch"], name=b[j], t="auto")
                self._gap(pi_sync, warned)
        self.delay_auto()

        adv = self.add_m1s_pulse(dict(kw_a, phase=(2 * n_b * float(e.advance_phase)) % 360), name="stark_amp_A_adv")
        warned = []
        for _ in range(frac_a // 2):
            self.pulse(ch=kw_a["ch"], name=adv, t="auto")
            self._gap(hpi_sync, warned)
        self.delay_auto()


class SidebandStarkAmplificationExperiment(QsimExperiment, _V1Amplification):
    default_program = SidebandStarkAmplificationProgram
