"""Dark-mode T1 on tProc v2. v1: experiments/qsim/dark_mode_t1.py (DarkT1Program, DarkT1Experiment).

What is v1's, unchanged: DarkT1Program.core_pulses (borrowed as is: it only calls sync_all, us2cycles and the
dark-mode methods of the v2 DarkModeProgram, mmlab/experiments/qsim/dark_mode_encoding.py) and DarkT1Experiment's
analyze and display (v1's class is a base class here). The Experiment runs the v2 QsimExperiment sweep (one program
per wait_length).

core_pulses, per shot (v1 order): without swap_man_dark, only the wait. With it: sync; load the dark/normal mode from
M1 (_prepare_dark_mode, ledger from zeros); wait; _apply_dark_wait_phase_tracking (phase rate
dark_wait_phase_rate_MHz x wait + dark_wait_phase_offset_deg added to the last storage's ledger entry, default on);
read the mode back to M1 (_read_dark_mode); sync.

Deviations from v1 (and v1 behaviour kept although it looks wrong)
-----------------------------------------------------------------
* The wait is v1's sync_all(us2cycles(wait_length)) through the v2 shim: us2cycles on the v2 tProc clock and back,
  so the wait is wait_length rounded to the v2 tick (2.504 ns; v1 2.325 ns cycles).
* Everything in dark_mode_encoding.py and floquet_train.py (fractional trains start with a delay_auto(); the slot
  is rounded to v2 ticks, so a train is 1-3% longer than v1's).
* Kept from v1: DarkT1Experiment.analyze fits I, Q and amplitude without the last point, and data['T1'] comes from
  the I fit; the debug prints say "[DarkT1]".
"""
from __future__ import annotations

from experiments.qsim import dark_mode_t1 as _v1
from mmlab.experiments.qsim.dark_mode_encoding import DarkModeProgram
from mmlab.experiments.qsim.qsim_base import QsimExperiment


class DarkT1Program(DarkModeProgram):
    """One photon into the dark mode, wait, read it back (v1's core_pulses)."""

    core_pulses = _v1.DarkT1Program.core_pulses


class DarkT1Experiment(QsimExperiment, _v1.DarkT1Experiment):
    """v1's T1 fit and display with the v2 acquire."""

    default_program = DarkT1Program
