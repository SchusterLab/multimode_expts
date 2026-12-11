"""DarkModeScrambleProgram on tProc v2: load a dark mode, scramble, read it back. v1:
experiments/qsim/dark_mode_scramble.py.

v1's three methods, borrowed unchanged, on the v2 DarkModeProgram (mmlab/experiments/qsim/dark_mode_encoding.py):
core_pulses = [load_man_dark: the selected dark mode's load] -> floquet_cycle cycles of the Floquet train ->
[swap_man_dark: the read]; one phase ledger, starting at zero, shared by the three (v1). swap_man_large_dark selects
the four-mode support. As in v1, there is no Experiment in this module: the notebooks run it with QsimExperiment
(mmlab.experiments.qsim.qsim_base.QsimExperiment, `program=DarkModeScrambleProgram`), sweeping floquet_cycle.

Limits: those of dark_mode_encoding.py (pulse counts, program memory) and floquet_train.py (timing). The largest
notebook grid (measurement_notebooks/guan/dark_mode.py: 2 modes, cycles 0..2000, the software loop as its defaults
leave floquet_hardware_loop unset) fits the program memory: the two-mode load and read plus up to about 2650 cycles
of 2 modes compile. With the hardware loop (FLOQUET_DEFAULTS) any cycle count compiles, and 2000 cycles of 2 modes
at sync 1 with load and read keep ahead in the timing model (tests/labdev/test_port_fock.py).

Deviations from v1: those of dark_mode_encoding.py and floquet_train.py. Kept from v1: with load_man_dark and
init_fock both set, the template's prepulse (M1 Fock 1 via init_stor) plays first and the load maps it into the dark
mode; without swap_man_dark the train ends the core and the template's postpulse reads ro_stor directly.
"""
from __future__ import annotations

from experiments.qsim import dark_mode_scramble as _v1
from mmlab.experiments.qsim.dark_mode_encoding import DarkModeProgram

_V1 = _v1.DarkModeScrambleProgram


class DarkModeScrambleProgram(DarkModeProgram):
    _prepare_selected_dark_mode = _V1._prepare_selected_dark_mode
    _read_selected_dark_mode = _V1._read_selected_dark_mode
    core_pulses = _V1.core_pulses
