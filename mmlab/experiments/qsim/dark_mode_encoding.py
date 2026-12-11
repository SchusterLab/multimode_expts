"""Dark/normal-mode load and read on tProc v2. v1: experiments/qsim/dark_mode_encoding.py (DarkModeProgram).

DarkModeProgram is the v2 FloquetProgram plus v1's dark-mode methods, borrowed unchanged: every one of them only
does ledger and pulse-count arithmetic and calls _play_m1s_frac_train (the v2 one, floquet_train.py) and
sync_all() (the v2 shim: delay_auto()). The v1 module docstring holds the physics: two-mode support (one full swap
and one half swap over cfg.expt.dark_swap_order), four-mode support (the ten-train sequence, or the exact five-train
one under large_dark_direct_sequence), load = the read sequence reversed with every train inverted (+180 degrees),
areas as counts of the calibrated fractional pulse (pi = pi_frac pulses; a pi/2 must divide exactly).

Each fractional train is one _play_m1s_frac_train: n_frac pulses of one mode, back to back (pulse + sync each),
at the ledger's phase + the logical phase (+ 180 when inverted) + k * logical step, the ledger advanced after every
pulse (v1). The trains of a sequence follow each other with the sync gap only (each train starts with a
delay_auto(), which the previous train's slots have already passed).

Limits (pinned config: preload_flattop rows, pi_frac 40, so a pi train is 40 pulses and a pi/2 train 20)
---------------------------------------------------------------------------------------------------------
* Pulses: two-mode support 60 pulses per load or read; four-mode ten-train sequence 7 pi + 3 pi/2 = 340 pulses per
  load or read (680 for both); the direct five-train sequence 2 pi + 3 pi/2 = 140 (280 for both).
* Program memory, software loop (floquet_hardware_loop False): 3 words per pulse, about 5400 pulses in all with
  the scramble and a parity readout. Measured on the pinned config: two-mode load and read plus up to about 2650
  cycles of 2 modes; ten-train four-mode load and read plus about 1180 cycles of 4 modes; direct sequence plus about
  1280 (tests/labdev/test_port_fock.py checks 1000 compiles and 1300 does not for the ten-train case). With the
  hardware loop each fractional train is one tProc loop of about 50 words (the ten-train load and read: under 2000
  words) and the program does not grow with n_frac or floquet_cycle.
* Data registers: the hardware loop takes a phase, a step and a counter register per train, reused between trains.
* Timing: as the Floquet train (floquet_train.py); the fractional trains are trains of the timeline check.

Deviations from v1 (and v1 behaviour kept although it looks wrong)
-----------------------------------------------------------------
* Everything in mmlab/experiments/qsim/floquet_train.py, in particular: v2's _play_m1s_frac_train starts with a
  delay_auto() (v1's flat_top / gauss rows started at t='auto' on their line), and the slot is pulse + sync rounded
  to v2 ticks (the cycle is 1-3% longer than v1's).
* Kept from v1: the dark-mode trains do not advance disorder_phase_offsets (only the scramble does), the logical
  step is always 0, _apply_dark_wait_phase_tracking is defined but called by no program in this module, and the
  debug prints say "[DarkT1]".
* Kept from v1: _get_dark_swap_params takes the half swap as pi_frac // 2 (an odd pi_frac rounds down, without the
  exactness check the four-mode direct sequence has).
"""
from __future__ import annotations

from experiments.qsim import dark_mode_encoding as _v1
from mmlab.experiments.qsim.floquet_train import FloquetProgram

_V1 = _v1.DarkModeProgram

# v1's methods, all pure (ledger arithmetic, pulse counts, calls to _play_m1s_frac_train and sync_all)
DARK_MODE_METHODS = (
    "_get_dark_swap_params", "_apply_dark_wait_phase_tracking", "_prepare_dark_mode", "_read_dark_mode",
    "get_dark_swap_params_large_support", "_get_large_dark_read_sequence", "_large_dark_fraction_to_n_frac",
    "_get_large_dark_direct_read_sequence", "_invert_large_dark_sequence", "_play_large_dark_sequence",
    "_read_large_dark", "_load_large_dark", "_prepare_large_dark_mode",
)


class DarkModeProgram(FloquetProgram):
    """The v2 Floquet program with v1's dark-mode load and read: see the module docstring."""


for _name in DARK_MODE_METHODS:
    setattr(DarkModeProgram, _name, vars(_V1)[_name])
del _name
