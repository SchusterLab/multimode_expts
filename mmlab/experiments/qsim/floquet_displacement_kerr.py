"""Floquet displacement Kerr on tProc v2: D(alpha), closed Floquet cycle pairs, D(alpha'), vacuum readout. v1:
experiments/qsim/floquet_displacement_kerr.py.

Program: v1's initialize (in v2 calls) and core_pulses (borrowed unchanged): the template's prepulse and postpulse
are forced off, readout 'slow_pi_ge'; init_alpha = displace_gain * gain_to_alpha; core: displace_man(init_alpha) ->
n_cycle_pair closed pairs (forward cycle, then its adjoint: the forward phases reversed, + 180 degrees) over
swap_stors -> displace_man(init_alpha * exp(-2 pi i ramsey_freq * 2 n_cycle_pair * cycle_us)) -> sync.
Experiment: v1's (acquire records floquet_cycle_us, the CavityRamseyGainSweepFitting analysis and display, save_data),
on the v2 QsimExperiment acquire. The v1 Experiment comes first in the bases: its acquire() calls the v2 one.

Limits
------
* The closed pairs use the software path only (v1): 2 x modes pulses per pair, 3 program words each (pinned
  config, preload_flattop). About 5400 pulses fit: up to about 680 pairs of 4 modes. No measurement notebook runs
  this Experiment today; the closed-pair grids of the MBR StarkCal jobs go to 64 pairs
  (measurement_notebooks/guan/kerr_n123_consistency.py).
* Timing: the software train gains lead (3 instructions per pulse against a 22-30 tick slot), as in floquet_train.py.

Deviations from v1 (and v1 behaviour kept although it looks wrong)
-----------------------------------------------------------------
* floquet_cycle_us (initialize, cfg.expt.floquet_cycle_us, data["floquet_cycle_us"]) is the v2 scheduled cycle,
  1-3% longer than v1's (floquet_train.py). The second displacement's Ramsey frame uses it, so the frame follows the
  cycle actually played, and the fitted Kerr is per v2 time.
* Kept from v1: initialize() writes prepulse, postpulse, init_stor, ro_stor, readout, init_alpha and
  floquet_cycle_us into cfg.expt (the job's input config then carries derived values).
* Kept from v1: the time between the displacements in the Ramsey frame is 2 n_cycle_pair cycles; the sync gaps
  around the train and the displacement pulses themselves are not counted.
* Kept from v1: _play_closed_floquet_cycle_pairs reads cfg.expt.zero_floquet_gain without a default (KeyError if
  absent).
* displace_man: v2 QsimProgram's (gain int(|alpha| / gain_to_alpha) DAC units, 4-sigma Gaussian on the manipulate
  line of man_mode_no), as v1.
"""
from __future__ import annotations

import numpy as np

from experiments.qsim import floquet_displacement_kerr as _v1
from mmlab.experiments.qsim.floquet_train import FloquetProgram
from mmlab.experiments.qsim.qsim_base import QsimExperiment

_V1 = _v1.FloquetDisplacementKerrProgram


class FloquetDisplacementKerrProgram(FloquetProgram):
    """D(alpha) -> closed Floquet pairs -> D(alpha) -> slow_pi_ge readout (v1 class docstring)."""

    def initialize(self):
        ecfg = self.cfg.expt
        ecfg.prepulse = False
        ecfg.postpulse = False
        ecfg.init_stor = 0
        ecfg.ro_stor = 0
        ecfg.readout = "slow_pi_ge"
        gain_to_alpha = self.cfg.device.manipulate.gain_to_alpha
        if isinstance(gain_to_alpha, (list, tuple, np.ndarray)):
            gain_to_alpha = gain_to_alpha[ecfg.man_mode_no - 1]
        ecfg.init_alpha = ecfg.displace_gain * gain_to_alpha
        super().initialize()
        self.floquet_cycle_us = self.calculate_floquet_cycle_us()
        ecfg.floquet_cycle_us = self.floquet_cycle_us

    core_pulses = _V1.core_pulses


class FloquetDisplacementKerrExperiment(_v1.FloquetDisplacementKerrExperiment, QsimExperiment):
    """v1's Experiment (acquire adds floquet_cycle_us, Ramsey gain-sweep fit) on the v2 acquire."""

    default_program = FloquetDisplacementKerrProgram
