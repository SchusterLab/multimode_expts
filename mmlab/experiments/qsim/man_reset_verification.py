"""Manipulate active-reset verification on tProc v2. v1: experiments/qsim/man_reset_verification.py (no Experiment
class in v1: run it with QsimExperiment(program=ManActiveResetVerificationProgram)).

v1's own initialize (MM_base_initialize, man_mode_idx, 200 v1 cycles; no Floquet rows) and body, in v1's order:
reset_and_sync; prep_man_photons (default 1) photons in M1 (prep_man_photon table, prefix 'prep_man_1_initializer');
[pre_reset_pulse table]; sync; [active_reset(**get_active_reset_params)]; [prepulse: pre_sweep_pulse table]; sync;
[postpulse: post_sweep_pulse table]; 0.05 us; measure_wrapper.

Deviations from v1 (and v1 behaviour kept although it looks wrong)
-----------------------------------------------------------------
* Those of mmlab/experiments/qsim/qsim_base.py (feedback timing of the active reset, shot order) and custom_pulse.
* v1's __init__ copied reps into cfg; the v2 base reads cfg.expt.reps.
* Kept from v1: the readout is always the plain qubit readout (measure_wrapper); the template's readout modes and
  parity_check are not played. readouts_per_shot is the template's, so a config with another readout mode or
  parity_check fails in QsimExperiment (lane count differs from the triggers) instead of being misread.
* Kept from v1: cfg.expt.active_reset, prepulse and postpulse are read without defaults (KeyError when absent).
"""
from __future__ import annotations

from experiments.MM_base import MM_base
from mmlab import hw as HW
from mmlab.experiments.qsim.qsim_base import INIT_SYNC_V1_CYCLES, QsimProgram


class ManActiveResetVerificationProgram(QsimProgram):
    def initialize(self):
        self.MM_base_initialize()
        self.man_mode_idx = self.cfg.expt.get('man_mode_no', 1) - 1
        self.delay_auto(INIT_SYNC_V1_CYCLES / HW.V1_TPROC_MHZ)

    def body(self):
        cfg = self.cfg
        e = cfg.expt
        self.reset_and_sync()
        photons = int(e.get('prep_man_photons', 1))
        if photons > 0:
            pulse = self.get_prepulse_creator(self.prep_man_photon(photons))
            self.custom_pulse(cfg, pulse.pulse, prefix='prep_man_1_initializer')
        if e.get('pre_reset_pulse'):
            self.custom_pulse(cfg, e.pre_reset_pulse, prefix='pre_reset')
        self.delay_auto()
        if e['active_reset']:
            self.active_reset(**MM_base.get_active_reset_params(cfg))
        if e['prepulse']:
            self.custom_pulse(cfg, e.pre_sweep_pulse, prefix='pre')
        self.delay_auto()
        if e['postpulse']:
            self.custom_pulse(cfg, e.post_sweep_pulse, prefix='post')
        self.delay_auto(0.05)
        self.measure_wrapper()
