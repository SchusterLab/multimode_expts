"""MBR Stark-shift calibration on tProc v2. v1: experiments/qsim/mbr_stark_cal.py (MBRStarkCalProgram,
MBRStarkCalExperiment, RAMSEY_PHASES).

The program is v1's on the v2 MBRRamseyProgram: prepare one occupation (qubit half-pi at the preparation phase +
encoder), play `n_cycle_pair` closed Floquet cycle pairs (an ordered cycle, then its reverse-order inverse at +180
degrees; v2 FloquetProgram._play_closed_floquet_cycle_pairs, software loop, phases checked against v1 in
tests/labdev/test_port_floquet.py), decode with the inverse of the *encoder* and close with the analyzer half-pi at
analyzer - n_physical_cycle * final_analyzer_phase_per_cycle_deg. The Experiment is v1's (job_config, analyze with
the phase fit, display) on the v2 MBRJobExperiment acquire: avgi of shape (n_cycle_pairs, 4).

Deviations from v1
------------------
* initialize() and body() are v1's in v2 calls (v1 calls super() with its own class; sync_all -> delay_auto, the
  pre_relax_delay rounded to v2 ticks).
* THE FLOQUET CYCLE IS 1-3% LONGER than on v1 (mmlab/experiments/qsim/floquet_train.py): the slot of each pulse is
  pulse + scramble_sync_cycles rounded to v2 ticks. What this job measures, the phase per physical cycle
  (`phase_per_cycle`), includes the AC Stark phase accumulated over the gaps, so a value calibrated on v1 is not
  valid for v2 jobs and v2 jobs must use a v2 calibration (docs/labdev/port.md, measurement 5c).
* The body sets labels (shot, encoder, encoder_end, decoder) so that the base gives `encoder_clocks` and
  `decoder_start_clocks` (v2 ticks) as for the other MBR programs; v1's StarkCal had neither. No code is emitted
  for a label.
* Kept from v1: no encoder_pad_us (the job compares cycle-pair counts of one occupation, so its encoder is fixed);
  the decoder is the inverse of the encoder (spectroscopy_final_occupations is not read); extra_forward is
  n_physical_cycle % 2 (an int); floquet_cycle is set to 0 in cfg.expt (the closed pairs are not a scramble), so
  the analyzer correction uses n_physical_cycle and not floquet_cycle; the cfg.expt changes (n_physical_cycle,
  zero_floquet_gain, ro_stor, ...) are written into the Experiment's cfg as in v1.
"""
from __future__ import annotations

from copy import deepcopy

import numpy as np

from experiments.MM_base import MM_base
from experiments.qsim import mbr_stark_cal as _v1
from experiments.qsim.mbr_stark_cal import RAMSEY_PHASES  # noqa: F401  (re-exported, as v1's module)
from mmlab.experiments.qsim.mbr_ramsey import MBRJobExperiment, MBRRamseyProgram
from slab import AttrDict


class MBRStarkCalProgram(MBRRamseyProgram):
    """Prepare one occupation, play closed cycle pairs, analyze (v1 docstring)."""

    def initialize(self):
        ecfg = self.cfg.expt
        prep_phase, analyzer_phase = ecfg.ramsey_phase
        ecfg.spectroscopy_prep_phase = float(prep_phase)
        ecfg.spectroscopy_analyzer_phase = float(analyzer_phase)
        self._initialize_closed_cycles(2 * int(ecfg.n_cycle_pair))

    def _initialize_closed_cycles(self, n_physical_cycle):
        """v1's checks and settings, then the MBRRamseyProgram initialize."""
        ecfg = self.cfg.expt
        name = type(self).__name__
        if n_physical_cycle < 0:
            raise ValueError("n_physical_cycle must be non-negative")
        if "spectroscopy_occupations" not in ecfg:
            raise ValueError(f"{name} requires spectroscopy_occupations")
        if ecfg.get("floquet_hardware_loop", False):
            raise ValueError("The exact multi-mode forward/inverse calibration currently uses the software-emitted "
                             "pulse sequence; set floquet_hardware_loop=False")
        detunings = ecfg.get("detunings", None)
        if detunings is not None and detunings is not False and np.asarray(detunings).size > 0 \
                and not np.allclose(detunings, 0.0):
            raise ValueError("Entire-cycle phase calibration uses zero detuning.  Disorder is part of the target "
                             "Hamiltonian and must not be calibrated out.")
        ecfg.final_analyzer_phase_per_cycle_deg = float(ecfg.get("final_analyzer_phase_per_cycle_deg", 0.0))
        ecfg.zero_floquet_gain = bool(ecfg.get("zero_floquet_gain", False))
        ecfg.spectroscopy_phase_correction_mode = "final_analyzer"
        ecfg.n_physical_cycle = n_physical_cycle
        ecfg.floquet_cycle = 0
        ecfg.palindrome_scramble = False
        ecfg.ro_stor = 0
        super().initialize()

    def body(self):
        ecfg = self.cfg.expt
        cfg = AttrDict(self.cfg)
        swap_stors = [int(stor) for stor in ecfg.swap_stors]
        n_physical_cycle = int(ecfg.n_physical_cycle)
        n_cycle_pair = n_physical_cycle // 2
        phase_offsets = [0.0] * len(swap_stors)
        self._mbr_marks = {}

        self.reset_and_sync()
        if ecfg.get("active_reset", False):
            self.active_reset(**MM_base.get_active_reset_params(self.cfg))
            pre_relax_delay = ecfg.get("pre_relax_delay", 0)
            if pre_relax_delay > 0:
                self.delay_auto(float(pre_relax_delay))

        self._mark("shot")
        prepulse_cfg = [["qubit", "ge", "hpi", float(ecfg.spectroscopy_prep_phase)]] + deepcopy(self.encoder_pulses)
        prepulse_cfg = self._add_wait_after_storage_pulses(prepulse_cfg)
        prepulse = self.get_prepulse_creator(prepulse_cfg)
        self.delay_auto()
        self._mark("encoder")
        self.custom_pulse(cfg, prepulse.pulse, prefix="entire_cycle_phase_pre_")
        self.delay_auto()
        self._mark("encoder_end")

        self._play_closed_floquet_cycle_pairs(n_cycle_pair=n_cycle_pair, phase_offsets=phase_offsets,
                                              swap_stors=swap_stors, extra_forward=n_physical_cycle % 2)

        postpulse_cfg = self._get_inverse_pulses(self.encoder_pulses)
        analyzer_phase = (float(ecfg.spectroscopy_analyzer_phase)
                          - n_physical_cycle * float(ecfg.final_analyzer_phase_per_cycle_deg))
        postpulse_cfg.append(["qubit", "ge", "hpi", self._mod360(analyzer_phase)])
        postpulse_cfg = self._add_wait_after_storage_pulses(postpulse_cfg)
        postpulse = self.get_prepulse_creator(postpulse_cfg)
        self.delay_auto()
        self._mark("decoder")
        self.custom_pulse(cfg, postpulse.pulse, prefix="entire_cycle_phase_post_")
        self.delay_auto()
        self.measure_wrapper()


class MBRStarkCalExperiment(MBRJobExperiment, _v1.MBRStarkCalExperiment):
    """v1 MBRStarkCalExperiment (job_config, analyze with the phase fit, display) with the v2 acquire."""

    default_program = MBRStarkCalProgram
