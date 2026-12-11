"""MBR ortho column on tProc v2. v1: experiments/qsim/mbr_ortho_column.py (MBROrthoColumnProgram,
MBROrthoColumnExperiment).

The program is v1's: for the current `decoder_occupation` it sets the decoded occupation, the Ramsey phases from
`ramsey_phase` and the analyzer correction `decoder_phase_per_cycle_deg[decoder]`; the rest is the v2
MBRRamseyProgram. The Experiment is v1's (job_config, properties, analyze, display) on the v2 MBRJobExperiment
acquire: one program per (decoder_occupation, ramsey_phase) point, avgi of shape (n_decoders, 4).

Deviations from v1
------------------
* initialize() is v1's, rewritten (v1 calls super() with its own class, which a v2 instance is not).
* Everything listed in mmlab/experiments/qsim/mbr_ramsey.py and floquet_train.py (cycle 1-3% longer than v1, v2
  ticks for encoder_clocks, pads rounded to v2 ticks). At q = 0 there is no Floquet train and only the pads and the
  encoder / decoder timing differ.
* Kept from v1: the program writes spectroscopy_final_occupations, spectroscopy_phase_correction_mode and
  final_analyzer_phase_per_cycle_deg into cfg.expt, which the Experiment shares; the next point overwrites them.
"""
from __future__ import annotations

from experiments.qsim import mbr_ortho_column as _v1
from experiments.qsim.mbr_stark_cal import RAMSEY_PHASES  # noqa: F401  (as v1's module)
from mmlab.experiments.qsim.mbr_ramsey import MBRJobExperiment, MBRRamseyProgram


class MBROrthoColumnProgram(MBRRamseyProgram):
    """The Ramsey sequence for one decoder_occupation and one ramsey_phase (v1 docstring)."""

    def initialize(self):
        ecfg = self.cfg.expt
        prep_phase, analyzer_phase = ecfg.ramsey_phase
        decoder = [int(n) for n in ecfg.decoder_occupation]
        decoders = [[int(n) for n in occupation] for occupation in ecfg.decoder_occupations]
        ecfg.spectroscopy_prep_phase = float(prep_phase)
        ecfg.spectroscopy_analyzer_phase = float(analyzer_phase)
        ecfg.spectroscopy_final_occupations = decoder
        ecfg.spectroscopy_phase_correction_mode = "final_analyzer"
        ecfg.final_analyzer_phase_per_cycle_deg = float(ecfg.decoder_phase_per_cycle_deg[decoders.index(decoder)])
        super().initialize()


class MBROrthoColumnExperiment(MBRJobExperiment, _v1.MBROrthoColumnExperiment):
    """v1 MBROrthoColumnExperiment (job_config, analyze, display) with the v2 acquire."""

    default_program = MBROrthoColumnProgram
