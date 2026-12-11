"""MBR time trace on tProc v2. v1: experiments/qsim/mbr_time_trace.py (MBRTimeTraceProgram, MBRTimeTraceExperiment).

The program is v1's: `ramsey_phase` = [preparation, analyzer] sets spectroscopy_prep_phase / _analyzer_phase, the rest
is the v2 MBRRamseyProgram (mmlab/experiments/qsim/mbr_ramsey.py). The Experiment is v1's (job_config, the
initial / final occupation properties, analyze, display) on the v2 MBRJobExperiment acquire: one program per
(floquet_cycle, ramsey_phase) point, avgi of shape (n_cycles, 4), raw shots in v1's order.

Deviations from v1
------------------
* initialize() is v1's two lines, rewritten (v1 calls super() with its own class, which a v2 instance is not).
* Everything listed in mmlab/experiments/qsim/mbr_ramsey.py and floquet_train.py: THE FLOQUET CYCLE IS 1-3% LONGER
  than on v1 (pulse + sync rounded to v2 ticks), encoder_clocks / decoder_start_clocks are v2 ticks, the pad and
  pre_relax_delay are rounded to v2 ticks. A v2 job records its own cycle time (`derived_params`, from
  `prog.calculate_floquet_cycle_us()`), so the assembled analysis reads v2's cycle, not v1's.
* Pads planned with experiments.qsim.mbr_campaign.encoder_pads_us are v1 times; plan v2 pads with
  mmlab.experiments.qsim.mbr_campaign.encoder_pads_us.
"""
from __future__ import annotations

from experiments.qsim import mbr_time_trace as _v1
from experiments.qsim.mbr_stark_cal import RAMSEY_PHASES  # noqa: F401  (as v1's module)
from mmlab.experiments.qsim.mbr_ramsey import MBRJobExperiment, MBRRamseyProgram


class MBRTimeTraceProgram(MBRRamseyProgram):
    """The Ramsey sequence at one floquet_cycle and one ramsey_phase (v1 docstring)."""

    def initialize(self):
        ecfg = self.cfg.expt
        prep_phase, analyzer_phase = ecfg.ramsey_phase
        ecfg.spectroscopy_prep_phase = float(prep_phase)
        ecfg.spectroscopy_analyzer_phase = float(analyzer_phase)
        super().initialize()


class MBRTimeTraceExperiment(MBRJobExperiment, _v1.MBRTimeTraceExperiment):
    """v1 MBRTimeTraceExperiment (job_config, analyze, display) with the v2 acquire."""

    default_program = MBRTimeTraceProgram
