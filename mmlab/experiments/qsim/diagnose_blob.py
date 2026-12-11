"""ReadoutFreqSweepProgram on tProc v2. v1: experiments/qsim/diagnose_blob.py.

The v2 SidebandScrambleProgram (mmlab/experiments/qsim/sideband_scramble.py) with the readout frequency replaced by
cfg.expt.readout_freq (MHz) before the program is built. Run it with QsimExperiment (`program=ReadoutFreqSweepProgram`),
sweeping readout_freq.

Deviations from v1: those of sideband_scramble.py and qsim_base.py. Kept from v1: the override is written into the
caller's cfg (device.readout.frequency = [readout_freq]), so the Experiment's config keeps the last point's readout
frequency after the sweep, and every later program built from it reads at that frequency.
"""
from __future__ import annotations

from mmlab.experiments.qsim.sideband_scramble import SidebandScrambleProgram


class ReadoutFreqSweepProgram(SidebandScrambleProgram):
    def __init__(self, soccfg, cfg, **kw):
        cfg.device.readout.frequency = [cfg.expt.readout_freq]      # v1: in place
        super().__init__(soccfg, cfg, **kw)
