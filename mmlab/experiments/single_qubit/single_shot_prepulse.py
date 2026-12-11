"""Single-shot histogram after a prepulse, on tProc v2. v1: experiments/single_qubit/single_shot_prepulse.py
(save_data inherited; v1 has no analysis for this class).

Sequence as v1: reset_and_sync, [active reset], [prepulse], measure_wrapper. data: I, Q = every shot and read of
readout 0 in v1's flat order (shot by shot, reads within a shot), normalised by the readout length.

Stubbed: a gate-based prepulse (gate_based=True, the default in configs/experiment_config.yml). v1 plays it with
custom_pulse_with_preloaded_wfm (MM_rb_base's preloaded waveforms), which MMProgramV2 does not have yet: it raises
NotImplementedError. A pulse-table prepulse (gate_based=False) plays through custom_pulse, as v1.
Deviations: v1's program is an MMRBAveragerProgram (MM_rb_base); here it is on MMProgramV2. v1 printed the gate-based
pulse table.
"""
from __future__ import annotations

from experiments.MM_base import MM_base
from experiments.single_qubit.single_shot_prepulse import HistogramPrepulseExperiment as _V1Experiment
from mmlab.base import MMProgramV2


class HistogramPrepulseProgram(MMProgramV2):
    def _initialize(self, cfg):
        e = cfg.expt
        if e.prepulse and e.gate_based:
            raise NotImplementedError("gate-based prepulse: v1 plays it with custom_pulse_with_preloaded_wfm "
                                      "(preloaded waveforms), not ported to MMProgramV2 yet; use gate_based=False "
                                      "with a pulse table")
        self.MM_base_initialize()

    def _body(self, cfg):
        e = cfg.expt
        self.reset_and_sync()
        if e.active_reset:
            self.active_reset(**MM_base.get_active_reset_params(cfg))
        if e.prepulse:
            self.custom_pulse(cfg, e.pre_sweep_pulse, prefix="pre_")
        self.measure_wrapper()


class HistogramPrepulseExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        prog = HistogramPrepulseProgram(soccfg=self.soccfg, cfg=self.cfg)
        self.prog = prog
        prog.acquire_iq(self.im[self.cfg.aliases.soc], progress=progress)
        I, Q = prog.collect_shots()
        self.data = dict(I=I.ravel(), Q=Q.ravel())
        return self.data
