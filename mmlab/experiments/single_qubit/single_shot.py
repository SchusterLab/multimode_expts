"""Single-shot histogram on tProc v2. v1: experiments/single_qubit/single_shot.py (analyze/display inherited; the
analysis is fitting.fit_display_classes.Histogram, as in v1).

Same sequence as v1: phase reset, [active reset], [prepulse], [pi_ge if e or f], sync, [pi_ef if f], sync, measurement.
Data keys Ig/Qg, Ie/Qe, If/Qf are flat per-shot arrays of every read in time order (shot 0 read 0, shot 0 read 1, ...),
normalised by the readout length in readout cycles, as v1's di_buf / readout_lengths_adc; the last round only, as v1.
No deviation from v1 is intended. The v1 `wait_all(0.01 us)` after each sync (an execution pause, not a time shift) is
`wait(0.01)` here.
"""
from __future__ import annotations

from slab import AttrDict
from experiments.MM_base import MM_base
from experiments.single_qubit.single_shot import HistogramExperiment as _V1Experiment
from mmlab import hw as HW
from mmlab.base import MMProgramV2

INIT_SYNC_US = 200 / HW.V1_TPROC_MHZ     # v1 sync_all(200), v1 tProc cycles


class HistogramProgram(MMProgramV2):
    _pre_selection_filtering = True

    def _initialize(self, cfg):
        self.MM_base_initialize()
        self.delay_auto(INIT_SYNC_US)

    def _body(self, cfg):
        e = cfg.expt
        qch = self._ch(self.qubit_chs)
        self.reset_and_sync()
        if e.active_reset:
            self.active_reset(**MM_base.get_active_reset_params(cfg))
        if e.prepulse:
            pre = self.get_prepulse_creator(e.pre_sweep_pulse).pulse.tolist() if e.gate_based else e.pre_sweep_pulse
            self.custom_pulse(cfg, pre, prefix="pre_")
        if e.pulse_e or e.pulse_f:
            self.pulse(ch=qch, name="pi_qubit_ge", t=0)
        self.delay_auto()
        self.wait(0.01)
        if e.pulse_f:
            self.pulse(ch=qch, name="pi_qubit_ef", t=0)
        self.delay_auto()
        self.wait(0.01)
        self.measure_wrapper()

    def collect_shots(self, ro: int = 0):
        """v1 layout: flat arrays, every read of every shot in time order."""
        i, q = super().collect_shots(ro)
        return i.reshape(-1), q.reshape(-1)


class HistogramExperiment(_V1Experiment):
    def _shots(self, cfg, progress):
        prog = HistogramProgram(soccfg=self.soccfg, cfg=cfg)
        prog.acquire_iq(self.im[self.cfg.aliases.soc], progress=progress)
        return prog, prog.collect_shots()

    def acquire(self, progress=False, debug=False):
        # v1: scalars in device.readout / device.qubit / hw.soc become per-qubit lists
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        data = dict()

        # v1 mutates self.cfg.expt (AttrDict(cfg.copy()) is shallow): kept, so the saved cfg is the same
        cfg = self.cfg
        cfg.expt.pulse_e = False
        cfg.expt.pulse_f = False
        histpro, (data["Ig"], data["Qg"]) = self._shots(cfg, progress)

        self.check_e = self.cfg.expt.get("check_e", True)
        if self.check_e:
            cfg = AttrDict(self.cfg.copy())
            cfg.expt.pulse_e, cfg.expt.pulse_f = True, False
            histpro, (data["Ie"], data["Qe"]) = self._shots(cfg, progress)
        self.prog = histpro

        self.check_f = self.cfg.expt.check_f
        if self.check_f:
            cfg = AttrDict(self.cfg.copy())
            cfg.expt.pulse_e, cfg.expt.pulse_f = True, True
            histpro, (data["If"], data["Qf"]) = self._shots(cfg, progress)

        self.data = data
        return data
