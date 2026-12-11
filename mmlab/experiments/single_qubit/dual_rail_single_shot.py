"""Dual-rail single shot (repeated measurements) on tProc v2. v1: experiments/single_qubit/dual_rail_single_shot.py
(the module-level `hist` is v1's, re-exported; the v1 Experiment has no analyze/display of its own).

Sequence as v1: phase reset, [active reset], [prepulse table], then for each table i of measurement_pulse_list: the
table, then for the last one 50 ns + readout + relax_delay, for the others an active reset with ge reset only (one
readout, its conditional pi uses the base feedback timing, docs/labdev/port.md). data['I'] / data['Q'] are flat arrays
of every read of every shot in time order, normalised by the readout length (v1 MM_base.collect_shots), last round.

Deviations from v1, and v1 behaviour kept although it looks wrong
* v1's program declared only the readout and qubit generators (a table on another line would have failed); here the
  base declares every line (MM_base_initialize).
* Kept from v1: the read count is len(measurement_pulse_list) + 3 when active_reset is on (v1 assumed the ge, ef and
  herald lanes). v1 trusted it; here acquire raises when the compiled program triggers another number of reads (e.g.
  active-reset options that add or remove lanes).
* Kept from v1: the prepulse table is played as given (no gate_based compilation).
"""
from __future__ import annotations

from experiments.MM_base import MM_base
from experiments.single_qubit.dual_rail_single_shot import HistogramPrepulseDualRailExperiment as _V1Experiment
from experiments.single_qubit.dual_rail_single_shot import hist  # noqa: F401  (v1's, re-exported)
from mmlab import hw as HW
from mmlab.base import MMProgramV2
from mmlab.experiments._lanes import check_reads, flat_shots

INIT_SYNC_US = 200 / HW.V1_TPROC_MHZ


class HistogramPrepulseDualRailProgram(MMProgramV2):
    def _initialize(self, cfg):
        self.MM_base_initialize()
        self.delay_auto(INIT_SYNC_US)

    def _body(self, cfg):
        e, q = cfg.expt, 0                                  # v1: qTest = 0
        self.reset_and_sync()
        if e.active_reset:
            self.active_reset(**MM_base.get_active_reset_params(cfg))
        if e.prepulse:
            self.custom_pulse(cfg, e.pre_sweep_pulse, prefix="pre_")
        tables = e.measurement_pulse_list
        for i, table in enumerate(tables):
            self.custom_pulse(cfg, table, prefix=f"{i}_meas_")
            if i == len(tables) - 1:
                self.delay_auto(0.05)                       # v1 sync_all(us2cycles(0.05))
                self._readout(q)
                self.wait_auto()
                self.delay_auto(float(cfg.device.readout.relax_delay[q]))
            else:
                self.active_reset(man_reset=False, storage_reset=False, ef_reset=False, pre_selection_reset=False,
                                  prefix=f"{i}_measazx_")

    def collect_shots(self):
        """v1 MM_base.collect_shots: flat, every read of every shot in time order."""
        return flat_shots(self)


class HistogramPrepulseDualRailExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        read_num = len(self.cfg.expt.measurement_pulse_list)
        if self.cfg.expt.active_reset:
            read_num += 3
        prog = HistogramPrepulseDualRailProgram(soccfg=self.soccfg, cfg=self.cfg)
        check_reads(prog, read_num)
        prog.acquire_iq(self.im[self.cfg.aliases.soc], progress=progress)
        data = dict()
        data["I"], data["Q"] = prog.collect_shots()
        self.prog = prog
        self.data = data
        return data
