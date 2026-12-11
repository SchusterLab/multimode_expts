"""Single-qubit state tomography on tProc v2. v1: experiments/single_qubit/state_tomography_1q.py (analyze, display,
save_data, _basis_counts, _get_shot_indices inherited; the reconstruction is fitting.state_tomography, as in v1).

Per basis (Z, X, Y; one program each, as v1): phase reset, [active reset], [state_prep_seq: gate list compiled here,
or a pre-compiled 7-row table], [state-prep post-selection readout], [basis pi/2: X -> ge hpi at tomo_phases['X']
(default 90), Y -> at tomo_phases['Y'] (default 0), Z -> none], measure_wrapper. data['i0_<basis>'] is (reps, read_num)
as v1's (reps * rounds, read_num) for rounds = 1.

opt_pulse with IQ_table (inline optimal-control state prep, the closed-loop path): the envelope is loaded in
_initialize by the base load_opt_ctrl_pulse and played first in the state preparation by custom_pulse(waveform_preload=
...), as v1 (scaling as v1: no normalisation, Q negated). opt_pulse without IQ_table plays the canonical npz through
the base custom_pulse, as v1.

Deviations from v1, and v1 behaviour kept although it looks wrong
* Kept from v1: the shots are the last round only (v1 di_buf); with rounds > 1 v1's reshape to (reps * rounds, read_num)
  failed, and so does this one (ValueError).
* Kept from v1: an opt_pulse without IQ_table still plays (canonical npz path).
* dedupe_waveforms is ignored: the v2 base always shares envelopes of the same (line, sigma).
* The number of triggers of the compiled program must equal v1's _calculate_read_num, else acquire raises.
"""
from __future__ import annotations

import numpy as np
from tqdm import tqdm

from experiments.MM_base import MM_base
from experiments.single_qubit.state_tomography_1q import DEFAULT_TOMO_PHASES, TOMO_BASES  # noqa: F401
from experiments.single_qubit.state_tomography_1q import StateTomography1QExperiment as _V1Experiment
from mmlab import hw as HW
from mmlab.base import MMProgramV2
from mmlab.experiments._lanes import check_reads, flat_shots

INIT_SYNC_US = 200 / HW.V1_TPROC_MHZ


class StateTomography1QProgram(MMProgramV2):
    _pre_selection_filtering = True

    def _initialize(self, cfg):
        e = cfg.expt
        self.MM_base_initialize()
        prep = e.get("state_prep_seq", None)
        if prep:
            if isinstance(prep[0], list) and prep[0] and isinstance(prep[0][0], str):
                self.state_prep_pulse = self.get_prepulse_creator(prep).pulse.tolist()
            else:
                self.state_prep_pulse = [list(r) for r in prep]
        else:
            self.state_prep_pulse = None
        self.waveforms_opt_ctrl = None
        if e.get("opt_pulse") and e.get("IQ_table") is not None:
            self.waveforms_opt_ctrl = self.load_opt_ctrl_pulse(pulse_conf=e.opt_pulse, IQ_table=e.IQ_table)
        basis = e.get("tomo_basis", "Z")
        phases = dict(DEFAULT_TOMO_PHASES)
        phases.update(e.get("tomo_phases", {}))
        self.basis_pulse = None if basis == "Z" else \
            self.get_prepulse_creator([["qubit", "ge", "hpi", phases[basis]]]).pulse.tolist()
        self.delay_auto(INIT_SYNC_US)

    def _body(self, cfg):
        e = cfg.expt
        self.reset_and_sync()
        if e.get("active_reset", False):
            self.active_reset(**MM_base.get_active_reset_params(cfg))
        if e.get("opt_pulse"):
            self.custom_pulse(cfg, self.get_prepulse_creator(e.opt_pulse).pulse.tolist(), prefix="opt_prep_",
                              waveform_preload=self.waveforms_opt_ctrl)
        if self.state_prep_pulse is not None:
            self.custom_pulse(cfg, self.state_prep_pulse, prefix="state_prep_")
        if e.get("state_prep_postselect", False):
            self.post_selection_measure(parity=False, prefix="state_prep_ps")
        if self.basis_pulse is not None:
            self.custom_pulse(cfg, self.basis_pulse, prefix="tomo_rot_")
        self.measure_wrapper()

    def _calculate_read_num(self):
        n = MM_base.lane_layout(self.cfg)["n_active_reset"]
        if self.cfg.expt.get("state_prep_postselect", False):
            n += 1
        return n + 1

    def collect_shots(self):
        """v1: (i0, q0, read_num), i0/q0 (reps * rounds, read_num); the buffer holds the last round only."""
        n = self._calculate_read_num()
        total = self.cfg.expt.reps * self.cfg.expt.get("rounds", 1)
        i, q = flat_shots(self)
        return i.reshape((total, n)), q.reshape((total, n)), n


class StateTomography1QExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        threshold = self.cfg.device.readout.threshold[0]
        reps, rounds = self.cfg.expt.reps, self.cfg.expt.get("rounds", 1)
        bases = list(self.cfg.expt.get("bases", TOMO_BASES))
        data = {"threshold": threshold, "reps": reps, "rounds": rounds, "bases": bases}
        for basis in tqdm(bases, desc="basis", disable=not progress):
            self.cfg.expt.tomo_basis = basis
            prog = StateTomography1QProgram(soccfg=self.soccfg, cfg=self.cfg)
            read_num = prog._calculate_read_num()
            check_reads(prog, read_num)
            prog.acquire_iq(self.im[self.cfg.aliases.soc], progress=progress)
            i0, _, _ = prog.collect_shots()
            data[f"i0_{basis}"] = i0
            data["read_num"] = read_num
            self.prog = prog
        self.data = data
        return data
