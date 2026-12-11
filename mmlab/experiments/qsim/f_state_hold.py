"""|f,n> hold on tProc v2. v1: experiments/qsim/f_state_hold.py (hold_points, FStateHoldProgram,
FStateHoldExperiment).

FStateHoldProgram: the v2 HistogramProgram (mmlab/experiments/single_qubit/single_shot.py: phase reset, [active
reset], [prepulse], [ge pi if e or f], sync, [ef pi if f], sync, measurement) with one point of
hold_points(hold_ns, hold_waits) as its settings, set in body as v1 does: a reference g / e / f (standard qubit pi
pulses, no prepulse) or |f,n> held for `wait` us (the gate-based prepulse: the M1 Fock-n ladder of
prep_man_fock_state, g_n-e_n pi, e_n-f_n pi, a wait). readouts_per_shot and hold_pulses are v1's (pure).
FStateHoldExperiment: v1's sweep_axes (hold_index), analyze (fitting/qsim/f_hold.py) and display on the v2
QsimExperiment acquire (one program per point, raw shots in v1's flat order).

Deviations from v1 (and v1 behaviour kept although it looks wrong)
-----------------------------------------------------------------
* Those of single_shot.py (none intended) and qsim_base.py (shot order; the trigger count of each program is checked
  against readouts_per_shot).
* Kept from v1: the point settings are written into a copy of cfg.expt (v1 __init__), so the Experiment's config is
  not changed; cfg.expt.active_reset must be present (HistogramProgram reads it without a default, as v1), although
  the v1 module docstring calls it optional; the hold's wait is a zero-gain row of the gate table, played as a wait.
"""
from __future__ import annotations

from experiments.qsim import f_state_hold as _v1
from experiments.qsim.f_state_hold import REFERENCES, hold_points  # noqa: F401  (v1's)
from mmlab.experiments.qsim.qsim_base import QsimExperiment
from mmlab.experiments.single_qubit.single_shot import HistogramProgram
from slab import AttrDict

_V1 = _v1.FStateHoldProgram


class FStateHoldProgram(HistogramProgram):
    """One point of the hold scan (v1 docstring)."""

    readouts_per_shot = _V1.__dict__["readouts_per_shot"]
    hold_pulses = _V1.hold_pulses

    def __init__(self, soccfg, cfg, **kw):
        cfg = AttrDict(cfg)
        cfg.expt = AttrDict(cfg.expt)                 # the point keys go into this copy only (v1)
        super().__init__(soccfg, cfg, **kw)

    def _body(self, cfg):
        expt = cfg.expt
        state, wait = hold_points(expt.hold_ns, expt.hold_waits)[expt.hold_index]
        is_reference = state in REFERENCES
        expt.pulse_e = state in ("e", "f")
        expt.pulse_f = state == "f"
        expt.prepulse = not is_reference
        expt.gate_based = True
        expt.pre_sweep_pulse = [] if is_reference else self.hold_pulses(int(state), float(wait))
        super()._body(cfg)


class FStateHoldExperiment(QsimExperiment, _v1.FStateHoldExperiment):
    """g/e/f references and |f,n> holds in one job (v1), with the v2 acquire."""

    default_program = FStateHoldProgram
