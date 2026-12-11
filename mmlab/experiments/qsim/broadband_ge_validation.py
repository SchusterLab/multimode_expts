"""Broadband ge pi validation on tProc v2. v1: experiments/qsim/broadband_ge_validation.py (no Experiment class in
v1: run it with QsimExperiment(program=BroadbandGeValidationProgram), sweeping validation_photon_number and
validation_case).

v1's own initialize (MM_base_initialize, 200 v1 cycles; no Floquet rows) and body: reset_and_sync;
[active_reset, pre_relax_delay]; one table (prefix 'ge_broadband_validation_') between two syncs: prep_man_photon(n),
[g<n>-e<n> pi for the e cases 1, 3, 5], [qubit ge_broadband pi for cases 2, 3 | validation_inverse_pairs (default 4)
pairs of ge_broadband pi at 0 and 180 deg for cases 4, 5]; measure_wrapper. The six cases are listed in v1's
docstring.

Deviations from v1 (and v1 behaviour kept although it looks wrong)
-----------------------------------------------------------------
* Those of mmlab/experiments/qsim/qsim_base.py and custom_pulse (mmlab/base.py).
* Kept from v1: the readout is always the plain qubit readout; the template's readout modes and parity_check are not
  played (a config asking for them fails the lane check in QsimExperiment).
"""
from __future__ import annotations

from experiments.MM_base import MM_base
from mmlab import hw as HW
from mmlab.experiments.qsim.qsim_base import INIT_SYNC_V1_CYCLES, QsimProgram


class BroadbandGeValidationProgram(QsimProgram):
    def initialize(self):
        self.MM_base_initialize()
        self.delay_auto(INIT_SYNC_V1_CYCLES / HW.V1_TPROC_MHZ)

    def body(self):
        cfg = self.cfg
        e = cfg.expt
        n = int(e.validation_photon_number)
        case = int(e.validation_case)
        if n not in (0, 1, 2, 3):
            raise ValueError(f"validation_photon_number must be 0, 1, 2, or 3; got {n}")
        if case not in (0, 1, 2, 3, 4, 5):
            raise ValueError("validation_case must be 0 (g ref), 1 (e ref), 2 (g->e), 3 (e->g), "
                             "4 (g inverse pairs), or 5 (e inverse pairs)")

        self.reset_and_sync()
        if e.get('active_reset', False):
            self.active_reset(**MM_base.get_active_reset_params(cfg))
            if e.get('pre_relax_delay', 0) > 0:
                self.delay_auto(float(e.pre_relax_delay))

        seq = self.prep_man_photon(n)
        if case in (1, 3, 5):
            seq.append(['multiphoton', f'g{n}-e{n}', 'pi', 0.0])
        if case in (2, 3):
            seq.append(['qubit', 'ge_broadband', 'pi', 0.0])
        elif case in (4, 5):
            pairs = int(e.get('validation_inverse_pairs', 4))
            if pairs < 1:
                raise ValueError("validation_inverse_pairs must be at least 1")
            for _ in range(pairs):
                seq.append(['qubit', 'ge_broadband', 'pi', 0.0])
                seq.append(['qubit', 'ge_broadband', 'pi', 180.0])
        if seq:
            pulse = self.get_prepulse_creator(seq)
            self.delay_auto()
            self.custom_pulse(cfg, pulse.pulse, prefix='ge_broadband_validation_')
            self.delay_auto()
        self.measure_wrapper()
