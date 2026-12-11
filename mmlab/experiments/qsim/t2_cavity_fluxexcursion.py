"""Debugging programs of experiments/qsim/t2_cavity_fluxexcursion.py on tProc v2.

The v1 module star-imports experiments.qsim.kerr; this one re-exports the v2 Kerr ports
(mmlab/experiments/qsim/kerr.py) under the same names. Its own programs (no Experiment classes in v1):

* ActiveResetVerificationProgram: v1's own initialize (MM_base_initialize, Floquet dataset rows, man_mode_idx,
  flat_top m1s_kwargs, displacement set-up for the 'wigner' readout, 200 v1 cycles) and core_pulses: sync, the
  prep_man_photon(1) table (prefix 'prep_man_1'), sync. Body and readout are the template's.
* Qsimf0g1Sepctroscopy (v1's spelling): FluxDriveF0g1SpectroscopyProgram (flux_amplitude_calibration.py) with v1's
  key `modulate_flux` for the periodic flux pulse in initialize, and no flux pulse in the core.
* SidebandScrambleDarkProgram: STUB. Its v1 parent, experiments/qsim/sideband_scramble.py SidebandScrambleProgram,
  is not ported to v2 (the Floquet train it plays is FloquetProgram's job on v2, with its own phase ledger and
  timing; porting the parent is a separate piece of work). Building it raises NotImplementedError.

Deviations from v1 (and v1 behaviour kept although it looks wrong)
-----------------------------------------------------------------
* Those of mmlab/experiments/qsim/qsim_base.py and flux_amplitude_calibration.py (the flux pulse length in the v1
  tProc clock, kept; the periodic pulse replaced by reset_and_sync at every shot, kept).
* ActiveResetVerificationProgram: as v1, the Floquet envelopes are not declared (v1 did not add the pi_m1si
  waveforms in this initialize), so m1s_kwargs carry envelope None and cannot be played; nothing plays them. As v1,
  init_alpha without the 'wigner' readout has no displacement set up and fails (v1 AttributeError, here too).
"""
from __future__ import annotations

from mmlab import hw as HW
from mmlab.experiments.qsim.flux_amplitude_calibration import FluxDriveF0g1SpectroscopyProgram
from mmlab.experiments.qsim.kerr import (  # noqa: F401  (v1 star-imported experiments.qsim.kerr)
    KerrCavityRamseyExperiment,
    KerrCavityRamseyProgram,
    KerrEngBaseProgram,
    KerrStarkProgram,
    KerrWaitProgram,
)
from mmlab.experiments.qsim.qsim_base import INIT_SYNC_V1_CYCLES, QsimProgram, readout_mode


class ActiveResetVerificationProgram(QsimProgram):
    def initialize(self):
        self.MM_base_initialize()
        self.swap_ds = self.cfg.device.storage._ds_floquet
        self.retrieve_swap_parameters()
        self.man_mode_idx = self.cfg.expt.get('man_mode_no', 1) - 1
        self.m1s_kwargs = [dict(ch=self.m1s_ch[s], style='flat_top', freq=self.m1s_freq[s], phase=0,
                                gain=self.m1s_gain[s], length=self.m1s_length[s], waveform=self.m1s_wf_name[s],
                                envelope=None) for s in range(7)]
        if readout_mode(self.cfg.expt) == "wigner":
            self.displace_man(setup=True, play=False)
        self.delay_auto(INIT_SYNC_V1_CYCLES / HW.V1_TPROC_MHZ)

    def core_pulses(self):
        pulse = self.get_prepulse_creator(self.prep_man_photon(1))
        self.delay_auto()
        self.custom_pulse(self.cfg, pulse.pulse, prefix='prep_man_1')
        self.delay_auto()


class Qsimf0g1Sepctroscopy(FluxDriveF0g1SpectroscopyProgram):
    INIT_FLAG = "modulate_flux"
    CORE_FLAG = None


class SidebandScrambleDarkProgram(QsimProgram):
    def __init__(self, *a, **k):
        raise NotImplementedError(
            "SidebandScrambleDarkProgram is not ported to tProc v2: its v1 parent SidebandScrambleProgram "
            "(experiments/qsim/sideband_scramble.py) has no v2 port yet")
