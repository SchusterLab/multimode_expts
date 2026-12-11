"""Debugging programs of experiments/qsim/t2_cavity_fluxexcursion.py on tProc v2.

The v1 module star-imports experiments.qsim.kerr; this one re-exports the v2 Kerr ports
(mmlab/experiments/qsim/kerr.py) under the same names. Its own programs (no Experiment classes in v1):

* ActiveResetVerificationProgram: v1's own initialize (MM_base_initialize, Floquet dataset rows, man_mode_idx,
  flat_top m1s_kwargs, displacement set-up for the 'wigner' readout, 200 v1 cycles) and core_pulses: sync, the
  prep_man_photon(1) table (prefix 'prep_man_1'), sync. Body and readout are the template's.
* Qsimf0g1Sepctroscopy (v1's spelling): FluxDriveF0g1SpectroscopyProgram (flux_amplitude_calibration.py) with v1's
  key `modulate_flux` for the periodic flux pulse in initialize, and no flux pulse in the core.
* SidebandScrambleDarkProgram: the v2 SidebandScrambleProgram (mmlab/experiments/qsim/sideband_scramble.py), then,
  with swap_man_dark, the dark-mode swap: the phases the scramble left (recomputed from zero over floquet_cycle
  cycles with update_phases, as v1), [second_rel_phase added to the last mode], pi_frac(first) swaps of the first
  mode of dark_swap_order (each advancing the last mode's phase by phase_from(M1-S<last>, M1-S<first>)), then
  pi_frac(last) // 2 swaps of the last mode, each swap followed by 10 v1 tProc cycles, then a sync. The swaps are
  declared once and played with run-time phases (pulse_with_phase), as in the scramble.

Deviations from v1 (and v1 behaviour kept although it looks wrong)
-----------------------------------------------------------------
* Those of mmlab/experiments/qsim/qsim_base.py and flux_amplitude_calibration.py (the flux pulse length in the v1
  tProc clock, kept; the periodic pulse replaced by reset_and_sync at every shot, kept).
* SidebandScrambleDarkProgram: those of sideband_scramble.py (10 v1 tProc cycles after each swap are delay_auto(10 /
  430.08 MHz), rounded to the v2 tick; run-time phases). Kept from v1: the phases are recomputed from M1-S<n> rows,
  whatever storage_man_modes says, and the first swap plays at t='auto' right after the scramble's sync.
* ActiveResetVerificationProgram: as v1, the Floquet envelopes are not declared (v1 did not add the pi_m1si
  waveforms in this initialize), so m1s_kwargs carry envelope None and cannot be played; nothing plays them. As v1,
  init_alpha without the 'wigner' readout has no displacement set up and fails (v1 AttributeError, here too).
"""
from __future__ import annotations

from copy import deepcopy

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
from mmlab.experiments.qsim.sideband_scramble import SCRAMBLE_SYNC_V1_CYCLES, SidebandScrambleProgram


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


class SidebandScrambleDarkProgram(SidebandScrambleProgram):
    def core_pulses(self):
        super().core_pulses()          # ends with a sync (v1)
        e = self.cfg.expt
        if not e.get("swap_man_dark", False):
            return
        swap_stors = e.swap_stors
        swap_stor_phases = [0.0] * len(swap_stors)
        if e.update_phases:
            for _ in range(e.floquet_cycle):
                for stor in swap_stors:
                    for j_stor, stor_B in enumerate(swap_stors):
                        if stor_B != stor:
                            swap_stor_phases[j_stor] += self.swap_ds.get_phase_from(f"M1-S{stor_B}", f"M1-S{stor}")
                            swap_stor_phases[j_stor] = swap_stor_phases[j_stor] % 360

        stor_first, stor_last = e.dark_swap_order
        i_first, i_last = swap_stors.index(stor_first), swap_stors.index(stor_last)
        n_first = self.m1s_pi_fracs[stor_first - 1]
        n_last = self.m1s_pi_fracs[stor_last - 1] // 2
        if e.get("second_rel_phase", 0) != 0:
            swap_stor_phases[i_last] = (swap_stor_phases[i_last] + e.second_rel_phase) % 360
        first_args = deepcopy(self.m1s_kwargs[stor_first - 1])
        second_args = deepcopy(self.m1s_kwargs[stor_last - 1])
        sync_us = SCRAMBLE_SYNC_V1_CYCLES / HW.V1_TPROC_MHZ
        for _ in range(n_first):
            self._play_swap(first_args, swap_stor_phases[i_first])
            swap_stor_phases[i_last] += self.swap_ds.get_phase_from(f"M1-S{stor_last}", f"M1-S{stor_first}")
            swap_stor_phases[i_last] = swap_stor_phases[i_last] % 360
            self.delay_auto(sync_us)
        for _ in range(n_last):
            self._play_swap(second_args, swap_stor_phases[i_last])
            self.delay_auto(sync_us)
        self.delay_auto()
