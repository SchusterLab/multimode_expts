# -*- coding: utf-8 -*-
"""Floquet displacement Kerr: D(alpha), closed Floquet pairs, D(alpha).

Split out of ``floquet_dark_mode_readout.py`` unchanged. The Program and the
Experiment sat 3,300 lines apart there; the whole acquire/analyze/display
triple is local here.
"""
import numpy as np

from experiments.cavity_kerr_analysis import CavityKerrRamseyAnalysis
from experiments.qsim.qsim_base import QsimExperiment
from fitting.cavity_kerr import gain_sweep_traces
from experiments.qsim.floquet_train import FloquetProgram

class FloquetDisplacementKerrProgram(FloquetProgram):
    """
    D(alpha) -> closed Floquet pairs -> D(alpha) -> vacuum readout using `slow_pi_ge`.
    Now displacement pulse entirely relies on displace_man, which receives complex
    alpha and converts it into magnitude and phase.
    Here, the prepulse and postpulse is turned off, as relying on prepulse and postpulse
    seemed unstraightforward.
    
    """

    def initialize(self):
        ecfg = self.cfg.expt
        ecfg.prepulse = False #Enforcing prepulse to be off
        ecfg.postpulse = False #Enforcing postpulse to be off
        ecfg.init_stor = 0
        ecfg.ro_stor = 0
        ecfg.readout = "slow_pi_ge"
        gain_to_alpha = self.cfg.device.manipulate.gain_to_alpha
        if isinstance(gain_to_alpha, (list, tuple, np.ndarray)):
            gain_to_alpha = gain_to_alpha[ecfg.man_mode_no - 1]
        ecfg.init_alpha = ecfg.displace_gain * gain_to_alpha
        super().initialize()
        self.floquet_cycle_us = self.calculate_floquet_cycle_us()
        ecfg.floquet_cycle_us = self.floquet_cycle_us

    def core_pulses(self):
        ecfg = self.cfg.expt
        swap_stors = list(ecfg.swap_stors)
        phase_offsets = [0.] * len(swap_stors)
        self.displace_man(alpha=ecfg.init_alpha, setup=False, play=True)
        self._play_closed_floquet_cycle_pairs(ecfg.n_cycle_pair, phase_offsets, swap_stors)
        time_us = 2 * ecfg.n_cycle_pair * self.floquet_cycle_us
        # Same gain/sign as the first displacement; only the known Ramsey frame advances.
        second_alpha = ecfg.init_alpha * np.exp(-2j * np.pi * ecfg.ramsey_freq * time_us)
        self.displace_man(alpha=second_alpha, setup=False, play=True)
        self.sync_all()


class FloquetDisplacementKerrExperiment(CavityKerrRamseyAnalysis, QsimExperiment):
    """D(alpha), n closed Floquet cycle pairs, D(alpha'): a 2D sweep of displace_gain and n_cycle_pair.

    analyze/display: one global fit of all gains (experiments/cavity_kerr_analysis.py, fitting/cavity_kerr.py), with
    the wait 2 n_cycle_pair floquet_cycle_us (the time the Ramsey frame uses; the gaps around the train are not
    counted) and the drive at device.manipulate.f_ge of man_mode_no. The fit model is one undriven Kerr mode: during
    the wait the field is swapped through the storages and back, so K and D are the effective values of the whole
    Floquet sequence for the displaced state, not those of one mode.
    """

    def acquire(self, progress=False, debug=False):
        data = super().acquire(progress=progress, debug=debug)
        data["floquet_cycle_us"] = self.prog.floquet_cycle_us
        self.cfg.expt.floquet_cycle_us = self.prog.floquet_cycle_us
        return data

    def kerr_ramsey_inputs(self, data):
        """One trace per displace_gain (rows of avgi), wait 2 n_cycle_pair floquet_cycle_us."""
        cfg = self.kerr_cfg(data)
        e = cfg.expt
        z, pairs, gains = np.asarray(data["avgi"], float), data["xpts"], data["ypts"]
        if list(e.get("swept_params", ["displace_gain"]))[0] != "displace_gain":     # displace_gain is the inner axis
            z, pairs, gains = z.T, data["ypts"], data["xpts"]
        t_us = 2 * np.asarray(pairs, float) * float(data["floquet_cycle_us"])
        drive = float(cfg.device.manipulate.f_ge[int(e.get("man_mode_no", 1)) - 1])
        return gain_sweep_traces(t_us, z, gains, drive), float(e.ramsey_freq), self.kerr_gain_to_alpha(cfg)
