# -*- coding: utf-8 -*-
import matplotlib.pyplot as plt
import numpy as np
from qick import *
from qick.helpers import gauss
from slab import AttrDict, Experiment, dsfit
from tqdm import tqdm_notebook as tqdm

import fitting.fitting as fitter
from fitting.fit_display_classes import (
    GeneralFitting,
    RamseyFitting,
)
from experiments.MM_base import *
from experiments.qsim.qsim_base import *
from experiments.MM_dual_rail_base import MM_dual_rail_base
from fitting.fit_display import *


from experiments.qsim.kerr import *


############################################################
############################################################
############################################################
############################################################
############################################################
############################################################


##################################################################################
##########Slow-pi-ge-calibration##################################################
##################################################################################
import fitting.fitting as fitter
from fitting.fit_display_classes import AmplitudeRabiFitting




############################################################################################
############    Debugging Programs            ##############################################
############################################################################################

        # self.sync_all(self.us2cycles(20))
        
class ActiveResetVerificationProgram(QsimProgram):
    def initialize(self):
        """
        MM_base_init to pull basic info 
        Retrieves ch, freq, length, gain from csv for M1-Sx π/2 pulses
        """
        self.MM_base_initialize() # should take care of all the MM base (channel names, pulse names, readout )
        #TODO: this should use a config key to determine whether
        # to use floquet or gate (pi or pi/2) datasets
        self.swap_ds = self.cfg.device.storage._ds_floquet
        self.retrieve_swap_parameters()

        man_mode_no = self.cfg.expt.get('man_mode_no', 1)
        self.man_mode_idx = man_mode_no - 1  # using first manipulate channel index needs to be fixed at some point

        self.m1s_kwargs = [{
                'ch': self.m1s_ch[stor],
                'style': 'flat_top',
                'freq': self.m1s_freq[stor],
                'phase': 0,
                'gain': self.m1s_gain[stor],
                'length': self.m1s_length[stor],
                'waveform': self.m1s_wf_name[stor],
        } for stor in range(7)]

        if readout_mode(self.cfg.expt) == "wigner":
            self.displace_man(setup=True, play=False)

        self.sync_all(200)
    
    def core_pulses(self):
        pulse_cfg = self.prep_man_photon(1)
        # pulse_cfg2 = [
        #     ['man', 'M1', 'pi', 0]
        # ]
        pulse = self.get_prepulse_creator(pulse_cfg)
        # pulse2 = self.get_prepulse_creator(pulse_cfg2)
        self.sync_all()
        self.custom_pulse(AttrDict(self.cfg), pulse.pulse, prefix = 'prep_man_1')
        self.sync_all()
        # self.custom_pulse(AttrDict(self.cfg), pulse2.pulse, prefix = 'prep_man_1_f0g1')
        # self.sync_all()
        
class Qsimf0g1Sepctroscopy(QsimProgram):
    def initialize(self):
        super().initialize()
        # flux line modulation
        if self.cfg.expt.get("modulate_flux", False):
            qTest = self.qubits[0]
            _flux_ch = self.flux_low_ch[qTest] #from the parse_config method of MM base
            self.setup_and_pulse(ch=_flux_ch,
                                style="const",
                                freq=self.freq2reg(self.cfg.expt.flux_freq, gen_ch = _flux_ch), 
                                phase=0,
                                gain=self.cfg.expt.flux_drive_gain,
                                length=self.us2cycles(self.cfg.expt.length),
                                mode = "periodic")
        self.sync_all(10)

    def core_pulses(self):
        cfg = AttrDict(self.cfg)
        qTest = self.qubits[0]
        self.sync_all()
        _f_load_pulse = self.prep_man_photon(1)[0:2:1]
        _load_f_state = self.get_prepulse_creator(_f_load_pulse).pulse.tolist()
        # _man_unload_pulse = _man_load_pulse[-1:-3:-1] #reverse until ge
        # _unload_manipulate = self.get_prepulse_creator(_man_unload_pulse).pulse.tolist()
        self.custom_pulse(cfg, _load_f_state, prefix = "Load_Manipulate")
        self.sync_all()
        # f0g1 spectroscopy
        self.setup_and_pulse(
            ch=self.f0g1_ch[qTest],
            style="const",
            freq= self.freq2reg(self.cfg.expt.freq, gen_ch = self.f0g1_ch[qTest]), #sweep_params should be 'freqs'
            phase=0,
            gain=cfg.expt.gain,
            length=self.us2cycles(cfg.expt.length, gen_ch=self.f0g1_ch[qTest]))
        
        self.sync_all()  # align channels

        # post pulse
        # self.custom_pulse(cfg, _unload_manipulate, prefix = 'Unload_Manipulate')
        self.sync_all(self.us2cycles(0.05))
        
####################################################################################################################################################
######################## Codes for Darkmode Search. To be moved to somewhere########################################################################
####################################################################################################################################################

import fitting.fitting as fitter
from experiments.qsim.qsim_base import QsimExperiment, QsimProgram


from experiments.qsim.sideband_scramble import SidebandScrambleProgram

class SidebandScrambleDarkProgram(SidebandScrambleProgram):
    # man_reset: MM_base.man_reset (this class had a copy of it until 2026-11-05).

    def core_pulses(self):
        super().core_pulses() #already has sync_all at the last
        if self.cfg.expt.get("swap_man_dark", False):
            swap_stors = self.cfg.expt.swap_stors
            swap_stor_phases = [0.0] * len(swap_stors)

            if self.cfg.expt.update_phases:
                for _ in range(self.cfg.expt.floquet_cycle):
                    for i_stor, stor in enumerate(swap_stors):
                        for j_stor, stor_B in enumerate(swap_stors):
                            if stor_B != stor:
                                stor_B_name = f"M1-S{stor_B}"
                                stor_name = f"M1-S{stor}"
                                swap_stor_phases[j_stor] += self.swap_ds.get_phase_from(stor_B_name, stor_name)
                                swap_stor_phases[j_stor] = swap_stor_phases[j_stor] % 360
            
            stor_first, stor_last = self.cfg.expt.dark_swap_order
            list_index_start = swap_stors.index(stor_first)
            list_index_last = swap_stors.index(stor_last)

            n_first = self.m1s_pi_fracs[stor_first - 1] 
            n_last = self.m1s_pi_fracs[stor_last - 1] // 2
            first_stor_name = f"M1-S{stor_first}"
            last_stor_name = f"M1-S{stor_last}"

            if self.cfg.expt.get("second_rel_phase", 0) != 0:
                swap_stor_phases[list_index_last] += self.cfg.expt.second_rel_phase
                swap_stor_phases[list_index_last] = swap_stor_phases[list_index_last] % 360

            first_pulse_args = deepcopy(self.m1s_kwargs[stor_first - 1])
            second_pulse_args = deepcopy(self.m1s_kwargs[stor_last - 1])

            for _ in range(n_first): # full swap and phase update
                first_pulse_args['phase'] = self.deg2reg(swap_stor_phases[list_index_start], gen_ch=first_pulse_args['ch'])
                self.setup_and_pulse(**first_pulse_args)
                swap_stor_phases[list_index_last] += self.swap_ds.get_phase_from(last_stor_name, first_stor_name)
                swap_stor_phases[list_index_last] = swap_stor_phases[list_index_last] % 360
                self.sync_all(10)

            for _ in range(n_last):
                second_pulse_args['phase'] = self.deg2reg(swap_stor_phases[list_index_last], gen_ch=second_pulse_args['ch'])
                self.setup_and_pulse(**second_pulse_args)
                self.sync_all(10)
            
            self.sync_all()
