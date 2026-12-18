'''
Check version history for ECD running via this file 
Eesh 06/13/2025


'''


import matplotlib.pyplot as plt
import matplotlib.patches as mpl_patches
import numpy as np
from qick import *
from qick.helpers import gauss

from slab import Experiment, AttrDict
from tqdm import tqdm_notebook as tqdm

from copy import deepcopy # single shot dictionary cfg copy

from experiments.MM_base import *
from experiments.MM_dual_rail_base import *
from experiments.trust import TrustRule
from fitting.contract import curve, result_scalars
from fitting.parity import assess_vacuum_width
from fitting.wigner import WignerAnalysis
from fitting.fit_display_classes import GeneralFitting


class ParityGainProgram(MMRAveragerProgram):
    _pre_selection_filtering = True

    def __init__(self, soccfg, cfg):
        self.cfg = AttrDict(cfg)
        self.cfg.update(self.cfg.expt)

        # copy over parameters for the acquire method
        self.cfg.reps = cfg.expt.reps
        self.cfg.rounds = cfg.expt.rounds

        super().__init__(soccfg, self.cfg)


    def initialize(self):
        self.MM_base_initialize()
        cfg = AttrDict(self.cfg)
        qTest=0

        # declare register pages (gain)
        self.man_rp = [self.ch_page(self.man_ch[qTest])] # get register page for qubit_ch
        self.r_gain = self.sreg(self.man_ch[qTest], "gain") # get gain register for qubit_ch
        self.r_gain2 = 4 # dummy register for gain  (since multiple qubit pulses)
        self.safe_regwi(self.man_rp[qTest], self.r_gain2, self.cfg.expt.start) # set dummygain register to start value

        # cavity pulse param
        print(cfg.device.manipulate.f_ge[0])
        self.f_cavity = self.freq2reg(cfg.device.manipulate.f_ge[cfg.expt.manipulate - 1], gen_ch = self.man_ch[qTest])
        if cfg.expt.displace[0]:
            self.displace_sigma = self.us2cycles(cfg.expt.displace[1], gen_ch=self.man_ch[qTest])
            self.add_gauss(ch=self.man_ch[qTest],
                           name="displace",
                           sigma=self.displace_sigma,
                           length=self.displace_sigma*4)

        self.sync_all(200)


    def body(self):
        cfg=AttrDict(self.cfg)
        qTest=0

        # add cavity reset
        self.reset_and_sync()
        # active reset
        if self.cfg.expt.active_reset:
            params = MM_base.get_active_reset_params(cfg)
            self.active_reset(**params)

        # pre pulse
        if cfg.expt.prepulse:
            print(cfg.expt.pre_sweep_pulse)
            self.custom_pulse(cfg, cfg.expt.pre_sweep_pulse, prefix='Prepulse')

        #------------------------------------------------------------------------------------
        #  Now Parity Gain 
        #  Setup cavity pulse form
        if self.cfg.expt.displace[0]:
            self.set_pulse_registers(
                    ch=self.man_ch[qTest],
                    style="arb",
                    freq=self.f_cavity,
                    phase=self.deg2reg(0), 
                    gain=self.cfg.expt.start, # placeholder
                    waveform="displace")

        if self.cfg.expt.const_pulse[0]:
            self.set_pulse_registers(
                    ch=self.man_ch[qTest], 
                    style="const", 
                    freq=self.f_cavity, 
                    phase=self.deg2reg(0),
                    gain=self.cfg.expt.start, # placeholder
                    length=self.us2cycles(self.cfg.expt.const_pulse[1]),
                    gen_ch = self.man_ch[qTest])

        # Update gain and pulse  
        self.mathi(self.man_rp[qTest], self.r_gain, self.r_gain2, "+", 0) # update gain register
        self.pulse(ch = self.man_ch[qTest])
        self.sync_all() # align channels

        # Parity Measurement
        self.play_parity_pulse(0, second_phase=self.cfg.expt.phase_second_pulse, fast=self.cfg.expt.parity_fast)
        self.measure_wrapper()


    def update(self):
        qTest=0
        print('Updating gain register', self.cfg.expt.step)
        self.mathi(self.man_rp[qTest], self.r_gain2, self.r_gain2, '+', self.cfg.expt.step) # update gain register



class ParityGainExperiment(TrustRule, Experiment):
    """
    ParityGain Experiment
    Experimental Config:
    expt = dict(
        start: gain sweep start [us]
        step: gain sweep step
        expts: number steps in sweep
        reps: number averages per experiment
        rounds: number rounds to repeat experiment sweep
    )
    """

    def __init__(self, soccfg=None, path='', prefix='T1', config_file=None, progress=None):
        super().__init__(soccfg=soccfg, path=path, prefix=prefix, config_file=config_file, progress=progress)


    def acquire(self, progress=False, debug=False):
        num_qubits_sample = len(self.cfg.device.qubit.f_ge)
        self.format_config_before_experiment( num_qubits_sample)  
        data = {}

        if self.cfg.expt.single_shot:
            from experiments.MM_dual_rail_base import MM_dual_rail_base
            mm_dr_base = MM_dual_rail_base(self.cfg)
            data = mm_dr_base.run_single_shot(self, data, True)
            print('Single shot data:', data)

        # Calculate read_num to account for active_reset measurements
        read_num = 1
        if self.cfg.expt.active_reset:
            params = MM_base.get_active_reset_params(self.cfg)
            read_num += MMAveragerProgram.active_reset_read_num(**params)

        if 'pulse_correction' in self.cfg.expt:
            self.pulse_correction = self.cfg.expt.pulse_correction
        else:
            self.pulse_correction = False

        if 'parity_fast' in self.cfg.expt:
            self.cfg.expt.parity_fast = self.cfg.expt.parity_fast
        else:
            self.cfg.expt.parity_fast = False

        self.cfg.expt.phase_second_pulse = 180 # reset the phase of the second pulse        
        prog = ParityGainProgram(soccfg=self.soccfg, cfg=self.cfg)

        x_pts, avgi, avgq = prog.acquire(self.im[self.cfg.aliases.soc], threshold=None, load_pulses=True, progress=progress,
                                        #   debug=debug,
                                            readouts_per_experiment=read_num)

        data['idata'], data['qdata'] = prog.collect_shots()

        if self.cfg.expt.active_reset and self.cfg.expt.get('pre_selection_reset', False):
            # Reshape raw data to (expts, rounds * reps * read_num) for per-point filtering
            rounds = self.cfg.expt.rounds
            reps = self.cfg.expt.reps
            expts = self.cfg.expt.expts
            I_reshaped = np.reshape(np.transpose(
                np.reshape(data['idata'], (rounds, expts, reps, read_num)), (1, 0, 2, 3)),
                (expts, rounds * reps * read_num))
            Q_reshaped = np.reshape(np.transpose(
                np.reshape(data['qdata'], (rounds, expts, reps, read_num)), (1, 0, 2, 3)),
                (expts, rounds * reps * read_num))
            threshold = self.cfg.device.readout.threshold[self.cfg.expt.qubits[0]]
            avgi_list, avgq_list = [], []
            for ii in range(expts):
                mi, mq = GeneralFitting.filter_shots_per_point(
                    I_reshaped[ii], Q_reshaped[ii], read_num,
                    threshold=threshold, pre_selection=True)
                avgi_list.append(mi)
                avgq_list.append(mq)
            avgi = np.array(avgi_list)
            avgq = np.array(avgq_list)
        else:
            avgi = avgi[0][-1]  # Get last readout (actual measurement after active_reset)
            avgq = avgq[0][-1]

        amps = np.abs(avgi+1j*avgq)
        phases = np.angle(avgi+1j*avgq)

        data['xpts'] = x_pts
        data['avgi'] = avgi
        data['avgq'] = avgq
        data['amps'] = amps
        data['phases'] = phases

        if self.pulse_correction:
            self.cfg.expt.phase_second_pulse = 0 # reset the phase of the second pulse
            prog = ParityGainProgram(soccfg=self.soccfg, cfg=self.cfg)
            x_pts, avgi, avgq = prog.acquire(self.im[self.cfg.aliases.soc], threshold=None, load_pulses=True, progress=progress,
                                            # debug=debug,
                                            readouts_per_experiment=read_num)

            _idata, _qdata = prog.collect_shots()

            if self.cfg.expt.active_reset and self.cfg.expt.get('pre_selection_reset', False):
                rounds = self.cfg.expt.rounds
                reps = self.cfg.expt.reps
                expts = self.cfg.expt.expts
                I_reshaped = np.reshape(np.transpose(
                    np.reshape(_idata, (rounds, expts, reps, read_num)), (1, 0, 2, 3)),
                    (expts, rounds * reps * read_num))
                Q_reshaped = np.reshape(np.transpose(
                    np.reshape(_qdata, (rounds, expts, reps, read_num)), (1, 0, 2, 3)),
                    (expts, rounds * reps * read_num))
                threshold = self.cfg.device.readout.threshold[self.cfg.expt.qubits[0]]
                avgi_list, avgq_list = [], []
                for ii in range(expts):
                    mi, mq = GeneralFitting.filter_shots_per_point(
                        I_reshaped[ii], Q_reshaped[ii], read_num,
                        threshold=threshold, pre_selection=True)
                    avgi_list.append(mi)
                    avgq_list.append(mq)
                avgi = np.array(avgi_list)
                avgq = np.array(avgq_list)
            else:
                avgi = avgi[0][0]
                avgq = avgq[0][0]

            amps = np.abs(avgi+1j*avgq)
            phases = np.angle(avgi+1j*avgq)
            data['xpts'] = np.append(data['xpts'], x_pts)
            data['avgi'] = np.append(data['avgi'], avgi)
            data['avgq'] = np.append(data['avgq'], avgq)
            data['amps'] = np.append(data['amps'], amps)
            data['phases'] = np.append(data['phases'], phases)

            data['idata'] = np.append(data['idata'], _idata)
            data['qdata'] = np.append(data['qdata'], _qdata)

        self.data=data
        return data


    def analyze(self, data=None, **kwargs):
        if data is None:
            data=self.data

        # check if scale is in kwargs
        scale = kwargs.get('scale', self.cfg.expt.scaling_amplitude)
        plot = kwargs.get('plot', False)
        print('plot:', plot)
        if 'pulse_correction' in self.cfg.expt and self.cfg.expt.pulse_correction:
            data_minus = {}
            data_plus = {}
            # split the idata, qdata into two parts
            data_minus["idata"] = data['idata'][: len(data['idata'])//2]
            data_minus["qdata"] = data['qdata'][: len(data['qdata'])//2]
            data_minus["xpts"] = data['xpts'][: len(data['xpts'])//2]
            data_plus["idata"] = data['idata'][len(data['idata'])//2:]
            data_plus["qdata"] = data['qdata'][len(data['qdata'])//2:]
            data_plus["xpts"] = data['xpts'][len(data['xpts'])//2:]

            wigner_analysis_minus = WignerAnalysis(data_minus, config=self.cfg)
            wigner_analysis_plus = WignerAnalysis(data_plus, config=self.cfg)

            pe_plus = wigner_analysis_plus.bin_ss_data()
            pe_minus = wigner_analysis_minus.bin_ss_data()
            parity_plus = (1 - pe_plus) - pe_plus
            parity_minus = (1 - pe_minus) - pe_minus
            parity = (parity_minus - parity_plus) / 2
            gain_to_alpha, result, ydata = wigner_analysis_minus.get_gain_to_alpha(parity, initial_guess=[0.001], plot=plot, scale=scale)
            data['gain_to_alpha'] = gain_to_alpha
            data['parity'] = parity
            # if scale is True, also return scale factor
            if scale:
                data['scale'] = result.x[1] if len(result.x) > 1 else 1.0

        else:
            wigner_analysis = WignerAnalysis(data, config=self.cfg)
            pe = wigner_analysis.bin_ss_data()
            parity = (1 - pe) - pe
            gain_to_alpha, result, ydata = wigner_analysis.get_gain_to_alpha(parity, initial_guess=[0.001], plot=plot, scale=scale)
            data['gain_to_alpha'] = gain_to_alpha
            data['parity'] = parity
            # if scale is True, also return scale factor
            if scale:
                data['scale'] = result.x[1] if len(result.x) > 1 else 1.0

        # gain_to_alpha and the alpha scale from the vacuum width (fitting.parity.assess_vacuum_width, offset fixed at
        # 0; autocal's manipulate.gain_to_alpha), started at the WignerAnalysis value; trust rule
        x = np.asarray(data['xpts'], float)[:len(data['parity'])]          # with pulse_correction: the 'minus' gains
        self.trust_result = assess_vacuum_width(x, data['parity'], g2a_start=float(data['gain_to_alpha']))
        data.update(result_scalars(self.trust_result, 'vacuum_'))
        return data


    def display(self, data=None, fit=True, **kwargs):
        """The vacuum parity against the displacement gain, with the vacuum-width fit (analyze() first)."""
        if data is None:
            data = self.data
        if 'parity' not in data:
            self.analyze(data)
        r = getattr(self, 'trust_result', None)
        y = np.asarray(data['parity'], float)
        x = np.asarray(data['xpts'], float)[:len(y)]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(x, y, 'o', ms=4, label='parity')
        if fit and r is not None:
            xx = np.linspace(x.min(), x.max(), 500)
            ax.plot(xx, curve(r, xx), '-', label=f"gain_to_alpha {r['gain_to_alpha']:.5g} +/- {r['gain_to_alpha_err']:.2g}, "
                                                 f"contrast {r['contrast']:.3f} ({r['reason'] or 'ok'})")
        ax.set_xlabel('displacement gain [DAC]')
        ax.set_ylabel('vacuum parity')
        ax.legend(fontsize=8)
        fig.tight_layout()
        plt.show()
        return fig

    def save_data(self, data=None):
        print(f'Saving {self.fname}')
        super().save_data(data=data)
        return self.fname
