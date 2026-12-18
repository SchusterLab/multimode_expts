import matplotlib.pyplot as plt
import matplotlib.patches as mpl_patches
import numpy as np
from qick import *
from qick.helpers import gauss

from slab import Experiment, AttrDict
from tqdm import tqdm_notebook as tqdm

from fitting.fit_display_classes import GeneralFitting
from experiments.MM_base import *
from experiments.trust import TrustRule
from fitting.contract import curve, result_scalars
from fitting.parity import assess_parity_revival
class ParityDelayProgram(MMAveragerProgram):
    _pre_selection_filtering = True

    def __init__(self, soccfg, cfg):
        self.cfg = AttrDict(cfg)
        self.cfg.update(self.cfg.expt)

        # copy over parameters for the acquire method
        self.cfg.reps = cfg.expt.reps
        self.cfg.rounds = cfg.expt.rounds

        super().__init__(soccfg, self.cfg)

    def initialize(self):
        self.MM_base_initialize() # should take care of all the MM base (channel names, pulse names, readout )
        cfg = AttrDict(self.cfg)

        self.sync_all(200)


    def body(self):
        cfg=AttrDict(self.cfg)
        qTest = self.qubits[0] 

        # phase reset
        self.reset_and_sync()

        # active reset
        if cfg.expt.active_reset:
            params = MM_base.get_active_reset_params(cfg)
            self.active_reset(**params)

        self.sync_all(self.us2cycles(0.2))

        # if cfg.expt.prepulse:
        #     creator = self.get_prepulse_creator(cfg.expt.pre_gate_sweep_pulse)
        #     self.custom_pulse(cfg, creator.pulse.tolist(), prefix = '')
        #     # self.custom_pulse(cfg, cfg.expt.pre_sweep_pulse, prefix='pre')

        if cfg.expt.prepulse:
            if cfg.expt.gate_based: 
                creator = self.get_prepulse_creator(cfg.expt.pre_sweep_pulse)
                self.custom_pulse(cfg, creator.pulse.tolist(), prefix = 'pre_')
            else: 
                self.custom_pulse(cfg, cfg.expt.pre_sweep_pulse, prefix = 'pre_')

        if cfg.expt.parity_fast:
            f_ge = cfg.device.multiphoton.hpi['gn-en']['frequency'][0]
            gain = cfg.device.multiphoton.hpi['gn-en']['gain'][0]
            sigma = cfg.device.multiphoton.hpi['gn-en']['sigma'][0]
            
            f_ge_reg = self.freq2reg(f_ge, gen_ch=self.qubit_chs[qTest])
            _sigma = self.us2cycles(sigma, gen_ch=self.qubit_chs[qTest])

            mode_index = cfg.expt.get('man_mode_no', qTest + 1) - 1
            theta_2 =180 + cfg.expt.length_placeholder*2*np.pi*cfg.device.manipulate.revival_stark_shift[mode_index]*180/np.pi # 180 degrees phase shift for the second half of the parity pulse
            # define the angle modulo 360
            theta_2 = theta_2 % 360
            print('theta_2:', theta_2)
            theta_2_reg = self.deg2reg(theta_2, self.qubit_chs[qTest])
            self.add_gauss(ch=self.qubit_chs[qTest], name="hpi_qubit_ge", sigma=_sigma, length=_sigma*4)
            self.setup_and_pulse(ch=self.qubit_chs[qTest], style="arb", freq=f_ge_reg, phase=self.deg2reg(0), gain=gain, waveform="hpi_qubit_ge")
            self.setup_and_pulse(ch=self.qubit_chs[qTest], style="const", freq=f_ge_reg, phase=self.deg2reg(0), gain=0, length=self.us2cycles(cfg.expt.length_placeholder, gen_ch=self.qubit_chs[qTest]))
            self.setup_and_pulse(ch=self.qubit_chs[qTest], style="arb", freq=f_ge_reg, phase=theta_2_reg, gain=gain, waveform="hpi_qubit_ge")

        else:
            # self.setup_and_pulse(ch=self.qubit_chs[qTest], style="arb", freq=self.f_ge_reg[qTest], phase=self.deg2reg(0), gain=self.hpi_ge_gain, waveform="hpi_qubit_ge")
            # self.setup_and_pulse(ch=self.qubit_chs[qTest], style="const", freq=self.f_ge_reg[qTest], phase=self.deg2reg(0), gain=0, length=self.us2cycles(cfg.expt.length_placeholder, gen_ch=self.qubit_chs[qTest]))
            # self.setup_and_pulse(ch=self.qubit_chs[qTest], style="arb", freq=self.f_ge_reg[qTest], phase=self.deg2reg(180, self.qubit_chs[qTest]), gain=self.hpi_ge_gain, waveform="hpi_qubit_ge")

            parity_str = self.get_parity_str()
            parity_str[1][1] = cfg.expt.length_placeholder  # set the wait time in the parity string
            parity_pulse = self.get_prepulse_creator(parity_str)
            self.custom_pulse(cfg, parity_pulse.pulse.tolist())
        # self.wait_all(self.us2cycles(0.01)) # wait for the time stored in the wait variable register

        self.measure_wrapper()


class ParityDelayExperiment(TrustRule, Experiment):
    """
    ParityDelay Experiment
    Experimental Config:
    expt = dict(
        start: wait time sweep start [us]
        step: wait time sweep step
        expts: number steps in sweep
        reps: number averages per experiment
        rounds: number rounds to repeat experiment sweep
    )
    """

    def __init__(self, soccfg=None, path='', prefix='T1', config_file=None, progress=None):
        super().__init__(soccfg=soccfg, path=path, prefix=prefix, config_file=config_file, progress=progress)

    def acquire(self, progress=False, debug=False):
        q_ind = self.cfg.expt.qubits[0]
        num_qubits_sample = len(self.cfg.device.qubit.f_ge)
        for subcfg in (self.cfg.device.readout, self.cfg.device.qubit, self.cfg.hw.soc):
            for key, value in subcfg.items():
                if isinstance(value, dict):
                    for key2, value2 in value.items():
                        for key3, value3 in value2.items():
                            if not(isinstance(value3, list)):
                                value2.update(
                                    {key3: [value3]*num_qubits_sample})
                elif not(isinstance(value, list)):
                    subcfg.update({key: [value]*num_qubits_sample})


        lengths = self.cfg.expt["start"] + self.cfg.expt["step"] * np.arange(self.cfg.expt["expts"])

        # Calculate read_num to account for active_reset measurements
        read_num = 1
        if self.cfg.expt.active_reset:
            params = MM_base.get_active_reset_params(self.cfg)
            read_num += MMAveragerProgram.active_reset_read_num(**params)

        data={"xpts":[], "avgi":[], "avgq":[], "amps":[], "phases":[], "idata":[], "qdata":[]}

        for length in tqdm(lengths, disable=not progress):
            self.cfg.expt.length_placeholder = float(length)
            lengthrabi = ParityDelayProgram(soccfg=self.soccfg, cfg=self.cfg)
            self.prog = lengthrabi
            avgi, avgq = lengthrabi.acquire(self.im[self.cfg.aliases.soc], threshold=None, load_pulses=True, progress=False, debug=debug,
                                            readouts_per_experiment=read_num )      
            idata, qdata = lengthrabi.collect_shots()
            data["idata"].append(idata)
            data["qdata"].append(qdata)

            if self.cfg.expt.active_reset and self.cfg.expt.get('pre_selection_reset', False):
                avgi_val, avgq_val = GeneralFitting.filter_shots_per_point(
                    idata, qdata, read_num,
                    threshold=self.cfg.device.readout.threshold[self.cfg.expt.qubits[0]],
                    pre_selection=True)
            else:
                avgi_val = avgi[0][-1]
                avgq_val = avgq[0][-1]

            amp = np.abs(avgi_val+1j*avgq_val)
            phase = np.angle(avgi_val+1j*avgq_val)
            data["xpts"].append(length)
            data["avgi"].append(avgi_val)
            data["avgq"].append(avgq_val)
            data["amps"].append(amp)
            data["phases"].append(phase)                             

        
        self.data=data
        return data

    def analyze(self, data=None, fit=True, fitparams=None, **kwargs):
        """fitting.parity.assess_parity_revival on the I channel (last point left out): the revival time (the first
        extremum opposite to the start; param_to_calib 'length', one photon in M1) and the oscillation frequency freq
        (|chi|, or the AC Stark shift for param_to_calib 'ac_stark_shift'), with the trust rule. fitparams: start
        values {amp, freq, phase_deg, decay, offset} (autocal and the notebook use amp 100, freq 0.1, phase 0).
        -> data with ``revival_*``; the result is ``self.trust_result``."""
        if data is None:
            data = self.data
        if not fit:
            self.trust_result = None
            return data
        self.trust_result = assess_parity_revival(data['xpts'], data['avgi'], start=fitparams)
        data.update(result_scalars(self.trust_result, 'revival_'))
        return data

    def display(self, data=None, fit=True, **kwargs):
        if data is None:
            data = self.data
        r = getattr(self, 'trust_result', None)
        if fit and r is None:
            self.analyze(data)
            r = self.trust_result
        t = np.asarray(data['xpts'], float)
        fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
        axs[0].set_title('Parity delay')
        for ax, ch in zip(axs, ('avgi', 'avgq')):
            ax.plot(t[:-1], np.asarray(data[ch])[:-1], 'o-', ms=3)
            ax.set_ylabel(f"{'I' if ch == 'avgi' else 'Q'} [ADC units]")
        if fit and r is not None:
            tt = np.linspace(t[0], t[-2], 1000)
            axs[0].plot(tt, curve(r, tt), label=f"revival {r['revival_time']:.4g} +/- {r['revival_time_err']:.2g} us, "
                                                f"freq {r['freq']:.4g} MHz ({r['reason'] or 'ok'})")
            if np.isfinite(r['revival_time']):
                axs[0].axvline(r['revival_time'], color='0.2', ls='--')
            axs[0].legend(fontsize=8)
        axs[1].set_xlabel('Wait Time [us]')
        fig.tight_layout()
        plt.show()
        return fig

    def save_data(self, data=None):
        print(f'Saving {self.fname}')
        super().save_data(data=data)
        return self.fname
