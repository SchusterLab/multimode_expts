import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm_notebook as tqdm

from qick import *
# from qick.helpers import gauss, sin2, tanh, flat_top_gauss
from slab import Experiment, dsfit, AttrDict

import fitting.fitting as fitter
from experiments.MM_base import *
from experiments.trust import TrustRule
from fitting.chevron import assess_chevron
from fitting.contract import curve, result_scalars
from fitting.models import rabi_rate
from fitting.rabi import assess_length_rabi

"""
Measures Rabi oscillations by sweeping over the duration of the qubit drive pulse.
This is a preliminary measurement to prove that we see Rabi oscillations.
This measurement is followed up by the Amplitude Rabi experiment.
"""


class LengthRabiF0g1GeneralProgram(MMAveragerProgram):
    def __init__(self, soccfg, cfg):
        self.cfg = AttrDict(cfg)
        self.cfg.update(self.cfg.expt)

        # copy over parameters for the acquire method
        self.cfg.reps = cfg.expt.reps

        super().__init__(soccfg, self.cfg)

    def initialize(self):
        qTest = self.cfg.expt.qubits[0]
        self.MM_base_initialize()
        self.drive_freq = self.cfg.expt.freq
        # print(f"Using drive frequency {self.drive_freq} MHz for qubit {qTest}")
        self.test_pulse_str =  [[self.drive_freq], [self.cfg.expt.gain], [self.cfg.expt.length_placeholder], [0],
                      [self.f0g1_ch[qTest]], ["flat_top"], [self.cfg.device.manipulate.ramp_sigma]]    # flux drive = [low/high (ch), freq, gain, ramp_sigma(us)] RF flux modulation, gaussian flat top pulse
        # print(self.test_pulse_str)

    def body(self):
        cfg = AttrDict(self.cfg)
        qTest = self.qubits[0]


        # phase reset
        self.reset_and_sync()

        # Active Reset
        if cfg.expt.active_reset:
            params = MM_base.get_active_reset_params(cfg)
            self.active_reset(**params)

        #  prepulse
        if cfg.expt.prepulse:
            self.custom_pulse(cfg, cfg.expt.pre_sweep_pulse, prefix='prepulse')

        self.sync_all()  # align channels

        # pre-rotation
        if self.cfg.expt.pi_ge_before: # g0 to e0
            self.setup_and_pulse(ch=self.qubit_chs[qTest], style="arb", freq=self.f_ge_reg[qTest],
                                 phase=0, gain=self.pi_ge_gain, waveform="pi_qubit_ge")
            self.sync_all()

        if self.cfg.expt.pi_ef_before: # g1 - e1
            self.setup_and_pulse(ch=self.qubit_chs[qTest], style="arb", freq=self.f_ef_reg[qTest],
                                 phase=0, gain=self.pi_ef_gain, waveform="pi_qubit_ef")
            self.sync_all()


        for i in range(2*self.cfg.expt.err_amp_reps+1):
            if self.cfg.expt.length_placeholder>0:
                self.custom_pulse(cfg, self.test_pulse_str, prefix='pi_test_ramp')
                self.sync_all()  # align channels

        if self.cfg.expt.pi_ge_after:  
            self.setup_and_pulse(ch=self.qubit_chs[qTest],
                                 style="arb",
                                 freq=self.f_ef_reg[qTest],
                                 phase=0,
                                 gain=self.pi_ef_gain,
                                 waveform="pi_qubit_ef")
            self.sync_all()

        if self.cfg.expt.swap_lossy:
            self.man_reset(man_idx = self.cfg.expt.check_man_reset[1])
            self.sync_all()
        # self.custom_pulse(cfg, cfg.expt.check_man_reset_pi, prefix='pi3')
        # if self.cfg.expt.postpulse: 
        #     self.custom_pulse(cfg, cfg.expt.post_sweep_pulse, prefix='postpulse')

        # align channels and wait 50ns and measure
        self.sync_all(self.us2cycles(0.05))
        self.measure_wrapper()

    def collect_shots(self):
        # collect shots for the relevant adc and I and Q channels
        qTest = 0
        cfg=AttrDict(self.cfg)
        # print(np.average(self.di_buf[0]))
        shots_i0 = self.di_buf[0] / self.readout_lengths_adc[qTest]
        shots_q0 = self.dq_buf[0] / self.readout_lengths_adc[qTest]
        return shots_i0, shots_q0


class LengthRabiGeneralF0g1Experiment(TrustRule, Experiment):
    """
    Length Rabi Experiment
    Experimental Config
    expt = dict(
        start: start length [us],
        step: length step, 
        expts: number of different length experiments, 
        reps: number of reps,
        gain: gain to use for the qubit pulse
        pulse_type: 'gauss' or 'const'
        checkZZ: True/False for putting another qubit in e (specify as qA)
        checkEF: does ramsey on the EF transition instead of ge
        qubits: if not checkZZ, just specify [1 qubit]. if checkZZ: [qA in e , qB sweeps length rabi]
    )
    """

    def __init__(self, soccfg=None, path='', prefix='LengthRabiGeneralF0g1', config_file=None, progress=None):
        super().__init__(path=path, soccfg=soccfg, prefix=prefix,
                         config_file=config_file, progress=progress)

    def acquire(self, progress=False, debug=False):
        # expand entries in config that are length 1 to fill all qubits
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

        lengths = self.cfg.expt["start"] + \
            self.cfg.expt["step"] * np.arange(self.cfg.expt["expts"])

        data = {"xpts": [], "idata": [], "qdata": [], "avgi": [], "avgq": []}

        # Calculate read_num to account for active_reset measurements
        read_num = 1
        if self.cfg.expt.active_reset:
            params = MM_base.get_active_reset_params(self.cfg)
            read_num += MMAveragerProgram.active_reset_read_num(**params)

        if self.cfg.expt.check_man_reset[0]: read_num = 1

        for length in tqdm(lengths, disable=not progress):
            self.cfg.expt.length_placeholder = float(length)
            lengthrabi = LengthRabiF0g1GeneralProgram(
                soccfg=self.soccfg, cfg=self.cfg)
            self.prog = lengthrabi
            avgi, avgq = lengthrabi.acquire(
                self.im[self.cfg.aliases.soc], threshold=None, load_pulses=True, progress=False, debug=debug, readouts_per_experiment=read_num)
            avgi = avgi[0][-1]
            avgq = avgq[0][-1]
            idata, qdata = lengthrabi.collect_shots()
            # amp = np.abs(avgi+1j*avgq)  # Calculating the magnitude
            # phase = np.angle(avgi+1j*avgq)  # Calculating the phase
            data["xpts"].append(length)
            data["avgi"].append(avgi)
            data["avgq"].append(avgq)
            if self.cfg.expt.active_reset or self.cfg.expt.check_man_reset[0]:
                #print('getting i data')
                data["idata"].append(idata)
                data["qdata"].append(qdata)

        for k, a in data.items():
            data[k] = np.array(a)


        if self.cfg.expt.normalize:
            from experiments.single_qubit.normalize import normalize_calib
            g_data, e_data, f_data = normalize_calib(self.soccfg, self.path, self.config_file)

            data['g_data'] = [g_data['avgi'], g_data['avgq'], g_data['amps'], g_data['phases']]
            data['e_data'] = [e_data['avgi'], e_data['avgq'], e_data['amps'], e_data['phases']]
            data['f_data'] = [f_data['avgi'], f_data['avgq'], f_data['amps'], f_data['phases']]

        self.data = data
        return data

    def analyze(self, data=None, fit=True, fitparams=None, **kwargs):
        """1D (a length sweep): fitting.rabi.assess_length_rabi on the I channel (pi = the first extremum opposite to
        the start, with errors; depth against the run's single-shot g and e levels when the config has them):
        ``self.trust_result``, and ``lenrabi_*`` in the data dict. fitparams: start values {amp, freq, phase_deg,
        decay, offset} (a positional list in that order is taken too).
        2D (a frequency x length chevron from SweepRunner: ``freq_sweep`` and a 2D ``avgi``):
        fitting.chevron.assess_chevron (resonance f0 and on-resonance rate from the generalised Rabi form):
        ``self.chevron`` (also the trust result) and ``chevron_*`` in the data dict."""
        if data is None:
            data = self.data
        kwargs.pop('station', None)
        is_2d = ('freq_sweep' in data and 'avgi' in data and hasattr(data['avgi'], 'ndim') and data['avgi'].ndim == 2)
        if not fit:
            self.trust_result = None
            return data
        if is_2d:
            t = data['xpts'][0] if np.ndim(data['xpts']) > 1 else data['xpts']
            self.chevron = assess_chevron(data['freq_sweep'], t, data['avgi'])
            self.trust_result = self.chevron
            data.update(result_scalars(self.chevron, 'chevron_'))
            return data
        # depth check against the run's single-shot g and e readout levels, when the config has them
        ro = self.cfg.device.readout
        q = self.cfg.expt.qubits[0] if 'qubits' in self.cfg.expt else 0
        try:
            levels = (float(np.ravel(ro.Ig)[q]), float(np.ravel(ro.Ie)[q]))
        except (AttributeError, KeyError, IndexError, TypeError, ValueError):
            levels = None
        start = (dict(zip(("amp", "freq", "phase_deg", "decay", "offset"), fitparams))
                 if isinstance(fitparams, (list, tuple, np.ndarray)) else fitparams)
        self.trust_result = assess_length_rabi(data['xpts'], data['avgi'], start=start, levels=levels)
        data.update(result_scalars(self.trust_result, 'lenrabi_'))
        return data

    def display(self, data=None, fit=True, title_str='Length Rabi General F0g1', vlines=None, **kwargs):
        if data is None:
            data = self.data
        r = getattr(self, 'trust_result', None)
        if fit and r is None:
            self.analyze(data)
            r = self.trust_result
        if getattr(self, 'chevron', None) is not None and r is self.chevron:
            return self._display_chevron(data, title_str)
        t = np.asarray(data['xpts'], float)
        fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
        for ax, ch in zip(axs, ('avgi', 'avgq')):
            ax.plot(t * 1e3, data[ch], 'o-', ms=3)
            ax.set_ylabel(f"{'I' if ch == 'avgi' else 'Q'} [adc level]")
        if fit and r is not None:
            tt = np.linspace(t.min(), t.max(), 1000)
            axs[0].plot(tt * 1e3, curve(r, tt), label=f"pi {r['pi_length']:.4g} +/- {r['pi_length_err']:.2g} us "
                                                      f"({r['reason'] or 'ok'})")
            if np.isfinite(r['pi_length']):
                for v, lab in ((r['pi_length'], 'pi'), (r['pi_length'] / 2, 'pi/2')):
                    axs[0].axvline(v * 1e3, color='0.2', ls='--', label=lab)
            axs[0].legend(fontsize=8)
        for v in vlines or []:
            axs[0].axvline(v, color='r', ls='--')
        axs[0].set_title(title_str)
        axs[1].set_xlabel('Pulse length [ns]')
        fig.tight_layout()
        plt.show()
        return fig

    def _display_chevron(self, data, title_str):
        r = self.chevron
        t = data['xpts'][0] if np.ndim(data['xpts']) > 1 else data['xpts']
        f = np.asarray(data['freq_sweep'], float)
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
        m = a1.pcolormesh(t, f, data['avgi'], shading='auto', cmap='viridis')
        fig.colorbar(m, ax=a1, label='I (ADC)')
        if np.isfinite(r['f0']):
            a1.axhline(r['f0'], color='w', ls='--', label=f"f0 {r['f0']:.4f} +/- {r['f0_err']:.4f} MHz")
            a1.legend(fontsize=8)
        a1.set_xlabel('length (us)'); a1.set_ylabel('frequency (MHz)'); a1.set_title(title_str)
        rows = r.get('_rows')
        if rows is not None:
            a2.plot(rows['freq'], rows['rate'], 'o', mfc='none', label='row rate')
            a2.plot(rows['freq'][rows['used']], rows['rate'][rows['used']], 'o', label='used')
        if np.isfinite(r['f0']):
            ff = np.linspace(f.min(), f.max(), 300)
            a2.plot(ff, rabi_rate(ff, r['f0'], r['rabi']), '-', label=f"rabi {r['rabi']:.3f} MHz, pi {r['pi_length']:.3f} us")
        a2.set_xlabel('frequency (MHz)'); a2.set_ylabel('oscillation rate (MHz)')
        a2.set_title('ok' if r['ok'] else r['reason'], fontsize=9)
        a2.legend(fontsize=8)
        fig.tight_layout()
        plt.show()
        return fig

    def save_data(self, data=None):
        print(f'Saving {self.fname}')
        super().save_data(data=data)
        return self.fname
