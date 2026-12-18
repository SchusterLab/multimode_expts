import matplotlib.pyplot as plt
import numpy as np
from qick import *
from qick.helpers import gauss
from slab import AttrDict, Experiment, dsfit
from tqdm import tqdm_notebook as tqdm

from experiments.MM_base import *
from experiments.trust import TrustRule
from fitting.chevron import STORAGE_FIT, TRUST_STORAGE, check_chevron, fit_chevron
from fitting.contract import judge, result_scalars
from fitting.display import show_chevron, show_fit
from fitting.oscillation import positional
from fitting.rabi import assess_length_rabi, fit_length_rabi

"""
Measures Rabi oscillations by sweeping over the duration of the qubit drive pulse.
This is a preliminary measurement to prove that we see Rabi oscillations.
This measurement is followed up by the Amplitude Rabi experiment.
"""

class SidebandGeneralProgram(MMAveragerProgram):
    def __init__(self, soccfg, cfg):
        self.cfg = AttrDict(cfg)
        self.cfg.update(self.cfg.expt)

        # copy over parameters for the acquire method
        self.cfg.reps = cfg.expt.reps

        super().__init__(soccfg, self.cfg)

    def initialize(self):
        qTest = self.cfg.expt.qubits[0]
        self.MM_base_initialize()

        self.rf_ch = self.flux_low_ch if self.cfg.expt.flux_drive[0] == 'low' else self.flux_high_ch

        if self.cfg.expt.flux_drive[0] == 'low':
            self.rf_ch = self.cfg.hw.soc.dacs.flux_low.ch
        elif self.cfg.expt.flux_drive[0] == 'high':
            self.rf_ch = self.cfg.hw.soc.dacs.flux_high.ch
        else: 
            raise ValueError(f"Invalid flux drive option {self.cfg.expt.flux_drive[0]}. Must be 'low' or 'high'.")



        if "freq" in self.cfg.expt:
            self.cfg.expt.flux_drive[1] = self.cfg.expt.freq
        if "gain" in self.cfg.expt:
            self.cfg.expt.flux_drive[2] = self.cfg.expt.gain

        self.test_pulse_str = [
            [self.cfg.expt.flux_drive[1]], # freq (MHz)
            [self.cfg.expt.flux_drive[2]], # gain
            [self.cfg.expt.length_placeholder], # length (us)
            [0], # phase
            [self.rf_ch[qTest]], # ch
            ["flat_top"],
            [self.cfg.device.storage.ramp_sigma]]
        # flux drive = [low/high (ch), freq, gain, ramp_sigma(us)]
        # RF flux modulation, gaussian flat top pulse

    def body(self):
        cfg = AttrDict(self.cfg)
        qTest = self.cfg.expt.qubits[0]

        # phase reset
        self.reset_and_sync()

        #do the active reset
        if cfg.expt.active_reset:
            params = MM_base.get_active_reset_params(cfg)
            self.active_reset(**params)

        #  prepulse
        if cfg.expt.prepulse:
            self.custom_pulse(cfg, cfg.expt.pre_sweep_pulse, prefix='pre')

        # RF flux modulation
        # self.wait_all(self.us2cycles(cfg.expt.length_placeholder))

        if self.cfg.expt.length_placeholder>0:
            self.custom_pulse(cfg, self.test_pulse_str, prefix='flux')

        self.sync_all()  # align channels

        # post pulse
        if cfg.expt.postpulse:
            self.custom_pulse(cfg, cfg.expt.post_sweep_pulse, prefix='post')
            

        # align channels and wait 50ns and measure
        self.sync_all(self.us2cycles(0.05))

        self.measure_wrapper()



class SidebandGeneralExperiment(TrustRule, Experiment):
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

    def __init__(self, soccfg=None, path='', prefix='SidebandGeneral', config_file=None, progress=None):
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

        data = {"xpts": [], "idata": [], "qdata": [], "avgi": [], "avgq": [], "amps": []}

        # Calculate read_num to account for active_reset measurements
        read_num = 1
        if self.cfg.expt.active_reset:
            params = MM_base.get_active_reset_params(self.cfg)
            read_num += MMAveragerProgram.active_reset_read_num(**params)

        for length in tqdm(lengths, disable=not progress):
            #### update phase of post pulse (only for cavity ramsey in presence of coupler drive)
            if self.cfg.expt.update_post_pulse_phase[0]:
                wait_freq = self.cfg.expt.update_post_pulse_phase[1]
                wait_phase = length * wait_freq  * 360
                self.cfg.expt.post_sweep_pulse[3][-1] = wait_phase
                # print(f'Updated post pulse phase to {wait_phase} deg')
                # print(self.cfg.expt.post_sweep_pulse)

            self.cfg.expt.length_placeholder = float(length)
            lengthrabi = SidebandGeneralProgram(
                soccfg=self.soccfg, cfg=self.cfg)
            self.prog = lengthrabi
            avgi, avgq = lengthrabi.acquire(
                self.im[self.cfg.aliases.soc], threshold=None, load_pulses=True, progress=False, debug=debug, readouts_per_experiment=read_num)
            avgi = avgi[0][-1]  # Get last readout (actual measurement after active_reset)
            avgq = avgq[0][-1]
            idata, qdata = lengthrabi.collect_shots()
            # amp = np.abs(avgi+1j*avgq)  # Calculating the magnitude
            # phase = np.angle(avgi+1j*avgq)  # Calculating the phase
            data["xpts"].append(length)
            data["avgi"].append(avgi)
            data["avgq"].append(avgq)
            data["amps"].append(np.mean(np.abs(idata + 1j*qdata)))  # mean amplitude
            if self.cfg.expt.active_reset:
                data["idata"].append(idata)
                data["qdata"].append(qdata)

        for k, a in data.items():
            data[k] = np.array(a)

        self.data = data

        return data

    def analyze(self, data=None, fit=True, fitparams=None, **kwargs):
        """1D (a swap length sweep): fitting.rabi.assess_length_rabi on the I channel (``LENGTH_TRUST``; pi = the
        first extremum opposite to the start, with errors; the swap depth against the run's single-shot g and e
        levels when the config has them): ``self.trust_result`` and ``lenrabi_*`` in the data dict. The positional
        ``fit_<ch>`` / ``fit_err_<ch>`` ([amp, freq, phase_deg, decay, offset, x0], ``oscillation.positional``) stay
        for the notebooks that index them. fitparams: start values {amp, freq, phase_deg, decay, offset} (a
        positional list in that order is taken too).
        2D (a frequency x length chevron from SweepRunner: ``freq_sweep`` and a 2D ``avgi``): fitting.chevron
        .fit_chevron with ``STORAGE_FIT``, checked with ``TRUST_STORAGE`` (the storage swap rule):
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
            r = fit_chevron(data['freq_sweep'], t, data['avgi'], **STORAGE_FIT)
            self.chevron = judge(r, check_chevron(r, **TRUST_STORAGE)) if r['ok'] else r
            self.trust_result = self.chevron
            data.update(result_scalars(self.chevron, 'chevron_'))
            return data
        self.chevron = None
        try:
            ro, q = self.cfg.device.readout, (self.cfg.expt.qubits[0] if 'qubits' in self.cfg.expt else 0)
            levels = (float(np.ravel(ro.Ig)[q]), float(np.ravel(ro.Ie)[q]))
        except (AttributeError, KeyError, IndexError, TypeError, ValueError):
            levels = None
        start = (dict(zip(("amp", "freq", "phase_deg", "decay", "offset"), fitparams))
                 if isinstance(fitparams, (list, tuple, np.ndarray)) else fitparams)
        self.trust_result = assess_length_rabi(data['xpts'], data['avgi'], start=start, levels=levels)
        data.update(result_scalars(self.trust_result, 'lenrabi_'))
        for ch in ('avgi', 'avgq', 'amps'):
            if ch in data and np.size(data[ch]) == np.size(data['xpts']):
                r = self.trust_result if ch == 'avgi' else fit_length_rabi(data['xpts'], data[ch], start=start)
                data[f'fit_{ch}'], data[f'fit_err_{ch}'] = positional(r)
        return data

    def display(self, data=None, fit=True, title_str='Sideband General', **kwargs):
        """1D: I and Q with the length Rabi fits and the pi length; 2D: the chevron map and the row rates."""
        if data is None:
            data = self.data
        r = getattr(self, 'trust_result', None)
        if fit and r is None:
            self.analyze(data)
            r = self.trust_result
        if getattr(self, 'chevron', None) is not None and r is self.chevron:
            return show_chevron(data['freq_sweep'], data['xpts'], data['avgi'], self.chevron, title=title_str)
        gain = self.cfg.expt.flux_drive[2] if 'flux_drive' in self.cfg.expt else ''
        fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
        rq = fit_length_rabi(data['xpts'], data['avgq']) if fit else {}
        for ax, ch, res in ((axs[0], 'avgi', r if fit else {}), (axs[1], 'avgq', rq)):
            show_fit(data['xpts'], data[ch], res or {}, value='pi_length' if res else None, ax=ax,
                     ylabel=f"{'I' if ch == 'avgi' else 'Q'} [adc level]",
                     title=f"{title_str} (RF gain {gain})" if ch == 'avgi' else '')
        axs[1].set_xlabel('Pulse length [us]')
        fig.tight_layout()
        plt.show()
        return fig

    def save_data(self, data=None):
        print(f'Saving {self.fname}')
        super().save_data(data=data)
        return self.fname
