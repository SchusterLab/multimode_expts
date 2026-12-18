import warnings
from copy import deepcopy

import matplotlib.pyplot as plt
import numpy as np
from slab import AttrDict, Experiment
from tqdm import tqdm_notebook as tqdm

from experiments.trust import TrustRule
from fitting.contract import curve, judge, result_scalars
from fitting.error_amplification import TRUST as EA_TRUST
from fitting.error_amplification import check_error_amplification, ea_product, fit_error_amplification
from experiments.MM_base import MMRAveragerProgram, MMAveragerProgram, MM_base


class ErrorAmplificationProgram(MMRAveragerProgram):
    def __init__(self, soccfg, cfg):
        self.cfg = AttrDict(cfg)
        self.cfg.update(self.cfg.expt)

        # copy over parameters for the acquire method
        self.cfg.reps = cfg.expt.reps
        self.cfg.rounds = cfg.expt.rounds

        super().__init__(soccfg, self.cfg)

    def initialize(self):
        cfg = AttrDict(self.cfg)
        self.MM_base_initialize()

        # what pulse do we want to calibrate?
        # use the pre_pulse_creator to define pulse parameters
        # I should add user define pulse later for more flexibility

        self.pulse_to_test = self.get_prepulse_creator([cfg.expt.pulse_type], cfg=cfg).pulse.tolist()
        # flatten the list
        self.pulse_to_test = [item for sublist in self.pulse_to_test for item in sublist]
        if cfg.expt.get("debug", False):
            print("[ERRAMP EXPT DEBUG] pulse_to_test: ", self.pulse_to_test)
        # add the pulse to test to the channel
        if self.pulse_to_test[5] == 'gauss' and self.pulse_to_test[6] > 0:
            _sigma = self.us2cycles(self.pulse_to_test[6], gen_ch=self.pulse_to_test[4])
            self.add_gauss(ch=self.pulse_to_test[4],
                           name="pulse_to_test",
                           sigma=_sigma,
                           length=_sigma*4, # take 4 sigma cutoff
                           )
        elif self.pulse_to_test[5] == 'flat_top' and  self.pulse_to_test[6] > 0: 
            _sigma = self.us2cycles(self.pulse_to_test[6], gen_ch=self.pulse_to_test[4])
            if self.pulse_to_test[4] == 0 or self.pulse_to_test[4] == 1 or self.pulse_to_test[4] == 3: # for f0g1
                n_sigma = 6
            else: 
                n_sigma = 4

            self.add_gauss(ch=self.pulse_to_test[4],
                              name="pulse_to_test",
                              sigma=_sigma,
                              length=_sigma*n_sigma, 
                              )
        elif self.pulse_to_test[5] == 'preload_flattop':
            self.add_preloaded_flat_top(ch=self.pulse_to_test[4],
                                        name="pulse_to_test",
                                        flat_length_us=self.pulse_to_test[2],
                                        ramp_sigma_us=self.pulse_to_test[6])

        # initialize registers
        if cfg.expt.parameter_to_test == 'gain':
            if self.pulse_to_test[5] == "flat_top":
                self.r_gain = self.sreg(self.pulse_to_test[4], "gain") # get gain register for qubit_ch ramp part
                self.r_gain2 = self.sreg(self.pulse_to_test[4], "gain2") # get gain register for qubit_ch const part
            else:
                self.r_gain = self.sreg(self.pulse_to_test[4], "gain") # get gain register for qubit_ch
            self.r_gain3 = 4 # update register for the ramp part
            self.channel_page = self.ch_page(self.pulse_to_test[4])
            self.safe_regwi(self.channel_page, self.r_gain3, int(self.cfg.expt.start))
            if self.pulse_to_test[5] == "flat_top":
                assert 5 not in (self.r_gain, self.r_gain2)
                self.r_gain4 = 5 # update register for the const part, which needs to be 1/2 the ramp part
                self.safe_regwi(self.channel_page, self.r_gain4, int(self.cfg.expt.start/2))

        if cfg.expt.parameter_to_test == 'frequency':
            self.channel_page = self.ch_page(self.pulse_to_test[4])
            self.r_freq = self.sreg(self.pulse_to_test[4], "freq")
            self.f_start = self.freq2reg(cfg.expt.start, gen_ch=self.pulse_to_test[4])
            self.f_step = self.freq2reg(cfg.expt.step, gen_ch=self.pulse_to_test[4])
            self.r_freq2 = 4
            self.safe_regwi(self.channel_page, self.r_freq2, self.f_start)
            # define phase register to update it later for pi, -pi pulses
            self.r_phase= self.sreg(self.pulse_to_test[4], "phase")

        # --- Precompute body parameters ---

        # Pulse style mapping
        if self.pulse_to_test[5] == 'gauss':
            self.pulse_style = "arb"
        elif self.pulse_to_test[5] == 'flat_top':
            self.pulse_style = "flat_top"
        elif self.pulse_to_test[5] == 'preload_flattop':
            self.pulse_style = "arb"
        else:
            raise ValueError("Invalid pulse style. Must be 'gauss', 'flat_top', or 'preload_flattop'.")

        # Precompute freq and length for set_pulse_registers
        self._freq = self.freq2reg(self.pulse_to_test[0], gen_ch=self.pulse_to_test[4])
        if self.pulse_to_test[5] == "flat_top":
            self._length = self.us2cycles(self.pulse_to_test[2], gen_ch=self.pulse_to_test[4])

        # n_pulses and pi_frac
        self.n_pulses = cfg.expt.get('n_pulses', 1)
        sync_delay = cfg.expt.get("scramble_sync_cycles",cfg.expt.get("floquet_sync_delay", 10))
        self.floquet_sync_delay = 0 if sync_delay is None else int(sync_delay)

        if cfg.expt.pulse_type[2] == 'pi':
            self.pi_frac = 1
        elif cfg.expt.pulse_type[2] == 'hpi':
            self.pi_frac = 2
        elif cfg.expt.pulse_type[2][2] == '/': # pi/pi_frac
            self.pi_frac = int(cfg.expt.pulse_type[2][3:])
        else:
            assert False, "Invalid pulse type. Must be 'pi', 'hpi' or 'pi/pi_frac'."

        # Prepulse list
        if cfg.expt.pulse_type[0] == 'qubit':
            if cfg.expt.pulse_type[1] == 'ef':
                self.pre_creator = self.get_prepulse_creator([['qubit', 'ge', 'pi', 0]])
                self.pre_pulse_list = self.pre_creator.pulse.tolist()
            else:
                self.pre_pulse_list = None

        elif cfg.expt.pulse_type[0] == 'man':
            self.pre_creator = self.get_prepulse_creator(
                [['qubit', 'ge', 'pi', 0], ['qubit', 'ef', 'pi', 0]])
            self.pre_pulse_list = self.pre_creator.pulse.tolist()

        elif cfg.expt.pulse_type[0] in ['storage', 'floquet']:
            man_idx = cfg.expt.pulse_type[1][1]
            qubit_start_storage = cfg.expt.get('qubit_state_start', 'g')
            pulse_list = [['qubit', 'ge', 'pi', 0],
                          ['qubit', 'ef', 'pi', 0],
                          ['man', f'M{man_idx}', 'pi', 0]]
            if qubit_start_storage == 'e':
                pulse_list = pulse_list + [['multiphoton', 'g1-e1', 'pi', 0]]
            self.pre_creator = self.get_prepulse_creator(pulse_list)
            self.pre_pulse_list = self.pre_creator.pulse.tolist()

        elif cfg.expt.pulse_type[0] == 'multiphoton':
            photon_no = int(cfg.expt.pulse_type[1][1])
            qubit_state_start = cfg.expt.pulse_type[1][0]
            prep_pulses = self.prep_man_photon(photon_no)
            if qubit_state_start == 'e':
                prep_pulses += [['multiphoton', f'g{photon_no}-e{photon_no}', 'pi', 0]]
            elif qubit_state_start == 'f':
                prep_pulses += [['multiphoton', f'g{photon_no}-e{photon_no}', 'pi', 0]]
                prep_pulses += [['multiphoton', f'e{photon_no}-f{photon_no}', 'pi', 0]]
            elif qubit_state_start != 'g':
                raise ValueError("Invalid qubit state start. Must be 'g', 'e' or 'f'.")
            self.pre_creator = self.get_prepulse_creator(prep_pulses)
            self.pre_pulse_list = self.pre_creator.pulse.tolist()

        else:
            raise ValueError("Invalid pulse type. Must be 'qubit', 'man', 'storage', or 'multiphoton'.")

        # Extend the target-state preparation with ``pre_sweep_pulse``
        pre_sweep_pulse = cfg.expt.get('pre_sweep_pulse', None)
        if pre_sweep_pulse is not None:
            extra_pre_creator = self.get_prepulse_creator(pre_sweep_pulse)
            extra_pre_pulse_list = extra_pre_creator.pulse.tolist()
            if self.pre_pulse_list is None:
                self.pre_pulse_list = extra_pre_pulse_list
            else:
                for row_index in range(len(self.pre_pulse_list)):
                    self.pre_pulse_list[row_index].extend(extra_pre_pulse_list[row_index])

        # Post-pulse list
        if cfg.expt.pulse_type[0] == 'qubit':
            if cfg.expt.pulse_type[1] == 'ef':
                self.post_pulse_list = self.pre_creator.pulse.tolist()
            else:
                self.post_pulse_list = None
        elif cfg.expt.pulse_type[0] in ('man', 'storage', 'floquet'):
            # reverse the pulse sequence
            # when qubit starts in e, it plays g1-e1 which is not ideal since photon can be in storage, but I dont know how to do better for now
            # 9/1/2026 changed post pulse as the reverse of pre_pulse_list, 
            # as it is supposed to store all the pulses to climb up the ladder before the ``pulse_to_test``
            self.post_pulse_list = [sublist[:0:-1] for sublist in self.pre_pulse_list]
        elif cfg.expt.pulse_type[0] == 'multiphoton':
            qubit_state_start = cfg.expt.pulse_type[1][0]
            if qubit_state_start == 'g':
                self.post_pulse_list = None
            else:  # 'e' or 'f'
                self.post_pulse_list = [[sublist[-1]] for sublist in self.pre_creator.pulse.tolist()]

        # Use custome post_pulse instead of the above-created post_pusle
        post_sweep_pulse = cfg.expt.get('post_sweep_pulse', None)
        if post_sweep_pulse is not None:
            post_creator = self.get_prepulse_creator(post_sweep_pulse)
            self.post_pulse_list = post_creator.pulse.tolist()

        self.sync_all(200)


    def body(self):
        cfg = AttrDict(self.cfg)

        self.reset_and_sync()

        # Active reset
        if cfg.expt.active_reset:
            params = MM_base.get_active_reset_params(cfg)
            self.active_reset(**params)

        self.sync_all(self.us2cycles(0.2))

        # play prepulse
        if self.pre_pulse_list is not None:
            self.custom_pulse(cfg, self.pre_pulse_list, prefix='pre_')

        # set pulse registers (must be in body — prepulse may use same channel)
        if self.pulse_to_test[5] == "flat_top":
            self.set_pulse_registers(
                ch=self.pulse_to_test[4], style=self.pulse_style,
                freq=self._freq, length=self._length, phase=0,
                gain=int(self.pulse_to_test[1]), waveform="pulse_to_test")
        else:
            self.set_pulse_registers(
                ch=self.pulse_to_test[4], style=self.pulse_style,
                freq=self._freq, phase=0,
                gain=int(self.pulse_to_test[1]), waveform="pulse_to_test")

        # override swept parameter from register
        if cfg.expt.parameter_to_test == 'gain':
            self.mathi(self.channel_page, self.r_gain, self.r_gain3, "+", 0)
            if self.pulse_to_test[5] == "flat_top":
                self.mathi(self.channel_page, self.r_gain2, self.r_gain4, "+", 0)
        elif cfg.expt.parameter_to_test == 'frequency':
            self.mathi(self.channel_page, self.r_freq, self.r_freq2, "+", 0)
        else:
            raise ValueError("Invalid parameter to test. Must be 'gain' or 'frequency'.")

        # play test pulse(s)
        if cfg.expt.parameter_to_test == 'gain':
            for i in range((self.n_pulses * 2) * self.pi_frac):
                self.pulse(ch=self.pulse_to_test[4])
                if self.floquet_sync_delay != 0:
                    self.sync_all(self.floquet_sync_delay)

        elif cfg.expt.parameter_to_test == 'frequency':
            phase = self.pulse_to_test[3]
            for i in range(self.n_pulses):
                for repeat in range(2):
                    for p in range(self.pi_frac):
                        self.pulse(ch=self.pulse_to_test[4])
                        if self.floquet_sync_delay != 0:
                            self.sync_all(self.floquet_sync_delay)
                    phase = (phase + 180) % 360
                    _phase_reg = self.deg2reg(phase, gen_ch=self.pulse_to_test[4])
                    self.safe_regwi(self.channel_page, self.r_phase, _phase_reg)

        self.sync_all()

        # play postpulse
        if self.post_pulse_list is not None:
            self.custom_pulse(cfg, self.post_pulse_list, prefix='post_')

        self.sync_all()
        self.measure_wrapper()
 
    def update(self):

        step = self.cfg.expt.step
        if self.cfg.expt.parameter_to_test == 'gain':
            self.mathi(self.channel_page, self.r_gain3, self.r_gain3, "+", int(step))
            if self.pulse_to_test[5] == "flat_top":
                self.mathi(self.channel_page, self.r_gain4, self.r_gain4, "+", int(step/2))
        elif self.cfg.expt.parameter_to_test == 'frequency':
            _step = self.freq2reg(step, gen_ch=self.pulse_to_test[4])
            self.mathi(self.channel_page, self.r_freq2, self.r_freq2, "+", _step)
        else:
            raise ValueError("Invalid parameter to test. Must be 'gain' or 'frequency'.")


    def collect_shots(self):
        # collect shots for the relevant adc and I and Q channels
        self.readout_length_adc = self.readout_lengths_adc[0]
        shots_i0 = self.di_buf[0] / self.readout_length_adc
        shots_q0 = self.dq_buf[0] / self.readout_length_adc
        return shots_i0, shots_q0


def _has_pulses(pulse_list):
    """True if a pre/post_sweep_pulse holds any pulse (None, [] and empty rows hold none)."""
    return pulse_list is not None and any(len(row) for row in pulse_list)


def expected_final_state(expt_cfg):
    """Qubit state ('g' or 'e') read out when the tested pulse is right, or None if unknown.

    The tested pulses cancel when the pulse is right (2N pi in gain mode, pi / -pi pairs in
    frequency mode), so the readout state is what the pre and post pulses of
    ErrorAmplificationProgram leave. Each sequence ends in the state that puts the leaked
    population in the other readout state:
      qubit (ge, ef)                      -> g
      man, storage, floquet               -> e  (post pulses stop at ef)
      multiphoton gN-..., eN-...          -> g
      multiphoton fN-gN+1                 -> e  (post pulse eN-fN only)
    A custom pre_sweep_pulse or post_sweep_pulse can end anywhere: None.
    """
    if _has_pulses(expt_cfg.get('pre_sweep_pulse')) or _has_pulses(expt_cfg.get('post_sweep_pulse')):
        return None
    channel, transition = expt_cfg.pulse_type[0], expt_cfg.pulse_type[1]
    if channel == 'qubit':
        return 'g'
    if channel in ('man', 'storage', 'floquet'):
        return 'e'
    if channel == 'multiphoton':
        return 'e' if transition[0] == 'f' else 'g'
    return None


class ErrorAmplificationExperiment(TrustRule, Experiment):
    """
    Experiment to test the error amplification by changing
    the gain or frequency of a pulse.
    Experiment parameters:
    expt = dict(
        parameter_to_test='gain',  # 'gain' or 'frequency'
        pulse_type=['type', 'transition', 'pi/hpi', 'phase'],  # pulse parameters
        start,  # start value for gain or frequency
        step,  # step size for gain or frequency
        reps,  # number of repetitions
        rounds,  # number of rounds
    )
    """

    def __init__(self, soccfg=None, path='', prefix='ErrorAmplification', config_file=None, progress=None):
        super().__init__(soccfg=soccfg, path=path, prefix=prefix, config_file=config_file, progress=progress)


    def acquire(self, progress=False, debug=None):

        # if not in kwarg, look for setting in expt cfg
        if debug is None: 
            debug = self.cfg.expt.get('debug', False)

        if debug:
            print("[ERRAMP EXPT DEBUG] cfg at start of acquire: ", self.cfg.expt)

        num_qubits_sample = len(self.cfg.device.qubit.f_ge)
        for subcfg in (self.cfg.device.readout, self.cfg.device.qubit, self.cfg.hw.soc):
            for key, value in subcfg.items() :
                if isinstance(value, dict):
                    for key2, value2 in value.items():
                        for key3, value3 in value2.items():
                            if not(isinstance(value3, list)):
                                value2.update({key3: [value3]*num_qubits_sample})
                elif not(isinstance(value, list)):
                    subcfg.update({key: [value]*num_qubits_sample})


        cfg = deepcopy(self.cfg)
        adc_ch = cfg.hw.soc.adcs.readout.ch
        n_start = 1 if "n_start" not in cfg.expt else cfg.expt.n_start
        n_step = 1 if "n_step" not in cfg.expt else cfg.expt.n_step
        n_pts = np.arange(n_start, cfg.expt.n_pulses + n_step, n_step)

        # Calculate read_num to account for active_reset measurements
        read_num = 1
        if cfg.expt.get('active_reset', False):
            params = MM_base.get_active_reset_params(cfg)
            read_num += MMAveragerProgram.active_reset_read_num(**params)

        data = {"npts":[],"x_pts":[], "avgi":[], "avgq":[], "amp":[], "phase":[]}
        for pt in tqdm(n_pts):
            cfg.expt.n_pulses = pt
            self.prog = ErrorAmplificationProgram(soccfg=self.soccfg, cfg=cfg)
            xpts, avgi, avgq = self.prog.acquire(self.im[self.cfg.aliases.soc], threshold=None, load_pulses=True, progress=False, debug=debug, readouts_per_experiment=read_num)
            avgi = avgi[adc_ch[0]][-1]  # Get last readout (actual measurement after active_reset)
            avgq = avgq[adc_ch[0]][-1]
            amp = np.abs(avgi+1j*avgq) # Calculating the magnitude
            phase = np.angle(avgi+1j*avgq) # Calculating the phase

            data["avgi"].append(avgi)
            data["avgq"].append(avgq)
            data["amp"].append(amp)
            data["phase"].append(phase)

        data["N_pts"] = n_pts
        data["x_pts"] = xpts

        for k, a in data.items():
            data[k] = np.array(a)
        self.data=data
        return data

    def analyze(self, data=None, fit=True, state_fin=None, periodic=None, drop_spike=False, **kwargs):
        """
        use the fitting process implemented by MIT https://arxiv.org/abs/2406.08295
        for avgi, avgq, amp and phase take the product of the raws and
        prod_avgi = np.abs(np.prod(data['avgi'], axis=0))
        prod_avgq = np.abs(np.prod(data['avgq'], axis=0))
        prod_amp = np.abs(np.prod(data['amp'], axis=0))
        prod_phase = np.abs(np.prod(data['phase'], axis=0))

        state_fin: readout state when the pulse is right. None -> cfg.expt.state_fin, else
            expected_final_state(cfg.expt). If neither gives one (custom sweep pulses), warn
            and skip the product and the fit, so the worker still saves the data.
        periodic: None -> cfg.expt.periodic, else False (gain and frequency scans do not wrap).
        drop_spike: leave out an isolated first-point spike (autocal's guard; fitting.error_amplification).
        """
        if data is None:
            data=self.data

        if state_fin is None:
            state_fin = self.cfg.expt.get('state_fin') or expected_final_state(self.cfg.expt)
        if state_fin is None:
            warnings.warn("ErrorAmplificationExperiment.analyze: custom pre/post_sweep_pulse, so the "
                          "final state is unknown. Set state_fin ('g' or 'e') in the expt config or "
                          "pass it to analyze(); no fit done.")
            return data
        if periodic is None:
            periodic = self.cfg.expt.get('periodic', False)

        levels = (self.cfg.device.readout.Ig[0], self.cfg.device.readout.Ie[0])
        # the rows scaled so that the right state reads 1, multiplied and normalised; a Gaussian fit of the peak
        # (fitting.error_amplification); self.estimate keeps the result, the data dict its numbers as ea_<name>
        data['prod_avgi'] = ea_product(data['avgi'], levels, state_fin)
        if fit:
            r = fit_error_amplification(data['x_pts'], data['prod_avgi'], periodic=periodic, drop_spike=drop_spike)
            self.estimate = r
            # trust rule: the product peak inside the scan (10 % margin), height >= 0.3, snr >= 4, R^2 >= 0.9
            self.trust_result = judge(dict(r), check_error_amplification(r, **EA_TRUST)[0]) if r['ok'] else r
            data.update(result_scalars(r, 'ea_'))
            data['prod_avgi_fit'] = curve(r, data['x_pts'])
            # the old positional layout [offset, height, centre, sigma] for the notebooks that index it
            data['fit_avgi'] = np.array([r['offset'], r['height'], r['center'], r['sigma']])
            data['fit_prod_avgi_err'] = np.array([r['offset_err'], r['height_err'], r['center_err'], r['sigma_err']])
        return data

    def display(self, data=None, fit=True, **kwargs):
        if data is None:
            data=self.data 

        x_sweep = data['x_pts']
        y_sweep = data['N_pts']
        avgi = data['avgi']
        avgq = data['avgq']

        if self.cfg.expt.parameter_to_test == 'gain':
            xlabel = "Gain [dac units]"
        elif self.cfg.expt.parameter_to_test == 'frequency':
            xlabel = "Frequency [MHz]"
        else:
            raise ValueError("Invalid parameter to test. Must be 'gain' or 'frequency'.")

        title= f"Err Ampl: {self.cfg.expt.pulse_type[0]}-{self.cfg.expt.pulse_type[1]}-{self.cfg.expt.pulse_type[2]}"
        fig, ax = plt.subplots(2, 1, figsize=(8, 8), sharex=True, sharey=True)
        ax[0].imshow(
            np.flip(avgi, 0),
            cmap='viridis',
            extent=[x_sweep[0], x_sweep[-1], y_sweep[0], y_sweep[-1]],
            aspect='auto')
        ax[0].set_title(title)
        ax[0].set_xlabel(xlabel)
        ax[0].set_ylabel('N pulse')
        fig.colorbar(ax[0].imshow(np.flip(avgi, 0), cmap='viridis', extent=[x_sweep[0], x_sweep[-1], y_sweep[0], y_sweep[-1]], aspect='auto'), ax=ax[0], label='I [ADC level]')

        ax[1].imshow(
            np.flip(avgq, 0),
            cmap='viridis',
            extent=[x_sweep[0], x_sweep[-1], y_sweep[0], y_sweep[-1]],
            aspect='auto')
        ax[1].set_title(title)
        ax[1].set_xlabel(xlabel)
        ax[1].set_ylabel('N pulse')
        fig.colorbar(ax[1].imshow(np.flip(avgq, 0), cmap='viridis', extent=[x_sweep[0], x_sweep[-1], y_sweep[0], y_sweep[-1]], aspect='auto'), ax=ax[1], label='Q [ADC level]')

        if fit and 'prod_avgi' in data:
            x_opt = data.get('ea_center', np.nan)
            if np.isfinite(x_opt):
                ax[0].axvline(x_opt, color='black', linestyle='--')

            fig2, ax2 = plt.subplots(figsize=(6, 4))
            ax2.scatter(x_sweep, data['prod_avgi'], label='Avg I Product')
            # add the fit line if available
            if 'prod_avgi_fit' in data:
                ax2.plot(x_sweep, data['prod_avgi_fit'], label='Fit Avg I Product', color='black')
                # add a text annotation for the optimal point if available and put it in the upper left corner
                if self.cfg.expt.parameter_to_test == 'gain':
                    text = f"Optimal Gain: {x_opt:.2f} DAC units"
                elif self.cfg.expt.parameter_to_test == 'frequency':
                    text = f"Optimal Frequency: {x_opt:.2f} MHz"
                ax2.axvline(x_opt, color='black', linestyle='--')
                ax2.text(0.05, 0.95, text, transform=ax2.transAxes, fontsize=10,
                         verticalalignment='top', bbox=dict(facecolor='white', alpha=0.5))

            ax2.set_xlabel(xlabel)
            ax2.set_ylabel('Avg I Product')
            ax2.legend(loc='lower left')
            ax2.grid()

            if 'fit_avgq' in data:
                ax[1].fill_between(x_sweep, 
                                 data['fit_avgq'] - data['fit_avgq_err'], 
                                 data['fit_avgq'] + data['fit_avgq_err'], 
                                 alpha=0.2, color='black')
                ax[1].set_xlabel(xlabel)
                ax[1].set_ylabel('Avgq')
        plt.show()


    def save_data(self, data=None):
        print(f'Saving {self.fname}')
        super().save_data(data=data)

