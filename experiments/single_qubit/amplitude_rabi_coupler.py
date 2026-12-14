import matplotlib.pyplot as plt
import numpy as np
from qick import *
from slab import Experiment, AttrDict

import fitting.fitting as fitter
from experiments.MM_base import MM_base, MMAveragerProgram, MMRAveragerProgram
from experiments.single_qubit.ramsey_coupler import (
    SUPPORTED_PULSE_TYPES,
    _resolve_pulse_params,
    _validate_pulse_type,
)

"""
Amplitude Rabi on the coupler, driven via the manipulate channel.

Sequence
--------
  1. Play a pulse on the manipulate DAC at a fixed drive frequency,
     sweeping the pulse gain (the rabi knob). Pulse shape defaults to
     'gauss' and is validated up front - any other shape raises.
  2. Coupler-state-selective readout prep on the qubit:
       g0-e0 pi + e0-f0 pi + f0-g{man_no} pi + e0-f0 pi.
     Coupler |g> -> qubit |g>; coupler |e> -> qubit |e>.
  3. Dispersive readout.

M1 is kept empty throughout so it does not chi-shift the coupler drive.
Drive frequency and pulse sigma default to cfg.device.coupler.pulses.hpi
(same hardware entry used by ramsey_coupler), so once the Ramsey calibrates
the drive, the same settings flow into this rabi. cfg.expt.{freq, sigma}
may override ad-hoc during bringup.
"""


class AmplitudeRabiCouplerProgram(MMRAveragerProgram):
    def __init__(self, soccfg, cfg):
        self.cfg = AttrDict(cfg)
        self.cfg.update(self.cfg.expt)

        self.cfg.reps = cfg.expt.reps
        self.cfg.rounds = cfg.expt.rounds

        super().__init__(soccfg, self.cfg)

    def initialize(self):
        self.MM_base_initialize()
        cfg = AttrDict(self.cfg)
        qTest = cfg.expt.qubits[0]
        man_no = int(cfg.expt.get('man_mode_no', 1))

        pulse_type = cfg.expt.get('pulse_type', 'gauss')
        _validate_pulse_type(pulse_type)
        self.pulse_type = pulse_type

        # Coupler-state-selective readout prep: prepare qubit |f>, then play
        # f0-g{man_no} pi (on-res if coupler |g>, detuned if coupler |e>),
        # then remap |f> -> |e> for the standard g/e readout.
        readout_seq = [
            ['multiphoton', 'g0-e0', 'pi', 0],
            ['multiphoton', 'e0-f0', 'pi', 0],
            ['multiphoton', f'f0-g{man_no}', 'pi', 0],
            ['multiphoton', 'e0-f0', 'pi', 0],
        ]
        # Optional per-call override for the f0-g{man_no} pi frequency [MHz].
        # Lets a coupler-current sweep retune the readout pulse from a lookup
        # table without writing to the shared hardware config.
        f0g1_freq_override = cfg.expt.get('f0g1_freq', None)
        if f0g1_freq_override is not None:
            mp_entry = cfg.device.multiphoton['pi']['fn-gn+1']
            _saved_f0g1 = mp_entry['frequency'][0]
            mp_entry['frequency'][0] = float(f0g1_freq_override)
            try:
                self.swap_pulse = self.get_prepulse_creator(readout_seq).pulse.tolist()
            finally:
                mp_entry['frequency'][0] = _saved_f0g1
        else:
            self.swap_pulse = self.get_prepulse_creator(readout_seq).pulse.tolist()

        if pulse_type == 'gauss':
            freq_MHz, sigma_us = _resolve_pulse_params(cfg, names=('freq', 'sigma'))
            self.drive_sigma = self.us2cycles(sigma_us, gen_ch=self.man_ch[qTest])
            self.add_gauss(ch=self.man_ch[qTest], name="coupler_rabi",
                           sigma=self.drive_sigma, length=self.drive_sigma * 4)
        elif pulse_type == 'const':
            freq_MHz, length_us = _resolve_pulse_params(cfg, names=('freq', 'length'))
            self.drive_length = self.us2cycles(length_us, gen_ch=self.man_ch[qTest])
        else:
            raise ValueError(f"unreachable: pulse_type={pulse_type!r}")
        self.f_drive = self.freq2reg(freq_MHz, gen_ch=self.man_ch[qTest])

        # manipulate DAC is 'full'-type, so direct gain register works.
        self.man_rp = self.ch_page(self.man_ch[qTest])
        self.r_gain = self.sreg(self.man_ch[qTest], "gain")
        self.r_gain3 = 4
        self.safe_regwi(self.man_rp, self.r_gain3, int(cfg.expt.start))

        self.sync_all(200)

    def body(self):
        cfg = AttrDict(self.cfg)
        qTest = self.qubits[0]

        if cfg.expt.get('active_reset', False):
            params = MM_base.get_active_reset_params(cfg)
            self.active_reset(**params)

        self.sync_all()

        if cfg.expt.get('prepulse', False):
            self.custom_pulse(cfg, cfg.expt.pre_sweep_pulse, prefix='pre_')

        if self.pulse_type == 'gauss':
            self.set_pulse_registers(
                ch=self.man_ch[qTest],
                style="arb",
                freq=self.f_drive,
                phase=0,
                gain=0,  # overwritten by mathi from r_gain3
                waveform="coupler_rabi",
            )
        elif self.pulse_type == 'const':
            self.set_pulse_registers(
                ch=self.man_ch[qTest],
                style="const",
                freq=self.f_drive,
                phase=0,
                gain=0,  # overwritten by mathi from r_gain3
                length=self.drive_length,
            )
        else:
            raise ValueError(f"unreachable: pulse_type={self.pulse_type!r}")

        self.mathi(self.man_rp, self.r_gain, self.r_gain3, "+", 0)
        self.pulse(ch=self.man_ch[qTest])
        self.sync_all()

        self.custom_pulse(cfg, self.swap_pulse, prefix='swap_')

        self.sync_all(self.us2cycles(0.05))
        self.measure(
            pulse_ch=self.res_chs[qTest],
            adcs=[self.adc_chs[qTest]],
            adc_trig_offset=cfg.device.readout.trig_offset[qTest],
            wait=True,
            syncdelay=self.us2cycles(cfg.device.readout.relax_delay[qTest]),
        )

    def update(self):
        self.mathi(self.man_rp, self.r_gain3, self.r_gain3, '+', int(self.cfg.expt.step))


class AmplitudeRabiCouplerExperiment(Experiment):
    """
    Amplitude Rabi on the coupler, driven via the manipulate channel.

    Plays a pulse on the manipulate DAC at a fixed drive frequency with
    swept gain, then does a coupler-state-selective readout prep
    (g0-e0 pi + e0-f0 pi + f0-g{man_no} pi + e0-f0 pi) that maps
    coupler |g> -> qubit |g> and coupler |e> -> qubit |e>.
    M1 is kept empty throughout.

    Experimental Config:
    expt = dict(
        start:        gain start [DAC units]
        step:         gain step  [DAC units]
        expts:        number of gain points
        reps:         averages per gain point
        rounds:       sweep repetitions
        qubits:       list, e.g. [0]
        man_mode_no:  (optional, default 1) manipulate mode index whose
                      f0-g{man_no} transition is used for coupler-state
                      selective readout. M1 stays empty throughout.
        pulse_type:   (optional, default 'gauss') pulse envelope. Supported:
                      'gauss' (uses sigma; length = sigma*4),
                      'const' (uses length).
                      Other values raise.
        freq:         (optional) override cfg.device.coupler.pulses.hpi.freq[0]   [MHz]
        sigma:        (optional, pulse_type='gauss') override
                      cfg.device.coupler.pulses.hpi.sigma[0]  [us]
        length:       (optional, pulse_type='const') override
                      cfg.device.coupler.pulses.hpi.length[0] [us]
        f0g1_freq:    (optional, default None) override [MHz] for the
                      f0-g{man_no} pi frequency used in the swap readout.
                      Lets a coupler-current sweep retune the swap from a
                      lookup table without writing to the shared hardware
                      config.
        prepulse:        (optional) bool, play cfg.expt.pre_sweep_pulse first
        pre_sweep_pulse: (optional) gate-list spec for the custom prepulse
        active_reset:    (optional) bool, run active reset at start of body
    )
    """

    def __init__(self, soccfg=None, path='', prefix='AmplitudeRabiCoupler',
                 config_file=None, progress=None):
        super().__init__(soccfg=soccfg, path=path, prefix=prefix,
                         config_file=config_file, progress=progress)

    def acquire(self, progress=False, debug=False):
        _validate_pulse_type(self.cfg.expt.get('pulse_type', 'gauss'))

        num_qubits_sample = len(self.cfg.device.qubit.f_ge)

        for subcfg in (self.cfg.device.readout, self.cfg.device.qubit, self.cfg.hw.soc):
            for key, value in subcfg.items():
                if isinstance(value, dict):
                    for key2, value2 in value.items():
                        for key3, value3 in value2.items():
                            if not isinstance(value3, list):
                                value2.update({key3: [value3] * num_qubits_sample})
                elif not isinstance(value, list):
                    subcfg.update({key: [value] * num_qubits_sample})

        read_num = 1
        if self.cfg.expt.get('active_reset', False):
            params = MM_base.get_active_reset_params(self.cfg)
            read_num += MMAveragerProgram.active_reset_read_num(**params)

        amprabi = AmplitudeRabiCouplerProgram(soccfg=self.soccfg, cfg=self.cfg)
        x_pts, avgi, avgq = amprabi.acquire(
            self.im[self.cfg.aliases.soc],
            threshold=None,
            load_pulses=True,
            progress=progress,
            debug=debug,
            readouts_per_experiment=read_num,
        )

        avgi = avgi[0][-1]
        avgq = avgq[0][-1]
        amps = np.abs(avgi + 1j * avgq)
        phases = np.angle(avgi + 1j * avgq)

        data = {'xpts': x_pts, 'avgi': avgi, 'avgq': avgq,
                'amps': amps, 'phases': phases}
        self.data = data
        return data

    def analyze(self, data=None, fit=True, fitparams=None, **kwargs):
        if data is None:
            data = self.data

        if fit:
            p_avgi, pCov_avgi = fitter.fitdecaysin(data['xpts'], data['avgi'], fitparams=fitparams)
            p_avgq, pCov_avgq = fitter.fitdecaysin(data['xpts'], data['avgq'], fitparams=fitparams)
            p_amps, pCov_amps = fitter.fitdecaysin(data['xpts'], data['amps'], fitparams=fitparams)
            data['fit_avgi'] = p_avgi
            data['fit_avgq'] = p_avgq
            data['fit_amps'] = p_amps
            data['fit_err_avgi'] = pCov_avgi
            data['fit_err_avgq'] = pCov_avgq
            data['fit_err_amps'] = pCov_amps

            def _get_pi_hpi_gain(p):
                # p = [yscale, freq, phase_deg, decay, y0, x0]. Wrap phase
                # to [-180, 180] and branch on whether the gain=0 intercept
                # sits at the sinusoid's min or max so the returned gains
                # are always inside the first oscillation. Mirrors
                # fitting.rabi.pi_hpi_from_phase (used by AmplitudeRabiFitting).
                if p[2] > 180:
                    p[2] = p[2] - 360
                elif p[2] < -180:
                    p[2] = p[2] + 360
                if abs(p[2] - 90) > abs(p[2] + 90):  # y-intercept is min
                    pi_gain = (0.25 - p[2] / 360) / p[1]
                    hpi_gain = (0.0 - p[2] / 360) / p[1]
                else:  # y-intercept is max
                    pi_gain = (0.75 - p[2] / 360) / p[1]
                    hpi_gain = (0.5 - p[2] / 360) / p[1]
                return float(pi_gain), float(hpi_gain)

            for key, p in (('avgi', p_avgi), ('avgq', p_avgq), ('amps', p_amps)):
                if isinstance(p, (list, np.ndarray)):
                    pi_gain, hpi_gain = _get_pi_hpi_gain(p)
                    data[f'pi_gain_{key}'] = pi_gain
                    data[f'hpi_gain_{key}'] = hpi_gain
        return data

    def display(self, data=None, fit=True, vline=None, **kwargs):
        if data is None:
            data = self.data

        plt.figure(figsize=(10, 9))
        plt.subplot(
            211,
            title='Coupler Amplitude Rabi (via manipulate channel)',
            ylabel="I [ADC units]",
        )
        plt.plot(data["xpts"][1:-1], data["avgi"][1:-1], 'o-')
        if fit:
            p = data.get('fit_avgi')
            if isinstance(p, (list, np.ndarray)):
                plt.plot(data["xpts"][0:-1], fitter.decaysin(data["xpts"][0:-1], *p))
                pi_gain = data['pi_gain_avgi']
                hpi_gain = data['hpi_gain_avgi']
                print(f'Pi gain from avgi data [DAC units]: {pi_gain}')
                print(f'\tPi/2 gain from avgi data [DAC units]: {hpi_gain}')
                plt.axvline(pi_gain, color='0.2', linestyle='--')
                plt.axvline(hpi_gain, color='0.2', linestyle='--')
                if vline is not None:
                    plt.axvline(vline, color='0.2', linestyle='--')

        plt.subplot(212, xlabel="Gain [DAC units]", ylabel="Q [ADC units]")
        plt.plot(data["xpts"][1:-1], data["avgq"][1:-1], 'o-')
        if fit:
            p = data.get('fit_avgq')
            if isinstance(p, (list, np.ndarray)):
                plt.plot(data["xpts"][0:-1], fitter.decaysin(data["xpts"][0:-1], *p))
                pi_gain = data['pi_gain_avgq']
                hpi_gain = data['hpi_gain_avgq']
                print(f'Pi gain from avgq data [DAC units]: {pi_gain}')
                print(f'\tPi/2 gain from avgq data [DAC units]: {hpi_gain}')
                plt.axvline(pi_gain, color='0.2', linestyle='--')
                plt.axvline(hpi_gain, color='0.2', linestyle='--')

        plt.tight_layout()
        plt.show()

    def save_data(self, data=None):
        print(f'Saving {self.fname}')
        super().save_data(data=data)
