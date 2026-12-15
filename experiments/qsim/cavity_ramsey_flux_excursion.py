"""
Cavity Ramsey around a flux excursion.

CavityFluxExcursionRamseyProgram: displace the manipulate mode, play a flat-top flux pulse on flux_low (kerr_freq,
kerr_gain, kerr_length) as the wait, displace again with the phase advanced by 360 ramsey_freq kerr_length, and read
the vacuum with a slow qubit pi. CavityFluxExcursionRamseyExperiment runs it as a 2D sweep of displace_gain and
kerr_length; its analyze/display are those of KerrCavityRamseyExperiment (experiments/qsim/kerr.py): one global fit
of all gains with the undriven Kerr model (fitting/cavity_kerr.py). The flux pulse moves the mode during the wait, so
K and D are the effective values over the excursion (averaged over its plateau and ramps), not those at a fixed flux.
"""

from slab import AttrDict

from experiments.MM_base import MMAveragerProgram
from experiments.qsim.kerr import KerrCavityRamseyExperiment, KerrEngBaseProgram


class CavityFluxExcursionRamseyProgram(KerrEngBaseProgram):
    """Apply cavity Ramsey preparation and readout around a flux excursion."""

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
        qTest = 0 # only one qubit for now

        self.swap_ds = self.cfg.device.storage._ds_storage
        # choose the channel on which ramsey will run
        if cfg.expt.user_defined_pulse[5] == 1:
            self.cavity_ch = self.flux_low_ch
            self.cavity_ch_types = self.flux_low_ch_type
        elif cfg.expt.user_defined_pulse[5] == 2:
            self.cavity_ch= self.qubit_chs
            self.cavity_ch_types = self.qubit_ch_types
        elif cfg.expt.user_defined_pulse[5] == 3:
            self.cavity_ch = self.flux_high_ch
            self.cavity_ch_types = self.flux_high_ch_type
        elif cfg.expt.user_defined_pulse[5] == 6:
            self.cavity_ch = self.storage_ch
            self.cavity_ch_types = self.storage_ch_type
        elif cfg.expt.user_defined_pulse[5] == 0:
            self.cavity_ch = self.f0g1_ch
            self.cavity_ch_types = self.f0g1_ch_type
        elif cfg.expt.user_defined_pulse[5] == 4:
            self.cavity_ch = self.man_ch
            self.cavity_ch_types = self.man_ch_type

        self.phase_update_channel = self.cavity_ch
        
        self.phase_update_page = [self.ch_page(self.phase_update_channel[qTest])]
        self.r_phase = self.sreg(self.phase_update_channel[qTest], "phase")

        self.current_phase = 0   # in degree

        #for user defined
        if cfg.expt.user_defined_pulse[0]:
            # print('This is designed for displacing manipulate mode, not for swapping pi/2 into man')
            self.user_freq = self.freq2reg(cfg.expt.user_defined_pulse[1], gen_ch=self.cavity_ch[qTest])
            self.user_gain = cfg.expt.user_defined_pulse[2]
            # dirty patch...
            if 'displace_gain' in cfg.expt.keys():
                self.user_gain = cfg.expt.displace_gain
            self.user_sigma = self.us2cycles(cfg.expt.user_defined_pulse[3], gen_ch=self.cavity_ch[qTest])
            self.user_length  = self.us2cycles(cfg.expt.user_defined_pulse[4], gen_ch=self.cavity_ch[qTest])
            # print(f"if user length is 0, then it is a gaussian pulse with sigma {self.user_sigma} cycles")
            # print('user length:', self.user_length)
            self.add_gauss(ch=self.cavity_ch[qTest], name="user_test",
                       sigma=self.user_sigma, length=self.user_sigma*4)

        # load the slow pulse waveform
        _sigma = cfg.device.qubit.pulses.slow_pi_ge.sigma[qTest]
        sigma_2_cycles = self.us2cycles(_sigma, gen_ch=self.qubit_chs[qTest])
        self.add_gauss(ch=self.qubit_chs[qTest], name="slow_pi_ge",
                       sigma=sigma_2_cycles, length=sigma_2_cycles*4)

        self.sync_all(200)
        self.parity_meas_pulse = self.get_parity_str(self.cfg.expt.man_mode_no, return_pulse=True, second_phase=180, fast = False)


    def body(self):
        cfg=AttrDict(self.cfg)
        qTest = self.qubits[0]

        # reset and sync all channels
        self.reset_and_sync()

        # active reset
        if self.cfg.expt.get('active_reset', False):
            params = MMAveragerProgram.get_active_reset_params(self.cfg)
            self.active_reset(**params)


        # play the prepulse for kerr experiment (displacement of manipulate)
        if self.cfg.user_defined_pulse[0]:
            if "prep_e_first" in self.cfg.expt.keys() and self.cfg.expt.prep_e_first:
                print('prep e first')
                _prepulse = [['qubit', 'ge', 'pi', 0]]
                creator = self.get_prepulse_creator(_prepulse)
                self.custom_pulse(cfg, creator.pulse.tolist(), prefix = 'pre')

            if self.user_length == 0: # its a gaussian pulse
                self.setup_and_pulse(ch=self.cavity_ch[qTest],
                                     style="arb",
                                     freq=self.user_freq,
                                     phase=self.deg2reg(0, gen_ch=self.cavity_ch[qTest]),
                                     gain=self.user_gain,
                                     waveform="user_test")
            else: # its a flat top pulse
                self.setup_and_pulse(ch=self.cavity_ch[qTest],
                                     style="flat_top",
                                     freq=self.user_freq,
                                     phase=0,
                                     gain=self.user_gain,
                                     length=self.user_length,
                                     waveform="user_test")
            self.sync_all(self.us2cycles(0.01))


        # wait advanced wait time
        # self.sync_all(self.us2cycles(0.01))
        # self.sync(self.phase_update_page[qTest], self.r_wait)
        ecfg = self.cfg.expt
        kerr_pulse = [
            [ecfg.kerr_freq],
            [ecfg.kerr_gain],
            [ecfg.kerr_length],
            [0],
            [self.cfg.hw.soc.dacs.flux_low.ch[0]],
            ['flat_top'],
            [0.005],
        ]
        _ch_kerr = kerr_pulse[4][0]
        self.sync_all()
        self.custom_pulse(cfg, kerr_pulse, prefix='KerrEng_')
        # self.setup_and_pulse(ch = _ch_kerr,
        #                      style = "const",
        #                      freq = self.freq2reg(kerr_pulse[0][0], gen_ch = _ch_kerr),
        #                      phase = self.deg2reg(kerr_pulse[3][0], gen_ch = _ch_kerr),
        #                      gain = kerr_pulse[1][0],
        #                      length = self.us2cycles(kerr_pulse[2][0]),
        #                      phrst = 1
        #                      )
        self.sync_all()
        self.sync_all(self.us2cycles(0.01))


        if self.cfg.user_defined_pulse[0]:
            if cfg.expt.storage_ramsey[0] and cfg.expt.storage_ramsey[2]:
                phase_adv = 0 
            else:
                phase_adv = (cfg.expt.ramsey_freq * cfg.expt.kerr_length * 360) % 360
            # phase_adv = cfg.expt.ramsey_freq * cfg.expt.kerr_length *360 # in degree
            if self.user_length == 0: # its a gaussian pulse
                self.setup_and_pulse(ch=self.cavity_ch[qTest],
                                     style="arb",
                                     freq=self.user_freq,
                                     phase=self.deg2reg(phase_adv, gen_ch=self.cavity_ch[qTest]),
                                     gain=self.user_gain,
                                     waveform="user_test")
            else: # its a flat top pulse
                self.setup_and_pulse(ch=self.cavity_ch[qTest],
                                     style="flat_top",
                                     freq=self.user_freq,
                                     phase=self.deg2reg(phase_adv, gen_ch=self.cavity_ch[qTest]),
                                     gain=self.user_gain,
                                     length=self.user_length,
                                     waveform="user_test")
            self.sync_all(self.us2cycles(0.01))

        # postpulse
        self.sync_all()
        if cfg.expt.postpulse:
            if cfg.expt.gate_based:
                creator = self.get_prepulse_creator(cfg.expt.post_sweep_pulse)
                self.custom_pulse(cfg, creator.pulse.tolist(), prefix = 'post_')
            else:
                self.custom_pulse(cfg, cfg.expt.post_sweep_pulse, prefix = 'post_')

        if not self.cfg.user_defined_pulse[0]:
            # parity measurement
            if self.cfg.expt.parity_meas:
                self.custom_pulse(self.cfg, self.parity_meas_pulse, prefix='ParityMeas')
        else:
            # _freq = cfg.device.qubit.f_ge[qTest]
            # _phase = 0
            # _gain = cfg.device.qubit.pulses.slow_pi_ge.gain[qTest]
            # _sigma = cfg.device.qubit.pulses.slow_pi_ge.sigma[qTest]
            # _length = cfg.device.qubit.pulses.slow_pi_ge.length[qTest]
            # _style = cfg.device.qubit.pulses.slow_pi_ge.type[qTest]
            # freq_2_reg = self.freq2reg(_freq, gen_ch=self.qubit_chs[qTest])
            # _sigma_2_cycles = self.us2cycles(_sigma, gen_ch=self.qubit_chs[qTest])
            # _length_2_cycles = self.us2cycles(_length, gen_ch=self.qubit_chs[qTest])
            # phase_2_reg = self.deg2reg(_phase, gen_ch=self.qubit_chs[qTest])
            # print(f'_freq: {_freq}, _phase: {_phase}, _gain: {_gain}, _length: {_length}, _style: {_style}')
            gain = cfg.device.qubit.pulses.very_slow_pi_ge.gain[qTest]
            length = cfg.device.qubit.pulses.slow_pi_ge.length[qTest]
            style = cfg.device.qubit.pulses.slow_pi_ge.type[qTest]
            sigma = cfg.device.qubit.pulses.very_slow_pi_ge.sigma[qTest]
            pulse_data = [
                [cfg.device.qubit.f_ge[qTest]],     # frequency
                [gain],                             # gain
                [length],                           # length (us)
                [0],                                # phase
                [self.qubit_chs[qTest]],            # drive channel
                [style],                            # shape
                [sigma]
            ]
            self.custom_pulse(cfg, pulse_data, prefix='slow_ge_rabi')
            self.sync_all()
            # self.setup_and_pulse(ch=self.qubit_chs[qTest],
            #                      style=_style,
            #                      freq=freq_2_reg,
            #                      phase=phase_2_reg,
            #                      gain=_gain,
            #                      length=_length_2_cycles,
            #                      waveform="slow_pi_ge") # slow pi pulse for readout

        self.measure_wrapper()


class CavityFluxExcursionRamseyExperiment(KerrCavityRamseyExperiment):
    """KerrCavityRamseyExperiment with CavityFluxExcursionRamseyProgram (a `program=` argument is overridden)."""

    def __init__(self, *args, **kwargs):
        kwargs["program"] = CavityFluxExcursionRamseyProgram
        super().__init__(*args, **kwargs)
