from copy import deepcopy

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm_notebook as tqdm

from experiments.dataset import StorageManSwapDataset
from experiments.trust import TrustRule
from fitting.contract import curve, judge, result_scalars
from fitting.error_amplification import ea_product, fit_error_amplification
from fitting.storage import STARK_TRUST, check_stark_phase
from experiments.qsim.qsim_base import QsimExperiment, QsimProgram
from experiments.qsim.utils import (
    fit_cos2d,
)


class SidebandStarkProgram(QsimProgram):
    """
    First initialize a photon into man1 by qubit ge, qubit ef, f0g1 
    Then do a rabi on the sideband
    """

    def core_pulses(self):
        m1s_kwarg = self.m1s_kwargs[self.cfg.expt.init_stor-1]
        m1s_kwarg['freq'] += self.freq2reg(self.cfg.expt.detune, gen_ch=m1s_kwarg['ch'])

        # first hpi
        self.setup_and_pulse(**m1s_kwarg)

        self.sync_all(self.us2cycles(self.cfg.expt.wait))

        # second hpi with updated phase
        m1s_kwarg.update({
            'phase': self.deg2reg(self.cfg.expt.advance_phase),
        })
        self.setup_and_pulse(**m1s_kwarg)

        self.sync_all(self.us2cycles(0.1))


class SidebandStarkExperiment(QsimExperiment):
    def analyze(self, data=None, fit=True, fitparams = None, **kwargs):
        if data is None:
            data = self.data

        if fit:
            self.fit_result = fit_cos2d(self.data['avgi'],
                                        self.data['xpts'],
                                        self.data['ypts'],
                                        plot=True)
            self.f_acstark = self.fit_result.best_values['f']
            self.data['best_fit'] = self.fit_result.best_fit.reshape(self.data['avgi'].shape)
            print(f'AC Stark freq: {self.f_acstark:.6f}MHz')



class SidebandStarkAmplificationProgram(QsimProgram):
    """
    1. Apply pi/2 swap pulse made of floquet pulses on stor_A
    2. Apply another floquet 2pi pulse on stor_B to calibrate the matrix element for. Do this xN times for error amplification
    3. Apply a -pi/2 swap pulse of floquet pulses on stor_A, with advanced phase
    
    Parameters in cfg.expt (sweepable):
    stor_A
    stor_B
    n_pulse: Nx pulses on stor B 
    advance_phase: phase of the last pulse on stor_A
    scramble_sync_cycles: The cycle between floquet pulses.
    include_10cycles_buffer: Whether to include ``scramble_sync_cycles`` for stor_B
    include_10cycles_buffer_in_pi_half: Whether to include ``scramble_sync_cycles`` for stor_A
    """

    def core_pulses(self):
        _scramble_sync_cycles = self.cfg.expt.get("scramble_sync_cycles", None)
        
        #---------- Legacy setting. Default is False
        _use_legacy_branch = self.cfg.expt.get("use_legacy_branch", False)
        
        _l_sync_on = self.cfg.expt.get("include_10cycles_buffer", False)
        _l_sync_on_hpi = self.cfg.expt.get("include_10cycles_buffer_in_pi_half", False)
        
        _legacy_pi_sync = (_use_legacy_branch and _l_sync_on)
        _legacy_hpi_sync = (_legacy_pi_sync and _l_sync_on_hpi)
        
        
        
        i_storA = self.cfg.expt.stor_A - 1
        i_storB = self.cfg.expt.stor_B - 1
        m1s_kwarg_A = self.m1s_kwargs[i_storA]
        m1s_kwarg_B = self.m1s_kwargs[i_storB]

        n_pulse_B = self.cfg.expt.n_pulse
        pi_frac_A = self.m1s_pi_fracs[i_storA]
        pi_frac_B = self.m1s_pi_fracs[i_storB]

        ch_A = m1s_kwarg_A['ch']
        ch_B = m1s_kwarg_B['ch']
        channel_page_B = self.ch_page(ch_B)
        r_phase_B= self.sreg(ch_B, "phase")

        # Apply pi/2 pulse on stor_A
        self.set_pulse_registers(**m1s_kwarg_A)
        for i in range(pi_frac_A // 2):
            self.pulse(ch_A)
            if _legacy_hpi_sync or (_scramble_sync_cycles is not None):
                self.sync_all(_scramble_sync_cycles)
            else:
                print("[WARNING] NO GAP between floquet pulses")
        self.sync_all()
        

        # Apply a (pi/12, -pi/12) * n_pulse gate on stor_B
        phase = 0
        self.set_pulse_registers(**m1s_kwarg_B)
        for i in range(n_pulse_B):
            for j in range(2):
                self.pulse(ch_B)
                # update the phase modulo 360
                phase += 180
                phase = phase % 360
                _phase_reg = self.deg2reg(phase, gen_ch=ch_B)
                self.safe_regwi(channel_page_B, r_phase_B, _phase_reg)
                if _legacy_pi_sync or (_scramble_sync_cycles is not None):
                    self.sync_all(_scramble_sync_cycles)
                else:
                    print("[WARNING] NO GAP between floquet pulses")
        advance_phase_A = self.deg2reg(2 * n_pulse_B * self.cfg.expt.advance_phase)
        self.sync_all()
        
        # Apply -pi/2 pulse on stor_A with advanced phase
        m1s_kwarg_A_advanced = deepcopy(m1s_kwarg_A)
        m1s_kwarg_A_advanced['phase'] = advance_phase_A
        self.set_pulse_registers(**m1s_kwarg_A_advanced)
        for i in range(pi_frac_A // 2):
            self.pulse(m1s_kwarg_A_advanced['ch'])
            if _legacy_hpi_sync or (_scramble_sync_cycles is not None):
                self.sync_all(_scramble_sync_cycles)
            else:
                print("[WARNING] NO GAP between floquet pulses")
        self.sync_all()

class SidebandStarkAmplificationExperiment(TrustRule, QsimExperiment):
    def analyze(self, data=None, fit=True, state_fin='g'):
        """The phase peak of the error amplification (arXiv:2406.08295): the rows scaled with the single-shot levels
        so that the right final state reads 1, multiplied and normalised (``ea_product``), and fitted with the
        Gaussian of ``fitting.error_amplification`` (periodic: a phase scan wraps). ``self.estimate`` is the fit,
        ``self.trust_result`` the fit judged by ``storage.check_stark_phase`` with ``STARK_TRUST`` (centre inside,
        error < 0.5 deg, a product peak); ``ea_*`` in the data dict. The positional ``fit_avgi`` ([offset, height,
        center, sigma]) and ``fit_prod_avgi_err`` stay for the notebooks that index them."""
        if data is None:
            data = self.data
        levels = (self.cfg.device.readout.Ig[0], self.cfg.device.readout.Ie[0])
        data['prod_avgi'] = ea_product(data['avgi'], levels, state_fin)
        if not fit:
            self.trust_result = None
            return data
        r = fit_error_amplification(data['xpts'], data['prod_avgi'], periodic=True)
        self.estimate = r
        self.trust_result = judge(dict(r), check_stark_phase(r, data['xpts'], **STARK_TRUST)) if r['ok'] else r
        data.update(result_scalars(r, 'ea_'))
        data['prod_avgi_fit'] = curve(r, data['xpts'])
        names = ('offset', 'height', 'center', 'sigma')
        data['fit_avgi'] = np.array([r[n] for n in names])
        data['fit_prod_avgi_err'] = np.array([r[f'{n}_err'] for n in names])
        return data

    def display(self, data=None, fit=False):
        if data is None:
            data=self.data 

        fig, axs = super().display(data, fit=fit)

        x_sweep = data['xpts']
        xlabel = self.cfg.swept_params[-1]

        if fit:
            x_opt = data.get('ea_center', np.nan)
            if np.isfinite(x_opt):
                axs[0].axvline(x_opt, color='black', linestyle='--')
                axs[1].axvline(x_opt, color='black', linestyle='--')

            fig2, ax2 = plt.subplots(figsize=(6, 4))
            ax2.scatter(x_sweep, data['prod_avgi'], label='Avg I Product')
            # add the fit line if available
            if 'prod_avgi_fit' in data:
                ax2.plot(x_sweep, data['prod_avgi_fit'], label='Fit Avg I Product', color='black')
                # add a text annotation for the optimal point if available and put it in the upper left corner
                text = f"Optimal Phase: {x_opt:.2f} +/- {data.get('ea_center_err', np.nan):.2f} deg"
                ax2.axvline(x_opt, color='black', linestyle='--')
                ax2.text(0.05, 0.95, text, transform=ax2.transAxes, fontsize=10,
                         verticalalignment='top', bbox=dict(facecolor='white', alpha=0.5))

            ax2.set_xlabel(xlabel)
            ax2.set_ylabel('Avg I Product')
            ax2.legend(loc='lower left')
            ax2.grid()
        plt.show()
        return fig, axs

