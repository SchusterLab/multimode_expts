"""Cavity Ramsey around a flux excursion, on tProc v2. v1: experiments/qsim/cavity_ramsey_flux_excursion.py.

* CavityRamseyKerrFitExperiment: v1's Kerr fit (analyze: per-gain Ramsey fits, then frequency against |alpha|^2) and
  helpers, on the v2 KerrCavityRamseyExperiment (mmlab/experiments/qsim/kerr.py: QsimExperiment acquire, default
  program KerrCavityRamseyProgram).
* CavityFluxExcursionRamseyProgram: v1's own initialize and body (not the template's), in v1's order:
  reset_and_sync; [active_reset]; [user_defined_pulse: (ge pi if prep_e_first) the user pulse on the line of
  user_defined_pulse[5] (0 sideband, 1 flux_low, 2 qubit, 3 flux_high, 4 manipulate, 6 storage_in) at
  user_defined_pulse[1] MHz, gain displace_gain if set else user_defined_pulse[2], a 4-sigma Gaussian of
  user_defined_pulse[3] us when user_defined_pulse[4] is 0 else a flat_top of that plateau with those ramps, 10 ns];
  sync; the Kerr excursion (custom_pulse flat_top row on flux_low: kerr_freq, kerr_gain, kerr_length, ramps 0.005 us);
  sync, 10 ns; [user pulse again at phase ramsey_freq * kerr_length * 360 mod 360, or 0 when storage_ramsey[0] and
  storage_ramsey[2], 10 ns]; sync; [postpulse: gate-based or raw table]; parity_meas pulse (without
  user_defined_pulse, if parity_meas) or the slow ge pi readout (with it); measure_wrapper.
* CavityFluxExcursionRamseyExperiment: the fit Experiment with this program forced (v1 __init__), and v1's
  fitter_compatibility, analyze_peak and display_peak (CavityRamseyGainSweepFitting).

Deviations from v1 (and v1 behaviour kept although it looks wrong)
-----------------------------------------------------------------
* Those of mmlab/experiments/qsim/qsim_base.py and custom_pulse (mmlab/base.py). v1's __init__ copied reps and rounds
  into cfg; the v2 base reads cfg.expt.
* user_defined_pulse[5] outside 0-4, 6: v1 left cavity_ch unset and failed (AttributeError); v2 raises ValueError.
  6 (storage_in) has no port on the BF5 v2 image: it raises Unmapped, as any storage_in use.
* v1 computed phase_update_channel / page / r_phase and declared a 'slow_pi_ge' Gaussian that nothing used; the
  port does neither. v1 printed 'prep e first' at every compile; v2 does not.
* Kept from v1: the slow ge pi readout mixes two calibrations: gain and sigma of very_slow_pi_ge, length and type of
  slow_pi_ge (through custom_pulse). The Kerr row's ramps are a literal 0.005 us. The flat_top user pulse uses the
  4-sigma user Gaussian for its ramps (as v1's flat_top with waveform 'user_test'). As v1, user_length counts as 0
  when it is under one generator cycle. CavityFluxExcursionRamseyExperiment ignores a `program=` argument (v1
  overwrote it). analyze_peak prints the literal "data['gain_list']" (v1).
"""
from __future__ import annotations

from experiments.MM_base import MM_base
from experiments.qsim import cavity_ramsey_flux_excursion as _v1
from mmlab import hw as HW
from mmlab.experiments.qsim.kerr import KerrCavityRamseyExperiment, KerrEngBaseProgram
from mmlab.experiments.qsim.qsim_base import INIT_SYNC_V1_CYCLES


class CavityRamseyKerrFitExperiment(KerrCavityRamseyExperiment, _v1.CavityRamseyKerrFitExperiment):
    """v1's Kerr fit of cavity Ramsey traces across displacement gains, with the v2 acquire."""


class CavityFluxExcursionRamseyProgram(KerrEngBaseProgram):
    """Cavity Ramsey preparation and readout around a flux excursion (v1)."""

    CAVITY_LINES = {1: "flux_low_ch", 2: "qubit_chs", 3: "flux_high_ch", 6: "storage_ch", 0: "f0g1_ch", 4: "man_ch"}

    def initialize(self):
        cfg = self.cfg
        e = cfg.expt
        self.MM_base_initialize()
        q = 0
        self.swap_ds = cfg.device.storage._ds_storage
        sel = e.user_defined_pulse[5]
        if sel not in self.CAVITY_LINES:
            raise ValueError(f"user_defined_pulse[5] = {sel}: v1 maps only {sorted(self.CAVITY_LINES)} (v1 failed "
                             "later with an AttributeError)")
        self.cavity_ch = getattr(self, self.CAVITY_LINES[sel])
        self.current_phase = 0
        if e.user_defined_pulse[0]:
            ch = self._ch(self.cavity_ch[q])
            if ch is None:
                self._unmapped(self.CAVITY_LINES[sel].replace("_chs", "").replace("_ch", ""))
            self.user_ch = int(ch)
            self.user_freq = e.user_defined_pulse[1]
            self.user_gain = e.displace_gain if "displace_gain" in e else e.user_defined_pulse[2]
            self.user_env = self._gauss_env(self.user_ch, float(e.user_defined_pulse[3]), 4)
            self.user_length = float(e.user_defined_pulse[4])
            if self.us2cycles(self.user_length, gen_ch=self.user_ch) == 0:      # v1: length in cycles == 0
                self.user_length = 0
        self.delay_auto(INIT_SYNC_V1_CYCLES / HW.V1_TPROC_MHZ)
        self.parity_meas_pulse = self.get_parity_str(e.man_mode_no, return_pulse=True, second_phase=180, fast=False)

    def _user_pulse(self, phase_deg):
        name = self._name("user_test")
        kw = dict(ch=self.user_ch, name=name, envelope=self.user_env, freq=self.user_freq,
                  phase=float(phase_deg) % 360, gain=self.g(self.user_gain, self.user_ch))
        if self.user_length == 0:
            self.add_pulse(style="arb", **kw)
        else:
            self.add_pulse(style="flat_top", length=self.user_length, **kw)
        self.pulse(ch=self.user_ch, name=name, t="auto")

    def body(self):
        cfg = self.cfg
        e = cfg.expt
        q = self.qubits[0]
        self.reset_and_sync()
        if e.get("active_reset", False):
            self.active_reset(**MM_base.get_active_reset_params(cfg))

        if cfg.user_defined_pulse[0]:
            if e.get("prep_e_first", False):
                self.custom_pulse(cfg, self.get_prepulse_creator([["qubit", "ge", "pi", 0]]).pulse.tolist(),
                                  prefix="pre")
            self._user_pulse(0)
            self.delay_auto(0.01)

        kerr_pulse = [[e.kerr_freq], [e.kerr_gain], [e.kerr_length], [0], [cfg.hw.soc.dacs.flux_low.ch[0]],
                      ["flat_top"], [0.005]]
        self.delay_auto()
        self.custom_pulse(cfg, kerr_pulse, prefix="KerrEng_")
        self.delay_auto()
        self.delay_auto(0.01)

        if cfg.user_defined_pulse[0]:
            if e.storage_ramsey[0] and e.storage_ramsey[2]:
                phase_adv = 0
            else:
                phase_adv = (e.ramsey_freq * e.kerr_length * 360) % 360
            self._user_pulse(phase_adv)
            self.delay_auto(0.01)

        self.delay_auto()
        if e.postpulse:
            if e.gate_based:
                self.custom_pulse(cfg, self.get_prepulse_creator(e.post_sweep_pulse).pulse.tolist(), prefix="post_")
            else:
                self.custom_pulse(cfg, e.post_sweep_pulse, prefix="post_")

        if not cfg.user_defined_pulse[0]:
            if e.parity_meas:
                self.custom_pulse(cfg, self.parity_meas_pulse, prefix="ParityMeas")
        else:
            p = cfg.device.qubit.pulses
            table = [[cfg.device.qubit.f_ge[q]], [p.very_slow_pi_ge.gain[q]], [p.slow_pi_ge.length[q]], [0],
                     [self.qubit_chs[q]], [p.slow_pi_ge.type[q]], [p.very_slow_pi_ge.sigma[q]]]
            self.custom_pulse(cfg, table, prefix="slow_ge_rabi")
            self.delay_auto()
        self.measure_wrapper()


class CavityFluxExcursionRamseyExperiment(CavityRamseyKerrFitExperiment):
    """The Kerr fit Experiment with CavityFluxExcursionRamseyProgram, and v1's gain-sweep peak analysis."""

    default_program = CavityFluxExcursionRamseyProgram

    def __init__(self, *args, **kwargs):
        kwargs["program"] = CavityFluxExcursionRamseyProgram
        super().__init__(*args, **kwargs)

    fitter_compatibility = _v1.CavityFluxExcursionRamseyExperiment.fitter_compatibility
    analyze_peak = _v1.CavityFluxExcursionRamseyExperiment.analyze_peak
    display_peak = _v1.CavityFluxExcursionRamseyExperiment.display_peak
