"""Dual-rail base on tProc v2. v1: experiments/MM_dual_rail_base.py.

v1 has two uses, both kept:
* `MM_dual_rail_base(cfg, soccfg)` as a pulse-table helper outside any program (notebooks: prep_fock_state,
  prep_man_photon, prep_random_state_mode, prepulse_str_for_random_ram_state, generate_sequence, no2gate / gate2no,
  get_total_time_from_running_list). These are pure Python and inherited unchanged. `run_single_shot` ran the v1
  HistogramProgram; here it runs the v2 one (mmlab.experiments.single_qubit.single_shot).
* `MMDualRailAveragerProgram` / `MMDualRailRAveragerProgram` (v1 programs with these helpers): one v2 base,
  `MMDualRailProgramV2` = MMProgramV2 + the helpers (v1 method resolution kept: MM_dual_rail_base.prep_man_photon(man_no,
  photon_no) shadows MM_base's, as in v1). Sweeps are QickSweep1D loops, so there is no separate R variant.
  initialize_beam_splitter_pulse / play_bs_gate are rewritten: one declared flat_top pulse per phase (v1 wrote the
  phase register), played back to back (t='auto', as v1's pulse()).

The dual-rail programs of experiments/dual_rail and the joint parity helpers do not use this class in v1 (they are
MM_base programs); their v2 helpers (play_joint_parity_pulse, joint_parity_active_reset, slow_ge_pulse_active_reset)
are in mmlab/base.py, and MM_base's pure dual-rail table methods (prep_dual_rail_state, prep_dual_rail_logical_state,
dual_rail_gate_sequence, measure_dual_rail, dual_rail_joint_parity, phase tracking) are inherited by MMProgramV2.

Kept from v1 although it looks wrong:
* run_single_shot: the read count given to the Histogram analysis is 4 when expt.singleshot_active_reset, else 1;
  whether the program plays active reset is decided by expt.active_reset (v1 set the singleshot flags at the top level
  of the cfg, where the program does not read them).
* initialize_beam_splitter_pulse picks flux_low below 1000 MHz (1800 MHz elsewhere in MM_base).
"""
from __future__ import annotations

from copy import deepcopy

from experiments.MM_dual_rail_base import MM_dual_rail_base as _V1DualRailBase
from fitting.fit_display_classes import Histogram
from mmlab.base import MMProgramV2


def _run_single_shot(self_expt, data, progress=True):
    from mmlab.experiments.single_qubit.single_shot import HistogramProgram
    sscfg = deepcopy(self_expt.cfg)
    sscfg.expt.reps = sscfg.expt.singleshot_reps
    print("sscfg active reset " + str(sscfg.expt.singleshot_active_reset))
    sscfg.active_reset = sscfg.expt.singleshot_active_reset
    sscfg.man_reset = sscfg.expt.singleshot_man_reset
    sscfg.storage_reset = sscfg.expt.singleshot_storage_reset
    readouts_per_experiment = 4 if sscfg.active_reset else 1
    sscfg.expt.qubit = 0
    sscfg.expt.rounds = 1
    soc = self_expt.im[self_expt.cfg.aliases.soc]
    for key, (e, f) in (("g", (False, False)), ("e", (True, False))):
        sscfg.expt.pulse_e, sscfg.expt.pulse_f = e, f
        prog = HistogramProgram(soccfg=self_expt.soccfg, cfg=sscfg)
        prog.acquire_iq(soc, progress=progress)
        data[f"I{key}"], data[f"Q{key}"] = prog.collect_shots()
    fitter = Histogram(data=data, span=self_expt.cfg.expt.span, verbose=False, readout_per_round=readouts_per_experiment,
                       threshold=self_expt.cfg.device.readout.threshold[0], config=self_expt.cfg, station=self_expt.im)
    fitter.analyze(plot=False)
    for k in ("fids", "angle", "thresholds", "confusion_matrix"):
        data[k] = fitter.results[k]
    return data


class MM_dual_rail_base(_V1DualRailBase):
    """v1's helper class; run_single_shot runs the v2 HistogramProgram."""

    def run_single_shot(self, self_expt, data, progress=True, debug=False):
        return _run_single_shot(self_expt, data, progress)


class MMDualRailProgramV2(MMProgramV2, _V1DualRailBase):
    """v2 counterpart of MMDualRailAveragerProgram / MMDualRailRAveragerProgram."""

    def run_single_shot(self, self_expt, data, progress=True, debug=False):
        return _run_single_shot(self_expt, data, progress)

    def initialize_beam_splitter_pulse(self):
        """cfg.expt.bs_para = [freq MHz, gain DAC, length us, ramp sigma us]: a flat_top on flux_low (< 1000 MHz) or
        flux_high, 6-sigma ramps."""
        bs = self.cfg.expt.bs_para
        self.f_bs, self.gain_beamsplitter, self.length_beamsplitter, self.ramp_beamsplitter = (
            float(bs[0]), bs[1], float(bs[2]), float(bs[3]))
        self.bs_ch = self.flux_low_ch if self.f_bs < 1000 else self.flux_high_ch
        ch = self._ch(self.bs_ch)
        if ch is None:
            self._unmapped("beam splitter flux")
        self.bs_env = self._gauss_env(ch, self.ramp_beamsplitter, 6)
        self._bs_pulses = {}

    def _bs_pulse(self, phase) -> str:
        key = round(float(phase) % 360, 9)
        if key not in self._bs_pulses:
            ch = self._ch(self.bs_ch)
            name = self._name("bs")
            self.add_pulse(ch=ch, name=name, style="flat_top", envelope=self.bs_env, freq=self.f_bs, phase=key,
                           gain=self.g(self.gain_beamsplitter, ch), length=self.length_beamsplitter)
            self._bs_pulses[key] = name
        return self._bs_pulses[key]

    def play_bs_gate(self, cfg, phase=0, times=1, wait=False):
        """v1: `times` beam-splitter pulses at `phase`, back to back; [10 ns]; [sync if cfg.expt.sync]."""
        name, ch = self._bs_pulse(phase), self._ch(self.bs_ch)
        for _ in range(times):
            self.pulse(ch=ch, name=name, t="auto")
        if wait:
            self.delay_auto(0.01)
        if cfg.expt.sync:
            self.delay_auto()
