"""Dual-rail beam-splitter RB with post-selection on tProc v2. v1: experiments/single_qubit/rb_BSgate_postselection.py
(the runner of experiments/sequential_experiment_classes.MM_DualRailRB; generate_sequence and
pad_sequences_to_homogeneous are v1's).

Ported: SingleBeamSplitterRBPostselectionrun (on mmlab.dual_rail_base.MMDualRailProgramV2),
SingleBeamSplitterRBPostSelection.

Sequence as v1: phase reset, 0.2 us, [active reset: ge, ef, g herald, with rb_man_reset / rb_storage_reset],
[prepulse: gate-based pre_sweep_pulse], ge pi, ef pi, f0-g1 (M1) pi, the RB gates on the beam splitter (bs_para,
6-sigma ramps; X/Y two pulses, the half gates one; each gate bs_repeat times; 10 ns after a gate whose index is a
multiple of gates_per_wait; a sync after each gate if expt.sync), sync, Alice's measurement pulses (parity string with
second phase 0, or f0-g1 then ef pi), 0.05 us, the first readout [as a ge active reset if
reset_qubit_via_active_reset_after_first_meas, else a plain readout followed by postselection_delay], sync,
[parity string if reset_qubit_after_parity], [ef pi then f0-g1 pi unless parity_meas], two BS pulses at phase 0,
10 ns, Bob's measurement pulses, measure_wrapper. Reads per shot: 2, or 5 with rb_active_reset (as v1).
Data as v1: Ig/Qg/Ie/Qe (when single_shot_bef_expt), fids, angle, thresholds, confusion_matrix, Idata/Qdata (one
(read_num, rb_reps) array per sequence and prepulse string), sequences.

Kept from v1 although it looks wrong:
  * the single-shot calibration mutates self.cfg (reps, qubit, rounds, pulse_e, pulse_f) and, with expt.prepulse,
    plays the prepulse too (the HistogramProgram reads expt.prepulse / gate_based); the RB runs then set reps to rb_reps;
  * ram_prepulse_strs is iterated as given: the YAML default `None` is the string 'None', so each variation runs four
    times (once per character, with expt.prepulse as configured);
  * the Histogram analysis gets expt.readout_per_round as the read count, whatever the HistogramProgram reads.
Not ported (raise): ram_prepulse[0] with ram_prepulse_strs None: v1 builds MM_dual_rail_base(cfg=...) without
soccfg, a TypeError.
Deviations: the reads per shot come from the v2 program and are checked against v1's read_num (v1 reshaped
whatever it got). The beam-splitter phases are declared pulses, one per phase (v1 wrote the phase register; the
setup flag no longer matters). Shots are normalised by the readout length without v1's +1 cycle. Reps run outermost
on v2; the (read_num, reps) layout is v1's.
"""
from __future__ import annotations

from tqdm import tqdm

from experiments.single_qubit.rb_BSgate_postselection import (
    SingleBeamSplitterRBPostSelection as _V1Experiment, generate_sequence)
from mmlab.dual_rail_base import MMDualRailProgramV2
from mmlab.experiments.single_qubit._rb import histogram_fit, histogram_ge, play_bs_running_list, rb_shots


class SingleBeamSplitterRBPostselectionrun(MMDualRailProgramV2):
    _pre_selection_filtering = True

    def _initialize(self, cfg):
        self.MM_base_initialize()
        self.initialize_beam_splitter_pulse()
        self.parity_pulse_for_custom_pulse = self.get_parity_str(man_mode_no=1, return_pulse=True, second_phase=0)
        self.f0g1_for_custom_pulse = self.get_prepulse_creator([["man", "M1", "pi", 0]]).pulse.tolist()
        self.ef_for_custom_pulse = self.get_prepulse_creator([["qubit", "ef", "pi", 0]]).pulse.tolist()
        self.ge_for_custom_pulse = self.get_prepulse_creator([["qubit", "ge", "pi", 0]]).pulse.tolist()
        self.delay_auto(0.2)

    def measure_parity_or_f0g1(self, common_prefix="bob", measure_wrapper_bool=True):
        cfg = self.cfg
        if cfg.expt.parity_meas:
            self.custom_pulse(cfg, self.parity_pulse_for_custom_pulse, prefix="parity_" + common_prefix)
        else:
            self.custom_pulse(cfg, self.f0g1_for_custom_pulse, prefix="f0g1" + common_prefix)
            self.custom_pulse(cfg, self.ef_for_custom_pulse, prefix="ef" + common_prefix)
        if measure_wrapper_bool:
            self.measure_wrapper()

    def _body(self, cfg):
        e, q = cfg.expt, self.qubits[0]
        self.reset_and_sync()
        self.delay_auto(0.2)
        if e.rb_active_reset:
            self.active_reset(man_reset=e.rb_man_reset, storage_reset=e.rb_storage_reset, ef_reset=True,
                              pre_selection_reset=True, prefix="base")
        if e.prepulse:
            self.custom_pulse(cfg, self.get_prepulse_creator(e.pre_sweep_pulse).pulse.tolist(), prefix="pre10")
        self.custom_pulse(cfg, self.ge_for_custom_pulse, prefix="pre11")
        self.custom_pulse(cfg, self.ef_for_custom_pulse, prefix="pre12")
        self.custom_pulse(cfg, self.f0g1_for_custom_pulse, prefix="pre13")
        play_bs_running_list(self, cfg, e.running_list)
        self.delay_auto()
        # Alice
        self.measure_parity_or_f0g1(common_prefix="alice_meas", measure_wrapper_bool=False)
        self.delay_auto(0.05)
        if e.reset_qubit_via_active_reset_after_first_meas:
            self.active_reset(man_reset=False, storage_reset=False, ef_reset=False, pre_selection_reset=False,
                              prefix="post_meas")
        else:
            self._readout(q)
            self.wait_auto()
            self.delay_auto(float(e.postselection_delay))
        self.delay_auto()
        if e.reset_qubit_after_parity:
            self.custom_pulse(cfg, self.parity_pulse_for_custom_pulse, prefix="parity_post_meas1")
        # Bob
        if not e.parity_meas:
            self.custom_pulse(cfg, self.ef_for_custom_pulse, prefix="ef_for_prepping_bob")
            self.custom_pulse(cfg, self.f0g1_for_custom_pulse, prefix="f0g1_for_prepping_bob")
        self.play_bs_gate(cfg, phase=0, times=2, wait=True)
        self.measure_parity_or_f0g1(common_prefix="bob_meas")


class SingleBeamSplitterRBPostSelection(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        if e.ram_prepulse_strs is None and e.ram_prepulse[0]:
            raise NotImplementedError("ram_prepulse without ram_prepulse_strs: v1 builds MM_dual_rail_base(cfg=...) "
                                      "without soccfg (TypeError); pass ram_prepulse_strs")
        data = dict(Ig=[], Qg=[], Ie=[], Qe=[], fids=[], angle=[], thresholds=[], confusion_matrix=[])
        if e.single_shot_bef_expt:
            sscfg = self.cfg                                    # v1: the same object, mutated
            sscfg.expt.reps = sscfg.expt.singleshot_reps
            sscfg.expt.qubit, sscfg.expt.rounds = 0, 1
            data.update(histogram_ge(self, sscfg, progress))
            histogram_fit(self, data, e.readout_per_round, e.threshold)
        data["Idata"], data["Qdata"] = [], []
        e.reps = e.rb_reps
        sequences = []
        read_num = 5 if e.rb_active_reset else 2
        for _ in tqdm(range(int(e.variations)), disable=not progress):
            e.running_list = generate_sequence(e.rb_depth, iRB_gate_no=e.IRB_gate_no)
            sequences.append(e.running_list)
            if e.ram_prepulse_strs is None:
                e.prepulse = False
                prepulse_strs = [[None]]
            else:
                prepulse_strs = e.ram_prepulse_strs
            for prepulse_str in prepulse_strs:
                e.pre_sweep_pulse = prepulse_str
                prog = SingleBeamSplitterRBPostselectionrun(soccfg=self.soccfg, cfg=self.cfg)
                self.prog = prog
                prog.acquire_iq(self.im[self.cfg.aliases.soc])
                ii, qq = rb_shots(prog, read_num)
                data["Idata"].append(ii)
                data["Qdata"].append(qq)
        data["sequences"] = self.pad_sequences_to_homogeneous(sequences)
        self.data = data
        return data
