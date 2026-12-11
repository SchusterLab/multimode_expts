"""Beam-splitter RB with a storage post-selection readout on tProc v2. v1:
experiments/single_qubit/rb_BSgate_postselection_storage.py (generate_sequence is v1's; class names as v1, which are
the same as rb_BSgate_postselection's).

Ported: SingleBeamSplitterRBPostselectionrun, SingleBeamSplitterRBPostSelection.

Sequence as v1: phase reset, 0.2 us, [prepulse: pre_sweep_pulse as a raw pulse table], the RB gates on the beam
splitter (bs_para; X/Y two pulses, the half gates one; each gate bs_repeat times; 10 ns after a gate whose index is a
multiple of gates_per_wait; a sync after each gate if expt.sync), sync, [postpulse: post_sweep_pulse, raw table],
0.05 us, readout followed by postselection_delay, post_selection_pulse (raw table), 0.05 us, readout, relax_delay.
Two reads per shot. Before the RB runs, a g/e single-shot calibration (always, as v1) with the v2 HistogramProgram.
Data as v1: Ig/Qg/Ie/Qe, fids, angle, thresholds, confusion_matrix, Idata/Qdata (one (2, rb_reps) array per sequence).

As v1, the beam-splitter ramps are 4 sigma long (rb_BSgate_postselection and the dual-rail base use 6).
v1 wrote each gate's phase into the register page numbered bs_ch[0] (a gen index, not ch_page(bs_ch)); on BF5 the
beam splitter is gen 1, whose page is 1, so the per-gate phases did play: the port plays them.
Kept from v1 although it looks wrong: the calibration mutates self.cfg (reps, qubit, rounds, pulse_e, pulse_f) and,
with expt.prepulse, plays the RB prepulse too (the HistogramProgram reads expt.prepulse / gate_based / pre_sweep_pulse);
the Histogram analysis gets expt.readout_per_round as the read count, whatever the HistogramProgram reads.
Not ported (raise): rb_active_reset: v1 never added the qubit waveforms its active reset plays (no
MM_base_initialize), so it failed to compile.
Deviations: v1 did not call MM_base_initialize; the v2 program does (declares every line, including the beam-splitter
line v1 left undeclared, and the standard qubit pulses). One declared pulse per beam-splitter phase (v1 wrote the phase
register; the setup flag no longer matters). Reads per shot come from the program, checked against v1's 2. Shots are
normalised by the readout length without v1's +1 cycle.
"""
from __future__ import annotations

from tqdm import tqdm

from experiments.single_qubit.rb_BSgate_postselection_storage import (
    SingleBeamSplitterRBPostSelection as _V1Experiment, generate_sequence)
from mmlab.dual_rail_base import MMDualRailProgramV2
from mmlab.experiments.single_qubit._rb import histogram_fit, histogram_ge, play_bs_running_list, rb_shots

READ_NUM = 2


class SingleBeamSplitterRBPostselectionrun(MMDualRailProgramV2):
    def _initialize(self, cfg):
        if cfg.expt.rb_active_reset:
            raise NotImplementedError("rb_active_reset: the v1 program never added the qubit waveforms its active "
                                      "reset plays (it did not call MM_base_initialize) and failed to compile")
        self.MM_base_initialize()
        self.initialize_beam_splitter_pulse()
        self.bs_env = self._gauss_env(self._ch(self.bs_ch), self.ramp_beamsplitter, 4)     # v1: 4-sigma ramps
        self.delay_auto(0.2)

    def _body(self, cfg):
        e, q = cfg.expt, self.qubits[0]
        self.reset_and_sync()
        self.delay_auto(0.2)
        if e.prepulse:
            self.custom_pulse(cfg, e.pre_sweep_pulse, prefix="pre")
        play_bs_running_list(self, cfg, e.running_list)
        self.delay_auto()
        if e.postpulse:
            self.custom_pulse(cfg, e.post_sweep_pulse, prefix="post22")
        self.delay_auto(0.05)
        self._readout(q)
        self.wait_auto()
        self.delay_auto(float(e.postselection_delay))
        self.custom_pulse(cfg, e.post_selection_pulse, prefix="selection11")
        self.delay_auto(0.05)
        self._readout(q)
        self.wait_auto()
        self.delay_auto(float(cfg.device.readout.relax_delay[q]))


class SingleBeamSplitterRBPostSelection(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        if e.rb_active_reset:
            raise NotImplementedError("rb_active_reset: the v1 program never added the qubit waveforms its active "
                                      "reset plays (it did not call MM_base_initialize) and failed to compile")
        sscfg = self.cfg                                        # v1: the same object, mutated
        sscfg.expt.reps = sscfg.expt.singleshot_reps
        sscfg.expt.qubit, sscfg.expt.rounds = 0, 1
        data = histogram_ge(self, sscfg, progress)
        histogram_fit(self, data, e.readout_per_round, e.threshold)
        data["Idata"], data["Qdata"] = [], []
        e.reps = e.rb_reps
        for _ in tqdm(range(int(e.variations)), disable=not progress):
            e.running_list = generate_sequence(e.rb_depth, iRB_gate_no=e.IRB_gate_no)
            prog = SingleBeamSplitterRBPostselectionrun(soccfg=self.soccfg, cfg=self.cfg)
            self.prog = prog
            prog.acquire_iq(self.im[self.cfg.aliases.soc])
            ii, qq = rb_shots(prog, READ_NUM)
            data["Idata"].append(ii)
            data["Qdata"].append(qq)
        self.data = data
        return data
