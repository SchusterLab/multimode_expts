"""Single-qubit RB (Ziqian 2023-11) on tProc v2. v1: experiments/single_qubit/rb_ziqian.py (generate_sequence is v1's;
the runner of the SingleRB_sweep_* functions in experiments/sequential_experiment.py).

Ported: SingleRBrun, SingleRB.

Sequence as v1: the RB gates, each made of ge pi/2 pulses (hpi_ge sigma and gain, f_ge, 4 sigma) played back to back
and followed by a sync: X two at 0 deg, Y two at -90, X/2 one at 0, Y/2 one at -90, -X/2 one at -180, -Y/2 one at 90
(v1's phase convention, kept). With expt.prepulse, before every gate but the first: the pre_sweep_pulse gate list
through MMProgramV2.custom_pulse_with_preloaded_wfm, then the virtual Z of the later gates advances by
expt.f0g1_offset (deg); with expt.postpulse, after every gate (gate 0 too): the post_sweep_pulse gate list, the same
way. Then the parity string (hpi, parity_M1 wait, hpi at 180) through custom_pulse, 0.05 us,
readout, relax_delay. No phase reset (v1 commented it out). One read per shot.
Before the RB runs, a g/e single-shot calibration with the v2 HistogramProgram (v1 used the v1 HistogramProgram; the
single_shot_old import in v1 is unused) and the Histogram analysis; reads per round 4 if expt.active_reset, else 1.
Data as v1: Ig/Qg/Ie/Qe, fids, angle, thresholds, confusion_matrix, Idata/Qdata (one (1, rb_reps) array per sequence).

Kept from v1 although it looks wrong: the calibration mutates self.cfg (reps, qubit, rounds, pulse_e, pulse_f); the RB
runs then set reps to rb_reps.
The pre/post tables play as base's custom_pulse_with_preloaded_wfm does (its docstring: v1's line numbering by role,
the shared pi_ge envelope for gauss rows on the qubit line, expt.preloaded_pulses / use_arb_waveform not ported).
Not ported (raise):
  * rb_active_reset: v1 then acquired 4 reads per shot, but its program plays no active reset (one read).
Deviations: the gate phases are declared pulses, one per phase (v1 wrote the registers each time). Shots are normalised
by the readout length without v1's +1 cycle. Reps run outermost on v2; the (1, reps) layout is v1's.
"""
from __future__ import annotations

from tqdm import tqdm

from experiments.single_qubit.rb_ziqian import SingleRB as _V1Experiment, generate_sequence
from mmlab.base import MMProgramV2
from mmlab.experiments.single_qubit._rb import histogram_fit, histogram_ge, rb_shots

# gate number -> (phase deg, ge pi/2 pulses), v1 SingleRBrun.body
GE_GATES = {1: (0, 2), 2: (-90, 2), 3: (0, 1), 4: (-90, 1), 5: (-180, 1), 6: (90, 1)}
PARITY_STR = [["qubit", "ge", "hpi", 0], ["qubit", "ge", "parity_M1", 0], ["qubit", "ge", "hpi", 180]]


class SingleRBrun(MMProgramV2):
    def _initialize(self, cfg):
        e = cfg.expt
        self.MM_base_initialize()
        self.vz = 0.0
        self.pre_table = self.get_prepulse_creator(e.pre_sweep_pulse).pulse.tolist() if e.prepulse else None
        self.post_table = self.get_prepulse_creator(e.post_sweep_pulse).pulse.tolist() if e.postpulse else None

    def play_ge_pulse(self, phase=0, times=1):
        """v1: `times` hpi_qubit_ge at phase + vz, back to back, then a sync."""
        qch = self._ch(self.qubit_chs)
        name = self._qubit_pulse_copy("hpi_qubit_ge", phase + self.vz)
        for _ in range(times):
            self.pulse(ch=qch, name=name, t="auto")
        self.delay_auto()

    def _body(self, cfg):
        e, q = cfg.expt, self.qubits[0]
        self.vz = 0.0
        for idx, ii in enumerate(e.running_list):
            if idx > 0 and self.pre_table is not None:
                self.custom_pulse_with_preloaded_wfm(cfg, self.pre_table, prefix=f"rb_pre{idx}_")
                self.vz += float(e.f0g1_offset)
            if ii in GE_GATES:
                self.play_ge_pulse(*GE_GATES[ii])
            if self.post_table is not None:
                self.custom_pulse_with_preloaded_wfm(cfg, self.post_table, prefix=f"rb_post{idx}_")
        self.custom_pulse(cfg, self.get_prepulse_creator(PARITY_STR).pulse.tolist(), prefix="rb_parity")
        self.delay_auto(0.05)
        self._readout(q)
        self.wait_auto()
        self.delay_auto(float(cfg.device.readout.relax_delay[q]))


class SingleRB(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        e.prepulse, e.postpulse = e.get("prepulse", False), e.get("postpulse", False)
        if e.rb_active_reset:
            raise NotImplementedError("rb_active_reset: v1 acquired 4 reads per shot but its program plays no "
                                      "active reset (one read)")
        sscfg = self.cfg                                        # v1: the same object, mutated
        sscfg.expt.reps = sscfg.expt.singleshot_reps
        ro_per_round = 4 if sscfg.expt.active_reset else 1
        sscfg.expt.qubit, sscfg.expt.rounds = 0, 1
        data = histogram_ge(self, sscfg, progress)
        histogram_fit(self, data, ro_per_round, e.threshold)
        data["Idata"], data["Qdata"] = [], []
        e.reps = e.rb_reps
        for _ in tqdm(range(int(e.variations)), disable=not progress):
            e.running_list = generate_sequence(e.rb_depth, iRB_gate_no=e.IRB_gate_no)
            prog = SingleRBrun(soccfg=self.soccfg, cfg=self.cfg)
            self.prog = prog
            prog.acquire_iq(self.im[self.cfg.aliases.soc])
            ii, qq = rb_shots(prog, 1)
            data["Idata"].append(ii)
            data["Qdata"].append(qq)
        self.data = data
        return data
