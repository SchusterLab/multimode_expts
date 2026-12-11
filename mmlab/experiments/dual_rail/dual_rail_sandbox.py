"""Single-pair dual-rail sandbox on tProc v2. v1: experiments/dual_rail/dual_rail_sandbox.py (analyze, display,
save_data, _get_shot_indices, _bin_dual_rail_shots inherited).

Functionally superseded by dual_rail_sandbox_v2 (its (wait, joint parity) x repeat_count loop is a pulse_sequence
there, and v2 has more states, gates and pairs), but measurement_notebooks/QEC/Dual_Rail.ipynb still runs it, so it is
ported too.

Per shot, as v1: phase reset, [active reset], state prep (prep_dual_rail_state '00' / '10' / '01' / '11'), [state-prep
post-selection readout], repeat_count x ([wait_time], [parity_flag: swap S_swap -> M, joint parity + readout +
conditional ge pi, swap back]), measure_dual_rail (final_sync). One program per (state, repeat, wait), as v1; data keys
as v1 (i0_<state>_r<repeat>_w<wait> (1, reps * read_num), shot by shot, last round; avgi_... the first read).

Deviations from v1, and v1 behaviour kept although it looks wrong: as dual_rail_sandbox_v2 (joint parity and slow-pi
readouts from mmlab/base.py; avgi is the first read, kept; read count checked against the compiled program).
"""
from __future__ import annotations

from experiments.dual_rail.dual_rail_sandbox import DualRailSandboxExperiment as _V1Experiment
from experiments.dual_rail.dual_rail_sandbox import DualRailSandboxProgram as _V1Program
from experiments.MM_base import MM_base
from mmlab import hw as HW
from mmlab.base import MMProgramV2
from mmlab.experiments._lanes import check_reads, flat_shots

INIT_SYNC_US = 200 / HW.V1_TPROC_MHZ


class DualRailSandboxProgram(MMProgramV2):
    _pre_selection_filtering = True
    _calculate_read_num = _V1Program._calculate_read_num

    def _initialize(self, cfg):
        self.MM_base_initialize()
        e = cfg.expt
        man = e.manipulate
        self.stor_name_swap = f"M{man}-S{e.storage_swap}"
        self.stor_name_parity = f"M{man}-S{e.storage_parity}"
        self.stor_pair_name = f"M{man}-S{e.storage_parity}"
        self.swap_pulse = self.get_prepulse_creator([["storage", self.stor_name_swap, "pi", 0]]).pulse.tolist()
        self.state_start = e.get("state_start", "00")
        seq = self.prep_dual_rail_state(self.state_start, self.stor_name_swap, self.stor_name_parity)
        self.state_prep_pulse = self.get_prepulse_creator(seq).pulse.tolist() if seq is not None else None
        self.delay_auto(INIT_SYNC_US)

    def _body(self, cfg):
        e = cfg.expt
        self.reset_and_sync()
        if e.get("active_reset", False):
            self.active_reset(**MM_base.get_active_reset_params(cfg))
        if self.state_prep_pulse is not None:
            self.custom_pulse(cfg, self.state_prep_pulse, prefix="state_prep_")
        if e.get("state_prep_postselect", False):
            self.post_selection_measure(parity=e.get("state_prep_ps_parity", False), man_idx=e.manipulate,
                                        parity_fast=e.get("parity_fast", False), prefix="state_prep_ps")
        wait = e.get("wait_time", 0) or 0
        for k in range(int(e.get("repeat_count", 1))):
            if wait > 0:
                self.delay_auto(float(wait))                     # v1 sync_all(us2cycles(t)) (tProc clock)
            if e.get("parity_flag", False):
                self.custom_pulse(cfg, self.swap_pulse, prefix=f"jp_swap_in_{k}_")
                self.joint_parity_active_reset(stor_pair_name=self.stor_pair_name, name=f"jp_rep{k}",
                                               register_label=f"jp_label_{k}", second_phase=0,
                                               fast=e.get("parity_fast", False))
                self.custom_pulse(cfg, self.swap_pulse, prefix=f"jp_swap_out_{k}_")
        self.measure_dual_rail(storage_idx=(e.storage_swap, e.storage_parity),
                               measure_parity=e.get("measure_parity", True),
                               reset_before=e.get("reset_before_dual_rail", False),
                               reset_after=e.get("reset_after_dual_rail", False),
                               man_idx=e.manipulate, final_sync=True)

    def collect_shots(self):
        i, q = flat_shots(self)
        return i.reshape(1, -1), q.reshape(1, -1), self._calculate_read_num()


class DualRailSandboxExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        e = self.cfg.expt
        for k, v in (("parity_flag", False), ("parity_fast", False), ("wait_time", 0), ("repeat_count", 1)):
            if k not in e:
                e[k] = v
        states = e.get("state_start", "00")
        states = [states] if isinstance(states, str) else states
        repeats = e.get("repeat_count", 1)
        repeats = [int(repeats)] if isinstance(repeats, (int, float)) else list(repeats)
        waits = e.get("wait_time", 0)
        waits = [waits] if isinstance(waits, (int, float)) else list(waits)
        data = {"states": states, "repeat_counts": repeats, "wait_times": waits,
                "parity_flag": e.get("parity_flag", False), "threshold": self.cfg.device.readout.threshold[0]}
        total, n = len(states) * len(repeats) * len(waits), 0
        for state in states:
            for repeat in repeats:
                for wait in waits:
                    n += 1
                    print(f"\n=== [{n}/{total}] state='{state}', repeat={repeat}, wait={wait} ===")
                    e.state_start, e.repeat_count, e.wait_time = state, repeat, wait
                    prog = DualRailSandboxProgram(soccfg=self.soccfg, cfg=self.cfg)
                    read_num = prog._calculate_read_num()
                    check_reads(prog, read_num)
                    avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc], progress=progress)
                    i0, q0, _ = prog.collect_shots()
                    key = f"{state}_r{repeat}_w{wait}"
                    data[f"i0_{key}"], data[f"q0_{key}"] = i0, q0
                    data[f"avgi_{key}"], data[f"avgq_{key}"] = avgi[0][0], avgq[0][0]
                    data[f"read_num_{key}"] = read_num
                    self.prog = prog
        self.data = data
        return data
