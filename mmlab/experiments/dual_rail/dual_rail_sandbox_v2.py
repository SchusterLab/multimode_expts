"""Multi-pair dual-rail sandbox on tProc v2. v1: experiments/dual_rail/dual_rail_sandbox_v2.py (analyze, display,
save_data, _get_shot_indices, _bin_pair_shots inherited). DualRailFidelityChecks runs this program.

Per shot, as v1: phase reset, [active reset], state prep of each pair (prep_dual_rail_logical_state), [state-prep
post-selection readout, optionally after a parity pulse], the pulse_sequence in order ('wait' t us; 'joint_parity' i:
swap S_swap_i -> M, joint parity on M-S_parity_i + readout + conditional ge pi, swap back (MM_base.dual_rail_joint_parity);
a gate on pair i: swap in, storage pi or pi/2 at the gate phase + phase-tracking offset, swap out), then
measure_dual_rail of each measured pair (reset_before only before the first, reset_after only after the last,
final_sync on the last). Phase tracking (AC-Stark rates, JP phase matrix) is v1's code (MM_base static methods).
data as v1: i0/q0 (1, reps * read_num) shot by shot, reads within a shot, last round; avgi/avgq the first read.

Deviations from v1, and v1 behaviour kept although it looks wrong
* The joint parity pulse, its readout and the slow-pi readout (measure_parity=False) are mmlab/base.py's ports
  (play_joint_parity_pulse, joint_parity_active_reset, slow_ge_pulse_active_reset); their docstrings list what is kept
  from v1 (the JP readout starts with the second pi/2) and the feedback timing (docs/labdev/port.md).
* Kept from v1: avgi/avgq are the FIRST read of the shot (an active-reset lane when active reset is on).
* The number of triggers of the compiled program must equal v1's _calculate_read_num, else acquire raises (v1 trusted
  it). Waits are in us on the v2 tProc clock (v1 rounded them to 2.325 ns cycles).
"""
from __future__ import annotations

from experiments.dual_rail.dual_rail_sandbox_v2 import DualRailSandboxV2Experiment as _V1Experiment
from experiments.dual_rail.dual_rail_sandbox_v2 import DualRailSandboxV2Program as _V1Program
from experiments.MM_base import MM_base
from mmlab import hw as HW
from mmlab.base import MMProgramV2
from mmlab.experiments._lanes import check_reads, flat_shots

INIT_SYNC_US = 200 / HW.V1_TPROC_MHZ


class DualRailSandboxV2Program(MMProgramV2):
    _pre_selection_filtering = True
    _calculate_read_num = _V1Program._calculate_read_num            # pure: counts lanes from cfg
    _get_swap_pulse = _V1Program._get_swap_pulse                    # pure: compiles a table

    def _initialize(self, cfg):
        self.MM_base_initialize()
        e = cfg.expt
        man = e.manipulate
        storage_swap, storage_parity = e.storage_swap, e.storage_parity
        self.n_pairs = len(storage_swap)
        assert len(storage_parity) == self.n_pairs, \
            f"storage_swap ({len(storage_swap)}) and storage_parity ({len(storage_parity)}) must have same length"
        states = e.get("state_start", ["0"] * self.n_pairs)
        if isinstance(states, str):
            states = [states]
        assert len(states) == self.n_pairs, f"state_start ({len(states)}) must match number of pairs ({self.n_pairs})"
        self.stor_names_swap = [f"M{man}-S{s}" for s in storage_swap]
        self.stor_names_parity = [f"M{man}-S{s}" for s in storage_parity]

        ds = cfg.device.storage._ds_storage
        self.pair_names = [ds.pair_name(s, p) for s, p in zip(storage_swap, storage_parity)]
        self.phase_tracking = e.get("phase_tracking", True)
        if self.phase_tracking:
            self.ac_stark_rates = MM_base.load_dr_ac_stark_rates(ds, self.pair_names,
                                                                  cfg_override=e.get("ac_stark_rates"))
            self.jp_phase_matrix = MM_base.load_dr_jp_phase_matrix(ds, self.pair_names,
                                                                   cfg_override=e.get("jp_phase_matrix"))
            self.phase_corrections = MM_base.compute_dr_phase_corrections(
                e.get("pulse_sequence", []), self.n_pairs, self.pair_names, self.ac_stark_rates, self.jp_phase_matrix)

        self.state_prep_pulses = []
        for i in range(self.n_pairs):
            seq = self.prep_dual_rail_logical_state(states[i], self.stor_names_swap[i], self.stor_names_parity[i])
            self.state_prep_pulses.append(self.get_prepulse_creator(seq).pulse.tolist() if seq is not None else None)

        self._swap_pulse_cache = {}
        self.compiled_ops = []
        for seq_idx, (op, arg) in enumerate(e.get("pulse_sequence", [])):
            if op == "wait":
                self.compiled_ops.append({"type": "wait", "us": float(arg)})
            elif op == "joint_parity":
                i = int(arg)
                assert 0 <= i < self.n_pairs, f"joint_parity pair_idx {i} out of range [0, {self.n_pairs})"
                self.compiled_ops.append({"type": "joint_parity", "pair_idx": i, "swap_pulse": self._get_swap_pulse(i),
                                          "stor_pair_name": f"M{man}-S{storage_parity[i]}"})
            elif op in MM_base.DUAL_RAIL_GATE_MAP:
                i = int(arg)
                assert 0 <= i < self.n_pairs, f"Gate {op} pair_idx {i} out of range [0, {self.n_pairs})"
                offset = self.phase_corrections[seq_idx].get(i, 0) if self.phase_tracking else 0
                gate = self.dual_rail_gate_sequence(op, self.stor_names_swap[i], self.stor_names_parity[i],
                                                    phase_offset=offset)
                self.compiled_ops.append({"type": "gate", "pair_idx": i, "gate_name": op, "phase_offset": offset,
                                          "gate_pulse": self.get_prepulse_creator(gate).pulse.tolist()})
            else:
                raise ValueError(f"Unknown sequence operation '{op}'. "
                                 f"Use: 'wait', 'joint_parity', or one of {list(MM_base.DUAL_RAIL_GATE_MAP.keys())}")
        self.delay_auto(INIT_SYNC_US)

    def _body(self, cfg):
        e = cfg.expt
        self.reset_and_sync()
        if e.get("active_reset", False):
            self.active_reset(**MM_base.get_active_reset_params(cfg))
        for i, pulse in enumerate(self.state_prep_pulses):
            if pulse is not None:
                self.custom_pulse(cfg, pulse, prefix=f"sprep_p{i}_")
        if e.get("state_prep_postselect", False):
            self.post_selection_measure(parity=e.get("state_prep_ps_parity", False), man_idx=e.manipulate,
                                        parity_fast=e.get("parity_fast", False), prefix="state_prep_ps")
        jp = 0
        for op_idx, op in enumerate(self.compiled_ops):
            if op["type"] == "wait":
                self.delay_auto(op["us"])                    # v1 sync_all(us2cycles(t)) (tProc clock)
            elif op["type"] == "joint_parity":
                self.dual_rail_joint_parity(cfg=cfg, swap_pulse=op["swap_pulse"], stor_pair_name=op["stor_pair_name"],
                                            parity_fast=e.get("parity_fast", False), op_idx=jp)
                jp += 1
            else:
                self.custom_pulse(cfg, op["gate_pulse"], prefix=f"gate{op_idx}_")
        pairs = e.get("measure_pairs", list(range(self.n_pairs)))
        for m, i in enumerate(pairs):
            last = m == len(pairs) - 1
            self.measure_dual_rail(storage_idx=(e.storage_swap[i], e.storage_parity[i]),
                                   measure_parity=e.get("measure_parity", True),
                                   reset_before=(e.get("reset_before_dual_rail", False) and m == 0),
                                   reset_after=(e.get("reset_after_dual_rail", False) and last),
                                   man_idx=e.manipulate, final_sync=last)

    def collect_shots(self):
        """v1: (i0, q0, read_num), i0/q0 (1, reps * read_num) shot by shot, reads within a shot."""
        i, q = flat_shots(self)
        return i.reshape(1, -1), q.reshape(1, -1), self._calculate_read_num()


def run_sandbox_v2(expt, cfg, progress=False):
    """Build, check and acquire one DualRailSandboxV2Program -> (prog, avgi, avgq, i0, q0, read_num)."""
    prog = DualRailSandboxV2Program(soccfg=expt.soccfg, cfg=cfg)
    read_num = prog._calculate_read_num()
    check_reads(prog, read_num)
    avgi, avgq = prog.acquire_iq(expt.im[cfg.aliases.soc], progress=progress)
    i0, q0, _ = prog.collect_shots()
    expt.prog = prog
    return prog, avgi, avgq, i0, q0, read_num


class DualRailSandboxV2Experiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        cfg = self.cfg
        e = cfg.expt
        n_pairs = len(e.storage_swap)
        if "parity_fast" not in e:
            e.parity_fast = False
        if "pulse_sequence" not in e:
            e.pulse_sequence = []
        if "measure_pairs" not in e:
            e.measure_pairs = list(range(n_pairs))
        if "state_start" not in e:
            e.state_start = ["0"] * n_pairs
        states = e.state_start
        if isinstance(states, str):
            states = [states]
            e.state_start = states
        print(f"Dual Rail Sandbox V2: {n_pairs} pairs, states={states}, sequence={len(e.pulse_sequence)} ops, "
              f"measuring pairs {e.measure_pairs}")
        prog, avgi, avgq, i0, q0, read_num = run_sandbox_v2(self, cfg, progress)
        if prog.phase_tracking:
            print(f"Phase tracking ON: AC Stark rates={prog.ac_stark_rates} MHz")
            for op in prog.compiled_ops:
                if op["type"] == "gate":
                    print(f"  Gate {op['gate_name']} on pair {op['pair_idx']}: "
                          f"phase_offset={op.get('phase_offset', 0):.2f} deg")
        self.data = {"n_pairs": n_pairs, "storage_swap": list(e.storage_swap), "storage_parity": list(e.storage_parity),
                     "state_start": states, "pulse_sequence": e.pulse_sequence, "measure_pairs": e.measure_pairs,
                     "threshold": cfg.device.readout.threshold[0], "i0": i0, "q0": q0,
                     "avgi": avgi[0][0], "avgq": avgq[0][0], "read_num": read_num}
        return self.data
