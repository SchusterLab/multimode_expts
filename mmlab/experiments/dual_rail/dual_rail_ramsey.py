"""Dual-rail Ramsey (and echo, with distributed joint-parity checks) on tProc v2. v1:
experiments/dual_rail/dual_rail_ramsey.py (analyze, display, fits, save_data, shot index and binning helpers inherited).

Per shot, as v1: phase reset, [active reset], state prep (prep_dual_rail_logical_state, default '+'), [state-prep
post-selection readout], [state prep of the spectator JP pair], then
  echoes == 1 and n_checks > 0: (wait, JP) x n/2, wait, echo, 10 ns, (wait, JP) x n/2, wait;
  n_checks > 0:                 (wait, JP) x n, wait;
  otherwise:                    wait, [echo, 10 ns, wait] x echoes;
then the second pi/2 as a gate decomposition (swap S_swap -> M, storage pi/2 on M-S_parity at the Ramsey phase,
swap back) and measure_dual_rail (final_sync). JP = swap S_swap -> M, joint parity + readout + conditional ge pi, swap
back (on the spectator pair when jp_storage_swap / jp_storage_parity name another pair). Every wait is
(start + step * k) / (n_checks + 1 + echoes): one hardware loop "wait" (expts points). The middle pi/2's phase is
initial_ramsey_phase + n_checks * jp_phase_per_check (0 with an echo) + sign(f) * 360 |f| step * k, with
f = ramsey_freq (+ the pair's AC-Stark rate when phase_tracking and no echo): a QickSweep1D on the same loop.
Phase tracking (AC-Stark rate, JP phase matrix) is v1's code (MM_base static methods). One program per state, as v1;
i0_<state> (expts, reps * read_num), avgi_<state> (read_num, expts), as v1; last round.

Deviations from v1, and v1 behaviour kept although it looks wrong
* The wait step is snapped to the v2 tProc cycle (2.504 ns; v1 2.325 ns); xpts stay the nominal start + step * k, as
  v1. A step under half a cycle raises (v1 only warned, warn_step_subcycle, and played a frozen wait).
* The Ramsey phase is a declared sweep (v1 accumulated a phase register in update()); v1 rounded the per-point step
  to its register, v2 rounds each point. Same phases otherwise (mod 360).
* Joint parity and slow-pi readouts are mmlab/base.py's (see their docstrings: the JP readout starts with the second
  pi/2, as v1). jp_overhead / echo_overhead are v1's estimates (MM_base.get_total_time, get_jp_measurement_duration).
* Kept from v1: the shots are the last round only; v1's reshape worked for rounds = 1 only, and so does this one.
* v1's update() also waited 2 x 10 ns between points (outside the shot); not reproduced.
* The number of triggers of the compiled program must equal v1's _calculate_read_num, else acquire raises.
No v1 length-clock bug: the middle pi/2's length and ramp were converted with the flux generator's clock, the waits
with the tProc clock (us2cycles without gen_ch) and slept on it.
"""
from __future__ import annotations

import numpy as np
from qick.asm_v2 import QickSweep1D

from experiments.dual_rail.dual_rail_ramsey import DualRailRamseyExperiment as _V1Experiment
from experiments.dual_rail.dual_rail_ramsey import DualRailRamseyProgram as _V1Program
from experiments.MM_base import MM_base
from mmlab import hw as HW
from mmlab.base import MMProgramV2
from mmlab.experiments._lanes import check_reads
from mmlab.experiments.dual_rail.dual_rail_t1 import v1_sweep_shots
from mmlab.experiments.single_qubit._sweeps import wait_sweep

INIT_SYNC_US = 200 / HW.V1_TPROC_MHZ


class DualRailRamseyProgram(MMProgramV2):
    _pre_selection_filtering = True

    def _calculate_read_num(self):
        return _V1Program._calculate_read_num(self)

    def _initialize(self, cfg):
        self.MM_base_initialize()
        e = cfg.expt
        man, s_swap, s_parity = e.manipulate, e.storage_swap, e.storage_parity
        self.stor_name_swap = f"M{man}-S{s_swap}"
        self.stor_name_parity = f"M{man}-S{s_parity}"
        self.stor_pair_name = f"M{man}-S{s_parity}"
        ds = cfg.device.storage._ds_storage

        jp_s_swap, jp_s_parity = e.get("jp_storage_swap"), e.get("jp_storage_parity")
        if jp_s_swap is not None and jp_s_parity is not None and (jp_s_swap != s_swap or jp_s_parity != s_parity):
            self.jp_on_other_pair = True
            jp_name_swap, jp_name_parity = f"M{man}-S{jp_s_swap}", f"M{man}-S{jp_s_parity}"
            self.jp_stor_pair_name = jp_name_parity
            self.jp_pair_name = ds.pair_name(jp_s_swap, jp_s_parity)
            self.jp_swap_pulse = self.get_prepulse_creator([["storage", jp_name_swap, "pi", 0]]).pulse.tolist()
            jp_state = e.get("jp_state_start")
            seq = self.prep_dual_rail_logical_state(jp_state, jp_name_swap, jp_name_parity) if jp_state is not None \
                else None
            self.jp_state_prep_pulse = self.get_prepulse_creator(seq).pulse.tolist() if seq is not None else None
        else:
            self.jp_on_other_pair = False
            self.jp_stor_pair_name = self.stor_pair_name
            self.jp_swap_pulse = None
            self.jp_pair_name = None
            self.jp_state_prep_pulse = None

        self.n_active_checks = int(e.get("n_active_checks", 0))
        self.num_echoes = e.get("echoes", 0)
        self.n_checks_before = self.n_checks_after = 0
        if self.num_echoes == 1 and self.n_active_checks > 0:
            assert self.n_active_checks % 2 == 0, "n_checks must be even when echo=1"
            self.n_checks_before = self.n_checks_after = self.n_active_checks // 2

        self.pair_name = ds.pair_name(s_swap, s_parity)
        self.phase_tracking = e.get("phase_tracking", True)
        self.ac_stark_rate = 0.0
        if self.phase_tracking:
            self.ac_stark_rate = MM_base.load_dr_ac_stark_rates(
                ds, [self.pair_name], cfg_override=([e.ac_stark_rate] if "ac_stark_rate" in e else None))[0]
        self.jp_phase_per_check = 0.0
        jp_source = self.jp_pair_name if self.jp_on_other_pair else self.pair_name
        if self.n_active_checks > 0 and self.phase_tracking:
            m = MM_base.load_dr_jp_phase_matrix(ds, list(dict.fromkeys([self.pair_name, jp_source])),
                                                cfg_override=e.get("jp_phase_matrix"))
            self.jp_phase_per_check = m.get(self.pair_name, {}).get(jp_source, 0.0)

        self.state_start = e.get("state_start", "+")
        seq = self.prep_dual_rail_logical_state(self.state_start, self.stor_name_swap, self.stor_name_parity)
        self.state_prep_pulse = self.get_prepulse_creator(seq).pulse.tolist() if seq is not None else None
        self.swap_pulse = self.get_prepulse_creator([["storage", self.stor_name_swap, "pi", 0]]).pulse.tolist()
        if self.jp_swap_pulse is None:
            self.jp_swap_pulse = self.swap_pulse

        # middle pi/2 on S_parity: flat_top on the flux line of its frequency, 6-sigma ramps of device.storage.ramp_sigma
        self.hpi_freq = ds.get_freq(self.stor_name_parity)
        self.hpi_gain = ds.get_gain(self.stor_name_parity)
        hpi_length_us = float(ds.get_h_pi(self.stor_name_parity))
        dacs = cfg.hw.soc.dacs
        self.hpi_flux_ch = self._ch(dacs.flux_low.ch[0] if self.hpi_freq < 1800 else dacs.flux_high.ch[0])
        env = self._gauss_env(self.hpi_flux_ch, float(cfg.device.storage.ramp_sigma), 6)

        if self.num_echoes > 0:
            echo = self.dual_rail_gate_sequence(e.get("echo_gate", "Y"), self.stor_name_swap, self.stor_name_parity)
            self.echo_pulse = self.get_prepulse_creator(echo).pulse.tolist()

        self.n_wait_segments = self.n_active_checks + 1 + self.num_echoes
        n = int(e.expts)
        self.add_loop("wait", n)
        self.wait = wait_sweep(self, "wait", float(e.start) / self.n_wait_segments,
                               float(e.step) / self.n_wait_segments, n)

        jp_corr = 0.0
        if self.n_active_checks > 0:
            jp_corr = 0.0 if self.num_echoes == 1 else self.n_active_checks * self.jp_phase_per_check
        self.jp_phase_corr = jp_corr
        self.effective_ramsey_freq = e.ramsey_freq
        if self.phase_tracking and self.num_echoes == 0:
            self.effective_ramsey_freq += self.ac_stark_rate
        self.ramsey_freq_sign = 1 if self.effective_ramsey_freq >= 0 else -1
        dphi = self.ramsey_freq_sign * 360 * abs(self.effective_ramsey_freq) * float(e.step)
        p0 = float(e.get("initial_ramsey_phase", 0)) + jp_corr
        self.add_pulse(ch=self.hpi_flux_ch, name="dr_ramsey_hpi", style="flat_top", envelope=env, freq=self.hpi_freq,
                       phase=QickSweep1D("wait", p0, p0 + dphi * (n - 1)), gain=self.g(self.hpi_gain, self.hpi_flux_ch),
                       length=hpi_length_us)
        self.delay_auto(INIT_SYNC_US)

    def _wait(self):
        self.delay_auto()                                   # v1 sync_all(); sync(r_wait); sync_all()
        self.delay(self.wait)
        self.delay_auto()

    def _jp(self, cfg, k):
        self.custom_pulse(cfg, self.jp_swap_pulse, prefix=f"swap_in_{k}_")
        self.joint_parity_active_reset(stor_pair_name=self.jp_stor_pair_name, name=f"jp_{k}",
                                       register_label=f"jp_label_{k}", second_phase=0,
                                       fast=cfg.expt.get("parity_fast", False))
        self.custom_pulse(cfg, self.jp_swap_pulse, prefix=f"swap_out_{k}_")

    def _echo(self, cfg):
        self.custom_pulse(cfg, self.echo_pulse, prefix="echo_")
        self.delay_auto(0.01)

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
        if self.jp_state_prep_pulse is not None:
            self.custom_pulse(cfg, self.jp_state_prep_pulse, prefix="jp_state_prep_")

        if self.num_echoes == 1 and self.n_active_checks > 0:
            for k in range(self.n_checks_before):
                self._wait()
                self._jp(cfg, k)
            self._wait()
            self._echo(cfg)
            for k in range(self.n_checks_after):
                self._wait()
                self._jp(cfg, self.n_checks_before + k)
            self._wait()
        elif self.n_active_checks > 0:
            for k in range(self.n_active_checks):
                self._wait()
                self._jp(cfg, k)
            self._wait()
        else:
            self._wait()
            for _ in range(self.num_echoes):
                self._echo(cfg)
                self._wait()

        self.custom_pulse(cfg, self.swap_pulse, prefix="gate_swap_in_")
        self.delay_auto(0.01)                               # v1: sync_all(10 ns) after set_pulse_registers
        self.delay_auto(0.01)                               # v1: sync_all(10 ns) after the phase math
        self.pulse(ch=self.hpi_flux_ch, name="dr_ramsey_hpi", t=0)
        self.delay_auto(0.01)
        self.custom_pulse(cfg, self.swap_pulse, prefix="gate_swap_out_")
        self.measure_dual_rail(storage_idx=(e.storage_swap, e.storage_parity),
                               measure_parity=e.get("measure_parity", True),
                               reset_before=e.get("reset_before_dual_rail", False),
                               reset_after=e.get("reset_after_dual_rail", False),
                               man_idx=e.manipulate, final_sync=True)

    def collect_shots(self):
        return v1_sweep_shots(self, self._calculate_read_num())


class DualRailRamseyExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        e = self.cfg.expt
        states = e.get("state_start", "+")
        states = [states] if isinstance(states, str) else states
        n_checks = int(e.get("n_checks", 0))
        start, step, expts = e.start, e.step, e.expts
        times = np.array([start + i * step for i in range(expts)])
        jp_s_swap, jp_s_parity = e.get("jp_storage_swap"), e.get("jp_storage_parity")
        jp_other = (jp_s_swap is not None and jp_s_parity is not None
                    and (jp_s_swap != e.storage_swap or jp_s_parity != e.storage_parity))
        data = {"states": states, "threshold": self.cfg.device.readout.threshold[0], "xpts": times,
                "n_checks": n_checks, "reps": e.reps, "rounds": e.get("rounds", 1), "step": step,
                "jp_on_other_pair": jp_other}
        if jp_other:
            data["jp_pair_str"] = f"S{jp_s_swap}-S{jp_s_parity}"
        num_echoes = int(e.get("echoes", 0))
        if n_checks > 0:
            if num_echoes == 1:
                assert n_checks % 2 == 0, "n_checks must be even for echo=1"
            e.n_active_checks = n_checks
        try:
            for state in states:
                print(f"\n=== Dual Rail Ramsey: state='{state}' ===")
                e.state_start = state
                prog = DualRailRamseyProgram(soccfg=self.soccfg, cfg=self.cfg)
                read_num = prog._calculate_read_num()
                check_reads(prog, read_num)
                avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc], progress=progress)
                i0, q0, _ = prog.collect_shots()
                data[f"i0_{state}"], data[f"q0_{state}"] = i0, q0
                data[f"avgi_{state}"], data[f"avgq_{state}"] = np.array(avgi[0]), np.array(avgq[0])
                data[f"read_num_{state}"] = read_num
                data[f"ac_stark_rate_{state}"] = prog.ac_stark_rate
                data[f"effective_ramsey_freq_{state}"] = prog.effective_ramsey_freq
                if n_checks > 0 and "jp_overhead" not in data:
                    swap = prog.get_total_time(np.array(prog.jp_swap_pulse, dtype=object))
                    jp = prog.get_jp_measurement_duration(prog.jp_stor_pair_name, fast=e.get("parity_fast", False))
                    data["jp_overhead"] = 2 * swap + jp
                if num_echoes > 0 and "echo_overhead" not in data:
                    data["echo_overhead"] = num_echoes * prog.get_total_time(np.array(prog.echo_pulse, dtype=object))
                self.prog = prog
        finally:
            if n_checks > 0:
                e.pop("n_active_checks", None)
        self.data = data
        return data
