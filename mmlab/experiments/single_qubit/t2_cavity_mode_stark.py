"""Cavity mode Ramsey / echo with a Stark drive on the manipulate line, on tProc v2. v1:
experiments/single_qubit/t2_cavity_mode_stark.py (analyze, display, save_data inherited).

Ported: CavityModeStarkProgram, CavityModeStarkExperiment (modes 'storage', 'manipulate', 'coupler'; echoes). Also
home of the timestamp macros and table helpers used by t2_cavity_mode_stark_always_on and
pulse_probe_f0g1_spectroscopy_stark.

As v1, one program per wait point (a Python loop in acquire()); ramsey_phase = (360 * ramsey_freq * wait) mod 360.
Sequence as v1: reset_and_sync, [active reset], [custom prepulse], [auto preparation unless use_auto_prep=False], the
first Ramsey half (the mode's pi table, or coupler_pulse), 10 ns, the Stark drive, [echo table, Stark drive] x echoes,
the second Ramsey half (the same table with every row's phase = ramsey_phase), 10 ns, [custom postpulse, else the
auto teardown], [parity table unless parity_meas=False], measure_wrapper. Each Stark drive fills one wait segment
wait_time / (1 + echoes): a Gaussian rise of rise_time, a const plateau of (segment - 2 rise_time), a Gaussian fall
of rise_time, on the manipulate line at drive_freq.

The Stark drive is v1's long pulse through MMProgramV2.register_long_pulse / play_long_pulse (same register values
as v1's MM_base helpers): the rise and
fall are the two halves of a 4-sigma Gaussian (sigma = rise_time / 2, whole generator cycles, qick's gauss helper) at
gain `drive_gain`, the plateau is back-to-back const pulses of at most 65000 generator cycles at gain drive_gain // 2
(v1's flat_top scaling), all played back to back on the manipulate line.

Deviations: the ramp envelopes come from qick 0.2.450's gauss helper (v1: qick 0.2.291's, see docs/labdev/port.md).
v1 printed the auto prep string: not printed. One program per point, as v1; idata/qdata per point are the flat
(reps * reads) shots of that point, as v1's collect_shots.
"""
from __future__ import annotations

import numpy as np
from qick.asm_v2 import Macro
from tqdm import tqdm

from experiments.MM_base import MM_base
from experiments.single_qubit.t2_cavity_mode_stark import CavityModeStarkExperiment as _V1Experiment
from mmlab.base import MMProgramV2
from mmlab.hw import V1_TPROC_MHZ
from mmlab.experiments.single_qubit._sweeps import v1_sync_us


class _ParkTimestamp(Macro):
    """At compile time (preprocess, in program order): remember gen `ch`'s end-of-pulse timestamp in `store` and set
    it to 0, so delay_auto() does not wait for that line (v1: get_timestamp / set_timestamp(0))."""

    def preprocess(self, prog):
        self.store["ts"] = prog.get_timestamp(gen_ch=self.ch)
        prog.set_timestamp(0, gen_ch=self.ch)

    def expand(self, prog):
        return []


class _RestoreTimestamp(Macro):
    """Put back the timestamp _ParkTimestamp saved (v1: set_timestamp(ts_end_of_const)). As v1, the saved value is
    relative to the reference time when it was parked, not to the current one."""

    def preprocess(self, prog):
        prog.set_timestamp(self.store["ts"], gen_ch=self.ch)

    def expand(self, prog):
        return []


def estimate_pulse_total_us(pulse_data):
    """v1 _estimate_pulse_total_us: the sum of the length row of a pulse table (0 on any error)."""
    if pulse_data is None:
        return 0.0
    try:
        return float(np.sum(np.asarray(pulse_data[2], dtype=float)))
    except Exception:
        return 0.0


# ---- the Ramsey tables shared by the two Stark Ramsey programs -------------------------------------------------------
def build_ramsey_tables(prog: MMProgramV2, cfg):
    """v1 initialize(): auto prep / post tables, the echo table, the two Ramsey halves (second at ramsey_phase)."""
    e = cfg.expt
    mode = prog.mode = e.mode
    prog.num_echoes = int(e.get("echoes", 0))
    full_prep = None
    if mode == "storage":
        full_prep = prog.prep_storage_cardinal("+", e.storage_mode_idx)
        prog.auto_prep_str, ramsey_str = full_prep[:-1], [full_prep[-1]]
        prog.auto_post_str = prog.auto_prep_str[::-1]
        prog.creator = prog.get_prepulse_creator(ramsey_str)
    elif mode == "manipulate":
        full_prep = prog.prep_man_fock_state(man_no=e.get("man_mode_idx", 1), state="+", broadband=True)
        prog.auto_prep_str, ramsey_str = full_prep[:-1], [full_prep[-1]]
        prog.auto_post_str = prog.auto_prep_str[::-1]
        prog.creator = prog.get_prepulse_creator(ramsey_str)
    elif mode == "coupler":
        prog.auto_prep_str, prog.auto_post_str, prog.creator = [], [], None
    else:
        raise ValueError(f"Unknown mode '{mode}'. Use 'storage', 'manipulate', or 'coupler'.")
    prog.auto_prep_pulse = (prog.get_prepulse_creator(prog.auto_prep_str).pulse.tolist()
                            if prog.auto_prep_str else None)
    prog.auto_post_pulse = (prog.get_prepulse_creator(prog.auto_post_str).pulse.tolist()
                            if prog.auto_post_str else None)
    prog.echo_pulse = None
    if prog.num_echoes > 0:
        if mode == "coupler":
            raise ValueError(f"Echoes not supported for mode '{mode}'")
        prog.echo_pulse = prog.get_prepulse_creator(full_prep[::-1] + full_prep).pulse.tolist()
    if mode in ("storage", "manipulate"):
        first = [list(row) for row in prog.creator.pulse]
    else:
        first = [list(x) if isinstance(x, (list, tuple, np.ndarray)) else [x] for x in e.coupler_pulse]
    second = [list(row) for row in first]
    second[3] = [e.ramsey_phase for _ in second[3]]
    prog.first_half_pulse, prog.second_half_pulse = first, second
    prog.use_custom_prep = e.get("prepulse", False)
    prog.use_custom_post = e.get("postpulse", False)
    prog.parity_meas_pulse = prog.get_parity_str(e.get("man_mode_no", 1), return_pulse=True, second_phase=180,
                                                 fast=False)
    return full_prep


def play_custom(prog: MMProgramV2, cfg, key, prefix, default_gate_based=True):
    e = cfg.expt
    if e.get("gate_based", default_gate_based):
        prog.custom_pulse(cfg, prog.get_prepulse_creator(e[key]).pulse.tolist(), prefix=prefix)
    else:
        prog.custom_pulse(cfg, e[key], prefix=prefix)


class CavityModeStarkProgram(MMProgramV2):
    """One sweep point: wait_time (us) and ramsey_phase (deg) fixed."""

    def _initialize(self, cfg):
        self.MM_base_initialize()
        e = cfg.expt
        build_ramsey_tables(self, cfg)
        n_seg = 1 + self.num_echoes
        self.stark_flat_us = float(e.wait_time) / n_seg - 2 * float(e.rise_time)
        if self.stark_flat_us < 0:
            raise ValueError(f"wait_time per segment ({e.wait_time / n_seg} us) must be >= 2*rise_time "
                             f"({2 * e.rise_time} us)")
        self.stark = self.register_long_pulse(self.man_ch, e.drive_freq, e.drive_gain, e.rise_time, name="stark_drive")
        self.delay_auto(200 / V1_TPROC_MHZ)                                  # v1 sync_all(200)

    def _body(self, cfg):
        e = cfg.expt
        gap = v1_sync_us(0.01)
        self.reset_and_sync()
        if e.get("active_reset", False):
            self.active_reset(**MM_base.get_active_reset_params(cfg))
        if self.use_custom_prep:
            play_custom(self, cfg, "pre_sweep_pulse", "pre_")
        if e.get("use_auto_prep", True) and self.auto_prep_pulse is not None:
            self.custom_pulse(cfg, self.auto_prep_pulse, prefix="auto_prep_")
        self.custom_pulse(cfg, self.first_half_pulse, prefix="ramsey_first_")
        self.delay_auto(gap)
        self.play_long_pulse(self.stark, self.stark_flat_us)
        for i in range(self.num_echoes):
            self.custom_pulse(cfg, self.echo_pulse, prefix=f"echo_{i}_")
            self.play_long_pulse(self.stark, self.stark_flat_us)
        self.custom_pulse(cfg, self.second_half_pulse, prefix="ramsey_second_")
        self.delay_auto(gap)
        if self.use_custom_post:
            play_custom(self, cfg, "post_sweep_pulse", "post_")
        elif self.auto_post_pulse is not None:
            self.custom_pulse(cfg, self.auto_post_pulse, prefix="auto_post_")
        if e.get("parity_meas", True):
            self.custom_pulse(cfg, self.parity_meas_pulse, prefix="parity_")
        self.measure_wrapper()


def run_points(expt, prog_cls, xpts, progress):
    """v1's per-point loop: wait_time and ramsey_phase per point; -> the v1 data dict."""
    e = expt.cfg.expt
    avgi_l, avgq_l, idata_l, qdata_l = [], [], [], []
    for wait in tqdm(xpts, disable=not progress):
        e.wait_time = float(wait)
        e.ramsey_phase = (360.0 * e.ramsey_freq * wait) % 360.0
        prog = prog_cls(soccfg=expt.soccfg, cfg=expt.cfg)
        expt.prog = prog
        avgi, avgq = prog.acquire_iq(expt.im[expt.cfg.aliases.soc])
        avgi_l.append(avgi[0][-1])
        avgq_l.append(avgq[0][-1])
        i, q = prog.collect_shots()
        idata_l.append(i.reshape(-1))
        qdata_l.append(q.reshape(-1))
    avgi, avgq = np.array(avgi_l), np.array(avgq_l)
    return {"xpts": xpts, "avgi": avgi, "avgq": avgq, "amps": np.abs(avgi + 1j * avgq),
            "phases": np.angle(avgi + 1j * avgq), "idata": np.array(idata_l), "qdata": np.array(qdata_l)}


class CavityModeStarkExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        e = self.cfg.expt
        xpts = e.start + e.step * np.arange(e.expts)
        n_seg = 1 + e.get("echoes", 0)
        min_wait = 2 * e.rise_time * n_seg
        if np.min(xpts) < min_wait:
            raise AssertionError(f"Minimum wait ({np.min(xpts):.3f} us) < 2*rise_time * n_wait_segments "
                                 f"({min_wait:.3f} us). Increase `start` or reduce `rise_time`/`echoes`.")
        self.data = run_points(self, CavityModeStarkProgram, xpts, progress)
        return self.data
