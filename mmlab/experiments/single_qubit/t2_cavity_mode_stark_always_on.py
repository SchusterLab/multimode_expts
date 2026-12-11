"""Cavity mode Ramsey / echo with an always-on Stark drive, on tProc v2. v1:
experiments/single_qubit/t2_cavity_mode_stark_always_on.py (analyze, display, save_data inherited).

Ported: CavityModeStarkAlwaysOnProgram, CavityModeStarkAlwaysOnExperiment (modes 'storage', 'manipulate', 'coupler';
echoes; f0g1_freq override in manipulate mode).

As v1, one program per wait point; first a probe program at the longest wait fixes drive_hold_time (estimate +
drive_hold_margin unless expt.drive_hold_time is given), printed once and then kept in cfg.expt.drive_hold_time.
Sequence as v1: reset_and_sync, [active reset], sync, the drive's Gaussian rise on the manipulate line, guard_pre,
the whole const plateau (drive_hold_time, back-to-back chunks) scheduled on the manipulate line, which is then left
out of the syncs (v1 set its timestamp to 0; here a compile-time macro does the same); then, in parallel with the
plateau: [custom prepulse], [auto preparation], first Ramsey half, 10 ns, wait/(1+echoes), [echo table,
wait/(1+echoes)] x echoes, second Ramsey half (phase ramsey_phase), 10 ns, [custom post, else auto teardown],
[parity table], measure_wrapper; then the manipulate timestamp is put back, guard_post, the fall, sync.
The drive is v1's long pulse through MMProgramV2.register_long_pulse / play_long_pulse_rise / _const / _fall (v1
register values).

Kept from v1 although it looks wrong (report, not fixed):
  * the timestamp put back after the readout is the plateau's end relative to the reference time when it was
    scheduled, not to the current one; so the fall plays (plateau length + guard_post) after the end of measure_wrapper,
    i.e. after relax_delay, long after the plateau has ended: the drive steps off at the plateau's end, and the falling
    half-Gaussian plays alone at the end of the shot. The hold estimate does not include relax_delay.
  * the hold-time estimate sums the length row of each table (pulse lengths only: no Gaussian 4-sigma widths, no
    10 ns gaps) plus the readout length; drive_hold_margin (default 5 us) covers the rest.
  * any pulse of the tables on the manipulate line would be queued behind the plateau (the line is out of the syncs).
Deviations: v1 printed the f0g1 override; not printed (the hold-time budget is printed, as v1). The ramp envelopes come
from qick 0.2.450's gauss helper. The v1 wait literals are converted with the v1 tProc clock (mmlab _sweeps.v1_sync_us).
"""
from __future__ import annotations

import numpy as np

from experiments.MM_base import MM_base
from experiments.single_qubit.t2_cavity_mode_stark_always_on import \
    CavityModeStarkAlwaysOnExperiment as _V1Experiment
from mmlab.base import MMProgramV2
from mmlab.hw import V1_TPROC_MHZ
from mmlab.experiments.single_qubit._sweeps import v1_sync_us
from mmlab.experiments.single_qubit.t2_cavity_mode_stark import (_ParkTimestamp, _RestoreTimestamp,
                                                                 build_ramsey_tables, estimate_pulse_total_us,
                                                                 play_custom, run_points)


class CavityModeStarkAlwaysOnProgram(MMProgramV2):
    def _initialize(self, cfg):
        self.MM_base_initialize()
        e, q = cfg.expt, self.qubits[0]
        override = e.get("f0g1_freq", None)
        saved = None
        if override is not None and e.mode == "manipulate":
            mp = cfg.device.multiphoton["pi"]["fn-gn+1"]
            saved = mp["frequency"][0]
            mp["frequency"][0] = float(override)
        try:
            build_ramsey_tables(self, cfg)
        finally:
            if saved is not None:
                cfg.device.multiphoton["pi"]["fn-gn+1"]["frequency"][0] = saved

        self.stark = self.register_long_pulse(self.man_ch, e.drive_freq, e.drive_gain, e.rise_time, name="stark_drive")
        self.guard_pre_us = float(e.get("stark_guard_pre", 1.0))
        self.guard_post_us = float(e.get("stark_guard_post", 1.0))

        half_us = estimate_pulse_total_us(self.first_half_pulse)
        echo_us = self.num_echoes * estimate_pulse_total_us(self.echo_pulse) if self.num_echoes > 0 else 0.0
        prep_us = estimate_pulse_total_us(self.auto_prep_pulse)
        post_us = estimate_pulse_total_us(self.auto_post_pulse)
        parity_us = estimate_pulse_total_us(self.parity_meas_pulse) if e.get("parity_meas", True) else 0.0
        ro = cfg.device.readout.readout_length
        readout_us = float(ro[q] if isinstance(ro, list) else ro)
        est = (self.guard_pre_us + prep_us + 2 * half_us + float(e.wait_time) + echo_us + post_us + parity_us
               + readout_us + self.guard_post_us)
        self.hold_time_breakdown = {"guard_pre": self.guard_pre_us, "prep": prep_us, "pi2_x2": 2 * half_us,
                                    "wait_time": float(e.wait_time), "echo": echo_us, "post": post_us,
                                    "parity": parity_us, "readout": readout_us, "guard_post": self.guard_post_us,
                                    "est_min": est}
        hold = e.get("drive_hold_time", None)
        self.drive_hold_us = est + float(e.get("drive_hold_margin", 5.0)) if hold is None else float(hold)
        if self.drive_hold_us < est:
            raise AssertionError(f"drive_hold_time ({self.drive_hold_us:.2f} us) < estimated minimum ({est:.2f} us)")
        self._park = {}
        self.delay_auto(200 / V1_TPROC_MHZ)                                  # v1 sync_all(200)

    def _body(self, cfg):
        e = cfg.expt
        gap = v1_sync_us(0.01)
        seg = v1_sync_us(float(e.wait_time) / (1 + self.num_echoes))
        self.reset_and_sync()
        if e.get("active_reset", False):
            self.active_reset(**MM_base.get_active_reset_params(cfg))
        self.delay_auto()
        self.play_long_pulse_rise(self.stark)
        self.delay_auto(v1_sync_us(self.guard_pre_us))
        self.play_long_pulse_const(self.stark, self.drive_hold_us)
        self.append_macro(_ParkTimestamp(ch=self.stark.ch, store=self._park))
        if self.use_custom_prep:
            play_custom(self, cfg, "pre_sweep_pulse", "pre_")
        if e.get("use_auto_prep", True) and self.auto_prep_pulse is not None:
            self.custom_pulse(cfg, self.auto_prep_pulse, prefix="auto_prep_")
        self.custom_pulse(cfg, self.first_half_pulse, prefix="ramsey_first_")
        self.delay_auto(gap)
        self.delay_auto(seg)
        for i in range(self.num_echoes):
            self.custom_pulse(cfg, self.echo_pulse, prefix=f"echo_{i}_")
            self.delay_auto(seg)
        self.custom_pulse(cfg, self.second_half_pulse, prefix="ramsey_second_")
        self.delay_auto(gap)
        if self.use_custom_post:
            play_custom(self, cfg, "post_sweep_pulse", "post_")
        elif self.auto_post_pulse is not None:
            self.custom_pulse(cfg, self.auto_post_pulse, prefix="auto_post_")
        if e.get("parity_meas", True):
            self.custom_pulse(cfg, self.parity_meas_pulse, prefix="parity_")
        self.measure_wrapper()
        self.append_macro(_RestoreTimestamp(ch=self.stark.ch, store=self._park))
        self.delay_auto(v1_sync_us(self.guard_post_us))
        self.play_long_pulse_fall(self.stark)
        self.delay_auto()


class CavityModeStarkAlwaysOnExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        e = self.cfg.expt
        xpts = e.start + e.step * np.arange(e.expts)
        e.wait_time, e.ramsey_phase = float(np.max(xpts)), 0.0
        probe = CavityModeStarkAlwaysOnProgram(soccfg=self.soccfg, cfg=self.cfg)
        b = probe.hold_time_breakdown
        print(f"[CavityModeStarkAlwaysOn] drive_hold_time = {probe.drive_hold_us:.2f} us (estimate {b['est_min']:.2f}"
              f" + margin {probe.drive_hold_us - b['est_min']:.2f}) at longest wait = {e.wait_time:.2f} us")
        e.drive_hold_time = probe.drive_hold_us
        self.data = run_points(self, CavityModeStarkAlwaysOnProgram, xpts, progress)
        return self.data
