"""f0-g1 spectroscopy with an always-on Stark drive on the manipulate line, on tProc v2. v1:
experiments/single_qubit/pulse_probe_f0g1_spectroscopy_stark.py (analyze, display, save_data inherited).

Ported: PulseProbeF0g1StarkAlwaysOnProgram, PulseProbeF0g1StarkAlwaysOnExperiment.

Sweep: the frequency of a const probe on the sideband line (gain `gain` DAC, length `length` us), `start` + `step` * k
MHz, one hardware loop. Sequence as v1: [active reset, before the drive], sync, the drive's rise on the manipulate line,
guard_pre, the whole const plateau (drive_hold_time) scheduled on the manipulate line, which is then left out of the
syncs; [prepulse table, raw (not gate based)], [qubit_f: pi_ge then pi_ef back to back], the probe, 0.05 us, readout,
relax_delay (v1 measure(): no 10-cycle sync); the manipulate timestamp put back, guard_post, the fall, sync.
drive_hold_time = guard_pre + prepulse lengths + 4 (sigma_ge + sigma_ef) [qubit_f] + length + 0.05 + readout +
guard_post + drive_hold_margin (default 5 us), unless expt.drive_hold_time is given (must not be shorter).
The drive is v1's long pulse through MMProgramV2.register_long_pulse / play_long_pulse_rise / _const / _fall (v1
register values).

The coupler flux is not touched here (as v1): for a sweep against coupler current, the job's coupler_current is set by
whoever runs the job (labdev station.set_coupler_for, the station's yoko_coupler), as v1's worker does.

Kept from v1 although it looks wrong (report, not fixed):
  * with qubit_f the probe is not synced after the qubit pulses: it starts with pi_ge (as the no-drive program);
  * the timestamp put back after the readout is relative to the reference when the plateau was scheduled, so the fall
    plays (plateau length + guard_post) after the end of relax_delay, long after the plateau has ended (see
    t2_cavity_mode_stark_always_on);
  * active_reset=True: as v1, the reset plays before the drive and v1 counts its reads; the last read is returned.
Deviations: v1 converted the start/step with the qubit generator (same 6389.76 Msps clock as the sideband line on
both images: no error). Reps run outermost (v2). The ramp envelopes come from qick 0.2.450's gauss helper.
"""
from __future__ import annotations

import numpy as np
from qick.asm_v2 import QickSweep1D

from experiments.MM_base import MM_base
from experiments.single_qubit.pulse_probe_f0g1_spectroscopy_stark import \
    PulseProbeF0g1StarkAlwaysOnExperiment as _V1Experiment
from mmlab.base import MMProgramV2
from mmlab.hw import V1_TPROC_MHZ
from mmlab.experiments.single_qubit._sweeps import v1_sync_us
from mmlab.experiments.single_qubit.t2_cavity_mode_stark import (_ParkTimestamp, _RestoreTimestamp,
                                                                 estimate_pulse_total_us)


class PulseProbeF0g1StarkAlwaysOnProgram(MMProgramV2):
    def _initialize(self, cfg):
        self.MM_base_initialize()
        e, q = cfg.expt, self.qubits[0]
        sch = self._ch(self.f0g1_ch)
        self.add_loop("freq", int(e.expts))
        self.add_pulse(ch=sch, name="f0g1_probe", style="const",
                       freq=QickSweep1D("freq", e.start, e.start + e.step * (e.expts - 1)), phase=0,
                       gain=self.g(e.gain, sch), length=float(e.length))
        self.stark = self.register_long_pulse(self.man_ch, e.drive_freq, e.drive_gain, e.rise_time, name="stark_drive")
        self.guard_pre_us = float(e.get("stark_guard_pre", 1.0))
        self.guard_post_us = float(e.get("stark_guard_post", 1.0))
        p = cfg.device.qubit.pulses
        prepulse_us = estimate_pulse_total_us(e.pre_sweep_pulse) if e.get("prepulse", False) else 0.0
        qubit_f_us = 4.0 * (float(p.pi_ge.sigma[q]) + float(p.pi_ef.sigma[q])) if e.get("qubit_f", False) else 0.0
        ro = cfg.device.readout.readout_length
        readout_us = float(ro[q] if isinstance(ro, list) else ro)
        est = (self.guard_pre_us + prepulse_us + qubit_f_us + float(e.length) + 0.05 + readout_us
               + self.guard_post_us)
        self.hold_time_breakdown = {"guard_pre": self.guard_pre_us, "prepulse": prepulse_us, "qubit_f": qubit_f_us,
                                    "probe": float(e.length), "readout": readout_us,
                                    "guard_post": self.guard_post_us, "est_min": est}
        hold = e.get("drive_hold_time", None)
        self.drive_hold_us = est + float(e.get("drive_hold_margin", 5.0)) if hold is None else float(hold)
        if self.drive_hold_us < est:
            raise AssertionError(f"drive_hold_time ({self.drive_hold_us:.2f} us) < estimated minimum ({est:.2f} us)")
        self._park = {}
        self.delay_auto(200 / V1_TPROC_MHZ)                                  # v1 synci(200)

    def _body(self, cfg):
        e, q, qch = cfg.expt, self.qubits[0], self._ch(self.qubit_chs)
        if e.get("active_reset", False):
            self.active_reset(**MM_base.get_active_reset_params(cfg))
        self.delay_auto()
        self.play_long_pulse_rise(self.stark)
        self.delay_auto(v1_sync_us(self.guard_pre_us))
        self.play_long_pulse_const(self.stark, self.drive_hold_us)
        self.append_macro(_ParkTimestamp(ch=self.stark.ch, store=self._park))
        if e.get("prepulse", False):
            self.custom_pulse(cfg, e.pre_sweep_pulse, prefix="pre_ar_")
        if e.get("qubit_f", False):
            self.pulse(ch=qch, name="pi_qubit_ge", t=0)
            self.pulse(ch=qch, name="pi_qubit_ef", t="auto")
        self.pulse(ch=self._ch(self.f0g1_ch), name="f0g1_probe", t=0)
        self.delay_auto(v1_sync_us(0.05))
        self._readout(q)
        self.wait_auto()
        self.delay_auto(float(cfg.device.readout.relax_delay[q]))
        self.append_macro(_RestoreTimestamp(ch=self.stark.ch, store=self._park))
        self.delay_auto(v1_sync_us(self.guard_post_us))
        self.play_long_pulse_fall(self.stark)
        self.delay_auto()


class PulseProbeF0g1StarkAlwaysOnExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        e = self.cfg.expt
        prog = PulseProbeF0g1StarkAlwaysOnProgram(soccfg=self.soccfg, cfg=self.cfg)
        b = prog.hold_time_breakdown
        print(f"[PulseProbeF0g1StarkAlwaysOn] drive_hold_time = {prog.drive_hold_us:.2f} us (estimate "
              f"{b['est_min']:.2f} + margin {prog.drive_hold_us - b['est_min']:.2f})")
        self.prog = prog
        avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc], progress=progress)
        avgi, avgq = avgi[0][-1], avgq[0][-1]
        xpts = e.start + e.step * np.arange(e.expts)
        self.data = dict(xpts=xpts, avgi=avgi, avgq=avgq, amps=np.abs(avgi + 1j * avgq),
                         phases=np.angle(avgi + 1j * avgq))
        return self.data
