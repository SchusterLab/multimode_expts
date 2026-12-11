"""Cavity Ramsey, older variant, on tProc v2. v1: experiments/single_qubit/t2_cavity_mod.py (analyze and display
inherited). Same class names as v1 t2_cavity.py: CavityRamseyProgram, CavityRamseyExperiment. v1's bare
`experiments.CavityRamseyExperiment` is this module's class (experiments/__init__.py imports it after t2_cavity.py,
on Linux here and in Windows' alphabetical listing), so mmlab.autocal.port_class('CavityRamseyExperiment') now gives
this port; autocal names 'single_qubit.t2_cavity.CavityRamseyExperiment' in full.

Differences from t2_cavity (as in v1): the storage swap is M{man_idx}-S{storage_ramsey[1]} and the flux line is
flux_high above 1000 MHz (t2_cavity: man_mode_no, 1800 MHz); the manipulate Ramsey table is ['man', 'M{n}', 'pi']
(t2_cavity: the multiphoton f0-g1 pi); no prep_e_first; no slow qubit pi; the parity measurement is
play_parity_pulse(man_mode_no - 1, second_phase=180) whenever parity_meas is set.

Sequence as v1: reset_and_sync, [active reset], [prepulse], [user pulse (Gaussian if its length is 0 cycles, else
flat_top; phase 0), 0.01 us], [storage / coupler / manipulate table, 0.01 us], sync, wait (swept), sync, 0.01 us,
[the flux line's pulse again (storage or coupler) / else the cavity line's pulse again (man_ramsey)], 0.01 us each,
[user pulse: the cavity line's pulse again, 0.01 us], sync, [postpulse], [parity], measure_wrapper. The 0.01 us gaps
are v1 tProc cycles (4 cycles at 430.08 MHz).

"Again" is v1's register replay (bare `pulse(ch)` with the phase register of the phase-update line replaced by the
swept phase); the port finds the last pulse set up on that line (prepulse table, user pulse, storage / coupler /
manipulate table) and declares it again (mmlab t2_cavity's helpers). Phase-update line: the flux line if
(storage_ramsey[0] and storage_ramsey[2]) or coupler_ramsey, else the cavity line if man_ramsey[0] or the user pulse
is on; otherwise v1 failed (AttributeError) and the port raises.

Sweep (one hardware loop "wait"): the wait, `start` + `step` * k us, in v1 tProc cycles (round(t * 430.08)), snapped
to the nearest 399.36 MHz v2 cycle; the second-pulse phase k * 360 * ramsey_freq * step (mod 360). v1 added the phase
in chunks of at most 85 deg, each rounded to a phase register step: the difference is below 1e-6 deg.

Kept from v1 although it looks wrong:
  * postpulse plays pre_sweep_pulse (gate-based or not), not post_sweep_pulse;
  * storage_ramsey and man_ramsey both on: the manipulate table replaces the storage table (v1 overwrote
    self.creator), while the flux line is chosen from the storage frequency;
  * with man_ramsey and the user pulse both on, the cavity line's pulse plays twice after the wait.
Not ported (raise): echoes[0] (v1 builds the echo tables with MM_dual_rail_base(cfg), whose constructor also needs
soccfg: v1 fails with a TypeError); a user_defined_pulse[5] that is not a line (v1 AttributeError).
Deviations: v1 printed debug lines (pulse tables, phase steps); not printed. v1 acquire() expanded scalar cfg entries
into per-qubit lists; done here too. Reps run outermost (v2); idata/qdata are returned in v1's flat (expts, reps,
reads) order.
"""
from __future__ import annotations

import numpy as np
from qick.asm_v2 import QickSweep1D

from experiments.MM_base import MM_base
from experiments.single_qubit.t2_cavity_mod import CavityRamseyExperiment as _V1Experiment
from mmlab.hw import V1_TPROC_MHZ
from mmlab.experiments.single_qubit._sweeps import v1_shot_order, v1_sync_us, wait_sweep
from mmlab.experiments.single_qubit.t2_cavity import LINES, CavityRamseyProgram as _ReplayHelpers


class CavityRamseyProgram(_ReplayHelpers):
    def _initialize(self, cfg):
        self.MM_base_initialize()
        e = cfg.expt
        udp = e.user_defined_pulse
        if udp[5] not in LINES:
            raise ValueError(f"user_defined_pulse[5] = {udp[5]}: not a line (v1 failed with an AttributeError)")
        self.cavity_ch = self._ch(getattr(self, LINES[udp[5]]))
        if self.cavity_ch is None:
            self._unmapped(LINES[udp[5]].replace("_chs", "").replace("_ch", ""))
        if e.echoes[0]:
            raise NotImplementedError("echoes: v1 builds the echo tables with MM_dual_rail_base(cfg), which needs "
                                      "soccfg too (TypeError in v1); not ported")

        self.creator_table, self.flux_ch = None, None
        if e.storage_ramsey[0]:
            creator = self.get_prepulse_creator([["storage", f"M{e.man_idx}-S{e.storage_ramsey[1]}", "pi", 0]])
            self.creator_table = creator.pulse.tolist()
            self.flux_ch = self._ch(self.flux_high_ch if creator.pulse[0][0] > 1000 else self.flux_low_ch)
        if e.man_ramsey[0]:
            self.creator_table = self.get_prepulse_creator([["man", f"M{e.man_ramsey[1]}", "pi", 0]]).pulse.tolist()
        if e.coupler_ramsey:
            freq = e.custom_coupler_pulse[0][0]
            self.flux_ch = self._ch(self.flux_high_ch if freq > 1000 else self.flux_low_ch)

        if (e.storage_ramsey[0] and e.storage_ramsey[2]) or e.coupler_ramsey:
            self.phase_ch = self.flux_ch
        elif e.man_ramsey[0] or udp[0]:
            self.phase_ch = self.cavity_ch
        else:
            raise ValueError("CavityRamsey (t2_cavity_mod): no phase-update line (v1 failed with an AttributeError): "
                             "set user_defined_pulse[0], man_ramsey[0], coupler_ramsey or storage_ramsey[2]")

        history = []
        self.pre_table = self._table(cfg, "pre_sweep_pulse", "prepulse")
        if self.pre_table is not None:
            history += self._rows(self.pre_table)
        if udp[0]:
            ch, sigma = self.cavity_ch, float(udp[3])
            flat = self.us2cycles(float(udp[4]), gen_ch=ch) != 0           # v1: user_length == 0 -> Gaussian
            user = dict(ch=ch, freq=float(udp[1]), gain=udp[2], length=float(udp[4]), phase=0.0, shape=None,
                        sigma=sigma, env=self._gauss_env(ch, sigma, 4), style="flat_top" if flat else "arb")
            self._declare_replay(user, "user_test", 0.0)
            history.append(user)
        if e.storage_ramsey[0] or e.man_ramsey[0]:
            history += self._rows(self.creator_table)
        elif e.coupler_ramsey:
            history += self._rows(e.custom_coupler_pulse)

        n = int(e.expts)
        self.add_loop("wait", n)
        self.wait = wait_sweep(self, "wait", round(float(e.start) * V1_TPROC_MHZ) / V1_TPROC_MHZ,
                               round(float(e.step) * V1_TPROC_MHZ) / V1_TPROC_MHZ, n)
        phase = QickSweep1D("wait", 0, (360 * float(e.ramsey_freq) * float(e.step)) % 360 * (n - 1))

        self.second = []
        if e.storage_ramsey[0] or e.coupler_ramsey:
            self.second.append((self.flux_ch, self._replay(self.flux_ch, history, "ramsey_2_flux", phase)))
        elif e.man_ramsey[0]:
            self.second.append((self.cavity_ch, self._replay(self.cavity_ch, history, "ramsey_2_cav", phase)))
        if udp[0]:
            name = "ramsey_2_cav" if "ramsey_2_cav" in self.pulses else self._replay(self.cavity_ch, history,
                                                                                     "ramsey_2_cav", phase)
            self.second.append((self.cavity_ch, name))
        self.delay_auto(200 / V1_TPROC_MHZ)                                 # v1 sync_all(200)

    def _body(self, cfg):
        e = cfg.expt
        gap = v1_sync_us(0.01)
        self.reset_and_sync()
        if e.active_reset:
            self.active_reset(**MM_base.get_active_reset_params(cfg))
        if self.pre_table is not None:
            self.custom_pulse(cfg, self.pre_table, prefix="pre_")
        if e.user_defined_pulse[0]:
            self.pulse(ch=self.cavity_ch, name="user_test", t="auto")
            self.delay_auto(gap)
        if e.storage_ramsey[0]:
            self.custom_pulse(cfg, self.creator_table, prefix=f"Storage{e.storage_ramsey[1]}")
            self.delay_auto(gap)
        elif e.coupler_ramsey:
            self.custom_pulse(cfg, e.custom_coupler_pulse, prefix="CustomCoupler")
            self.delay_auto(gap)
        elif e.man_ramsey[0]:
            self.custom_pulse(cfg, self.creator_table, prefix=f"Manipulate{e.man_ramsey[1]}")
            self.delay_auto(gap)
        self.delay_auto()
        self.delay(self.wait, tag="wait")
        self.delay_auto()
        self.delay_auto(gap)
        for ch, name in self.second:
            self.pulse(ch=ch, name=name, t=0)
            self.delay_auto(gap)
        self.delay_auto()
        post = self._table(cfg, "pre_sweep_pulse", "postpulse")              # v1 plays pre_sweep_pulse here
        if post is not None:
            self.custom_pulse(cfg, post, prefix="post_")
        if e.parity_meas:
            self.play_parity_pulse(e.man_mode_no - 1, second_phase=180)
        self.measure_wrapper()


class CavityRamseyExperiment(_V1Experiment):
    def acquire(self, progress=False, debug=False):
        e = self.cfg.expt
        self.format_config_before_experiment(len(self.cfg.device.qubit.f_ge))
        prog = CavityRamseyProgram(soccfg=self.soccfg, cfg=self.cfg)
        self.prog = prog
        avgi, avgq = prog.acquire_iq(self.im[self.cfg.aliases.soc], progress=progress)
        avgi, avgq = avgi[0][-1], avgq[0][-1]          # readout 0, last read (after any reset lanes)
        I, Q = prog.collect_shots()
        self.data = dict(xpts=e.start + e.step * np.arange(e.expts), avgi=avgi, avgq=avgq,
                         amps=np.abs(avgi + 1j * avgq), phases=np.angle(avgi + 1j * avgq),
                         idata=v1_shot_order(I), qdata=v1_shot_order(Q))
        return self.data
