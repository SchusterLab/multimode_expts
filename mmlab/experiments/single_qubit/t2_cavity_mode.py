"""Cavity mode Ramsey / CPMG echo on tProc v2. v1: experiments/single_qubit/t2_cavity_mode.py (acquire's phase cycling,
analyze and display inherited; only the program and `_acquire_once` are replaced).

Ported: CavityModeRamseyProgram, CavityModeRamseyExperiment (modes 'storage', 'manipulate', 'coupler'; sweep 'wait'
and 'phase'; echoes; mid_pulse; f0g1_freq override; phase_cycle).

Sequence as v1: reset_and_sync, [active reset], [custom prepulse], [auto preparation unless use_auto_prep=False], the
first Ramsey half (the mode's sideband pi table, or coupler_pulse), 10 ns, wait (as N=echoes CPMG segments
tau/(2N), [echo, tau/N] x (N-1), echo, tau/(2N); tau for Ramsey), [mid_pulse], 10 ns, the second Ramsey half, 10 ns,
sync, [custom postpulse, else the auto teardown], [parity table, unless parity_meas=False], measure_wrapper.

The second half is v1's register replay: v1 wrote the swept phase into the phase register of the phase-update line
(storage: the flux line if phase_on_flux (default) else the sideband line; manipulate: the sideband line; coupler: the
flux line) and played a bare `pulse()` on the Ramsey line (storage / coupler: the flux line, manipulate: the sideband
line), i.e. the last pulse set up there. The port finds that pulse in the same order (custom prepulse, auto
preparation, first half, echoes, mid_pulse; mmlab t2_cavity's replay helpers) and declares it again, with the swept
phase when the Ramsey line is the phase-update line.
Kept from v1 although it looks wrong: storage mode with phase_on_flux=False writes the phase of the sideband line
while the flux line plays the second half, so the second half keeps the table's phase and no Ramsey phase is
applied (the next sideband pulse, from a table, sets its own phase).

Sweep (one hardware loop "pt"):
  * sweep='wait': each wait segment as v1 counted it, in v1 tProc cycles (round(t * 430.08)) for start and step,
    the step then snapped to the nearest 399.36 MHz v2 cycle (mmlab _sweeps.wait_sweep). Segment rounding as v1:
    each of tau/(2N) and tau/N rounded on its own.
  * phase of the second half: phase_offset + k * s * (|step_deg| mod 360), s the sign of ramsey_freq (sweep='wait',
    step_deg = 360 * ramsey_freq * step) or of phase_step (sweep='phase', default 360 / expts), as v1's register
    arithmetic; xpts as v1.

Deviations from v1: v1's update() added 10 ns syncs between shots (after the readout and relax_delay): dropped. v1
printed the expt config and pulse tables: not printed. Reps run outermost (v2); idata/qdata are returned in v1's flat
(expts, reps, reads) order.
"""
from __future__ import annotations

import numpy as np
from qick.asm_v2 import QickSweep1D

from experiments.MM_base import MM_base
from experiments.single_qubit.t2_cavity_mode import CavityModeRamseyExperiment as _V1Experiment
from experiments.single_qubit.t2_cavity_mode import CavityModeRamseyProgram as _V1Program
from mmlab.hw import V1_TPROC_MHZ
from mmlab.experiments.single_qubit._sweeps import v1_shot_order, v1_sync_us, wait_sweep
from mmlab.experiments.single_qubit.t2_cavity import CavityRamseyProgram as _ReplayHelpers


def _v1c(t_us: float) -> float:
    """A wait as v1 wrote it into a register: us2cycles(t) tProc cycles (430.08 MHz), in us."""
    return round(float(t_us) * V1_TPROC_MHZ) / V1_TPROC_MHZ


class CavityModeRamseyProgram(_ReplayHelpers):
    _f0g1_override = _V1Program._f0g1_override        # pure: compiles tables with expt.f0g1_freq (manipulate mode)

    def _initialize(self, cfg):
        self.MM_base_initialize()
        e = cfg.expt
        mode = self.mode = e.mode
        self.num_echoes = int(e.get("echoes", 0))
        self.sweep = e.get("sweep", "wait")
        if self.sweep not in ("wait", "phase"):
            raise ValueError(f"Unknown sweep '{self.sweep}'. Use 'wait' or 'phase'.")
        self.fock = int(e.get("fock", 1))
        if self.fock != 1 and mode != "manipulate":
            raise ValueError(f"fock={self.fock} is only supported for mode 'manipulate'")

        if mode == "storage":
            full_prep = self.prep_storage_cardinal("+", e.storage_mode_idx)
            self.auto_prep_str, ramsey_str = full_prep[:-1], [full_prep[-1]]
            self.auto_post_str = self.auto_prep_str[::-1]
            self.creator = self.get_prepulse_creator(ramsey_str)
            freq = self.creator.pulse[0][0]
            self.ramsey_ch = self._ch(self.flux_low_ch if freq < 1800 else self.flux_high_ch)
            self.phase_ch = self.ramsey_ch if e.get("phase_on_flux", True) else self._ch(self.f0g1_ch)
        elif mode == "manipulate":
            full_prep = self.prep_man_fock_state(man_no=e.get("man_mode_idx", 1), state="+", broadband=True,
                                                 n=self.fock)
            self.auto_prep_str, ramsey_str = full_prep[:-1], [full_prep[-1]]
            self.auto_post_str = self.auto_prep_str[::-1]
            with self._f0g1_override():
                self.creator = self.get_prepulse_creator(ramsey_str)
            self.ramsey_ch = self.phase_ch = self._ch(self.f0g1_ch)
        elif mode == "coupler":
            freq = e.coupler_pulse[0][0]
            self.ramsey_ch = self.phase_ch = self._ch(self.flux_low_ch if freq < 1800 else self.flux_high_ch)
            self.auto_prep_str, self.auto_post_str = [], []
        else:
            raise ValueError(f"Unknown mode '{mode}'. Use 'storage', 'manipulate', or 'coupler'.")

        with self._f0g1_override():
            self.auto_prep_pulse = (self.get_prepulse_creator(self.auto_prep_str).pulse.tolist()
                                    if self.auto_prep_str else None)
            self.auto_post_pulse = (self.get_prepulse_creator(self.auto_post_str).pulse.tolist()
                                    if self.auto_post_str else None)
        self.first_half = self.creator.pulse.tolist() if mode in ("storage", "manipulate") else e.coupler_pulse

        self.mid_pulse = None
        if e.get("mid_pulse"):
            if e.get("mid_gate_based", True):
                with self._f0g1_override():
                    self.mid_pulse = self.get_prepulse_creator(e.mid_pulse).pulse.tolist()
            else:
                self.mid_pulse = e.mid_pulse
            if mode in ("storage", "manipulate"):
                ramsey_row_ch = self.creator.pulse[4][0]
                if any(ch == ramsey_row_ch for ch in self.mid_pulse[4]):
                    raise ValueError(f"mid_pulse uses the Ramsey channel {ramsey_row_ch}; "
                                     "the second half-pulse would play its registers")

        self.echo_pulse = None
        if self.num_echoes > 0:
            if mode == "coupler":
                raise ValueError(f"Echoes not supported for mode '{mode}'")
            with self._f0g1_override():
                self.echo_pulse = self.get_prepulse_creator(full_prep[::-1] + full_prep).pulse.tolist()

        self.custom_pre = None
        if e.get("prepulse", False):
            self.custom_pre = (self.get_prepulse_creator(e.pre_sweep_pulse).pulse.tolist()
                               if e.get("gate_based", True) else e.pre_sweep_pulse)
        self.custom_post = None
        if e.get("postpulse", False):
            self.custom_post = (self.get_prepulse_creator(e.post_sweep_pulse).pulse.tolist()
                                if e.get("gate_based", True) else e.post_sweep_pulse)

        # sweep: waits (v1 tProc cycles, snapped to the v2 cycle) and the second-half phase, one loop
        n = int(e.expts)
        self.add_loop("pt", n)
        N = self.num_echoes
        step = float(e.step) if self.sweep == "wait" else 0.0
        if N >= 1:
            seg = [("end", 2 * N), ("mid", N)]
        else:
            seg = [("end", 1)]
        self.waits = {}
        for tag, div in seg:
            start = _v1c(float(e.start) / div)
            if self.sweep == "wait":
                self.waits[tag] = wait_sweep(self, "pt", start, _v1c(step / div), n)
            else:
                self.waits[tag] = start
        if self.sweep == "phase":
            step_deg = float(e.get("phase_step", 360.0 / n))
        else:
            step_deg = 360 * float(e.ramsey_freq) * float(e.step)
        sign = 1 if (step_deg >= 0 if self.sweep == "phase" else float(e.ramsey_freq) >= 0) else -1
        phase0 = float(e.get("phase_offset", 0.0)) % 360
        step_eff = sign * (abs(step_deg) % 360)
        phase = QickSweep1D("pt", phase0, phase0 + step_eff * (n - 1)) if n > 1 else phase0

        history = []
        for table in (self.custom_pre, self.auto_prep_pulse if e.get("use_auto_prep", True) else None,
                      self.first_half):
            if table is not None:
                history += self._rows(table)
        for _ in range(N):
            history += self._rows(self.echo_pulse)
        if self.mid_pulse is not None:
            history += self._rows(self.mid_pulse)
        self.second_half = self._replay(self.ramsey_ch, history, "ramsey_2", phase)

        self.parity_meas_pulse = self.get_parity_str(e.get("man_mode_no", 1), return_pulse=True, second_phase=180,
                                                     fast=False)
        self.delay_auto(200 / V1_TPROC_MHZ)                                 # v1 sync_all(200)

    def _body(self, cfg):
        e = cfg.expt
        gap = v1_sync_us(0.01)
        self.reset_and_sync()
        if e.get("active_reset", False):
            self.active_reset(**MM_base.get_active_reset_params(cfg))
        if self.custom_pre is not None:
            self.custom_pulse(cfg, self.custom_pre, prefix="pre_")
        if e.get("use_auto_prep", True) and self.auto_prep_pulse is not None:
            self.custom_pulse(cfg, self.auto_prep_pulse, prefix="auto_prep_")
        self.custom_pulse(cfg, self.first_half, prefix=f"{self.mode}_ramsey_")
        self.delay_auto(gap)
        self.delay_auto()
        self.delay(self.waits["end"], tag="wait")
        self.delay_auto()
        for k in range(self.num_echoes):
            self.custom_pulse(cfg, self.echo_pulse, prefix="echo_")
            self.delay_auto()
            self.delay(self.waits["end"] if k == self.num_echoes - 1 else self.waits["mid"], tag=f"wait_echo{k}")
            self.delay_auto()
        if self.mid_pulse is not None:
            self.custom_pulse(cfg, self.mid_pulse, prefix="mid_")
            self.delay_auto()
        self.delay_auto(gap)
        self.pulse(ch=self.ramsey_ch, name=self.second_half, t=0)
        self.delay_auto(gap)
        self.delay_auto()
        if self.custom_post is not None:
            self.custom_pulse(cfg, self.custom_post, prefix="post_")
        elif self.auto_post_pulse is not None:
            self.custom_pulse(cfg, self.auto_post_pulse, prefix="auto_post_")
        if e.get("parity_meas", True):
            self.custom_pulse(cfg, self.parity_meas_pulse, prefix="parity_")
        self.measure_wrapper()


class CavityModeRamseyExperiment(_V1Experiment):
    def _acquire_once(self, cfg, read_num, progress):
        """One program over all points: (xpts, avgi, avgq, (idata, qdata)), as v1's."""
        prog = CavityModeRamseyProgram(soccfg=self.soccfg, cfg=cfg)
        self.prog = prog
        avgi, avgq = prog.acquire_iq(self.im[cfg.aliases.soc], progress=progress)
        I, Q = prog.collect_shots()
        e = cfg.expt
        xpts = e.start + e.step * np.arange(e.expts)
        return xpts, avgi[0][-1], avgq[0][-1], (v1_shot_order(I), v1_shot_order(Q))
