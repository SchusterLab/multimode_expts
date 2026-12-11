"""Sideband Stark-shift phase calibration on tProc v2: the three variants. v1:
experiments/qsim/sideband_stark_shift_cal.py (SidebandStarkAmplificationModifiedProgram_old,
StorageSwapStarkPhaseProgram, SidebandStarkAmplificationModifiedProgram_newold).

v1 has programs only (no Experiment in the module): the notebooks run them with SidebandStarkAmplificationExperiment
(experiments/qsim/sideband_stark.py, not ported yet) or a QsimExperiment. In v2 they run with mmlab's QsimExperiment
(program=...) or a v2 subclass of it; the core_pulses below sit in the v2 qsim template (QsimProgram.body: reset,
active reset, prepulse, core_pulses, postpulse, readout) as in v1.

All three: stor_A is the Ramsey mode, stor_B the pulsed mode; a half swap on A, n_pulse (0, 180 degree) pairs on B,
the second half swap on A advanced by 2 * n_pulse * advance_phase.

How the v1 register writes are played
-------------------------------------
v1 set the pulse registers once (set_pulse_registers(**m1s_kwargs[i])) and then either pulsed them repeatedly or
wrote the phase register between pulses (safe_regwi). v2 declares the Floquet row's pulse once at phase 0
(QsimProgram.add_m1s_pulse: same channel, envelope, frequency, gain, plateau as v1's m1s_kwargs) and plays it with
`MMProgramV2.pulse_with_phase` at v1's raw register value (deg2reg as v1 called it), so every pulse carries v1's
phase register. v1's `pulse(ch)` (t='auto': right after the line's previous pulse) is `t='auto'` here; v1's
`sync_all(n)` (n v1 tProc cycles) is delay_auto(n / 430.08 MHz), rounded to v2 ticks (2.504 ns; v1 2.325 ns).

_old (QsimProgram, "STILL BEING USED"):
  A: pi_frac_A // 2 Floquet pulses of row A at phase 0 [each followed by sync_all(scramble_sync_cycles) when
  include_10cycles_buffer and include_10cycles_buffer_in_pi_half], sync; B: 2 * n_pulse pulses of row B at phases
  0, 180, 0, ... [each followed by the sync when include_10cycles_buffer], sync; A again at
  deg2reg(2 * n_pulse * advance_phase), sync.
StorageSwapStarkPhaseProgram (FloquetProgram): ds_storage half swap on A at 0 (as storage_swap_phase_cal), the v2
  FloquetProgram fractional train of B (2 * n_pulse pulses, step 180, update_phases=False), half swap on A at
  2 * n_pulse * advance_phase, sync.
_newold (FloquetProgram): A: pi_frac_A // 2 back-to-back pulses, sync; B: per pair, phases 0 and 180, each
  followed by sync_all(10); A again at deg2reg(2 * n_pulse * advance_phase, gen A), back to back, no sync.

Deviations from v1 (and v1 behaviour kept although it looks wrong)
----------------------------------------------------------------
* Clocks: the syncs are v1 tProc cycles converted with 430.08 MHz and rounded to v2 ticks: scramble_sync_cycles 10
  -> 9 ticks (22.5 ns, v1 23.3), 1 -> 1 (2.50 ns, v1 2.33). The pulses are the same generator cycles. So the gaps,
  and the Stark phase accumulated in them, differ slightly from v1: the calibrated advance_phase is to be re-measured
  on v2 (docs/labdev/port.md, measurement 5).
* Each pulse is a port write from the waveform registers with the phase field written at run time (pulse_with_phase,
  3 instructions per arb pulse, 9 per flat_top pulse); v1 pulsed from its registers. Same values; to check on the
  device with the first Floquet run (docs/labdev/port.md, measurement 5a).
* Kept from v1 (_old): the advanced A phase is deg2reg(2 * n_pulse * advance_phase) with v1's default gen_ch=0, not
  A's line (all generators of both images have 32-bit phase registers, so the value is the same), and it is not
  taken mod 360 (deg2reg wraps it: the same register value). The B phase register is written after each B pulse,
  so the last write (after the final pulse) is unused. `scramble_sync_cycles` defaults to 10.
* Kept from v1 (_newold): the final A pulses end without a sync (the template's postpulse / readout syncs first);
  the B syncs are a literal 10 v1 cycles, not scramble_sync_cycles; no buffer options.
* Kept from v1 (StorageSwapStarkPhaseProgram): the ds_storage half swaps use pi / 2 of the M1-S row and v1's 4-cycle
  sync after each (storage_swap_phase_cal); the fractional train is the v2 FloquetProgram's, which starts after a
  delay_auto() (floquet_train.py's docstring).
"""
from __future__ import annotations

from mmlab import hw as HW
from mmlab.experiments.qsim.floquet_train import FloquetProgram
from mmlab.experiments.qsim.qsim_base import QsimProgram
from mmlab.experiments.qsim.storage_swap_phase_cal import play_storage_swap

NEWOLD_SYNC_V1_CYCLES = 10          # v1 _newold: sync_all(10) after each B pulse


def _declared_m1s(prog, i: int) -> str:
    """Row i's Floquet pulse (m1s_kwargs[i], phase 0), declared once."""
    key = ("stark_cal_m1s", i)
    if key not in prog._envs:
        kw = dict(prog.m1s_kwargs[i])
        kw["phase"] = 0
        prog._envs[key] = prog.add_m1s_pulse(kw, name=prog._name(f"stark_m1s{i + 1}"))
    return prog._envs[key]


def _play(prog, ch, name, raw_phase, sync_us=None):
    """v1 pulse(ch) with the phase register at raw_phase; then sync_all(sync) if sync_us is given. Without the sync
    the pulse is placed right after the line's previous pulse (v1 t='auto')."""
    if sync_us is None:
        prog.pulse_with_phase(ch, name, int(raw_phase), t="auto")
    else:
        prog.pulse_with_phase(ch, name, int(raw_phase), t=0)
        prog.delay_auto(sync_us)


class SidebandStarkAmplificationModifiedProgram_old(QsimProgram):
    """v1's original phase-accumulation calibration (still in use): see the module docstring."""

    def core_pulses(self):
        e = self.cfg.expt
        sync_us = int(e.get("scramble_sync_cycles", 10)) / HW.V1_TPROC_MHZ
        buffer = e.get("include_10cycles_buffer", False)
        buffer_hpi = buffer and e.get("include_10cycles_buffer_in_pi_half", False)
        i_storA, i_storB = e.stor_A - 1, e.stor_B - 1
        ch_A, ch_B = self.m1s_kwargs[i_storA]["ch"], self.m1s_kwargs[i_storB]["ch"]
        name_A, name_B = _declared_m1s(self, i_storA), _declared_m1s(self, i_storB)
        n_pulse_B = e.n_pulse
        pi_frac_A = self.m1s_pi_fracs[i_storA]

        # pi/2 on stor_A (m1s_kwargs phase: 0)
        for _ in range(pi_frac_A // 2):
            _play(self, ch_A, name_A, 0, sync_us if buffer_hpi else None)
        self.delay_auto()

        # (+, -) pairs on stor_B: v1 wrote phase + 180 (mod 360) into the register after each pulse
        phase = 0
        raw = 0                                     # set_pulse_registers(**m1s_kwarg_B): phase 0
        for _ in range(n_pulse_B):
            for _ in range(2):
                _play(self, ch_B, name_B, raw, sync_us if buffer else None)
                phase = (phase + 180) % 360
                raw = self.deg2reg(phase, gen_ch=ch_B)
        advance_phase_A = self.deg2reg(2 * n_pulse_B * e.advance_phase)       # v1: default gen_ch=0, kept
        self.delay_auto()

        # -pi/2 on stor_A with the advanced phase
        for _ in range(pi_frac_A // 2):
            _play(self, ch_A, name_A, advance_phase_A, sync_us if buffer_hpi else None)
        self.delay_auto()


class StorageSwapStarkPhaseProgram(FloquetProgram):
    """How a Floquet pulse on B shifts the later ds_storage swap on A (v1 docstring; module docstring)."""

    def _play_storage_half_swap(self, stor, phase_deg):
        pi = float(self.cfg.device.storage._ds_storage.get_pi(f"M1-S{stor}"))
        return play_storage_swap(self, stor, pi / 2.0, phase_deg)

    def core_pulses(self):
        stor_A = int(self.cfg.expt.stor_A)
        stor_B = int(self.cfg.expt.stor_B)
        swap_stors = [stor_A, stor_B]
        phase_offsets = [0.0, 0.0]
        n_pulse_B = int(self.cfg.expt.n_pulse)
        advance_phase = float(self.cfg.expt.advance_phase)

        self._play_storage_half_swap(stor=stor_A, phase_deg=0.0)
        # the weak Floquet pulse and sync gap of spectroscopy; the 180-degree alternation closes the population transfer
        self._play_m1s_frac_train(stor=stor_B, n_frac=2 * n_pulse_B, phase_offsets=phase_offsets,
                                  swap_stors=swap_stors, logical_phase_deg=0.0, logical_phase_step_deg=180.0,
                                  update_phases=False, label="phase calibration: alternating B train")
        self._play_storage_half_swap(stor=stor_A, phase_deg=2.0 * n_pulse_B * advance_phase)
        self.delay_auto()


class SidebandStarkAmplificationModifiedProgram_newold(FloquetProgram):
    """v1's _newold variant: see the module docstring."""

    def core_pulses(self):
        e = self.cfg.expt
        i_storA, i_storB = e.stor_A - 1, e.stor_B - 1
        ch_A, ch_B = self.m1s_kwargs[i_storA]["ch"], self.m1s_kwargs[i_storB]["ch"]
        name_A, name_B = _declared_m1s(self, i_storA), _declared_m1s(self, i_storB)
        n_pulse_B = e.n_pulse
        pi_frac_A = self.m1s_pi_fracs[i_storA]

        for _ in range(pi_frac_A // 2):
            _play(self, ch_A, name_A, 0)
        self.delay_auto()

        for _ in range(n_pulse_B):
            for phase in (0, 180):
                _play(self, ch_B, name_B, self.deg2reg(phase, gen_ch=ch_B), NEWOLD_SYNC_V1_CYCLES / HW.V1_TPROC_MHZ)
        advance_phase_A = self.deg2reg(2 * n_pulse_B * e.advance_phase, gen_ch=ch_A)

        for _ in range(pi_frac_A // 2):
            _play(self, ch_A, name_A, advance_phase_A)
        # v1: no sync here
