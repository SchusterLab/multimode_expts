"""Sequential number readout after one Fock preparation and Floquet evolution, on tProc v2. v1:
experiments/qsim/fock_population_sequential.py (usage, calibration formats and data in its docstring).

What is v1's, unchanged: readout_layout, SequentialMultiparityAnalysisMixin (decode_readouts, analyze_multiparity),
the Experiment's readout_layout / shape_data / analyze / display, and from the program mixin initialize,
readouts_per_shot, multi_parity_readout (the per-mode loop: for each later mode the M1-S<mode> pi swap and a 0.2 us
wait, then that mode's two-bit readout) and measure_wrapper (empty: the last bit's readout ends the shot).
Rewritten in v2 calls: multiparity() and _measure_multiparity_bit(), which set and read v1 registers.

One mode's readout (v1 order and timing):
  bit 0: gate table [hpi 0, wait revival, hpi at phase_second_pulse] (fast: the g0-e0 multiphoton pi/2s, the fast
         revival, the first pi/2's second phase + the Stark phase of the slow revival, as v1) -> readout -> the I
         value kept in a data register -> conditional ge pi (if e) -> 2 us.
  bit 1: hpi at phase 0 -> wait revival/2 -> hpi at a phase chosen at run time: phase_second_pulse (+ the Stark
         phase of revival/2 when fast) if the bit-0 read passes the skip test, else that + cond_sec_phase
         (v1: the phase register written by a conditional jump; v2: the same value written into a data register
         and played with MMProgramV2.pulse_with_phase) -> 10 v1 cycles -> readout; the last mode's readout waits for
         the data and relax_delay, the others reset the qubit (conditional pi, 2 us) as bit 0.

Deviations from v1 (and v1 behaviour kept although it looks wrong)
-----------------------------------------------------------------
* The conditional reset pi and the bit-0 register read use the base's feedback timing (settle 0.10 us, margin
  0.10 us after the readout; docs/labdev/port.md) instead of v1's 0.10 us wait_all.
* Skip test: v1 jumped on I < threshold (phase_second_pulse > 90) or I > threshold; v2 tests I - threshold < 0 or
  >= 0, so the two differ only when I equals the threshold exactly (as qsim_base.multi_parity_readout). The
  readout layout requires phase_second_pulse 180, so only the first case is used.
* The waits (10 v1 cycles = 23.3 ns, revival/2) are rounded to v2 ticks (2.504 ns).
* Kept from v1: the bit-0 Ramsey uses revival_time of man_idx for the fast Stark phase and revival_time_fast for the
  wait; the first pi/2 of bit 1 is the slow (or fast) hpi at phase 0; the swaps of later modes use M1 whatever
  man_mode_no says (FockPopulationProgram refuses man_mode_no != 1 anyway).
* Kept from v1: a later mode's swap brings that storage into M1 while the earlier mode's photons are still in M1 (its
  readout does not empty it); the analysis reads each step's n mod 4 as that mode's.
* Everything in fock_population.py, floquet_train.py and qsim_base.py.

Limits: those of fock_population.py; each mode adds 2 readouts, one swap and two parity Ramseys (about 55 program
words), and the shot's lanes are heralds + 2 x modes.
"""
from __future__ import annotations

from experiments.qsim import fock_population_sequential as _v1
from experiments.qsim.fock_population_sequential import (  # noqa: F401  (v1's helpers are this module's helpers)
    SequentialMultiparityAnalysisMixin,
    readout_layout,
)
from mmlab import hw as HW
from mmlab.base import int32
from mmlab.experiments.qsim.fock_population import FockPopulationExperiment, FockPopulationProgram

BIT1_SYNC_V1_CYCLES = 10          # v1: sync_all(10) after the second pi/2 of bit 1
RESET_WAIT_US = 2.0               # v1: sync_all(us2cycles(2.0)) after the conditional reset


class SequentialMultiparityProgramMixin(_v1.SequentialMultiparityProgramMixin):
    """v1's sequential pulse hooks with the register parts in v2 calls; no Program parent (v1)."""

    READ_REG = "seq_read"         # v1 r_read_q: the I value of the last non-final bit readout
    PHASE_REG = "seq_phase"       # v1 r_cond_phase: the raw phase of the second pi/2 of bit 1

    def multiparity(self, *, name, register_label, man_idx=1, fast=False, final=False):
        """Both Ramsey stages of one mode's two-bit readout (module docstring)."""
        cfg = self.cfg
        second_phase = cfg.expt.get("phase_second_pulse", 180)
        cond_sec_phase = cfg.expt.get("cond_sec_phase", -90)
        revival_time = cfg.device.manipulate.revival_time[man_idx - 1]
        first_phase = second_phase
        transition = ["qubit", "ge"]
        if fast:
            stark_shift = cfg.device.manipulate.revival_stark_shift[man_idx - 1]
            first_phase = (second_phase + 360 * stark_shift * revival_time) % 360
            revival_time = cfg.device.manipulate.revival_time_fast[man_idx - 1]
            transition = ["multiphoton", "g0-e0"]

        # bit 0: parity Ramsey, readout, conditional qubit reset
        gates = [[*transition, "hpi", 0], ["wait", revival_time], [*transition, "hpi", first_phase]]
        creator = self.get_prepulse_creator(gates)
        self.custom_pulse(cfg, creator.pulse.tolist(), prefix=name)
        self._measure_multiparity_bit(register_label + "_bit0")

        # bit 1: half the Ramsey wait, the second phase chosen by the bit-0 read
        wait_time = revival_time / 2
        phase, hpi = second_phase, "hpi_qubit_ge"
        if fast:
            phase = (phase + 360 * stark_shift * wait_time) % 360
            hpi = "hpi_qubit_ge_fast"
        qch = self._ch(self.qubit_chs)
        read = self.add_reg(self.READ_REG, allow_reuse=True)
        reg = self.add_reg(self.PHASE_REG, allow_reuse=True)
        thr = self._threshold_int(cfg.expt.qubits[0])
        self.write_reg(reg, int32(self.deg2reg(phase % 360, gen_ch=qch)))
        keep = self._name(register_label + "_phase")
        self.cond_jump(keep, read, "S" if second_phase > 90 else "NS", "-", thr)   # v1 condj '<' / '>'
        self.write_reg(reg, int32(self.deg2reg((phase + cond_sec_phase) % 360, gen_ch=qch)))
        self.label(keep)
        self.pulse(ch=qch, name=hpi, t=0)                    # v1: set_pulse_registers(phase=0); pulse
        self.delay_auto(float(wait_time))                    # v1: sync_all(); sync_all(us2cycles(wait))
        self.pulse_with_phase(qch, hpi, reg, t=0)            # v1: mathi phase <- r_cond_phase; pulse
        self.delay_auto(BIT1_SYNC_V1_CYCLES / HW.V1_TPROC_MHZ)
        self._measure_multiparity_bit(register_label + "_bit1", final=final)

    def _measure_multiparity_bit(self, register_label, final=False):
        """Readout; then the terminal relaxation (final), or the I value kept, a conditional ge pi and 2 us."""
        q = self.cfg.expt.qubits[0]
        self._readout(q)
        if final:
            self.wait_auto()
            self.delay_auto(float(self.cfg.device.readout.relax_delay[q]))
            return
        read = self.add_reg(self.READ_REG, allow_reuse=True)
        settle, margin = self._settle()
        self.wait_auto(settle)
        self.delay_auto(settle + margin)
        self.read_input(self.adc_ch)
        self.write_reg(read, "s_port_l")                      # v1: read(0, 0, 'lower', r_read_q)
        skip = self._name(register_label)
        self.cond_jump(skip, read, "S", "-", self._threshold_int(q))   # v1: condj(r_read < thr)
        self.pulse(ch=self._ch(self.qubit_chs), name="pi_qubit_ge", t=0)
        self.label(skip)
        self.delay_auto(RESET_WAIT_US)


class FockPopulationSequentialReadoutProgram(SequentialMultiparityProgramMixin, FockPopulationProgram):
    """The sequential hooks on the v2 population program (v1: one Program parent, no diamond)."""


class FockPopulationSequentialReadoutExperiment(_v1.FockPopulationSequentialReadoutExperiment,
                                                FockPopulationExperiment):
    """v1's (readout-step axis, sequential decoder and analysis) on the v2 population Experiment."""

    default_program = FockPopulationSequentialReadoutProgram

