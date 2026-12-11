"""Storage T1, Floquet calibration and the sideband scramble on tProc v2. v1: experiments/qsim/sideband_scramble.py.

Programs (QsimProgram template, mmlab/experiments/qsim/qsim_base.py; only core_pulses differs):
* StorageT1Program: a wait of `wait` us.
* FloquetCalibrationProgram: floquet_cycle times [storA swap at storA_advance_phase * k, sync, storB swap at
  storB_advance_phase * k, sync] (k = 0, 1, ...), the calibrated Floquet rows of storA and storB (m1s_kwargs).
* SidebandScrambleProgram: floquet_cycle cycles over swap_stors (in that order), each swap at its mode's phase,
  frequency + detunings[i] MHz, followed by a sync of 10 v1 tProc cycles; with update_phases each swap advances the
  phases of the other modes by the dataset's phase_from column of (M1-S<other>, M1-S<this>), mod 360.
Each swap is declared once (phase 0) and played with its phase written at run time (MMProgramV2.pulse_with_phase,
the mechanism of floquet_train.py), so any number of cycles needs one waveform-memory entry per mode.
FloquetCalibrationAmplificationExperiment is v1's (acquire loops over n_scramble_cycles and calls the driver, analyze,
display) on the v2 QsimExperiment acquire; like v1 it takes the program from the caller (`program=`).

Deviations from v1 (and v1 behaviour kept although it looks wrong)
-----------------------------------------------------------------
* Those of mmlab/experiments/qsim/qsim_base.py (shot order, feedback timing).
* SidebandScrambleProgram: v1's `sync_all(10)` after each swap is 10 v1 tProc cycles (23.3 ns); here
  delay_auto(10 / 430.08 MHz), rounded to the v2 tick (2.504 ns): 22.5 ns. The cycle is therefore up to a tick per
  swap shorter or longer than v1's; the swap pulses are the same generator cycles. v1's timing check is not run (this
  program never had one).
* Detunings: v1 added freq2reg(detuning) to the frequency register; v2 declares the swap at freq + detuning MHz and
  rounds once (can differ by one frequency LSB).
* Phases: v1 wrote deg2reg(phase) into the phase register; v2 writes the same raw value into the waveform registers
  before the port write (pulse_with_phase; to check on the device with the first Floquet run, docs/labdev/port.md).
* Kept from v1: the phase bookkeeping reads the dataset rows named M1-S<n> whatever storage_man_modes says (the swaps
  themselves use the selected Floquet rows); the phases start at 0 in every program; `update_phases` and
  `floquet_cycle` must be in cfg.expt (no defaults); the disorder phase of a detuned swap is not tracked; StorageT1 and
  FloquetCalibration play their pulses at t='auto' after a sync, as v1's setup_and_pulse after sync_all.
* Kept from v1 (FloquetCalibrationProgram): only storA != storB, both > 0, are accepted (assert).
"""
from __future__ import annotations

from copy import deepcopy

from experiments.qsim import sideband_scramble as _v1
from mmlab import hw as HW
from mmlab.experiments.qsim.qsim_base import QsimExperiment, QsimProgram

SCRAMBLE_SYNC_V1_CYCLES = 10      # v1 sync_all(10) after each scramble swap


class StorageT1Program(QsimProgram):
    """T1: just a wait (v1)."""

    def core_pulses(self):
        self.delay_auto(float(self.cfg.expt.wait))


class _PhasedSwaps(QsimProgram):
    """Declare a Floquet row once at phase 0 and play it at a run-time phase (degrees)."""

    def _swap_pulse(self, pulse_args: dict) -> str:
        key = ("swap", pulse_args["ch"], pulse_args["style"], pulse_args["envelope"],
               round(float(pulse_args["freq"]), 9), float(pulse_args["gain"]),
               round(float(pulse_args.get("length", -1)), 9))
        if key not in self._envs:
            kw = dict(pulse_args)
            kw["phase"] = 0
            self._envs[key] = self.add_m1s_pulse(kw, name=self._name(f"swap{pulse_args['ch']}"))
        return self._envs[key]

    def _play_swap(self, pulse_args: dict, phase_deg: float):
        ch = pulse_args["ch"]
        self.pulse_with_phase(ch, self._swap_pulse(pulse_args), int(self.deg2reg(phase_deg, gen_ch=ch)), t="auto")


class FloquetCalibrationProgram(_PhasedSwaps):
    """Alternating storA / storB swaps with linearly advancing phases (v1)."""

    def core_pulses(self):
        e = self.cfg.expt
        storA, storB = e.storA, e.storB
        assert storA != storB, "storA and storB modes must be different for this calibration for now"
        assert storA > 0 and storB > 0, "storA and storB must be storage modes, not M1"
        storA_args = deepcopy(self.m1s_kwargs[storA - 1])
        storB_args = deepcopy(self.m1s_kwargs[storB - 1])
        for kk in range(e.floquet_cycle):
            self._play_swap(storA_args, e.storA_advance_phase * kk)
            self.delay_auto()
            self._play_swap(storB_args, e.storB_advance_phase * kk)
            self.delay_auto()


class SidebandScrambleProgram(_PhasedSwaps):
    """Scramble photons with fractional beam splitters (v1 docstring: swap_stors, detunings, update_phases,
    floquet_cycle)."""

    def core_pulses(self):
        e = self.cfg.expt
        swap_stors = e.swap_stors
        if "detunings" in e and e.detunings:
            detunings = e.detunings
        else:
            detunings = [0.0] * len(swap_stors)
        assert len(detunings) == len(swap_stors), "length of detunings doesn't match that of swap_stors"
        update_phases = e.update_phases
        swap_stor_phases = [0.0] * len(swap_stors)

        all_pulse_args = []
        for i_stor, stor in enumerate(swap_stors):
            pulse_args = deepcopy(self.m1s_kwargs[stor - 1])
            pulse_args["freq"] = pulse_args["freq"] + float(detunings[i_stor])
            all_pulse_args.append(pulse_args)

        sync_us = SCRAMBLE_SYNC_V1_CYCLES / HW.V1_TPROC_MHZ
        self.delay_auto()
        if e.get("debug", False):
            print(all_pulse_args)
        for kk in range(e.floquet_cycle):
            for i_stor, stor in enumerate(swap_stors):
                self._play_swap(all_pulse_args[i_stor], swap_stor_phases[i_stor])
                self.delay_auto(sync_us)
                if update_phases:
                    for j_stor, stor_B in enumerate(swap_stors):
                        if stor_B != stor:
                            swap_stor_phases[j_stor] += self.swap_ds.get_phase_from(f"M1-S{stor_B}", f"M1-S{stor}")
                            swap_stor_phases[j_stor] = swap_stor_phases[j_stor] % 360
        self.delay_auto()


class FloquetCalibrationAmplificationExperiment(_v1.FloquetCalibrationAmplificationExperiment, QsimExperiment):
    """v1's error amplification over n_scramble_cycles (acquire, analyze, display) on the v2 driver."""
