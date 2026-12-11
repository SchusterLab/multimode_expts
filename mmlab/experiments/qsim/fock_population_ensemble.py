"""One Fock preparation per disorder realization, with a data-memory frequency table, on tProc v2. v1:
experiments/qsim/fock_population_ensemble.py (the data flow is in its docstring).

What is v1's, unchanged: validate_ensemble_config, the Experiment (acquire sets reps to the table length; shape_data
adds the table, the realization index of every shot, the cycle time and the per-shot labels; analyze). The program is
rewritten on the v2 FockPrepHeraldProgram and the v2 Floquet hardware loop.

How it runs (v1's design, v2 means)
-----------------------------------
* The table: one row per realization, one column per storage of swap_stors, each entry the frequency word of that
  storage's Floquet pulse detuned by the row's detuning (MHz): freq2reg(calibrated freq + detuning) on the pulse's
  generator. It is the program's data memory (compile_datamem; qick loads it with the program), rows from
  `disorder_dmem_address`. v1 uploaded it in config_all with load_mem.
* The row pointer: v1 kept it in a register set once before the shot loop. Here it is word 0 of data memory
  (initialised to disorder_dmem_address with the table), so that it takes no data register: each shot copies it to
  the scratch register, reads its row into one frequency register per storage, and writes the advanced pointer back.
  Shot k therefore plays row k, in saved order, as v1. reps = the number of rows, rounds = 1 (v1).
* Per shot, as v1: read the row; prepare the occupation (with the prep heralds of FockPrepHeraldProgram); set the
  phase registers to their first values (v1 _floquet_cycle_phases from a zero ledger); sync; floquet_cycle cycles
  in a tProc loop, each pulse sent from the waveform registers with its phase register AND its frequency register
  written in (v1: the register bank's frequency register), the phase stepped after each pulse.

Limits (pinned config; tests/labdev/test_port_fock.py)
--------------------------------------------------------
* Data memory: 16384 words; the table needs rows x storages words after disorder_dmem_address (500 rows of 4
  storages, the notebook's ensemble, take 2000).
* Data registers (16): reps, qsim_read, scratch, the loop counter, and per storage a frequency, a phase and a step
  register: 4 storages use all 16. With 5 or more storages the step goes through the scratch register (one more
  instruction per pulse; FLOQUET_RESERVED_DREGS tells the Floquet loop about the frequency registers).
* Timing: 5 instructions per pulse (read wmem, write phase, write frequency, port write, step). With the notebook
  settings (4 storages, scramble_sync_cycles 2: a 23-tick slot against 20 ticks in the cost model, plus the loop's
  TIME, TEST and JUMP every 2 cycles) the tProc keeps ahead; at sync 1 (22-tick slot) it falls behind in the model
  over long trains, and FloquetProgram warns.
* floquet_cycle up to 2**23 (the hardware loop); the program does not grow with it.

Deviations from v1 (and v1 behaviour kept although it looks wrong)
-----------------------------------------------------------------
* disorder_frequency_words (saved by the Experiment) are v2 frequency words of the v2 generators, not v1 register
  values; the detuned frequency is rounded once (v1 added freq2reg(detuning) to the calibrated register: the two
  differ by at most one LSB). Analysis that converts them back must use the v2 soccfg.
* dmem word 0 holds the row pointer (v1: a register); v1's checks are kept (disorder_dmem_address >= 2, the table
  must fit dmem), although v2 keeps its shot counter in a special register, not in data memory.
* Kept from v1: the ensemble needs floquet_hardware_loop and preload_flattop Floquet rows (v2 would play any row);
  palindrome_scramble is refused; cfg.expt.detunings is not used by the program (the table holds the detunings); the
  disorder phase offsets are not tracked (the readout does not use them); the train starts after a plain sync.
* Everything in floquet_train.py (cycle 1-3% longer than v1's, sync in v1 cycles) and fock_population.py.
"""
from __future__ import annotations

from copy import deepcopy
from numbers import Integral

import numpy as np
from qick.asm_v2 import AsmInst, ReadWmem, StandardGenManager, WriteReg

from experiments.qsim import fock_population_ensemble as _v1
from experiments.qsim.fock_population_ensemble import validate_ensemble_config  # noqa: F401  (v1's)
from mmlab.base import PhasePulse, int32
from mmlab.experiments.qsim.fock_population import FockPopulationExperiment
from mmlab.experiments.qsim.fock_prep_herald import FockPrepHeraldProgram

POINTER_DMEM_ADDRESS = 0


class FreqPhasePulse(PhasePulse):
    """PhasePulse with the frequency field also replaced at run time from a data register (`freq`)."""

    def expand(self, prog):
        insts = []
        tproc_ch = prog.soccfg['gens'][self.ch]['tproc_ch']
        t_reg = self.t_regs['t']
        imm_time = isinstance(t_reg, Integral)
        if not imm_time:
            insts.append(self.set_timereg(prog, "t"))
        phase = int32(self.phase) if isinstance(self.phase, Integral) else self.phase
        for wave in prog.pulses[self.name].get_wavenames():
            insts.append(ReadWmem(name=wave))
            insts.append(WriteReg(dst="w_phase", src=phase))
            insts.append(WriteReg(dst="w_freq", src=self.freq))
            inst = {'CMD': 'WPORT_WR', 'DST': str(tproc_ch), 'SRC': 'r_wave'}
            if imm_time:
                inst['TIME'] = '@' + str(t_reg)
            insts.append(AsmInst(inst=inst, addr_inc=1))
        return insts


class FockPopulationEnsembleProgram(FockPrepHeraldProgram):
    """Each repetition plays the next disorder realization of the table (module docstring)."""

    def __init__(self, soccfg, cfg, **kw):
        # v1 set reps in initialize(); a v2 program fixes its reps before initialize runs
        n_rows = len(cfg["expt"]["disorder_detunings_mhz"])
        cfg["expt"]["reps"] = n_rows
        kw["reps"] = n_rows
        super().__init__(soccfg, cfg, **kw)

    def initialize(self):
        expt = self.cfg.expt
        detunings = np.asarray(expt.disorder_detunings_mhz, dtype=float)    # (realizations, storages), MHz
        dmem_address = int(expt.get("disorder_dmem_address", 32))
        validate_ensemble_config(self, detunings, dmem_address)
        expt.reps = len(detunings)
        self.cfg.reps = len(detunings)
        expt.rounds = 1
        stors = [int(s) for s in expt.swap_stors]
        self.FLOQUET_RESERVED_DREGS = len(stors)                            # the frequency registers
        super().initialize()
        self.disorder_dmem_address = dmem_address
        self.ensemble_pulse_args = [deepcopy(self.m1s_kwargs[s - 1]) for s in stors]
        self.ensemble_first_phases, self.ensemble_phase_steps = self._floquet_cycle_phases(
            [0.0] * len(stors), stors, expt.get("update_phases", True))
        self.ensemble_freq_regs = [self.add_reg(f"ensemble_freq{k}") for k in range(len(stors))]
        words = np.zeros(detunings.shape, dtype=np.uint32)
        for i, row in enumerate(detunings):
            args = self._detuned_floquet_pulse_args(stors, row)
            words[i] = [int(self.freq2reg(a["freq"], gen_ch=a["ch"])) % 2 ** 32 for a in args]
        self.disorder_frequency_words = words

    def compile_datamem(self):
        """Data memory: word 0 the row pointer, the table from disorder_dmem_address, row by row."""
        table = self.disorder_frequency_words.reshape(-1)
        mem = np.zeros(self.disorder_dmem_address + len(table), dtype=np.uint32)
        mem[POINTER_DMEM_ADDRESS] = self.disorder_dmem_address
        mem[self.disorder_dmem_address:] = table
        return mem.view(np.int32)

    def _read_realization(self):
        """This shot's row into the frequency registers; the pointer advanced in data memory."""
        self.add_reg("scratch", allow_reuse=True)
        self.read_dmem("scratch", POINTER_DMEM_ADDRESS)
        for reg in self.ensemble_freq_regs:
            self.read_dmem(reg, "scratch")
            self.inc_reg("scratch", 1)
        self.write_dmem(POINTER_DMEM_ADDRESS, "scratch")

    def pulse_with_phase(self, ch, name, phase, t=0):
        freq = getattr(self, "_ensemble_freq_of", {}).get(name)
        if freq is None:
            return super().pulse_with_phase(ch, name, phase, t=t)
        if not isinstance(self._gen_mgrs[ch], StandardGenManager):
            raise RuntimeError(f"the ensemble pulses need a standard (non-multiplexed) generator; gen {ch} is "
                               f"{type(self._gen_mgrs[ch]).__name__}")
        self.append_macro(FreqPhasePulse(ch=ch, name=name, t=t, tag=None, phase=phase, freq=freq))

    def core_pulses(self):
        """v1: read the row, prepare, reset the phase registers, sync, the Floquet loop."""
        self._read_realization()
        self._prepare_occupation()
        regs = self._write_floquet_phase_registers(self.ensemble_pulse_args, self.ensemble_first_phases,
                                                   self.ensemble_phase_steps)
        self.delay_auto()
        self.floquet_cycle_us = self.calculate_floquet_cycle_us()
        n = int(self.cfg.expt.floquet_cycle)
        if n:
            names = [self._floquet_pulse(a) for a in self.ensemble_pulse_args]
            self._ensemble_freq_of = dict(zip(names, self.ensemble_freq_regs))
            start = self._begin_train()
            self._hardware_cycle_loop([(nm, a["ch"]) for nm, a in zip(names, self.ensemble_pulse_args)], regs, n)
            self._end_train(start)
            self._ensemble_freq_of = {}


class FockPopulationEnsembleExperiment(_v1.FockPopulationEnsembleExperiment, FockPopulationExperiment):
    """v1's (acquire, shape_data with the table and labels, analyze) on the v2 population Experiment."""

    default_program = FockPopulationEnsembleProgram
