"""The Floquet train on tProc v2. v1: experiments/qsim/floquet_train.py (FloquetProgram).

FloquetProgram is the v2 QsimProgram plus the v1 Floquet playback, with the v1 method names, arguments and ledger
contract: a train is played against the caller's phase ledger (a list of degrees, one per mode of swap_stors), each
pulse at the ledger's phase of its mode, the ledger advanced after every pulse from the Floquet dataset's
phase_from_* columns (experiments/qsim/floquet_phase_frame.py, used as is). Load, scramble and read share the ledger.
v1 has no Experiment class in this module (its subclasses have theirs); there is none here either.

Methods (as v1; the pure ledger arithmetic is v1's own functions, borrowed, not copied):
  calculate_floquet_cycle_us(swap_stors)             the scheduled cycle, on the v2 clocks (below)
  _play_scramble_with_phase_offsets(phase_offsets, swap_stors, disorder_phase_offsets)
                                                     floquet_cycle cycles; software loop or floquet_hardware_loop
  _play_floquet_software_loop(...), _play_floquet_hardware_loop(...)
  _play_m1s_frac_train(stor, n_frac, phase_offsets, swap_stors, ...)   n_frac fractional pulses of one mode
  _play_closed_floquet_cycle_pairs(n_cycle_pair, phase_offsets, swap_stors, extra_forward)
  _floquet_cycle_phases, _advance_phase_offsets, _accumulate_scramble_phases, _check_scramble_ledgers,
  _scramble_detunings, _mod360                       v1's (pure)
  _detuned_floquet_pulse_args(swap_stors, detunings) copies of m1s_kwargs with freq + detuning (MHz)
  _write_floquet_phase_registers(...)                v2: the data registers of the hardware loop

How the per-pulse phases are played (the design choice)
-------------------------------------------------------
v1 wrote each pulse's phase register before the pulse. v2 pulses are entries of waveform memory (wmem), declared
once with fixed parameters, so a phase per pulse would need one wmem entry per pulse: 1600 for 400 cycles of 4
modes, and wmem has 1024 entries (soccfg wmem_size). qick's own phase sweep (QickSweep1D on a loop) steps the wmem
entry by trunc(span / (n - 1)) raw units, which is not v1's arithmetic. So the v1 mechanism is kept instead:
one pulse per mode is declared at phase 0, and every time it plays, the tProc copies its wmem word into the waveform
registers, writes the phase field, and sends the registers to the generator (`MMProgramV2.pulse_with_phase`,
mmlab/base.py: REG_WR r_wave <- wmem, REG_WR w_phase <- phase, WPORT_WR <- r_wave). Exact, both paths:

* software loop (v1 default; every MBR job): Python keeps the float ledger exactly as v1 and each pulse gets the
  immediate self.deg2reg(mod360(ledger)) -- v1's register value, computed by v1's code path, for every cycle.
* floquet_hardware_loop: a tProc loop over cycles. As v1: cycle 0's phases and the constant per-cycle step are
  computed in Python (v1 _floquet_cycle_phases), each mode's phase sits in a data register initialised to
  deg2reg(first phase) and incremented by deg2reg(step) after each pulse. 32-bit register addition wraps mod 2**32
  as v1's `math` did, and the phase field is the full 32-bit register (b_phase 32 on these generators), so pulse k
  plays (deg2reg(first) + k * deg2reg(step)) mod 2**32, v1's value (the tests check that the wrap happens); the
  Python ledger then advances by floquet_cycle * step (mod 360), as v1. One loop iteration plays
  k = ceil(8 / modes) cycles (the loop test and jump are paid once per 8 or more pulses); the floquet_cycle mod k
  cycles left over follow the loop with the same registers.
* _play_m1s_frac_train: the same two paths (phase mod360(first + k * step) per pulse in software; first + k * step
  in registers in hardware), as v1. _play_closed_floquet_cycle_pairs: software only, as v1.
Pulse times: a train's pulses are scheduled at their slot offsets (pulse + sync each, the times a delay_auto(sync)
after every pulse gives) with one reference step at the end of the train (software) or of the loop iteration
(hardware), which saves an instruction per pulse.

Limits (instructions per pulse; arb = gauss or preload_flattop rows, one waveform; flat_top three):
* software loop: arb 3 (read wmem, write phase, port write), flat_top 9; one TIME per train. pmem is 16384 words
  (v1 32768); a qsim shot without the train uses about 100-400. About 5000 arb pulses fit (tested: 2000 cycles of
  2 modes compile, 2800 do not), e.g. 1250 cycles of 4 modes; flat_top about 1700 pulses. Over that qick refuses to
  compile ("compiled program uses ... words of pmem"): use floquet_hardware_loop. The measured jobs fit: the traces
  of measurement_notebooks/guan/20261122_ham_tomo_dimer_0p25mA.py go to 396 cycles x 2 modes and 198 x 4 (792
  pulses, about 2500 words).
* hardware loop: per pulse arb 4 (read wmem, write phase, port write, step) or 5 when the step goes through the
  scratch register, flat_top 10 or 11; per loop iteration TIME, TEST, JUMP. floquet_cycle up to 2**23 (the loop
  test takes a 24-bit immediate); program memory does not grow with it. Data registers (tProc v2: 16, of which
  reps and each sweep loop take one): a phase register per mode, a step register per mode while 2 x modes fits in
  the registers left (16 - loops - 3; 4 modes yes, 7 no: then the step is written to "scratch" before each add), a
  counter.
* wmem: one entry per mode per distinct (detuned) pulse: 1 for arb rows, 3 for flat_top, whatever the cycle count.

Does the tProc keep ahead? mmlab/floquet_timing.py runs the compiled program through a conservative cost model
(10 ns per instruction, 20 ns more per taken jump; qick 0.2.450 has no instruction timing of its own) and
FloquetProgram warns after compiling (`check_tproc_timing`, default True) if a pulse of a train would be issued
after its time, as v1 warned. Pinned config (preload_flattop, 21-cycle pulses, 52.6 ns): a slot is 22 ticks at sync
1, 23 at sync 2, 30 at sync 10. In the model the software loop needs 12 ticks per pulse and the hardware loop 16
(plus 12 ticks for TIME, TEST and JUMP and 8 for the taken jump per loop iteration), so both gain lead during the train; in a shot with active reset, the herald and the
encoder before the train (the MBR jobs; tests/labdev/test_port_floquet.py) the smallest lead is 3.2 us for 2, 4 and 7
modes, sync 1, 2 and 10, 400 cycles, either loop. With 9-cycle pulses (7.5 ns plateau) and sync 1 both loops fall
behind in the model, as v1's check reported for that case; at one instruction per core clock (the nominal
pipeline) the hardware loop keeps ahead there too. v2 shots start with no lead: qick's final wait_auto() idles the
tProc through the relax delay (v1 ran ahead through it), so the check judges the trains only (between labels), with
the lead built up before a train carried into it. The check fast-forwards long loops, so its count of late
pulses is a lower bound; whether any pulse is late is exact within the model.

Deviations from v1 (and v1 behaviour kept although it looks wrong)
-----------------------------------------------------------------
* Clocks: the sync between pulses, scramble_sync_cycles, is in v1 tProc cycles (430.08 MHz) and becomes
  delay_auto(n / 430.08 MHz), rounded with the pulse to v2 ticks (399.36 MHz): 1 -> 1 tick (2.50 ns, v1 2.33 ns),
  2 -> 2 (5.01, v1 4.65), 10 -> 9 (22.5, v1 23.3). v1 truncated pulse + sync to its tProc cycle; v2 rounds. The
  pulse lengths are the same generator cycles (399.36 MHz on gens 0-3 in both images).
* THE CYCLE IS LONGER THAN v1's. v1's slot was int(pulse in v1 cycles + sync) v1 cycles: on the pinned config a
  21-cycle pulse is 22.6 v1 cycles, so sync 1 gave 23 v1 cycles (53.5 ns: the truncation left 0.9 ns of gap, not
  2.3). v2 plays pulse + sync rounded to its tick: 22 ticks (55.1 ns). v1's 53.5 ns is 21.36 v2 ticks, not
  representable (21 ticks is no gap at all). Cycle time v2 / v1 on the pinned config: +3.0% at sync 1, +3.2% at
  sync 2, +1.0% at sync 10 (2 or 4 modes). The swap pulses themselves are the same generator cycles; only the gaps
  differ. Quantities measured per cycle on v1 (couplings from pi_frac and the cycle time, StarkCal's
  final_analyzer_phase_per_cycle_deg, the phase_from_* columns if they include idle time) need checking on v2.
  calculate_floquet_cycle_us gives the v2 scheduled cycle (what the program plays), and the disorder phase
  (detunings x elapsed time) uses it. experiments/floquet_timing.py (the offline resolver of saved jobs) knows
  only v1 clocks: v2 jobs must record their cycle time (`prog.floquet_cycle_us`), not resolve it with that module.
* Detunings: v1 added freq2reg(detuning) to the frequency register; v2 declares the pulse at freq + detuning MHz
  and rounds once. The two can differ by one frequency LSB (1.5 Hz).
* deg2reg: the register values are this environment's qick deg2reg (0.2.450: round to nearest). pippin's v1 qick
  (0.2.291) is not installed here to compare; if it truncates, v1 values differ by one LSB (8e-8 degrees).
* No register banks: v1's preload_flattop register bank (raw `set`, six registers per pulse, page search) existed
  to save v1 instructions; a v2 pulse is one port write from wmem, so preload_flattop rows need no base work.
  The v1 checks that came with it (page 0, full-speed generator, scratch registers per page) are replaced by v2's:
  the generator must be a standard (non-multiplexed) one; qick refuses programs that use more than 16 data
  registers.
* The phase is written into the waveform registers, not into wmem, and the port is written from the registers
  (WPORT_WR r_wave): an instruction the assembler supports and qick's own macros do not use. To check on the
  device with the first Floquet run (docs/labdev/port.md, list of measurements).
* The timing check runs on the compiled program once (one warning per program, over all its trains), not per train;
  its cost model is an estimate (mmlab/floquet_timing.py), v1's was read from the v1 firmware source.
* _play_m1s_frac_train starts after a delay_auto() (all lines idle). v1's preload_flattop rows required that
  (raw `set` after sync_all); its flat_top / gauss rows started at t='auto' on their line, which differs only if
  another line was still playing.
* Kept from v1: the hardware loop refuses palindrome_scramble; _play_closed_floquet_cycle_pairs reads
  cfg.expt.zero_floquet_gain without a default (KeyError when absent, as v1's AttributeError); the hardware loop
  accumulates the rounded step in integers, so its phases can differ from the software loop's by a few LSB after
  many cycles (as in v1); `floquet_waveform` in cfg.expt is not read by the program (only by the offline resolver),
  as v1.
"""
from __future__ import annotations

from copy import deepcopy

from experiments.qsim import floquet_train as _v1
from experiments.qsim.floquet_phase_frame import detuning_phase_deg
from mmlab import hw as HW
from mmlab.base import int32
from mmlab.floquet_timing import warn_if_tproc_falls_behind
from mmlab.experiments.qsim.qsim_base import QsimProgram
from qick.asm_v2 import AsmInst, Macro, WriteLabel

_V1 = _v1.FloquetProgram


class FloquetProgram(QsimProgram):
    """The qsim template with the Floquet playback: see the module docstring."""

    def __init__(self, soccfg, cfg, **kw):
        self._floquet_trains: list[tuple[str, str]] = []
        super().__init__(soccfg, cfg, **kw)
        self.timeline = None
        if self.cfg.expt.get("check_tproc_timing", True) and self._floquet_trains:
            self.timeline = warn_if_tproc_falls_behind(self, f"{type(self).__name__} Floquet trains",
                                                       ranges=self._floquet_trains)

    # ---- v1's pure ledger arithmetic ---------------------------------------------------------------------------
    _mod360 = _V1._mod360
    _advance_phase_offsets = _V1._advance_phase_offsets
    _check_scramble_ledgers = staticmethod(_V1._check_scramble_ledgers)
    _scramble_detunings = _V1._scramble_detunings
    _floquet_cycle_phases = _V1._floquet_cycle_phases
    _accumulate_scramble_phases = _V1._accumulate_scramble_phases

    # ---- pulses ------------------------------------------------------------------------------------------------
    def _sync_us(self) -> float:
        """scramble_sync_cycles (v1 tProc cycles) in us."""
        return int(self.cfg.expt.get("scramble_sync_cycles", 10)) / HW.V1_TPROC_MHZ

    def _floquet_pulse(self, pulse_args: dict) -> str:
        """Declare (once per distinct arguments) the pulse of m1s_kwargs-style arguments at phase 0 -> its name."""
        key = ("floquet", pulse_args["ch"], pulse_args["style"], pulse_args["envelope"],
               round(float(pulse_args["freq"]), 9), float(pulse_args["gain"]),
               round(float(pulse_args.get("length", -1)), 9))
        if key not in self._envs:
            kw = dict(pulse_args)
            kw["phase"] = 0
            self._envs[key] = self.add_m1s_pulse(kw, name=self._name(f"floquet{pulse_args['ch']}"))
        return self._envs[key]

    def _slot_ticks(self, name: str) -> int:
        """tProc ticks from one Floquet pulse's start to the next: what v1's pulse + sync_all(scramble_sync_cycles)
        is on the v2 timeline (delay_auto(sync) after the pulse: pulse + sync, rounded to a tick)."""
        pulse = self.pulses[name]
        ch = pulse.gen_chs[0]
        cycles = sum(int(self._get_wave(w)["length"]) for w in pulse.get_wavenames())   # before qick steps sweeps
        return int(self.us2cycles(self.cycles2us(cycles, gen_ch=ch) + self._sync_us()))

    def _play_sequence(self, entries):
        """Play [(pulse name, gen, phase)] back to back, each one slot after the previous (pulse + sync, as v1's
        pulse; sync_all(sync)), with one reference-time step at the end. Same times as a delay_auto(sync) after
        each pulse, one TIME instruction instead of one per pulse."""
        t = 0
        for name, ch, phase in entries:
            self.pulse_with_phase(ch, name, phase, t=self.cycles2us(t))
            t += self._slot_ticks(name)
        if entries:
            self.delay(self.cycles2us(t))

    def _begin_train(self):
        start = self._name("FLOQUET_TRAIN")
        self.label(start)
        return start

    def _end_train(self, start):
        end = self._name("FLOQUET_TRAIN_END")
        self.label(end)
        self._floquet_trains.append((start, end))

    def _pulse_length_us(self, i: int) -> float:
        """Length of the Floquet pulse of row i (0-based), as qick plays it (envelope and plateau in generator cycles)."""
        ch, spc = self.m1s_ch[i], int(self.soccfg["gens"][self.m1s_ch[i]]["samps_per_clk"])
        n_env = len(self._gen_mgrs[ch].envelopes[self.m1s_envelope[i]]["data"]) // spc
        if self.m1s_style[i] == "flat_top":
            cycles = 2 * (n_env // 2) + self.us2cycles(self.m1s_length[i], gen_ch=ch)
        else:
            cycles = n_env
        return self.cycles2us(cycles, gen_ch=ch)

    def calculate_floquet_cycle_us(self, swap_stors=None):
        """Scheduled duration of one cycle on the v2 timeline: per pulse, the pulse plus the sync rounded to tProc
        ticks (v1: truncated to 430.08 MHz cycles)."""
        if swap_stors is None:
            swap_stors = self.cfg.expt.swap_stors
        sync = self._sync_us()
        ticks = sum(self.us2cycles(self._pulse_length_us(stor - 1) + sync) for stor in swap_stors)
        return self.cycles2us(ticks)

    def _detuned_floquet_pulse_args(self, swap_stors, detunings):
        """-> copies of the calibrated pulse arguments, with the detunings (MHz) added."""
        out = []
        for stor, detuning_MHz in zip(swap_stors, detunings):
            a = deepcopy(self.m1s_kwargs[stor - 1])
            a["freq"] = a["freq"] + float(detuning_MHz)
            out.append(a)
        return out

    def _phase_reg(self, phase_deg: float, ch: int) -> int:
        return int(self.deg2reg(phase_deg, gen_ch=ch))

    # ---- hardware loop ------------------------------------------------------------------------------------------
    def _write_floquet_phase_registers(self, all_pulse_args, first_cycle_phases, phase_step_per_cycle):
        """v2: per pulse of the cycle a data register initialised to deg2reg(first phase), and the step: a data
        register holding deg2reg(step) when the registers allow (one instruction per step), else the raw step,
        which IncReg adds through qick's scratch register (two). -> [(phase register, step register or raw step)]."""
        n = len(all_pulse_args)
        free = (int(self.tproccfg["dreg_qty"]) - (len(self.loops) + 3)    # loops, scratch, qsim_read, counter
                - self.FLOQUET_RESERVED_DREGS)                             # a subclass's own registers
        step_regs = 2 * n <= free
        regs = []
        for k, (args, first, step) in enumerate(zip(all_pulse_args, first_cycle_phases, phase_step_per_cycle)):
            reg = self.add_reg(f"floquet_phase{k}", allow_reuse=True)
            self.write_reg(reg, int32(self._phase_reg(first, args["ch"])))
            raw_step = int32(self._phase_reg(step, args["ch"]))
            if step_regs:
                sreg = self.add_reg(f"floquet_step{k}", allow_reuse=True)
                self.write_reg(sreg, raw_step)
                regs.append((reg, sreg))
            else:
                regs.append((reg, raw_step))
        return regs

    PULSES_PER_ITERATION = 8
    FLOQUET_RESERVED_DREGS = 0    # data registers a subclass keeps for itself (not counted as free for step registers)

    def _hardware_cycle_loop(self, pulses, regs, n: int):
        """n cycles in a tProc loop: each pulse at its register's phase, the register stepped after the pulse (v1:
        mathi phase <- register; pulse; math register += step; sync_all). One loop iteration plays
        k = ceil(PULSES_PER_ITERATION / pulses per cycle) cycles, so the loop test and the taken jump are paid once
        per k cycles; the n mod k cycles left over are played after the loop, with the same registers. The counter
        register is shared by all Floquet loops (they do not nest); s15 holds the loop address for the whole loop
        (nothing in the body jumps). Per iteration: the pulses, one TIME, TEST, JUMP."""
        if not 1 <= n <= 2 ** 23:
            raise ValueError(f"a Floquet hardware loop runs 1 .. 2**23 cycles; got {n}")
        k = min(n, -(-self.PULSES_PER_ITERATION // len(pulses)))
        iterations, rest = divmod(n, k)

        def cycles(count):
            t = 0
            for _ in range(count):
                for (name, ch), (reg, step) in zip(pulses, regs):
                    self.pulse_with_phase(ch, name, reg, t=self.cycles2us(t))
                    self.inc_reg(reg, step)
                    t += self._slot_ticks(name)
            self.delay(self.cycles2us(t))

        counter = self.add_reg("floquet_count", allow_reuse=True)
        label = self._name("FLOQUET_LOOP")
        self.write_reg(counter, 0)
        self.append_macro(WriteLabel(label=label))
        self.label(label)
        cycles(k)
        self.append_macro(_LoopTest(counter=counter, n=iterations))
        self.append_macro(_LoopJump(counter=counter))
        if rest:
            cycles(rest)

    # ---- trains --------------------------------------------------------------------------------------------------
    def _play_scramble_with_phase_offsets(self, phase_offsets, swap_stors, disorder_phase_offsets=None):
        """Play floquet_cycle cycles of the ordered Floquet train against the caller's ledger (v1 docstring)."""
        ecfg = self.cfg.expt
        swap_stors = list(swap_stors)
        if disorder_phase_offsets is None:
            disorder_phase_offsets = [0.0] * len(swap_stors)
        self._check_scramble_ledgers(phase_offsets, swap_stors, disorder_phase_offsets)
        detunings = self._scramble_detunings(swap_stors)

        update_phases = ecfg.get("update_phases", True)
        scramble_sync_cycles = int(ecfg.get("scramble_sync_cycles", 10))
        palindrome_scramble = bool(ecfg.get("palindrome_scramble", False))
        floquet_hardware_loop = bool(ecfg.get("floquet_hardware_loop", False))
        floquet_cycle = int(ecfg.floquet_cycle)
        if floquet_cycle < 0:
            raise ValueError("floquet_cycle must be non-negative")
        if floquet_hardware_loop and palindrome_scramble:
            raise ValueError("floquet_hardware_loop does not support palindrome_scramble")

        all_pulse_args = self._detuned_floquet_pulse_args(swap_stors, detunings)
        self.floquet_cycle_us = self.calculate_floquet_cycle_us(swap_stors)
        scramble_elapsed_us = floquet_cycle * self.floquet_cycle_us

        self.delay_auto()
        if ecfg.get("debug", False):
            print("[Floquet] initial phase_offsets:", phase_offsets)
            print("[Floquet] initial disorder_phase_offsets:", disorder_phase_offsets)
            print("[Floquet] detunings MHz:", detunings, "sync cycles:", scramble_sync_cycles,
                  "palindrome:", palindrome_scramble, "hardware loop:", floquet_hardware_loop)
            print("[Floquet] scramble elapsed us:", scramble_elapsed_us)

        if floquet_hardware_loop and floquet_cycle > 0 and swap_stors:
            self._play_floquet_hardware_loop(all_pulse_args, phase_offsets, swap_stors, floquet_cycle,
                                             update_phases, scramble_sync_cycles)
        else:
            self._play_floquet_software_loop(all_pulse_args, phase_offsets, swap_stors, floquet_cycle,
                                             update_phases, scramble_sync_cycles, palindrome_scramble)

        for j_stor, detuning_MHz in enumerate(detunings):
            disorder_phase_offsets[j_stor] = self._mod360(
                disorder_phase_offsets[j_stor] + detuning_phase_deg(detuning_MHz, scramble_elapsed_us))
        if ecfg.get("debug", False):
            print("[Floquet] final phase_offsets:", phase_offsets)
            print("[Floquet] final disorder_phase_offsets:", disorder_phase_offsets)
        self.delay_auto()

    def _play_floquet_software_loop(self, all_pulse_args, phase_offsets, swap_stors, floquet_cycle,
                                    update_phases, scramble_sync_cycles, palindrome_scramble):
        """Emit every pulse of every cycle, each at the ledger's phase (an immediate per pulse)."""
        if floquet_cycle <= 0:
            return
        names = [self._floquet_pulse(a) for a in all_pulse_args]
        forward = list(range(len(swap_stors)))
        reverse = list(reversed(forward))
        entries = []
        for kk in range(floquet_cycle):
            for i_stor in (reverse if (palindrome_scramble and kk % 2) else forward):
                ch = all_pulse_args[i_stor]["ch"]
                entries.append((names[i_stor], ch, self._phase_reg(self._mod360(phase_offsets[i_stor]), ch)))
                if update_phases:
                    self._advance_phase_offsets(phase_offsets=phase_offsets, swap_stors=swap_stors,
                                                pulsed_stor=swap_stors[i_stor])
        start = self._begin_train()
        self._play_sequence(entries)
        self._end_train(start)

    def _play_floquet_hardware_loop(self, all_pulse_args, phase_offsets, swap_stors, floquet_cycle,
                                    update_phases, scramble_sync_cycles):
        """One cycle inside a tProc loop; phases in data registers, stepped after each pulse (module docstring)."""
        first, step = self._floquet_cycle_phases(phase_offsets, swap_stors, update_phases)
        names = [self._floquet_pulse(a) for a in all_pulse_args]
        if self.cfg.expt.get("debug", False):
            for i, stor in enumerate(swap_stors):
                print(f"[Floquet] hardware step={i}, stor={stor}, first_phase_deg={first[i]:.3f}, "
                      f"phase_step_deg={step[i]:.3f}")
        regs = self._write_floquet_phase_registers(all_pulse_args, first, step)
        start = self._begin_train()
        self._hardware_cycle_loop([(n, a["ch"]) for n, a in zip(names, all_pulse_args)], regs, floquet_cycle)
        self._end_train(start)
        for i in range(len(swap_stors)):
            phase_offsets[i] = self._mod360(phase_offsets[i] + floquet_cycle * step[i])

    def _play_m1s_frac_train(self, stor, n_frac, phase_offsets, swap_stors, disorder_phase_offsets=None,
                             logical_phase_deg=0.0, logical_phase_step_deg=0.0, inverse=False, update_phases=True,
                             label=""):
        """n_frac copies of the calibrated fractional M1-S{stor} pulse (v1 docstring: logical phase and step,
        inverse = +180 degrees, the ledger, the disorder phases)."""
        n_frac = int(n_frac)
        if n_frac <= 0:
            return
        idx = swap_stors.index(stor)
        pulse_args = deepcopy(self.m1s_kwargs[stor - 1])
        disorder_phase_deg = 0.0 if disorder_phase_offsets is None else disorder_phase_offsets[idx]
        inverse_phase = 180.0 if inverse else 0.0
        first_phase_deg = self._mod360(phase_offsets[idx] + disorder_phase_deg + logical_phase_deg + inverse_phase)
        phase_step_deg = self._mod360(logical_phase_step_deg)
        hardware_loop = bool(self.cfg.expt.get("floquet_hardware_loop", False))
        if self.cfg.expt.get("debug", False):
            print(f"[Floquet] {label}: stor={stor}, {'inverse' if inverse else 'forward'}, n_frac={n_frac}, "
                  f"phase_deg={first_phase_deg:.3f}, phase_step_deg={phase_step_deg:.3f}, hardware_loop={hardware_loop}")
        ch = pulse_args["ch"]
        name = self._floquet_pulse(pulse_args)
        self.delay_auto()          # v1's raw `set` required a synced timeline; setup_and_pulse(t='auto') started
                                   # after the line's last pulse. Both are the reference after a sync here.
        if hardware_loop:
            regs = self._write_floquet_phase_registers([pulse_args], [first_phase_deg], [phase_step_deg])
            start = self._begin_train()
            self._hardware_cycle_loop([(name, ch)], regs, n_frac)
        else:
            entries = [(name, ch, self._phase_reg(self._mod360(first_phase_deg + kk * phase_step_deg), ch))
                       for kk in range(n_frac)]
            start = self._begin_train()
            self._play_sequence(entries)
        self._end_train(start)
        if update_phases:
            for _ in range(n_frac):
                self._advance_phase_offsets(phase_offsets=phase_offsets, swap_stors=swap_stors, pulsed_stor=stor)

    def _play_closed_floquet_cycle_pairs(self, n_cycle_pair, phase_offsets, swap_stors, extra_forward=False):
        """n_cycle_pair (forward cycle, its adjoint) pairs, then optionally one forward cycle (v1)."""
        update_phases = bool(self.cfg.expt.get("update_phases", True))
        args_by_stor = {stor: deepcopy(self.m1s_kwargs[stor - 1]) for stor in swap_stors}
        if self.cfg.expt.zero_floquet_gain:
            for a in args_by_stor.values():
                a["gain"] = 0
        entries = []

        def play(stor, phase_deg):
            ch = args_by_stor[stor]["ch"]
            entries.append((self._floquet_pulse(args_by_stor[stor]), ch, self._phase_reg(phase_deg, ch)))
            if update_phases:
                self._advance_phase_offsets(phase_offsets=phase_offsets, swap_stors=swap_stors, pulsed_stor=stor)

        for pair_index in range(n_cycle_pair):
            forward_phases = []
            for stor in swap_stors:
                phase_deg = self._mod360(phase_offsets[swap_stors.index(stor)])
                forward_phases.append((stor, phase_deg))
                play(stor, phase_deg)
            # the adjoint: the forward phases in reverse order, + 180 degrees (not recomputed from the ledger, v1)
            for stor, forward_phase_deg in reversed(forward_phases):
                play(stor, self._mod360(forward_phase_deg + 180.0))
            if self.cfg.expt.get("debug", False):
                print("[EntireCyclePhase] pair=", pair_index, "zero Floquet gain=", self.cfg.expt.zero_floquet_gain,
                      "forward phases=", forward_phases)
        if extra_forward:
            for stor in swap_stors:
                play(stor, self._mod360(phase_offsets[swap_stors.index(stor)]))
        self.delay_auto()
        if entries:
            start = self._begin_train()
            self._play_sequence(entries)
            self._end_train(start)
        self.delay_auto()


class _LoopTest(Macro):
    """TEST counter - #(n-1) (qick CloseLoop's test)."""
    def expand(self, prog):
        return [AsmInst(inst={'CMD': 'TEST', 'OP': '%s - #%d' % (prog._get_reg(self.counter), self.n - 1)}, addr_inc=1)]


class _LoopJump(Macro):
    """JUMP s15 if not zero, incrementing the counter (qick CloseLoop's jump)."""
    def expand(self, prog):
        reg = prog._get_reg(self.counter)
        return [AsmInst(inst={'CMD': 'JUMP', 'ADDR': 's15', 'IF': 'NZ', 'WR': '%s op' % reg, 'OP': '%s + #1' % reg},
                        addr_inc=1)]
