"""Does the tProc v2 keep ahead of the pulses? A timeline check for compiled v2 programs.

v1 counterpart: experiments/floquet_instruction_timing.py (tProc v1, clock counts read from the v1 firmware source).

Why
---
The tProc does not play pulses: a timed instruction (WPORT_WR, TRIG, DPORT_WR) puts "play this at time T" into the
timed FIFO of its output port, and the port plays it when the clock reaches T. If the instructions before a pulse
take longer than the time the program leaves for them, the entry reaches the FIFO after T and the pulse starts late.
A Floquet train of short pulses with a short sync is where that can happen.

What it does
------------
`simulate(prog)` runs the compiled program (`prog.prog_list`, `prog.labels`, the waveform memory) through a small
model of the tProc v2: registers, TEST flags, jumps and loops, the reference time (TIME inc_ref), WAIT, the waveform
registers (REG_WR r_wave <- wmem, WMEM_WR, WPORT_WR from wmem or r_wave), the data memory (the program's
compile_datamem; REG_WR from dmem, DMEM_WR). For every timed output it records the
scheduled time (reference + time field) and the time the tProc issues it under a cost model, and keeps the waveform
word each pulse was sent with. `check_timeline(prog)` returns a `TimelineReport` (feasible or not, the smallest
lead, the late outputs, memory use); `warn_if_tproc_falls_behind(prog)` warns as v1 did. Tests use
`simulate(...).outputs` as the record of the played pulses (frequency, phase, gain, length of each).

The outer loops of AveragerProgramV2 (reps and add_loop) run `outer_iterations` times (default 2: the first shot and
one after a relax delay); every loop inside the body runs fully. A jump that depends on readout data is taken as not
taken (the conditional pulses play, which costs more instructions).

The cost model (an estimate, not qick's data)
---------------------------------------------
qick 0.2.450 has no instruction timing for the tProc v2: its compile-time checks are about the timeline only
(overlapping pulses, readout windows), and the pip package carries no firmware source to read clock counts from, as
v1's check did. So the model is a conservative estimate:

* the tProc v2 (qick_processor rev 27) is a pipelined core at f_core = 199.68 MHz (soccfg `f_core`; the timeline runs
  at f_time = 399.36 MHz, two time ticks per core clock). A pipelined core retires about one instruction per core
  clock. The model charges CORE_CLOCKS_PER_INSTRUCTION = 2 core clocks (10.0 ns) for every instruction, i.e. a
  stall on every instruction;
* a taken jump refills the pipeline: TAKEN_JUMP_EXTRA_CORE_CLOCKS = 4 more;
* WAIT ends WAIT_EXIT_CORE_CLOCKS = 4 core clocks after the time it waits for;
* an output is on time if it is issued at least MIN_LEAD_TICKS (0) before its scheduled time; the FIFO of a port holds
  `fifo_depth` (512, soccfg) entries; when it is full the tProc stalls until the oldest entry plays.

Per instruction this is 10 ns; v1 instructions took 2 to 6 clocks of 430.08 MHz (4.7 to 14 ns) on a core that was
not pipelined. The constants are module-level so that a measurement on the device (a long Floquet train with a
shrinking sync, looking for the sync at which the train stretches) can replace them; until then a train that passes
here has margin, and one that fails may still be fine on the device.
"""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field

import numpy as np

CORE_CLOCKS_PER_INSTRUCTION = 2.0
TAKEN_JUMP_EXTRA_CORE_CLOCKS = 4.0
WAIT_EXIT_CORE_CLOCKS = 4.0
MIN_LEAD_TICKS = 0.0
MAX_STEPS = 5_000_000
WAVE_FIELDS = ("freq", "phase", "env", "gain", "length", "conf")     # w0 .. w5


def _signed32(v: int) -> int:
    v = int(v) & 0xFFFFFFFF
    return v - (1 << 32) if v & 0x80000000 else v


@dataclass
class TimedOutput:
    kind: str                     # 'wport', 'trig' or 'dport'
    port: int
    scheduled: int                # time ticks from the program start
    issued: float                 # time ticks, cost model
    gen: int | None = None        # generator index, for 'wport'
    wave: dict | None = None      # the waveform word sent (raw register values), for 'wport'
    source: str | None = None     # 'wmem' or 'r_wave'
    index: int = 0                # position in prog_list

    @property
    def lead(self) -> float:
        return self.scheduled - self.issued


@dataclass
class TimelineReport:
    feasible: bool
    min_lead_us: float
    late: list
    outputs: list
    executed_instructions: int
    pmem_words: int
    pmem_size: int
    wmem_words: int
    wmem_size: int
    dregs_used: int
    dreg_qty: int
    costs: dict = field(default_factory=dict)
    ref_at: dict = field(default_factory=dict)       # label -> reference time (ticks) when first reached

    def summary(self) -> str:
        head = "feasible" if self.feasible else f"{len(self.late)} of {len(self.outputs)} timed outputs late"
        return (f"tProc timeline {head}; smallest lead {self.min_lead_us * 1e3:.1f} ns; pmem {self.pmem_words}/"
                f"{self.pmem_size}, wmem {self.wmem_words}/{self.wmem_size}, data registers {self.dregs_used}/"
                f"{self.dreg_qty}; cost model {self.costs}")


def _wmem(prog) -> list[dict]:
    return [{f: int(w[f]) for f in WAVE_FIELDS} for w in prog.waves]


_OPERAND = re.compile(r"^\s*(\S+)\s*(?:([+\-])\s*(\S+))?\s*$")


class _Machine:
    def __init__(self, prog, outer_iterations, costs, fast_forward_after=None):
        self.prog = prog
        self.plist = [i for i in prog.prog_list]
        self.addr2idx = {inst["P_ADDR"]: k for k, inst in enumerate(self.plist)}
        self.labels = {name: int(str(a).lstrip("&")) for name, a in prog.labels.items()}
        tp = prog.tproccfg
        self.ticks_per_core = float(tp["f_time"]) / float(tp["f_core"])
        self.fifo_depth = int(tp.get("fifo_depth", 16))
        self.costs = costs
        self.regs: dict[str, int | None] = {}
        self.flags = None                     # (zero, sign) or None when unknown
        self.wmem = _wmem(prog)
        dmem = (getattr(prog, "binprog", None) or {}).get("dmem")
        self.dmem: dict[int, int] = {} if dmem is None else {k: _signed32(int(v)) for k, v in enumerate(dmem)}
        self.now = 0.0
        self.ref = 0
        self.outputs: list[TimedOutput] = []
        self.queues: dict[tuple, list] = {}
        self.port2gen = {int(g["tproc_ch"]): i for i, g in enumerate(prog.soccfg["gens"]) if "tproc_ch" in g}
        self.outer = {name for name, *_ in getattr(prog, "loops", [])}
        self.outer_iterations = outer_iterations
        self.loop_jumps: dict[str, int] = {}
        self.executed = 0
        self.fast_forward_after = fast_forward_after
        self.iterations: dict[int, list] = {}        # loop jump index -> snapshots at its taken jumps
        self.addr_labels: dict[int, list] = {}
        for name, a in self.labels.items():
            self.addr_labels.setdefault(a, []).append(name)
        self.ref_at: dict[str, int] = {}             # label -> reference time (ticks) when first reached
        self.skipped_iterations = 0

    def fast_forward(self, idx, target):
        """Inner loop of qick's form (TEST rX - #(n-1); JUMP NZ ... rX + 1): after `fast_forward_after` iterations,
        skip all but the last one. Registers that changed by a constant per iteration are advanced by that constant
        times the skipped count (counters, phase registers; mod 2**32); the reference time likewise; the tProc time
        by the larger of its own and the reference's advance, so skipping never adds lead."""
        snaps = self.iterations.setdefault(idx, [])
        snaps.append((self.now, self.ref, {k: v for k, v in self.regs.items() if k.startswith("r") and v is not None}))
        if self.fast_forward_after is None or len(snaps) < self.fast_forward_after:
            return
        test = self.plist[idx - 1] if idx > 0 else {}
        m = re.match(r"^\s*(r\d+)\s*-\s*#(\d+)\s*$", str(test.get("OP", ""))) if test.get("CMD") == "TEST" else None
        if not m or len(snaps) < 2:
            return
        counter, last = m.group(1), int(m.group(2))
        done = self.regs.get(counter)
        if done is None:
            return
        skip = last - done - 1                     # leave the last iteration to run normally
        if skip <= 0:
            return
        (n0, r0, g0), (n1, r1, g1) = snaps[-2], snaps[-1]
        dref, dnow = r1 - r0, n1 - n0
        self.ref += skip * dref
        self.now += skip * max(dnow, dref)
        for k, v in g1.items():
            if k in g0:
                self.regs[k] = _signed32(v + skip * (v - g0[k]))
        self.skipped_iterations += skip
        snaps.clear()

    # ---- registers ----
    def reg_name(self, name: str) -> str:
        return self.prog._get_reg(name) if not name.startswith("#") else name

    def value(self, tok: str):
        tok = tok.strip()
        if tok.startswith("#"):
            return int(tok[1:].lstrip("u"))
        r = self.reg_name(tok)
        if r == "s0":
            return 0
        if r == "s11":                                # s_usr_time: time since the reference
            return int(self.now - self.ref)
        return self.regs.get(r)

    def evaluate(self, op: str):
        m = _OPERAND.match(op)
        if not m:
            return None                                # ASR, AND, ABS ...: not modelled
        a = self.value(m.group(1))
        if m.group(2) is None:
            return a
        b = self.value(m.group(3))
        if a is None or b is None:
            return None
        return _signed32(a + b if m.group(2) == "+" else a - b)

    def write(self, dst: str, v):
        r = self.reg_name(dst)
        if r == "r_wave":
            return
        self.regs[r] = None if v is None else _signed32(v)

    def wave_regs(self) -> dict:
        return {f: (None if self.regs.get(f"w{k}") is None else self.regs[f"w{k}"] & 0xFFFFFFFF)
                for k, f in enumerate(WAVE_FIELDS)}

    def dmem_addr(self, tok: str):
        """'&12', '[&12]', '&r3' or '[&r3]' -> the data-memory address, or None when unknown."""
        tok = str(tok).strip().strip("[]").lstrip("&")
        if tok.lstrip("-").isdigit():
            return int(tok)
        v = self.value(tok)
        return None if v is None else int(v)

    # ---- time ----
    def spend(self, core_clocks: float):
        self.now += core_clocks * self.ticks_per_core

    def timed(self, kind, port, t, idx, wave=None, source=None):
        sched = self.ref + int(t)
        q = self.queues.setdefault((kind, port), [])
        while q and q[0] <= self.now:
            q.pop(0)
        if len(q) >= self.fifo_depth:                  # FIFO full: the tProc stalls until the oldest entry plays
            self.now = max(self.now, float(q[0]))
            q.pop(0)
        q.append(sched)
        gen = self.port2gen.get(int(port)) if kind == "wport" else None
        self.outputs.append(TimedOutput(kind, int(port), sched, self.now, gen, wave, source, idx))

    def out_time(self, inst):
        if "TIME" in inst:
            return int(str(inst["TIME"]).lstrip("@"))
        v = self.regs.get("s14")
        return 0 if v is None else v

    # ---- run ----
    def jump_target(self, inst, idx):
        if "LABEL" in inst:
            lab = inst["LABEL"]
            if lab == "HERE":
                return idx
            return self.addr2idx[self.labels[lab]]
        addr = self.regs.get("s15")
        return None if addr is None else self.addr2idx.get(addr)

    def condition(self, test):
        if test in (None, "1"):
            return True
        if test == "0":
            return False
        if self.flags is None:
            return False                              # data-dependent: not taken (the conditional block plays)
        zero, sign = self.flags
        return {"Z": zero, "NZ": not zero, "S": sign, "NS": not sign}.get(test, False)

    def run(self):
        idx, steps, stack = 0, 0, []
        while 0 <= idx < len(self.plist):
            steps += 1
            if steps > MAX_STEPS:
                raise RuntimeError("timeline simulation exceeded MAX_STEPS instructions")
            inst = self.plist[idx]
            cmd = inst["CMD"]
            for name in self.addr_labels.get(inst.get("P_ADDR"), ()):
                self.ref_at.setdefault(name, self.ref)
            nxt = idx + 1
            self.executed += 1
            self.spend(self.costs["instruction"])
            if cmd == "REG_WR":
                src, dst = inst.get("SRC"), inst["DST"]
                if src == "imm":
                    self.write(dst, int(str(inst["LIT"]).lstrip("#")))
                elif src == "op":
                    v = self.evaluate(inst["OP"])
                    if inst.get("UF") == "1":
                        self.flags = None if v is None else (v == 0, v < 0)
                    if "IF" in inst and not self.condition(inst["IF"]):
                        pass
                    else:
                        self.write(dst, v)
                elif src == "label":
                    lab = inst["LABEL"]
                    special = {"NEXT": inst["P_ADDR"] + 1, "SKIP": inst["P_ADDR"] + 2, "HERE": inst["P_ADDR"]}
                    self.regs["s15"] = special[lab] if lab in special else self.labels[lab]
                elif src == "wmem":
                    w = self.wmem[int(str(inst["ADDR"]).lstrip("&"))]
                    for k, f in enumerate(WAVE_FIELDS):
                        self.regs[f"w{k}"] = _signed32(w[f])
                elif src == "dmem":                    # the program's data memory (compile_datamem), as written
                    a = self.dmem_addr(inst["ADDR"])
                    self.write(dst, None if a is None else self.dmem.get(a))
                else:
                    self.write(dst, None)
            elif cmd == "TEST":
                v = self.evaluate(inst["OP"])
                self.flags = None if v is None else (v == 0, v < 0)
            elif cmd == "JUMP":
                if inst.get("ADDR") == "s15" and self.regs.get("s15") == inst["P_ADDR"]:
                    break                              # End: jump to itself
                if inst.get("LABEL") == "HERE" and "IF" not in inst:
                    break
                take = self.condition(inst.get("IF"))
                target = self.jump_target(inst, idx) if take else None
                if take and target is not None and target <= idx:
                    lab = next((n for n, a in self.labels.items() if self.addr2idx.get(a) == target), None)
                    if lab in self.outer:
                        n = self.loop_jumps.get(lab, 0) + 1
                        self.loop_jumps[lab] = n
                        if n >= self.outer_iterations:
                            take = False
                if take and target is not None and target <= idx:
                    lab = next((n for n, a in self.labels.items() if self.addr2idx.get(a) == target), None)
                    if lab not in self.outer:
                        self.fast_forward(idx, target)
                elif not take:
                    self.iterations.pop(idx, None)
                if take and target is not None:
                    if "WR" in inst:
                        self.write(inst["WR"].split()[0], self.evaluate(inst["OP"]))
                    self.spend(self.costs["taken_jump_extra"])
                    nxt = target
            elif cmd == "CALL":
                stack.append(nxt)
                nxt = self.jump_target(inst, idx)
                self.spend(self.costs["taken_jump_extra"])
            elif cmd == "RET":
                nxt = stack.pop()
                self.spend(self.costs["taken_jump_extra"])
            elif cmd == "TIME":
                if inst.get("C_OP") == "inc_ref":
                    v = int(str(inst["LIT"]).lstrip("#")) if "LIT" in inst else self.regs.get(inst["R1"])
                    self.ref += int(v or 0)
            elif cmd == "WAIT":
                self.now = max(self.now, float(self.ref + int(str(inst["TIME"]).lstrip("@"))))
                self.spend(self.costs["wait_exit"])
            elif cmd == "WPORT_WR":
                if inst.get("SRC") == "wmem":
                    wave, source = dict(self.wmem[int(str(inst["ADDR"]).lstrip("&"))]), "wmem"
                else:
                    wave, source = self.wave_regs(), "r_wave"
                self.timed("wport", int(inst["DST"]), self.out_time(inst), idx, wave, source)
            elif cmd in ("TRIG", "DPORT_WR"):
                self.timed("trig" if cmd == "TRIG" else "dport", int(inst["DST"]), self.out_time(inst), idx)
            elif cmd == "WMEM_WR":
                self.wmem[int(str(inst["DST"]).lstrip("&"))] = {
                    f: (self.regs.get(f"w{k}") or 0) & 0xFFFFFFFF for k, f in enumerate(WAVE_FIELDS)}
            elif cmd == "DMEM_WR":
                a = self.dmem_addr(inst["DST"])
                v = int(str(inst["LIT"]).lstrip("#")) if inst.get("SRC") == "imm" else self.evaluate(inst["OP"])
                if a is not None:
                    self.dmem[a] = None if v is None else _signed32(v)
            elif cmd == "DPORT_RD":
                self.regs["s8"] = self.regs["s9"] = None
            idx = nxt
        return self


def simulate(prog, outer_iterations: int = 2, costs: dict | None = None, fast_forward_after: int | None = None):
    """Run the compiled program through the model (module docstring). -> the machine: `.outputs` (TimedOutput, in
    issue order), `.executed`, `.regs`, `.wmem`. `fast_forward_after=k`: inner loops run k iterations, then all but
    their last are skipped (_Machine.fast_forward; the outputs of skipped iterations are not recorded)."""
    if getattr(prog, "binprog", None) is None:
        prog.compile()
    c = dict(instruction=CORE_CLOCKS_PER_INSTRUCTION, taken_jump_extra=TAKEN_JUMP_EXTRA_CORE_CLOCKS,
             wait_exit=WAIT_EXIT_CORE_CLOCKS)
    c.update(costs or {})
    return _Machine(prog, outer_iterations, c, fast_forward_after).run()


def played_pulses(prog, outer_iterations: int = 1) -> list[TimedOutput]:
    """The generator outputs of the first `outer_iterations` shots, in issue order, with the waveform word each was
    sent with (raw: freq, phase, env, gain, length in generator cycles, conf)."""
    return [o for o in simulate(prog, outer_iterations).outputs if o.kind == "wport"]


def in_ranges(prog, outputs, ranges):
    """The outputs whose instruction lies between the labels of one of `ranges` [(start label, end label)]."""
    addr = {k: int(str(a).lstrip("&")) for k, a in prog.labels.items()}
    spans = [(addr[a], addr[b]) for a, b in ranges]
    return [o for o in outputs if any(lo <= prog.prog_list[o.index]["P_ADDR"] < hi for lo, hi in spans)]


def check_timeline(prog, outer_iterations: int = 2, costs: dict | None = None,
                   min_lead_ticks: float = MIN_LEAD_TICKS, ranges=None, fast_forward_after: int | None = 4) -> TimelineReport:
    """-> TimelineReport: is every timed output issued at least `min_lead_ticks` before its scheduled time?
    `ranges` [(start label, end label)] restricts the judgement to the outputs between those labels (e.g. the Floquet
    trains); the whole program is still simulated, so the lead built up before a train counts.

    Every v2 shot starts with no lead: AveragerProgramV2's final wait_auto() idles the tProc until the end of the
    relax delay (v1 ran ahead through it), so the first pulses of a shot (reset_and_sync) are late by a few
    instructions in this model. That is why FloquetProgram judges its trains only."""
    m = simulate(prog, outer_iterations, costs, fast_forward_after)
    judged = m.outputs if ranges is None else in_ranges(prog, m.outputs, ranges)
    leads = np.array([o.lead for o in judged]) if judged else np.array([np.inf])
    late = [o for o in judged if o.lead < min_lead_ticks]
    tp = prog.tproccfg
    wmem = prog.binprog.get("wmem") or []
    return TimelineReport(
        feasible=not late, min_lead_us=float(np.min(leads)) / float(tp["f_time"]), late=late, outputs=judged,
        executed_instructions=m.executed, pmem_words=len(prog.binprog["pmem"]), pmem_size=int(tp["pmem_size"]),
        wmem_words=len(wmem), wmem_size=int(tp["wmem_size"]), dregs_used=len(prog.reg_dict),
        dreg_qty=int(tp["dreg_qty"]), costs=m.costs, ref_at=m.ref_at)


def warn_if_tproc_falls_behind(prog, what: str = "program", **kw) -> TimelineReport:
    """v1 warn_if_tproc_falls_behind_floquet_train for a compiled v2 program: warn if any timed output is late."""
    r = check_timeline(prog, **kw)
    if not r.feasible:
        worst = min(r.late, key=lambda o: o.lead)
        f = float(prog.tproccfg["f_time"])
        warnings.warn(
            f"{what}: the tProc issues {len(r.late)} of {len(r.outputs)} timed outputs after their time under the "
            f"conservative cost model (mmlab/floquet_timing.py). Worst: {worst.kind} on port {worst.port} "
            f"scheduled at {worst.scheduled / f:.3f} us, issued {-worst.lead / f * 1e3:.1f} ns late. A longer "
            f"scramble_sync_cycles or a delay before the train gives the tProc time.", stacklevel=2)
    return r
