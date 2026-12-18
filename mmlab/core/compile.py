"""Timeline -> qick 0.2.450 AveragerProgramV2 (tProc v2). The only place in the core that converts units or knows
generator numbers.

    prog, report = compile(timeline, soccfg, wiring, reps=200)
    prog.acquire(soc, rounds=1)

What it decides, in one place (each choice is in `report`):
  * lines: a pulse's `line` is a wiring role of the setup's `mm_hw` (qubit, readout, manipulate_in, storage_in,
    flux_low, flux_high, sideband; `manipulate` and `storage` are accepted for the *_in roles). The generator and its
    Nyquist zone come from the wiring; a role without a port raises UnmappedLine.
  * units: MHz, us, degrees and gain fractions go to qick as they are (qick 0.2.450 takes physical units); times
    are in tProc cycles of the board (swept waits are snapped to whole cycles in `timeline.lower`, and the frames
    follow the snapped steps). Nothing upstream converts: the v1 clock bugs (docs/labdev/v1-clock-bugs.md) came from
    conversions spread through experiment code.
  * envelopes: one per (line, shape, sigma, length), shared by every pulse that needs it. Gaussian: `sigma`, `length`
    long (the Pulse's length is the whole Gaussian). flat_top: Gaussian ramps of `sigma`, RAMP_SIGMAS[line] sigma long
    in all (4 on the qubit and readout lines, 6 on the flux, sideband and manipulate lines, as v1), plateau = the
    Pulse's length. Envelope memory per generator (soccfg maxlen) is checked while the program is built
    (EnvelopeMemoryError names the envelopes and pulses).
  * pulses: one declared pulse per distinct (line, shape, envelope, freq, gain, length, phase); a swept field is a
    QickParam on its axis.
  * loops: one per sweep axis, in `timeline.lower` order, inside the repetitions. A hardware repeat
    (`repeat(n, ..., hw=True)`) is a tProc loop inside the shot (open_loop / close_loop); its pulses with a phase
    affine in the pass index are qick sweeps on that loop (qick steps the waveform memory at the end of each pass and
    restores it after the loop).
  * preload_flattop: one arb envelope per (line, plateau, sigma): a 6-sigma Gaussian split around a full-scale plateau,
    as v1 add_preloaded_flat_top (mmlab/base.py _preload_flattop_env), played as style arb.
  * readout: the window is declared on the ADC role's readout channel; the tone is a const pulse on the readout line
    with the readout's phase; the readout config (demodulation frequency) is sent once at the start, or before every
    readout when the frequency is swept.
  * feedback (`branch`): wait for the data (`wait_auto(settle)`), move the reference past the window
    (`delay_auto(settle + margin)`), read I and jump over the body when I < threshold * window cycles.
    FEEDBACK_SETTLE_US / FEEDBACK_MARGIN_US (measured on bf5, docs/labdev/port.md) can be changed per compile.

Each step in the timeline starts at the reference time and is followed by `delay_auto()` (every generator and readout
idle): the sequence semantics of `timeline`. A delay right after a step is merged into that sync, `delay_auto(t)`, so
the wait is rounded to tProc cycles once (as v1's sync_all(t)). A measure is tone + trigger and `wait_auto()` (the
tProc waits for the data, so it does not run ahead into the next shot).

`schedule(prog)` lists what any AveragerProgramV2 plays (the port's programs too), in physical units: line, time
from the start of the shot body, frequency, gain, length, phase, and whether the pulse is inside a branch. The
equivalence tests compare a port and a timeline with it, and the compile goldens record it.
"""
from __future__ import annotations

import numpy as np
from qick.asm_v2 import AveragerProgramV2, QickParam
from qick.helpers import gauss as _qick_gauss

from .timeline import (
    LBranch,
    LDelay,
    Lin,
    LMeasure,
    Lowered,
    LParallel,
    LPlay,
    LRaw,
    LRepeat,
    Timeline,
    axis_values,
    lower,
)

FEEDBACK_SETTLE_US = 0.20      # bf5 v2, 2026-12-11: 0.05 us loses 48 % of resets, 0.10 us 10-17 %, 0.15-0.20 us work
FEEDBACK_MARGIN_US = 0.0       # no effect measured
INIT_DELAY_US = 0.2            # after the readout config is sent, before the first shot
ROLE_ALIASES = {"manipulate": "manipulate_in", "storage": "storage_in"}
RAMP_SIGMAS = {"qubit": 4, "readout": 4, "flux_low": 6, "flux_high": 6, "sideband": 6, "manipulate_in": 6,
               "storage_in": 4}


class UnmappedLine(RuntimeError):
    """A line (wiring role) with no generator or readout on this firmware image."""


class EnvelopeMemoryError(RuntimeError):
    """The envelopes on a generator need more samples than its envelope memory (soccfg maxlen) holds."""


def _first(v):
    return v[0] if isinstance(v, (list, tuple)) else v


def gen_of(wiring: dict, line: str) -> tuple[int, int]:
    """-> (generator, nyquist zone) of a wiring role."""
    role = ROLE_ALIASES.get(line, line)
    d = (wiring.get("dacs") or {}).get(role)
    if d is None:
        raise UnmappedLine(f"line {line!r}: no such role in the wiring (roles: {sorted(wiring.get('dacs') or {})})")
    ch = _first(d.get("ch"))
    if ch is None:
        raise UnmappedLine(f"line {line!r} has no generator on this firmware image (wiring role {role})")
    return int(ch), int(_first(d.get("nyquist", 1)) or 1)


def adc_of(wiring: dict, role: str) -> int:
    d = (wiring.get("adcs") or {}).get(role)
    ch = None if d is None else _first(d.get("ch"))
    if ch is None:
        raise UnmappedLine(f"readout {role!r} has no readout channel on this firmware image")
    return int(ch)


def _qp(lin: Lin):
    """Lin -> float or a fresh QickParam (qick keeps a copy per use)."""
    if not lin.spans:
        return float(lin.c)
    return QickParam(float(lin.c), {a: float(s) for a, s in lin.spans})


def _gen_snap(lin: Lin, ch: int, soccfg, loops: dict) -> Lin:
    """A swept pulse length with its step rounded to whole cycles of the generator's fabric clock: qick truncates
    the step (0.02 us on a 399.36 MHz generator is 7.99 cycles -> 7, 12 % short), rounding keeps it within half a
    cycle of the request, and the played values are reported (`swept`)."""
    if not lin.spans:
        return lin
    f = float(soccfg["gens"][ch]["f_fabric"])
    spans = []
    for a, s in lin.spans:
        n = loops[a]
        k = int(round(s / (n - 1) * f))
        if k == 0:
            raise ValueError(f"pulse length step {s / (n - 1) * 1e3:.3f} ns on axis {a!r} is below half a generator "
                             f"cycle ({1e3 / f:.3f} ns)")
        spans.append((a, k * (n - 1) / f))
    return Lin(lin.c, tuple(spans))


def _key(lin: Lin):
    return (round(lin.c, 12), tuple((a, round(s, 12)) for a, s in lin.spans))


class TimelineProgram(AveragerProgramV2):
    """The qick program of a lowered timeline. Build with `compile()`."""

    def __init__(self, soccfg, low: Lowered, wiring: dict, reps: int, settle_us: float, margin_us: float,
                 final_delay: float = 0.0):
        self.low, self.wiring = low, wiring
        self.settle_us, self.margin_us = float(settle_us), float(margin_us)
        self.report: dict = {}
        super().__init__(soccfg, reps=int(reps), final_delay=final_delay, cfg={})

    # ---- declarations ---------------------------------------------------------------------------------------------
    def _walk(self, steps):
        for s in steps:
            yield s
            if isinstance(s, (LParallel, LBranch, LRepeat)):
                yield from self._walk(s.items if isinstance(s, LParallel) else s.ops if isinstance(s, LBranch)
                                      else s.steps)

    def _initialize(self, cfg):
        low = self.low
        self._lines: dict = {}
        self._envs: dict = {}
        self._pulses: dict = {}
        self._env_users: dict = {}
        self._ro: dict = {}
        self._rocfg: dict = {}
        for name, n in low.axes.items():
            self.add_loop(name, int(n))
        plays = [s.pulse for s in self._walk(low.steps) if isinstance(s, LPlay)]
        readouts = [s.readout for s in self._walk(low.steps) if isinstance(s, (LMeasure, LBranch))]
        for p in plays:
            self._line(p.line)
        for r in readouts:
            self._readout_decl(r)
        for p in plays:
            self._pulse_decl(p)
        for name, (adc, gen, freq) in self._rocfg.items():
            if not freq.swept:
                self.send_readoutconfig(ch=adc, name=name, t=0)
        self.delay_auto(INIT_DELAY_US)
        self.report = dict(
            lines={line: ch for line, (ch, _) in self._lines.items()},
            loops=list(low.axes.items()),
            hw_repeats=dict(low.inner),
            reads=list(low.reads),
            pulses=len(self._pulses),
            envelopes={ch: dict(used=int(self.envelopes[ch]["next_addr"]), maxlen=int(self.soccfg["gens"][ch]["maxlen"]),
                                envelopes={k: len(v["data"]) for k, v in self.envelopes[ch]["envs"].items()})
                       for ch in sorted({c for c, _ in self._lines.values()}) if self.envelopes[ch]["envs"]},
            readouts=[dict(adc=v["adc"], gen=v["gen"], pulse=v["pulse"], window_cycles=v["window_cycles"],
                           trig_offset_us=v["trig"], swept_freq=v["swept"]) for v in self._ro.values()],
            feedback=dict(settle_us=self.settle_us, margin_us=self.margin_us,
                          branches=sum(isinstance(s, LBranch) for s in self._walk(low.steps))),
            frames={f: dict(c=v.c, spans=dict(v.spans)) for f, v in low.frames.items()},
            time_quantum_us=self.cycles2us(1),
        )

    def _line(self, line: str) -> int:
        if line not in self._lines:
            ch, nqz = gen_of(self.wiring, line)
            if ch not in {c for c, _ in self._lines.values()}:
                self.declare_gen(ch=ch, nqz=nqz)
            self._lines[line] = (ch, nqz)
        return self._lines[line][0]

    def _readout_decl(self, lr):
        r = lr.readout
        key = (r.line, r.adc, _key(lr.freq), r.gain, r.length, r.phase, r.window_us)
        if key in self._ro:
            return self._ro[key]
        gen = self._line(r.line)
        adc = adc_of(self.wiring, r.adc)
        if adc not in self.ro_chs:
            self.declare_readout(ch=adc, length=r.window_us)
        elif abs(self.ro_chs[adc]["length"] / self.soccfg["readouts"][adc]["f_output"] - r.window_us) > 1e-9:
            raise ValueError(f"two windows on readout {adc}: {r.window_us} us and the one declared first")
        cfgname = None
        for n, (a, g, f) in self._rocfg.items():
            if a == adc and g == gen and _key(f) == _key(lr.freq):
                cfgname = n
        if cfgname is None:
            cfgname = f"rocfg{len(self._rocfg)}"
            self.add_readoutconfig(ch=adc, name=cfgname, freq=_qp(lr.freq), gen_ch=gen)
            self._rocfg[cfgname] = (adc, gen, lr.freq)
        pname = f"ro{len(self._ro)}"
        self.add_pulse(ch=gen, name=pname, ro_ch=adc, style="const", freq=_qp(lr.freq), phase=float(r.phase),
                       gain=float(r.gain), length=float(r.length))
        ent = dict(adc=adc, gen=gen, pulse=pname, cfg=cfgname, swept=lr.freq.swept, trig=float(r.trig_offset),
                   window_cycles=int(self.us2cycles(r.window_us, ro_ch=adc)), threshold=r.threshold)
        self._ro[key] = ent
        return ent

    def _ro_of(self, lr):
        r = lr.readout
        return self._ro[(r.line, r.adc, _key(lr.freq), r.gain, r.length, r.phase, r.window_us)]

    def _preload_env(self, ch: int, env, length: Lin, pname: str) -> str:
        """v1 add_preloaded_flat_top: a 6-sigma Gaussian (qick's helper, in generator samples) split around a
        full-scale plateau; one envelope per (generator, plateau, sigma)."""
        if length.swept:
            raise ValueError(f"pulse {pname!r}: a preload_flattop's plateau is part of its waveform; it cannot be swept")
        key = ("pft", ch, round(env.sigma, 12), round(float(length), 12))
        if key not in self._envs:
            gen = self.soccfg["gens"][ch]
            spc = int(gen["samps_per_clk"])
            s_cyc = int(self.us2cycles(env.sigma, gen_ch=ch))
            f_cyc = int(self.us2cycles(float(length), gen_ch=ch))
            if s_cyc < 1:
                raise ValueError(f"pulse {pname!r}: preload_flattop sigma {env.sigma} us is below one generator cycle")
            maxv = self.soccfg.get_maxv(ch)
            n_ramp, sig = 6 * s_cyc * spc, s_cyc * spc
            ramp = _qick_gauss(mu=n_ramp / 2 - 0.5, si=sig, length=n_ramp, maxv=maxv)
            idata = np.concatenate((ramp[: n_ramp // 2], np.full(f_cyc * spc, maxv), ramp[n_ramp // 2:]))
            name = f"env{len(self._envs)}"
            self.add_envelope(ch=ch, name=name, idata=idata, qdata=np.zeros_like(idata))
            self._envs[key] = name
            self._env_users[name] = []
            self._check_memory(ch, name, pname)
        self._env_users[self._envs[key]].append(pname)
        return self._envs[key]

    def _envelope(self, ch: int, line: str, env, length: Lin, pname: str) -> str:
        if env.kind == "preload_flattop":
            return self._preload_env(ch, env, length, pname)
        if env.kind == "gauss":
            key = ("g", ch, round(env.sigma, 12), round(float(length), 12))
            sig, ln = float(env.sigma), float(length)
        else:   # flat_top ramp
            mult = RAMP_SIGMAS.get(ROLE_ALIASES.get(line, line), 4)
            key = ("r", ch, round(env.sigma, 12), mult)
            sig, ln = float(env.sigma), float(env.sigma) * mult
        if key not in self._envs:
            name = f"env{len(self._envs)}"
            self.add_gauss(ch=ch, name=name, sigma=sig, length=ln)
            self._envs[key] = name
            self._env_users[name] = []
            self._check_memory(ch, name, pname)
        self._env_users[self._envs[key]].append(pname)
        return self._envs[key]

    def _check_memory(self, ch: int, new: str, pname: str):
        gen = self.soccfg["gens"][ch]
        used = int(self.envelopes[ch]["next_addr"])
        if used <= gen["maxlen"]:
            return
        lines = [f"generator {ch}: envelope memory holds {gen['maxlen']} samples, the envelopes need {used}.",
                 f"  new: {new!r} for pulse {pname!r}"]
        for k, v in self.envelopes[ch]["envs"].items():
            lines.append(f"  {k}: {len(v['data'])} samples, pulses {self._env_users.get(k, [])}")
        raise EnvelopeMemoryError("\n".join(lines))

    def _pulse_decl(self, p) -> str:
        ch = self._line(p.line)
        kind = p.envelope.kind
        key = (ch, kind, p.envelope.sigma, _key(p.freq), _key(p.gain), _key(p.length), _key(p.phase))
        if key in self._pulses:
            return self._pulses[key]
        pname = f"p{len(self._pulses)}_{p.name or p.line}"
        common = dict(ch=ch, name=pname, freq=_qp(p.freq), phase=_qp(p.phase), gain=_qp(p.gain))
        if kind == "const":
            self.add_pulse(style="const", length=_qp(_gen_snap(p.length, ch, self.soccfg, self.low.axes)), **common)
        elif kind in ("gauss", "preload_flattop"):
            self.add_pulse(style="arb", envelope=self._envelope(ch, p.line, p.envelope, p.length, pname), **common)
        elif kind == "flat_top":
            self.add_pulse(style="flat_top", envelope=self._envelope(ch, p.line, p.envelope, p.length, pname),
                           length=_qp(_gen_snap(p.length, ch, self.soccfg, self.low.axes)), **common)
        else:
            raise NotImplementedError(f"envelope {kind!r} (stored waveforms come with the M1 phase)")
        self._pulses[key] = pname
        return pname

    def _pname(self, p) -> str:
        ch = self._lines[p.line][0]
        return self._pulses[(ch, p.envelope.kind, p.envelope.sigma, _key(p.freq), _key(p.gain), _key(p.length),
                             _key(p.phase))]

    # ---- body -----------------------------------------------------------------------------------------------------
    def _readout(self, lr):
        ro = self._ro_of(lr)
        if ro["swept"]:
            self.send_readoutconfig(ch=ro["adc"], name=ro["cfg"], t=0)
        self.pulse(ch=ro["gen"], name=ro["pulse"], t=0)
        self.trigger(ros=[ro["adc"]], t=ro["trig"])
        return ro

    def _play(self, s: LPlay):
        self.pulse(ch=self._lines[s.pulse.line][0], name=self._pname(s.pulse), t=0)

    def _sync(self):
        """The sync after a step, merged into the next delay (one rounding to tProc cycles, as v1's sync_all(t))."""
        if self._pending:
            self.delay_auto()
            self._pending = False

    def _emit(self, steps):
        for s in steps:
            if isinstance(s, LDelay):
                self.delay_auto(_qp(s.t))
                self._pending = False
                continue
            self._sync()
            if isinstance(s, LPlay):
                self._play(s)
            elif isinstance(s, LParallel):
                for i in s.items:
                    if isinstance(i, LPlay):
                        self._play(i)
                    else:
                        self._readout(i.readout)
                if any(isinstance(i, LMeasure) for i in s.items):
                    self.wait_auto()
            elif isinstance(s, LMeasure):
                self._readout(s.readout)
                self.wait_auto()
            elif isinstance(s, LBranch):
                ro = self._readout(s.readout)
                if ro["threshold"] is None:
                    raise ValueError(f"branch {s.name!r}: the readout has no threshold")
                label = f"skip_{s.name}"
                settle = self.settle_us if s.settle is None else s.settle
                margin = self.margin_us if s.margin is None else s.margin
                self.wait_auto(settle)
                self.delay_auto(settle + margin)
                self.read_and_jump(ro_ch=ro["adc"], component="I", threshold=int(ro["threshold"] * ro["window_cycles"]),
                                   test="<", label=label)
                for k, b in enumerate(s.ops):
                    if k:
                        self.delay_auto()
                    for i in ((b,) if isinstance(b, LPlay) else b.items):
                        self._play(i)
                self.label(label)
            elif isinstance(s, LRepeat):
                self.open_loop(int(s.n), s.axis)
                self._pending = False
                self._emit(s.steps)
                self._sync()             # every pass ends with every line idle: the passes are alike
                self.close_loop()
                self._pending = False
                continue
            elif isinstance(s, LRaw):
                s.fn(self)
            else:
                raise TypeError(f"not a lowered step: {s!r}")
            self._pending = True

    def _body(self, cfg):
        self._pending = False
        self._emit(self.low.steps)
        self._sync()


def compile(tl: Timeline, soccfg, wiring: dict, reps: int = 1, settle_us: float = FEEDBACK_SETTLE_US,
            margin_us: float = FEEDBACK_MARGIN_US, final_delay: float = 0.0) -> tuple[TimelineProgram, dict]:
    """-> (program, report). `wiring` is the setup's v2 wiring (`mm_hw`)."""
    quantum = 1.0 / soccfg["tprocs"][0]["f_time"]
    low = lower(tl, time_quantum=quantum)
    prog = TimelineProgram(soccfg, low, wiring, reps, settle_us, margin_us, final_delay)
    prog.report["axes"] = {a: axis_values(low, a).tolist() for a in low.axes}
    prog.report["swept"] = swept_values(prog)
    prog.report["reps"] = int(reps)
    return prog, prog.report


def swept_values(prog) -> list:
    """The played values of every swept pulse parameter (after qick's rounding of start and step), one entry per
    (pulse, parameter, axis): [{pulse, par, axis, values}]."""
    loops = {k: int(v) for k, v in prog.loop_dict.items()}
    out = []
    for name in prog.pulses:
        for par in ("freq", "gain", "phase", "length"):
            v = _param(prog, name, par)
            if not isinstance(v, QickParam) or not v.spans:
                continue
            for a in v.spans:
                vals = [_at(v, {a: k}, loops) for k in range(loops[a])]
                out.append(dict(pulse=name, par=par, axis=a, values=vals))
    return out


# ---- what a program plays ------------------------------------------------------------------------------------------
def _at(v, index: dict, loops: dict) -> float:
    """A (rounded) QickParam or number at loop indices."""
    if isinstance(v, QickParam):
        return float(v.start) + sum(float(s) * index.get(a, 0) / max(loops.get(a, 2) - 1, 1)
                                    for a, s in v.spans.items())
    return float(v)


def _param(prog, pname: str, par: str):
    try:
        return prog.get_pulse_param(pname, par)
    except Exception:          # noqa: BLE001  (e.g. no length for some styles)
        return None


def schedule(prog, index: dict | None = None, roles: dict | None = None) -> list[dict]:
    """The pulses and readout triggers of one shot of a compiled AveragerProgramV2, in physical units, at loop
    indices `index` ({loop: k}, default all 0). Times are from the start of the shot body (after the last loop
    opens). Pulses inside a feedback branch carry `cond` (the jump label). A loop inside the shot (a hardware repeat)
    is unrolled: each pass at its own loop index. `roles` maps generator -> line name (default: generator numbers as
    text)."""
    from qick.asm_v2 import CloseLoop, CondJump, Delay, Label, OpenLoop, Pulse, Trigger
    index = dict(index or {})
    loops = {k: int(v) for k, v in getattr(prog, "loop_dict", {}).items()}
    roles = roles or {}
    macros = list(prog.macro_list)
    n_shot_loops = len(getattr(prog, "loops", None) or [("reps",)])   # the repetitions and the sweep loops wrap the body
    k, opened = 0, 0
    while k < len(macros) and opened < n_shot_loops:
        if isinstance(macros[k], OpenLoop):
            opened += 1
        k += 1
    body, depth = [], 0
    for m in macros[k:]:
        if isinstance(m, OpenLoop):
            depth += 1
        elif isinstance(m, CloseLoop):
            if depth == 0:
                break
            depth -= 1
        body.append(m)
    out: list = []
    st = dict(t_ref=0.0, cond=None)

    def t_of(m, idx):
        t = m.t_params["t"]
        return st["t_ref"] + _at(t.get_rounded() if isinstance(t, QickParam) else t, idx, loops)

    def run(ms, idx):
        j = 0
        while j < len(ms):
            m = ms[j]
            if isinstance(m, OpenLoop):          # a loop inside the shot: find its end, play each pass
                d, e = 0, j + 1
                while not (isinstance(ms[e], CloseLoop) and d == 0):
                    d += isinstance(ms[e], OpenLoop) - isinstance(ms[e], CloseLoop)
                    e += 1
                for p in range(int(m.n)):
                    run(ms[j + 1:e], {**idx, m.name: p})
                j = e + 1
                continue
            if isinstance(m, Delay):
                t = m.t_params.get("t")
                if t is not None:
                    st["t_ref"] += _at(t.get_rounded() if isinstance(t, QickParam) else t, idx, loops)
            elif isinstance(m, Pulse):
                pd = prog.pulses[m.name]
                style = pd.params.get("style") if hasattr(pd, "params") else None
                row = dict(kind="pulse", line=roles.get(m.ch, str(m.ch)), ch=int(m.ch), t=t_of(m, idx), name=m.name,
                           style=style, cond=st["cond"])
                for par in ("freq", "gain", "phase", "length"):
                    v = _param(prog, m.name, par)
                    if v is None and par == "length":           # an arb pulse: its envelope's length
                        try:
                            v = pd.get_length()
                        except Exception:      # noqa: BLE001
                            v = None
                    row[par] = None if v is None else _at(v, idx, loops)
                out.append(row)
            elif isinstance(m, Trigger):
                out.append(dict(kind="trigger", ros=list(m.ros or []), t=t_of(m, idx), cond=st["cond"]))
            elif isinstance(m, CondJump):
                out.append(dict(kind="branch", t=st["t_ref"], test=m.test, op=getattr(m, "op", None), arg1=m.arg1,
                                threshold=getattr(m, "arg2", None), cond=None))
                st["cond"] = m.label
            elif isinstance(m, Label) and st["cond"] is not None and m.label == st["cond"]:
                st["cond"] = None
            j += 1

    run(body, index)
    return out


def roles_of(wiring: dict) -> dict:
    """generator -> line name (the first role on it, in a fixed order) for `schedule`."""
    out: dict = {}
    for role in ("qubit", "readout", "sideband", "flux_low", "flux_high", "manipulate_in", "storage_in"):
        d = (wiring.get("dacs") or {}).get(role)
        ch = None if d is None else _first(d.get("ch"))
        if ch is not None and int(ch) not in out:
            out[int(ch)] = role
    return out

