"""The gate vocabulary, bound to a device: ``dev.qubit``, ``dev.ladder``, ``dev.swap``,
``dev.man1``, ``dev.reset``, ``dev.readout``.

Every factory reads the live calibration, returns a Strumento ``Pulse`` or ``Seq``, and takes the
same overrides: ``phase`` (deg), ``freq`` (MHz), ``gain`` (DAC int code), ``length`` (µs, flat-top
only). Any override may be a ``Sweep``; a gain ``Sweep`` is also in DAC codes. There is one gain
unit in this API, the DAC code; the V2 fraction appears only inside the ``Pulse``.

The gates replace the V1 7-row pulse arrays and ``prepulse_creator2``: no channel numbers, no
``eval``, no string-built keys.
"""

from __future__ import annotations

import re
from functools import cached_property
from typing import TYPE_CHECKING, ClassVar

from qick import QickConfig
from strumento.core.pulses import Const, FlatTop, Gaussian, Pulse, ReadoutBinding, Seq
from strumento.core.sweeps import Sweep
from strumento.core.wiring import LineRef

from multimode.device import PulseCal

if TYPE_CHECKING:
    from strumento.core.device import Device

QUBIT = LineRef("qubit", "drive")
SIDEBAND = LineRef("sideband", "main")
MANIPULATE = LineRef("manipulate", "main")
COUPLER = LineRef("coupler", "flux")
PROBE = LineRef("readout", "probe")

Number = float | int


class _Ops:
    def __init__(self, device: Device, element) -> None:
        self.device = device
        self.element = element

    @property
    def calib(self):
        return self.device.calib

    # -- shared pulse builder ---------------------------------------------------------------

    def time_grid(self, ref: LineRef, start: float, stop: float, points: int) -> tuple[float, float]:
        """``(start, stop)`` snapped so that the tProc steps a whole number of generator cycles.

        A V2 time sweep steps in integer fabric cycles and rounds the step down: a 19.8 ns step
        plays as 17.5 ns (one 2.5 ns cycle less), so the last point lands 12% short. Use this
        to make the requested axis the one that is played.
        """
        dac = self.device.wiring.lines[ref.line].generators[0].dac_ch
        cycle = QickConfig(self.device.soccfg_snapshot).cycles2us(1, gen_ch=dac)
        step = max(1, round((stop - start) / (points - 1) / cycle))
        first = round(start / cycle)
        return first * cycle, (first + step * (points - 1)) * cycle

    def _gen_cfg(self, ref: LineRef) -> dict:
        dac = self.device.wiring.lines[ref.line].generators[0].dac_ch
        return self.device.soccfg_snapshot["gens"][dac]

    def _ramp_too_short(self, ref: LineRef, ramp_sigma_us: float) -> bool:
        """A V2 flat_top plays each half of its 4-sigma ramp envelope; each must be >= 3 cycles."""
        g = self._gen_cfg(ref)
        cycles = 4 * ramp_sigma_us * g["fs"] / g["samps_per_clk"]
        return cycles / 2 < 3

    def _flattop_arb(self, ref: LineRef, ramp_sigma_us: float, flat_us: float):
        """Flat-top as one sampled envelope: 2-sigma gaussian edges (4 sigma total) + flat part."""
        import numpy as np
        from strumento.core.pulses import Arb

        fs = self._gen_cfg(ref)["fs"]  # samples per µs
        edge = np.arange(round(2 * ramp_sigma_us * fs)) / fs
        rise = np.exp(-0.5 * ((edge - 2 * ramp_sigma_us) / ramp_sigma_us) ** 2)
        flat = np.ones(round(flat_us * fs))
        return Arb(idata=np.concatenate([rise, flat, rise[::-1]]))

    def _maxv(self, ref: LineRef) -> int:
        dac = self.device.wiring.lines[ref.line].generators[0].dac_ch
        return int(self.device.soccfg_snapshot["gens"][dac]["maxv"])

    def _gain(self, ref: LineRef, code: Number | Sweep) -> float | Sweep:
        maxv = self._maxv(ref)
        if isinstance(code, Sweep):
            for end in (code.start, code.stop):
                if not 0 <= end <= maxv:
                    raise ValueError(f"gain sweep end {end} outside 0..{maxv} on {ref.line}")
            return code.mapped(lambda c: c / maxv, inverse=lambda f: f * maxv)
        if not 0 <= code <= maxv:
            raise ValueError(f"gain {code} outside 0..{maxv} on {ref.line}")
        return code / maxv

    def _pulse(self, ref: LineRef, cal: PulseCal, *, freq, gain, phase, length, label: str) -> Pulse:
        if cal.shape == "gauss":
            if length is not None:
                raise ValueError(f"{label}: a gauss pulse takes no length override (change sigma)")
            envelope = Gaussian(sigma_us=cal.sigma_us)
        else:
            envelope = FlatTop(ramp_sigma_us=cal.sigma_us,
                               length_us=length if length is not None else cal.length_us)
        f = freq if freq is not None else cal.freq_mhz
        if f is None:
            raise ValueError(f"{label}: no frequency")
        return Pulse(line=ref, freq_mhz=f, gain=self._gain(ref, gain if gain is not None else cal.gain),
                     envelope=envelope, phase_deg=phase, label=label)


class QubitOps(_Ops):
    """Qubit drive: ``pi("ge")``, ``hpi("ef")``, any named pulse, a spectroscopy probe."""

    def pulse(self, name: str, *, phase=0.0, freq=None, gain=None, length=None) -> Pulse:
        q = self.calib.qubit
        if name not in q.pulses:
            raise KeyError(f"no qubit pulse {name!r} (have {sorted(q.pulses)})")
        cal = q.pulses[name]
        if freq is None and cal.freq_mhz is None:
            freq = q.f_ef_mhz if name.endswith("_ef") else q.f_ge_mhz
        return self._pulse(QUBIT, cal, freq=freq, gain=gain, phase=phase, length=length, label=name)

    def pi(self, transition: str = "ge", **kw) -> Pulse:
        return self.pulse(f"pi_{transition}", **kw)

    def hpi(self, transition: str = "ge", **kw) -> Pulse:
        return self.pulse(f"hpi_{transition}", **kw)

    def probe(self, freq, *, gain: Number | Sweep, sigma_us: float | None = None,
              length_us: float | None = None) -> Pulse:
        """A weak spectroscopy probe: gaussian (``sigma_us``) or square (``length_us``)."""
        if (sigma_us is None) == (length_us is None):
            raise ValueError("probe: give exactly one of sigma_us, length_us")
        env = Gaussian(sigma_us=sigma_us) if sigma_us is not None else Const(length_us=length_us)
        return Pulse(line=QUBIT, freq_mhz=freq, gain=self._gain(QUBIT, gain), envelope=env, label="probe")


class LadderOps(_Ops):
    """Photon-resolved transitions on the |g,e,f> x |n> ladder of M1.

    ``ge(n)``: |g,n> -> |e,n>, ``ef(n)``: |e,n> -> |f,n> (qubit line); ``fg(n)``: |f,n> -> |g,n+1>
    (sideband line). ``fock(n)`` prepares |g,n>, ``f_state(n)`` prepares |f,n>.
    """

    _LINES: ClassVar[dict[str, LineRef]] = {"ge": QUBIT, "ef": QUBIT, "fg": SIDEBAND}

    def _rung(self, kind: str, n: int, which: str, **kw) -> Pulse:
        rungs = getattr(self.calib.ladder, kind)
        if n >= len(rungs):
            raise IndexError(f"ladder.{kind}[{n}] not calibrated (have n < {len(rungs)})")
        cal = getattr(rungs[n], which)
        if cal is None:
            raise KeyError(f"ladder.{kind}[{n}].{which} not calibrated")
        return self._pulse(self._LINES[kind], cal, label=f"{which}_{kind}{n}",
                           **{"phase": 0.0, "freq": None, "gain": None, "length": None, **kw})

    def ge(self, n: int, which: str = "pi", **kw) -> Pulse:
        return self._rung("ge", n, which, **kw)

    def ef(self, n: int, which: str = "pi", **kw) -> Pulse:
        return self._rung("ef", n, which, **kw)

    def fg(self, n: int, which: str = "pi", **kw) -> Pulse:
        return self._rung("fg", n, which, **kw)

    def fock(self, n: int) -> Seq:
        seq = Seq()
        for k in range(n):
            seq.play(self.ge(k)).play(self.ef(k)).play(self.fg(k))
        seq.meta["label"] = f"fock({n})"
        return seq

    def e_state(self, n: int) -> Seq:
        seq = self.fock(n).play(self.ge(n))
        seq.meta["label"] = f"e_state({n})"
        return seq

    def f_state(self, n: int) -> Seq:
        seq = self.fock(n).play(self.ge(n)).play(self.ef(n))
        seq.meta["label"] = f"f_state({n})"
        return seq

    _NAME = re.compile(r"^([gef])(\d+)-([gef])(\d+)$")

    def transition(self, name: str, which: str = "pi", **kw) -> Pulse:
        """By name, as in the V1 notebooks: ``"g2-e2"``, ``"e2-f2"``, ``"f2-g3"``."""
        m = self._NAME.match(name)
        if not m:
            raise ValueError(f"transition name {name!r}: expected like 'f2-g3'")
        a, n, b, n2 = m[1], int(m[2]), m[3], int(m[4])
        kind = {("g", "e"): "ge", ("e", "f"): "ef", ("f", "g"): "fg"}.get((a, b))
        if kind is None or n2 != n + (kind == "fg"):
            raise ValueError(f"{name!r} is not a ladder transition")
        return self._rung(kind, n, which, **kw)


class SwapOps(_Ops):
    """Coupler-driven swaps: ``dev.swap("M1-S4")``, ``dev.swap("M1-S4", "hpi", phase=90)``."""

    def __call__(self, name: str, which: str = "pi", *, phase=0.0, freq=None, gain=None,
                 length=None) -> Pulse:
        swaps = self.calib.swaps
        if name not in swaps:
            raise KeyError(f"no swap {name!r} (have {sorted(swaps)})")
        s = swaps[name]
        if which == "pi":
            flat = s.pi_us
        elif which == "hpi":
            if s.hpi_us is None:
                raise KeyError(f"swap {name!r} has no calibrated hpi")
            flat = s.hpi_us
        else:
            raise ValueError(f"which must be 'pi' or 'hpi', got {which!r}")
        cal = PulseCal(gain=s.gain, sigma_us=s.ramp_sigma_us, length_us=flat, shape="flat_top",
                       freq_mhz=s.freq_mhz)
        return self._pulse(COUPLER, cal, freq=freq, gain=gain, phase=phase, length=length,
                           label=f"{which}_{name}")

    def floquet(self, name: str, *, phase=0.0, freq=None, gain=None) -> Pulse:
        """One Floquet step of ``calib.floquet[name]`` (1/pi_frac of a full swap)."""
        fl = self.calib.floquet
        if name not in fl:
            raise KeyError(f"no Floquet swap {name!r} (have {sorted(fl)})")
        s = fl[name]
        if s.waveform == "gauss":
            if s.gauss_n_sigma not in (None, 4.0):
                raise ValueError(f"{name}: Strumento gaussians are 4 sigma long, calibrated {s.gauss_n_sigma}")
            cal = PulseCal(gain=s.gain, sigma_us=s.gauss_sigma_us, shape="gauss", freq_mhz=s.freq_mhz)
        elif s.waveform == "preload_flattop" or self._ramp_too_short(COUPLER, s.ramp_sigma_us):
            # one sampled envelope (ramp + flat + ramp): V2 flat_top halves need >= 3 fabric
            # cycles, and a 2 ns-sigma ramp is 1.25 cycles per half
            env = self._flattop_arb(COUPLER, s.ramp_sigma_us, s.length_us)
            return Pulse(line=COUPLER, freq_mhz=freq if freq is not None else s.freq_mhz,
                         gain=self._gain(COUPLER, gain if gain is not None else s.gain),
                         envelope=env, phase_deg=phase, label=f"floquet_{name}")
        else:
            cal = PulseCal(gain=s.gain, sigma_us=s.ramp_sigma_us, length_us=s.length_us,
                           shape="flat_top", freq_mhz=s.freq_mhz)
        return self._pulse(COUPLER, cal, freq=freq, gain=gain, phase=phase, length=None,
                           label=f"floquet_{name}")


class ModeOps(_Ops):
    """A manipulate mode: parity mapping (and, later, displacements)."""

    @property
    def mode(self):
        return self.calib.modes[self.element.name]

    def parity(self, *, phase: float = 180.0) -> Seq:
        """hpi_ge, wait the revival time, hpi_ge(phase): maps even/odd photon number to g/e."""
        t = self.mode.revival_time_us
        if t is None:
            raise KeyError(f"modes.{self.element.name}.revival_time_us not calibrated")
        q = self.device.qubit
        return Seq().play(q.hpi("ge")).wait(t).play(q.hpi("ge", phase=phase))

    def multiparity(self, *, phase: float = 180.0, cond_phase: float = 90.0) -> Seq:
        """Photon number mod 4 in two reads (V1 ``qsim_base.multi_parity_readout``).

        Read 1 (lane ``parity1``) is the parity. On the board: if odd, pi_ge back to g; then a
        half-revival Ramsey whose closing phase is ``phase`` (even) or ``phase + cond_phase``
        (odd). The caller's final read then separates 0/2 or 1/3.
        """
        t = self.mode.revival_time_us
        rst, ro, q = self.calib.reset, self.device.readout, self.device.qubit

        def ramsey(closing: float) -> Seq:
            return Seq().play(q.hpi("ge")).wait(t / 2).play(q.hpi("ge", phase=closing % 360))

        odd = Seq().play(q.pi("ge")).wait(rst.wait_us) + ramsey(phase + cond_phase)
        even = Seq().wait(rst.wait_us) + ramsey(phase)
        return (self.parity(phase=phase) + ro.measure("parity1")).branch(
            adc=self.device.wiring.readout.adc_chs[0], threshold=ro.threshold_acc(),
            test=">=" if ro.excited_high else "<", then=odd, else_=even, settle_us=rst.settle_us)


class ReadoutOps(_Ops):
    """Dispersive readout. Each ``measure(lane)`` is one read; the shots of every read are kept
    under its lane name (``data``, ``reset_ge``, ``herald``, ...)."""

    def probe(self, *, freq=None, gain=None, length=None) -> Pulse:
        ro = self.calib.readout
        length = length if length is not None else ro.length_us
        adc = self.device.wiring.readout.adc_chs[0]
        dynamic = "tproc_ctrl" in self.device.soccfg_snapshot["readouts"][adc]
        binding = (ReadoutBinding(adc_ch=adc, window_us=length, phase_deg=ro.phase_deg)
                   if dynamic and not isinstance(length, Sweep) else None)
        return Pulse(line=PROBE, freq_mhz=freq if freq is not None else ro.freq_mhz,
                     gain=self._gain(PROBE, gain if gain is not None else ro.gain),
                     envelope=Const(length_us=length), start_us=0.0, label="ro_probe",
                     readout=binding)

    def measure(self, lane: str = "data", **probe_kw) -> Seq:
        return Seq().play(self.probe(**probe_kw)).measure(lane=lane)

    @cached_property
    def _window_samples(self) -> int:
        cfg = QickConfig(self.device.soccfg_snapshot)
        adc = self.device.wiring.readout.adc_chs[0]
        return int(cfg.us2cycles(self.calib.readout.length_us, ro_ch=adc))

    @property
    def excited_high(self) -> bool:
        ro = self.calib.readout
        return ro.i_g is None or ro.i_e is None or ro.i_e > ro.i_g

    def threshold_acc(self) -> float:
        """The readout threshold in raw accumulator units, as the on-board branch compares it."""
        return self.calib.readout.threshold * self._window_samples


class ResetOps(_Ops):
    """Reset blocks. ``full(...)`` is the V1 ``active_reset`` in the same order: man dump, ge,
    ef, storage swaps + dumps, then an optional herald read."""

    def qubit(self, *, ef: bool = True) -> Seq:
        rst, ro, q = self.calib.reset, self.device.readout, self.device.qubit
        test = ">=" if ro.excited_high else "<"

        def one(lane: str) -> Seq:
            return (ro.measure(lane)
                    .branch(adc=self.device.wiring.readout.adc_chs[0], threshold=ro.threshold_acc(),
                            test=test, then=Seq().play(q.pi("ge")), settle_us=rst.settle_us)
                    .wait(rst.wait_us))

        seq = one("reset_ge")
        if ef:
            seq.play(q.pi("ef")).wait(0.05)
            seq += one("reset_ef")
        return seq

    def man(self, *, chi_dressed: bool = True) -> Seq:
        """Empty M1 into the dump: the dump swap at the chi-shifted frequencies for n = 0..N."""
        rst = self.calib.reset
        dump = self.calib.swaps[rst.dump]
        mode = self.calib.modes["man1"]
        chis = [mode.chi_ge_mhz, mode.chi_ge_mhz + mode.chi_ef_mhz] if chi_dressed else [0.0]
        n_max = rst.dump_photons if chi_dressed else 0
        swap = self.device.swap
        seq = Seq().wait(0.1)
        for n in range(n_max + 1):
            for chi in chis:
                seq.play(swap(rst.dump, freq=dump.freq_mhz + n * chi))
        return seq.wait(2.0)

    def storage(self, modes: list[int] | tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7)) -> Seq:
        seq = Seq()
        for k in modes:
            seq.play(self.device.swap(f"M1-S{k}")).wait(0.2)
            seq += self.man(chi_dressed=False)
        return seq

    def full(self, *, qubit: bool = True, ef: bool = True, man: bool = False,
             storage: bool | list[int] = False, herald: bool = False) -> Seq:
        seq = Seq()
        if man:
            seq += self.man()
        if qubit:
            seq += self.qubit(ef=ef)
        if storage:
            seq += self.storage() if storage is True else self.storage(storage)
        if herald:
            seq += self.device.readout.measure("herald")
            seq.wait(self.calib.reset.wait_us)
        return seq
