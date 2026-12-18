"""A small physics model that answers a timeline directly: a transmon qutrit (g, e, f) driven by the timeline's
pulses, with T1 / T2 decay, detuning, amplitude error, and a dispersive readout with IQ blobs. Known truth for tests of
the whole path (timeline -> compile -> mock board -> acquisition -> estimator).

    model = Model(f_ge=3566.70, f_ef=3422.6, rabi_ge=..., T1=250, T2=150, f_res=749.56, chi=0.3)
    soc = MockQickSocV2(soccfg, respond=Responder(model))      # mmlab.core.mock; run.acquire loads each timeline

It reads the lowered timeline (`timeline.lower`, the same steps the compiler reads), so it knows the pulses and never
decodes a program. Each sweep point is simulated for `reps` shots at once (density matrices, one per shot; a
measurement samples an outcome per shot and collapses).

Physics, in the frame of each transition:
  * a pulse drives the transition (ge or ef) nearest its frequency: Rabi rate 2 pi * rabi_<tr> * gain * envelope
    (MHz per unit gain at the envelope's peak), detuning 2 pi (f - f_<tr>), as a square pulse with the envelope's
    area; its phase is the pulse's phase plus 360 (f - f_<tr>) t at its start time t (so a Ramsey fringe runs at the
    pulse's detuning plus the frame's);
  * between and during pulses: amplitude damping e -> g (T1), f -> e (T1_ef), dephasing of the ge, ef, gf
    coherences (T2, T2_ef);
  * a readout at frequency f gives IQ = amp * gain * S_state(f) * exp(i phase) + complex Gaussian noise, with S a
    hanger dip of width kappa at f_res (g), f_res - chi (e), f_res - 2 chi (f): the readout phase rotates the plane;
  * a branch reads, then plays its body on the shots whose I is above the readout's threshold.
Timing follows the compiler's sequence rule (each step after the previous one; a readout takes its time of flight and
window).

Pure: numpy only.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import erf, sqrt

import numpy as np

from .timeline import (
    LBranch,
    LDelay,
    LMeasure,
    Lowered,
    LParallel,
    LPlay,
    LRaw,
    Timeline,
    lower,
)

TAU = 2 * np.pi
LEVELS = 3


@dataclass(frozen=True)
class Model:
    f_ge: float = 3566.70             # MHz
    f_ef: float = 3422.60
    rabi_ge: float = 25.0             # MHz per unit gain at the envelope peak (a ~0.14 us Gaussian pi at gain ~0.2)
    rabi_ef: float = 18.0
    T1: float = 250.0                 # us
    T1_ef: float = 120.0
    T2: float = 150.0
    T2_ef: float = 30.0
    f_res: float = 749.56             # MHz, readout resonator with the qubit in g
    chi: float = 0.30                 # MHz, shift per excitation
    kappa: float = 0.40               # MHz
    amp: float = 4000.0               # ADC units per unit readout gain (far from the resonator)
    noise: float = 4.0                # ADC units, per quadrature per shot
    offset: complex = 0j
    qubit_line: str = "qubit"
    readout_line: str = "readout"

    def s21(self, f: float, state: int) -> complex:
        f0 = self.f_res - state * self.chi
        return 1 - (self.kappa / 2) / (self.kappa / 2 + 1j * (f - f0))

    def blob(self, f: float, gain: float, phase_deg: float, state: int) -> complex:
        return self.amp * gain * self.s21(f, state) * np.exp(1j * np.radians(phase_deg)) + self.offset

    def aligned_phase(self, f: float) -> float:
        """The readout phase (deg) that puts e at higher I than g, along the I axis (what a calibration finds)."""
        d = self.s21(f, 1) - self.s21(f, 0)
        return float(-np.degrees(np.angle(d)) % 360)

    def threshold(self, f: float, gain: float, phase_deg: float) -> float:
        """Midway between g and e on I."""
        return float(0.5 * (self.blob(f, gain, phase_deg, 0) + self.blob(f, gain, phase_deg, 1)).real)

    def pi_gain(self, sigma: float, n_sigma: float = 4.0, transition: str = "ge") -> float:
        """The gain of a Gaussian pi pulse of `sigma` (n_sigma long) in this model."""
        rate = self.rabi_ge if transition == "ge" else self.rabi_ef
        return 0.5 / (rate * gauss_area(sigma, n_sigma * sigma))


def gauss_area(sigma: float, length: float) -> float:
    """Area (us) of a peak-1 Gaussian of sigma, cut to `length` centred."""
    return sigma * sqrt(TAU) * erf(length / (2 * sqrt(2) * sigma))


RAMP_SIGMAS = {"qubit": 4, "readout": 4}


def _envelope(p, length: float) -> tuple[float, float]:
    """-> (area, duration) of a peak-1 envelope, us."""
    e = p.envelope
    if e.kind == "const":
        return length, length
    if e.kind == "gauss":
        return gauss_area(e.sigma, length), length
    if e.kind == "flat_top":
        mult = RAMP_SIGMAS.get(p.line, 6)
        return length + gauss_area(e.sigma, mult * e.sigma), length + mult * e.sigma
    raise NotImplementedError(f"envelope {e.kind!r}")


def _rot(omega: float, delta: float, phi: float, t: float) -> np.ndarray:
    """2x2 drive-frame propagator of H = -delta/2 sz + omega/2 (cos phi sx + sin phi sy) for time t (rad/us, us)."""
    w = np.hypot(omega, delta)
    if w == 0:
        return np.eye(2, dtype=complex)
    c, s = np.cos(w * t / 2), np.sin(w * t / 2)
    nx, ny, nz = omega * np.cos(phi) / w, omega * np.sin(phi) / w, -delta / w
    return np.array([[c - 1j * nz * s, -1j * (nx - 1j * ny) * s],
                     [-1j * (nx + 1j * ny) * s, c + 1j * nz * s]])


class Shots:
    """Density matrices of N shots of one sweep point."""

    def __init__(self, model: Model, n: int, rng: np.random.Generator):
        self.m, self.rng = model, rng
        self.rho = np.zeros((n, LEVELS, LEVELS), complex)
        self.rho[:, 0, 0] = 1.0
        self.t = 0.0

    def decay(self, t: float, idx=None):
        if t <= 0:
            return
        m = self.m
        r = self.rho if idx is None else self.rho[idx]
        pf, pe = r[:, 2, 2].real.copy(), r[:, 1, 1].real.copy()
        a_f, a_e = 1 - np.exp(-t / m.T1_ef), 1 - np.exp(-t / m.T1)
        df = pf * a_f
        pe2 = pe + df
        de = pe2 * a_e
        r[:, 2, 2] = pf - df
        r[:, 1, 1] = pe2 - de
        r[:, 0, 0] = r[:, 0, 0].real + de
        dge, def_ = np.exp(-t / m.T2), np.exp(-t / m.T2_ef)
        for (i, j), d in (((0, 1), dge), ((1, 2), def_), ((0, 2), dge * def_)):
            r[:, i, j] *= d
            r[:, j, i] *= d
        if idx is not None:
            self.rho[idx] = r

    def pulse(self, p, index, axes, idx=None):
        m = self.m
        if p.line != m.qubit_line:
            return 0.0
        f, g = p.freq.at(index, axes), p.gain.at(index, axes)
        length, ph = p.length.at(index, axes), p.phase.at(index, axes)
        area, dur = _envelope(p, length)
        tr = 0 if abs(f - m.f_ge) <= abs(f - m.f_ef) else 1
        f_tr, rate = (m.f_ge, m.rabi_ge) if tr == 0 else (m.f_ef, m.rabi_ef)
        delta = TAU * (f - f_tr)
        phi = np.radians(ph) + delta * self.t
        u2 = _rot(TAU * rate * g, delta, phi, area)
        # back to the transition's frame (the drive frame turned by delta over the pulse)
        u2 = np.diag([np.exp(-1j * delta * area / 2), np.exp(1j * delta * area / 2)]) @ u2
        u = np.eye(LEVELS, dtype=complex)
        u[tr:tr + 2, tr:tr + 2] = u2
        if idx is None:
            self.rho = u @ self.rho @ u.conj().T
        elif np.any(idx):
            self.rho[idx] = u @ self.rho[idx] @ u.conj().T
        return dur

    def read(self, lr, index, axes) -> np.ndarray:
        m, r = self.m, lr.readout
        f = lr.freq.at(index, axes)
        p = np.clip(np.real(np.einsum("nii->ni", self.rho)), 0, None)
        p /= p.sum(axis=1, keepdims=True)
        u = self.rng.random(len(p))
        state = (u > p[:, 0]).astype(int) + (u > p[:, 0] + p[:, 1]).astype(int)
        centres = np.array([m.blob(f, r.gain, r.phase, s) for s in range(LEVELS)])
        iq = centres[state] + m.noise * (self.rng.standard_normal(len(p)) + 1j * self.rng.standard_normal(len(p)))
        self.rho[:] = 0
        self.rho[np.arange(len(p)), state, state] = 1.0
        return iq


def simulate(low: Lowered, model: Model, reps: int, index: dict, rng: np.random.Generator) -> dict:
    """{read: complex IQ (reps,)} of one sweep point."""
    sh = Shots(model, reps, rng)
    out = {}

    def advance(t):
        sh.decay(t)
        sh.t += t

    for s in low.steps:
        if isinstance(s, LPlay):
            advance(sh.pulse(s.pulse, index, low.axes))
        elif isinstance(s, LDelay):
            advance(s.t.at(index, low.axes))
        elif isinstance(s, LParallel):
            durs = [sh.pulse(i.pulse, index, low.axes) for i in s.items if isinstance(i, LPlay)]
            for i in s.items:
                if isinstance(i, LMeasure):
                    out[i.name] = sh.read(i.readout, index, low.axes)
                    durs.append(i.readout.readout.trig_offset + i.readout.readout.window_us)
            advance(max(durs) if durs else 0.0)
        elif isinstance(s, LMeasure):
            out[s.name] = sh.read(s.readout, index, low.axes)
            advance(s.readout.readout.trig_offset + s.readout.readout.window_us)
        elif isinstance(s, LBranch):
            r = s.readout.readout
            iq = sh.read(s.readout, index, low.axes)
            out[s.name] = iq
            advance(r.trig_offset + r.window_us + (0.2 if s.settle is None else s.settle) + (s.margin or 0.0))
            hit = iq.real >= float(r.threshold)
            dur = 0.0
            for b in s.ops:
                for i in ((b,) if isinstance(b, LPlay) else b.items):
                    dur = max(dur, sh.pulse(i.pulse, index, low.axes, idx=hit))
            advance(dur)
        elif isinstance(s, LRaw):
            raise NotImplementedError(f"the simulator cannot run raw step {s.name!r}")
    return out


class Responder:
    """`respond(n_shots, reads_per_shot)` for the mock board: simulates the timeline last given to `load()` (run.acquire
    calls the mock's load_timeline before each acquisition). Shots in qick's order: repetitions outermost, then the
    sweep axes (outermost first), reads innermost; accumulated over the window (IQ x window cycles)."""

    def __init__(self, model: Model, seed: int = 0, ro_cycles_per_us: float = 307.2, time_quantum: float = 1 / 399.36):
        self.model, self.rng = model, np.random.default_rng(seed)
        self.ro_cycles_per_us, self.time_quantum = ro_cycles_per_us, time_quantum
        self.low: Lowered | None = None

    def load(self, tl: Timeline):
        self.low = lower(tl, time_quantum=self.time_quantum)

    def __call__(self, n_shots: int, reads_per_shot: list) -> list:
        low = self.low
        if low is None:
            raise RuntimeError("Responder: no timeline loaded (run.acquire loads it; or call load())")
        shape = tuple(low.axes.values())
        npts = int(np.prod(shape)) if shape else 1
        reps = n_shots // npts
        if reps * npts != n_shots:
            raise ValueError(f"{n_shots} shots is not a multiple of the {npts} sweep points")
        reads = low.reads
        if list(reads_per_shot) != [len(reads)]:
            raise ValueError(f"the board expects reads {reads_per_shot}, the timeline has {len(reads)}")
        out = np.zeros((reps, npts, len(reads)), complex)
        names = list(low.axes)
        for p in range(npts):
            idx = dict(zip(names, np.unravel_index(p, shape))) if shape else {}
            res = simulate(low, self.model, reps, {k: int(v) for k, v in idx.items()}, self.rng)
            for j, r in enumerate(reads):
                out[:, p, j] = res[r]
        # window cycles per read (from the readout of each read)
        win = {}
        for s in low.steps:
            for x in ((s,) if not isinstance(s, LParallel) else s.items):
                if isinstance(x, (LMeasure, LBranch)):
                    win[x.name] = round(x.readout.readout.window_us * self.ro_cycles_per_us)
        scale = np.array([win[r] for r in reads], float)
        acc = (out * scale).reshape(-1)
        return [np.round(np.stack([acc.real, acc.imag], axis=1)).astype(np.int64)]
