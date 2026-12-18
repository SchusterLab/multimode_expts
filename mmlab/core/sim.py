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

`CavityModel` adds a manipulate mode (a Fock ladder up to n_max photons) to the qutrit, for the M1 experiments
(mmlab/m1.py). The state of each shot is a density matrix on qutrit x Fock. In the frame of the bare transitions the
levels sit at E(g, n) = kerr n (n - 1) / 2, E(e, n) = E(g, n) + n chi_ge, E(f, n) = E(e, n) + n chi_ef (MHz), so:
  * the qubit g-e line with n photons is at f_ge + n chi_ge (e-f: f_ef + n chi_ef), and a qubit pulse drives every
    photon number at once, each block at its own detuning (number-selective pulses come out of the model);
  * the mode's n -> n+1 line is at f_m + n kerr; a pulse on the manipulate line drives a (number-dependent detuned)
    displacement, |alpha| = disp_rate * gain * area on resonance;
  * a pulse on the sideband line drives |f, n> <-> |g, n+1> at f_sb(n) = f_ge + f_ef - f_m + n (chi_ge + chi_ef) -
    n kerr, rate rabi_sb * gain * sqrt(n + 1);
  * free evolution between pulses is these energies (so the parity revival is 1 / (2 |chi_ge|)), the qubit decays as
    in Model (amplitude damping, dephasing), the mode loses photons with T1_m;
  * a readout projects the qubit only (the mode keeps its state), IQ blobs as in Model.
A pulse is a square pulse of the envelope's area centred in its duration (as for the qutrit).

`StorageModel` adds storage modes coupled to M1 by flux-driven beam splitters (the M1-S<k> swaps, with a
gain-dependent resonance and the Stark phase a pulse on one row leaves on the other storages), for the storage
experiments (mmlab/storage.py). Its docstring has the physics.

Pure: numpy and scipy.linalg.expm only.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from math import comb, erf, sqrt

import numpy as np

from .timeline import (
    LBranch,
    LDelay,
    LMeasure,
    Lowered,
    LParallel,
    LPlay,
    LRaw,
    LRepeat,
    Timeline,
    lower,
    snap_pulse_steps,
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
    if e.kind == "preload_flattop":
        return length + gauss_area(e.sigma, 6 * e.sigma), length + 6 * e.sigma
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


# ---- qutrit x Fock: the manipulate mode ------------------------------------------------------------------------------
@dataclass(frozen=True)
class CavityModel(Model):
    """Model plus one manipulate mode (see the module docstring). Frequencies MHz, times us."""
    f_m: float = 4992.0               # mode frequency, empty, qubit in g
    chi_ge: float = -0.32             # MHz per photon on the qubit g-e line
    chi_ef: float = -0.28
    kerr: float = -0.004              # MHz per photon on the mode's n -> n+1 line
    rabi_sb: float = 3.8              # MHz per unit gain at the envelope peak, |f,0> <-> |g,1> (pi ~0.53 us at 0.244)
    disp_rate: float = 334.0          # |alpha| per unit gain per us of envelope area (gain_to_alpha ~40 at sigma 0.05)
    T1_m: float = 1000.0              # us
    n_max: int = 5                    # Fock levels 0..n_max
    sideband_line: str = "sideband"
    mode_lines: tuple = ("manipulate_in", "manipulate")

    @property
    def dim(self) -> int:
        return LEVELS * (self.n_max + 1)

    def f_ge_n(self, n: int) -> float:
        return self.f_ge + n * self.chi_ge

    def f_ef_n(self, n: int) -> float:
        return self.f_ef + n * self.chi_ef

    def f_m_n(self, n: int) -> float:
        return self.f_m + n * self.kerr

    def f_sb(self, n: int) -> float:
        return self.f_ge + self.f_ef - self.f_m + n * (self.chi_ge + self.chi_ef) - n * self.kerr

    def energies(self) -> np.ndarray:
        n = np.arange(self.n_max + 1)
        eg = self.kerr * n * (n - 1) / 2
        return np.concatenate([eg, eg + n * self.chi_ge, eg + n * (self.chi_ge + self.chi_ef)])

    def gain_to_alpha(self, sigma: float, n_sigma: float = 4.0) -> float:
        """|alpha| per unit gain of a resonant Gaussian displacement of `sigma` (what M1:gain_to_alpha should be)."""
        return self.disp_rate * gauss_area(sigma, n_sigma * sigma)

    def revival_time(self) -> float:
        """The parity wait of this model (pi phase per photon): 1 / (2 |chi_ge|)."""
        return 1.0 / (2 * abs(self.chi_ge))

    def sideband_length(self, n: int, gain: float, sigma: float, ramp_sigmas: float = 6.0) -> float:
        """The flat part of a flat_top f<n>-g<n+1> pi pulse at `gain` (ramps of `sigma`, ramp_sigmas long in all)."""
        return 0.5 / (self.rabi_sb * gain * np.sqrt(n + 1)) - gauss_area(sigma, ramp_sigmas * sigma)

    def ideal_values(self, sigma: float = 0.035, hpi_sigma: float = 0.02, n_ladder: int = 3, sb_gain: float = 0.244,
                     sb_sigma: float = 0.005, displace_sigma: float = 0.05, readout_gain: float = 0.0244) -> dict:
        """The native values {"q": .., "M1": ..} of a perfect calibration of this model: qubit pulses, aligned readout,
        the M1 ladder up to n_ladder photons (rungs at their dressed frequencies, pi gains and sideband lengths of the
        model), chi, Kerr, parity wait, gain_to_alpha. Tests start from these and spoil the value under test."""
        pg, pe = self.pi_gain(sigma), self.pi_gain(sigma, transition="ef")
        f, g = self.f_res, readout_gain
        ph = self.aligned_phase(f)
        q = {"qubit.f_ge": self.f_ge, "qubit.f_ef": self.f_ef,
             "qubit.pi_gain": pg, "qubit.pi_sigma": sigma, "qubit.hpi_gain": pg / 2, "qubit.hpi_sigma": sigma,
             "qubit.pi_ef_gain": pe, "qubit.pi_ef_sigma": sigma, "qubit.hpi_ef_gain": pe / 2, "qubit.hpi_ef_sigma": sigma,
             "qubit.slow_pi_gain": 0.5 / (self.rabi_ge * (6.0 + gauss_area(0.1, 0.4))), "qubit.slow_pi_sigma": 0.1,
             "qubit.slow_pi_flat": 6.0, "qubit.slow_pi_shape": "flat_top",
             "readout.freq": f, "readout.gain": g, "readout.length": 2.0, "readout.trig_offset": 0.47,
             "readout.phase": ph, "readout.threshold": self.threshold(f, g, ph), "readout.relax_delay": 1.0,
             "readout.Ig": self.blob(f, g, ph, 0).real, "readout.Ie": self.blob(f, g, ph, 1).real}
        m = {"freq": self.f_m, "chi_ge": self.chi_ge, "chi_ef": self.chi_ef, "kerr": self.kerr,
             "displace_sigma": displace_sigma, "gain_to_alpha": self.gain_to_alpha(displace_sigma), "alpha_scale": 1.0,
             "revival_time": self.revival_time(), "revival_time_fast": self.revival_time(), "revival_stark_shift": 0.0}
        for n in range(n_ladder + 1):
            for name, fr, gain, sg in ((f"g{n}-e{n}", self.f_ge_n(n), pg, sigma), (f"e{n}-f{n}", self.f_ef_n(n), pe, sigma)):
                m.update({f"ladder.{name}.pi.freq": fr, f"ladder.{name}.pi.gain": gain, f"ladder.{name}.pi.sigma": sg,
                          f"ladder.{name}.pi.length": 0.0, f"ladder.{name}.pi.shape": "gauss"})
            sb = f"f{n}-g{n + 1}"
            m.update({f"ladder.{sb}.pi.freq": self.f_sb(n), f"ladder.{sb}.pi.gain": sb_gain,
                      f"ladder.{sb}.pi.sigma": sb_sigma, f"ladder.{sb}.pi.length": self.sideband_length(n, sb_gain, sb_sigma),
                      f"ladder.{sb}.pi.shape": "flat_top"})
        hg = self.pi_gain(hpi_sigma) / 2
        m.update({"ladder.g0-e0.hpi.freq": self.f_ge, "ladder.g0-e0.hpi.gain": hg, "ladder.g0-e0.hpi.sigma": hpi_sigma,
                  "ladder.g0-e0.hpi.length": 0.0, "ladder.g0-e0.hpi.shape": "gauss"})
        return {"q": q, "M1": m}


@lru_cache(maxsize=4096)
def _loss_kraus(M: int, g: float) -> tuple:
    """Kraus operators of photon loss with probability g per photon: E_k |n> = sqrt(C(n, k) g^k (1-g)^(n-k)) |n-k>."""
    out = []
    for k in range(M):
        e = np.zeros((M, M))
        for x in range(k, M):
            e[x - k, x] = np.sqrt(comb(x, k) * g ** k * (1 - g) ** (x - k))
        if np.any(e):
            out.append(e)
    return tuple(out)


@lru_cache(maxsize=4096)
def _loss_super(M: int, g: float) -> np.ndarray:
    """The photon-loss channel on one (n, n') block as a matrix on its flattened entries: sum_k E_k (x) E_k."""
    return sum(np.kron(e, e) for e in _loss_kraus(M, g))


def _expm(h: np.ndarray, t: float) -> np.ndarray:
    """exp(-i 2 pi h t) for a Hermitian h (MHz) and t (us)."""
    w, v = np.linalg.eigh(h)
    return (v * np.exp(-1j * TAU * w * t)) @ v.conj().T


class CavityShots:
    """Density matrices of N shots on qutrit x Fock (index q * (n_max + 1) + n)."""

    def __init__(self, model: CavityModel, n: int, rng: np.random.Generator):
        self.m, self.rng = model, rng
        d, self.M = model.dim, model.n_max + 1
        self.rho = np.zeros((n, d, d), complex)
        self.rho[:, 0, 0] = 1.0
        self.t = 0.0
        self.E = model.energies()
        M = self.M
        nn = np.tile(np.arange(M), LEVELS)
        qq = np.repeat(np.arange(LEVELS), M)
        self.N, self.Q = nn, qq
        a = np.diag(np.sqrt(np.arange(1, M)), 1)                  # mode lowering
        I3, Im = np.eye(LEVELS), np.eye(M)
        self.adag = np.kron(I3, a.T)
        self.x_ge = np.kron(np.outer(I3[1], I3[0]), Im)          # |e><g|
        self.x_ef = np.kron(np.outer(I3[2], I3[1]), Im)          # |f><e|
        self.x_sb = np.kron(np.outer(I3[2], I3[0]), a)           # |f><g| a: |g, n+1> -> |f, n>

    def _free(self, t: float) -> np.ndarray:
        return np.exp(-1j * TAU * self.E * t)                     # diagonal

    def _apply(self, u: np.ndarray, idx=None):
        if idx is None:
            self.rho = u @ self.rho @ u.conj().T
        elif np.any(idx):
            self.rho[idx] = u @ self.rho[idx] @ u.conj().T

    def decay(self, t: float, idx=None):
        """Free evolution and decay over t (us)."""
        if t <= 0:
            return
        m, M, S = self.m, self.M, len(self.rho)
        f = self._free(t)
        self.rho = self.rho * f[None, :, None] * f.conj()[None, None, :]
        r = self.rho.reshape(S, LEVELS, M, LEVELS, M)
        # qubit amplitude damping: f -> e, then e -> g
        for hi, lo, T in ((2, 1, m.T1_ef), (1, 0, m.T1)):
            g = 1 - np.exp(-t / T)
            moved = g * r[:, hi, :, hi, :]
            keep = np.ones(LEVELS)
            keep[hi] = np.sqrt(1 - g)
            r = r * keep[None, :, None, None, None] * keep[None, None, None, :, None]
            r[:, lo, :, lo, :] += moved
        # extra pure dephasing up to T2, T2_ef
        def pure(T2, rate_amp):
            return min(1.0, np.exp(-t / T2) / np.exp(-t * rate_amp))
        dge = pure(m.T2, 1 / (2 * m.T1))
        def_ = pure(m.T2_ef, 1 / (2 * m.T1) + 1 / (2 * m.T1_ef))
        for (i, j), d in (((0, 1), dge), ((1, 2), def_), ((0, 2), dge * def_)):
            r[:, i, :, j, :] *= d
            r[:, j, :, i, :] *= d
        # photon loss
        if m.T1_m and np.isfinite(m.T1_m) and t / m.T1_m > 1e-9:
            sup = _loss_super(M, round(float(1 - np.exp(-t / m.T1_m)), 15))
            x = r.transpose(0, 1, 3, 2, 4).reshape(-1, M * M) @ sup.T        # (S, q, p, n, n') blocks
            r = x.reshape(S, LEVELS, LEVELS, M, M).transpose(0, 1, 3, 2, 4)
        self.rho = r.reshape(S, LEVELS * M, LEVELS * M)

    def pulse(self, p, index, axes, idx=None):
        m = self.m
        f, g = p.freq.at(index, axes), p.gain.at(index, axes)
        length, ph = p.length.at(index, axes), p.phase.at(index, axes)
        area, dur = _envelope(p, length)
        if p.line == m.qubit_line:
            if abs(f - m.f_ge) <= abs(f - m.f_ef):
                x, f0, rate, P = self.x_ge, m.f_ge, m.rabi_ge, (self.Q >= 1).astype(float)
            else:
                x, f0, rate, P = self.x_ef, m.f_ef, m.rabi_ef, (self.Q == 2).astype(float)
            omega = rate * g
        elif p.line == m.sideband_line:
            x, f0, P, omega = self.x_sb, m.f_ge + m.f_ef - m.f_m, (self.Q == 2).astype(float), m.rabi_sb * g
        elif p.line in m.mode_lines:
            x, f0, P, omega = self.adag, m.f_m, self.N.astype(float), m.disp_rate * g / np.pi
        else:
            return 0.0
        delta = f - f0
        phi = np.radians(ph)
        h = np.diag(self.E - delta * P) + (omega / 2) * (np.exp(-1j * phi) * x + np.exp(1j * phi) * x.conj().T)
        t0 = self.t + (dur - area) / 2
        u = _expm(h, area)
        u = (np.exp(-1j * TAU * delta * (t0 + area) * P)[:, None] * u) * np.exp(1j * TAU * delta * t0 * P)[None, :]
        # in the frame that the caller's decay(dur) completes: free(-(dur + area) / 2) U free((dur - area) / 2)
        u = self._free(-(dur + area) / 2)[:, None] * u * self._free((dur - area) / 2)[None, :]
        self._apply(u, idx)
        return dur

    def populations(self) -> np.ndarray:
        """(N, 3) qubit populations."""
        p = np.real(np.einsum("nii->ni", self.rho)).reshape(len(self.rho), LEVELS, self.M).sum(axis=2)
        return np.clip(p, 0, None)

    def photons(self) -> np.ndarray:
        """(N, n_max + 1) photon-number populations."""
        p = np.real(np.einsum("nii->ni", self.rho)).reshape(len(self.rho), LEVELS, self.M).sum(axis=1)
        return np.clip(p, 0, None)

    def read(self, lr, index, axes) -> np.ndarray:
        m, r = self.m, lr.readout
        f = lr.freq.at(index, axes)
        p = self.populations()
        p /= p.sum(axis=1, keepdims=True)
        u = self.rng.random(len(p))
        state = (u > p[:, 0]).astype(int) + (u > p[:, 0] + p[:, 1]).astype(int)
        centres = np.array([m.blob(f, r.gain, r.phase, s) for s in range(LEVELS)])
        iq = centres[state] + m.noise * (self.rng.standard_normal(len(p)) + 1j * self.rng.standard_normal(len(p)))
        keep = (self.Q[None, :] == state[:, None]).astype(float)              # project the qubit
        self.rho = self.rho * keep[:, :, None] * keep[:, None, :]
        tr = np.real(np.einsum("nii->n", self.rho))
        self.rho /= np.where(tr > 0, tr, 1.0)[:, None, None]
        return iq


# ---- storage modes through M1 -------------------------------------------------------------------------------------
@dataclass(frozen=True)
class StorageModel(CavityModel):
    """CavityModel plus storage modes, each coupled to M1 by a flux-driven beam splitter (the M1-S<k> swap), for the
    storage experiments (mmlab/storage.py). The state of a shot is a density matrix on qutrit x M1 Fock x one Fock
    ladder per storage (index order: qubit, M1, storages in `stors` order).

      * a pulse on a flux line (flux_low, flux_high) drives the row whose resonance is nearest its frequency: the
        beam splitter |n_M1, m_k> -> |n_M1 - 1, m_k + 1>, rate bs_rate[k] * gain (MHz per unit gain at the envelope
        peak; a full swap of one photon takes 1 / (2 rate gain) of envelope area), resonant at
        f_swap[k] + shift[k] gain^2 (the drive moves the resonance, autocal finding 2). During the pulse every other
        storage i is shifted by stark[i][k] gain^2 MHz per photon: the phase a pulse on one row leaves on another (the
        Floquet phase matrix comes out of the model; `phase_from` gives its value);
      * the storages sit in the frames of their swaps: no free evolution, no dispersive shift on the qubit; they lose
        photons with T1_s (inf: no loss);
      * qubit, sideband and manipulate pulses act as in CavityModel; a readout projects the qubit only.
    Decay is computed only for finite times (T1, T1_ef, T2, T2_ef, T1_m, T1_s: inf gives a coherent model, fast)."""
    stors: tuple = (4, 5)
    f_swap: tuple = (868.65, 1044.92)       # MHz, swap resonance at zero gain
    bs_rate: tuple = (2.2, 1.8)             # MHz per unit gain at the envelope peak (pi ~ 0.82 us at 0.28)
    shift: tuple = (2.0, -1.5)              # MHz per unit gain^2
    stark: tuple = ((0.0, 0.9), (-0.6, 0.0))   # stark[i][k]: MHz per gain^2 on storage i during a pulse on row k
    T1_s: float = float("inf")
    n_s: int = 1                            # Fock levels 0..n_s per storage
    flux_lines: tuple = ("flux_low", "flux_high")

    def row(self, stor: int) -> int:
        return self.stors.index(int(stor))

    def swap_freq(self, stor: int, gain: float) -> float:
        k = self.row(stor)
        return self.f_swap[k] + self.shift[k] * gain ** 2

    def swap_area(self, stor: int, gain: float, frac: float = 1.0) -> float:
        """Envelope area (us) of `frac` of a full swap of one photon at `gain`."""
        return frac / (2 * self.bs_rate[self.row(stor)] * gain)

    def phase_from(self, stor: int, src: int, gain_src: float, area_src: float, dur_src: float,
                   gain_stor: float) -> float:
        """The phase (deg) a pulse on row `stor` (at gain_stor, on its gain-shifted resonance) must add after one
        pulse on row `src` (gain, envelope area, duration) to stay coherent with the photon in storage `stor`: the Stark
        phase of the src pulse on that storage, minus the walk of the stor drive's frame against the storage while
        the src pulse plays (the drive sits shift * gain^2 above the idle storage). This is what the Floquet
        dataset's phase_from holds (the sign as the Stark amplification measures it)."""
        a, b = self.row(stor), self.row(src)
        return 360.0 * (self.stark[a][b] * gain_src ** 2 * area_src - self.shift[a] * gain_stor ** 2 * dur_src)

    def ideal_storage_values(self, swap_gain: float = 0.28, ramp_sigma: float = 0.005, floquet_gain: float = 0.12,
                             pi_frac: int = 4, floquet_sigma: float = 0.002, **kw) -> dict:
        """ideal_values() plus the pair targets M1-S<k> of a perfect calibration: the swap (flat_top, ramps of
        "":storage.ramp_sigma on a flux line) and the Floquet pulse (pi / pi_frac, preload_flattop) at their
        gain-shifted resonances, and the Floquet phase matrix of the model."""
        v = self.ideal_values(**kw)
        v[""] = {"storage.ramp_sigma": ramp_sigma, "manipulate.ramp_sigma": ramp_sigma}
        ramp = gauss_area(ramp_sigma, 6 * ramp_sigma)
        framp = gauss_area(floquet_sigma, 6 * floquet_sigma)
        for st in self.stors:
            area = self.swap_area(st, floquet_gain, 1.0 / pi_frac)
            dur = {o: self.swap_area(o, floquet_gain, 1.0 / pi_frac) - framp + 6 * floquet_sigma for o in self.stors}
            v[f"M1-S{st}"] = {
                "swap.freq": self.swap_freq(st, swap_gain), "swap.gain": swap_gain,
                "swap.pi": self.swap_area(st, swap_gain) - ramp, "swap.hpi": self.swap_area(st, swap_gain, 0.5) - ramp,
                "floquet.pi_frac": pi_frac, "floquet.freq": self.swap_freq(st, floquet_gain), "floquet.gain": floquet_gain,
                "floquet.length": area - framp, "floquet.ramp_sigma": floquet_sigma, "floquet.waveform": "preload_flattop",
                "floquet.gauss_sigma": -1.0, "floquet.gauss_n_sigma": 4.0,
                **{f"floquet.phase_from.M1-S{o}": (self.phase_from(st, o, floquet_gain,
                                                                    self.swap_area(o, floquet_gain, 1.0 / pi_frac),
                                                                    dur[o], floquet_gain) if o != st else 0.0)
                   for o in self.stors}}
        return v


class StorageShots(CavityShots):
    """Density matrices of N shots on qutrit x M1 x storages."""

    def __init__(self, model: StorageModel, n: int, rng: np.random.Generator):
        self.m, self.rng = model, rng
        M, S, ns = model.n_max + 1, len(model.stors), model.n_s + 1
        self.M, self.S, self.ns = M, S, ns
        dims = [LEVELS, M] + [ns] * S
        d = int(np.prod(dims))
        self.dims, self.d = dims, d
        self.rho = np.zeros((n, d, d), complex)
        self.rho[:, 0, 0] = 1.0
        self.t = 0.0

        def op(k, a):                   # operator `a` on subsystem k
            out = np.ones((1, 1))
            for j, dj in enumerate(dims):
                out = np.kron(out, a if j == k else np.eye(dj))
            return out

        def low(n_):
            return np.diag(np.sqrt(np.arange(1, n_)), 1)
        self.op = op
        I3 = np.eye(LEVELS)
        grid = np.indices(dims).reshape(len(dims), -1)
        self.Q, self.N = grid[0], grid[1]
        self.NS = grid[2:]
        n = np.arange(M)
        eg = model.kerr * n * (n - 1) / 2
        e_qm = np.concatenate([eg, eg + n * model.chi_ge, eg + n * (model.chi_ge + model.chi_ef)])   # (q, n) order
        self.E = e_qm[self.Q * M + self.N]
        a = op(1, low(M))
        self.adag = a.conj().T
        self.x_ge = op(0, np.outer(I3[1], I3[0]))
        self.x_ef = op(0, np.outer(I3[2], I3[1]))
        self.x_sb = op(0, np.outer(I3[2], I3[0])) @ a
        self.x_bs = [a @ op(2 + k, low(ns)).conj().T for k in range(S)]      # M1 photon -> storage k

    def _kraus(self, ks):
        r = self.rho
        self.rho = sum(k @ r @ k.conj().T for k in ks)

    def decay(self, t: float, idx=None):
        if t <= 0:
            return
        m = self.m
        f = self._free(t)
        self.rho = self.rho * f[None, :, None] * f.conj()[None, None, :]
        I3 = np.eye(LEVELS)
        fin = lambda T: T is not None and np.isfinite(T) and T > 0
        for hi, lo, T in ((2, 1, m.T1_ef), (1, 0, m.T1)):
            if fin(T):
                g = 1 - np.exp(-t / T)
                k0 = I3.copy()
                k0[hi, hi] = np.sqrt(1 - g)
                k1 = np.zeros((LEVELS, LEVELS))
                k1[lo, hi] = np.sqrt(g)
                self._kraus([self.op(0, k0), self.op(0, k1)])
        if fin(m.T2) and fin(m.T1):
            dge = min(1.0, np.exp(-t / m.T2) / np.exp(-t / (2 * m.T1)))
            def_ = min(1.0, np.exp(-t / m.T2_ef) / np.exp(-t * (1 / (2 * m.T1) + 1 / (2 * m.T1_ef)))) \
                if fin(m.T2_ef) and fin(m.T1_ef) else 1.0
            dq = np.ones((LEVELS, LEVELS))
            for (i, j), dd in (((0, 1), dge), ((1, 2), def_), ((0, 2), dge * def_)):
                dq[i, j] = dq[j, i] = dd
            self.rho = self.rho * dq[self.Q][:, self.Q][None]
        for k, (T, n_) in enumerate(((m.T1_m, self.M), *((m.T1_s, self.ns),) * self.S)):
            if fin(T) and t / T > 1e-9:
                g = round(float(1 - np.exp(-t / T)), 15)
                self._kraus([self.op(1 + k, e) for e in _loss_kraus(n_, g)])

    def pulse(self, p, index, axes, idx=None):
        m = self.m
        if p.line not in m.flux_lines:
            return super().pulse(p, index, axes, idx)
        f, g = p.freq.at(index, axes), p.gain.at(index, axes)
        length, ph = p.length.at(index, axes), p.phase.at(index, axes)
        area, dur = _envelope(p, length)
        k = int(np.argmin([abs(f - m.swap_freq(st, g)) for st in m.stors]))
        P = self.NS[k].astype(float)
        delta0 = f - m.f_swap[k]
        stark = sum(m.stark[i][k] * g ** 2 * self.NS[i] for i in range(self.S) if i != k)
        omega = m.bs_rate[k] * g
        phi = np.radians(ph)
        x = self.x_bs[k]
        h = np.diag(self.E - delta0 * P + m.shift[k] * g ** 2 * P + stark) + \
            (omega / 2) * (np.exp(-1j * phi) * x + np.exp(1j * phi) * x.conj().T)
        t0 = self.t + (dur - area) / 2
        u = _expm(h, area)
        u = (np.exp(-1j * TAU * delta0 * (t0 + area) * P)[:, None] * u) * np.exp(1j * TAU * delta0 * t0 * P)[None, :]
        u = self._free(-(dur + area) / 2)[:, None] * u * self._free((dur - area) / 2)[None, :]
        self._apply(u, idx)
        return dur

    def populations(self) -> np.ndarray:
        p = np.real(np.einsum("nii->ni", self.rho))
        return np.clip(np.stack([p[:, self.Q == q].sum(axis=1) for q in range(LEVELS)], axis=1), 0, None)

    def photons(self, mode: int = 0) -> np.ndarray:
        """(N, levels) photon-number populations of M1 (mode 0) or storage k (mode k + 1, in `stors` order)."""
        p = np.real(np.einsum("nii->ni", self.rho))
        lab = self.N if mode == 0 else self.NS[mode - 1]
        n = self.M if mode == 0 else self.ns
        return np.clip(np.stack([p[:, lab == j].sum(axis=1) for j in range(n)], axis=1), 0, None)


def simulate(low: Lowered, model: Model, reps: int, index: dict, rng: np.random.Generator) -> dict:
    """{read: complex IQ (reps,)} of one sweep point."""
    if isinstance(model, StorageModel):
        sh = StorageShots(model, reps, rng)
    elif isinstance(model, CavityModel):
        sh = CavityShots(model, reps, rng)
    else:
        sh = Shots(model, reps, rng)
    out = {}
    axes = low.all_axes

    def advance(t):
        sh.decay(t)
        sh.t += t

    def run(steps, index):
        for s in steps:
            if isinstance(s, LPlay):
                advance(sh.pulse(s.pulse, index, axes))
            elif isinstance(s, LDelay):
                advance(s.t.at(index, axes))
            elif isinstance(s, LParallel):
                durs = [sh.pulse(i.pulse, index, axes) for i in s.items if isinstance(i, LPlay)]
                for i in s.items:
                    if isinstance(i, LMeasure):
                        out[i.name] = sh.read(i.readout, index, axes)
                        durs.append(i.readout.readout.trig_offset + i.readout.readout.window_us)
                advance(max(durs) if durs else 0.0)
            elif isinstance(s, LMeasure):
                out[s.name] = sh.read(s.readout, index, axes)
                advance(s.readout.readout.trig_offset + s.readout.readout.window_us)
            elif isinstance(s, LBranch):
                r = s.readout.readout
                iq = sh.read(s.readout, index, axes)
                out[s.name] = iq
                advance(r.trig_offset + r.window_us + (0.2 if s.settle is None else s.settle) + (s.margin or 0.0))
                hit = iq.real >= float(r.threshold)
                dur = 0.0
                for b in s.ops:
                    for i in ((b,) if isinstance(b, LPlay) else b.items):
                        dur = max(dur, sh.pulse(i.pulse, index, axes, idx=hit))
                advance(dur)
            elif isinstance(s, LRepeat):
                for k in range(s.n):
                    run(s.steps, {**index, s.axis: k})
            elif isinstance(s, LRaw):
                raise NotImplementedError(f"the simulator cannot run raw step {s.name!r}")

    run(low.steps, index)
    return out


def _snap_lengths(steps, fabric, axes) -> list:
    """The lowered steps with every swept pulse length snapped to its generator's clock (as compile._gen_snap)."""
    def play(p: LPlay) -> LPlay:
        if not p.pulse.length.spans:
            return p
        return LPlay(replace(p.pulse, length=snap_pulse_steps(p.pulse.length, fabric(p.pulse.line), axes)))

    def one(s):
        if isinstance(s, LPlay):
            return play(s)
        if isinstance(s, LParallel):
            return replace(s, items=tuple(play(i) if isinstance(i, LPlay) else i for i in s.items))
        if isinstance(s, LBranch):
            return replace(s, ops=tuple(one(o) for o in s.ops))
        if isinstance(s, LRepeat):
            return replace(s, steps=tuple(one(o) for o in s.steps))
        return s
    return [one(s) for s in steps]


class Responder:
    """`respond(n_shots, reads_per_shot)` for the mock board: simulates the timeline last given to `load()` (run.acquire
    calls the mock's load_timeline before each acquisition). Shots in qick's order: repetitions outermost, then the
    sweep axes (outermost first), reads innermost; accumulated over the window (IQ x window cycles)."""

    def __init__(self, model: Model, seed: int = 0, ro_cycles_per_us: float = 307.2, time_quantum: float = 1 / 399.36):
        self.model, self.rng = model, np.random.default_rng(seed)
        self.ro_cycles_per_us, self.time_quantum = ro_cycles_per_us, time_quantum
        self.low: Lowered | None = None

    def load(self, tl: Timeline, fabric=None):
        """fabric(line) -> the generator's fabric clock (MHz) behind a line (the mock board passes it from its soccfg
        and the wiring): swept pulse lengths are then played at the steps the compiler plays and reports
        (timeline.snap_pulse_steps), not at the requested ones."""
        low = lower(tl, time_quantum=self.time_quantum)
        if fabric is not None:
            low = replace(low, steps=_snap_lengths(low.steps, fabric, low.all_axes))
        self.low = low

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
