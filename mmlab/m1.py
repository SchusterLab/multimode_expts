"""The manipulate-mode (M1) experiments as timelines (phase 2 of docs/labdev/rebuild.md): each is a function of the
typed device (`dev`, mmlab/core/device.py) that returns a `mmlab.core.run.Scan`. They replace the M1 port modules
that autocal's ladder and manipulate phases run (docs/labdev/sequencer.md, "M1").

    labdev submit bf5 mmlab.m1:run name=rung_ramsey transition=g1-e1 wait=0.01:3.71:75 detuning=0.2 --config ...
    labdev submit bf5 mmlab.m1:run name=parity_gain alpha=0:1.15:41 --config ...

Ladder (the photon ladder g<n>-e<n>, e<n>-f<n>, f<n>-g<n+1>; |n> prepared by dev.prep_fock):
  rung_ramsey, rung_amplitude_rabi, error_amplification (rungs and sidebands), sideband_spectroscopy,
  sideband_length_rabi, sideband_chevron (2D: frequency x length, one program), n1_map (2D: length x frequency).
Manipulate (M1 itself; parity by dev.parity, displacements in alpha by dev.M1.displace):
  parity_delay (revival time), parity_frequency (M1 frequency), cavity_ramsey (M1 frequency, T2), cavity_kerr (Kerr:
  cavity Ramsey at several alpha, one program), parity_gain (gain_to_alpha), m1_t1 (M1 T1).

Sequences are the ports' step by step (tests/labdev/test_m1_equivalence.py), with v1's table spacing: a gate-table
pulse has 10 ns before and after it (v1 custom_pulse). Where a timeline differs from its port, the function's docstring
says so (DEVIATION) and the equivalence test checks the difference exactly. Common deviations: as mmlab/qubit.py
(frame phases count every wait, swept waits snap to tProc cycles, no zero-gain phase-reset pulses), and:
  * sweeps that the port ran as one program per point (parity delay, parity frequency, length Rabi, the chevron's
    frequency, the N = 1 map's lengths) are hardware sweeps here: one program; x is the played value;
  * the parity wait is M1:revival_time from the end of the first pi/2 to the start of the second (the ParityDelay and
    ParityFreq ports added 30 ns of table gaps; the ParityGain port did not);
  * displacements are given in alpha (gain = alpha / M1:gain_to_alpha, not rounded to a DAC integer).

Estimators are fitting/'s where it has them (the contract of docs/labdev/fitting-contract.md). Four are local until
stream F moves the M1 fits into fitting/: the chevron centre, the N = 1 map optimum, the vacuum-parity width and the
Kerr traces' projection.
"""
from __future__ import annotations

import numpy as np

from mmlab.core.pulse import Envelope, Pulse, Sweep
from mmlab.core.run import Coord, Data, Outer, Scan
from mmlab.core.timeline import Timeline, delay, measure, play, repeat
from mmlab.qubit import (
    EA_GAP,
    GAP,
    _fit_error_amp,
    _fit_ramsey,
    _readout_tail,
    _relax,
    active_reset,
    fit_amp_rabi,
    fit_decay,
    fit_len_rabi,
    fit_qubit_line,
    parse_sweep,
)

MODE = "M1"
TABLE_GAP = 0.01            # v1 custom_pulse: 10 ns before and after a table pulse
EA_SETTLE = 0.2             # error amplification: wait before the preparation (v1 sync_all(0.2 us))
SB_TAIL = 0.05              # f0-g1 length Rabi / spectroscopy: wait before the readout


def _m(dev, mode=MODE):
    return dev.mode(mode)


def _table(*pulses) -> list:
    """A v1 gate table: each pulse with TABLE_GAP before and after it."""
    out = []
    for p in pulses:
        out += [delay(TABLE_GAP), play(p), delay(TABLE_GAP)]
    return out


def _leg_prep(dev, tr, mode=MODE) -> tuple[list, list]:
    """(pre, post) of a ladder transition, as v1 (error amplification's 'multiphoton' pulse type, autocal's
    _qubit_rung_pulses and sideband_pre): |n> in the mode; then for a transition that starts in e, g<n>-e<n> before
    and after; for one that starts in f (a sideband), g<n>-e<n> and e<n>-f<n> before and e<n>-f<n> after."""
    m = _m(dev, mode)
    n = tr.n
    pre: list = [dev.prep_fock(mode, n)]
    post: list = []
    if tr.leg == "ef":
        pre += _table(m.rung("ge", n).pi())
        post = _table(m.rung("ge", n).pi())
    elif tr.leg == "sb":
        pre += _table(m.rung("ge", n).pi(), m.rung("ef", n).pi())
        post = _table(m.rung("ef", n).pi())
    return pre, post


def _sweep(s, name):
    return Sweep(s.start, s.stop, s.n, name)


def _principal(z) -> np.ndarray:
    """A complex array projected on its principal axis in the IQ plane (any shape)."""
    z = np.asarray(z)
    zc = z - z.mean()
    if not np.any(zc):
        return z.real
    w = np.linalg.eigh(np.cov(np.stack([zc.real.ravel(), zc.imag.ravel()])))[1][:, -1]
    return zc.real * w[0] + zc.imag * w[1]


# ---- the ladder -----------------------------------------------------------------------------------------------------
def rung_ramsey(dev, transition: str, wait: Sweep, detuning: float = 0.2, mode: str = MODE, reps: int = 250,
                relax: float | None = None) -> Scan:
    """Ramsey of a qubit rung with n photons (port t2_ramsey with autocal's ramsey_pre): 0.1 us, |n> [g<n>-e<n> for
    an e rung], pi/2 (frame), 10 ns, wait, 10 ns, pi/2 (frame), [g<n>-e<n>], 25 ns, readout. The pi/2 is the rung's pi
    pulse at half its gain (autocal: the rung's pi/2 entries are not calibrated, except g0-e0).
    DEVIATIONS: as mmlab.qubit.ramsey (labelled wait, frame phase over every wait), and the pi/2 gain is pi gain / 2
    (the port: v1 integer division of the DAC gain, at most 0.5 DAC = 1.5e-5 lower). Estimator: fitting.ramsey on the
    principal-axis signal; `delta` = f_rung - f_pulse (add it to M1:ladder.<rung>.pi.freq)."""
    m = _m(dev, mode)
    tr = m.ladder(transition)
    if tr.leg == "sb":
        raise ValueError("rung_ramsey drives a qubit rung (g<n>-e<n> or e<n>-f<n>), not a sideband")
    pi = tr.pi()
    hp = pi.with_(gain=pi.gain / 2, name=f"{mode}.{transition}.half_pi")
    frame = f"{mode}.{transition}"
    pre, post = _leg_prep(dev, tr, mode)
    q = dev.q
    w = _sweep(wait, "wait")
    tl = Timeline(delay(0.1), pre, play(hp, frame), delay(GAP), delay(w), delay(GAP), play(hp, frame), post,
                  _readout_tail(q, relax=relax), frames={frame: detuning}, name="rung_ramsey")
    return Scan(f"rung_ramsey_{transition}", tl, [Coord("wait", "us")], _fit_ramsey(detuning), reps=reps,
                meta=dict(transition=transition, wait=[w.start, w.stop, w.n], detuning=detuning, mode=mode,
                          relax=_relax(q, relax)))


def rung_amplitude_rabi(dev, transition: str, gain: Sweep, mode: str = MODE, reps: int = 100,
                        relax: float | None = None) -> Scan:
    """Amplitude Rabi of a qubit rung (port amplitude_rabi with autocal's amprabi_pre): |n> [g<n>-e<n>], the rung's
    pi pulse with the gain swept, [g<n>-e<n>], 25 ns, readout. Estimator: fitting.rabi.fit_amplitude_rabi; `pi_gain`
    is M1:ladder.<rung>.pi.gain."""
    tr = _m(dev, mode).ladder(transition)
    if tr.leg == "sb":
        raise ValueError("rung_amplitude_rabi drives a qubit rung, not a sideband (use sideband_length_rabi)")
    g = _sweep(gain, "gain")
    pre, post = _leg_prep(dev, tr, mode)
    tl = Timeline(pre, play(tr.pi(gain=g)), post, _readout_tail(dev.q, relax=relax), name="rung_amplitude_rabi")
    return Scan(f"rung_amplitude_rabi_{transition}", tl, [Coord("gain", "fraction", g.values(), param="gain")],
                fit_amp_rabi, reps=reps,
                meta=dict(transition=transition, gain=[g.start, g.stop, g.n], mode=mode, relax=_relax(dev.q, relax)))


def error_amplification(dev, transition: str, x: Sweep, kind: str = "pi", parameter: str = "gain", n_max: int = 10,
                        n_start: int = 1, n_step: int = 1, phase: float = 0.0, mode: str = MODE, reps: int = 100,
                        relax: float | None = None) -> Scan:
    """Error amplification of a ladder pulse (port error_amplification, pulse type ['multiphoton', transition, kind]):
    0.2 us, the preparation of the transition (|n>, then g<n>-e<n> [and e<n>-f<n> for a sideband]), N repetitions as
    mmlab.qubit.error_amplification (gain: 2 N pi_frac pulses; frequency: 2 N groups at phases 0, phase+180, phase,
    ...), EA_GAP between, the un-preparation (g<n>-e<n> for an e rung, e<n>-f<n> for a sideband), 25 ns, readout.
    One timeline per N. Estimator: the product of the rows scaled to the final state (g; e for a sideband: f -> e by
    the closing e<n>-f<n>); `best` is the gain (fraction) or the frequency (MHz)."""
    tr = _m(dev, mode).ladder(transition)
    base = tr.pi() if kind == "pi" else tr.hpi()
    pi_frac = 1 if kind == "pi" else 2
    sw = _sweep(x, "x")
    pre, post = _leg_prep(dev, tr, mode)
    ns = tuple(int(n) for n in np.arange(n_start, n_max + n_step, n_step))

    def build(n):
        if parameter == "gain":
            pulses: list = [repeat(2 * n * pi_frac, play(base.with_(gain=sw)), delay(EA_GAP))]
        elif parameter == "frequency":
            p, pulses, reg, ph = base.with_(freq=sw), [], 0.0, phase
            for _ in range(2 * n):
                pulses += [play(p.with_(phase=reg)), delay(EA_GAP)] * pi_frac
                ph = (ph + 180) % 360
                reg = ph
        else:
            raise ValueError("parameter must be 'gain' or 'frequency'")
        return Timeline(delay(EA_SETTLE), pre, pulses, post, _readout_tail(dev.q, relax=relax),
                        name="error_amplification")

    final = "e" if tr.leg == "sb" else "g"
    return Scan(f"error_amplification_{transition}_{kind}_{parameter}", None,
                [Coord("x", "fraction" if parameter == "gain" else "MHz", sw.values(), param=parameter[:4])],
                _fit_error_amp(dev.q.readout.Ig, dev.q.readout.Ie, final), reps=reps, outer=Outer("n", ns, build),
                meta=dict(transition=transition, x=[x.start, x.stop, x.n], kind=kind, parameter=parameter, n=list(ns),
                          phase=phase, final=final, mode=mode, relax=_relax(dev.q, relax)))


def sideband_spectroscopy(dev, n: int, freq: Sweep, gain: float = 1000 / 32766, length: float = 20.0,
                          mode: str = MODE, reps: int = 500, relax: float | None = None) -> Scan:
    """f<n>-g<n+1> spectroscopy (port pulse_probe_f0g1_spectroscopy with autocal's sideband_pre): |n>, g<n>-e<n>,
    e<n>-f<n>, a const probe on the sideband line with its frequency swept, 50 ns, readout. The qubit reads g where the
    probe moved f into a photon. Estimator: fitting.spectroscopy.fit_lorentzian; `freq` places the chevron."""
    tr = _m(dev, mode).sideband(n)
    f = _sweep(freq, "freq")
    pre, _ = _leg_prep(dev, tr, mode)
    probe = Pulse("sideband", f, float(gain), float(length), Envelope("const"), name=f"probe_{tr.name}")
    q = dev.q
    tl = Timeline(pre, play(probe), delay(SB_TAIL), measure(q.readout), delay(_relax(q, relax)),
                  name="sideband_spectroscopy")
    return Scan(f"sideband_spectroscopy_{tr.name}", tl, [Coord("freq", "MHz", f.values(), param="freq")],
                fit_qubit_line, reps=reps,
                meta=dict(n=n, freq=[f.start, f.stop, f.n], gain=gain, length=length, mode=mode, relax=_relax(q, relax)))


def _sideband_test(dev, n, length, gain, freq, mode, relax):
    """The f0-g1 length Rabi sequence (port length_rabi_f0g1_general with sideband_pre): |n>, g<n>-e<n>, e<n>-f<n>,
    the sideband (a table pulse), 50 ns, 25 ns, readout."""
    tr = _m(dev, mode).sideband(n)
    over: dict = dict(length=length)
    if gain is not None:
        over["gain"] = gain
    if freq is not None:
        over["freq"] = freq
    pre, _ = _leg_prep(dev, tr, mode)
    return tr, Timeline(pre, _table(tr.pi(**over)), delay(SB_TAIL), _readout_tail(dev.q, relax=relax),
                        name="sideband_length_rabi")


def sideband_length_rabi(dev, n: int, length: Sweep, gain: float | None = None, freq: float | None = None,
                         mode: str = MODE, reps: int = 100, relax: float | None = None) -> Scan:
    """Length Rabi of the f<n>-g<n+1> sideband (port length_rabi_f0g1_general): the flat_top plateau is a hardware
    sweep (one program; the port ran one per length). DEVIATION: the ramps use the ladder's sigma
    (M1:ladder.f<n>-g<n+1>.pi.sigma; the port used "":manipulate.ramp_sigma; 0.005 us in both on every stored set).
    Estimator: fitting.rabi.fit_length_rabi; `pi_length` is M1:ladder.f<n>-g<n+1>.pi.length."""
    L = _sweep(length, "length")
    tr, tl = _sideband_test(dev, n, L, gain, freq, mode, relax)
    return Scan(f"sideband_length_rabi_{tr.name}", tl, [Coord("length", "us", L.values(), param="length")],
                fit_len_rabi, reps=reps,
                meta=dict(n=n, length=[L.start, L.stop, L.n], gain=gain, freq=freq, mode=mode,
                          relax=_relax(dev.q, relax)))


def sideband_chevron(dev, n: int, freq: Sweep, length: Sweep, gain: float | None = None, mode: str = MODE,
                     reps: int = 100, relax: float | None = None) -> Scan:
    """The sideband length Rabi over a frequency window: frequency (outer) x plateau length (inner), both hardware
    sweeps in one program (the port ran one length-Rabi job per frequency, autocal's SweepRunner). Estimator: the
    contrast of each frequency row (its peak to peak), a Lorentzian through it: `freq` (local until stream F)."""
    f, L = _sweep(freq, "freq"), _sweep(length, "length")
    tr, tl = _sideband_test(dev, n, L, gain, f, mode, relax)
    return Scan(f"sideband_chevron_{tr.name}", tl,
                [Coord("freq", "MHz", f.values(), param="freq"), Coord("length", "us", L.values(), param="length")],
                fit_chevron, reps=reps,
                meta=dict(n=n, freq=[f.start, f.stop, f.n], length=[L.start, L.stop, L.n], gain=gain, mode=mode,
                          relax=_relax(dev.q, relax)))


def n1_map(dev, n: int, freq: Sweep, length: Sweep, phase: float = 0.0, mode: str = MODE, reps: int = 250,
           relax: float | None = None) -> Scan:
    """The single-pulse (N = 1) map of a sideband (port error_amplification_2d with n_pulses [1], y_param length, as
    autocal's ladder.<sb>.n1_map): 0.2 us, |n>, g<n>-e<n>, e<n>-f<n>, one sideband pulse with frequency (outer loop)
    and plateau length (inner loop) swept, EA_GAP, e<n>-f<n>, 25 ns, readout. One program (the port ran one per
    length).
    Estimator: per length row a Gaussian of the success (1 - P(e): the photon went in) against the frequency; the
    median of the rows with a centre inside and contrast > 0.15 (autocal's _n1_eval; local until stream F)."""
    tr = _m(dev, mode).sideband(n)
    f, L = _sweep(freq, "freq"), _sweep(length, "length")
    pre, post = _leg_prep(dev, tr, mode)
    old = tr.freq
    tl = Timeline(delay(EA_SETTLE), pre, play(tr.pi(freq=f, length=L, phase=phase)), delay(EA_GAP), post,
                  _readout_tail(dev.q, relax=relax), name="n1_map")
    q = dev.q
    return Scan(f"n1_map_{tr.name}", tl,
                [Coord("freq", "MHz", f.values(), param="freq"), Coord("length", "us", L.values(), param="length")],
                _fit_n1(q.readout.Ig, q.readout.Ie, old), reps=reps,
                meta=dict(n=n, freq=[f.start, f.stop, f.n], length=[L.start, L.stop, L.n], phase=phase, mode=mode,
                          relax=_relax(q, relax)))


# ---- M1 itself ------------------------------------------------------------------------------------------------------
def parity_delay(dev, wait: Sweep, n: int = 1, second_phase: float = 0.0, mode: str = MODE, reps: int = 200,
                 relax: float | None = None) -> Scan:
    """The parity revival (port parity_delay with param_to_calib='length'): 0.2 us, |n>, pi/2, wait (swept, hardware
    loop), pi/2 at `second_phase`, 25 ns, readout. With one photon the qubit goes from e (wait 0) to g at the revival.
    DEVIATIONS: the wait is the time between the pi/2 pulses (the port's table added 30 ns to it: 10 ns after the
    first pi/2 and 20 ns before the second); the first pi/2 starts 10 ns after the preparation (port 20 ns); 25 ns
    from the second pi/2 to the readout (port 35 ns). Estimator: fitting.rabi.fit_length_rabi; `pi_length` is
    M1:revival_time (in the native meaning: the parity wait between the pulses)."""
    q = dev.q
    w = _sweep(wait, "wait")
    tl = Timeline(delay(0.2), dev.prep_fock(mode, n), play(q.ge.hpi()), delay(w), play(q.ge.hpi(phase=second_phase)),
                  _readout_tail(q, relax=relax), name="parity_delay")
    return Scan("parity_delay", tl, [Coord("wait", "us")], fit_revival, reps=reps,
                meta=dict(wait=[w.start, w.stop, w.n], n=n, second_phase=second_phase, mode=mode,
                          relax=_relax(q, relax)))


def parity_frequency(dev, freq: Sweep, alpha: float | None = None, gain: float | None = 1000 / 32766,
                     sigma: float = 0.1, mode: str = MODE, reps: int = 500, relax: float | None = None) -> Scan:
    """Parity against the displacement frequency (port parity_freq with displace=(True, sigma, gain)): a Gaussian
    displacement on the manipulate line with its frequency swept (hardware loop; the port ran one program per point),
    10 ns, the parity (second pi/2 at 0: vacuum ends in e), 25 ns, readout. Give `alpha` (|alpha| on resonance) or
    `gain` (the port's fixed gain, default 1000 DAC).
    DEVIATIONS: the parity wait is M1:revival_time between the pulses (port + 30 ns); 25 ns before the readout
    (port 35 ns). Estimator: fitting.spectroscopy.fit_lorentzian; `freq` is M1:freq."""
    m = _m(dev, mode)
    f = _sweep(freq, "freq")
    disp = (m.displace(alpha, freq=f, sigma=sigma) if alpha is not None
            else m.displace(0.0, freq=f, gain=gain, sigma=sigma))
    q = dev.q
    tl = Timeline(play(disp), delay(TABLE_GAP), dev.parity(mode, second_phase=0.0), _readout_tail(q, relax=relax),
                  name="parity_frequency")
    return Scan("parity_frequency", tl, [Coord("freq", "MHz", f.values(), param="freq")], fit_qubit_line, reps=reps,
                meta=dict(freq=[f.start, f.stop, f.n], alpha=alpha, gain=disp.gain, sigma=sigma, mode=mode,
                          relax=_relax(q, relax)))


def _cavity_ramsey_tl(dev, w, detuning, alpha, mode, relax):
    m, q = _m(dev, mode), dev.q
    return Timeline(play(m.displace(alpha), mode), delay(GAP), delay(w), delay(GAP), play(m.displace(alpha), mode),
                    delay(GAP), play(q.ge.slow_pi()), _readout_tail(q, relax=relax), frames={mode: detuning},
                    name="cavity_ramsey")


def cavity_ramsey(dev, wait: Sweep, detuning: float = 3.0, alpha: float = 0.38, mode: str = MODE, reps: int = 500,
                  relax: float | None = None) -> Scan:
    """Ramsey of the mode (port t2_cavity with user_defined_pulse, as autocal's manipulate.cavity_ramsey):
    displacement |alpha> (frame), 10 ns, wait, 10 ns, displacement (frame: 360 * detuning * waits), 10 ns, the slow
    qubit pi (q:qubit.slow_pi_*: flips the qubit only with the mode empty), 25 ns, readout.
    DEVIATIONS: as mmlab.qubit.ramsey (labelled wait, the frame phase over every wait); the displacement gain is
    alpha / gain_to_alpha (port: rounded to a DAC integer). Estimator: fitting.ramsey; `delta` = M1 frequency - drive
    frequency (add it to M1:freq), `decay` the mode's T2 (of the coherent state)."""
    w = _sweep(wait, "wait")
    tl = _cavity_ramsey_tl(dev, w, detuning, alpha, mode, relax)
    return Scan("cavity_ramsey", tl, [Coord("wait", "us")], _fit_ramsey(detuning), reps=reps,
                meta=dict(wait=[w.start, w.stop, w.n], detuning=detuning, alpha=alpha, mode=mode,
                          relax=_relax(dev.q, relax)))


def cavity_kerr(dev, wait: Sweep, alpha: Sweep, detuning: float = 3.0, mode: str = MODE, reps: int = 300,
                relax: float | None = None) -> Scan:
    """The cavity Ramsey at several displacements (port t2_cavity_displacement's gain sweep): alpha (outer) x wait
    (inner), both hardware sweeps in one program; both displacements share the alpha axis. Estimator:
    fitting.cavity_kerr.fit_kerr_ramsey on the traces: `kerr_khz` (M1:kerr = kerr_khz / 1000), `alpha_scale`,
    `detuning_khz` = f_mode - f_drive."""
    w, a = _sweep(wait, "wait"), _sweep(alpha, "alpha")
    tl = _cavity_ramsey_tl(dev, w, detuning, a, mode, relax)
    m = _m(dev, mode)
    return Scan("cavity_kerr", tl, [Coord("alpha", "", a.values()), Coord("wait", "us")],
                _fit_kerr(detuning, m.freq, m.gain_to_alpha), reps=reps,
                meta=dict(wait=[w.start, w.stop, w.n], alpha=[a.start, a.stop, a.n], detuning=detuning, mode=mode,
                          relax=_relax(dev.q, relax)))


def parity_gain(dev, alpha: Sweep, both_signs: bool = True, reset: bool = True, mode: str = MODE, reps: int = 2000,
                relax: float | None = None) -> Scan:
    """Parity against the displacement amplitude (port parity_gain with autocal's manipulate.gain_to_alpha settings):
    [active reset with g herald and parity herald], displacement (gain swept as alpha / gain_to_alpha), the parity
    with the second pi/2 at 180 (vacuum -> g) and, with both_signs, at 0 in the same program (axis "sign"; the port
    ran a second program, pulse_correction). Single shots. Estimator: P(e) of the shots (kept by the heralds), parity
    (minus - plus) / 2, the vacuum width fit y = c exp(-2 (k gain)^2): `gain_to_alpha` = k (|alpha| per unit gain:
    M1:gain_to_alpha), `alpha_scale` = c (local until stream F). The x of the fit is the played gain."""
    m, q = _m(dev, mode), dev.q
    a = _sweep(alpha, "alpha")
    disp = m.displace(a)
    sign = Sweep(180.0, 0.0, 2, "sign") if both_signs else 180.0
    pre = active_reset_m1(dev, mode) if reset else []
    tl = Timeline(pre, play(disp), dev.parity(mode, second_phase=sign), _readout_tail(q, relax=relax),
                  name="parity_gain")
    coords = [Coord("alpha", "fraction", disp.gain.values(), param="gain")] + \
             ([Coord("sign", "deg", [180.0, 0.0])] if both_signs else [])
    return Scan("parity_gain", tl, coords, _fit_parity_gain(q.readout.threshold, m.gain_to_alpha, both_signs, reset),
                reps=reps, shots=True,
                meta=dict(alpha=[a.start, a.stop, a.n], both_signs=both_signs, reset=reset, mode=mode,
                          relax=_relax(q, relax)))


def m1_t1(dev, wait: Sweep, n: int = 1, mode: str = MODE, reps: int = 200, relax: float | None = None) -> Scan:
    """T1 of the mode (as port t1_cavity_mode's 'map' readout): |n>, wait, the last photon's preparation backwards
    (f<n-1>-g<n>, e<n-1>-f<n-1>, g<n-1>-e<n-1>: the qubit ends in e while the photon is there), 25 ns, readout.
    Estimator: fitting.decay.fit_t1 on the signal (n = 1: the photon's T1)."""
    m, q = _m(dev, mode), dev.q
    w = _sweep(wait, "wait")
    k = int(n) - 1
    back = _table(m.rung("sb", k).pi(), m.rung("ef", k).pi(), m.rung("ge", k).pi())
    tl = Timeline(dev.prep_fock(mode, n), delay(w), back, _readout_tail(q, relax=relax), name="m1_t1")
    return Scan("m1_t1", tl, [Coord("wait", "us")], fit_decay, reps=reps,
                meta=dict(wait=[w.start, w.stop, w.n], n=n, mode=mode, relax=_relax(q, relax)))


def active_reset_m1(dev, mode: str = MODE) -> Timeline:
    """autocal's manipulate settings (AR): the qubit reset without ef, the g herald, then the parity herald (v1
    post_selection_measure(parity=True): the parity at second phase 180, readout, 2 us). Reads: reset_ge, herald,
    herald_parity."""
    q = dev.q
    ar = q.active_reset
    ro = ar.readout.with_(threshold=ar.threshold)
    return Timeline(active_reset(q, ef=False, herald=True), dev.parity(mode, second_phase=180.0),
                    measure(ro, "herald_parity"), delay(ar.wait), name="active_reset_m1")


# ---- estimators (local until stream F moves them to fitting/) --------------------------------------------------------
def fit_revival(d: Data) -> dict:
    """fitting.rabi.assess_length_rabi on the parity-delay trace (x = the wait): `pi_length` (and `revival_time`) is
    the wait at the first turning point, M1:revival_time."""
    from fitting.rabi import assess_length_rabi
    from mmlab.qubit import _with_curve, signal
    x = d.x["wait"]
    r = dict(assess_length_rabi(x, signal(d)))
    r["revival_time"], r["revival_time_err"] = r.get("pi_length"), r.get("pi_length_err")
    return _with_curve(r, x)


def fit_chevron(d: Data) -> dict:
    """The sideband frequency of a chevron: the peak-to-peak contrast of each frequency row and a Lorentzian through
    it (the centre where the swap is complete); `freq` with `freq_err`."""
    from fitting.spectroscopy import fit_lorentzian
    f = np.asarray(d.x["freq"], float)
    s = _principal(d.z["m"])
    contrast = s.max(axis=1) - s.min(axis=1)
    r = dict(fit_lorentzian(f, contrast, drop_ends=False))
    best = r.get("f0")
    ok = bool(r.get("ok")) and best is not None and bool(f.min() < best < f.max())
    return dict(ok=ok, reason="" if ok else (r.get("reason") or "no chevron centre inside the sweep"),
                freq=best, freq_err=r.get("f0_err"), contrast_max=float(contrast.max()),
                freq_max_contrast=float(f[int(np.argmax(contrast))]), _arrays=dict(contrast=contrast))


def _fit_n1(ig: float, ie: float, old: float, min_rows: int = 3, max_spread: float = 0.05, max_jump: float = 0.3):
    def fit(d: Data) -> dict:
        from scipy.optimize import curve_fit
        x = np.asarray(d.x["freq"], float)
        pe = (np.real(np.asarray(d.z["m"])) - ig) / (ie - ig)
        succ = np.clip(1 - pe, 0, 1).T                  # (length, freq); the photon went in: g after the e-f pi

        def g(xx, a, x0, s, b):
            return b + a * np.exp(-((xx - x0) / s) ** 2 / 2)
        cs = []
        for row in succ:
            try:
                p, _ = curve_fit(g, x, row, p0=[row.max() - row.min(), x[np.argmax(row)], 0.4, row.min()])
                if x[0] < p[1] < x[-1] and p[0] > 0.15:
                    cs.append(float(p[1]))
            except Exception:       # noqa: BLE001
                pass
        c = float(np.median(cs)) if cs else float("nan")
        spread = float(1.4826 * np.median(np.abs(np.asarray(cs) - c))) if len(cs) > 1 else float("nan")
        ok = len(cs) >= min_rows and spread < max_spread and abs(c - old) < max_jump
        reason = "" if ok else (f"only {len(cs)} of {len(succ)} length rows fit" if len(cs) < min_rows else
                                f"rows disagree (spread {1e3 * spread:.0f} kHz)" if not spread < max_spread else
                                f"N = 1 optimum {1e3 * (c - old):+.0f} kHz from the stored value")
        return dict(ok=bool(ok), reason=reason, freq=c, freq_err=spread, n_rows=len(cs), change=c - old,
                    _arrays=dict(success=succ))
    return fit


def _fit_kerr(detuning: float, f_drive: float, g2a: float):
    def fit(d: Data) -> dict:
        from fitting.cavity_kerr import fit_kerr_ramsey
        t = np.asarray(d.x["wait"], float)
        a = np.asarray(d.x["alpha"], float)
        y = _principal(d.z["m"])
        traces = [(t, y[i], a[i] / g2a, f_drive) for i in range(len(a)) if a[i] > 0]
        r = dict(fit_kerr_ramsey(traces, detuning, g2a))
        out = {k: v for k, v in r.items() if not k.startswith("_")}
        if np.isfinite(out.get("kerr_khz", np.nan)):
            out["kerr"], out["kerr_err"] = out["kerr_khz"] / 1e3, out.get("kerr_khz_err", np.nan) / 1e3
        return out
    return fit


def vacuum_parity_fit(x, y, k0: float) -> dict:
    """y = c exp(-2 (k x)^2), least squares (autocal's vacuum_width_fit with the offset fixed at 0): k (|alpha| per
    unit gain), c, their errors, the rms residual."""
    from scipy.optimize import least_squares
    x, y = np.asarray(x, float), np.asarray(y, float)
    good = np.isfinite(y)
    x, y = x[good], y[good]
    r = least_squares(lambda p: p[0] * np.exp(-2 * (p[1] * x) ** 2) - y, [y[0] if y[0] > 0 else 1.0, k0],
                      x_scale=[0.1, abs(k0) / 10 or 1.0])
    s2 = float(np.sum(r.fun ** 2) / max(1, len(y) - 2))
    sp = np.sqrt(np.diag(np.linalg.pinv(r.jac.T @ r.jac) * s2))
    return dict(gain_to_alpha=float(abs(r.x[1])), gain_to_alpha_err=float(sp[1]), alpha_scale=float(r.x[0]),
                alpha_scale_err=float(sp[0]), rms=float(np.sqrt(s2)))


def _fit_parity_gain(threshold, g2a, both_signs, reset, max_err=0.015, c_range=(0.85, 1.05)):
    def fit(d: Data) -> dict:
        x = np.asarray(d.x["alpha"], float)
        z = np.asarray(d.shots["m"])                      # (reps, points[, sign])
        e = z.real > threshold
        keep = np.ones_like(e, bool)
        if reset:
            for h in ("herald", "herald_parity"):
                keep &= ~(np.asarray(d.shots[h]).real > threshold)
        n_keep = keep.sum(axis=0)
        pe = np.where(n_keep > 0, (e & keep).sum(axis=0) / np.maximum(n_keep, 1), np.nan)
        par = 1 - 2 * pe
        parity = (par[:, 0] - par[:, 1]) / 2 if both_signs else par
        r = vacuum_parity_fit(x, parity, g2a)
        rel = r["gain_to_alpha_err"] / r["gain_to_alpha"]
        ok = rel < max_err and c_range[0] < r["alpha_scale"] < c_range[1]
        reason = "" if ok else (f"gain_to_alpha error {100 * rel:.2f} % >= {100 * max_err} %" if not rel < max_err
                                else f"contrast {r['alpha_scale']:.3f} outside {c_range}")
        xc = np.linspace(x.min(), x.max(), 400)
        return dict(r, ok=bool(ok), reason=reason, kept=float(keep.mean()),
                    _curve=(xc, r["alpha_scale"] * np.exp(-2 * (r["gain_to_alpha"] * xc) ** 2)),
                    _arrays=dict(parity=parity))
    return fit


# ---- the job entry ----------------------------------------------------------------------------------------------------
EXPERIMENTS = dict(rung_ramsey=rung_ramsey, rung_amplitude_rabi=rung_amplitude_rabi,
                   error_amplification=error_amplification, sideband_spectroscopy=sideband_spectroscopy,
                   sideband_length_rabi=sideband_length_rabi, sideband_chevron=sideband_chevron, n1_map=n1_map,
                   parity_delay=parity_delay, parity_frequency=parity_frequency, cavity_ramsey=cavity_ramsey,
                   cavity_kerr=cavity_kerr, parity_gain=parity_gain, m1_t1=m1_t1)
INTS = ("reps", "n", "n_max", "n_start", "n_step")
BOOLS = ("both_signs", "reset")
STRS = ("transition", "kind", "parameter", "mode")


def _is_sweep(v) -> bool:
    return isinstance(v, Sweep) or (isinstance(v, str) and (":" in v or v.strip().startswith("["))) or \
        (isinstance(v, (list, tuple)) and len(v) == 3)


def build(dev, name: str, **params) -> Scan:
    """The experiment `name` with job parameters (from the command line: sweeps as 'start:stop:n', counts to int,
    flags to bool, other numbers to float)."""
    if name not in EXPERIMENTS:
        raise KeyError(f"no M1 experiment {name!r}; there are {sorted(EXPERIMENTS)}")
    kw: dict = {}
    for k, v in params.items():
        if k in STRS:
            kw[k] = str(v)
        elif _is_sweep(v):
            kw[k] = parse_sweep(v)
        elif k in INTS:
            kw[k] = int(v)
        elif k in BOOLS:
            kw[k] = v.lower() in ("1", "true", "yes") if isinstance(v, str) else bool(v)
        elif isinstance(v, str):
            kw[k] = float(v)
        else:
            kw[k] = v
    return EXPERIMENTS[name](dev, **kw)


def run(ctx, name: str, coupler_A: float | str | None = None, avoid_yoko: bool | str = False, sim=None, **params):
    """A labdev job: one M1 experiment, one run (as mmlab.qubit:run). Needs a native configuration."""
    from mmlab.core.device import Device
    from mmlab.core.run import run as run_scan
    from mmlab.qubit import _plain_params, set_coupler
    dev = Device.from_ctx(ctx)
    scan = build(dev, name, **params)
    if str(avoid_yoko).lower() not in ("1", "true", "yes"):
        amps = dev.get("", "coupler.current") if coupler_A in (None, "") else float(coupler_A)
        if amps is None:
            raise RuntimeError("no coupler current: pass coupler_A (A) or avoid_yoko=true")
        set_coupler(ctx, amps, log=getattr(ctx, "log", print) if callable(getattr(ctx, "log", None)) else print)
    tl0 = next(iter(scan.timelines()))[1]
    return run_scan(ctx, scan, wiring=ctx.device().get("mm_hw"), sim=sim,
                    extra=dict(experiment=f"m1.{name}", job_params=_plain_params(params), coupler_A=coupler_A,
                               reads=list(tl0.reads())))
