"""The qubit experiments as timelines (phase 1 of docs/labdev/rebuild.md): each is a function that returns a
`mmlab.core.run.Scan` (timeline + coordinates + estimator). They replace the qubit port modules.

    labdev submit bf5 mmlab.qubit:run name=ramsey wait=0.01:10.01:101 detuning=1.0 coupler_A=0.0004 --config rebuild-0.40mA
    labdev submit bf5 mmlab.qubit:run name=amplitude_rabi gain=0:0.55:151 transition=ef

`q` is the typed qubit of the device model: `dev.q` (mmlab.core.device): `q.ge.pi()`, `q.ef.hpi()`, `q.readout`,
`q.active_reset`. The job entry builds it with `Device.from_ctx(ctx)` (native keys: a config branch such as
`rebuild-native-0.40mA`).

Sequences are the ports' (mmlab/experiments/single_qubit/*), step by step, so that the two compile to the same pulses
(tests/labdev/test_sequencer_equivalence.py). Small waits that v1 had (10 ns between pulses, 25 ns before a readout,
the 0.1 us after an active reset) are kept as explicit delays. Where a timeline differs from its port, the
function's docstring says so (DEVIATION) and the equivalence test checks the difference exactly. The common ones:
  * v1 clock bugs are not reproduced (docs/labdev/v1-clock-bugs.md): waits and lengths are what they say;
  * the frame phase counts every wait (Ramsey, echo): the second pi/2 has 360 * detuning * (all waits) instead of
    360 * detuning * (swept part) - a constant phase offset of the fringe, no change of its frequency;
  * swept waits are snapped to whole tProc cycles and the phase follows the snapped step (the port snapped the wait
    but advanced the phase by the nominal step); x is the played wait;
  * no zero-gain phase-reset pulses at the start of a shot (v1 reset_and_sync): no effect on a qubit that starts in g;
  * the readout phase is always the calibrated one (the ef spectroscopy port kept v1's phase 0).

Estimators are fitting/'s, on the contract of docs/labdev/fitting-contract.md (assess_<thing>: fit + trust check).
"""
from __future__ import annotations

import json

import numpy as np

from mmlab.core.pulse import Envelope, Pulse, Sweep
from mmlab.core.run import Coord, Data, Outer, Scan
from mmlab.core.timeline import Timeline, branch, delay, measure, play, repeat

GAP = 0.01               # v1 sync_all(10 ns) between pulses
MEASURE_GAP = 0.025      # v1 measure_wrapper: sync_all(10 tProc cycles) before the readout (10 v2 cycles = 25.04 ns)
RESET_WAIT = 2.0         # v1 active reset: wait after each conditional pi (wait_fin)
EA_GAP = 0.0225          # error amplification: v1's 10-cycle gap between pulses, 9 v2 cycles as the port plays it
GAIN_MAX = 32000 / 32766  # largest pi gain an amplitude Rabi may report (v1 DAC limit 32000)


def _relax(q, relax: float | None = None) -> float:
    """The wait after the readout: `relax` (us) when given, else q:readout.relax_delay."""
    if relax is not None:
        return float(relax)
    r = q.readout.relax_delay
    if r is None:
        raise KeyError("q:readout.relax_delay is not set in this configuration")
    return float(r)


def _readout_tail(q, gap=MEASURE_GAP, relax: float | None = None):
    return [delay(gap), measure(q.readout), delay(_relax(q, relax))]


def _tr(q, transition: str):
    if transition not in ("ge", "ef"):
        raise ValueError(f"transition must be 'ge' or 'ef', got {transition!r}")
    return getattr(q, transition)


# ---- composites --------------------------------------------------------------------------------------------------
def active_reset(q, ef: bool = True, herald: bool = True) -> Timeline:
    """v1 MM_base.active_reset with ef_reset and pre_selection_reset (the qubit part; no manipulate or storage):
    50 ns, read and pi_ge if excited, 2 us; [pi_ef, 50 ns, read and pi_ge if excited, 2 us]; [herald read, 2 us].
    Reads: reset_ge, reset_ef, herald. Timing from the configuration (q:active_reset.settle, .margin, .wait)."""
    ar = q.active_reset
    ro = ar.readout.with_(threshold=ar.threshold)
    fb = dict(settle=ar.settle, margin=ar.margin)
    ops = [delay(0.05), branch(ro, play(ar.pi_ge), name="reset_ge", **fb), delay(ar.wait)]
    if ef:
        ops += [play(ar.pi_ef), delay(0.05), branch(ro, play(ar.pi_ge), name="reset_ef", **fb), delay(ar.wait)]
    if herald:
        ops += [measure(ro, "herald"), delay(ar.wait)]
    return Timeline(*ops, name="active_reset")


# ---- estimators (fitting/, the contract of docs/labdev/fitting-contract.md), wrapped for a Scan ---------------------
# Each wrapper calls the theme's assess_<thing> (fit, then the Experiment's trust check) or fit + check + judge, and adds
# `_curve` (the model on a fine grid, contract.curve) for the run's figure.
def signal(d: Data, read: str = "m") -> np.ndarray:
    """The signal along the direction in the IQ plane where it changes most (the principal axis of the trace), so the
    fit does not depend on how the readout phase rotates the states (the ef T1 moves along Q, as autocal knew)."""
    z = np.asarray(d.z[read]).ravel()
    zc = z - z.mean()
    if not np.any(zc):
        return z.real
    w = np.linalg.eigh(np.cov(np.stack([zc.real, zc.imag])))[1][:, -1]
    return zc.real * w[0] + zc.imag * w[1] + (z.mean() * (w[0] - 1j * w[1])).real


def _with_curve(r: dict, x) -> dict:
    from fitting.contract import curve
    if r.get("model"):
        xc = np.linspace(float(np.min(x)), float(np.max(x)), 400)
        r["_curve"] = (xc, curve(r, xc))
    return r


def fit_resonator(d: Data) -> dict:
    from fitting.spectroscopy import assess_resonator
    x = d.x["freq"]
    r = assess_resonator(x, np.abs(d.z["m"]))
    return _with_curve(dict(r, freq=r.get("f0"), freq_err=r.get("f0_err")), x)


def fit_qubit_line(d: Data) -> dict:
    from fitting.spectroscopy import assess_lorentzian
    x = d.x["freq"]
    r = assess_lorentzian(x, signal(d))
    return _with_curve(dict(r, freq=r.get("f0"), freq_err=r.get("f0_err")), x)


def fit_amp_rabi(d: Data) -> dict:
    from fitting.rabi import assess_amplitude_rabi
    x = d.x["gain"]
    return _with_curve(dict(assess_amplitude_rabi(x, signal(d), max_pi=GAIN_MAX)), x)


def fit_len_rabi(d: Data) -> dict:
    from fitting.rabi import assess_length_rabi
    x = d.x["length"]
    return _with_curve(dict(assess_length_rabi(x, signal(d))), x)


def _fit_ramsey(detuning):
    def fit(d: Data) -> dict:
        from fitting.ramsey import assess_ramsey
        x = d.x["wait"]
        r = dict(assess_ramsey(x, signal(d), detuning))
        if np.isfinite(r.get("freq", np.nan)):
            # the qubit sits at f_pulse + detuning - f (frame convention of mmlab.core.timeline)
            r["delta"] = float(detuning - r["freq"])
            r["delta_err"] = r.get("freq_err")
        return _with_curve(r, x)
    return fit


def _fit_echo(detuning):
    def fit(d: Data) -> dict:
        from fitting.contract import judge
        from fitting.ramsey import TRUST, check_ramsey, fit_echo
        x = d.x["wait"]
        r = dict(fit_echo(x, signal(d), detuning))
        if r.get("ok"):
            r = judge(r, check_ramsey(r, **TRUST))
        return _with_curve(r, x)
    return fit


def fit_decay(d: Data) -> dict:
    from fitting.decay import assess_t1
    x = d.x["wait"]
    return _with_curve(dict(assess_t1(x, signal(d))), x)


def _fit_single_shot(herald: bool, threshold: float | None = None):
    def fit(d: Data) -> dict:
        from fitting.single_shot import assess_single_shot
        z = np.asarray(d.shots["m"])                 # (reps, 2): state g, e
        g, e = z[:, 0], z[:, 1]
        out = {}
        if herald:
            from mmlab.core.readout import Discriminator
            h = np.asarray(d.shots["herald"])
            keep = ~Discriminator(0.0, float(threshold)).excited(h)     # the hardware rule: I above threshold = e
            g, e = g[keep[:, 0]], e[keep[:, 1]]
            out["herald_kept"] = float(keep.mean())
        r = dict(assess_single_shot(g.real, g.imag, e.real, e.imag))
        if np.isfinite(r.get("angle_deg", np.nan)):
            rot = np.exp(-1j * np.radians(r["angle_deg"]))
            out["Ig"], out["Ie"] = float(np.median((g * rot).real)), float(np.median((e * rot).real))
        return dict(r, **out)
    return fit


def _fit_error_amp(ig: float, ie: float, final="g"):
    def fit(d: Data) -> dict:
        """The product of the rows scaled to the final state (fitting.error_amplification.ea_product), its Gaussian
        peak and check; `best` is the gain (fraction) or frequency (MHz) at the peak."""
        from fitting.contract import judge
        from fitting.error_amplification import (
            check_error_amplification,
            ea_product,
            fit_error_amplification,
        )
        x = d.x["x"]
        try:
            prod = ea_product(np.asarray(d.z["m"]).real, (ig, ie), final)
        except Exception as ex:       # noqa: BLE001
            return dict(ok=False, reason=f"product failed: {ex}")
        r = dict(fit_error_amplification(x, prod))
        if r.get("ok"):
            r = judge(r, check_error_amplification(r)[0])
        r = {k: v for k, v in r.items() if k not in ("_x", "_y")}
        r["best"], r["best_err"] = r.get("center"), r.get("center_err")
        r["_arrays"] = dict(product=prod)
        return _with_curve(r, x)
    return fit


# ---- experiments -------------------------------------------------------------------------------------------------
def resonator_spectroscopy(q, freq: Sweep, reps: int = 500, relax: float = 50.0, pulse_e: bool = False) -> Scan:
    """Readout tone swept (one hardware loop; the port ran one program per frequency), [pi_ge], readout, relax.
    DEVIATIONS: one program for the whole sweep (the readout frequency is a hardware sweep: the readout config is
    sent before every readout); the window is the tone length (v1 added one readout cycle); readout phase 0 as the
    port (the IQ phase is not calibrated across frequencies). Estimator: fitting.spectroscopy.fit_resonator on |z|."""
    freq = Sweep(freq.start, freq.stop, freq.n, "freq")
    ro = q.readout.with_(freq=freq, phase=0.0)
    tl = Timeline([play(q.ge.pi())] if pulse_e else [], measure(ro), delay(relax), name="resonator_spectroscopy")
    return Scan("resonator_spectroscopy", tl, [Coord("freq", "MHz", freq.values(), param="freq")], fit_resonator, reps=reps,
                meta=dict(freq=[freq.start, freq.stop, freq.n], relax=relax, pulse_e=pulse_e))


def qubit_spectroscopy(q, freq: Sweep, gain: float = 100 / 32766, length: float = 1.0, transition: str = "ge",
                       sigma: float | None = None, reps: int = 200, relax: float | None = None) -> Scan:
    """ge: a flat-top probe (Gaussian ramps of sigma, 4 sigma; plateau `length`) swept in frequency, 25 ns, readout
    (port pulse_probe_spectroscopy; ramp sigma 0.1 us by default as autocal's GESPEC).
    ef: pi_ge, probe (ramp sigma 5 ns), pi_ge, 50 ns, readout (port pulse_probe_ef_spectroscopy).
    DEVIATIONS (ef): the readout uses the calibrated phase (the port kept v1's phase 0); the wait before the readout
    is 50 ns (the port played v1's 0.0465 us: 19 instead of 20 tProc cycles). Estimator: fitting.spectroscopy
    .fit_lorentzian on I."""
    freq = Sweep(freq.start, freq.stop, freq.n, "freq")
    sig = sigma if sigma is not None else (0.1 if transition == "ge" else 0.005)
    probe = Pulse("qubit", freq, float(gain), float(length), Envelope("flat_top", sigma=sig), name=f"probe_{transition}")
    if transition == "ge":
        ops = [play(probe), *_readout_tail(q, relax=relax)]
    elif transition == "ef":
        ops = [play(q.ge.pi()), play(probe), play(q.ge.pi()), *_readout_tail(q, 0.05, relax)]
    else:
        raise ValueError(f"transition must be 'ge' or 'ef', got {transition!r}")
    return Scan(f"qubit_spectroscopy_{transition}", Timeline(*ops, name="qubit_spectroscopy"),
                [Coord("freq", "MHz", freq.values(), param="freq")], fit_qubit_line, reps=reps,
                meta=dict(freq=[freq.start, freq.stop, freq.n], gain=gain, length=length, sigma=sig, transition=transition,
                          relax=_relax(q, relax)))


def amplitude_rabi(q, gain: Sweep, transition: str = "ge", sigma: float | None = None, reps: int = 200,
                   relax: float | None = None) -> Scan:
    """[ef: pi_ge, 2.5 ns], a Gaussian test pulse with the gain swept, [ef: pi_ge, 2.5 ns], 25 ns, readout (port
    amplitude_rabi with checkEF / pulse_ge_init / pulse_ge_after = ef, as autocal's amprabi_pre). sigma: the
    transition's pi sigma by default. Estimator: fitting.rabi.fit_amplitude_rabi on I (gain as a fraction)."""
    t = _tr(q, transition)
    gain = Sweep(gain.start, gain.stop, gain.n, "gain")
    test = t.pi(gain=gain, **({} if sigma is None else dict(sigma=sigma)))
    pre = [play(q.ge.pi()), delay(0.0025)] if transition == "ef" else []
    tl = Timeline(pre, play(test), pre, _readout_tail(q, relax=relax), name="amplitude_rabi")
    return Scan(f"amplitude_rabi_{transition}", tl, [Coord("gain", "fraction", gain.values(), param="gain")], fit_amp_rabi, reps=reps,
                meta=dict(gain=[gain.start, gain.stop, gain.n], transition=transition, sigma=test.envelope.sigma,
                          relax=_relax(q, relax)))


def length_rabi(q, length: Sweep, transition: str = "ge", gain: float | None = None, pulse_type: str = "gauss",
                repeat_time: int = 1, reps: int = 200, relax: float | None = None) -> Scan:
    """[ef: pi_ge, 5 v1 cycles], test pulse (repeat_time times, back to back), 50 ns, [ef: pi_ge], readout (port
    length_rabi; no gap before the readout, as the port). gauss: sigma = length, 4 sigma long, one timeline per length (an outer loop, as the port);
    const: the length is a hardware sweep (one program). Estimator: fitting.rabi.fit_length_rabi on I, x = the
    length (sigma for gauss, as v1)."""
    t = _tr(q, transition)
    g = t.pi().gain if gain is None else float(gain)
    pre = [play(q.ge.pi()), delay(5 / 430.08)] if transition == "ef" else []
    post = [play(q.ge.pi())] if transition == "ef" else []

    def build(L):
        if pulse_type == "gauss":
            test = Pulse("qubit", t.freq, g, 4 * L, Envelope("gauss", sigma=L), name=f"test_{transition}")
        else:
            test = Pulse("qubit", t.freq, g, L, Envelope("const"), name=f"test_{transition}")
        return Timeline(pre, repeat(int(repeat_time), play(test)), delay(0.05), post, measure(q.readout),
                        delay(_relax(q, relax)), name="length_rabi")

    meta = dict(length=[length.start, length.stop, length.n], transition=transition, gain=g, pulse_type=pulse_type,
                repeat_time=int(repeat_time), relax=_relax(q, relax))
    if pulse_type == "gauss":
        vals = tuple(float(v) for v in length.values())
        return Scan(f"length_rabi_{transition}", None, [], fit_len_rabi_outer, reps=reps,
                    outer=Outer("length", vals, build, "us"), meta=meta)
    if pulse_type != "const":
        raise ValueError(f"pulse_type {pulse_type!r}: 'gauss' or 'const'")
    sw = Sweep(length.start, length.stop, length.n, "length")
    return Scan(f"length_rabi_{transition}", build(sw), [Coord("length", "us", sw.values(), param="length")], fit_len_rabi, reps=reps,
                meta=meta)


def fit_len_rabi_outer(d: Data) -> dict:
    return fit_len_rabi(Data(x=d.x, units=d.units, z={k: np.asarray(v).ravel() for k, v in d.z.items()},
                             shots={}, reads=d.reads, report=d.report))


def ramsey(q, wait: Sweep, detuning: float = 1.0, transition: str = "ge", active_reset_first: bool = False,
           reps: int = 200, relax: float | None = None) -> Scan:
    """[active reset], 0.1 us, [ef: pi_ge, 10 ns], pi/2 (frame), 10 ns, wait, 10 ns, pi/2 (frame), [ef: pi_ge, 10 ns],
    25 ns, readout (port t2_ramsey, with ef_init as autocal). The frame of the transition runs at `detuning` MHz:
    the second pi/2's phase is 360 * detuning * (the waits before it).
    DEVIATIONS: the wait is the labelled one (the port's default ramsey_v1_wait_clock=True plays it 7.1 % short);
    the phase includes the fixed waits (+360 * detuning * (start + 0.02 us) on every point) and follows the snapped
    step. Estimator: fitting.ramsey.fit_ramsey on I; `delta` = detuning - fringe frequency = f_qubit - f_pulse."""
    t = _tr(q, transition)
    frame = f"q.{transition}"
    wait = Sweep(wait.start, wait.stop, wait.n, "wait")
    ge = [play(q.ge.pi()), delay(GAP)] if transition == "ef" else []
    ops = [active_reset(q, herald=False) if active_reset_first else [], delay(0.1), ge, play(t.hpi(), frame), delay(GAP), delay(wait),
           delay(GAP), play(t.hpi(), frame), ge, _readout_tail(q, relax=relax)]
    return Scan(f"ramsey_{transition}", Timeline(*ops, frames={frame: detuning}, name="ramsey"), [Coord("wait", "us")],
                _fit_ramsey(detuning), reps=reps,
                meta=dict(wait=[wait.start, wait.stop, wait.n], detuning=detuning, transition=transition,
                          active_reset=active_reset_first, relax=_relax(q, relax)))


def t1(q, wait: Sweep, transition: str = "ge", reps: int = 100, relax: float | None = None) -> Scan:
    """pi_ge [pi_ef], wait, 50 ns, [ef: pi_ge], readout (port t1). Estimator: fitting.decay.fit_t1 on I.
    DEVIATION (ef): the closing pi_ge ends before the readout starts (the port, as v1, started both together)."""
    _tr(q, transition)
    wait = Sweep(wait.start, wait.stop, wait.n, "wait")
    exc = [play(q.ge.pi())] + ([play(q.ef.pi())] if transition == "ef" else [])
    post = [play(q.ge.pi())] if transition == "ef" else []
    tl = Timeline(exc, delay(wait), delay(0.05), post, measure(q.readout), delay(_relax(q, relax)), name="t1")
    return Scan(f"t1_{transition}", tl, [Coord("wait", "us")], fit_decay, reps=reps,
                meta=dict(wait=[wait.start, wait.stop, wait.n], transition=transition, relax=_relax(q, relax)))


def echo(q, wait: Sweep, detuning: float = 0.0, num_pi: int = 1, cpmg: bool = False, reps: int = 200,
         relax: float | None = None) -> Scan:
    """pi/2, [w, pi, w] x num_pi, pi/2 (frame), 50 ns, readout; w = wait / (2 num_pi) (port t2_echo). The pi/2 is the
    port's (v1): the pi pulse with half its sigma, at the pi gain. pi phase 0 (CP) or 90 (CPMG).
    DEVIATIONS: the phase follows the snapped half-wait step. With detuning 0 the decay of I gives T2 echo
    (fitting.decay.fit_t1); with a detuning, fitting.ramsey.fit_echo."""
    w = Sweep(wait.start / (2 * num_pi), wait.stop / (2 * num_pi), wait.n, "wait")
    half = q.ge.pi(sigma=q.ge.pi().envelope.sigma / 2)
    pi = q.ge.pi(phase=90.0 if cpmg else 0.0)
    body = [play(half, "q.ge")]
    for _ in range(int(num_pi)):
        body += [delay(w), play(pi), delay(w)]
    tl = Timeline(body, play(half, "q.ge"), delay(0.05), measure(q.readout), delay(_relax(q, relax)),
                  frames={"q.ge": detuning}, name="echo")
    fit = fit_decay if detuning == 0 else _fit_echo(detuning)
    return Scan("echo", tl, [Coord("wait", "us", scale=2 * num_pi)], fit, reps=reps,
                meta=dict(wait=[wait.start, wait.stop, wait.n], detuning=detuning, num_pi=num_pi, cpmg=cpmg,
                          relax=_relax(q, relax)))


def single_shot(q, reps: int = 5000, active_reset_first: bool = False, relax: float | None = None) -> Scan:
    """g and e shots in one program: [active reset], pi_ge with its gain swept over (0, pi gain) on axis "state",
    25 ns, readout (port single_shot: two programs, one per state, of `reps` shots each).
    DEVIATION: one program, g and e interleaved shot by shot (less drift between them); the g shot plays a
    zero-gain pulse instead of none. With active reset, the shots are post-selected on the herald read.
    Estimator: fitting.single_shot.assess_single_shot."""
    pi = q.ge.pi()
    st = Sweep(0.0, pi.gain, 2, "state")
    tl = Timeline(active_reset(q) if active_reset_first else [], play(pi.with_(gain=st)), _readout_tail(q, relax=relax),
                  name="single_shot")
    scan = Scan("single_shot", tl, [Coord("state", "", [0, 1])], _fit_single_shot(active_reset_first, q.readout.threshold), reps=reps,
                shots=True, meta=dict(active_reset=active_reset_first, relax=_relax(q, relax)))
    return scan


def error_amplification(q, x: Sweep, transition: str = "ge", kind: str = "pi", parameter: str = "gain",
                        n_max: int = 10, n_start: int = 1, n_step: int = 1, phase: float = 0.0,
                        reps: int = 200, relax: float | None = None) -> Scan:
    """Error amplification of the pi (kind 'pi') or pi/2 ('hpi') pulse of a transition (port error_amplification):
    0.2 us, [ef: 10 ns, pi_ge, 10 ns], N repetitions back to back with EA_GAP between, [ef: 10 ns, pi_ge, 10 ns],
    25 ns, readout. parameter 'gain': 2 N pi_frac pulses at phase 0 with the gain swept; 'frequency': 2 N groups of
    pi_frac pulses, group phases 0, phase+180, phase, phase+180, ... with the frequency swept. One timeline per N
    (outer loop over N = n_start, n_start+n_step, .., n_max, as the port). Estimator: the product of the rows (v1
    analysis, fitting.fitting.fitgaussian); `best` is the gain (fraction) or frequency (MHz) at the peak."""
    t = _tr(q, transition)
    base = t.pi() if kind == "pi" else t.hpi()
    pi_frac = 1 if kind == "pi" else 2
    sw = Sweep(x.start, x.stop, x.n, "x")
    pre = [delay(GAP), play(q.ge.pi()), delay(GAP)] if transition == "ef" else []
    ns = tuple(int(n) for n in np.arange(n_start, n_max + n_step, n_step))

    def build(n):
        if parameter == "gain":
            p = base.with_(gain=sw)
            pulses = repeat(2 * n * pi_frac, play(p), delay(EA_GAP))
        elif parameter == "frequency":
            p = base.with_(freq=sw)
            ops, reg, ph = [], 0.0, phase
            for _ in range(2 * n):
                ops += [play(p.with_(phase=reg)), delay(EA_GAP)] * pi_frac
                ph = (ph + 180) % 360
                reg = ph
            pulses = ops
        else:
            raise ValueError("parameter must be 'gain' or 'frequency'")
        return Timeline(delay(0.2), pre, pulses, pre, _readout_tail(q, relax=relax), name="error_amplification")

    return Scan(f"error_amplification_{transition}_{kind}", None, [Coord("x", "fraction" if parameter == "gain" else "MHz",
                                                                       sw.values(), param=parameter[:4])],
                _fit_error_amp(q.readout.Ig, q.readout.Ie), reps=reps, outer=Outer("n", ns, build),
                meta=dict(x=[x.start, x.stop, x.n], transition=transition, kind=kind, parameter=parameter, n=list(ns),
                          phase=phase, relax=_relax(q, relax)))


EXPERIMENTS = dict(resonator_spectroscopy=resonator_spectroscopy, qubit_spectroscopy=qubit_spectroscopy,
                   amplitude_rabi=amplitude_rabi, length_rabi=length_rabi, ramsey=ramsey, t1=t1, echo=echo,
                   single_shot=single_shot, error_amplification=error_amplification)
SWEPT = dict(resonator_spectroscopy="freq", qubit_spectroscopy="freq", amplitude_rabi="gain", length_rabi="length",
             ramsey="wait", t1="wait", echo="wait", error_amplification="x")
INTS = ("reps", "n_max", "n_start", "n_step", "num_pi", "repeat_time")
BOOLS = ("active_reset_first", "pulse_e", "cpmg")


def parse_sweep(v) -> Sweep:
    """'start:stop:n' or [start, stop, n] -> Sweep."""
    if isinstance(v, Sweep):
        return v
    if isinstance(v, str):
        v = json.loads(v) if v.strip().startswith("[") else [float(p) for p in v.split(":")]
    a, b, n = v
    return Sweep(float(a), float(b), int(n))


def build(dev, name: str, **params) -> Scan:
    """The experiment `name` with job parameters (strings from the command line are converted: the swept parameter
    from 'start:stop:n', counts to int, flags to bool, other numbers to float)."""
    if name not in EXPERIMENTS:
        raise KeyError(f"no qubit experiment {name!r}; there are {sorted(EXPERIMENTS)}")
    kw = {}
    for k, v in params.items():
        if k == SWEPT.get(name):
            kw[k] = parse_sweep(v)
        elif k in INTS:
            kw[k] = int(v)
        elif k in BOOLS:
            kw[k] = v.lower() in ("1", "true", "yes") if isinstance(v, str) else bool(v)
        elif isinstance(v, str):
            try:
                kw[k] = float(v)
            except ValueError:
                kw[k] = v                      # transition, kind, parameter, pulse_type
        else:
            kw[k] = v
    return EXPERIMENTS[name](dev.q, **kw)


def set_coupler(ctx, amps: float, log=print) -> None:
    """Ramp the coupler Yokogawa to `amps` (A) through labdev's driver (the setup's limits and slew apply), as the
    multimode worker does before every job. The instrument is the setup's mm_instruments.coupler_flux
    (default yoko_coupler)."""
    if not abs(amps) < 5e-3:
        raise ValueError(f"coupler {amps * 1e3:g} mA sounds really high: the unit is amperes")
    dev = ctx.device()
    name = {"coupler_flux": "yoko_coupler", **(dev.get("mm_instruments") or {})}["coupler_flux"]
    bench = getattr(getattr(ctx, "instruments", None), "inst", {}) or {}
    if name not in bench:
        if (dev.get("backend") or {}).get("type") == "sim":
            log(f"coupler: no {name} on this simulated setup; would set {amps * 1e3:g} mA")
            return
        raise RuntimeError(f"no coupler source {name!r} on this setup; pass avoid_yoko=true to leave the coupler as it is")
    inst = bench[name]
    inst.set("function", "current")
    inst.set("output", True)
    inst.set("level", float(amps))
    log(f"coupler: {amps * 1e3:g} mA")


def run(ctx, name: str, coupler_A: float | str | None = None, avoid_yoko: bool | str = False, sim=None, **params):
    """A labdev job: one qubit experiment, one run. Parameters as the experiment function's; sweeps as
    'start:stop:n'. coupler_A: the bias (A); default the calibration's hw.yoko_coupler.current. avoid_yoko=true
    leaves the coupler alone."""
    from mmlab.core.device import Device
    from mmlab.core.run import run as run_scan
    dev = Device.from_ctx(ctx)
    scan = build(dev, name, **params)
    if str(avoid_yoko).lower() not in ("1", "true", "yes"):
        amps = dev.get("", "coupler.current") if coupler_A in (None, "") else float(coupler_A)
        if amps is None:
            raise RuntimeError("no coupler current: pass coupler_A (A) or avoid_yoko=true")
        set_coupler(ctx, amps, log=getattr(ctx, "log", print) if callable(getattr(ctx, "log", None)) else print)
    return run_scan(ctx, scan, wiring=ctx.device().get("mm_hw"), sim=sim, extra=dict(experiment=name, job_params=_plain_params(params),
                                                                         coupler_A=coupler_A))


def calibrate_readout(ctx, reps: int | str = 5000, apply: bool | str = True, coupler_A: float | str | None = None,
                      avoid_yoko: bool | str = False, sim=None):
    """A labdev job: single shot (g, e), then the readout rotation and threshold written to the job's configuration
    (q:readout.phase, .threshold, .Ig, .Ie) when the shots pass assess_single_shot and `apply` is true.

    The new phase is the old one minus the fitted angle of the g -> e line (the convention the v1 Histogram
    calibration used on bf5: new = old + its theta, theta = -angle), so g -> e lies along +I afterwards and the
    threshold (on the rotated I) is the hardware branch threshold. Run it on a config branch you may write:

        labdev submit bf5 mmlab.qubit:calibrate_readout coupler_A=0.0004 --config rebuild-native-0.40mA"""
    from mmlab.core.device import Device
    dev = Device.from_ctx(ctx)
    old = float(dev.q.readout.phase)
    res = run(ctx, "single_shot", coupler_A=coupler_A, avoid_yoko=avoid_yoko, sim=sim, reps=reps)
    res["phase_before"] = old
    if not res.get("ok"):
        res["applied"] = False
        return res
    new = dict(phase=(old - float(res["angle_deg"])) % 360, threshold=float(res["threshold"]), Ig=float(res["Ig"]),
               Ie=float(res["Ie"]))
    res["proposed"] = new
    if str(apply).lower() in ("1", "true", "yes"):
        for k, v in new.items():
            ctx.set_param(f"readout.{k}", v, target="q")
        res["applied"] = True
    else:
        res["applied"] = False
    return res


def _plain_params(p: dict) -> dict:
    return {k: (str(v) if isinstance(v, Sweep) else v) for k, v in p.items()}
