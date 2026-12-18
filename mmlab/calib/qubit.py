"""The readout and qubit phases of autocal as calibration nodes (mmlab/core/node.py) on the qubit timelines of
mmlab/qubit.py and the fitting contract with autocal's limits.

The settings are the old autocal's (experiments/autocal/_qubit.py, from single_qubit_autocalibrate_v2.ipynb), in v2
units: gains as fractions of full scale (v1 DAC / 32766), times in us. Differences, on purpose:
  * relax times as the old steps (us): ge_spec and the fine ge Ramsey 250, ef_spec 500, the others 2500; echo and
    the active-reset check (new) use the configuration's q:readout.relax_delay;
  * a decay (T1, T1_ef, echo) is accepted only when its time is at most half the scan and its error at most 30 %
    (SCAN_TOO_SHORT; the old check passed c5g5v, T1 215 +- 110 us on a 200 us scan); the rule then makes the scan
    3x longer;
  * the fine ge Ramsey also writes q:qubit.T2r when its decay is resolved (error < 30 %, decay < half the scan);
  * an echo (T2E, writes q:qubit.T2e) and an active-reset check (writes q:readout.confusion.active_reset) are new;
  * the final single shot also writes q:readout.confusion.plain;
  * error amplification is not in the qubit phase (the old autocal has none for the bare qubit).

Each node declares exactly the keys it reads (the audit test runs every node on the bf5 configuration and fails on a
read that is not declared or a declaration that nothing reads).
"""
from __future__ import annotations

import numpy as np

from fitting import quality as FQ
from fitting.decay import check_t1, fit_t1, fit_t1_ef
from fitting.rabi import AUTOCAL as RABI_AUTOCAL
from fitting.rabi import check_rabi, fit_amplitude_rabi
from fitting.ramsey import AUTOCAL as RAMSEY_AUTOCAL
from fitting.ramsey import check_ramsey, fit_echo, fit_ramsey
from fitting.single_shot import (
    AUTOCAL_FINAL,
    AUTOCAL_FIRST,
    check_single_shot,
    fit_single_shot,
)
from fitting.spectroscopy import AUTOCAL as LINE_AUTOCAL
from fitting.spectroscopy import check_line, fit_lorentzian
from mmlab import qubit as Q
from mmlab.core.node import Measure, Reason, Verdict, first, node, within
from mmlab.core.pulse import Sweep
from mmlab.core.run import Data

DAC = 1 / 32766                     # one v1 DAC unit as a v2 gain fraction
DECAY = dict(span_frac=(0.05, 0.5), max_rel_err=0.3)      # SCAN_TOO_SHORT: T <= scan / 2, error <= 30 %
signal = Q.signal                   # the trace on its principal IQ axis

# ---- what the pulse factories read (mmlab/core/device.py) ----------------------------------------------------------
READOUT = ["q:readout.*"]
GE_PI = ["q:qubit.f_ge", "q:qubit.pi_gain", "q:qubit.pi_sigma", "q:qubit.pi_shape"]
GE_HPI = ["q:qubit.f_ge", "q:qubit.hpi_gain", "q:qubit.hpi_sigma", "q:qubit.hpi_shape"]
EF_PI = ["q:qubit.f_ef", "q:qubit.pi_ef_gain", "q:qubit.pi_ef_sigma", "q:qubit.pi_ef_shape"]
EF_HPI = ["q:qubit.f_ef", "q:qubit.hpi_ef_gain", "q:qubit.hpi_ef_sigma", "q:qubit.hpi_ef_shape"]
RESET = ["q:active_reset.settle", "q:active_reset.margin", "q:active_reset.wait", *GE_PI, *EF_PI]


def _u(*lists) -> list:
    return list(dict.fromkeys(k for ls in lists for k in ls))


def _plain(r: dict) -> dict:
    """The result with its reason code kept as a plain key (labdev stores it; the node reads it)."""
    r = dict(r)
    r["reason_code"] = getattr(r.get("reason"), "code", "") if not r.get("ok") else ""
    return r


def _judged(fit, why) -> dict:
    r = dict(fit)
    if r.get("ok") and why:
        r["ok"], r["reason"] = False, why
    return _plain(r)


def _curve(r: dict, x) -> dict:
    from fitting.contract import curve
    if r.get("model") and np.size(x):
        xc = np.linspace(float(np.min(x)), float(np.max(x)), 400)
        try:
            r["_curve"] = (xc, curve(r, xc))
        except Exception:      # noqa: BLE001  (a figure must never stop a calibration)
            pass
    return r


# ---- estimators with autocal's limits -----------------------------------------------------------------------------
def fit_line(d: Data) -> dict:
    """Lorentzian on the trace without its end points (as the old autocal), check_line with autocal's limits."""
    x, y = np.asarray(d.x["freq"], float)[1:-1], signal(d)[1:-1]
    r = fit_lorentzian(x, y, drop_ends=False)
    why = check_line(r, x, y, drop_ends=False, **LINE_AUTOCAL)["reason"] if r["ok"] else ""
    return _curve(_judged(r, why), x)


def fit_ramsey_node(detuning: float):
    def fit(d: Data) -> dict:
        x = np.asarray(d.x["wait"], float)
        r = fit_ramsey(x, signal(d), detuning)
        r = _judged(r, check_ramsey(r, **RAMSEY_AUTOCAL) if r["ok"] else "")
        if np.isfinite(r.get("freq", np.nan)):
            r["delta"], r["delta_err"] = float(detuning - r["freq"]), r.get("freq_err")
        r["span"] = float(np.ptp(x))
        return _curve(r, x)
    return fit


def fit_rabi_node(d: Data) -> dict:
    x = np.asarray(d.x["gain"], float)
    r = fit_amplitude_rabi(x, signal(d))
    lim = dict(RABI_AUTOCAL, max_pi=Q.GAIN_MAX)        # gains are fractions here (the AUTOCAL limit is in DAC units)
    return _curve(_judged(r, check_rabi(r, **lim) if r["ok"] else ""), x)


def fit_decay_node(d: Data) -> dict:
    x = np.asarray(d.x["wait"], float)
    r = fit_t1(x, signal(d), drop_last=True)
    return _curve(_judged(r, check_t1(r, min_snr=4.0, **DECAY) if r["ok"] else ""), x)


def fit_echo_node(detuning: float):
    """The echo fringe (virtual detuning) with an exponential envelope (fitting.ramsey.fit_echo, decay = T2E), the
    Ramsey check with autocal's limits, and SCAN_TOO_SHORT for the decay (at most half the scan, error <= 30 %)."""
    def fit(d: Data) -> dict:
        x = np.asarray(d.x["wait"], float)
        r = fit_echo(x, signal(d), detuning)
        why = check_ramsey(r, **RAMSEY_AUTOCAL) if r["ok"] else ""
        tau, err, span = r.get("decay", np.nan), r.get("decay_err", np.nan), float(np.ptp(x))
        if r["ok"] and not why and not (abs(tau) <= DECAY["span_frac"][1] * span and err <= DECAY["max_rel_err"] * abs(tau)):
            why = FQ.Why(f"T2E = {tau:.3g} +- {err:.2g} us on a {span:.3g} us scan: longer than half the scan or error "
                         f"above {DECAY['max_rel_err']:.0%}", FQ.SCAN_TOO_SHORT)
        return _curve(_judged(r, why), x)
    return fit


def fit_shots_node(limits: dict, herald: bool = False, threshold: float | None = None):
    """g and e shots (mmlab.qubit.single_shot): blob statistics, the AUTOCAL single-shot check, the rotated blob
    centres; with a herald read, only the shots whose herald read g."""
    def fit(d: Data) -> dict:
        z = np.asarray(d.shots["m"])
        g, e = z[:, 0], z[:, 1]
        out = {}
        if herald:
            if threshold is None:
                return dict(ok=False, reason="heralded shots need q:readout.threshold", reason_code="readout")
            from mmlab.core.readout import Discriminator
            keep = ~Discriminator(0.0, float(threshold)).excited(np.asarray(d.shots["herald"]))
            g, e = g[keep[:, 0]], e[keep[:, 1]]
            out["herald_kept"] = float(keep.mean())
        r = fit_single_shot(g.real, g.imag, e.real, e.imag)
        r = _judged(r, check_single_shot(r, **limits) if r["ok"] else "")
        if np.isfinite(r.get("angle_deg", np.nan)):
            rot = np.exp(-1j * np.radians(r["angle_deg"]))
            out["Ig"], out["Ie"] = float(np.median((g * rot).real)), float(np.median((e * rot).real))
        return dict(r, **out)
    return fit


def _ok(r: dict) -> Verdict:
    return Verdict.of(r)


# ---- readout ------------------------------------------------------------------------------------------------------
@node(reads=READOUT, writes=[], span="span")
def resonator(dev, span=1.5, n=250, reps=500, relax=50.0):
    """Resonator spectroscopy around q:readout.freq: report only (the old autocal, as the notebook, does not apply
    it; the readout is shared). Not in the default phase."""
    f = dev.q.readout.freq
    scan = Q.resonator_spectroscopy(dev.q, Sweep(f - span / 2, f + span / 2, n), reps=reps, relax=relax)
    return Measure(scan)


def _readout_writes(r: dict, old_phase: float) -> dict:
    return {"q:readout.phase": float((old_phase - r["angle_deg"]) % 360), "q:readout.threshold": float(r["threshold"]),
            "q:readout.Ig": float(r["Ig"]), "q:readout.Ie": float(r["Ie"])}


@node(reads=_u(READOUT, GE_PI), writes=["q:readout.phase", "q:readout.threshold", "q:readout.Ig", "q:readout.Ie"])
def readout(dev, reps=5000, relax=2500.0):
    """Single shot g / e (pi pulse not yet recalibrated): blob separation and assignment (AUTOCAL_FIRST); writes the
    readout rotation (new phase = old - fitted angle, so g -> e lies along +I), the threshold and the blob centres."""
    old = float(dev.q.readout.phase)
    scan = Q.single_shot(dev.q, reps=reps, relax=relax)
    return Measure(_with_fit(scan, fit_shots_node(AUTOCAL_FIRST)), check=_ok, propose=lambda r: _readout_writes(r, old))


def _with_fit(scan, fit):
    from dataclasses import replace
    return replace(scan, fit=fit)


# ---- qubit ge / ef ------------------------------------------------------------------------------------------------
def _recentre_line(r: dict):
    f = r.get("f0", np.nan)
    return {"center": float(f)} if np.isfinite(f) else None


def _spec(dev, transition: str, center, span, n, gain, length, sigma, reps, max_jump, relax):
    q = dev.q
    old = q.f_ge if transition == "ge" else q.f_ef
    c = old if center is None else float(center)
    scan = Q.qubit_spectroscopy(q, Sweep(c - span / 2, c + span / 2, n), gain=gain, length=length,
                                transition=transition, sigma=sigma, reps=reps, relax=relax)
    key = f"q:qubit.f_{transition}"
    return Measure(_with_fit(scan, fit_line),
                   check=lambda r: first(_ok(r), within(f"f_{transition}", old, r.get("f0"), max_abs=max_jump)),
                   propose=lambda r: {key: float(r["f0"])}, recentre=_recentre_line)


@node(reads=_u(READOUT, ["q:qubit.f_ge"]), writes=["q:qubit.f_ge"], span="span")
def ge_spec(dev, center=None, span=100.0, n=1000, gain=100 * DAC, length=1.0, sigma=0.1, reps=200, relax=250.0):
    """ge pulse-probe spectroscopy, 100 MHz around f_ge (cells 23-24); a change above 40 MHz is refused."""
    return _spec(dev, "ge", center, span, n, gain, length, sigma, reps, max_jump=40.0, relax=relax)


@node(reads=_u(READOUT, GE_PI, ["q:qubit.f_ef"]), writes=["q:qubit.f_ef"], span="span")
def ef_spec(dev, center=None, span=25.0, n=500, gain=100 * DAC, length=1.0, sigma=None, reps=200, relax=500.0):
    """ef pulse-probe spectroscopy, 25 MHz around f_ef (cells 41-42, window centred on f_ef); limit 10 MHz."""
    return _spec(dev, "ef", center, span, n, gain, length, sigma, reps, max_jump=10.0, relax=relax)


def _ramsey(dev, transition, detuning, step, n, scale, active_reset, reps, relax, t2_key=None):
    q = dev.q
    det = float(detuning) * scale
    stop = 0.01 + float(step) / scale * (n - 1)
    old = q.f_ge if transition == "ge" else q.f_ef
    scan = Q.ramsey(q, Sweep(0.01, stop, n), detuning=det, transition=transition, active_reset_first=active_reset,
                    reps=reps, relax=relax)
    key = f"q:qubit.f_{transition}"

    def propose(r):
        out = {key: float(old + r["delta"])}
        tau, err = r.get("decay", np.nan), r.get("decay_err", np.nan)
        if t2_key and np.isfinite(tau) and 0 < tau <= 0.5 * r["span"] and np.isfinite(err) and err <= 0.3 * tau:
            out[t2_key] = float(tau)
        return out
    return Measure(_with_fit(scan, fit_ramsey_node(det)), check=_ok, propose=propose)


@node(reads=_u(READOUT, GE_HPI), writes=["q:qubit.f_ge"], span="scale")
def ge_ramsey(dev, detuning=1.0, step=0.1, n=101, scale=1.0, active_reset=False, reps=200, relax=2500.0):
    """ge Ramsey, 1 MHz virtual detuning, 10 us (cells 27-28). widen: `scale` x the detuning, step / scale."""
    return _ramsey(dev, "ge", detuning, step, n, scale, active_reset, reps, relax)


@node(reads=_u(READOUT, GE_HPI, RESET), writes=["q:qubit.f_ge", "q:qubit.T2r"], span="scale")
def ge_ramsey_fine(dev, detuning=0.1, step=1.0, n=101, scale=1.0, active_reset=True, reps=200, relax=250.0):
    """Fine ge Ramsey after the Rabi: 0.1 MHz, 100 us, with active reset (cell 33); also writes T2r when the decay is
    resolved."""
    return _ramsey(dev, "ge", detuning, step, n, scale, active_reset, reps, relax, t2_key="q:qubit.T2r")


@node(reads=_u(READOUT, GE_PI, EF_HPI, RESET), writes=["q:qubit.f_ef"], span="scale")
def ef_ramsey(dev, detuning=0.1, step=0.8, n=101, scale=1.0, active_reset=True, reps=200, relax=2500.0):
    """ef Ramsey, 0.1 MHz, 80 us, with active reset (cells 44-45)."""
    return _ramsey(dev, "ef", detuning, step, n, scale, active_reset, reps, relax)


ef_ramsey_fine = ef_ramsey.variant("ef_ramsey_fine", reads=_u(READOUT, GE_PI, EF_HPI), detuning=0.1, step=1.0,
                                   active_reset=False)      # cell 50, after the ef Rabi (no active reset)


def _amprabi(dev, transition, gain_max, n, reps, relax):
    q = dev.q
    top = min(float(gain_max), Q.GAIN_MAX)
    scan = Q.amplitude_rabi(q, Sweep(0.0, top, n), transition=transition, reps=reps, relax=relax)
    stem = "pi" if transition == "ge" else "pi_ef"
    hstem = "hpi" if transition == "ge" else "hpi_ef"
    return Measure(_with_fit(scan, fit_rabi_node), check=_ok,
                   propose=lambda r: {f"q:qubit.{stem}_gain": float(r["pi_gain"]),
                                      f"q:qubit.{hstem}_gain": float(r["hpi_gain"])})


@node(reads=_u(READOUT, [k for k in GE_PI if k != "q:qubit.pi_gain"]), writes=["q:qubit.pi_gain", "q:qubit.hpi_gain"],
      span="gain_max")
def ge_amprabi(dev, gain_max=18000 * DAC, n=151, reps=200, relax=2500.0):
    """ge amplitude Rabi, gain 0 .. 18000 DAC (cells 32-33); writes the pi gain and the pi/2 gain of the fit. The test
    pulse's gain is swept, so the node does not read the old pi gain (and does not declare it)."""
    return _amprabi(dev, "ge", gain_max, n, reps, relax)


@node(reads=_u(READOUT, GE_PI, [k for k in EF_PI if k != "q:qubit.pi_ef_gain"]),
      writes=["q:qubit.pi_ef_gain", "q:qubit.hpi_ef_gain"], span="gain_max")
def ef_amprabi(dev, gain_max=17880 * DAC, n=150, reps=200, relax=2500.0):
    """ef amplitude Rabi (pi_ge before and after), gain 0 .. 17880 DAC (cells 49-50)."""
    return _amprabi(dev, "ef", gain_max, n, reps, relax)


def _decay(scan, key):
    return Measure(_with_fit(scan, fit_decay_node), check=_ok, propose=lambda r: {key: float(r["T1"])})


@node(reads=_u(READOUT, GE_PI), writes=["q:qubit.T1"], span="span")
def t1_ge(dev, span=1980.0, n=100, reps=100, relax=2500.0):
    """T1, 0 .. 1980 us (cells 36-37)."""
    return _decay(Q.t1(dev.q, Sweep(0.0, span, n), reps=reps, relax=relax), "q:qubit.T1")


def fit_t1_ef_node(T1_ge):
    """The ef T1 from two exponentials with the qubit T1 fixed (fitting.decay.fit_t1_ef) on the principal-axis trace,
    last point left out; the decay check with SCAN_TOO_SHORT (T1_ef at most half the scan, error at most 30 %)."""
    def fit(d: Data) -> dict:
        x = np.asarray(d.x["wait"], float)
        r = fit_t1_ef(x, signal(d), T1_ge, drop_last=True)
        return _curve(_judged(r, check_t1(r, min_snr=4.0, **DECAY) if r["ok"] else ""), x)
    return fit


@node(reads=_u(READOUT, GE_PI, EF_PI, ["q:qubit.T1"]), writes=["q:qubit.T1_ef"], span="span")
def t1_ef(dev, span=1000.0, n=101, reps=1000, relax=2500.0):
    """T1 of e-f (pi_ge, pi_ef, wait, pi_ge), 0 .. 1000 us, 1000 reps. The f population decays into e, which has its
    own readout level and decays with the qubit T1, so the fit has two exponentials with q:qubit.T1 fixed
    (fitting.decay.fit_t1_ef; stream F: ~10 % error at T1_ef ~100 us with these settings). The old autocal (cells
    53-54: 0 .. 495 us, 50 reps, one exponential) gave 98-225 us on the same day (docs/labdev/nodes.md, Findings)."""
    q = dev.q
    scan = Q.t1(q, Sweep(0.0, span, n), transition="ef", reps=reps, relax=relax)
    return Measure(_with_fit(scan, fit_t1_ef_node(q.T1)), check=_ok, propose=lambda r: {"q:qubit.T1_ef": float(r["T1"])})


@node(reads=_u(READOUT, GE_PI), writes=["q:qubit.T2e"], span="span")
def echo(dev, span=600.0, n=101, fringes=4.0, reps=200, relax=None):
    """Hahn echo (one pi), total wait 0 .. 600 us, with a virtual detuning of `fringes` periods over the scan; the
    fringe's exponential envelope is T2E (new; not in the old autocal). The fringe separates the decay from the
    drift of the offset: on bf5 12-17 a zero-detuning decay of I gave 141(18) us on a 300 us scan (c3ay2.6), the
    fringe 188-246 us on 400 us (stream C, cer44 / chdr9)."""
    det = float(fringes) / float(span)
    scan = Q.echo(dev.q, Sweep(0.0, span, n), detuning=det, reps=reps, relax=relax)
    return Measure(_with_fit(scan, fit_echo_node(det)), check=_ok, propose=lambda r: {"q:qubit.T2e": float(r["decay"])})


@node(reads=_u(READOUT, GE_PI), writes=["q:readout.phase", "q:readout.threshold", "q:readout.Ig", "q:readout.Ie",
                                        "q:readout.confusion.plain"])
def single_shot_final(dev, reps=5000, relax=2500.0):
    """Single shot after the pi pulse calibration: fidelity >= 0.85 (AUTOCAL_FINAL); writes the rotation, threshold,
    blob centres and the confusion matrix [P(g|g), P(e|g), P(g|e), P(e|e)]."""
    old = float(dev.q.readout.phase)
    scan = Q.single_shot(dev.q, reps=reps, relax=relax)

    def propose(r):
        out = _readout_writes(r, old)
        peg, pge = float(r["p_e_given_g"]), float(r["p_g_given_e"])
        out["q:readout.confusion.plain"] = [1 - peg, peg, pge, 1 - pge]
        return out
    return Measure(_with_fit(scan, fit_shots_node(AUTOCAL_FINAL)), check=_ok, propose=propose)


@node(reads=_u(READOUT, RESET), writes=["q:readout.confusion.active_reset"])
def active_reset(dev, reps=5000, min_kept=0.5, relax=None):
    """Single shot after an active reset (ge and ef, heralded): fidelity >= 0.85 on the kept shots and at least
    `min_kept` of the shots kept by the herald; writes the confusion matrix with active reset."""
    q = dev.q
    scan = Q.single_shot(q, reps=reps, active_reset_first=True, relax=relax)

    def check(r):
        kept = r.get("herald_kept", np.nan)
        v = Verdict.passed(herald_kept=kept) if kept >= min_kept else Verdict.failed(
            Reason.READOUT, f"herald kept {kept:.2f} of the shots < {min_kept}", herald_kept=kept)
        return first(_ok(r), v)

    def propose(r):
        peg, pge = float(r["p_e_given_g"]), float(r["p_g_given_e"])
        return {"q:readout.confusion.active_reset": [1 - peg, peg, pge, 1 - pge]}
    return Measure(_with_fit(scan, fit_shots_node(AUTOCAL_FINAL, herald=True, threshold=q.readout.threshold)),
                   check=check, propose=propose)


# ---- the phases ---------------------------------------------------------------------------------------------------
def phases(res_spec: bool = False) -> dict:
    """{phase: [nodes]} in run order. res_spec: also the resonator spectroscopy (report only)."""
    return {"readout": ([resonator] if res_spec else []) + [readout],
            "qubit": [ge_spec, ge_ramsey, ge_amprabi, ge_ramsey_fine, t1_ge, echo, ef_spec, ef_ramsey, ef_amprabi,
                      ef_ramsey_fine, t1_ef, single_shot_final, active_reset]}
