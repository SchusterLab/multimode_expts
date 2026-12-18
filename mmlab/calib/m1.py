"""The ladder and manipulate phases of autocal as calibration nodes (mmlab/core/node.py) on the M1 timelines of
mmlab/m1.py and the fitting contract with autocal's limits (stream G of docs/labdev/rebuild.md, phase 2).

Ladder, up to |top> (default 2): for n < top, the qubit rungs g<n>-e<n>, e<n>-f<n> and the sideband f<n>-g<n+1>.
  rung:     <tr>.seed (no scan) -> <tr>.ramsey -> <tr>.amprabi -> <tr>.ea_pi_gain [-> <tr>.ea_hpi_gain on g0-e0]
  sideband: f0-g1.qspec | f<n>-g<n+1>.seed (n >= 1) -> <sb>.chevron -> <sb>.lenrabi -> <sb>.ea_freq -> <sb>.n1_map
            -> <sb>.lenrabi_final (3 pi)
Manipulate: revival_time -> parity_freq -> cavity_ramsey -> single_shot_ar -> gain_to_alpha [-> kerr, with kerr=true].

The settings are the old autocal's (experiments/autocal/_ladder.py and _manipulate.py, from
multiphoton_calibration_v2.ipynb, frame 'rest'), in v2 units: gains as fractions of full scale (v1 DAC / 32766), times
in us. Differences, on purpose (docs/labdev/nodes.md, "The ladder and manipulate phases"):
  * only the rest frame (the old default since 12-10); the 'driven' frame (frequency error amplification of the rungs,
    seeds from a start-of-run table) is not carried over;
  * the sideband seed for n >= 1 is energy conservation, f<n>-g<n+1> = f<n-1>-g<n> + (g<n>-e<n> - g<n-1>-e<n-1>) +
    (e<n>-f<n> - e<n-1>-f<n-1>) - kerr, from the rungs this run has just calibrated (the old rule added the
    start-of-run table's offset, which a node cannot read: it is gone once the lower sideband is written; on the bf5
    0.40 mA table the two agree to 10 kHz). The f0-g1 seed of the old phase kept the stored value: no node;
  * the N = 1 map's jump limit (0.3 MHz) is a CHANGE_TOO_LARGE (a person looks), not a failed fit;
  * single_shot_ar writes only q:readout.confusion.active_reset (the M1 active reset: qubit reset without ef, g herald
    and parity herald), not the readout rotation and threshold, which belong to the qubit phase;
  * the 1D estimators read the trace on its principal IQ axis (mmlab.qubit.signal), not avg I;
  * the parity wait is M1:revival_time in its native meaning (mmlab.m1: 30 ns longer than the port's value).

Each node declares exactly the keys it reads (tests/test_calib_m1.py audits every node on the bf5 configuration).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from fitting.rabi import check_rabi, fit_length_rabi
from fitting.single_shot import AUTOCAL_FINAL
from fitting.spectroscopy import AUTOCAL as LINE_AUTOCAL
from fitting.spectroscopy import check_line, fit_lorentzian
from mmlab import m1 as E
from mmlab.core.device import ladder_name
from mmlab.core.node import Measure, Verdict, first, node, within
from mmlab.core.pulse import Sweep
from mmlab.core.run import Coord, Data, Scan
from mmlab.core.timeline import Timeline, play
from mmlab.qubit import GAIN_MAX, _readout_tail, _relax

from .qubit import (
    DAC,
    EF_PI,
    GE_HPI,
    GE_PI,
    READOUT,
    _curve,
    _judged,
    _plain,
    _u,
    fit_rabi_node,
    fit_ramsey_node,
    signal,
)

MODE = "M1"
HPI_RUNGS = ("g0-e0",)                  # the rungs whose pi/2 is calibrated (logical preparation, prep_fock_state)
SEED_KEEP_GAIN = 0.10                   # photon 0: keep the stored rung gain within 10 % of the qubit pi gain
RELAX = 2500.0
GAUSS = ("freq", "gain", "sigma", "shape")
FLAT = ("freq", "gain", "sigma", "shape", "length")
G2A_REF = 2.557663540761793e-4         # v1 gain_to_alpha (per DAC) of the old fixed gains (10-20)
CAV_RAMSEY_ALPHA = 1500 * G2A_REF      # 0.38: the cavity Ramsey's displacement
G2A_MAX_ALPHA = 112 * 40 * G2A_REF     # 1.15: the end of the gain-to-alpha scan


# ---- keys ----------------------------------------------------------------------------------------------------------
def pk(tr: str, which: str = "pi", skip=()) -> list:
    """The keys a ladder pulse reads: M1:ladder.<tr>.<which>.<field> (gauss rungs: no length; sidebands: flat_top)."""
    leg, _ = ladder_name(tr)
    return [f"{MODE}:ladder.{tr}.{which}.{f}" for f in (FLAT if leg == "sb" else GAUSS) if f not in skip]


def fock(n: int) -> list:
    """The keys of dev.prep_fock(M1, n): the pi pulses of the rungs and sidebands below n."""
    return [k for j in range(n) for tr in (f"g{j}-e{j}", f"e{j}-f{j}", f"f{j}-g{j + 1}") for k in pk(tr)]


def prep(tr: str) -> list:
    """The keys of the preparation of a ladder transition (mmlab.m1._leg_prep): |n>, then g<n>-e<n> for an e rung, or
    g<n>-e<n> and e<n>-f<n> for a sideband."""
    leg, n = ladder_name(tr)
    out = fock(n)
    if leg in ("ef", "sb"):
        out += pk(f"g{n}-e{n}")
    if leg == "sb":
        out += pk(f"e{n}-f{n}")
    return out


def key(tr: str, field: str, which: str = "pi") -> str:
    return f"{MODE}:ladder.{tr}.{which}.{field}"


def _mk(name: str, fn, reads, writes, span=None, reps="reps", **params):
    return node(reads=_u(reads), writes=list(writes), name=name, span=span, reps=reps)(fn).with_(**params)


# ---- estimators with autocal's limits -------------------------------------------------------------------------------
def fit_ea_node(ig: float, ie: float, final: str = "g"):
    """Error amplification: the product of the rows scaled to the final state, its Gaussian peak with the first-point
    spike guard (autocal's ea_fit: periodic False, drop_spike True), check_error_amplification (autocal's
    chk.gaussian limits). `edge_only`: a clean peak only too close to the edge (the recentre rule may move the window
    onto it)."""
    def fit(d: Data) -> dict:
        from fitting.error_amplification import (
            check_error_amplification,
            ea_product,
            fit_error_amplification,
        )
        x = np.asarray(d.x["x"], float)
        try:
            prod = ea_product(np.asarray(d.z["m"]).real, (ig, ie), final)
        except Exception as ex:       # noqa: BLE001
            return dict(ok=False, reason=f"product failed: {ex}", reason_code="")
        r = dict(fit_error_amplification(x, prod, periodic=False, drop_spike=True))
        why, edge_only = check_error_amplification(r) if r.get("ok") else ("", False)
        r = _judged({k: v for k, v in r.items() if k not in ("_x", "_y")}, why)
        r["edge_only"] = bool(edge_only)
        r["best"], r["best_err"] = r.get("center"), r.get("center_err")
        r["_arrays"] = dict(product=prod)
        return _curve(r, x)
    return fit


def fit_line_node(**limits):
    """Lorentzian on the trace without its end points, check_line with autocal's limits overridden by `limits`."""
    lim = {**LINE_AUTOCAL, **limits}

    def fit(d: Data) -> dict:
        x, y = np.asarray(d.x["freq"], float)[1:-1], signal(d)[1:-1]
        r = fit_lorentzian(x, y, drop_ends=False)
        why = check_line(r, x, y, drop_ends=False, **lim)["reason"] if r["ok"] else ""
        r = _curve(_judged(r, why), x)
        r["freq"], r["freq_err"] = r.get("f0"), r.get("f0_err")
        return r
    return fit


def fit_lenrabi_node(d: Data) -> dict:
    """Sideband length Rabi (fit_length_rabi, last point left out) with autocal's chk.rabi limits (pi inside the scan
    with a 3 % margin, snr >= 4, no start-phase test)."""
    x = np.asarray(d.x["length"], float)
    r = fit_length_rabi(x, signal(d))
    why = check_rabi(r, min_snr=4.0, margin=0.03, max_start_dev_deg=None) if r["ok"] else ""
    return _curve(_judged(r, why), x)


def fit_chevron_node(d: Data) -> dict:
    """mmlab.m1.fit_chevron (fitting.chevron with AUTOCAL_LADDER): `freq` = f0 of the rate fit."""
    return _plain(E.fit_chevron(d))


def fit_n1_node(ig: float, ie: float, old: float):
    """mmlab.m1's N = 1 estimator with N1_AUTOCAL, without its jump test (the node's check does it, as a change
    limit)."""
    inner = E._fit_n1(ig, ie, old, max_jump=np.inf)

    def fit(d: Data) -> dict:
        return _plain(inner(d))
    return fit


def fit_revival_node(d: Data) -> dict:
    return _plain(E.fit_revival(d))


def _confusion_pe(pe_raw, conf):
    """P(e) corrected with the confusion matrix [P(g|g), P(e|g), P(g|e), P(e|e)] (as v1 bin_ss_data)."""
    if conf is None:
        return pe_raw
    pgg, peg, pge, pee = (float(v) for v in conf)
    P = np.array([[pgg, pge], [peg, pee]])
    pe_raw = np.asarray(pe_raw, float)
    corr = np.linalg.solve(P, np.stack([1 - pe_raw.ravel(), pe_raw.ravel()]))[1]
    return corr.reshape(pe_raw.shape)


def fit_parity_gain_node(threshold: float, g2a: float, conf=None):
    """Parity against the displacement gain (mmlab.m1.parity_gain, both signs, active reset with g and parity heralds):
    P(e) of the shots kept by both heralds, corrected with the active-reset confusion matrix (as the old
    ParityGainExperiment.analyze: bin_ss_data with confusion_matrix_with_active_reset), parity (minus - plus) / 2,
    then fitting.parity.fit_vacuum_width and check_vacuum_width (VACUUM_AUTOCAL): `gain_to_alpha` (|alpha| per unit
    gain), `alpha_scale` (the contrast)."""
    def fit(d: Data) -> dict:
        from fitting.parity import VACUUM_AUTOCAL, check_vacuum_width, fit_vacuum_width
        x = np.asarray(d.x["alpha"], float)
        z = np.asarray(d.shots["m"])                      # (reps, points, sign)
        e = z.real > threshold
        keep = np.ones_like(e, bool)
        for h in ("herald", "herald_parity"):
            keep &= ~(np.asarray(d.shots[h]).real > threshold)
        n_keep = keep.sum(axis=0)
        pe = np.where(n_keep > 0, (e & keep).sum(axis=0) / np.maximum(n_keep, 1), np.nan)
        pe = _confusion_pe(pe, conf)
        par = 1 - 2 * pe
        parity = (par[:, 0] - par[:, 1]) / 2
        r = dict(fit_vacuum_width(x, parity, g2a_start=g2a))
        why = check_vacuum_width(r, **VACUUM_AUTOCAL) if r.get("ok") else ""
        r = _judged(r, why)
        r["alpha_scale"], r["alpha_scale_err"] = r.get("contrast"), r.get("contrast_err")
        r["kept"] = float(keep.mean())
        if np.isfinite(r.get("gain_to_alpha", np.nan)):
            xc = np.linspace(x.min(), x.max(), 400)
            r["_curve"] = (xc, r["contrast"] * np.exp(-2 * (r["gain_to_alpha"] * xc) ** 2))
        r["_arrays"] = dict(parity=parity)
        return r
    return fit


def fit_shots_ar_node(threshold: float, limits=AUTOCAL_FINAL):
    """g and e shots after the M1 active reset: only the shots whose g herald and parity herald read g; blob
    statistics and the single-shot check (AUTOCAL_FINAL: fidelity >= 0.85)."""
    def fit(d: Data) -> dict:
        from fitting.single_shot import check_single_shot, fit_single_shot
        z = np.asarray(d.shots["m"])
        keep = np.ones(z.shape, bool)
        for h in ("herald", "herald_parity"):
            keep &= ~(np.asarray(d.shots[h]).real > threshold)
        g, e = z[:, 0][keep[:, 0]], z[:, 1][keep[:, 1]]
        r = fit_single_shot(g.real, g.imag, e.real, e.imag)
        r = _judged(r, check_single_shot(r, **limits) if r["ok"] else "")
        r["herald_kept"] = float(keep.mean())
        return r
    return fit


# ---- the ladder: qubit rungs ----------------------------------------------------------------------------------------
def _rung_seed(dev, transition):
    """Starting values of a qubit rung in the rest frame (old _seed_rung_rest): photon 0 = the qubit f_ge / f_ef, gain
    stored if within 10 % of the qubit pi gain, else the qubit pi gain; photon 1 = photon 0 + chi; photon n >= 2 = the
    linear extrapolation of the two rungs below; gains of n > 0 from the rung below. A calibrated pi/2 (g0-e0)
    follows the new pi frequency."""
    leg, n = ladder_name(transition)
    m, q = dev.mode(MODE), dev.q
    rung = lambda k: m.rung(leg, k)
    stem = f"{MODE}:ladder.{transition}"
    if n == 0:
        f = q.f_ge if leg == "ge" else q.f_ef
        bare = dev.get("q", "qubit.pi_gain" if leg == "ge" else "qubit.pi_ef_gain")
        cur = dev.get(MODE, f"ladder.{transition}.pi.gain")
        g = float(cur) if bare and abs(cur - bare) / bare < SEED_KEEP_GAIN else float(bare)
    elif n == 1:
        r0 = rung(0)
        f = r0.freq + (m.chi_ge if leg == "ge" else m.chi_ef)
        g = float(dev.get(MODE, f"ladder.{r0.name}.pi.gain"))
    else:
        f = 2 * rung(n - 1).freq - rung(n - 2).freq
        g = float(dev.get(MODE, f"ladder.{rung(n - 1).name}.pi.gain"))
    out = {f"{stem}.pi.freq": float(f), f"{stem}.pi.gain": g}
    if transition in HPI_RUNGS:
        out[f"{stem}.hpi.freq"] = float(f)
    return out


def _rung_seed_reads(tr):
    leg, n = ladder_name(tr)
    if n == 0:
        return [f"q:qubit.f_{leg}", "q:qubit.pi_gain" if leg == "ge" else "q:qubit.pi_ef_gain", key(tr, "gain")]
    below = lambda k: (f"g{k}-e{k}" if leg == "ge" else f"e{k}-f{k}")
    if n == 1:
        return [key(below(0), "freq"), key(below(0), "gain"), f"{MODE}:chi_{leg}"]
    return [key(below(n - 1), "freq"), key(below(n - 2), "freq"), key(below(n - 1), "gain")]


def _rung_writes(tr, *fields):
    out = [key(tr, f) for f in fields]
    if tr in HPI_RUNGS and "freq" in fields:
        out.append(key(tr, "freq", "hpi"))
    return out


def rung_ramsey_node(dev, transition, start=0.01, step=0.05, n=75, detuning=0.2, scale=1.0, reps=250, relax=RELAX):
    """Ramsey of the rung (old ladder.<tr>.ramsey, cells 7, 15-16): 0.2 MHz, 75 points of 0.05 us. widen: `scale` x
    the detuning, step / scale. Writes the rung's pi frequency (and the pi/2 frequency on g0-e0) + delta; on the
    photon-1 rungs also the measured chi (M1:chi_ge = g1-e1 - g0-e0, M1:chi_ef = e1-f1 - e0-f0; new, the old phase
    left the chi keys stale: bf5 12-17 -0.3175 stored against -0.302 measured)."""
    det = float(detuning) * scale
    wait = Sweep(start, start + float(step) / scale * (n - 1), int(n))
    scan = E.rung_ramsey(dev, transition, wait, detuning=det, reps=reps, relax=relax)
    tr = dev.mode(MODE).ladder(transition)
    old = tr.freq
    old_h = dev.get(MODE, f"ladder.{transition}.hpi.freq") if transition in HPI_RUNGS else None
    stem = f"{MODE}:ladder.{transition}"
    leg, n_ph = ladder_name(transition)
    below = dev.mode(MODE).rung(leg, 0).freq if n_ph == 1 else None

    def propose(r):
        out = {f"{stem}.pi.freq": float(old + r["delta"])}
        if old_h is not None:
            out[f"{stem}.hpi.freq"] = float(old_h + r["delta"])
        if below is not None:
            out[f"{MODE}:chi_{leg}"] = float(old + r["delta"] - below)
        return out
    return Measure(replace(scan, fit=fit_ramsey_node(det)), propose=propose)


def rung_amprabi_node(dev, transition, start=50 * DAC, step=450 * DAC, n=75, reps=100, relax=RELAX):
    """Amplitude Rabi of the rung (old ladder.<tr>.amprabi, cells 9, 19-20): gain 50 + 450 k DAC, cut at full scale
    (73 points); the rung's sigma. Writes the pi gain only (the pi/2 of g0-e0 has its own shape)."""
    top = min(start + step * (n - 1), 1.0)
    npts = int(np.floor((top - start) / step + 1e-9)) + 1
    scan = E.rung_amplitude_rabi(dev, transition, Sweep(start, start + step * (npts - 1), npts), reps=reps,
                                 relax=relax)
    return Measure(replace(scan, fit=fit_rabi_node),
                   propose=lambda r: {key(transition, "gain"): float(r["pi_gain"])})


def _recentre_ea(r):
    c = r.get("center", np.nan)
    return {"center": float(c)} if r.get("edge_only") and np.isfinite(c) else None


def ea_gain_node(dev, transition, kind="pi", center=None, band=500 * DAC, n=25, n_max=10, reps=100, relax=RELAX):
    """Error amplification of a rung's gain (old ladder.<tr>.ea_pi_gain cell 30, ea_hpi_gain cell 39): 25 gains from
    centre - band in steps of 2 band / 25 (pi: band 500 DAC, pi/2: 2000 DAC), N = 1 .. 10, kept in [0, GAIN_MAX].
    Writes the pi (or pi/2) gain."""
    tr = dev.mode(MODE).ladder(transition)
    p = tr.pi() if kind == "pi" else tr.hpi()
    c = float(p.gain) if center is None else float(center)
    st = 2 * float(band) / n
    lo, hi = max(0.0, c - band), min(GAIN_MAX, c - band + st * (n - 1))
    scan = E.error_amplification(dev, transition, Sweep(lo, hi, int(n)), kind=kind, parameter="gain", n_max=n_max,
                                 reps=reps, relax=relax)
    q = dev.q
    return Measure(replace(scan, fit=fit_ea_node(q.readout.Ig, q.readout.Ie, scan.meta["final"])),
                   propose=lambda r: {key(transition, "gain", kind): float(r["best"])}, recentre=_recentre_ea)


def rung_nodes(tr: str) -> list:
    """The nodes of one qubit rung (rest frame)."""
    rung = pk(tr)
    nodes = [
        _mk(f"{tr}.seed", _rung_seed, _rung_seed_reads(tr), _rung_writes(tr, "freq", "gain"), reps=None,
            transition=tr),
        _mk(f"{tr}.ramsey", rung_ramsey_node, READOUT + prep(tr) + rung + ([key(tr, "freq", "hpi")] if tr in HPI_RUNGS
                                                                          else []),
            _rung_writes(tr, "freq") + ([f"{MODE}:chi_{ladder_name(tr)[0]}"] if ladder_name(tr)[1] == 1 else []),
            span="scale", transition=tr),
        _mk(f"{tr}.amprabi", rung_amprabi_node, READOUT + prep(tr) + pk(tr, skip=("gain",)), [key(tr, "gain")],
            span="step", transition=tr),
        _mk(f"{tr}.ea_pi_gain", ea_gain_node, READOUT + prep(tr) + rung, [key(tr, "gain")], span="band",
            transition=tr, kind="pi", band=500 * DAC),
    ]
    if tr in HPI_RUNGS:
        nodes.append(_mk(f"{tr}.ea_hpi_gain", ea_gain_node, READOUT + prep(tr) + pk(tr, "hpi"), [key(tr, "gain", "hpi")],
                         span="band", transition=tr, kind="hpi", band=2000 * DAC))
    return nodes


# ---- the ladder: sidebands ------------------------------------------------------------------------------------------
def _swap_row(n, field, value) -> dict:
    """f0-g1 also goes to the M1 row of the v1 swap table (M1:swap.*, read by the ports' `man` gate), as the old
    steps did (ds_item)."""
    return {f"{MODE}:swap.{field}": float(value)} if n == 0 else {}


def _sb(n):
    return f"f{n}-g{n + 1}"


def _sb_seed(dev, n):
    """f<n>-g<n+1> from the sideband below and the rungs just calibrated (energy conservation, see the module doc)."""
    m = dev.mode(MODE)
    f = lambda tr: m.ladder(tr).freq
    k = n - 1
    new = (f(_sb(k)) + (f(f"g{n}-e{n}") - f(f"g{k}-e{k}")) + (f(f"e{n}-f{n}") - f(f"e{k}-f{k}")) - m.kerr)
    return {key(_sb(n), "freq"): float(new)}


def _sb_seed_reads(n):
    k = n - 1
    return [key(_sb(k), "freq"), key(f"g{n}-e{n}", "freq"), key(f"g{k}-e{k}", "freq"), key(f"e{n}-f{n}", "freq"),
            key(f"e{k}-f{k}", "freq"), f"{MODE}:kerr"]


def sb_qspec_node(dev, n, center=1987.5, span=45.0, npts=1500, gain=1000 * DAC, length=20.0, reps=500, relax=200.0):
    """f0-g1 spectroscopy (old ladder.<sb>.qspec, cells 44-46): 1965 .. 2010 MHz in 1500 points, a 20 us probe at
    1000 DAC, relax 200 us. Only places the chevron window. Line check: width <= 5 % of the scan, snr >= 5 (n = 0;
    3.5 for n >= 1).
    Only f0-g1 has this node since 12-18 (stream J). For n >= 1 the line is too weak at these settings in both codes
    (bf5 0.40 mA 12-17/18: SNR 2.0-3.0 in all four first tries, the graph passed only with 3x reps), it reads 3.5-3.8
    MHz above the resonance (the strong long probe shifts it), and the energy-conservation seed is within 35 kHz of
    the N = 1 map result (G1/G2). So for n >= 1 the seed centres the chevron (offset 0, the same 5 MHz window) and the
    15-minute spectroscopy is not run: more reps would only buy a worse number."""
    scan = E.sideband_spectroscopy(dev, n, Sweep(center - span / 2, center + span / 2, int(npts)), gain=gain,
                                   length=length, reps=reps, relax=relax)
    fit = fit_line_node(max_width_frac=0.05, min_snr=5.0 if n == 0 else 3.5)
    return Measure(replace(scan, fit=fit), propose=lambda r: {key(_sb(n), "freq"): float(r["f0"])})


def sb_chevron_node(dev, n, center=None, offset=-2.5, width=5.0, nf=11, start=2.0, step=0.1, nl=25, reps=100,
                    relax=None):
    """Chevron (old ladder.<sb>.chevron, cells 49-51): 11 frequencies from f - 5 to f MHz (the spectroscopy reads ~3.5
    MHz above the chevron), plateau 2.0 .. 4.4 us, the stored gain; f0 of the rate fit (AUTOCAL_LADDER). widen:
    `width` x3 about the same centre; recentre: the window centred on the fitted f0."""
    tr = dev.mode(MODE).sideband(n)
    c = tr.freq + offset if center is None else float(center)
    scan = E.sideband_chevron(dev, n, Sweep(c - width / 2, c + width / 2, int(nf)),
                              Sweep(start, start + step * (nl - 1), int(nl)), reps=reps, relax=relax)

    def propose(r):
        return {key(_sb(n), "freq"): float(r["f0"]), **_swap_row(n, "freq", r["f0"])}

    def recentre(r):
        f0 = r.get("f0", np.nan)
        return {"center": float(f0)} if np.isfinite(f0) else None
    return Measure(replace(scan, fit=fit_chevron_node), propose=propose, recentre=recentre)


def sb_lenrabi_node(dev, n, start=0.0075, step=0.045, npts=50, span_pi=None, reps=100, relax=RELAX):
    """Sideband length Rabi at the stored frequency and gain (old ladder.<sb>.lenrabi, cells 53-55): plateau from 3
    generator cycles in 50 steps of 0.045 us. The final one (lenrabi_final): 100 steps over 3 pi (`span_pi`: step =
    span_pi x pi / npts). Writes the pi length.
    Since 12-18 (stream J) the final scan covers 3 pi, not the old 1.5 pi (cells 63-64): 1.5 periods fix the
    frequency better than 0.75. (The 3-5 % short pi on 1.5 pi seen in the sim before 12-18 was the simulator, which
    played unsnapped length steps; with that fixed both spans are unbiased, tests/labdev/test_calib_m1_sim.py.)"""
    tr = dev.mode(MODE).sideband(n)
    if span_pi:
        step = float(span_pi) * float(dev.get(MODE, f"ladder.{tr.name}.pi.length")) / float(npts)
    scan = E.sideband_length_rabi(dev, n, Sweep(start, start + step * (npts - 1), int(npts)), reps=reps, relax=relax)
    return Measure(replace(scan, fit=fit_lenrabi_node),
                   propose=lambda r: {key(_sb(n), "length"): float(r["pi_length"]),
                                      **_swap_row(n, "pi", r["pi_length"])})


def sb_ea_freq_node(dev, n, center=None, band=0.2, npts=50, n_max=20, n_step=3, reps=100, relax=RELAX):
    """Error amplification of the sideband frequency (old ladder.<sb>.ea_freq, cells 57-58): 50 frequencies from
    centre - 0.2 MHz in steps of 0.4 / 50, N = 1, 4, .., 22; the final state e."""
    tr = dev.mode(MODE).sideband(n)
    c = tr.freq if center is None else float(center)
    st = 2 * float(band) / npts
    scan = E.error_amplification(dev, tr.name, Sweep(c - band, c - band + st * (npts - 1), int(npts)), kind="pi",
                                 parameter="frequency", n_max=n_max, n_step=n_step, reps=reps, relax=relax)
    q = dev.q
    return Measure(replace(scan, fit=fit_ea_node(q.readout.Ig, q.readout.Ie, scan.meta["final"])),
                   propose=lambda r: {key(_sb(n), "freq"): float(r["best"]), **_swap_row(n, "freq", r["best"])},
                   recentre=_recentre_ea)


def sb_n1_node(dev, n, half=0.6, npts=49, lengths=(0.85, 1.15), nl=5, max_jump=0.3, reps=250, relax=RELAX):
    """The single-pulse (N = 1) map (old ladder.<sb>.n1_map, losssplit refresh_sb): 49 frequencies over +- 0.6 MHz x 5
    plateau lengths 0.85 .. 1.15 pi; the median of the rows' centres. An optimum more than 0.3 MHz from the stored
    value is CHANGE_TOO_LARGE."""
    tr = dev.mode(MODE).sideband(n)
    f0 = tr.freq
    L = float(dev.get(MODE, f"ladder.{tr.name}.pi.length"))
    scan = E.n1_map(dev, n, Sweep(f0 - half, f0 + half, int(npts)), Sweep(lengths[0] * L, lengths[1] * L, int(nl)),
                    reps=reps, relax=relax)
    q = dev.q
    return Measure(replace(scan, fit=fit_n1_node(q.readout.Ig, q.readout.Ie, f0)),
                   check=lambda r: first(Verdict.of(r), within("f_n1", f0, r.get("center"), max_abs=max_jump)),
                   propose=lambda r: {key(_sb(n), "freq"): float(r["center"]), **_swap_row(n, "freq", r["center"])})


def sideband_nodes(n: int) -> list:
    sb = _sb(n)
    swap_f = [f"{MODE}:swap.freq"] if n == 0 else []
    swap_pi = [f"{MODE}:swap.pi"] if n == 0 else []
    base = READOUT + prep(sb)
    if n == 0:
        # f0-g1: the spectroscopy places the chevron window (it reads ~3.5 MHz above the chevron: offset -2.5 MHz)
        nodes = [_mk(f"{sb}.qspec", sb_qspec_node, base, [key(sb, "freq")], span="span", n=n)]
        offset = -2.5
    else:
        # n >= 1: the energy-conservation seed is the chevron's centre (no spectroscopy; see sb_qspec_node)
        nodes = [_mk(f"{sb}.seed", _sb_seed, _sb_seed_reads(n), [key(sb, "freq")], reps=None, n=n)]
        offset = 0.0
    nodes += [
        _mk(f"{sb}.chevron", sb_chevron_node, base + pk(sb, skip=("length",)), [key(sb, "freq")] + swap_f,
            span="width", n=n, offset=offset),
        _mk(f"{sb}.lenrabi", sb_lenrabi_node, base + pk(sb, skip=("length",)), [key(sb, "length")] + swap_pi,
            span="step", n=n),
        _mk(f"{sb}.ea_freq", sb_ea_freq_node, base + pk(sb), [key(sb, "freq")] + swap_f, span="band", n=n),
        _mk(f"{sb}.n1_map", sb_n1_node, base + pk(sb), [key(sb, "freq")] + swap_f, n=n),
        _mk(f"{sb}.lenrabi_final", sb_lenrabi_node, base + pk(sb), [key(sb, "length")] + swap_pi, span="step", n=n,
            npts=100, span_pi=3.0),
    ]
    return nodes


def ladder_nodes(top: int = 2) -> list:
    """g0-e0, e0-f0, f0-g1, g1-e1, e1-f1, f1-g2, ... up to |top> (2 for the transduction logical {0, 2})."""
    out = []
    for n in range(int(top)):
        out += rung_nodes(f"g{n}-e{n}") + rung_nodes(f"e{n}-f{n}") + sideband_nodes(n)
    return out


# ---- manipulate -----------------------------------------------------------------------------------------------------
PARITY = [*GE_HPI, f"{MODE}:revival_time"]
DISPLACE = [f"{MODE}:freq", f"{MODE}:displace_sigma", f"{MODE}:gain_to_alpha"]
SLOW_PI = ["q:qubit.f_ge", "q:qubit.slow_pi_gain", "q:qubit.slow_pi_sigma", "q:qubit.slow_pi_shape",
           "q:qubit.slow_pi_flat"]
RESET = ["q:active_reset.settle", "q:active_reset.margin", "q:active_reset.wait", *GE_PI, *EF_PI]


@node(reads=_u(READOUT, fock(1), GE_HPI, [f"{MODE}:revival_time"]), writes=[f"{MODE}:revival_time"], span="step")
def revival_time(dev, start=0.01, step=0.02, n=200, max_rel=0.3, reps=200, relax=RELAX):
    """The parity revival with one photon (old manipulate.revival_time, cells 81, 88): wait 0.01 + 0.02 k us, 200
    points; check_rabi (REVIVAL_AUTOCAL) and a change of at most 30 %. Writes M1:revival_time (native meaning)."""
    old = dev.mode(MODE).revival_time
    scan = E.parity_delay(dev, Sweep(start, start + step * (n - 1), int(n)), n=1, reps=reps, relax=relax)
    return Measure(replace(scan, fit=fit_revival_node),
                   check=lambda r: first(Verdict.of(r), within("revival_time", old, r.get("revival_time"),
                                                               max_rel=max_rel)),
                   propose=lambda r: {f"{MODE}:revival_time": float(r["revival_time"])})


@node(reads=_u(READOUT, PARITY, [f"{MODE}:freq"]), writes=[f"{MODE}:freq"], span="span")
def parity_freq(dev, center=None, span=60.0, step=0.6, gain=1000 * DAC, sigma=0.1, max_jump=10.0, reps=500,
                relax=RELAX):
    """Parity spectroscopy of M1 (old manipulate.parity_freq, cells 96-97): 60 MHz centred on M1:freq in 0.6 MHz steps
    (100 points), a 0.1 us Gaussian at 1000 DAC; a change above 10 MHz is refused. Writes M1:freq."""
    old = dev.mode(MODE).freq
    c = old if center is None else float(center)
    npts = int(round(span / step))
    scan = E.parity_frequency(dev, Sweep(c - span / 2, c - span / 2 + step * (npts - 1), npts), gain=gain, sigma=sigma,
                              reps=reps, relax=relax)

    def recentre(r):
        f0 = r.get("f0", np.nan)
        return {"center": float(f0)} if np.isfinite(f0) else None
    return Measure(replace(scan, fit=fit_line_node()),
                   check=lambda r: first(Verdict.of(r), within("M1_freq", old, r.get("f0"), max_abs=max_jump)),
                   propose=lambda r: {f"{MODE}:freq": float(r["f0"])}, recentre=recentre)


@node(reads=_u(READOUT, DISPLACE, SLOW_PI), writes=[f"{MODE}:freq"], span="scale")
def cavity_ramsey(dev, start=0.01, step=0.01, n=100, detuning=3.0, scale=1.0, alpha=CAV_RAMSEY_ALPHA, reps=500,
                  relax=RELAX):
    """Ramsey of M1 (old manipulate.cavity_ramsey, cells 99-101): |alpha| = 0.38, 3 MHz, 100 points of 0.01 us, the
    slow qubit pi as the photon test. Writes M1:freq + delta."""
    old = dev.mode(MODE).freq
    det = float(detuning) * scale
    scan = E.cavity_ramsey(dev, Sweep(start, start + float(step) / scale * (n - 1), int(n)), detuning=det, alpha=alpha,
                           reps=reps, relax=relax)
    return Measure(replace(scan, fit=fit_ramsey_node(det)),
                   propose=lambda r: {f"{MODE}:freq": float(old + r["delta"])})


@node(reads=_u(READOUT, RESET, PARITY), writes=["q:readout.confusion.active_reset"])
def single_shot_ar(dev, reps=5000, relax=RELAX):
    """Single shot after the M1 active reset (old manipulate.single_shot_ar: qubit reset without ef, g herald, parity
    herald; the settings of the Wigner and gain-to-alpha scans): fidelity >= 0.85 on the kept shots. Writes the
    confusion matrix with active reset [P(g|g), P(e|g), P(g|e), P(e|e)] that gain_to_alpha corrects with."""
    q = dev.q
    pi = q.ge.pi()
    st = Sweep(0.0, pi.gain, 2, "state")
    tl = Timeline(E.active_reset_m1(dev, MODE), play(pi.with_(gain=st)), _readout_tail(q, relax=relax),
                  name="single_shot_ar")
    scan = Scan("single_shot_ar", tl, [Coord("state", "", [0, 1])], fit_shots_ar_node(q.readout.threshold), reps=reps,
                shots=True, meta=dict(active_reset="M1", relax=_relax(q, relax)))

    def propose(r):
        peg, pge = float(r["p_e_given_g"]), float(r["p_g_given_e"])
        return {"q:readout.confusion.active_reset": [1 - peg, peg, pge, 1 - pge]}
    return Measure(scan, propose=propose)


@node(reads=_u(READOUT, RESET, PARITY, DISPLACE, [f"{MODE}:alpha_scale"]),
      writes=[f"{MODE}:gain_to_alpha", f"{MODE}:alpha_scale"])
def gain_to_alpha(dev, alpha_max=G2A_MAX_ALPHA, n=41, max_rel=0.15, reps=2000, relax=RELAX):
    """The vacuum parity against the displacement (old manipulate.gain_to_alpha, cells 104-108, grid 10-20): |alpha|
    0 .. 1.15 in 41 points, both parity signs, M1 active reset, 2000 reps; the confusion correction with
    q:readout.confusion.active_reset; VACUUM_AUTOCAL, and each value within 15 % of the stored one. Writes
    M1:gain_to_alpha and M1:alpha_scale."""
    m, q = dev.mode(MODE), dev.q
    old_g, old_c = m.gain_to_alpha, m.alpha_scale
    scan = E.parity_gain(dev, Sweep(0.0, float(alpha_max), int(n)), both_signs=True, reset=True, reps=reps, relax=relax)
    conf = dev.get("q", "readout.confusion.active_reset")
    scan = replace(scan, fit=fit_parity_gain_node(q.readout.threshold, old_g, conf))
    return Measure(scan,
                   check=lambda r: first(Verdict.of(r),
                                         within("gain_to_alpha", old_g, r.get("gain_to_alpha"), max_rel=max_rel),
                                         within("alpha_scale", old_c, r.get("alpha_scale"), max_rel=max_rel)),
                   propose=lambda r: {f"{MODE}:gain_to_alpha": float(r["gain_to_alpha"]),
                                      f"{MODE}:alpha_scale": float(r["alpha_scale"])})


def fit_kerr_node(detuning: float, f_drive: float, g2a: float):
    """fitting.cavity_kerr.assess_kerr_ramsey (TRUST: chi2, snr, bounds, no rival minimum, K resolved) on the
    traces of mmlab.m1.cavity_kerr (one per alpha, principal-axis signal): `kerr` (MHz) = kerr_khz / 1000."""
    inner = E._fit_kerr(detuning, f_drive, g2a)

    def fit(d: Data) -> dict:
        r = inner(d)
        why = r.get("reason", "") if not r.get("ok") else ""
        r = _plain(dict(r, reason=why))
        x = np.asarray(d.x["wait"], float)
        r["n_points"] = int(np.size(d.z["m"]))
        r["span"] = float(np.ptp(x)) if x.size else np.nan
        return r
    return fit


@node(reads=_u(READOUT, DISPLACE, SLOW_PI), writes=[f"{MODE}:kerr"], name="kerr", span="span")
def kerr_node(dev, alpha_lo=0.5, alpha_hi=1.7, n_alpha=5, start=0.01, span=8.0, n=161, detuning=1.0, max_abs=0.1,
              reps=300, relax=RELAX):
    """The M1 self-Kerr (on request; manipulate phase with kerr=true): the cavity Ramsey at n_alpha displacements
    |alpha| alpha_lo .. alpha_hi (mmlab.m1.cavity_kerr: one program, alpha outer, wait inner over `span` us, virtual
    detuning `detuning` MHz), the global Fock-basis fit of fitting.cavity_kerr with its TRUST check (the Kerr pilot
    of 12-13, docs/log/2026-12-13_kerr-pilot.md). A K that one standard error leaves unresolved over the window
    (UNRESOLVED) gets a longer window (`span`); a value beyond max_abs (0.1 MHz) is CHANGE_TOO_LARGE. Writes M1:kerr."""
    m = dev.mode(MODE)
    scan = E.cavity_kerr(dev, Sweep(start, start + float(span), int(n)), Sweep(alpha_lo, alpha_hi, int(n_alpha)),
                         detuning=detuning, reps=reps, relax=relax)
    scan = replace(scan, fit=fit_kerr_node(detuning, m.freq, m.gain_to_alpha))

    return Measure(scan, check=lambda r: first(Verdict.of(r), within("kerr", 0.0, r.get("kerr"), max_abs=max_abs)),
                   propose=lambda r: {f"{MODE}:kerr": float(r["kerr"])})


def manipulate_nodes() -> list:
    return [revival_time, parity_freq, cavity_ramsey, single_shot_ar, gain_to_alpha]


def phases(top: int = 2, kerr: bool = False) -> dict:
    """{phase: [nodes]} in run order; kerr: the manipulate phase ends with the Kerr node (on request)."""
    return {"ladder": ladder_nodes(top), "manipulate": manipulate_nodes() + ([kerr_node] if kerr else [])}

