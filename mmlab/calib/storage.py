"""The storage phase of autocal as calibration nodes (mmlab/core/node.py) on the storage timelines of mmlab/storage.py
and the storage estimators of fitting/ (stream J of phase 3, docs/labdev/rebuild.md).

Per storage mode S<k> (the M1-S<k> swap), in this order (the old graph of experiments/autocal/_storage.py, 12-13):

  M1-S<k>.seed           (no scan) the swap frequency from the M2-S<k> row and the offset of the other modes
                         (finding 5), when the stored value is further than SEED_TOL from it
  M1-S<k>.spec           the weak line (gain 1000 DAC, 5 us, 32 MHz): swap.line_freq / line_gain; swap.freq moves to
                         the line only when it is 1 MHz or more away (a cold start); change limit 6 MHz
  M1-S<k>.gain_seed      (no scan) only with a working gain (param `gain`): swap frequency at that gain from the shift
                         model through the weak line and the stored swap (finding 15), pi from the rate linear in gain
  M1-S<k>.chevron        frequency x length at the stored gain; window 6 on-resonance rates in 11 rows, lengths to 1.5
                         periods, from the stored pi (finding 16); f0 and pi of the rate fit; an edge with a good rate
                         fit moves the window to f0 and repeats once (finding 4, rule `recentre`)
  M1-S<k>.lenrabi        length Rabi at f0 over 3 pi of the chevron (finding 12): swap.pi, swap.hpi
  M1-S<k>.ea_freq_coarse error amplification of the frequency, 0.3 MHz (mirror-centre fallback, finding 17)
  M1-S<k>.ea_gain        gain +- 15 %, N = 0..6 (the product must be dark over most of the window)
  M1-S<k>.ea_freq_fine   frequency 0.1 MHz (the product fit and the mirror centre must agree)
  M1-S<k>.ea_gain_fine   gain +- 5 %, 24 pulses; converged when the gain moves < 1 %
  M1-S<k>.ea_freq_fine2  frequency 0.1 MHz; converged when it moves < 1.5 kHz

Convergence (the old `converged` step) is the check of the last two nodes: a change above the tolerance is
NOT_CONVERGED, which writes the new value and runs the fine nodes once more from ea_freq_fine (rule `restart`). A mode
is a group: a node with no rule left puts back every value the mode's nodes wrote in this run and skips the rest of the
mode (the old supervise's skip of a storage mode).

Seed rules that set a value are seed nodes (findings 5, 15); seed rules that set a window are part of the scan node
that uses the window (findings 16, 12): a window is not a configuration value.

Settings are the old steps' in v2 units (gains as fractions of full scale, v1 DAC / 32766). The estimators read the
signal as P(e) from the calibrated readout levels (q:readout.Ig, q:readout.Ie): the photon in M1 reads e, so a swap
reads as a dip from the bright level whatever the readout phase (the start-level checks need the orientation).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from fitting.chevron import AUTOCAL_STORAGE, STORAGE_FIT, check_chevron, fit_chevron, next_window_center
from fitting.error_amplification import ea_product
from fitting.rabi import SWAP_AUTOCAL, check_rabi, fit_length_rabi
from fitting.spectroscopy import AUTOCAL as LINE_AUTOCAL
from fitting.spectroscopy import check_line, fit_lorentzian
from fitting.storage import CONVERGED_AUTOCAL, SWAP_EA_AUTOCAL, check_swap_ea, fit_swap_ea
from mmlab import storage as S
from mmlab.core.node import Measure, Reason, Verdict, first, node, within
from mmlab.core.pulse import Sweep
from mmlab.core.run import Data
from mmlab.qubit import GAIN_MAX
from theory.storage_seeds import (
    chevron_window,
    pi_at_gain,
    seed_from_reference,
    swap_freq_at_gain,
    swap_rabi_window,
    swap_seed_from_spec,
)

from .m1 import fock, pk
from .qubit import DAC, EF_PI, GE_PI, READOUT, _curve, _judged, _u, signal

STORS = (4, 5, 6, 7)                    # default modes (the transduction set of the 12-10 night plan)
ALL_STORS = tuple(range(1, 8))          # the modes of the swap table (the seed's reference)
SEED_TOL = 2.0                          # MHz: keep the stored swap frequency when the M2-offset seed is this close
SPEC_GAIN = 1000 * DAC                  # the weak line's drive (single_qubit_autocalibrate_v2 cell 110)
SPEC_KEEP = 1.0                         # MHz: swap_seed_from_spec
RELAX = 2500.0
PHOTON = fock(1)                        # |1> in M1 by the ladder and back (storage spectroscopy, chevron, length Rabi)
M1_PHOTON = _u(GE_PI, EF_PI, pk("f0-g1"))   # |1> in M1 by the qubit pulses and f0-g1 (error amplification)


def row(stor) -> str:
    return f"M1-S{int(stor)}"


def swap_keys(stor, which: str = "pi", skip=()) -> list:
    """The keys of dev.pair(stor).swap.<which>(): freq, gain, the plateau, the ramp (row, else the setup's)."""
    r = row(stor)
    out = [f"{r}:swap.freq", f"{r}:swap.gain", f"{r}:swap.{which}", f"{r}:swap.ramp_sigma", ":storage.ramp_sigma"]
    return [k for k in out if k.split(":")[1].removeprefix("swap.") not in skip]


def pe(d: Data, ig: float, ie: float, read: str = "m") -> np.ndarray:
    """P(e) from the I quadrature and the calibrated levels (shape of the read)."""
    return (np.asarray(d.z[read]).real - float(ig)) / (float(ie) - float(ig))


# ---- estimators with autocal's limits -------------------------------------------------------------------------------
def fit_spec_node(d: Data) -> dict:
    """Lorentzian on all points of the principal-axis trace (old storage.spec: drop_ends False), check_line with
    autocal's limits. `freq` = the weak line."""
    x, y = np.asarray(d.x["freq"], float), signal(d)
    r = fit_lorentzian(x, y, drop_ends=False)
    why = check_line(r, x, y, drop_ends=False, **LINE_AUTOCAL)["reason"] if r["ok"] else ""
    r = _curve(_judged(r, why), x)
    r["freq"], r["freq_err"] = r.get("f0"), r.get("f0_err")
    return r


def fit_chevron_node(ig: float, ie: float, t_scale: float = 1.0):
    """fitting.chevron.fit_chevron with STORAGE_FIT on P(e), check_chevron with AUTOCAL_STORAGE: `freq` = f0,
    `pi_length` = 1 / (2 rabi). `next_center`: where the window moves when only the window is wrong (finding 4; NaN
    when the rate fit cannot place the resonance). t_scale: the length axis is t_scale x the swept length (a Floquet
    train of N pulses: N)."""
    def fit(d: Data) -> dict:
        z = pe(d, ig, ie)
        if list(d.x)[0] == "length":                     # an outer loop over the length: z[length, freq]
            z = z.T
        t = t_scale * np.asarray(d.x["length"], float)
        raw = dict(fit_chevron(d.x["freq"], t, z, **STORAGE_FIT))
        nxt = next_window_center(raw)
        why = check_chevron(raw, **AUTOCAL_STORAGE) if raw.get("ok") else ""
        r = _judged(raw, why)
        rows = r.pop("_rows", None)
        if rows is not None:
            r["_arrays"] = dict(row_freq=rows["freq"], row_rate=rows["rate"], row_used=rows["used"].astype(float),
                                pe=z)
        r["next_center"] = float(nxt)
        r["freq"], r["freq_err"] = r.get("f0"), r.get("f0_err")
        r["pe_start"] = float(np.median(z[:, 0])) if z.size else np.nan
        r["pe_min"] = float(np.min(z)) if z.size else np.nan
        return r
    return fit


def fit_lenrabi_node(ig: float, ie: float):
    """Swap length Rabi on P(e) (fit_length_rabi, start phase 0 as the old step) with SWAP_AUTOCAL (starts at the
    photon-in-M1 level, at least 6 points per period, pi inside the scan)."""
    def fit(d: Data) -> dict:
        x = np.asarray(d.x["length"], float)
        y = pe(d, ig, ie)
        r = fit_length_rabi(x, y, start=dict(phase_deg=0))
        return _curve(_judged(r, check_rabi(r, **SWAP_AUTOCAL) if r["ok"] else ""), x)
    return fit


def fit_swap_ea_node(ig: float, ie: float, parameter: str, fine: bool, baseline: bool):
    """The product of the rows scaled to e (the photon back in M1), fitting.storage.fit_swap_ea (product peak with the
    spike guard, product median, mirror centre, sharp peak) and check_swap_ea with SWAP_EA_AUTOCAL: `value` (the
    frequency or gain to write; on a window move the new centre), `how`, `recentre`."""
    def fit(d: Data) -> dict:
        x = np.asarray(d.x["x"], float)
        rows = np.asarray(d.z["m"]).real
        try:
            prod = ea_product(rows, (ig, ie), "e")
        except Exception as ex:       # noqa: BLE001
            return dict(ok=False, reason=f"product failed: {ex}", reason_code="")
        r = dict(fit_swap_ea(x, prod, rows, drop_spike=True))
        step = float(np.median(np.diff(x))) if x.size > 1 else np.nan
        v = check_swap_ea(r, param=parameter, fine=fine, baseline=baseline, step=step, **SWAP_EA_AUTOCAL)
        r = {k: val for k, val in r.items() if k not in ("_x", "_y")}
        why = v["reason"]                                 # '' also when the symmetry fallback passes a failed fit
        r.update(ok=not why, reason=why, reason_code=getattr(why, "code", "") if why else "")
        r.update(value=v["value"], how=v["how"], recentre=v["recentre"], edge_only=v["edge_only"])
        r["_arrays"] = dict(product=prod)
        return _curve(r, x) if r.get("how") == "product" else r
    return fit


# ---- seeds ----------------------------------------------------------------------------------------------------------
def _valid(v) -> bool:
    try:
        return v is not None and np.isfinite(float(v)) and float(v) > 0
    except (TypeError, ValueError):
        return False


def seed_freq(dev, stor, tol=SEED_TOL):
    """Finding 5: the swap frequency of M1-S<k> from the M2-S<k> row and the median offset M1-Sj - M2-Sj of the other
    modes (theory.storage_seeds.seed_from_reference; leave-one-out on the stored tables: within 1.3 MHz at one bias,
    2 MHz across biases). Proposes it only when the stored value is not set or further than `tol` (a stale value from
    another bias: 0.40 mA S7 was 22 MHz off and needed a hand write, finding 13)."""
    m1 = {j: dev.get(row(j), "swap.freq") for j in ALL_STORS}
    m2 = {j: dev.get(f"M2-S{j}", "swap.freq") for j in ALL_STORS}
    k = int(stor)
    ref = {j: float(v) for j, v in m2.items() if _valid(v)}
    known = {j: float(v) for j, v in m1.items() if _valid(v) and j != k}
    seeds = seed_from_reference(ref, known)
    if k not in seeds:
        return {}
    cur = m1[k]
    if _valid(cur) and abs(float(cur) - seeds[k]) <= tol:
        return {}
    return {f"{row(k)}:swap.freq": float(seeds[k])}


def _seed_reads(stor):
    return [f"{row(j)}:swap.freq" for j in ALL_STORS] + [f"M2-S{j}:swap.freq" for j in ALL_STORS]


def gain_seed(dev, stor, gain=None):
    """Finding 15: the swap at another working gain `gain` (fraction; None: keep the stored gain, nothing proposed):
    frequency from the shift model f = f0 + a g^2 through the weak line of this run and the stored swap, pi from the
    rate linear in gain (theory.storage_seeds). Without a weak line the frequency stays."""
    r = row(stor)
    f, g, pi = (dev.get(r, f"swap.{x}") for x in ("freq", "gain", "pi"))
    fl, gl = dev.get(r, "swap.line_freq"), dev.get(r, "swap.line_gain")
    if gain is None or not _valid(g) or abs(float(gain) - float(g)) < 1e-12:
        return {}
    gain = float(gain)
    new_f = swap_freq_at_gain([(gl, fl), (g, f)], gain) if _valid(fl) and _valid(gl) and gl != g else float(f)
    out = {f"{r}:swap.gain": gain, f"{r}:swap.freq": float(new_f)}
    if _valid(pi):
        p = pi_at_gain(pi, g, gain)
        out.update({f"{r}:swap.pi": p, f"{r}:swap.hpi": p / 2})
    return out


# ---- scans ----------------------------------------------------------------------------------------------------------
def spec_node(dev, stor, center=None, span=12.0, npts=151, gain=SPEC_GAIN, length=5.0, keep=SPEC_KEEP, max_jump=6.0,
              reps=250, relax=500.0):
    """The weak line (old storage.<row>.spec, cell 110: steps of 0.08 MHz around the swap frequency, gain 1000 DAC,
    5 us, relax 500 us), over +- max_jump (12 MHz in 151 points; the old step had 400 points, 32 MHz). A line farther
    away is refused anyway, and a wider window lets the fit take another feature: bf5 0.40 mA M1-S6 12-18 (cn3w2), the
    32 MHz window held the gain-dependent feature 14 MHz below the swap (finding 15) and the fit took it.
    Writes swap.line_freq and swap.line_gain (the shift-model point of findings 14 and 15),
    and swap.freq only when the line is `keep` (1 MHz) or more from it (theory.storage_seeds.swap_seed_from_spec: the
    drive shifts the swap from the weak line by up to 0.4 MHz, so a close line is no better than the stored value).
    A line more than 6 MHz from the stored swap is CHANGE_TOO_LARGE (the seed node handles cold starts)."""
    r_ = row(stor)
    old = float(dev.get(r_, "swap.freq"))
    c = old if center is None else float(center)
    scan = S.storage_spectroscopy(dev, stor, Sweep(c - span / 2, c + span / 2, int(npts)), gain=float(gain),
                                  length=float(length), reps=reps, relax=relax)

    def propose(r):
        new, _ = swap_seed_from_spec(r["f0"], old, keep=keep)
        out = {f"{r_}:swap.line_freq": float(r["f0"]), f"{r_}:swap.line_gain": float(gain)}
        if new != old:
            out[f"{r_}:swap.freq"] = float(new)
        return out
    return Measure(replace(scan, fit=fit_spec_node),
                   check=lambda r: first(Verdict.of(r), within("weak_line", old, r.get("f0"), max_abs=max_jump)),
                   propose=propose)


def chevron_node(dev, stor, center=None, scale=1.0, span_rates=6.0, n_rows=11, n_lengths=50, periods=1.5, pi_guess=2.0,
                 reps=200, relax=RELAX):
    """Frequency x swap length at the stored gain (old storage.<row>.chevron; 200 reps). Window from the stored pi
    (theory.storage_seeds.chevron_window, finding 16): span_rates x scale on-resonance rates (1 / (2 pi)) in n_rows
    rows centred on swap.freq, lengths to `periods` periods at resonance (pi_guess when pi is not set). Writes
    swap.freq = f0, swap.pi = 1 / (2 rabi), swap.hpi = pi / 2. widen: `scale`; recentre (finding 4): the window centre
    on f0 of a good rate fit when only the window is wrong; narrow (rows too coarse for the swap rate): `scale` / 3."""
    r_ = row(stor)
    sw = dev.pair(stor).swap
    pi = dev.get(r_, "swap.pi")
    pi = float(pi) if _valid(pi) else float(pi_guess)
    c = sw.freq if center is None else float(center)
    w = chevron_window(c, pi, n_rows=int(n_rows), span_rates=float(span_rates) * scale, n_lengths=int(n_lengths),
                       periods=float(periods))
    scan = S.storage_chevron(dev, stor, Sweep(w["sweep_start"], w["sweep_stop"], w["sweep_npts"]),
                             Sweep(w["start"], w["start"] + w["step"] * (w["expts"] - 1), w["expts"]), reps=reps,
                             relax=relax)
    q = dev.q

    def propose(r):
        return {f"{r_}:swap.freq": float(r["f0"]), f"{r_}:swap.pi": float(r["pi_length"]),
                f"{r_}:swap.hpi": float(r["pi_length"]) / 2}

    def recentre(r):
        c2 = r.get("next_center", np.nan)
        return {"center": float(c2)} if np.isfinite(c2) else None
    return Measure(replace(scan, fit=fit_chevron_node(q.readout.Ig, q.readout.Ie)), propose=propose, recentre=recentre)


def lenrabi_node(dev, stor, span_pi=3.0, n=60, start=0.02, reps=300, relax=RELAX):
    """Swap length Rabi at the stored frequency and gain (old storage.<row>.len_rabi, 300 reps) over span_pi (3) pi of
    the stored (chevron) pi in n (60) points (theory.storage_seeds.swap_rabi_window, finding 12: the fixed 3 us window
    was 0.6 period for S5). Writes swap.pi and swap.hpi = pi / 2."""
    r_ = row(stor)
    w = swap_rabi_window(float(dev.get(r_, "swap.pi")), n=int(n), span_pi=float(span_pi), start=float(start))
    scan = S.storage_length_rabi(dev, stor, Sweep(w["start"], w["start"] + w["step"] * (w["expts"] - 1), w["expts"]),
                                 reps=reps, relax=relax)
    q = dev.q
    return Measure(replace(scan, fit=fit_lenrabi_node(q.readout.Ig, q.readout.Ie)),
                   propose=lambda r: {f"{r_}:swap.pi": float(r["pi_length"]),
                                      f"{r_}:swap.hpi": float(r["pi_length"]) / 2})


def _converged(name, old, new, tol_abs=None, tol_rel=None) -> Verdict:
    """NOT_CONVERGED when the accepted step moved the value by more than the tolerance (finding 11)."""
    v = within(name, old, new, max_abs=tol_abs, max_rel=tol_rel)
    return v if v.ok else Verdict.failed(Reason.NOT_CONVERGED, f"not converged: {v.text}", **v.info)


def ea_node(dev, stor, parameter="frequency", center=None, width=0.3, n=75, n_max=12, n_start=0, n_step=2, fine=False,
            baseline=False, converge=False, reps=50, relax=RELAX):
    """Error amplification of the swap (old storage.<row>.ea_*; 75 points, 50 reps, relax 2500 us): frequency over
    `width` MHz, or gain over `width` x the stored gain (kept in [0, GAIN_MAX]); N = n_start..n_max in steps of n_step
    (each N plays 2 N swaps). converge: the change of this step is the convergence test (gain 1 %, frequency 1.5 kHz:
    fitting.storage.CONVERGED_AUTOCAL). Writes swap.freq or swap.gain. widen: `width`; recentre: the window on the value
    of check_swap_ea (a clean peak at the edge, a sharp product peak, the window end of a gain scan)."""
    r_ = row(stor)
    sw = dev.pair(stor).swap
    if parameter == "frequency":
        old = float(sw.freq)
        c = old if center is None else float(center)
        x = Sweep(c - width / 2, c + width / 2, int(n))
        key = f"{r_}:swap.freq"
    elif parameter == "gain":
        old = float(sw.gain)
        c = old if center is None else float(center)
        x = Sweep(max(0.0, c - width * old / 2), min(GAIN_MAX, c + width * old / 2), int(n))
        key = f"{r_}:swap.gain"
    else:
        raise ValueError("parameter must be 'frequency' or 'gain'")
    scan = S.storage_error_amplification(dev, stor, x, parameter=parameter, kind="pi", n_max=int(n_max),
                                         n_start=int(n_start), n_step=int(n_step), reps=reps, relax=relax)
    q = dev.q
    fit = fit_swap_ea_node(q.readout.Ig, q.readout.Ie, parameter, fine, baseline)

    def check(r):
        v = Verdict.of(r)
        if not v.ok or not converge:
            return v
        if parameter == "gain":
            return _converged("gain", old, r.get("value"), tol_rel=CONVERGED_AUTOCAL["tol_gain"])
        return _converged("freq", old, r.get("value"), tol_abs=CONVERGED_AUTOCAL["tol_freq"])

    def recentre(r):
        v = r.get("value", np.nan)
        v = float(v) if v is not None else np.nan
        if r.get("recentre") and np.isfinite(v):
            return {"center": v}
        if parameter == "gain" and Verdict.of(r).reason == Reason.EDGE and np.isfinite(v):
            # the product peak sits at an end of the gain window but the estimator did not move it (12-18, bf5 M1-S7
            # cmvw5: centre at the low end, snr 5): the window moves so that end is its centre, as the old phase's
            # "window moved" (the swap gain may lie outside the window)
            return {"center": x.start if v - x.start < x.stop - v else x.stop}
        return None
    return Measure(replace(scan, fit=fit), check=check, propose=lambda r: {key: float(r["value"])}, recentre=recentre)


# ---- the graph ------------------------------------------------------------------------------------------------------
EA_STEPS = (   # name, parameter, width, rows (n_max, n_step), fine, baseline, converge  (old _storage.phases)
    ("ea_freq_coarse", "frequency", 0.3, (12, 2), False, False, False),
    ("ea_gain", "gain", 0.3, (6, 1), False, True, False),
    ("ea_freq_fine", "frequency", 0.1, (12, 2), True, False, False),
    ("ea_gain_fine", "gain", 0.1, (12, 2), False, False, True),
    ("ea_freq_fine2", "frequency", 0.1, (12, 2), True, False, True),
)


def mode_nodes(stor) -> list:
    """The nodes of one storage mode, in run order; group M1-S<k> (a skip puts back the mode's values)."""
    r_ = row(stor)
    grp = dict(group=r_, skippable=True)

    def mk(name, fn, reads, writes, span=None, reps="reps", restart_at=None, extra_rules=(), **params):
        return node(reads=_u(reads), writes=list(writes), name=f"{r_}.{name}", span=span, reps=reps,
                    restart_at=restart_at, extra_rules=extra_rules, **grp)(fn).with_(stor=int(stor), **params)
    sw_w = [f"{r_}:swap.freq", f"{r_}:swap.pi", f"{r_}:swap.hpi"]
    nodes = [
        mk("seed", seed_freq, _seed_reads(stor), [f"{r_}:swap.freq"], reps=None),
        mk("spec", spec_node, READOUT + PHOTON + [f"{r_}:swap.freq"],
           [f"{r_}:swap.line_freq", f"{r_}:swap.line_gain", f"{r_}:swap.freq"], span="span"),
        mk("gain_seed", gain_seed, [f"{r_}:swap.{x}" for x in ("freq", "gain", "pi", "line_freq", "line_gain")],
           [f"{r_}:swap.gain"] + sw_w, reps=None),
        mk("chevron", chevron_node, READOUT + PHOTON + swap_keys(stor, skip=("pi",)) + [f"{r_}:swap.pi"], sw_w,
           span="scale"),
        mk("lenrabi", lenrabi_node, READOUT + PHOTON + swap_keys(stor, skip=("pi",)) + [f"{r_}:swap.pi"],
           [f"{r_}:swap.pi", f"{r_}:swap.hpi"], span="span_pi"),
    ]
    for name, par, width, (n_max, n_step), fine, base, conv in EA_STEPS:
        nodes.append(mk(name, ea_node, READOUT + M1_PHOTON + swap_keys(stor),
                        [f"{r_}:swap.freq" if par == "frequency" else f"{r_}:swap.gain"], span="width",
                        restart_at=f"{r_}.ea_freq_fine" if conv else None,
                        extra_rules=("widen_noise",) if name == "ea_gain" else (), parameter=par, width=width,
                        n_max=n_max, n_step=n_step, fine=fine, baseline=base, converge=conv))
    return nodes


def storage_nodes(stors=STORS) -> list:
    return [n for k in stors for n in mode_nodes(k)]


def phases(stors=STORS) -> dict:
    """{phase: [nodes]}: the storage phase over `stors` (one group per mode, in the given order)."""
    return {"storage": storage_nodes(stors)}
