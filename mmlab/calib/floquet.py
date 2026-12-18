"""The Floquet phase of autocal as calibration nodes: locate the Floquet (Trotter) swap of each M1-S<k> pair at a new
bias, refine its frequency and gain by error amplification, then the pairwise phase matrix (stream J of phase 3,
docs/labdev/rebuild.md; the old experiments/autocal/_floquet.py, guan's 11-07 recalibration, jonginn's
floquet_calibration.py cells 2-3).

Per mode S<k>, in this order:

  M1-S<k>.fl_seed        (no scan) gain and frequency of the pi / pi_frac pulse from the calibrated swap of this bias
                         (theory.storage_seeds.floquet_gain: rate linear in the gain, L_eff = length + 3 ramp_sigma;
                         floquet_freq: the shift model through the weak line (gain <= 1000 DAC) and the swap; without
                         such a line the swap frequency)
  M1-S<k>.fl_locate      a Floquet chevron at the seeded gain: detuning +- 0.4 MHz (21 rows) x the plateau of the
                         pi_frac pulses (30 lengths to 3 L_eff), 100 reps (floquet_chevron below). The rows' rates
                         against the drive time pi_frac x plateau follow the generalised Rabi form (fitting.chevron,
                         STORAGE_FIT, AUTOCAL_STORAGE): f0 is the Floquet frequency, the on-resonance rate against the
                         target 1 / (2 pi_frac L_eff) corrects the gain (rate linear in gain), and the frequency moves
                         with the gain by the shift model when a weak line is known. The rows must start at the
                         photon-in-M1 level, else the phase stops with READOUT (a preparation or readout problem: no
                         wider scan helps); the resonance row needs a swap contrast >= 0.15, else NOISE (more reps).
                         The swap need not reach the dark level (bf5 0.40 mA M1-S4 12-18: contrast 0.23-0.25 on a
                         clean chevron). Finding 14 and the proposal of docs/log/2026-12-18_storage-fits.md.
  M1-S<k>.fl_ea_freq_coarse, fl_ea_gain_coarse, fl_ea_freq_fine, fl_ea_gain_fine
                         error amplification of the pi/N pulse (old floquet.<row>.ea_*: frequency 0.1 / 0.05 MHz in 50
                         points, N = 0..7; gain 25 % / 15 % in 60 points, N = 0..8; 100 reps, relax 200 us, active
                         reset with the M1 and storage dumps); fitting.storage.check_floquet_ea (the 11-07 rule).
Then for every ordered pair A != B, coarse (n = 0..20 in 4s, +-10 deg) then fine (n = 0..40 in 8s, +-3 deg):
  phase_<pass>.S<A><-S<B>  the Stark phase a B pulse leaves on A (mmlab.storage.stark_amplification; 51 phases, 100
                         reps, relax 100 us): M1-S<A>:floquet.phase_from.M1-S<B>, the undivided fitted value
                         (fitting.storage.check_stark_phase, STARK_AUTOCAL).

Groups: the EA nodes of a mode are one group (a skip puts back that mode's Floquet values, as the old supervise); each
phase-matrix entry is its own group (a skip keeps the old entry). The locate node is not skippable: a mode that cannot
be located stops the phase with its reason.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from fitting.error_amplification import ea_product, fit_error_amplification
from fitting.storage import FLOQUET_EA_AUTOCAL, STARK_AUTOCAL, check_floquet_ea, check_stark_phase, stark_recentre
from mmlab import storage as S
from mmlab.core.node import Measure, Reason, Verdict, first, node
from mmlab.core.pulse import Sweep
from mmlab.core.run import Coord, Data, Outer, Scan
from mmlab.core.timeline import Timeline, delay, play, repeat
from mmlab.qubit import GAIN_MAX, _readout_tail, _relax
from theory.storage_seeds import RAMP_FACTOR, fit_shift, floquet_freq, floquet_gain

from .m1 import pk
from .qubit import DAC, EF_PI, GE_PI, READOUT, RESET, _curve, _judged, _u
from .storage import STORS, fit_chevron_node, pe, row, swap_keys

LINE_MAX_GAIN = 1000 * DAC * 1.001       # a weak line up to this gain seeds the Floquet frequency (finding 14)
LOCATE_LEVELS = dict(min_start=0.6, min_contrast=0.15)
M1_PHOTON = _u(GE_PI, EF_PI, pk("f0-g1"))
DUMP = ["M1-D2:swap.freq", "M1-D2:swap.gain", "M1-D2:swap.pi", "M1-D2:swap.ramp_sigma", ":storage.ramp_sigma",
        "M1:chi_ge", "M1:chi_ef"]
STARK_PASS = dict(coarse=dict(n_pulses=(0, 4, 8, 12, 16, 20), half_span=10.0),
                  fine=dict(n_pulses=(0, 8, 16, 24, 32, 40), half_span=3.0))


def fl_keys(stor, skip=()) -> list:
    """The keys of dev.pair(stor).floquet.pulse() (preload_flattop / flat_top rows) and its pi_frac."""
    r = row(stor)
    return [f"{r}:floquet.{f}" for f in ("freq", "gain", "length", "ramp_sigma", "waveform", "pi_frac") if f not in skip]


def reset_keys(*stors) -> list:
    """The keys of mmlab.storage.active_reset_full(dev, man=True, storages=stors): the qubit reset, the M1 dump and
    each storage's swap pi."""
    return _u(READOUT, RESET, DUMP, *[swap_keys(k) for k in stors])


# ---- the Floquet chevron (a timeline: the port FloquetChevronExperiment as a sequence) --------------------------------
def floquet_chevron(dev, stor, freq: Sweep, length: Sweep, gain: float | None = None, gap: float = S.FLOQUET_GAP,
                    reset: bool = True, mode: str = "M1", reps: int = 100, relax: float = 200.0) -> Scan:
    """The Floquet swap over frequency x plateau (port qsim FloquetChevronExperiment, swept_params detune x length):
    [active reset with the M1 and storage dumps], 0.2 us, |1> in M1 (ge pi, e-f pi, f0-g1), pi_frac Floquet pulses at
    `gain` (default the row's) back to back with `gap` after each (one hardware loop), the photon back (f0-g1, e-f),
    25 ns, readout. The qubit reads e while the photon is in M1. The plateau is the outer loop (one program per
    length: a preload_flattop's plateau is part of its waveform, and a flat_top with the Floquet ramps of 2 ns is
    shorter than the generator plays); the frequency is a hardware sweep. DEVIATION: the port ran one program per
    point and refused preload_flattop rows (v1 qick could not set their length). Data: z[length, freq].
    Estimator: none here (the locate node wraps fitting.chevron)."""
    p = dev.pair(stor)
    fl = p.floquet
    base = fl.pulse(**({} if gain is None else dict(gain=float(gain))))
    f = Sweep(freq.start, freq.stop, freq.n, "freq")
    pre, post = S._m1_photon(dev, mode)
    rst = [S.active_reset_full(dev, man=True, storages=[stor], mode=mode)] if reset else []
    q = dev.q
    lengths = tuple(float(x) for x in np.linspace(length.start, length.stop, length.n))

    def build(L):
        pulse = base.with_(freq=f, length=float(L), name=f"{p.target}.floquet_chevron")
        return Timeline(rst, delay(S.EA_SETTLE), pre, repeat(fl.pi_frac, play(pulse), delay(gap), hw=True), post,
                        _readout_tail(q, relax=relax), name="floquet_chevron")
    return Scan(f"floquet_chevron_{p.target}", None, [Coord("freq", "MHz", f.values(), param="freq")], None,
                reps=reps, outer=Outer("length", lengths, build, "us"),
                meta=dict(stor=p.target, freq=[f.start, f.stop, f.n], length=[length.start, length.stop, length.n],
                          gain=float(base.gain), pi_frac=fl.pi_frac, gap=gap, reset=reset, mode=mode,
                          relax=_relax(q, relax)))


# ---- estimators -----------------------------------------------------------------------------------------------------
def fit_locate_node(ig: float, ie: float, pi_frac: int, min_start=0.6, min_contrast=0.15):
    """The storage chevron estimator on the drive time pi_frac x plateau, after the start test: the median start
    level of the rows (shortest plateau) at least `min_start` (P(e)), else READOUT (the photon is not in M1). A good
    chevron fit then passes when its resonance row has a contrast of at least `min_contrast` (P(e)), else NOISE
    (more reps). The Floquet swap need not reach the dark level: bf5 0.40 mA M1-S4 12-18 (crv6g, c5ktr) gave a clean
    chevron (10 rows, rates 2 % from the generalised Rabi form, f0 878.846(3) MHz, rate 0.190 against the target
    0.189) with a contrast of only 0.23-0.25 (P(e) 0.8 -> 0.5; the plain swap of the same mode: 0.78), and the old
    test "darkest P(e) <= 0.35" stopped it as READOUT. The chevron's own checks (rows that oscillate, the rate form,
    the start level at f0) keep a fit to noise out."""
    inner = fit_chevron_node(ig, ie, t_scale=float(pi_frac))

    def fit(d: Data) -> dict:
        r = inner(d)
        if not r.get("pe_start", np.nan) >= min_start:
            r.update(ok=False, reason=(f"the rows start at P(e) {r.get('pe_start', np.nan):.2f} < {min_start}: the "
                                       "photon is not in M1 before the Floquet pulses (preparation or readout)"),
                     reason_code=Reason.READOUT.value)
        elif r.get("ok") and not r.get("contrast_at_f0", np.nan) >= min_contrast:
            r.update(ok=False, reason=(f"swap contrast at f0 {r.get('contrast_at_f0', np.nan):.2f} < {min_contrast} "
                                       "(P(e))"), reason_code=Reason.NOISE.value)
        return r
    return fit


def fit_floquet_ea_node(ig: float, ie: float):
    """The product of the rows scaled to e, fit_error_amplification (no spike guard, as the old step) and the 11-07
    rule check_floquet_ea (FLOQUET_EA_AUTOCAL): `value`, `recentre`."""
    def fit(d: Data) -> dict:
        x = np.asarray(d.x["x"], float)
        try:
            prod = ea_product(np.asarray(d.z["m"]).real, (ig, ie), "e")
        except Exception as ex:       # noqa: BLE001
            return dict(ok=False, reason=f"product failed: {ex}", reason_code="")
        r = dict(fit_error_amplification(x, prod, periodic=False))
        v = check_floquet_ea(r, x, prod, **FLOQUET_EA_AUTOCAL)
        r = {k: val for k, val in r.items() if k not in ("_x", "_y")}
        why = v["reason"]
        r.update(ok=not why, reason=why, reason_code=getattr(why, "code", "") if why else "", value=v["value"],
                 recentre=v["recentre"], peak=v["peak"])
        r["_arrays"] = dict(product=prod)
        return _curve(r, x)
    return fit


def fit_stark_node(ig: float, ie: float, which: str):
    """The rows (one per B pulse count) scaled to g, their product, the periodic Gaussian peak, check_stark_phase with
    STARK_AUTOCAL[which]: `phase_from` (deg); `recentre` when a clean peak sits at or just past the edge."""
    lim = STARK_AUTOCAL[which]

    def fit(d: Data) -> dict:
        x = np.asarray(d.x["advance"], float)
        try:
            prod = ea_product(np.asarray(d.z["m"]).real, (ig, ie), "g")
        except Exception as ex:       # noqa: BLE001
            return dict(ok=False, reason=f"product failed: {ex}", reason_code="")
        r = dict(fit_error_amplification(x, prod, periodic=True))
        why = check_stark_phase(r, x, **lim)
        rec = stark_recentre(r, x, **lim)
        r = {k: val for k, val in r.items() if k not in ("_x", "_y")}
        r = _judged(dict(r, ok=bool(r.get("ok"))), why) if r.get("ok") else dict(r, reason_code="")
        r["phase_from"], r["phase_from_err"] = r.get("center"), r.get("center_err")
        r["recentre"] = bool(rec)
        r["_arrays"] = dict(product=prod)
        return _curve(r, x)
    return fit


# ---- nodes ----------------------------------------------------------------------------------------------------------
def _valid(v) -> bool:
    try:
        return v is not None and np.isfinite(float(v)) and float(v) > 0
    except (TypeError, ValueError):
        return False


def _shift_points(dev, r):
    fl, gl = dev.get(r, "swap.line_freq"), dev.get(r, "swap.line_gain")
    f, g = dev.get(r, "swap.freq"), dev.get(r, "swap.gain")
    return fl, gl, f, g


def fl_seed(dev, stor):
    """Finding 14: the Floquet pulse from the calibrated swap of this bias. Gain: floquet_gain (one pulse turns
    pi / pi_frac; within 0.5 % of the calibrated 0.15 mA gains for 5 of 7 modes). Frequency: floquet_freq through the
    weak line when it was taken at <= 1000 DAC (8-20 kHz from the calibrated 0.15 mA values), else the swap
    frequency (the Stark shift at the Floquet gain is then not corrected; the locate chevron's +-0.4 MHz covers
    it)."""
    r = row(stor)
    fl, gl, f, g = _shift_points(dev, r)
    pi = dev.get(r, "swap.pi")
    frac = dev.get(r, "floquet.pi_frac")
    length, ramp = dev.get(r, "floquet.length"), dev.get(r, "floquet.ramp_sigma")
    gf = floquet_gain(g, pi, int(frac), length, ramp)
    ff = floquet_freq(fl, gl, f, g, gf) if _valid(fl) and _valid(gl) and gl <= LINE_MAX_GAIN else float(f)
    return {f"{r}:floquet.gain": float(min(gf, GAIN_MAX)), f"{r}:floquet.freq": float(ff)}


def locate_node(dev, stor, center=None, half=0.4, n_rows=21, n_lengths=30, periods=1.5, reset=True, reps=100,
                relax=200.0):
    """The Floquet chevron at the seeded gain (see the module doc). Window: `half` MHz each side of floquet.freq in
    n_rows rows; plateau from 20 ns to `periods` (1.5) periods of the on-resonance swap at the target rate (2 L_eff per
    period) in n_lengths points. Writes
    floquet.freq (f0, moved by the shift model with the gain change when a weak line is known) and floquet.gain
    (gain x target rate / fitted rate). widen: `half`; recentre: onto f0 when only the window is wrong."""
    r_ = row(stor)
    fl = dev.pair(stor).floquet
    frac, gain, f_cur = fl.pi_frac, float(fl.gain), float(fl.freq)
    length, ramp = float(dev.get(r_, "floquet.length")), float(dev.get(r_, "floquet.ramp_sigma"))
    l_eff = length + RAMP_FACTOR * ramp
    c = f_cur if center is None else float(center)
    top = float(periods) * 2 * l_eff
    scan = floquet_chevron(dev, stor, Sweep(c - half, c + half, int(n_rows)),
                           Sweep(0.02, top - RAMP_FACTOR * ramp, int(n_lengths)), reset=bool(reset), reps=reps,
                           relax=relax)
    q = dev.q
    target = 1.0 / (2 * frac * l_eff)
    fl_, gl, f_sw, g_sw = _shift_points(dev, r_)
    a = fit_shift([(gl, fl_), (g_sw, f_sw)])[1] if _valid(fl_) and _valid(gl) and gl != g_sw else 0.0

    def check(r):
        v = Verdict.of(r)
        if not v.ok:
            return v
        g_new = gain * target / r["rabi"]
        if not 0 < g_new <= GAIN_MAX:
            return Verdict.failed(Reason.LIMIT, f"Floquet gain {g_new:.4g} outside (0, {GAIN_MAX:.4g}]", gain=g_new)
        return Verdict.passed(gain_new=g_new, gain_ratio=g_new / gain, rate_target=target)

    def propose(r):
        g_new = gain * target / r["rabi"]
        f_new = float(r["f0"]) + (a * (g_new ** 2 - gain ** 2) if np.isfinite(a) else 0.0)
        return {f"{r_}:floquet.freq": f_new, f"{r_}:floquet.gain": float(g_new)}

    def recentre(r):
        c2 = r.get("next_center", np.nan)
        return {"center": float(c2)} if np.isfinite(c2) else None
    return Measure(replace(scan, fit=fit_locate_node(q.readout.Ig, q.readout.Ie, frac, **LOCATE_LEVELS)),
                   check=check, propose=propose, recentre=recentre)


def fl_ea_node(dev, stor, parameter="frequency", center=None, width=0.1, n=50, n_max=7, reset=True, reps=100,
               relax=200.0):
    """Error amplification of the Floquet pi/N pulse (old floquet.<row>.ea_*): frequency over `width` MHz, or gain over
    `width` x the gain; N = 0..n_max (each N plays 2 N pi_frac pulses, frequency rows at alternating phases).
    Writes floquet.freq or floquet.gain. widen: `width`; recentre: onto the clean edge peak or the window end."""
    r_ = row(stor)
    fl = dev.pair(stor).floquet
    if parameter == "frequency":
        c = float(fl.freq) if center is None else float(center)
        x = Sweep(c - width / 2, c + width / 2, int(n))
        key = f"{r_}:floquet.freq"
    elif parameter == "gain":
        g = float(fl.gain)
        c = g if center is None else float(center)
        x = Sweep(max(0.0, c - width * g / 2), min(GAIN_MAX, c + width * g / 2), int(n))
        key = f"{r_}:floquet.gain"
    else:
        raise ValueError("parameter must be 'frequency' or 'gain'")
    scan = S.floquet_error_amplification(dev, stor, x, parameter=parameter, n_max=int(n_max), reset=bool(reset),
                                         reps=reps, relax=relax)
    q = dev.q

    def recentre(r):
        v = r.get("value", np.nan)
        return {"center": float(v)} if r.get("recentre") and np.isfinite(v) else None
    return Measure(replace(scan, fit=fit_floquet_ea_node(q.readout.Ig, q.readout.Ie)),
                   propose=lambda r: {key: float(r["value"])}, recentre=recentre)


def stark_node(dev, a, b, which="fine", center=None, half_span=None, n=51, n_pulses=None, reset=True, reps=100,
               relax=100.0):
    """One entry of the phase matrix (old floquet.phase_<pass>.S<A><-S<B>): the advance phase over +- half_span deg
    around the stored M1-S<A>:floquet.phase_from.M1-S<B> in n points, the pass's pulse counts (n_pulses: others).
    Writes that entry. reset=False (simulator only): no active reset before the shot."""
    p = dict(STARK_PASS[which])
    if n_pulses is not None:
        p["n_pulses"] = tuple(int(x) for x in n_pulses)
    half = p["half_span"] if half_span is None else float(half_span)
    ra, rb = row(a), row(b)
    cur = dev.get(ra, f"floquet.phase_from.{rb}")
    cur = float(cur) if cur is not None else 0.0
    c = cur if center is None else float(center)
    scan = S.stark_amplification(dev, a, b, Sweep(c - half, c + half, int(n)), n_pulses=p["n_pulses"],
                                 reset=bool(reset), reps=reps, relax=relax)
    q = dev.q

    def recentre(r):
        v = r.get("phase_from", np.nan)
        return {"center": float(v)} if r.get("recentre") and np.isfinite(v) else None
    return Measure(replace(scan, fit=fit_stark_node(q.readout.Ig, q.readout.Ie, which)),
                   check=lambda r: first(Verdict.of(r)),
                   propose=lambda r: {f"{ra}:floquet.phase_from.{rb}": float(r["phase_from"])}, recentre=recentre)


# ---- the graph ------------------------------------------------------------------------------------------------------
FL_EA = (("fl_ea_freq_coarse", "frequency", 0.1, 50, 7), ("fl_ea_gain_coarse", "gain", 0.25, 60, 8),
         ("fl_ea_freq_fine", "frequency", 0.05, 50, 7), ("fl_ea_gain_fine", "gain", 0.15, 60, 8))


def mode_nodes(stor) -> list:
    r_ = row(stor)
    shift = [f"{r_}:swap.{x}" for x in ("line_freq", "line_gain", "freq", "gain")]
    fl_w = [f"{r_}:floquet.freq", f"{r_}:floquet.gain"]

    def mk(name, fn, reads, writes, span=None, reps="reps", group="", skippable=False, **params):
        return node(reads=_u(reads), writes=list(writes), name=f"{r_}.{name}", span=span, reps=reps, group=group,
                    skippable=skippable)(fn).with_(stor=int(stor), **params)
    nodes = [
        mk("fl_seed", fl_seed, shift + [f"{r_}:swap.pi"] + [f"{r_}:floquet.{x}" for x in
                                                             ("pi_frac", "length", "ramp_sigma")], fl_w, reps=None),
        mk("fl_locate", locate_node, reset_keys(stor) + M1_PHOTON + fl_keys(stor) + shift, fl_w, span="half"),
    ]
    for name, par, width, n, n_max in FL_EA:
        nodes.append(mk(name, fl_ea_node, reset_keys(stor) + M1_PHOTON + fl_keys(stor),
                        [f"{r_}:floquet.freq" if par == "frequency" else f"{r_}:floquet.gain"], span="width",
                        group=f"floquet.{r_}", skippable=True, parameter=par, width=width, n=n, n_max=n_max))
    return nodes


def phase_nodes(stors, which) -> list:
    out = []
    for a in stors:
        for b in stors:
            if a == b:
                continue
            key = f"{row(a)}:floquet.phase_from.{row(b)}"
            name = f"phase_{which}.S{a}<-S{b}"
            reads = _u(reset_keys(a, b), M1_PHOTON, fl_keys(a), fl_keys(b, skip=("pi_frac",)), [key])
            out.append(node(reads=reads, writes=[key], name=name, span="half_span", group=name, skippable=True)(
                stark_node).with_(a=int(a), b=int(b), which=which))
    return out


def floquet_nodes(stors=STORS, passes=("coarse", "fine")) -> list:
    return [n for k in stors for n in mode_nodes(k)] + [n for w in passes for n in phase_nodes(stors, w)]


def phases(stors=STORS) -> dict:
    return {"floquet": floquet_nodes(stors)}
