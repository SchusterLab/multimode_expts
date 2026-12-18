"""Kerr of a cavity mode from a displacement cavity Ramsey gain sweep: one global fit, exact Fock-basis model.

Data: one trace per displacement gain (``CavityDisplacementRamseyExperiment``), y_i(t) = the readout signal
(avgi) after displace, wait t, displace with phase 360 * rf * t, photon-selective pi, read.

Model (``theory.cavity_kerr``; MHz and us inside, kHz in the result):
  |alpha_i|^2 = (s * gain_i * gain_to_alpha)^2
  D_i         = D - (fd_i - fref)        fd_i: drive frequency of trace i, fref: the most common one
  P_i(t)      = kerr_ramsey_p0(t, |alpha_i|^2, D_i - rf, K, phi0 + dphi_i)
  y_i(t)      = c_i + A_i [P_i(t) m(t) + (1 - m(t)) Pbar_i],  m = exp(-t / tau),
  Pbar_i      = kerr_ramsey_p0_dephased(|alpha_i|^2), the value with all Fock phases random.
  H/h = D n + (K/2) n (n - 1) in the drive frame: K = f(1->2) - f(0->1) (sign of ``manipulate.kerr``),
  D = f_mode - f_drive at fref.
Free: s, K, D, phi0, 1/tau, c_i and A_i per trace, and (``phase_per_drive``, the default) one phase offset dphi per
drive frequency other than fref (dphi = 0 at fref). Only s * gain_to_alpha enters, so K, D and tau do not depend on
the gain_to_alpha that is given; s is the correction to it.

Qubit in e (optional): a trace may carry a fifth element, the qubit state during the sequence ('g', the default, or
'e': the qubit was put in e before the first displacement, as ``do_g_and_e`` / ``prep_e_first``). The e traces have
their own one-photon frequency and Kerr, H_e/h = D_e n + (K_e/2) n (n - 1), and their own phi0_e and 1/tau_e (the
qubit decays during the wait); s, the phase offsets per drive frequency and the c_i, A_i model are shared. The result
gives chi = D_e - D (the cavity frequency with the qubit in e minus in g; the sign of chi in the old
``CavityRamseyGainSweepFitting``, deleted 2026-12-13) and chi' = K_e - K, so
H_e/h = (D + chi) n + ((K + chi')/2) n (n - 1); the old fitter's chi2 is chi'/2. The bound on D_e is the side of the Ramsey frame: D_e - rf has the sign of -rf (fringe
frequency rf - D_e for rf > 0, below the Nyquist frequency of the wait-time step). Shared s assumes the displacement
pulse is short against 1/chi (a Gaussian of sigma 50 ns loses 0.4 % of |alpha| at chi = 0.3 MHz).

Why dphi: the wait t is not the whole time the field evolves at D_i (the pulses have a length), so a trace at
another drive frequency starts with another phase. In the M1 sets of 2026-12-12/13 the sign-check traces want
dphi ~ -0.4 rad per MHz of drive offset (~65 ns). Without dphi the K of the 0.45 mA set moves by 1.2 kHz (about 3
times its error) when one or the other sign-check trace is left out; with dphi the two agree within 0.2 kHz.

The bound |D| < |rf| / 2 fixes the sign of K: P0 does not change under (D - rf, K, phi0) -> -(D - rf, K, phi0),
and the bound excludes the mirror solution D' = 2 rf - D. A trace with the drive moved (a sign check) tests it.

Do not fit the rigid form exp(-b (1 + cos(2 pi f t + phi))) per trace and take the slope of f against |alpha|^2:
the n = 0 <-> 1 beat has no Kerr shift, and that slope is about half of K (``tests/test_cavity_kerr.py``).

Result: ``fit_kerr_ramsey`` returns a flat dict on the fitting contract (``fitting/contract.py``: ok, reason, rule,
named values with ``_err``, snr, chi2_red, n_points; keys ``KerrFit``) and never raises. Errors are 1 sigma, from the
covariance times the reduced chi^2 (so they come from the scatter of the residuals; the per-trace noise estimate only
weights the traces). ``check_kerr_ramsey`` judges the fit (chi2, snr, bounds, a rival minimum, K resolved) with the
limits ``TRUST``; ``assess_kerr_ramsey`` = fit + check, the call of the Experiments.

Helpers for the Experiment classes: ``gain_sweep_traces`` (rows of a gain sweep -> traces), ``result_scalars`` (the
h5-safe numbers of a result, for the data dict), ``summary_text`` and ``plot_kerr_ramsey`` (matplotlib only).
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from fitting import quality as Q
from fitting.contract import Estimate, checks, judge
from theory.cavity_kerr import kerr_ramsey_p0, kerr_ramsey_p0_dephased

_NAN = float("nan")
STATES = ("g", "e")
RULE = "Kerr Ramsey"
# the check of the global fit (the trust rule of the Kerr gain sweeps): see check_kerr_ramsey
TRUST = dict(min_snr=3.0, max_chi2_red=5.0, max_kerr_phase_err_rad=1.0, max_delta_chi2=9.0)


class KerrFit(Estimate, total=False):
    kerr_khz: float
    kerr_khz_err: float
    alpha_scale: float
    alpha_scale_err: float
    detuning_khz: float
    detuning_khz_err: float
    tau_us: float
    tau_us_err: float
    decay_rate_per_us: float
    decay_rate_per_us_err: float
    phi0_rad: float
    phi0_rad_err: float
    f_mode_mhz: float
    drive_ref_mhz: float
    corr_kerr_scale: float
    kerr_phase_err_rad: float
    kerr_e_khz: float
    kerr_e_khz_err: float
    detuning_e_khz: float
    detuning_e_khz_err: float
    tau_e_us: float
    tau_e_us_err: float
    phi0_e_rad: float
    phi0_e_rad_err: float
    chi_khz: float
    chi_khz_err: float
    chi_prime_khz: float
    chi_prime_khz_err: float
    kerr_e_phase_err_rad: float
    rival_kerr_khz: float
    rival_kerr_e_khz: float
    rival_delta_chi2: float
    kerr_at_bound: bool
    alpha_scale_at_bound: bool
    kerr_e_at_bound: bool
    detuning_e_at_bound: bool
    n_traces: int
    n_traces_e: int
_KEYS = ("kerr_khz", "kerr_khz_err", "alpha_scale", "alpha_scale_err", "detuning_khz", "detuning_khz_err",
         "tau_us", "tau_us_err", "decay_rate_per_us", "decay_rate_per_us_err", "phi0_rad", "phi0_rad_err",
         "f_mode_mhz", "drive_ref_mhz", "chi2_red", "snr", "corr_kerr_scale", "kerr_phase_err_rad",
         "kerr_e_khz", "kerr_e_khz_err", "detuning_e_khz", "detuning_e_khz_err", "tau_e_us", "tau_e_us_err",
         "phi0_e_rad", "phi0_e_rad_err", "chi_khz", "chi_khz_err", "chi_prime_khz", "chi_prime_khz_err",
         "kerr_e_phase_err_rad")


def ramsey_trace_model(t, alpha2, detuning, kerr, phi0, decay_rate):
    """P_i(t) m(t) + (1 - m(t)) Pbar_i of one trace (dimensionless; the fit scales it by A_i and adds c_i).
    detuning = D_i - rf (MHz), kerr in MHz, decay_rate = 1/tau (1/us)."""
    t = np.asarray(t, float)
    m = np.exp(-decay_rate * t)
    return kerr_ramsey_p0(t, alpha2, detuning, kerr, phi0) * m + (1 - m) * kerr_ramsey_p0_dephased(alpha2)


def _fail(reason, n_traces=0, **extra):
    out = dict(ok=False, reason=reason, rule=RULE, model="", n_points=0, n_traces=int(n_traces), n_traces_e=0,
               rival_kerr_khz=_NAN, rival_kerr_e_khz=_NAN, rival_delta_chi2=_NAN, kerr_at_bound=False,
               alpha_scale_at_bound=False, kerr_e_at_bound=False, detuning_e_at_bound=False,
               **{k: _NAN for k in _KEYS})
    out.update(extra)
    return out


def _noise(y):
    """White-noise sigma of a trace from its second differences (median absolute deviation; a smooth fringe adds
    little). Only the relative weights of the traces depend on it."""
    d2 = y[2:] - 2 * y[1:-1] + y[:-2]
    s = 1.4826 * np.median(np.abs(d2 - np.median(d2))) / np.sqrt(6)
    return float(s) if s > 0 else float(np.std(d2) / np.sqrt(6))


def _check(traces, rf, gain_to_alpha):
    """-> (list of (t, y, gain, fd, state), None) or (None, reason)."""
    try:
        n = len(traces)
    except TypeError:
        return None, "traces is not a list"
    if n == 0:
        return None, "no traces"
    try:
        rf, g2a = float(rf), float(gain_to_alpha)
    except (TypeError, ValueError):
        return None, "rf or gain_to_alpha is not a number"
    if not (np.isfinite(rf) and rf != 0):
        return None, f"rf = {rf}: need a finite, nonzero virtual detuning (MHz)"
    if not (np.isfinite(g2a) and g2a > 0):
        return None, f"gain_to_alpha = {g2a}: need a finite, positive value"
    out = []
    for i, tr in enumerate(traces):
        try:
            if len(tr) == 5:
                t, y, g, fd, st = tr
            else:
                (t, y, g, fd), st = tr, "g"
            t, y = np.asarray(t, float).ravel(), np.asarray(y, float).ravel()
            g, fd, st = float(g), float(fd), str(st)
        except (TypeError, ValueError):
            return None, f"trace {i}: not (t_us, y, gain, drive_freq_MHz[, qubit_state])"
        if st not in STATES:
            return None, f"trace {i}: qubit state {st!r}, need 'g' or 'e'"
        if t.size != y.size:
            return None, f"trace {i}: t has {t.size} points, y has {y.size}"
        if t.size < 10:
            return None, f"trace {i}: {t.size} points, need at least 10"
        if not (np.all(np.isfinite(t)) and np.all(np.isfinite(y))):
            return None, f"trace {i}: non-finite values in t or y"
        if not (np.isfinite(g) and g > 0 and np.isfinite(fd)):
            return None, f"trace {i}: gain {g} or drive frequency {fd} is not valid"
        if np.ptp(y) == 0:
            return None, f"trace {i}: y is constant"
        out.append((t, y, g, fd, st))
    for st in STATES:
        n_st = sum(x[4] == st for x in out)
        n_g = len({x[2] for x in out if x[4] == st})
        if (st == "g" or n_st) and (n_st < 2 or n_g < 2):
            return None, f"{n_st} {st} trace(s) at {n_g} gain(s): need at least two gains"
    return out, None


def fit_kerr_ramsey(traces, rf, gain_to_alpha, *, kerr_range_khz=(-150.0, 150.0), kerr_bounds_khz=(-300.0, 300.0),
                    alpha_scale_bounds=(0.2, 3.0), n_polish=4, phase_per_drive=True, weights="noise") -> KerrFit:
    """Global least-squares fit of K, the alpha scale s, D, phi0 and tau to all traces of one gain sweep.

    traces: list of (t_us, y, gain, drive_freq_MHz) or (t_us, y, gain, drive_freq_MHz, qubit_state) with qubit_state
    'g' (default) or 'e' (see the module doc; the e traces add K_e, D_e, phi0_e, tau_e and the result chi, chi');
    rf: virtual Ramsey detuning (MHz); gain_to_alpha: |alpha| per DAC gain unit (the config value; the fit returns
    the correction s).
    Start values: D from the spectrum of all g traces, then a grid over K (``kerr_range_khz``), s and phi0 ranked by
    the cost with c_i, A_i solved linearly; the ``n_polish`` lowest local minima of that cost over K are refined
    with all parameters free. With e traces: D_e from their spectrum and the two lowest minima over K_e of their own
    grid; each g start is refined with the best e start, and the best g start with the second e start.
    phase_per_drive: a free phase offset per drive frequency other than fref (see the module doc). False gives the
    model of the scratch ``kerrfit.py`` (one phi0 for all traces).
    weights: "noise" (default) weights each trace by its noise from second differences; "std" by the standard
    deviation of its y, the convention of the scratch ``kerrfit.py``, kept to reproduce its numbers (its chi2_red
    is then not a goodness-of-fit test).

    Returns a dict: ok, kerr_khz, alpha_scale, detuning_khz (f_mode - f_drive at drive_ref_mhz), tau_us,
    decay_rate_per_us, phi0_rad, each with its ``_err``; f_mode_mhz, drive_ref_mhz, chi2_red, snr (median over
    the traces of the fitted fringe peak-to-peak over the rms residual), corr_kerr_scale, kerr_phase_err_rad,
    n_traces, n_traces_e; with e traces kerr_e_khz, detuning_e_khz, tau_e_us, phi0_e_rad, chi_khz, chi_prime_khz
    (each with ``_err``) and kerr_e_phase_err_rad (NaN without e traces); reason (when not ok); and private keys:
    _per_trace (arrays: alpha2, detuning_mhz = D_i - rf (D_e for e traces), phi0_rad = phi0 + dphi_i (phi0_e + dphi_i),
    state, offset, contrast, noise, rms, snr), _curves (fitted y at the data points), _cov, _params ([s, K, D, phi0,
    1/tau, (K_e, D_e, phi0_e, 1/tau_e,) dphi..., c_0, A_0, c_1, ...], MHz and us), _minima (K in kHz and chi2_red of
    each refined start), _rf_mhz.

    Also (for ``check_kerr_ramsey``): kerr_at_bound, alpha_scale_at_bound, kerr_e_at_bound, detuning_e_at_bound
    (a value at its fit bound) and rival_kerr_khz, rival_kerr_e_khz, rival_delta_chi2 (the refined minimum that fits
    best among those more than 3 K_err (or 3 K_e_err) away from the best one, delta chi2 in units of the noise; NaN
    when there is none).

    ok (the fit): finite errors of K, s and D (and K_e, D_e), and least squares converged. The verdict on the fit is
    ``check_kerr_ramsey``; ``assess_kerr_ramsey`` is both.
    """
    try:
        return _fit(traces, rf, gain_to_alpha, kerr_range_khz, kerr_bounds_khz, alpha_scale_bounds, n_polish,
                    phase_per_drive, weights)
    except Exception as e:      # noqa: BLE001 - an estimator reports, it does not raise
        n = len(traces) if hasattr(traces, "__len__") else 0
        return _fail(f"{type(e).__name__}: {e}", n)


def check_kerr_ramsey(fit: dict, *, min_snr=3.0, max_chi2_red=5.0, max_kerr_phase_err_rad=1.0,
                      max_delta_chi2=9.0) -> str:
    """The check of a ``fit_kerr_ramsey`` result: '' or the reason of the first failed test.

    chi2_red <= ``max_chi2_red`` (the per-trace noise comes from second differences, so chi2_red ~ 1 when the model
    fits); snr >= ``min_snr``; K, s (and K_e, D_e) inside their bounds; no rival minimum (more than 3 K_err away)
    within delta chi2 < ``max_delta_chi2``: otherwise K is ambiguous; and K resolved: the Kerr phase that one standard
    error of K gives over the window, 2 pi K_err t_max max(1, max |alpha|^2), at most ``max_kerr_phase_err_rad`` (the
    same test for K_e on the e traces). That last test does not ask K to differ from 0 (a small K, well measured, is
    ok); it fails when the photon numbers or the window are too small to see K, and it keeps the error bar in the
    range where the fit is linear in K."""
    kb, sb, deb = fit.get("_kerr_bounds_khz"), fit.get("_alpha_scale_bounds"), fit.get("_de_bounds_mhz")
    has_e = fit.get("n_traces_e", 0) > 0
    rd = fit["rival_delta_chi2"]
    rival = (f"K ambiguous: a second minimum at K = {fit['rival_kerr_khz']:.3g} kHz"
             + (f", K_e = {fit['rival_kerr_e_khz']:.3g} kHz" if has_e else "")
             + f" fits within delta chi2 = {rd:.3g} (< {max_delta_chi2})")
    return checks([
        (fit["chi2_red"] <= max_chi2_red,
         f"reduced chi2 {fit['chi2_red']:.3g} > {max_chi2_red}: the model does not describe the data", Q.SHAPE),
        (fit["snr"] >= min_snr, f"no clear fringe: median SNR {fit['snr']:.3g} < {min_snr}", Q.NOISE),
        (not fit["kerr_at_bound"], f"K at the fit bound {kb} kHz", Q.LIMIT),
        (not fit["alpha_scale_at_bound"], f"alpha scale at the fit bound {sb}", Q.LIMIT),
        (not fit["kerr_e_at_bound"], f"K_e at the fit bound {kb} kHz", Q.LIMIT),
        (not fit["detuning_e_at_bound"],
         f"D_e at its bound {deb} MHz: the e fringe is at zero frequency or at the Nyquist frequency of the wait step",
         Q.LIMIT),
        (not rd < max_delta_chi2, rival, Q.SHAPE),
        (fit["kerr_phase_err_rad"] <= max_kerr_phase_err_rad,
         f"K not resolved: one standard error of K gives a Kerr phase of {fit['kerr_phase_err_rad']:.3g} rad over the "
         f"window (> {max_kerr_phase_err_rad}); the photon numbers or the window are too small", Q.UNRESOLVED),
        (not has_e or fit["kerr_e_phase_err_rad"] <= max_kerr_phase_err_rad,
         f"K_e not resolved: one standard error of K_e gives a Kerr phase of {fit['kerr_e_phase_err_rad']:.3g} rad "
         f"over the window (> {max_kerr_phase_err_rad})", Q.UNRESOLVED),
    ])


_FIT_KW = ("kerr_range_khz", "kerr_bounds_khz", "alpha_scale_bounds", "n_polish", "phase_per_drive", "weights")


def assess_kerr_ramsey(traces, rf, gain_to_alpha, **kw) -> KerrFit:
    """fit_kerr_ramsey and check_kerr_ramsey with ``TRUST``: the keyword arguments of either go to it."""
    r = fit_kerr_ramsey(traces, rf, gain_to_alpha, **{k: v for k, v in kw.items() if k in _FIT_KW})
    limits = {**TRUST, **{k: v for k, v in kw.items() if k not in _FIT_KW}}
    return judge(r, check_kerr_ramsey(r, **limits)) if r["ok"] else r


def _fit(traces, rf, gain_to_alpha, kerr_range_khz, kerr_bounds_khz, alpha_scale_bounds, n_polish, phase_per_drive,
         weights):
    from scipy.optimize import least_squares

    data, why = _check(traces, rf, gain_to_alpha)
    if data is None:
        return _fail(why, len(traces) if hasattr(traces, "__len__") else 0)
    rf, g2a = float(rf), float(gain_to_alpha)
    N = len(data)
    fds = [x[3] for x in data]
    counts = Counter(np.round(fds, 9))
    top = max(counts.values())
    fref = next(fd for fd in fds if counts[np.round(fd, 9)] == top)
    offs = np.array([fd - fref for fd in fds])          # D_i = D - offs_i
    g = np.array([x[2] for x in data])
    ts = [x[0] for x in data]
    ys = [x[1] for x in data]
    state = np.array([x[4] for x in data])
    is_e = state == "e"
    has_e = bool(is_e.any())
    ig, ie = np.flatnonzero(~is_e), np.flatnonzero(is_e)
    if weights not in ("noise", "std"):
        return _fail(f"weights = {weights!r}: use 'noise' or 'std'", N)
    sig = np.array([_noise(y) if weights == "noise" else float(np.std(y)) for y in ys])
    t_max = max(float(np.max(np.abs(t))) for t in ts)
    t_span = max(float(np.ptp(t)) for t in ts)
    d_lim = 0.5 * abs(rf)

    def power(dets, idx):
        """Summed power of the traces idx at their rigid fringe frequency |D_i - rf|, for each D in dets."""
        p = np.zeros_like(dets)
        for i in idx:
            f = np.abs(dets - offs[i] - rf)
            z = np.exp(-2j * np.pi * np.multiply.outer(f, ts[i])) @ ((ys[i] - ys[i].mean()) / sig[i])
            p += np.abs(z) ** 2 / ts[i].size
        return p

    # ---- start for D: the spectrum of the g traces
    d_grid = np.arange(-d_lim, d_lim + 1e-12, 0.05 / t_span)
    D0 = float(d_grid[np.argmax(power(d_grid, ig))])

    # ---- grid over K, s, phi0 at a fixed D (no decay); c_i, A_i by linear least squares
    s_lo, s_hi = alpha_scale_bounds
    k_lo, k_hi = kerr_bounds_khz[0] / 1e3, kerr_bounds_khz[1] / 1e3
    s_grid = [s for s in (0.75, 1.0, 1.3) if s_lo <= s <= s_hi] or [float(np.sqrt(s_lo * s_hi))]
    ph_grid = np.arange(8) * np.pi / 4

    def grid_cost(idx, D, s, K):
        tot = np.zeros(ph_grid.size)
        for i in idx:
            M = kerr_ramsey_p0(ts[i], (s * g[i] * g2a) ** 2, D - offs[i] - rf, K, ph_grid)        # t x phi0
            Mc = M - M.mean(0)
            yc = ys[i] - ys[i].mean()
            cv = yc @ Mc
            tot += (yc @ yc - cv ** 2 / np.maximum(np.sum(Mc * Mc, 0), 1e-300)) / sig[i] ** 2
        return tot

    def grid_starts(idx, D, n):
        """Profile over K (best s, phi0 at each K); its n lowest local minima as (s, K, phi0)."""
        n_eff = max(1.0, float(np.max((g[idx] * g2a) ** 2)))
        k_step = 0.4 / (2 * np.pi * t_max * n_eff)
        k_grid = np.arange(kerr_range_khz[0] / 1e3, kerr_range_khz[1] / 1e3 + 1e-12, k_step)
        prof = np.full(k_grid.size, np.inf)
        arg = [None] * k_grid.size
        for s in s_grid:
            for k, K in enumerate(k_grid):
                c = grid_cost(idx, D, s, K)
                j = int(np.argmin(c))
                if c[j] < prof[k]:
                    prof[k], arg[k] = float(c[j]), (s, float(K), float(ph_grid[j]))
        pad = np.r_[np.inf, prof, np.inf]
        minima = [k for k in range(k_grid.size) if pad[k + 1] <= pad[k] and pad[k + 1] <= pad[k + 2]]
        return [arg[k] for k in sorted(minima, key=lambda k: prof[k])[:n]]

    starts = grid_starts(ig, D0, n_polish)
    if has_e:
        # D_e on the side of the Ramsey frame: fringe frequency rf - D_e (rf > 0) between 0 and the Nyquist frequency
        steps = np.concatenate([np.diff(np.sort(t)) for t in ts])
        f_hi = 0.5 / float(np.min(steps[steps > 0]))
        sgn = 1.0 if rf > 0 else -1.0
        de_lo, de_hi = (rf - f_hi, rf) if rf > 0 else (rf, rf + f_hi)
        de_grid = rf - sgn * np.arange(0.05 / t_span, f_hi, 0.05 / t_span)
        DE0 = float(de_grid[np.argmax(power(de_grid, ie))])
        starts_e = grid_starts(ie, DE0, 2)
        combos = [(st, starts_e[0]) for st in starts] + [(starts[0], se) for se in starts_e[1:]]
    else:
        combos = [(st, None) for st in starts]

    # ---- refine with all parameters free
    # drive groups: 0 = fref; with phase_per_drive each other drive frequency gets its own phase offset
    levels = [fref] + sorted({fd for fd in fds if np.round(fd, 9) != np.round(fref, 9)})
    grp = np.array([next(j for j, f in enumerate(levels) if np.round(f, 9) == np.round(fd, 9)) for fd in fds])
    n_ph = len(levels) - 1 if phase_per_drive else 0
    n_core = 9 if has_e else 5                  # s, K, D, phi0, 1/tau (, K_e, D_e, phi0_e, 1/tau_e)
    j0 = n_core + n_ph                          # first per-trace parameter

    def phases(x):
        return np.r_[0.0, x[n_core:j0]] if phase_per_drive else np.zeros(len(levels))

    def state_params(x, i):
        """(K, D, phi0, 1/tau) of the qubit state of trace i."""
        return (x[5], x[6], x[7], x[8]) if is_e[i] else (x[1], x[2], x[3], x[4])

    def curves(x):
        s = x[0]
        dph = phases(x)
        out = []
        for i in range(N):
            K, D, ph, gam = state_params(x, i)
            M = ramsey_trace_model(ts[i], (s * g[i] * g2a) ** 2, D - offs[i] - rf, K, ph + dph[grp[i]], gam)
            out.append((M, x[j0 + 2 * i] + x[j0 + 1 + 2 * i] * M))
        return out

    def resid(x):
        return np.concatenate([(yy - y) / s_ for (_, yy), y, s_ in zip(curves(x), ys, sig)])

    lo = [s_lo, k_lo, -d_lim, -np.inf, 0.0] + ([k_lo, de_lo, -np.inf, 0.0] if has_e else [])
    hi = [s_hi, k_hi, d_lim, np.inf, 2.0] + ([k_hi, de_hi, np.inf, 2.0] if has_e else [])
    lo += [-np.inf] * (n_ph + 2 * N)
    hi += [np.inf] * (n_ph + 2 * N)
    found = []
    for (s, K, ph), se in combos:
        x0 = [s, K, D0, ph, 0.01] + ([se[1], DE0, se[2], 0.01] if se else []) + [0.0] * n_ph
        for i in range(N):
            Ki, Di, phi = (se[1], DE0, se[2]) if is_e[i] else (K, D0, ph)
            M = ramsey_trace_model(ts[i], (s * g[i] * g2a) ** 2, Di - offs[i] - rf, Ki, phi, 0.01)
            A, c = np.polyfit(M, ys[i], 1) if np.ptp(M) > 0 else (0.0, float(np.mean(ys[i])))
            x0 += [float(c), float(A)]
        try:
            r = least_squares(resid, x0, bounds=(lo, hi), x_scale="jac", max_nfev=300)
        except Exception:      # noqa: BLE001
            continue
        found.append(r)
    if not found:
        return _fail("least squares failed from every start", N)
    found.sort(key=lambda r: r.cost)
    best = found[0]

    x, J = best.x, best.jac
    n_pts = sum(t.size for t in ts)
    dof = n_pts - x.size
    if dof <= 0:
        return _fail(f"{n_pts} points for {x.size} parameters", N)
    chi2_red = float(2 * best.cost / dof)
    with np.errstate(all="ignore"):
        cov = np.linalg.pinv(J.T @ J) * chi2_red
        err = np.sqrt(np.diag(cov))
    s, K, D, ph, gam = x[:5]
    es, eK, eD, eph, egam = err[:5]
    fits = curves(x)
    a2 = (s * g * g2a) ** 2
    snr_i, rms_i = [], []
    for (M, yy), y in zip(fits, ys):
        rms = float(np.sqrt(np.mean((y - yy) ** 2)))
        rms_i.append(rms)
        snr_i.append(float(np.ptp(yy) / rms) if rms > 0 else float("inf"))
    snr = float(np.median(snr_i))
    corr = float(cov[0, 1] / (es * eK)) if es > 0 and eK > 0 else _NAN
    phase_err = float(2 * np.pi * eK * t_max * max(1.0, float(np.max(a2[ig]))))

    # another minimum at a different K (or K_e) that fits about as well: the data do not single out K
    def differs(r):
        return abs(r.x[1] - K) > 3 * eK or (has_e and abs(r.x[5] - x[5]) > 3 * err[5])

    rival = next((r for r in found[1:] if differs(r)), None)       # found is sorted by cost: the best of the others

    d_tr, ph_tr = np.full(N, D), np.full(N, ph)
    if has_e:
        d_tr[is_e], ph_tr[is_e] = x[6], x[7]
    out = dict(
        ok=True, reason="", rule=RULE, model="", n_points=int(n_pts), n_traces=N, n_traces_e=int(is_e.sum()),
        kerr_khz=float(K * 1e3), kerr_khz_err=float(eK * 1e3),
        alpha_scale=float(s), alpha_scale_err=float(es),
        detuning_khz=float(D * 1e3), detuning_khz_err=float(eD * 1e3),
        decay_rate_per_us=float(gam), decay_rate_per_us_err=float(egam),
        tau_us=float(1 / gam) if gam > 1e-9 else float("inf"),
        tau_us_err=float(egam / gam ** 2) if gam > 1e-9 else float("inf"),
        phi0_rad=float(np.angle(np.exp(1j * ph))), phi0_rad_err=float(eph),
        f_mode_mhz=float(fref + D), drive_ref_mhz=float(fref),
        chi2_red=chi2_red, snr=snr, corr_kerr_scale=corr, kerr_phase_err_rad=phase_err,
        **{k: _NAN for k in _KEYS[18:]},
        _per_trace=dict(alpha2=a2, detuning_mhz=d_tr - offs - rf, phi0_rad=ph_tr + phases(x)[grp], gain=g,
                        drive_mhz=np.array(fds), state=state,
                        offset=x[j0::2].copy(), contrast=x[j0 + 1::2].copy(), noise=sig, rms=np.array(rms_i),
                        snr=np.array(snr_i)),
        _curves=[yy for _, yy in fits], _cov=cov, _params=x.copy(), _rf_mhz=rf,
        _minima=[(float(r.x[1] * 1e3), float(2 * r.cost / dof)) for r in found],
        rival_kerr_khz=float(rival.x[1] * 1e3) if rival is not None else _NAN,
        rival_kerr_e_khz=float(rival.x[5] * 1e3) if rival is not None and has_e else _NAN,
        rival_delta_chi2=float(2 * (rival.cost - best.cost) / chi2_red) if rival is not None else _NAN,
        kerr_at_bound=False, alpha_scale_at_bound=False, kerr_e_at_bound=False, detuning_e_at_bound=False,
        _kerr_bounds_khz=tuple(kerr_bounds_khz), _alpha_scale_bounds=tuple(alpha_scale_bounds),
    )
    if has_e:
        Ke, De, phe, game = x[5:9]
        eKe, eDe, ephe, egame = err[5:9]
        with np.errstate(all="ignore"):
            e_chi = float(np.sqrt(cov[6, 6] + cov[2, 2] - 2 * cov[2, 6]))
            e_chip = float(np.sqrt(cov[5, 5] + cov[1, 1] - 2 * cov[1, 5]))
        phase_err_e = float(2 * np.pi * eKe * t_max * max(1.0, float(np.max(a2[ie]))))
        out.update(
            kerr_e_khz=float(Ke * 1e3), kerr_e_khz_err=float(eKe * 1e3),
            detuning_e_khz=float(De * 1e3), detuning_e_khz_err=float(eDe * 1e3),
            tau_e_us=float(1 / game) if game > 1e-9 else float("inf"),
            tau_e_us_err=float(egame / game ** 2) if game > 1e-9 else float("inf"),
            phi0_e_rad=float(np.angle(np.exp(1j * phe))), phi0_e_rad_err=float(ephe),
            chi_khz=float((De - D) * 1e3), chi_khz_err=e_chi * 1e3,
            chi_prime_khz=float((Ke - K) * 1e3), chi_prime_khz_err=e_chip * 1e3,
            kerr_e_phase_err_rad=phase_err_e,
        )
    edge = 1e-6
    out.update(kerr_at_bound=bool(min(K - k_lo, k_hi - K) < edge), alpha_scale_at_bound=bool(min(s - s_lo, s_hi - s) < edge))
    if has_e:
        out.update(kerr_e_at_bound=bool(min(Ke - k_lo, k_hi - Ke) < edge),
                   detuning_e_at_bound=bool(min(De - de_lo, de_hi - De) < edge),
                   _de_bounds_mhz=(float(de_lo), float(de_hi)))
    why = None
    if not np.all(np.isfinite([es, eK, eD])):
        why = "errors of K, s or D are not finite (degenerate fit)"
    elif has_e and not np.all(np.isfinite([eKe, eDe])):
        why = "errors of K_e or D_e are not finite (degenerate fit)"
    elif best.status == 0:
        why = "least squares stopped at its evaluation limit (not converged)"
    if why:
        out.update(ok=False, reason=why)
    return out


# ---- helpers for the Experiment classes ----------------------------------------------------------------------------
def gain_sweep_traces(t, ys, gains, drive_mhz, state="g"):
    """Rows of a gain sweep -> traces for ``fit_kerr_ramsey``.

    t: wait times (us), 1D (the same for every row) or 2D (one row per gain); ys: 2D, one row per gain; gains: one
    per row (DAC units); drive_mhz: the displacement frequency, a scalar or one per row; state: 'g' or 'e', the qubit
    state during the sequence. -> list of (t_us, y, gain, drive_mhz, state).
    """
    ys = np.atleast_2d(np.asarray(ys, float))
    gains = np.asarray(gains, float).ravel()
    if ys.shape[0] != gains.size:
        raise ValueError(f"{ys.shape[0]} rows of y for {gains.size} gains")
    t = np.broadcast_to(np.asarray(t, float), ys.shape)
    fd = np.broadcast_to(np.asarray(drive_mhz, float), gains.shape)
    return [(t[i], ys[i], float(gains[i]), float(fd[i]), state) for i in range(gains.size)]


def result_scalars(result):
    """The public numbers of a ``fit_kerr_ramsey`` result, h5-safe, for an Experiment's data dict: every key except
    the private ones (leading '_') and the text ones (reason, rule, model), with 'ok' stored as 'kerr_fit_ok'."""
    out = {}
    for k, v in result.items():
        if k.startswith("_") or isinstance(v, str):
            continue
        out["kerr_fit_ok" if k == "ok" else k] = v
    return out


def summary_text(result):
    """A few lines: K, alpha scale, D (and chi, chi' with e traces) with errors, chi2_red, ok or the reason."""
    def pm(key, fmt=".2f"):
        return f"{result.get(key, _NAN):{fmt}} +/- {result.get(key + '_err', _NAN):{fmt}}"

    lines = [f"K = {pm('kerr_khz')} kHz,  alpha scale = {pm('alpha_scale', '.4f')}",
             f"D = f_mode - f_drive = {pm('detuning_khz')} kHz  (f_mode {result.get('f_mode_mhz', _NAN):.4f} MHz)"]
    if result.get("n_traces_e", 0):
        lines.append(f"chi = D_e - D = {pm('chi_khz')} kHz,  chi' = K_e - K = {pm('chi_prime_khz')} kHz")
    lines.append(f"chi2_red = {result.get('chi2_red', _NAN):.3g},  SNR {result.get('snr', _NAN):.3g},  "
                 f"{result.get('n_traces', 0)} traces ({result.get('n_traces_e', 0)} with the qubit in e)")
    lines.append("ok" if result.get("ok") else f"NOT ok: {result.get('reason', '')}")
    return "\n".join(lines)


def plot_kerr_ramsey(traces, result, fig=None):
    """Data and fitted curves of ``fit_kerr_ramsey``: one panel per qubit state; each trace scaled by its fitted
    offset and contrast, (y - c_i) / A_i (the model value, in [0, 1]), shifted up by 1.2 per trace and labelled with
    its gain; ``summary_text`` as the title. Without fitted curves (a fit that failed early) each trace is scaled to
    [0, 1] by its min and max. matplotlib only. -> the figure."""
    import matplotlib.pyplot as plt

    states = [str(tr[4]) if len(tr) == 5 else "g" for tr in traces]
    panels = [s for s in STATES if s in states] or ["g"]
    if fig is None:
        fig = plt.figure(figsize=(6 * len(panels), 8))
    axes = fig.subplots(1, len(panels), squeeze=False)[0]
    curves, pt = result.get("_curves"), result.get("_per_trace")
    fitted = curves is not None and len(curves) == len(traces)
    for ax, st in zip(axes, panels):
        rows = [i for i, s in enumerate(states) if s == st]
        for k, i in enumerate(rows):
            t, y = np.asarray(traces[i][0], float), np.asarray(traces[i][1], float)
            c, A = (pt["offset"][i], pt["contrast"][i]) if fitted else (0.0, 0.0)
            if not (fitted and abs(A) > 0):
                c, A = float(np.min(y)), float(np.ptp(y)) or 1.0
            ax.plot(t, (y - c) / A + 1.2 * k, ".", ms=3, color=f"C{k % 10}")
            if fitted:
                ax.plot(t, (np.asarray(curves[i]) - c) / A + 1.2 * k, "-", lw=1, color="k")
            ax.annotate(f"{traces[i][2]:.0f}", (t[-1], 1.2 * k + 0.5), xytext=(3, 0), textcoords="offset points",
                        fontsize=7, va="center")
        ax.set_xlabel("wait (us)")
        ax.set_ylabel("(y - c) / A, shifted per trace (label: gain)")
        ax.set_title(f"qubit in {st}")
    fig.suptitle(summary_text(result), fontsize=9, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig
