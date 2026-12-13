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

Why dphi: the wait t is not the whole time the field evolves at D_i (the pulses have a length), so a trace at
another drive frequency starts with another phase. In the M1 sets of 2026-12-12/13 the sign-check traces want
dphi ~ -0.4 rad per MHz of drive offset (~65 ns). Without dphi the K of the 0.45 mA set moves by 1.2 kHz (about 3
times its error) when one or the other sign-check trace is left out; with dphi the two agree within 0.2 kHz.

The bound |D| < |rf| / 2 fixes the sign of K: P0 does not change under (D - rf, K, phi0) -> -(D - rf, K, phi0),
and the bound excludes the mirror solution D' = 2 rf - D. A trace with the drive moved (a sign check) tests it.

Do not fit the rigid form exp(-b (1 + cos(2 pi f t + phi))) per trace and take the slope of f against |alpha|^2:
the n = 0 <-> 1 beat has no Kerr shift, and that slope is about half of K (``tests/test_cavity_kerr.py``).

Result: ``fit_kerr_ramsey`` returns a flat dict and never raises. Errors are 1 sigma, from the covariance times the
reduced chi^2 (so they come from the scatter of the residuals; the per-trace noise estimate only weights the traces).
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from theory.cavity_kerr import kerr_ramsey_p0, kerr_ramsey_p0_dephased

_NAN = float("nan")
_KEYS = ("kerr_khz", "kerr_khz_err", "alpha_scale", "alpha_scale_err", "detuning_khz", "detuning_khz_err",
         "tau_us", "tau_us_err", "decay_rate_per_us", "decay_rate_per_us_err", "phi0_rad", "phi0_rad_err",
         "f_mode_mhz", "drive_ref_mhz", "chi2_red", "snr", "corr_kerr_scale", "kerr_phase_err_rad")


def ramsey_trace_model(t, alpha2, detuning, kerr, phi0, decay_rate):
    """P_i(t) m(t) + (1 - m(t)) Pbar_i of one trace (dimensionless; the fit scales it by A_i and adds c_i).
    detuning = D_i - rf (MHz), kerr in MHz, decay_rate = 1/tau (1/us)."""
    t = np.asarray(t, float)
    m = np.exp(-decay_rate * t)
    return kerr_ramsey_p0(t, alpha2, detuning, kerr, phi0) * m + (1 - m) * kerr_ramsey_p0_dephased(alpha2)


def _fail(reason, n_traces=0, **extra):
    out = dict(ok=False, reason=reason, n_traces=int(n_traces), **{k: _NAN for k in _KEYS})
    out.update(extra)
    return out


def _noise(y):
    """White-noise sigma of a trace from its second differences (median absolute deviation; a smooth fringe adds
    little). Only the relative weights of the traces depend on it."""
    d2 = y[2:] - 2 * y[1:-1] + y[:-2]
    s = 1.4826 * np.median(np.abs(d2 - np.median(d2))) / np.sqrt(6)
    return float(s) if s > 0 else float(np.std(d2) / np.sqrt(6))


def _check(traces, rf, gain_to_alpha):
    """-> (list of (t, y, gain, fd), None) or (None, reason)."""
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
            t, y, g, fd = tr
            t, y = np.asarray(t, float).ravel(), np.asarray(y, float).ravel()
            g, fd = float(g), float(fd)
        except (TypeError, ValueError):
            return None, f"trace {i}: not (t_us, y, gain, drive_freq_MHz)"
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
        out.append((t, y, g, fd))
    if n < 2 or len({g for _, _, g, _ in out}) < 2:
        return None, f"{n} trace(s) at {len({g for _, _, g, _ in out})} gain(s): need at least two gains"
    return out, None


def fit_kerr_ramsey(traces, rf, gain_to_alpha, *, kerr_range_khz=(-150.0, 150.0), kerr_bounds_khz=(-300.0, 300.0),
                    alpha_scale_bounds=(0.2, 3.0), min_snr=3.0, max_chi2_red=5.0, max_kerr_phase_err_rad=1.0,
                    n_polish=4, max_delta_chi2=9.0, phase_per_drive=True, weights="noise"):
    """Global least-squares fit of K, the alpha scale s, D, phi0 and tau to all traces of one gain sweep.

    traces: list of (t_us, y, gain, drive_freq_MHz); rf: virtual Ramsey detuning (MHz); gain_to_alpha: |alpha| per
    DAC gain unit (the config value; the fit returns the correction s).
    Start values: D from the spectrum of all traces, then a grid over K (``kerr_range_khz``), s and phi0 ranked by
    the cost with c_i, A_i solved linearly; the ``n_polish`` lowest local minima of that cost over K are refined
    with all parameters free.
    phase_per_drive: a free phase offset per drive frequency other than fref (see the module doc). False gives the
    model of the scratch ``kerrfit.py`` (one phi0 for all traces).
    weights: "noise" (default) weights each trace by its noise from second differences; "std" by the standard
    deviation of its y, the convention of the scratch ``kerrfit.py``, kept to reproduce its numbers (its chi2_red
    is then not a goodness-of-fit test).

    Returns a dict: ok, kerr_khz, alpha_scale, detuning_khz (f_mode - f_drive at drive_ref_mhz), tau_us,
    decay_rate_per_us, phi0_rad, each with its ``_err``; f_mode_mhz, drive_ref_mhz, chi2_red, snr (median over
    the traces of the fitted fringe peak-to-peak over the rms residual), corr_kerr_scale, kerr_phase_err_rad,
    n_traces, reason (when not ok), and private keys: _per_trace (arrays: alpha2, detuning_mhz = D_i - rf,
    phi0_rad = phi0 + dphi_i, offset, contrast, noise, rms, snr), _curves (fitted y at the data points), _cov,
    _params ([s, K, D, phi0, 1/tau, dphi..., c_0, A_0, c_1, ...], MHz and us), _minima (K in kHz and chi2_red of
    each refined start), _rf_mhz.

    ok needs: finite errors of K, s and D; chi2_red <= max_chi2_red (the per-trace noise comes from second
    differences, so chi2_red ~ 1 when the model fits); snr >= min_snr; K and s inside their bounds; and K resolved:
    the Kerr phase that one standard error of K gives over the window, 2 pi K_err t_max max(1, max |alpha|^2), at
    most ``max_kerr_phase_err_rad``. That last test does not ask K to differ from 0 (a small K, well measured, is
    ok); it fails when the photon numbers or the window are too small to see K, and it keeps the error bar in the
    range where the fit is linear in K. Last, no other refined minimum more than 3 K_err away may fit within
    delta chi2 < ``max_delta_chi2`` (in units of the noise): otherwise K is ambiguous.
    """
    try:
        return _fit(traces, rf, gain_to_alpha, kerr_range_khz, kerr_bounds_khz, alpha_scale_bounds, min_snr,
                    max_chi2_red, max_kerr_phase_err_rad, n_polish, max_delta_chi2, phase_per_drive, weights)
    except Exception as e:      # noqa: BLE001 - an estimator reports, it does not raise
        n = len(traces) if hasattr(traces, "__len__") else 0
        return _fail(f"{type(e).__name__}: {e}", n)


def _fit(traces, rf, gain_to_alpha, kerr_range_khz, kerr_bounds_khz, alpha_scale_bounds, min_snr, max_chi2_red,
         max_kerr_phase_err_rad, n_polish, max_delta_chi2, phase_per_drive, weights):
    from scipy.optimize import least_squares

    data, why = _check(traces, rf, gain_to_alpha)
    if data is None:
        return _fail(why, len(traces) if hasattr(traces, "__len__") else 0)
    rf, g2a = float(rf), float(gain_to_alpha)
    N = len(data)
    fds = [fd for _, _, _, fd in data]
    counts = Counter(np.round(fds, 9))
    top = max(counts.values())
    fref = next(fd for fd in fds if counts[np.round(fd, 9)] == top)
    offs = np.array([fd - fref for fd in fds])          # D_i = D - offs_i
    g = np.array([gg for _, _, gg, _ in data])
    ts = [t for t, _, _, _ in data]
    ys = [y for _, y, _, _ in data]
    if weights not in ("noise", "std"):
        return _fail(f"weights = {weights!r}: use 'noise' or 'std'", N)
    sig = np.array([_noise(y) if weights == "noise" else float(np.std(y)) for y in ys])
    t_max = max(float(np.max(np.abs(t))) for t in ts)
    t_span = max(float(np.ptp(t)) for t in ts)
    d_lim = 0.5 * abs(rf)

    # ---- start for D: the summed power of all traces at their rigid fringe frequency |D_i - rf|
    d_grid = np.arange(-d_lim, d_lim + 1e-12, 0.05 / t_span)
    power = np.zeros_like(d_grid)
    for t, y, s_, o in zip(ts, ys, sig, offs):
        f = np.abs(d_grid - o - rf)
        z = np.exp(-2j * np.pi * np.multiply.outer(f, t)) @ ((y - y.mean()) / s_)
        power += np.abs(z) ** 2 / t.size
    D0 = float(d_grid[np.argmax(power)])

    # ---- grid over K, s, phi0 at D0 (no decay); c_i, A_i by linear least squares
    s_lo, s_hi = alpha_scale_bounds
    k_lo, k_hi = kerr_bounds_khz[0] / 1e3, kerr_bounds_khz[1] / 1e3
    n_eff = max(1.0, float(np.max((g * g2a) ** 2)))
    k_step = 0.4 / (2 * np.pi * t_max * n_eff)
    k_grid = np.arange(kerr_range_khz[0] / 1e3, kerr_range_khz[1] / 1e3 + 1e-12, k_step)
    s_grid = [s for s in (0.75, 1.0, 1.3) if s_lo <= s <= s_hi] or [float(np.sqrt(s_lo * s_hi))]
    ph_grid = np.arange(8) * np.pi / 4

    def grid_cost(s, K):
        tot = np.zeros(ph_grid.size)
        for t, y, gg, o, s_ in zip(ts, ys, g, offs, sig):
            M = kerr_ramsey_p0(t, (s * gg * g2a) ** 2, D0 - o - rf, K, ph_grid)        # t x phi0
            Mc = M - M.mean(0)
            yc = y - y.mean()
            cv = yc @ Mc
            tot += (yc @ yc - cv ** 2 / np.maximum(np.sum(Mc * Mc, 0), 1e-300)) / s_ ** 2
        return tot

    # profile over K (best s, phi0 at each K); its local minima, lowest first, are the starts
    prof = np.full(k_grid.size, np.inf)
    arg = [None] * k_grid.size
    for s in s_grid:
        for k, K in enumerate(k_grid):
            c = grid_cost(s, K)
            j = int(np.argmin(c))
            if c[j] < prof[k]:
                prof[k], arg[k] = float(c[j]), (s, float(K), float(ph_grid[j]))
    pad = np.r_[np.inf, prof, np.inf]
    minima = [k for k in range(k_grid.size) if pad[k + 1] <= pad[k] and pad[k + 1] <= pad[k + 2]]
    starts = [arg[k] for k in sorted(minima, key=lambda k: prof[k])[:n_polish]]

    # ---- refine with all parameters free
    # drive groups: 0 = fref; with phase_per_drive each other drive frequency gets its own phase offset
    levels = [fref] + sorted({fd for fd in fds if np.round(fd, 9) != np.round(fref, 9)})
    grp = np.array([next(j for j, f in enumerate(levels) if np.round(f, 9) == np.round(fd, 9)) for fd in fds])
    n_ph = len(levels) - 1 if phase_per_drive else 0
    j0 = 5 + n_ph                               # first per-trace parameter

    def unpack(x):
        return x[0], x[1], x[2], x[3], x[4]

    def phases(x):
        return np.r_[0.0, x[5:j0]] if phase_per_drive else np.zeros(len(levels))

    def curves(x):
        s, K, D, ph, gam = unpack(x)
        dph = phases(x)
        out = []
        for i, (t, gg, o) in enumerate(zip(ts, g, offs)):
            M = ramsey_trace_model(t, (s * gg * g2a) ** 2, D - o - rf, K, ph + dph[grp[i]], gam)
            out.append((M, x[j0 + 2 * i] + x[j0 + 1 + 2 * i] * M))
        return out

    def resid(x):
        return np.concatenate([(yy - y) / s_ for (_, yy), y, s_ in zip(curves(x), ys, sig)])

    lo = [s_lo, k_lo, -d_lim, -np.inf, 0.0] + [-np.inf] * (n_ph + 2 * N)
    hi = [s_hi, k_hi, d_lim, np.inf, 2.0] + [np.inf] * (n_ph + 2 * N)
    found = []
    for s, K, ph in starts:
        x0 = [s, K, D0, ph, 0.01] + [0.0] * n_ph
        for t, y, gg, o in zip(ts, ys, g, offs):
            M = ramsey_trace_model(t, (s * gg * g2a) ** 2, D0 - o - rf, K, ph, 0.01)
            A, c = np.polyfit(M, y, 1) if np.ptp(M) > 0 else (0.0, float(np.mean(y)))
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
    s, K, D, ph, gam = unpack(x)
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
    phase_err = float(2 * np.pi * eK * t_max * max(1.0, float(np.max(a2))))
    # another minimum at a different K that fits about as well: the data do not single out K
    rival = next((r for r in found[1:] if abs(r.x[1] - K) > 3 * eK
                  and 2 * (r.cost - best.cost) / chi2_red < max_delta_chi2), None)

    out = dict(
        ok=True, n_traces=N,
        kerr_khz=float(K * 1e3), kerr_khz_err=float(eK * 1e3),
        alpha_scale=float(s), alpha_scale_err=float(es),
        detuning_khz=float(D * 1e3), detuning_khz_err=float(eD * 1e3),
        decay_rate_per_us=float(gam), decay_rate_per_us_err=float(egam),
        tau_us=float(1 / gam) if gam > 1e-9 else float("inf"),
        tau_us_err=float(egam / gam ** 2) if gam > 1e-9 else float("inf"),
        phi0_rad=float(np.angle(np.exp(1j * ph))), phi0_rad_err=float(eph),
        f_mode_mhz=float(fref + D), drive_ref_mhz=float(fref),
        chi2_red=chi2_red, snr=snr, corr_kerr_scale=corr, kerr_phase_err_rad=phase_err,
        _per_trace=dict(alpha2=a2, detuning_mhz=D - offs - rf, phi0_rad=ph + phases(x)[grp], gain=g,
                        drive_mhz=np.array(fds),
                        offset=x[j0::2].copy(), contrast=x[j0 + 1::2].copy(), noise=sig, rms=np.array(rms_i),
                        snr=np.array(snr_i)),
        _curves=[yy for _, yy in fits], _cov=cov, _params=x.copy(), _rf_mhz=rf,
        _minima=[(float(r.x[1] * 1e3), float(2 * r.cost / dof)) for r in found],
    )
    edge = 1e-6
    why = None
    if not np.all(np.isfinite([es, eK, eD])):
        why = "errors of K, s or D are not finite (degenerate fit)"
    elif best.status == 0:
        why = "least squares stopped at its evaluation limit (not converged)"
    elif chi2_red > max_chi2_red:
        why = f"reduced chi2 {chi2_red:.3g} > {max_chi2_red}: the model does not describe the data"
    elif not snr >= min_snr:
        why = f"no clear fringe: median SNR {snr:.3g} < {min_snr}"
    elif min(K - k_lo, k_hi - K) < edge:
        why = f"K at the fit bound {kerr_bounds_khz} kHz"
    elif min(s - s_lo, s_hi - s) < edge:
        why = f"alpha scale at the fit bound {alpha_scale_bounds}"
    elif rival is not None:
        why = (f"K ambiguous: a second minimum at K = {rival.x[1] * 1e3:.3g} kHz fits within "
               f"delta chi2 = {2 * (rival.cost - best.cost) / chi2_red:.3g} (< {max_delta_chi2})")
    elif not phase_err <= max_kerr_phase_err_rad:
        why = (f"K not resolved: one standard error of K gives a Kerr phase of {phase_err:.3g} rad over the window "
               f"(> {max_kerr_phase_err_rad}); the photon numbers or the window are too small")
    if why:
        out.update(ok=False, reason=why)
    return out

