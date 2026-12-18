"""Fit-quality checks for the calibration steps: autocal's limits on the fit results of ``fitting/``.

The notebooks write every fitted value into the config without a check. These functions decide whether a fit is
good enough to apply. The fit is a result dict of the fitting contract (``fitting/contract.py``: ``fit_lorentzian``,
``fit_ramsey``, ``fit_amplitude_rabi``, ``fit_length_rabi``, ``fit_t1``, ``fit_error_amplification``, for M1
``fit_chevron``, ``fit_n1_map``, ``fit_parity_revival``, ``fit_vacuum_width``, and for the storage, Floquet and
acceptance phases ``fit_chevron`` (``STORAGE_FIT``), ``fit_swap_ea``, ``fit_readout_confusion``, ``fit_walk``); the
test is the check function of its theme (``check_line``, ``check_ramsey``, ``check_rabi``, ``check_t1``,
``check_error_amplification``, ``check_chevron``, ``check_n1_map``, ``check_vacuum_width``, ``check_swap_ea``,
``check_floquet_ea``, ``check_stark_phase``, ``check_swap_converged``, ``check_readout_confusion``, ``check_walk``)
with autocal's limits (the ``AUTOCAL`` constants next to them), the same tests the trust rules of the Experiments use
with their own limits. Each function here returns ``(ok, info)``: ``info`` is a
plain dict (JSON-safe) with the numbers the decision used (the keys autocal's run records always had), so the run
record shows why a step passed or failed. A fit that failed gives ok False with the fit's reason.

The checks are deliberately model-light: the fit value must lie inside the scanned window (not at an edge), the
fitted feature must stand out from the fit residuals (signal-to-noise), and for oscillations the fitted frequency
must be one the scan can resolve. The limits pass the clean scans of the notebooks and reject a fit to noise.
"""
import numpy as np

from fitting import chevron as _chev
from fitting import decay as _decay
from fitting import error_amplification as _ea
from fitting import parity as _parity
from fitting import rabi as _rabi
from fitting import ramsey as _ramsey
from fitting import spectroscopy as _spec
from fitting import storage as _stor
from fitting import walk as _walk
from fitting.error_amplification import (
    ea_baseline,  # noqa: F401 - part of this module's API
)

NAN = float('nan')


def _plain(d):
    return {k: (float(v) if isinstance(v, (np.floating, np.integer, int, float)) and not isinstance(v, bool) else v)
            for k, v in d.items()}


def verdict(fit, info, reason):
    """(ok, info) from a fit and the reason of its check ('' = pass); a failed fit gives its own reason."""
    if not fit.get('ok'):
        reason = fit.get('reason') or 'no fit'
    if reason:
        info['reason'] = reason
    return not reason, _plain(info)


def line(fit, x, y, **limits):
    """Spectroscopy peak or dip (``fit_lorentzian`` on x, y with drop_ends=False): ``spectroscopy.AUTOCAL`` limits
    (centre inside with a 5 % margin, snr >= 5, 0 < width <= 0.25 of the scan), overridden by ``limits``."""
    info = dict(x0=fit.get('f0', NAN), width=fit.get('width', NAN), snr=fit.get('snr', NAN), lo=fit.get('lo', NAN),
                hi=fit.get('hi', NAN))
    reason = _spec.check_line(fit, x, y, drop_ends=False, **{**_spec.AUTOCAL, **limits})['reason'] if fit.get('ok') else ''
    return verdict(fit, info, reason)


def ramsey(fit, **limits):
    """Ramsey fringe (``fit_ramsey``): ``ramsey.AUTOCAL`` limits (frequency within 0.25-1.75 x ramsey_freq, its fit
    error below 0.15 x ramsey_freq, snr >= 2.5, decay over more than two points; 10-19: a clean EF fringe decaying
    over the scan had start amplitude / residual 3.4)."""
    info = dict(freq=fit.get('freq', NAN), freq_err=fit.get('freq_err', NAN), ramsey_freq=fit.get('ramsey_freq', NAN),
                decay=fit.get('decay', NAN), snr=fit.get('snr', NAN))
    return verdict(fit, info, _ramsey.check_ramsey(fit, **{**_ramsey.AUTOCAL, **limits}) if fit.get('ok') else '')


def rabi(fit, **limits):
    """Amplitude or length Rabi (``fit_amplitude_rabi`` / ``fit_length_rabi``): the pi value inside the scan (3 %
    margin) and snr >= 4. The amplitude Rabi steps add ``rabi.AUTOCAL`` (pi/2 / pi in (0.3, 0.7), pi gain < 32000)."""
    pi = fit.get('pi_gain', fit.get('pi_length', NAN))
    hpi = fit.get('hpi_gain', fit.get('hpi_length', NAN))
    info = dict(pi=pi, hpi=hpi, snr=fit.get('snr', NAN), lo=fit.get('lo', NAN), hi=fit.get('hi', NAN))
    lim = {**dict(min_snr=4.0, margin=0.03, max_start_dev_deg=None), **limits}
    return verdict(fit, info, _rabi.check_rabi(fit, **lim) if fit.get('ok') else '')


def swap_rabi(fit, **limits):
    """Storage swap length Rabi (``fit_length_rabi``): ``rabi.SWAP_AUTOCAL`` limits (the pi length inside the scan,
    snr >= 4, the curve starts at the photon-in-M1 level, at least 6 scan points per period; 12-13, 0.40 mA M1-S6
    cc75h: a fast full-contrast oscillation, undersampled by the 0.05 us step and starting low, was fitted as pi
    0.123 us and written)."""
    pi = fit.get('pi_length', NAN)
    info = dict(pi=pi, hpi=fit.get('hpi_length', NAN), snr=fit.get('snr', NAN), lo=fit.get('lo', NAN),
                hi=fit.get('hi', NAN))
    if fit.get('ok'):
        info.update(period=2 * float(pi), pts_per_period=fit.get('pts_per_period', NAN),
                    start_high=bool(fit.get('start_high')))
    return verdict(fit, info, _rabi.check_rabi(fit, **{**_rabi.SWAP_AUTOCAL, **limits}) if fit.get('ok') else '')


def decay(fit, **limits):
    """T1 (``fit_t1``): the decay time resolved by the scan (0.05 to 3 scans) and snr >= 4; no error limit."""
    info = dict(T=fit.get('T1', NAN), snr=fit.get('snr', NAN), span=fit.get('span', NAN))
    return verdict(fit, info, _decay.check_t1(fit, **{**dict(max_rel_err=None), **limits}) if fit.get('ok') else '')


def gaussian(fit, **limits):
    """Error-amplification product peak (``fit_error_amplification``): centre inside with a 10 % margin, height >=
    0.3, snr >= 4, R^2 >= min_r2 (0.9; 10-19: clean ladder scans 0.98-1.00, an e0-f0 scan at a wrong gain 0.71, a
    three-point gain peak on a noisy baseline 0.79), sigma 1-60 % of the scan. info['edge_only']: a clean peak only
    too close to the edge, so the step may move the window."""
    info = dict(x0=fit.get('center', NAN), amp=fit.get('height', NAN), sigma=fit.get('sigma', NAN),
                snr=fit.get('snr', NAN), r2=fit.get('r2', NAN), lo=fit.get('lo', NAN), hi=fit.get('hi', NAN))
    reason, edge_only = _ea.check_error_amplification(fit, **limits) if fit.get('ok') else ('', False)
    if reason:
        info['edge_only'] = edge_only
    return verdict(fit, info, reason)


def chevron(fit, **limits):
    """Sideband chevron (``fit_chevron``): ``chevron.AUTOCAL_LADDER`` limits (at least 3 rows oscillate, f0 inside
    with half a step free, the rates follow the generalised Rabi form), overridden by ``limits``."""
    info = dict(f0=fit.get('f0', NAN), f0_err=fit.get('f0_err', NAN), rabi=fit.get('rabi', NAN),
                pi=fit.get('pi_length', NAN), rows_fitted=fit.get('rows_fitted', 0), rows_used=fit.get('rows_used', 0),
                rate_rms_rel=fit.get('rate_rms_rel', NAN), best_contrast=fit.get('best_contrast_freq', NAN),
                lo=fit.get('lo', NAN), hi=fit.get('hi', NAN))
    lim = {**_chev.AUTOCAL_LADDER, **limits}
    return verdict(fit, info, _chev.check_chevron(fit, **lim) if fit.get('ok') else '')


def storage_chevron(fit, **limits):
    """Storage swap chevron (``fit_chevron`` with ``chevron.STORAGE_FIT``): ``chevron.AUTOCAL_STORAGE`` limits (at
    least 5 rows oscillate, f0 half a step inside, the resonance row starts high, the rates follow the generalised
    Rabi form, rows on both sides of f0, a step of at most 1.5 rates). info['next_center']: the window centre for a
    repeat when only the window is wrong (``chevron.next_window_center``)."""
    ok, info = chevron(fit, **{**_chev.AUTOCAL_STORAGE, **limits})
    info.update(rows_below=fit.get('rows_below', 0), rows_above=fit.get('rows_above', 0),
                step_rabi=fit.get('step_rabi', NAN), start_high_at_f0=bool(fit.get('start_high_at_f0')),
                contrast_at_f0=fit.get('contrast_at_f0', NAN), contrast_max=fit.get('contrast_max', NAN))
    reason = info.get('reason')
    if not ok and fit.get('ok') and _code(reason) == 'edge':
        info['next_center'] = _chev.next_window_center(fit)
    return ok, _plain(info)


def swap_ea(fit, *, param, fine=False, baseline=False, step=NAN, **limits):
    """Storage swap error amplification (``fit_swap_ea``): ``storage.check_swap_ea`` with ``SWAP_EA_AUTOCAL``.
    -> (ok, info, value, recentre): the value to write (the product centre, or the fallback the rule chose), and
    whether the step moves its window and repeats."""
    v = _stor.check_swap_ea(fit, param=param, fine=fine, baseline=baseline, step=step,
                            **{**_stor.SWAP_EA_AUTOCAL, **limits})
    info = dict(x0=fit.get('center', NAN), amp=fit.get('height', NAN), sigma=fit.get('sigma', NAN),
                snr=fit.get('snr', NAN), r2=fit.get('r2', NAN), lo=fit.get('lo', NAN), hi=fit.get('hi', NAN),
                how=v['how'])
    if param == 'frequency':
        info.update(symmetry=fit.get('mirror_center', NAN), mirror_corr=fit.get('mirror_corr', NAN),
                    product_median=fit.get('product_median', NAN))
        if v['how'] == 'sharp product peak' or 'sharp product peak' in str(v['reason']) or 'resonance not inside' \
                in str(v['reason']):
            info['sharp_peak'] = dict(contrast=fit.get('sharp_contrast', NAN), x=fit.get('sharp_x', NAN))
    elif baseline:
        info['product_median'] = fit.get('product_median', NAN)
    if v['reason']:
        info['reason'] = v['reason']
        info['edge_only'] = v['edge_only']
    return not v['reason'], _plain(info), v['value'], v['recentre']


def floquet_ea(fit, x, prod, **limits):
    """Floquet pi/N error amplification (``fit_error_amplification``): ``storage.check_floquet_ea`` with
    ``FLOQUET_EA_AUTOCAL`` (the 11-07 rule plus a product peak). -> (ok, info, value, recentre)."""
    lim = {**_stor.FLOQUET_EA_AUTOCAL, **limits}
    v = _stor.check_floquet_ea(fit, x, prod, **lim)
    _, info = gaussian(fit, min_r2=lim['min_r2'])
    x = np.asarray(x, float)
    info.pop('reason', None); info.pop('edge_only', None)
    info.update(fit=fit.get('center', NAN), fit_err=fit.get('center_err', NAN), lo=float(x.min()), hi=float(x.max()))
    if v['reason']:
        info['reason'] = v['reason']
    return not v['reason'], _plain(info), v['value'], v['recentre']


def stark_phase(fit, x, which='fine', **limits):
    """Phase-matrix peak (``fit_error_amplification``, periodic): ``storage.check_stark_phase`` with
    ``STARK_AUTOCAL[which]``. -> (ok, info, recentre)."""
    lim = {**_stor.STARK_AUTOCAL[which], **limits}
    reason = _stor.check_stark_phase(fit, x, **lim)
    recentre = bool(reason) and _stor.stark_recentre(fit, x, **lim)
    _, info = gaussian(fit, min_r2=lim['min_r2'])
    x = np.asarray(x, float)
    info.pop('reason', None); info.pop('edge_only', None)
    info.update(fit=fit.get('center', NAN), fit_err=fit.get('center_err', NAN), lo=float(x.min()), hi=float(x.max()),
                max_err=lim['max_err'])
    if reason:
        info['reason'] = reason
    return not reason, _plain(info), recentre


def swap_converged(gains, freqs, **limits):
    """Convergence of the storage swap (``storage.check_swap_converged``, ``CONVERGED_AUTOCAL``: gain 1 %, frequency
    1.5 kHz between the last accepted steps). gains, freqs: [(old, new), ...]."""
    lim = {**_stor.CONVERGED_AUTOCAL, **limits}
    reason = _stor.check_swap_converged(gains, freqs, **lim)
    info = {}
    if gains and freqs:
        info = dict(gain_change_rel=abs(gains[-1][1] - gains[-1][0]) / gains[-1][0],
                    freq_change_MHz=abs(freqs[-1][1] - freqs[-1][0]), gains=gains, freqs=freqs)
    if reason:
        info['reason'] = reason
    return not reason, info


def readout_confusion(fit, ro_stors=(), **limits):
    """Sequential readout calibration (``fit_readout_confusion``): ``walk.CONFUSION_AUTOCAL`` (every diagonal element
    >= 0.5, every condition number < 5). info keeps the per-step lists of the run records."""
    d, c = fit.get('_diagonals'), fit.get('_conditions')
    info = dict(ro_stors=list(ro_stors))
    if d is not None:
        info.update(min_diagonal=[float(v) for v in np.min(d, axis=1)], condition=[float(v) for v in c],
                    diagonals=np.round(d, 3).tolist(),
                    **{f'fidelity_n{k}': fit.get(f'fidelity_n{k}', NAN) for k in range(4)})
    reason = _walk.check_readout_confusion(fit, **{**_walk.CONFUSION_AUTOCAL, **limits}) if fit.get('ok') else ''
    return verdict(fit, info, reason)


def walk(fit, **limits):
    """Acceptance walk (``fit_walk``): ``walk.WALK_AUTOCAL`` (the photons leave M1, M1 follows the model, the storages
    move together)."""
    keys = ('window_us', 'window_points', 'm1_min', 'model_m1_min', 'm1_rms', 'spread', 'stor_mean_rms', 'total_mean',
            'fidelity')
    info = {k: fit.get(k, NAN) for k in keys}
    return verdict(fit, info, _walk.check_walk(fit, **{**_walk.WALK_AUTOCAL, **limits}) if fit.get('ok') else '')


def _code(reason):
    return getattr(reason, 'code', '')


def n1_map(fit, old, max_jump=0.3, **limits):
    """N = 1 map of a sideband (``fit_n1_map``): ``error_amplification.N1_AUTOCAL`` limits (at least 3 rows with a
    peak, spread < 50 kHz), then the optimum within max_jump (MHz) of the old (error-amplification) value."""
    c = fit.get('center', NAN)
    cs = fit.get('_centres')
    info = dict(centres=[float(v) for v in np.asarray(cs if cs is not None else [], float) if np.isfinite(v)],
                median=c, spread=fit.get('spread', NAN), old=float(old), change=c - float(old))
    reason = _ea.check_n1_map(fit, **{**_ea.N1_AUTOCAL, **limits}) if fit.get('ok') else ''
    if fit.get('ok') and not reason and not abs(c - float(old)) < max_jump:
        reason = f'N = 1 optimum {1e3 * (c - float(old)):+.0f} kHz from the error amplification'
    return verdict(fit, info, reason)


def vacuum_width(fit, **limits):
    """Vacuum parity width (``fit_vacuum_width``): ``parity.VACUUM_AUTOCAL`` limits (gain_to_alpha error < 1.5 %,
    contrast in (0.85, 1.05), |offset of the free fit| < 0.05)."""
    g = fit.get('gain_to_alpha', NAN)
    info = dict(gain_to_alpha=g, rel_err=fit.get('gain_to_alpha_err', NAN) / g if g else NAN,
                alpha_scale=fit.get('contrast', NAN), rms=fit.get('rms', NAN),
                offset_free_fit=fit.get('offset_free', NAN), g2a_offset_free=fit.get('gain_to_alpha_offset_free', NAN))
    return verdict(fit, info, _parity.check_vacuum_width(fit, **{**_parity.VACUUM_AUTOCAL, **limits})
                   if fit.get('ok') else '')


def jump(new, old, max_abs=None, max_rel=None):
    """The change from the old value is within the limit (a large jump means a wrong line or a wrong fit)."""
    d = float(new) - float(old)
    ok = (max_abs is None or abs(d) <= max_abs) and (max_rel is None or old == 0 or abs(d / float(old)) <= max_rel)
    info = dict(old=float(old), new=float(new), change=d)
    if not ok:
        info['reason'] = f'change {d:+.6g} larger than the limit ({max_abs if max_abs is not None else str(max_rel * 100) + " %"})'
    return bool(ok), info


def both(*checks):
    """Combine (ok, info) pairs: ok if all are; infos merged, first failure reason kept."""
    ok, info = True, {}
    for c_ok, c_info in checks:
        reason = c_info.get('reason')
        info.update({k: v for k, v in c_info.items() if k != 'reason'})
        if not c_ok and ok:
            ok, info['reason'] = False, reason
    return ok, info
