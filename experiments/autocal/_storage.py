"""M1 - storage sideband (default S4, the transduction environment mode).

1. spectroscopy of the M1-Sx sideband (single_qubit_autocalibrate_v2 cell 110 settings), to find the line again. It
   drives weakly (gain 1000); the swap drive shifts the line (12-10 M1-S4: +0.37 MHz at gain 9073). So the spectroscopy
   keeps the stored swap frequency when the weak line is within SPEC_KEEP of it, and moves it to the weak line only
   when it is further away (a cold start, e.g. after a cooldown). 12-10: the weak-line value went into the swap
   frequency and the 0.3 MHz coarse scan missed the swap resonance;
2. a wide error amplification scan (WIDE_SPAN, 10 kHz steps) that finds the sharp swap resonance (12-10 JOB-00627:
   sharp peak at 868.66 MHz next to the broad no-swap plateau at 867.7-868.1), then
3. the full-swap calibration at the fixed pi length of the dataset, by error amplification (the transduction
   procedure of 2026-10, ic_debug/losssplit calibrate_swap_conv, seb's settings: 11 pulses, n_step 2, 75 points,
   50 reps): frequency coarse (0.3 MHz) -> gain (+/-15 %) -> frequency fine (0.1 MHz) -> gain fine (+/-5 %) ->
   frequency fine, then a convergence check (gain < 0.5 %, frequency < 1.5 kHz between the two fine rounds).

Frequency guard (10-07): the ~3 kHz product peak can fall between points at a coarse step and the product fit can
then give a false centre. The mirror-symmetry centre of the pattern (the chevron is symmetric about the resonance) is
computed too; the coarse scan uses it when the product fit disagrees, the fine scans require both to agree.
The notebook's sideband chevron (cells 123-125) is not used for S4: it changes the pi length, and the transduction
swap keeps the pi length fixed and calibrates gain and frequency.
"""
import numpy as np

from fitting import fitting as fitter
from fitting.fit_display_classes import LengthRabiFitting
from experiments.autocal import _checks as chk
from experiments.autocal._core import Outcome, Phase, Step, default_pre
from experiments.autocal._util import ds_item, ea_product, fit_line, plot_fit, prep_photon, pulses

AVOID_YOKO = False
MAN = 1

STOR_SPEC = dict(step=0.08, expts=250, reps=200, qubit=[0], flux_drive=[0, 1, 3000, 5], freq=None, gain=None, length=None,
                 prepulse=True, postpulse=True, active_reset=False, relax_delay=500, avoid_yoko=AVOID_YOKO)
SPEC_KEEP = 1.0                 # MHz, see the module docstring
WIDE_SPAN, WIDE_PTS = 1.2, 121
EA_STOR = dict(reps=50, rounds=1, qubits=[0], man_mode_no=MAN, stor_is_dump=False, active_reset=False, man_reset=True,
               storage_reset=True, relax_delay=2500, expts=75, n_start=0, n_step=2, n_pulses=11, avoid_yoko=AVOID_YOKO)


def stor_spec_pre(station, defaults, **kw):
    """Cell 110: sweep centred on the dataset frequency; M1 |1> before, the f0-g1 and e-f pi pulses after."""
    cfg = default_pre(station, defaults, **kw)
    name = f'M{MAN}-S{cfg.stor_mode_no}'; ds = station.ds_storage
    freq = ds.get_freq(name)
    cfg.freq = freq if cfg.freq is None else cfg.freq
    cfg.gain = ds.get_gain(name) if cfg.gain is None else cfg.gain
    cfg.length = ds.get_pi(name) if cfg.length is None else cfg.length
    bw = cfg.step * cfg.expts
    cfg.start = cfg.freq - bw / 2
    ch = 'low' if freq < 1800 else 'high'
    cfg.flux_drive = [ch, cfg.flux_drive[1], cfg.gain, cfg.length]
    prep = prep_photon(station, 1, MAN)
    cfg.pre_sweep_pulse = pulses(station, prep)
    cfg.post_sweep_pulse = pulses(station, prep[-1:-3:-1])
    return cfg


STOR_RABI = dict(start=0.02, step=0.05, expts=60, reps=300, rounds=1, qubits=[0], flux_drive=['low', 0, 0, 0], freq=None,
                 gain=None, prepulse=True, postpulse=True, active_reset=False, update_post_pulse_phase=[False, 0],
                 relax_delay=2500, avoid_yoko=AVOID_YOKO)


def stor_rabi_pre(station, defaults, **kw):
    """Swap length Rabi at the stored frequency and gain: M1 |1> before, the M1 photon mapped back to the qubit after
    (as the spectroscopy); the qubit is excited when the photon is still in M1, so the first minimum is the swap pi."""
    cfg = default_pre(station, defaults, **kw)
    name = f'M{MAN}-S{cfg.stor_mode_no}'; ds = station.ds_storage
    cfg.freq = ds.get_freq(name) if cfg.freq is None else cfg.freq
    cfg.gain = ds.get_gain(name) if cfg.gain is None else cfg.gain
    cfg.flux_drive = ['low' if cfg.freq < 1800 else 'high', cfg.freq, cfg.gain, cfg.start]
    prep = prep_photon(station, 1, MAN)
    cfg.pre_sweep_pulse = pulses(station, prep)
    cfg.post_sweep_pulse = pulses(station, prep[-1:-3:-1])
    return cfg


def _rabi_eval(row):
    """The swap pi length at the stored gain (12-12, 0.45 mA: the error-amplification gain scan of M1-S1 and M1-S7
    showed no pi peak, and an even number of pulses also returns the state when the swap does nothing). Applies pi and
    h_pi = pi / 2 of the dataset row; the gain stays."""
    def _eval(station, expt, kw):
        d = expt.data
        an = LengthRabiFitting(d, config=expt.cfg); an.analyze(fitparams=[None, None, 0, None, None, None])
        p = an.results.get('fit_avgi')
        t = float(an._calculate_pi_lengths(list(p))[0]) if p is not None else float('nan')
        ok, info = chk.rabi(d['xpts'], d['avgi'], p, t)
        info['gain'] = int(station.ds_storage.get_gain(row))
        pp = list(p) + ([d['xpts'][0]] if p is not None and len(p) == 5 else []) if p is not None else None
        return Outcome(ok=ok, info=info,
                       changes=[ds_item(station, row, 'pi', t), ds_item(station, row, 'h_pi', t / 2)] if ok else [],
                       plot=plot_fit(d['xpts'], d['avgi'], fitter.decaysin, pp, vline=t, xlabel=f'{row} swap length (us)'))
    return _eval


def rabi_phases(mode=4):
    """Phase `storage_rabi`: one swap length Rabi per mode, on request only (ladder=storage_rabi)."""
    modes = [mode] if isinstance(mode, int) else list(mode)
    return [Phase('storage_rabi', [
        Step(f'storage_rabi.M{MAN}-S{m}.len_rabi', 'SidebandGeneralExperiment', STOR_RABI,
             lambda s, m=m: dict(stor_mode_no=m), _rabi_eval(f'M{MAN}-S{m}'), preprocessor=stor_rabi_pre,
             source='12-12 bring-up at 0.45 mA (no pi peak in the EA gain scan)') for m in modes], snapshot_storage=True)]


def sym_center(x, y, min_half=0.25):
    """Mirror-symmetry centre over all rows: the x0 minimising the mean squared difference of y(x0 + d) and y(x0 - d),
    at least min_half of the span on each side."""
    y = (y - y.mean()) / y.std(); n = len(x); best = (np.inf, 0)
    for i in range(int(min_half * n), int((1 - min_half) * n)):
        m = min(i, n - 1 - i); r = np.mean((y[:, i - m:i][:, ::-1] - y[:, i + 1:i + 1 + m]) ** 2)
        if r < best[0]:
            best = (r, i)
    return float(x[best[1]])


def sharp_peak(y, lo=3, hi=9):
    """(local contrast, index) of the sharpest product peak: its value minus the mean of the points lo..hi steps away on
    both sides. 10-19 M1-S4: the resonance (a narrow peak between dark bands) had contrast ~0.85; spikes on the
    off-resonant plateau (even N with no swap look like success) ~0.3, although one of them was the global maximum.
    Both sides must have their full lo..hi neighbours (12-10 M1-S6: with one side only, the edge of the no-swap plateau
    at the scan end counted as a peak, contrast 0.53, 0.58 MHz below the swap resonance)."""
    y = np.asarray(y, float); best = (-np.inf, None)
    for i in range(hi, len(y) - hi):
        nb = np.r_[y[i - hi:i - lo + 1], y[i + lo:i + hi + 1]]
        if len(nb) == 2 * (hi - lo + 1):
            c = float(y[i] - nb.mean())
            if c > best[0]:
                best = (c, i)
    return best


def _spec_eval(row):
    def _eval(station, expt, kw):
        d = expt.data
        x, y = np.asarray(d['xpts'], float), np.asarray(d['avgi'], float); p = fit_line(x, y)
        # the sideband is |f_Sx - f_M1|: after a cooldown f_M1 alone moves it by MHz (10-19: M1 +4.3, M1-S4 -4.06 MHz)
        old = station.ds_storage.get_freq(row)
        ok, info = chk.both(chk.lorentzian(x, y, p), chk.jump(p[2], old, max_abs=6.0))
        info['weak_line'] = float(p[2]); info['swap_minus_weak'] = float(old - p[2])
        keep = abs(old - p[2]) < SPEC_KEEP
        info['rule'] = 'swap frequency kept (weak line within SPEC_KEEP)' if keep else 'swap frequency moved to the weak line'
        return Outcome(ok=ok, info=info, changes=[] if keep else [ds_item(station, row, 'freq', p[2])],
                       plot=plot_fit(x, y, fitter.lorfunc, p, vline=p[2], xlabel=f'{row} sideband frequency (MHz)'))
    return _eval


def _ea_kw(row, mode, param, span_of, n=None):
    def _kw(station):
        ds = station.ds_storage; n_ = n or EA_STOR['expts']
        span = span_of(station)
        if param == 'frequency':
            c = ds.get_freq(row); start, step = c - span / 2, span / (n_ - 1)
        else:
            c = ds.get_gain(row); start, step = int(c - span / 2), max(1, int(span / (n_ - 1)))
        kw = dict(stor_mode_no=mode, parameter_to_test=param, pulse_type=['storage', row, 'pi', 0], start=start, step=step, span=span)
        if n:
            kw['expts'] = n
        if param == 'gain':
            # each row plays 2N pulses of the same phase; with n_step 2 every row is a multiple of 4 and every swap angle
            # k pi/4 passes (10-19: after the cooldown the gain scan moved to 3 pi/4 at 4.225 us; chevron JOB-20261019-00165).
            # n_step 1: multiples of 2 pulses, only k pi/2 passes; the next one after pi/2 needs twice the gain.
            kw.update(n_start=0, n_step=1, n_pulses=6)
        return kw
    return _kw


def _ea_eval(row, param, hist, fine):
    """Product-peak fit; for the frequency also the symmetry centre (coarse: fallback, fine: must agree in 3 steps)."""
    def _eval(station, expt, kw):
        d = expt.data
        x, prod, p, keep = ea_product(expt, d, 'e')
        # R^2 floor 0.6 (ladder 0.9): the product of 7 rows at 50 reps has a noisy baseline (10-19: a clean fine peak,
        # symmetry centre 1.3 kHz from the fit, R^2 0.81); the frequency scans also need the symmetry centre to agree
        ok, info = chk.gaussian(x, prod, p, min_r2=0.6)
        val = float(p[2]); info['how'] = 'product'; recentre = bool(info.get('edge_only'))
        if param == 'frequency':
            xs = sym_center(x, np.asarray(d['avgi'], float)[:, keep]); info['symmetry'] = xs; step = float(kw['step'])
            agree = ok and abs(val - xs) <= 3 * step
            if not agree:
                if fine:
                    ok, info['reason'] = False, info.get('reason') or f'product fit {val:.5f} and symmetry centre {xs:.5f} disagree'
                elif abs(xs - (x[0] + x[-1]) / 2) <= 0.22 * (x[-1] - x[0]):
                    ok, val, info['how'] = True, xs, 'symmetry'
                    info.pop('reason', None)
                else:
                    c, i = sharp_peak(prod); info['sharp_peak'] = dict(contrast=c, x=float(x[i]) if i is not None else None)
                    if i is not None and c > 0.5:            # the plateau is off resonance: centre on the resonance, repeat
                        val, info['how'], recentre = float(x[i]), 'sharp product peak', True
                        info['reason'] = f'symmetry centre at the edge; sharp product peak at {val:.5f} (contrast {c:.2f})'
                    else:
                        info['reason'] = 'symmetry centre at the edge: resonance not inside the scan'
                    ok = False
        if param == 'gain' and not ok:
            # optimum outside the window (10-19: +15 % was not enough after the cooldown): the maximum sits at an end and
            # the inside has no peak -> centre on that end value and repeat once (the product is normalised to max 1, so
            # an end maximum alone proves nothing; an inside with no value near 1 does)
            i = int(np.argmax(prod)); inside = float(np.max(prod[2:-2]))
            if (i <= 1 or i >= len(prod) - 2) and inside < 0.7:   # 10-19: end 1.0, inside noise spikes <= 0.6
                val, recentre, info['how'] = float(x[i]), True, 'window end (optimum outside)'
                info['reason'] = f'maximum at the window end ({val:.0f}), nothing inside above {inside:.2f}: window moved'
        if ok:                                               # convergence: (old, new) of the accepted steps
            old = station.ds_storage.get_freq(row) if param == 'frequency' else station.ds_storage.get_gain(row)
            hist.setdefault(param, []).append((float(old), float(val)))
        new = val if param == 'frequency' else int(round(val))
        return Outcome(ok=ok, info=info, recentre=recentre and info.get('how') in ('product', 'sharp product peak', 'window end (optimum outside)'),
                       changes=[ds_item(station, row, 'freq' if param == 'frequency' else 'gain', new,
                                        cast=float if param == 'frequency' else int)],
                       plot=plot_fit(x, prod, fitter.gaussianfunc, p, vline=val, xlabel=f'{row} {param}', ylabel='product (normalised)'))
    return _eval


def _wide_eval(row):
    """Wide frequency scan: the sharpest product peak (contrast > 0.5, dark on both sides) is the swap resonance and
    moves the centre of the coarse scan. Without one the stored value stays (12-10 M1-S6: a weak resonance peak at
    the stored frequency, likely a gain error; the coarse and gain scans then find it)."""
    def _eval(station, expt, kw):
        d = expt.data
        expt.analyze(data=d, state_fin='e', periodic=False)
        x, prod = np.asarray(d['x_pts'], float), np.asarray(d['prod_avgi'], float)
        c, i = sharp_peak(prod); xs = sym_center(x, np.asarray(d['avgi'], float))
        info = dict(sharp_peak=dict(contrast=c, x=float(x[i]) if i is not None else None), symmetry=xs)
        if i is not None and c > 0.5:
            val, info['how'] = float(x[i]), 'sharp product peak'
            ch = [ds_item(station, row, 'freq', val)]
        else:
            val, info['how'], ch = station.ds_storage.get_freq(row), 'no clear peak: stored value kept', []
        return Outcome(ok=True, info=info, changes=ch,
                       plot=plot_fit(x, prod, None, None, vline=val, xlabel=f'{row} frequency', ylabel='product (normalised)'))
    return _eval


def _converged(row, hist, tol_gain=0.005, tol_freq=0.0015):
    def _eval(station, expt, kw):
        g, f = hist.get('gain', []), hist.get('frequency', [])
        if not g or not f:
            return Outcome(ok=False, info=dict(reason='no accepted gain or frequency step in this run'))
        # the last accepted step of each kind must hardly move the value (also when a run resumes inside the phase)
        dg, df = abs(g[-1][1] - g[-1][0]) / g[-1][0], abs(f[-1][1] - f[-1][0])
        ok = dg < tol_gain and df < tol_freq
        info = dict(gain_change_rel=dg, freq_change_MHz=df, gains=g, freqs=f)
        if not ok:
            info['reason'] = f'not converged: gain {100 * dg:.2f} % (tol {100 * tol_gain} %), freq {1e3 * df:.2f} kHz (tol {1e3 * tol_freq} kHz)'
        return Outcome(ok=ok, info=info)
    return _eval


def phases(mode=4):
    """One phase per mode: mode is an int or a list of ints (e.g. [4, 5, 6, 7])."""
    if not isinstance(mode, int):
        return [ph for m in mode for ph in phases(m)]
    row = f'M{MAN}-S{mode}'; hist = {}
    gspan = lambda frac: (lambda s: int(frac * s.ds_storage.get_gain(row)))
    fspan = lambda span: (lambda s: span)
    src = 'transduction swap calibration (losssplit calibrate_swap_conv)'
    return [Phase('storage', [
        Step(f'storage.{row}.spec', 'FluxSpectroscopyF0g1Experiment', STOR_SPEC,
             lambda s: dict(stor_mode_no=mode, gain=1000, length=5, step=0.08, expts=400, reps=250),
             _spec_eval(row), preprocessor=stor_spec_pre, source='single_qubit_autocalibrate_v2 cell 110'),
        Step(f'storage.{row}.ea_freq_wide', 'ErrorAmplificationExperiment', EA_STOR,
             _ea_kw(row, mode, 'frequency', fspan(WIDE_SPAN), n=WIDE_PTS), _wide_eval(row), source='autocal 12-10 (JOB-00627)'),
        Step(f'storage.{row}.ea_freq_coarse', 'ErrorAmplificationExperiment', EA_STOR, _ea_kw(row, mode, 'frequency', fspan(0.3)),
             _ea_eval(row, 'frequency', hist, fine=False), source=src),
        Step(f'storage.{row}.ea_gain', 'ErrorAmplificationExperiment', EA_STOR, _ea_kw(row, mode, 'gain', gspan(0.3)),
             _ea_eval(row, 'gain', hist, fine=False), source=src),
        Step(f'storage.{row}.ea_freq_fine', 'ErrorAmplificationExperiment', EA_STOR, _ea_kw(row, mode, 'frequency', fspan(0.1)),
             _ea_eval(row, 'frequency', hist, fine=True), source=src),
        Step(f'storage.{row}.ea_gain_fine', 'ErrorAmplificationExperiment', EA_STOR, _ea_kw(row, mode, 'gain', gspan(0.1)),
             _ea_eval(row, 'gain', hist, fine=False), source=src),
        Step(f'storage.{row}.ea_freq_fine2', 'ErrorAmplificationExperiment', EA_STOR, _ea_kw(row, mode, 'frequency', fspan(0.1)),
             _ea_eval(row, 'frequency', hist, fine=True), source=src),
        Step(f'storage.{row}.converged', None, {}, lambda s: {}, _converged(row, hist), source=src),
    ], snapshot_storage=True)]
