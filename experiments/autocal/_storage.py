"""M1 - storage sideband (default S4, the transduction environment mode).

Graph since 2026-12-13 (guan's notebook procedure, after the 0.40 mA bring-up on labdev): spec -> coarse chevron ->
length Rabi -> error amplification (freq / gain / freq / gain / freq) -> convergence check.
- spectroscopy: a weak, long drive finds the line (it only places the chevron window);
- chevron: swap length x frequency at the stored (working) gain, CHEV_NPTS frequencies over CHEV_SPAN around the weak
  line. Each frequency row gives its oscillation rate; the rates follow sqrt(Omega^2 + (2 pi (f - f0))^2), whose
  minimum is the swap resonance f0 under the real drive (the drive shifts it from the weak line: 0.40 mA M1-S2 -0.36,
  M1-S4 +0.25 MHz). Applies freq f0 and pi = pi / Omega. Why: after a bias change the stored pi length belongs to
  another bias, and error amplification at a fixed wrong length moves the gain against a frequency that moves with
  the gain (0.40 mA: S1-S3 gain scans failed, S6 looped for 1 h 40 min, S1 and S4 reached half the swap depth);
- length Rabi at f0: the pi length at the stored gain (checks: starts at the M1 level, resolved by the scan step);
- error amplification from there, as below (3.), without the wide frequency scan (the chevron replaces it).
The previous graph (spec -> wide EA -> EA at a fixed pi length) is phases(mode, chevron=False).

Estimators and checks (docs/labdev/fitting-contract.md): the chevron is ``fitting.chevron.fit_chevron`` with
``STORAGE_FIT`` and ``AUTOCAL_STORAGE`` (an edge or an unbracketed rate minimum with a good rate fit moves the window
centre and repeats once, finding 4); the length Rabi ``fit_length_rabi`` with ``rabi.SWAP_AUTOCAL``; the error
amplification ``fitting.storage.fit_swap_ea`` / ``check_swap_ea`` (``SWAP_EA_AUTOCAL``; the mirror-centre fallback
needs a symmetric pattern, finding 17); convergence ``check_swap_converged``; the spectroscopy seed
``theory.storage_seeds.swap_seed_from_spec``. ``experiments/autocal/_checks.py`` adapts them to (ok, info).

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

from experiments.autocal import _checks as chk
from experiments.autocal._core import Change, Outcome, Phase, Step, default_pre
from experiments.autocal._util import (
    ds_item,
    ea_rows_panel,
    plot_fit,
    plot_image,
    prep_photon,
    pulses,
)
from fitting.chevron import STORAGE_FIT, fit_chevron
from fitting.rabi import fit_length_rabi
from fitting.spectroscopy import fit_lorentzian
from fitting.storage import fit_swap_ea, mirror_center, sharp_peak
from theory.storage_seeds import swap_seed_from_spec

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
        r = fit_length_rabi(d['xpts'], d['avgi'], start=dict(phase_deg=0))
        t = float(r['pi_length'])
        ok, info = chk.swap_rabi(r)
        info['gain'] = int(station.ds_storage.get_gain(row))
        return Outcome(ok=ok, info=info,
                       changes=[ds_item(station, row, 'pi', t), ds_item(station, row, 'h_pi', t / 2)] if ok else [],
                       plot=plot_fit(d['xpts'], d['avgi'], r, vline=t, xlabel=f'{row} swap length (us)'))
    return _eval


CHEV_SPAN, CHEV_NPTS = 1.2, 11            # MHz, frequency rows of the coarse chevron (guan 12-13: coarse is enough)
STOR_CHEV = dict(STOR_RABI, start=0.02, step=0.1, expts=50, reps=200)     # 50 lengths 0.02-4.92 us


def _chev_kw(row, mode, ctx):
    """Chevron window: CHEV_SPAN around the weak line of this run's spectroscopy (else the stored frequency)."""
    def _kw(station):
        c = ctx.get('weak', station.ds_storage.get_freq(row))
        return dict(stor_mode_no=mode, sweep_start=c - CHEV_SPAN / 2, sweep_stop=c + CHEV_SPAN / 2, sweep_npts=CHEV_NPTS,
                    batch=True)
    return _kw


def _chev_eval(row, ctx=None):
    """Coarse chevron at the stored gain (``fitting.chevron.fit_chevron`` with ``STORAGE_FIT``, checked with
    ``AUTOCAL_STORAGE``): applies freq f0 and pi = 1 / (2 rabi) (h_pi = pi / 2); the length Rabi next measures pi at f0
    with more points. A pass also moves the window centre to f0 (a repeat after a widened scan). When only the window
    is wrong (f0 near or past an edge, or the rate minimum not bracketed, with a good rate fit), the window centre
    moves to f0 and the step repeats once (finding 4 of docs/status/autocal.md)."""
    def _eval(station, expt, kw):
        d = expt.data
        f = np.asarray(d['freq_sweep'], float)
        t = np.asarray(d['xpts'], float); t = t[0] if t.ndim > 1 else t
        z = np.asarray(d['avgi'], float)
        r = fit_chevron(f, t, z, **STORAGE_FIT)
        ok, info = chk.storage_chevron(r)
        f0, pi = float(r['f0']), float(r['pi_length'])
        info['gain'] = int(station.ds_storage.get_gain(row))
        ch, recentre = [], False
        if ok:
            ch = [ds_item(station, row, 'freq', f0), ds_item(station, row, 'pi', pi), ds_item(station, row, 'h_pi', pi / 2)]
            if ctx is not None:
                ctx['weak'] = f0
        elif ctx is not None and np.isfinite(info.get('next_center', np.nan)):
            old, new = ctx.get('weak'), float(info['next_center'])
            recentre = True
            ch = [Change(label=f'{row} chevron window centre', old=old, new=new,
                         set=lambda: ctx.__setitem__('weak', new),
                         undo=(lambda: ctx.pop('weak', None)) if old is None else (lambda: ctx.__setitem__('weak', old)))]
        rows = r.get('_rows')

        def rates(ax):
            if rows is not None and np.any(rows['used']):
                u = rows['used']
                ax.plot(rows['freq'][u], rows['rate'][u], 'o', label='row rate (used)')
                ax.plot(rows['freq'][~u], rows['rate'][~u], 'x', color='0.6', label='row rate (not used)')
            if r['ok'] and np.isfinite(f0):
                ff = np.linspace(f.min(), f.max(), 300)
                ax.plot(ff, np.sqrt(r['rabi'] ** 2 + (ff - f0) ** 2), '-', label='sqrt(rabi^2 + (f - f0)^2)')
                ax.axvline(f0, color='#1baf7a', ls='--', label=f'f0 {f0:.4f}')
            ax.set_xlabel(f'{row} frequency (MHz)'); ax.set_ylabel('oscillation rate (MHz)'); ax.legend(fontsize=8)
        return Outcome(ok=ok, info=info, changes=ch, recentre=recentre,
                       plot=[plot_image(t, f, z, xlabel='swap length (us)', ylabel=f'{row} frequency (MHz)',
                                        hline=f0 if r['ok'] else None), rates])
    return _eval


def rabi_phases(mode=4):
    """Phase `storage_rabi`: one swap length Rabi per mode, on request only (ladder=storage_rabi)."""
    modes = [mode] if isinstance(mode, int) else list(mode)
    return [Phase('storage_rabi', [
        Step(f'storage_rabi.M{MAN}-S{m}.len_rabi', 'SidebandGeneralExperiment', STOR_RABI,
             lambda s, m=m: dict(stor_mode_no=m), _rabi_eval(f'M{MAN}-S{m}'), preprocessor=stor_rabi_pre,
             source='12-12 bring-up at 0.45 mA (no pi peak in the EA gain scan)') for m in modes], snapshot_storage=True)]


def _spec_eval(row, ctx=None):
    def _eval(station, expt, kw):
        d = expt.data
        x, y = np.asarray(d['xpts'], float), np.asarray(d['avgi'], float); r = fit_lorentzian(x, y, drop_ends=False)
        f0 = r['f0']
        # the sideband is |f_Sx - f_M1|: after a cooldown f_M1 alone moves it by MHz (10-19: M1 +4.3, M1-S4 -4.06 MHz)
        old = station.ds_storage.get_freq(row)
        ok, info = chk.both(chk.line(r, x, y), chk.jump(f0, old, max_abs=6.0))
        info['weak_line'] = float(f0); info['swap_minus_weak'] = float(old - f0)
        if ok and ctx is not None:
            ctx['weak'] = float(f0)                          # the chevron window centre (see the module docstring)
        new, info['rule'] = swap_seed_from_spec(f0, old, keep=SPEC_KEEP)
        keep = new == old
        return Outcome(ok=ok, info=info, changes=[] if keep else [ds_item(station, row, 'freq', f0)],
                       plot=plot_fit(x, y, r, vline=f0, xlabel=f'{row} sideband frequency (MHz)'))
    return _eval


def _ea_kw(row, mode, param, span_of, n=None, fine=False):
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
            if fine:
                # fine: up to 24 pulses (rows of 0, 4, ..., 24) for twice the resolution. With 12 pulses the gain peak
                # is about 7 % wide and fills the +/-5 % window (12-14 M1-S1 cga7h: 'width out of range', the two gain
                # scans 1.2 % apart). Inside +/-5 % of pi the k pi/2 ambiguity of multiples of 4 cannot occur.
                kw.update(n_step=2, n_pulses=12)
        return kw
    return _kw


def _ea_eval(row, param, hist, fine, baseline=False):
    """Product-peak fit and autocal's storage rule (``fitting.storage.fit_swap_ea`` / ``check_swap_ea``): for the
    frequency also the mirror centre (coarse: fallback with a symmetric pattern, fine: must agree in 3 steps); with
    ``baseline`` (the coarse gain scan) the product must be low over most of the window, as for the coarse frequency
    scan (12-14 M1-S7 c7e3c: a plateau over half the window passed with R^2 0.87 and wrote a wrong gain)."""
    def _eval(station, expt, kw):
        d = expt.data
        expt.analyze(data=d, state_fin='e', periodic=False, drop_spike=True)
        r = fit_swap_ea(d['x_pts'], d['prod_avgi'], d['avgi'], drop_spike=True)
        x, prod = r['_x'], r['_y']
        ok, info, val, recentre = chk.swap_ea(r, param=param, fine=fine, baseline=baseline, step=float(kw.get('step', np.nan)))
        if ok:                                               # convergence: (old, new) of the accepted steps
            old = station.ds_storage.get_freq(row) if param == 'frequency' else station.ds_storage.get_gain(row)
            hist.setdefault(param, []).append((float(old), float(val)))
        new = val if param == 'frequency' else int(round(val))
        return Outcome(ok=ok, info=info, recentre=recentre,
                       changes=[ds_item(station, row, 'freq' if param == 'frequency' else 'gain', new,
                                        cast=float if param == 'frequency' else int)],
                       plot=[ea_rows_panel(d, xlabel=f'{row} {param}', vline=val),
                             plot_fit(x, prod, r, vline=val, xlabel=f'{row} {param}', ylabel='product (normalised)')])
    return _eval


def _wide_eval(row):
    """Wide frequency scan: the sharpest product peak (contrast > 0.5, dark on both sides) is the swap resonance and
    moves the centre of the coarse scan. Without one the stored value stays (12-10 M1-S6: a weak resonance peak at
    the stored frequency, likely a gain error; the coarse and gain scans then find it)."""
    def _eval(station, expt, kw):
        d = expt.data
        expt.analyze(data=d, state_fin='e', periodic=False)
        x, prod = np.asarray(d['x_pts'], float), np.asarray(d['prod_avgi'], float)
        c, i = sharp_peak(prod); xs, _ = mirror_center(x, np.asarray(d['avgi'], float))
        info = dict(sharp_peak=dict(contrast=c, x=float(x[i]) if i is not None else None), symmetry=xs)
        if i is not None and c > 0.5:
            val, info['how'] = float(x[i]), 'sharp product peak'
            ch = [ds_item(station, row, 'freq', val)]
        else:
            val, info['how'], ch = station.ds_storage.get_freq(row), 'no clear peak: stored value kept', []
        return Outcome(ok=True, info=info, changes=ch,
                       plot=[ea_rows_panel(d, xlabel=f'{row} frequency', vline=val),
                             plot_fit(x, prod, None, vline=val, xlabel=f'{row} frequency', ylabel='product (normalised)')])
    return _eval


def _converged(row, hist):
    """The last accepted gain and frequency steps hardly move the value (``fitting.storage.check_swap_converged``:
    1 % gain, 1.5 kHz; also when a run resumes inside the phase)."""
    def _eval(station, expt, kw):
        ok, info = chk.swap_converged(hist.get('gain', []), hist.get('frequency', []))
        return Outcome(ok=ok, info=info)
    return _eval


def phases(mode=4, chevron=True):
    """One phase per mode: mode is an int or a list of ints (e.g. [4, 5, 6, 7]). chevron=False: the graph before
    2026-12-13 (wide EA instead of chevron + length Rabi)."""
    if not isinstance(mode, int):
        return [ph for m in mode for ph in phases(m, chevron)]
    row = f'M{MAN}-S{mode}'; hist = {}; ctx = {}
    gspan = lambda frac: (lambda s: int(frac * s.ds_storage.get_gain(row)))
    fspan = lambda span: (lambda s: span)
    src = 'transduction swap calibration (losssplit calibrate_swap_conv)'
    if chevron:
        locate = [
            Step(f'storage.{row}.chevron', 'SidebandGeneralExperiment', STOR_CHEV, _chev_kw(row, mode, ctx), _chev_eval(row, ctx),
                 preprocessor=stor_rabi_pre, sweep='freq', source="guan's notebook procedure (spec -> chevron -> EA), 12-13"),
            Step(f'storage.{row}.len_rabi', 'SidebandGeneralExperiment', STOR_RABI, lambda s: dict(stor_mode_no=mode),
                 _rabi_eval(row), preprocessor=stor_rabi_pre, source='12-12 bring-up at 0.45 mA; 12-13 chevron graph')]
    else:
        locate = [
            Step(f'storage.{row}.ea_freq_wide', 'ErrorAmplificationExperiment', EA_STOR,
                 _ea_kw(row, mode, 'frequency', fspan(WIDE_SPAN), n=WIDE_PTS), _wide_eval(row), source='autocal 12-10 (JOB-00627)')]
    return [Phase('storage', [
        Step(f'storage.{row}.spec', 'FluxSpectroscopyF0g1Experiment', STOR_SPEC,
             lambda s: dict(stor_mode_no=mode, gain=1000, length=5, step=0.08, expts=400, reps=250),
             _spec_eval(row, ctx), preprocessor=stor_spec_pre, source='single_qubit_autocalibrate_v2 cell 110'),
        *locate,
        Step(f'storage.{row}.ea_freq_coarse', 'ErrorAmplificationExperiment', EA_STOR, _ea_kw(row, mode, 'frequency', fspan(0.3)),
             _ea_eval(row, 'frequency', hist, fine=False), source=src),
        Step(f'storage.{row}.ea_gain', 'ErrorAmplificationExperiment', EA_STOR, _ea_kw(row, mode, 'gain', gspan(0.3)),
             _ea_eval(row, 'gain', hist, fine=False, baseline=True), source=src),
        Step(f'storage.{row}.ea_freq_fine', 'ErrorAmplificationExperiment', EA_STOR, _ea_kw(row, mode, 'frequency', fspan(0.1)),
             _ea_eval(row, 'frequency', hist, fine=True), source=src),
        Step(f'storage.{row}.ea_gain_fine', 'ErrorAmplificationExperiment', EA_STOR, _ea_kw(row, mode, 'gain', gspan(0.1), fine=True),
             _ea_eval(row, 'gain', hist, fine=False), source=src),
        Step(f'storage.{row}.ea_freq_fine2', 'ErrorAmplificationExperiment', EA_STOR, _ea_kw(row, mode, 'frequency', fspan(0.1)),
             _ea_eval(row, 'frequency', hist, fine=True), source=src),
        Step(f'storage.{row}.converged', None, {}, lambda s: {}, _converged(row, hist), source=src),
    ], snapshot_storage=True)]
