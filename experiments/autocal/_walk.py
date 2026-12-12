"""Acceptance test: the many-body Rabi walk of n photons from M1 into the storage modes.

Prepare [n, 0, 0, 0, 0] (Fock n in M1, the storages empty), play the Floquet swap train of all storages with the
phase ledger, and read every mode after each cycle count. It needs everything before it: the qubit and the M1 ladder
up to |n>, the M1-Sj sideband swaps (sequential readout and the readout calibration move photons with them), and the
Floquet pulses with their phase matrix. It changes no config.

Two jobs, one readout per mode in each shot (sequential multiparity readout, as jonginn's walks of 2026-12-01,
JOB-20261201-00003 / -00004; one job each instead of the five per-mode jobs of guan's kerr_n123_consistency.py
cells 6-7):

1. ``readout_calibration``: ``MultiParityConfusionMatrixSequentialExperiment``, Fock 0..3 prepared in each read mode,
   the matrices C[prepared, measured, step]. Check: every diagonal element >= 0.5 (12-01: worst 0.59, for the last
   storage read) and every matrix condition number < 5.
2. ``walk_n<n>``: ``FockPopulationSequentialReadoutExperiment`` over 0 .. 2 x the window (below) cycles, corrected
   with those matrices, against the closed central-boson model (``theory.qsim.agp_ensemble.ensemble_populations``;
   couplings and cycle time of the compiled program, physical Kerr -|K| as ``experiments.floquet_timing``).

Pass rule, inside the window t <= 1 / (g sqrt(N_stor)) (about the first two M1 revivals; later the model without
loss, dephasing and disorder no longer applies):
- the photons leave M1: min <n_M1> < (n + min model) / 2, i.e. at least half of the model's first dip (12-11: with
  four storages and Kerr -46 kHz at g = 19.8 kHz the model itself only goes down to 1.28 of 3; the first rule,
  min < n / 2, failed a walk whose first dip was 1.60, JOB-20261211-00047);
- M1 follows the model: rms(<n_M1> - model) / n <= 0.15;
- the storages move together (equal couplings, zero detuning: the model gives identical storage traces):
  rms over time of the standard deviation across storages <= 0.10 photons.
Numbers on jonginn's good walk JOB-20261201-00004 (n = 3, S5-S7, 1000 reps): 0.077 and 0.055 (0.047 is shot noise).
In the model, a 10 kHz frequency error on one storage gives a spread of 0.084 on its own, a 20 kHz error an M1 rms
of 0.085, and 5 % less coupling on one storage 0.034 / 0.027. So the limits pass a good walk with margin and fail a
Floquet frequency error of about 10-20 kHz or more, or a missing swap. The storage means are offset by the
sequential readout (12-01: about +0.5 photon at t = 0 on every storage); they are recorded, not tested.
"""
import numpy as np

from experiments.autocal._core import Outcome, Phase, Step
from experiments.autocal._floquet import SYNC_CYCLES, floquet_settings
from experiments.floquet_timing import station_floquet_hardware
from experiments.qsim.notebook_helpers.defaults import ACTIVE_RESET_DEFAULTS
from theory.qsim.agp_ensemble import ensemble_populations

CAL_EXPT = 'qsim.multiparity_confusion_matrix_sequential.MultiParityConfusionMatrixSequentialExperiment'
WALK_EXPT = 'qsim.fock_population_sequential.FockPopulationSequentialReadoutExperiment'

# jonginn JOB-20261201-00004 settings (sync cycles from the Floquet calibration in use)
WALK = dict(expts=1, reps=1000, rounds=1, qubits=[0], f0g1_cavity=1, normalize=False, active_reset=True,
            man_reset=True, pre_relax_delay=100, relax_delay=200, postpulse=True, init_fock=False, init_stor=0,
            ro_stor=0, readout='multiparity', parity_fast=False, cond_sec_phase=-90, phase_second_pulse=180,
            update_phases=True, prepulse=False, swept_params=['floquet_cycle'], prep_herald='none',
            multiparity_confusion_matrix=None, avoid_yoko=False)
LIMITS = dict(min_diag=0.5, max_cond=5.0, m1_rms=0.15, spread=0.10)


def window_us(couplings_MHz, n_stor):
    """1 / (g sqrt(N_stor)): the star's bright-mode frequency is g sqrt(N_stor); about two M1 revivals."""
    return 1.0 / (float(np.mean(couplings_MHz)) * np.sqrt(n_stor))


def walk_cycles(station, stors, sync_cycles):
    hw = station_floquet_hardware(station, list(stors), int(sync_cycles))
    n = int(np.ceil(2 * window_us(hw.couplings_MHz, len(stors)) / hw.floquet_cycle_us))
    return list(range(0, n + 1))


def walk_metrics(time_us, n_mean, model, n, couplings_MHz):
    """-> dict of the pass-rule numbers. n_mean, model: (time, modes) with M1 first, then the storages."""
    t = np.asarray(time_us, float); m = np.asarray(n_mean, float); p = np.asarray(model, float)
    w = t <= window_us(couplings_MHz, m.shape[1] - 1)
    return dict(window_us=window_us(couplings_MHz, m.shape[1] - 1), window_points=int(w.sum()),
                m1_min=float(np.min(m[w, 0])), model_m1_min=float(np.min(p[w, 0])),
                m1_rms=float(np.sqrt(np.mean((m[w, 0] - p[w, 0]) ** 2)) / n),
                spread=float(np.sqrt(np.mean(np.var(m[w, 1:], axis=1)))),
                stor_mean_rms=float(np.sqrt(np.mean((m[w, 1:].mean(1) - p[w, 1:].mean(1)) ** 2)) / n),
                total_mean=float(np.mean(m[w].sum(1))))


def walk_verdict(metrics, n, limits=LIMITS):
    """(ok, reason or None) of the pass rule."""
    limit = (n + metrics['model_m1_min']) / 2
    if metrics['m1_min'] >= limit:
        return False, f"the photons do not leave M1 (min <n_M1> {metrics['m1_min']:.2f} >= {limit:.2f})"
    if metrics['m1_rms'] > limits['m1_rms']:
        return False, f"M1 does not follow the model (rms/n {metrics['m1_rms']:.3f} > {limits['m1_rms']})"
    if metrics['spread'] > limits['spread']:
        return False, f"the storages do not move together (spread {metrics['spread']:.3f} > {limits['spread']})"
    return True, None


def _cal_eval(ctx, modes):
    def _eval(station, expt, kw):
        d = expt.data
        if 'multiparity_confusion_matrices' not in d:
            expt.analyze(data=d)
        mats = np.asarray(d['multiparity_confusion_matrices'], float)       # (prepared, measured, step)
        if mats.shape != (4, 4, len(modes)) or not np.all(np.isfinite(mats)):
            return Outcome(ok=False, info=dict(reason=f'no calibration matrices (shape {mats.shape})'))
        diag = [float(np.min(np.diag(mats[:, :, s]))) for s in range(len(modes))]
        cond = [float(np.linalg.cond(mats[:, :, s])) for s in range(len(modes))]
        info = dict(ro_stors=list(modes), min_diagonal=diag, condition=cond,
                    diagonals=[np.diag(mats[:, :, s]).round(3).tolist() for s in range(len(modes))])
        ok = min(diag) >= LIMITS['min_diag'] and max(cond) < LIMITS['max_cond']
        if ok:
            ctx['calibration'] = dict(matrices=mats.tolist(), ro_stors=list(modes),
                                      fname=str(getattr(expt, 'fname', '') or ''))
        else:
            info['reason'] = (f"readout step {int(np.argmin(diag))} diagonal {min(diag):.2f} < {LIMITS['min_diag']}"
                              if min(diag) < LIMITS['min_diag'] else f'condition number {max(cond):.1f} >= {LIMITS["max_cond"]}')
        return Outcome(ok=ok, info=info, plot=_matrix_plot(mats, modes))
    return _eval


def _matrix_plot(mats, modes):
    def _plot(ax):
        diag = np.array([np.diag(mats[:, :, s]) for s in range(len(modes))])       # (step, number)
        for k in range(4):
            ax.plot(range(len(modes)), diag[:, k], 'o-', label=f'P({k}|{k})')
        ax.axhline(LIMITS['min_diag'], color='k', ls=':', lw=1)
        ax.set_xticks(range(len(modes)), ['M1' if m == 0 else f'S{m}' for m in modes])
        ax.set_xlabel('readout step'); ax.set_ylabel('diagonal of C'); ax.set_ylim(0, 1.05); ax.legend(fontsize=8)
    return _plot


def _walk_kw(ctx, stors, n, sync_cycles):
    def _kw(station):
        # None when the run did not pass acceptance.readout_calibration (a resume at the walk): evaluate then fails
        return dict(occupations=[n] + [0] * len(stors), floquet_cycles=walk_cycles(station, stors, sync_cycles),
                    multiparity_confusion_matrices=ctx.get('calibration'))
    return _kw


def _walk_eval(stors, n, sync_cycles):
    modes = [0, *stors]

    def _eval(station, expt, kw):
        d = expt.data
        if 'n_mean_corrected' not in d:
            expt.analyze(data=d)
        if 'n_mean_corrected' not in d:
            return Outcome(ok=False, info=dict(reason='no readout calibration: run acceptance.readout_calibration first'))
        params = (expt.recorded_derived_params() if hasattr(expt, 'recorded_derived_params') else None) or {}
        hw = station_floquet_hardware(station, list(stors), int(sync_cycles))
        cycle_us = float(params.get('floquet_cycle_us', hw.floquet_cycle_us))
        g = (np.array([params['couplings_MHz'][s - 1] for s in stors]) if 'couplings_MHz' in params
             else np.asarray(hw.couplings_MHz, float))
        t = np.asarray(d['xpts'], float).reshape(-1) * cycle_us
        meas = np.asarray(d['n_mean_corrected'], float)
        model = ensemble_populations(n, [[0.0] * len(stors)], g, float(hw.physical_kerr_MHz), list(stors),
                                     [[n] + [0] * len(stors)], modes, t)[0]
        met = walk_metrics(t, meas, model, n, g)
        ok, reason = walk_verdict(met, n)
        info = dict(met, n=n, stors=list(stors), coupling_kHz=float(1e3 * np.mean(g)), cycle_us=cycle_us,
                    kerr_MHz=float(hw.physical_kerr_MHz), limits=dict(LIMITS))
        if reason:
            info['reason'] = reason
        return Outcome(ok=ok, info=info, plot=_walk_plot(t, meas, model, modes, met['window_us']))
    return _eval


def _walk_plot(t, meas, model, modes, tw):
    def _plot(ax):
        for k, m in enumerate(modes):
            line, = ax.plot(t, meas[:, k], '.', ms=3, label='M1' if m == 0 else f'S{m}')
            ax.plot(t, model[:, k], color=line.get_color(), lw=1.2)
        ax.axvline(tw, color='k', ls=':', lw=1, label='test window')
        ax.set_xlabel('time (us)'); ax.set_ylabel('<n> (readout corrected)'); ax.legend(fontsize=8, ncol=3)
    return _plot


def phases(stors=(4, 5, 6, 7), n=3, sync_cycles=SYNC_CYCLES, cal_reps=10000, walk_reps=1000, calibration=None):
    """One 'acceptance' phase: readout calibration, then the walk from [n, 0, ..].
    calibration: an earlier sequential calibration (its HDF5 path, or a dict of matrices / ro_stors) for a run that
    starts at the walk; the calibration step replaces it when it passes."""
    stors = list(stors); modes = [0, *stors]
    ctx = {} if calibration is None else {'calibration': calibration}
    base = dict(WALK, **ACTIVE_RESET_DEFAULTS, **floquet_settings(sync_cycles), swap_stors=stors, storage_reset=stors,
                ro_stors=modes, detunings=[0.0] * len(stors), occupations=[n] + [0] * len(stors))
    cal = dict(base, reps=cal_reps, floquet_cycles=[0], background_occupations=[0] * len(modes),
               multiparity_confusion_matrices=None)
    walk = dict(base, reps=walk_reps)
    # 12-01: calibration 16 settings x 10000 reps 103 s; walk 400 cycles x 1000 reps 385 s
    cal_s = lambda cfg, kw: 6.5 * 4 * len(modes) * cfg['reps'] / 10000
    walk_s = lambda cfg, kw: 0.95 * len(cfg['floquet_cycles']) * cfg['reps'] / 1000 * len(modes) / 4
    src = 'jonginn JOB-20261201-00003/-00004 (sequential readout walk); guan kerr_n123_consistency.py cells 6-7'
    return [Phase('acceptance', [
        Step('acceptance.readout_calibration', CAL_EXPT, cal, lambda s: {}, _cal_eval(ctx, modes), seconds=cal_s,
             source=src),
        Step(f'acceptance.walk_n{n}', WALK_EXPT, walk, _walk_kw(ctx, stors, n, sync_cycles),
             _walk_eval(stors, n, sync_cycles), seconds=walk_s, source=src),
    ])]
