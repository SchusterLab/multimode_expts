"""Floquet (trotterized) M1-Sj swap pulses: frequency, gain and the pairwise phase matrix (``station.ds_floquet``).

Port of guan's 11-07 recalibration (``measurement_notebooks/guan/20261107_agp_2d_wide_detuning.py`` cell 9,
``make_recal_runners``), which reproduces jonginn's ``measurement_notebooks/jonginn/floquet_calibration.py`` cells
2 and 3, with a coarse pass added in front for a start from an older calibration:

1. per mode M1-Sj, error amplification of the pi/N Floquet pulse (product peak over N = 0..7 / 0..8 pulses):
   frequency coarse (jonginn's span 0.1 MHz), gain coarse (25 % of the gain), frequency fine (0.05 MHz, the
   11-07 span), gain fine (15 %, the 11-07 span);
2. for every ordered pair A != B, the Stark phase a B swap leaves on A (``SidebandStarkAmplificationExperiment``:
   pi/2 on A, n x (B, B at +180 deg), -pi/2 on A at phase 2 n x advance_phase): coarse (jonginn's n = 0..20,
   +-10 deg) then fine (the 11-07 n = 0..40, +-3 deg around the coarse value).

Accept rule (11-07): the fitted value lies inside the scan and its fit error is small: for the error amplification
less than a quarter of the span, for the phase less than 0.5 deg (fine) / 1.5 deg (coarse). Added for unattended
runs: the normalised product peak has a contrast >= 0.3 and an SNR >= 3. A clean product peak that is near or just
past the scan edge moves the scan centre and the step repeats once (``Outcome.recentre``). The rules are
``fitting.storage.check_floquet_ea`` (``FLOQUET_EA_AUTOCAL``) and ``check_stark_phase`` (``STARK_AUTOCAL``); the
adapters ``_checks.floquet_ea`` and ``_checks.stark_phase``.

``scramble_sync_cycles`` (the tProc gap between Floquet pulses) is not in the Floquet CSV, but the frequencies and
phases depend on it (11-08 log: a new gap needs a new frequency and phase calibration). It must be the value the
calibration in use was made with: 2 for the 0.15 mA bring-up of 12-08 (CFG-FL-20261208-00250).
Jonginn's open question (floquet_calibration.py cell 3): the sequence plays pi/N, -pi/N on B, so a factor 1/2 in the
phase was expected, but the undivided fitted value calibrates correctly; this module writes the undivided value.
"""
import numpy as np

from experiments.autocal import _checks as chk
from experiments.autocal._core import Change, Outcome, Phase, Step, default_pre
from experiments.autocal._util import as_float, plot_fit
from experiments.qsim.notebook_helpers.defaults import (
    ACTIVE_RESET_DEFAULTS,
    FLOQUET_DEFAULTS,
)
from fitting.error_amplification import fit_error_amplification

SYNC_CYCLES = 2                 # scramble_sync_cycles of CFG-FL-20261208-00250 (jonginn 12-08)
STARK_PROGRAM = 'qsim.sideband_stark.SidebandStarkAmplificationProgram'

# 11-07 cell 9: ea_defaults / coarse; jonginn cell 2 spans (S4..S7: freq 0.1 MHz, gain 20-25 %)
EA_FLOQ = dict(reps=100, rounds=1, qubits=[0], active_reset=True, man_mode_no=1, stor_is_dump=False, man_reset=True,
               storage_reset=True, relax_delay=200, expts=50, qubit_start_storage='g', state_fin='e', periodic=False,
               avoid_yoko=False)
EA_ROWS = {'gain': dict(n_pulses=8, expts=60), 'frequency': dict(n_pulses=7, expts=50)}
FREQ_SPAN = dict(coarse=0.1, fine=0.05)            # MHz
GAIN_SPAN = dict(coarse=0.25, fine=0.15)           # fraction of the gain
# 11-07 cell 9: st_defaults; coarse = jonginn cell 3 grid
STARK = dict(expts=1, reps=100, rounds=1, qubits=[0], f0g1_cavity=1, init_stor=0, ro_stor=0,
             n_pulses=[0, 8, 16, 24, 32, 40], swept_params=['n_pulse', 'advance_phase'], normalize=False,
             active_reset=True, man_reset=True, storage_reset=False, prepulse=True, postpulse=True, init_fock=True,
             relax_delay=100, avoid_yoko=False)
STARK_PASS = dict(coarse=dict(n_pulses=[0, 4, 8, 12, 16, 20], half_span=10.0),     # limits: storage.STARK_AUTOCAL
                  fine=dict(n_pulses=[0, 8, 16, 24, 32, 40], half_span=3.0))
N_PHASES = 51


def floquet_settings(sync_cycles):
    """FLOQUET_DEFAULTS with the gap (the 11-07 cell also sets floquet_sync_delay; scramble_sync_cycles wins)."""
    return dict(FLOQUET_DEFAULTS, scramble_sync_cycles=int(sync_cycles), floquet_sync_delay=int(sync_cycles))


def fl_item(station, row, column, new, from_row=None):
    """Change of one value of station.ds_floquet: 'freq', 'gain' or 'phase' (phase_from from_row on row)."""
    ds = station.ds_floquet
    if column == 'phase':
        old, new = ds.get_phase_from(row, from_row), float(new)
        return Change(label=f'fl {row} phase_from {from_row}', old=as_float(old), new=new,
                      set=lambda: ds.update_phase_from(row, from_row, new),
                      undo=lambda: ds.update_phase_from(row, from_row, old))
    get, upd = {'freq': (ds.get_freq, ds.update_freq), 'gain': (ds.get_gain, ds.update_gain)}[column]
    new = float(new) if column == 'freq' else int(round(new))
    old = get(row)
    return Change(label=f'fl {row} {column}', old=as_float(old), new=new, set=lambda: upd(row, new),
                  undo=lambda: upd(row, old))


# ------------------------------------------------------------------ error amplification of the pi/N pulse
def _ea_kw(row, mode, param, which):
    def _kw(station):
        ds = station.ds_floquet; n = EA_ROWS[param]['expts']
        if param == 'frequency':
            span = FREQ_SPAN[which]; c = ds.get_freq(row); start, step = c - span / 2, span / (n - 1)
        else:
            span = int(GAIN_SPAN[which] * ds.get_gain(row)); c = ds.get_gain(row)
            start, step = int(c - span / 2), max(1, int(span / (n - 1)))
        return dict(stor_mode_no=mode, parameter_to_test=param, span=span, start=start, step=step,
                    pulse_type=['floquet', row, f'pi/{ds.get_pi_frac(row)}', 0], storage_reset=[mode],
                    **EA_ROWS[param])
    return _kw


def _ea_eval(row, param):
    """11-07 accept rule (``_checks.floquet_ea``) on the product peak (``fit_error_amplification``, no spike guard)."""
    def _eval(station, expt, kw):
        d = expt.data
        expt.analyze(data=d, state_fin='e', periodic=False)
        x, prod = np.asarray(d['x_pts'], float), np.asarray(d['prod_avgi'], float)
        r = fit_error_amplification(x, prod, periodic=False)
        ok, info, val, recentre = chk.floquet_ea(r, x, prod)
        ch = fl_item(station, row, 'freq' if param == 'frequency' else 'gain', val)
        return Outcome(ok=ok, info=info, recentre=recentre, changes=[ch],
                       plot=plot_fit(x, prod, r, vline=val, xlabel=f'{row} Floquet {param}',
                                     ylabel='product (normalised)'))
    return _eval


# ------------------------------------------------------------------ pairwise phase matrix
def stark_pre(station, defaults, **kw):
    """11-07 st_preproc: the phase grid centred on the current phase_from value, both modes reset."""
    half = kw.pop('phase_half_span', 3.0)
    cfg = default_pre(station, defaults, **kw)
    cur = station.ds_floquet.get_phase_from(f'M1-S{cfg.stor_A}', f'M1-S{cfg.stor_B}')
    cfg.advance_phases = np.linspace(cur - half, cur + half, N_PHASES).tolist()
    cfg.storage_reset = [cfg.stor_A, cfg.stor_B]
    return cfg


def _stark_kw(a, b, which):
    p = STARK_PASS[which]
    return lambda station: dict(stor_A=a, stor_B=b, n_pulses=list(p['n_pulses']), phase_half_span=p['half_span'])


def stark_fit(expt, d):
    """The phase peak of a SidebandStarkAmplificationExperiment job (its analyze has filled d['prod_avgi']): the
    error-amplification Gaussian of ``fitting.error_amplification``, periodic as that Experiment fits it (a phase
    scan wraps)."""
    return fit_error_amplification(d['xpts'], d['prod_avgi'], periodic=True)


def _stark_eval(a, b, which):
    ra, rb = f'M1-S{a}', f'M1-S{b}'

    def _eval(station, expt, kw):
        d = expt.data
        expt.analyze(data=d, fit=True)
        x, prod = np.asarray(d['xpts'], float), np.asarray(d['prod_avgi'], float)
        r = stark_fit(expt, d)
        ok, info, recentre = chk.stark_phase(r, x, which)
        opt = float(r['center'])
        return Outcome(ok=ok, info=info, recentre=recentre, changes=[fl_item(station, ra, 'phase', opt, from_row=rb)],
                       plot=plot_fit(x, prod, r, vline=opt,
                                     xlabel=f'advance phase on {ra} from {rb} (deg)', ylabel='product (normalised)'))
    return _eval


def _stark_seconds(cfg, kw):
    """One program per (n_pulse, phase) point: 6 x 51 points x reps x (relax + about 40 us of pulses + readout);
    the 12-08 / 11-16 jobs took a median 65 s each (jobs.db, 387 jobs)."""
    return 65.0


def _with_program(step, program):
    """The QsimExperiment program class of a step (dotted path under ``experiments``); AutocalRun._runner passes it
    as ExptProgram. A plain attribute: Step has no field for it (yet)."""
    step.program = program
    return step


def phases(stors=(4, 5, 6, 7), sync_cycles=SYNC_CYCLES, phase_passes=('coarse', 'fine')):
    """One 'floquet' phase: 4 error-amplification steps per mode, then phase_passes x all ordered pairs."""
    floq = floquet_settings(sync_cycles)
    ea_defaults = dict(EA_FLOQ, **ACTIVE_RESET_DEFAULTS, **floq)
    st_defaults = dict(STARK, **ACTIVE_RESET_DEFAULTS, **floq)
    src = 'guan 20261107_agp_2d_wide_detuning.py cell 9 (jonginn floquet_calibration.py cells 2-3)'
    steps = []
    for m in stors:
        row = f'M1-S{m}'
        for param, which in (('frequency', 'coarse'), ('gain', 'coarse'), ('frequency', 'fine'), ('gain', 'fine')):
            short = 'freq' if param == 'frequency' else 'gain'
            steps.append(Step(f'floquet.{row}.ea_{short}_{which}', 'ErrorAmplificationExperiment', ea_defaults,
                              _ea_kw(row, m, param, which), _ea_eval(row, param), source=src))
    for which in phase_passes:
        for a in stors:
            for b in stors:
                if a != b:
                    steps.append(_with_program(
                        Step(f'floquet.phase_{which}.S{a}<-S{b}', 'SidebandStarkAmplificationExperiment', st_defaults,
                             _stark_kw(a, b, which), _stark_eval(a, b, which), preprocessor=stark_pre,
                             seconds=_stark_seconds, source=src), STARK_PROGRAM))
    ph = Phase('floquet', steps)
    ph.snapshot_floquet = True       # AutocalRun.snapshot saves a floquet_storage_swap version too
    return [ph]
