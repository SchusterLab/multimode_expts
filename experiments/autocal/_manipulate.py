"""Manipulate (M1) properties, from measurement_notebooks/QEC/multiphoton_calibration_v2.ipynb (cells 81-108):
parity revival time -> M1 frequency (parity spectroscopy, then cavity Ramsey) -> displacement scale (gain to alpha).

Differences, on purpose:
- the parity spectroscopy window keeps the notebook's width (60 MHz) but is centred on the current M1 frequency;
- gain_to_alpha / alpha_scale are applied only within 15 % of the old values (the notebook applies them by hand
  after a look at the plot); outside that the step fails and shows the plot.
Not included: the chi / Kerr gain sweep (cells 111-115) needs hand-picked peak indices.
"""
import numpy as np

from experiments.autocal import _checks as chk
from experiments.autocal._core import Outcome, Phase, Step, default_pre
from experiments.autocal._qubit import SINGLESHOT, _ss_eval, ramsey_fit
from experiments.autocal._util import item, plot_fit, prep_photon, pulses
from fitting.models import vacuum_parity
from fitting.parity import fit_parity_revival, fit_vacuum_width
from fitting.spectroscopy import fit_lorentzian

AVOID_YOKO = False
MAN = 1
# cell 1 (multiphoton notebook): active reset on
AR = dict(active_reset=True, ef_reset=False, storage_reset=False, coupler_reset=False, pre_selection_reset=True, man_reset=False,
          use_qubit_man_reset=False, pre_selection_parity=True, ps_threshold_sigma=-0)

PARITY_DELAY = dict(start=0.01, step=0.05, expts=50, reps=250, rounds=1, qubits=[0], parity_fast=True, normalize=False,
                    active_reset=False, man_reset=True, gate_based=False, storage_reset=True, man_mode_no=MAN, relax_delay=2500,
                    param_to_calib='length', shift_sign=1, avoid_yoko=AVOID_YOKO)
PARITY_FREQ = dict(start=4960, stop=5020, step=0.60, reps=500, rounds=1, qubits=[0], normalize=False, single_shot=False,
                   singleshot_reps=10000, span=20, man_mode_no=MAN, displace=(True, 0.1, 1000), const_pulse=(False, 1),
                   f0g1_cavity=0, prepulse=False, pre_sweep_pulse=None, relax_delay=2500, avoid_yoko=AVOID_YOKO)
CAV_RAMSEY = dict(start=0.01, step=0.05, expts=200, ramsey_freq=3.7, reps=100, rounds=1, qubits=[0], checkEF=False, f0g1_cavity=0,
                  init_gf=False, active_reset=False, man_reset=True, storage_reset=True, user_defined_pulse=None, parity_meas=True,
                  man_mode_no=MAN, storage_ramsey=[False, 2, True], man_ramsey=None, coupler_ramsey=False, custom_coupler_pulse=None,
                  echoes=[False, 0], prepulse=False, postpulse=False, gate_based=False, pre_sweep_pulse=None, post_sweep_pulse=None,
                  prep_e_first=True, relax_delay=2500, avoid_yoko=AVOID_YOKO)
PARITY_GAIN = dict(start=0, step=20, expts=40, reps=250, rounds=1, qubit=0, qubits=[0], normalize=False, single_shot=False,
                   singleshot_reps=1000, singleshot_active_reset=False, singleshot_man_reset=True, singleshot_storage_reset=True,
                   active_reset=False, man_reset=True, storage_reset=True, span=1000, prep_e=False, manipulate=MAN,
                   displace=None, const_pulse=(False, 1), f0g1_cavity=0, prepulse=False, pre_sweep_pulse=None, relax_delay=2500,
                   pulse_correction=False, parity_fast=True, scaling_amplitude=True, plot_IQ=False, man_mode_no=MAN,
                   avoid_yoko=AVOID_YOKO)


def man(station):
    return station.hardware_cfg.device.manipulate


def parity_delay_pre(station, defaults, **kw):
    cfg = default_pre(station, defaults, **kw)
    if cfg.param_to_calib == 'length':
        cfg.prepulse = True
        cfg.pre_sweep_pulse = pulses(station, prep_photon(station, 1, cfg.man_mode_no))
    else:
        cfg.prepulse, cfg.pre_sweep_pulse = False, []
    return cfg


def cav_ramsey_pre(station, defaults, **kw):
    cfg = default_pre(station, defaults, **kw); m = man(station); i = cfg.man_mode_no - 1
    cfg.man_idx = i
    if cfg.user_defined_pulse is None:
        cfg.user_defined_pulse = [True, m.f_ge[i], 10, m.displace_sigma[i], 0, 4]
    if cfg.man_ramsey is None:
        cfg.man_ramsey = [False, i]
    if cfg.custom_coupler_pulse is None:
        cfg.custom_coupler_pulse = [[944.25], [1000], [0.316677658], [0], [1], ['flat_top'], [0.005]]
    cfg.pre_sweep_pulse = cfg.pre_sweep_pulse or []
    cfg.post_sweep_pulse = cfg.post_sweep_pulse or []
    return cfg


def parity_gain_pre(station, defaults, **kw):
    cfg = default_pre(station, defaults, **kw)
    if cfg.displace is None:
        cfg.displace = (True, man(station).displace_sigma[MAN - 1])
    return cfg


def _revival_eval(station, expt, kw):
    """Parity revival time (``fitting.parity.fit_parity_revival``: the first extremum opposite to the start of the
    pi/2 - wait - pi/2 fringe with one photon in M1), from the notebook's start values."""
    d = expt.data
    r = fit_parity_revival(d['xpts'], d['avgi'], start=dict(amp=100, freq=0.1, phase_deg=0))
    t = float(r['revival_time'])
    key = 'revival_time_fast' if expt.cfg.expt.parity_fast else 'revival_time'
    ok, info = chk.both(chk.rabi(r), chk.jump(t, man(station)[key][MAN - 1], max_rel=0.3))
    return Outcome(ok=ok, info=info, changes=[item(man(station)[key], MAN - 1, t, f'manipulate {key}')],
                   plot=plot_fit(d['xpts'], d['avgi'], r, vline=t, xlabel='parity delay (us)'))


def _parity_freq_eval(station, expt, kw):
    d = expt.data
    x, y = np.asarray(d['xpts'], float), np.asarray(d['avgi'], float); r = fit_lorentzian(x, y, drop_ends=False)
    ok, info = chk.both(chk.line(r, x, y), chk.jump(r['f0'], man(station).f_ge[MAN - 1], max_abs=10))
    return Outcome(ok=ok, info=info, changes=[item(man(station).f_ge, MAN - 1, r['f0'], 'manipulate f_ge')],
                   plot=plot_fit(x, y, r, vline=r['f0'], xlabel='M1 drive frequency (MHz)'))


def _cav_ramsey_eval(station, expt, kw):
    r = ramsey_fit(expt); d = expt.data; dlt = r['f_adjust']
    ok, info = chk.ramsey(r); info['delta'] = dlt
    return Outcome(ok=ok, info=info, changes=[item(man(station).f_ge, MAN - 1, float(man(station).f_ge[MAN - 1]) + dlt, 'manipulate f_ge')],
                   plot=plot_fit(d['xpts'], d['avgi'], r, xlabel='time (us)'))


G2A_START, G2A_STEP, G2A_PTS = 0, 112, 41           # gains 0..4480 (|alpha| <~ 1.2): the vacuum parity falls to ~5e-2
# 12-10: displacements are set in alpha, and the gains follow the current gain_to_alpha. The fixed gains above were set
# for 10-20 (gain_to_alpha 2.56e-4); at 9.5e-4 (12-10) gain 1500 gave alpha 1.43 and the cavity Ramsey failed.
G2A_REF = 2.557663540761793e-4                     # gain_to_alpha of the fixed gains (10-20)
CAV_RAMSEY_ALPHA = 1500 * G2A_REF                  # 0.38
G2A_MAX_ALPHA = G2A_STEP * (G2A_PTS - 1) * G2A_REF  # 1.15: the end of the gain-to-alpha scan


def disp_gain(station, alpha):
    """Displacement gain for |alpha| with the current gain_to_alpha of M1."""
    return int(round(alpha / float(man(station).gain_to_alpha[MAN - 1])))


def _parity_gain_eval(station, expt, kw, max_err=0.015, c_range=(0.85, 1.05), max_offset=0.05):
    """gain_to_alpha and alpha_scale from the vacuum parity (``fitting.parity.fit_vacuum_width``: offset fixed at 0,
    centre at 0; 10-20, the library L1 fit agrees with it, 2.6408 / 2.6411e-4). The parity comes from the
    Experiment's analyze (the 'minus' gains, the first half). Applied only within 15 % of the old values."""
    expt.analyze(scale=True, plot=False); d = expt.data; m = man(station)
    y = np.asarray(d['parity'], float); x = np.asarray(d['xpts'], float)[:len(y)]          # first half: the 'minus' gains
    g_lib, sc_lib = float(d['gain_to_alpha']), float(d['scale'])
    r = fit_vacuum_width(x, y, g2a_start=g_lib)
    g, c = float(r['gain_to_alpha']), float(r['contrast'])
    ok, info = chk.both(chk.jump(g, m.gain_to_alpha[MAN - 1], max_rel=0.15), chk.jump(c, m.alpha_scale[MAN - 1], max_rel=0.15),
                        chk.vacuum_width(r, max_rel_err=max_err, contrast_range=c_range, max_offset=max_offset))
    info.update(library_gain_to_alpha=g_lib, library_scale=sc_lib)
    return Outcome(ok=ok, info=info, plot=plot_fit(x, y, lambda xx: vacuum_parity(xx, 0.0, c, g), xlabel='displacement gain',
                                                   ylabel='vacuum parity'),
                   changes=[item(m.gain_to_alpha, MAN - 1, g, 'manipulate gain_to_alpha'),
                            item(m.alpha_scale, MAN - 1, c, 'manipulate alpha_scale')])


def phases():
    src = 'multiphoton_calibration_v2'
    return [Phase('manipulate', [
        Step('manipulate.revival_time', 'ParityDelayExperiment', PARITY_DELAY,
             lambda s: dict(param_to_calib='length', step=0.02, expts=200, reps=200, parity_fast=False),
             _revival_eval, preprocessor=parity_delay_pre, source=f'{src} cells 81, 88'),
        Step('manipulate.parity_freq', 'ParityFreqExperiment', PARITY_FREQ,
             lambda s: dict(start=man(s).f_ge[MAN - 1] - 30, stop=man(s).f_ge[MAN - 1] + 30),
             _parity_freq_eval, source=f'{src} cells 96-97 (window centred on the M1 frequency)',
             seconds=lambda cfg, kw: (cfg.stop - cfg.start) / cfg.step * cfg.reps * (cfg.relax_delay + 30) * 1e-6),
        Step('manipulate.cavity_ramsey', 'single_qubit.t2_cavity.CavityRamseyExperiment', CAV_RAMSEY,
             lambda s: dict(ramsey_freq=3., step=0.01, expts=100, reps=500, prep_e_first=False,
                            user_defined_pulse=[True, man(s).f_ge[MAN - 1], disp_gain(s, CAV_RAMSEY_ALPHA), man(s).displace_sigma[MAN - 1], 0, 4]),
             _cav_ramsey_eval, preprocessor=cav_ramsey_pre, source=f'{src} cells 99-101'),
        # the parity correction of the Wigner and of the gain-to-alpha scan uses confusion_matrix_with_active_reset; the
        # readout / qubit single shots run without active reset (readout being recalibrated) and never update it (10-19:
        # the gain-to-alpha scan used a 10-17 matrix from another set point, e-e 0.9785 vs 0.964 measured at 21:45)
        Step('manipulate.single_shot_ar', 'HistogramExperiment', SINGLESHOT,
             lambda s: dict(check_f=False, relax_delay=2500, reps=5000, **AR),
             lambda s, e, kw: _ss_eval(s, e, kw, min_fid=0.85), source='losssplit single_shot (Wigner active-reset settings; seb ok 10-20)'),
        Step('manipulate.gain_to_alpha', 'single_qubit.parity_gain.ParityGainExperiment', PARITY_GAIN,
             # 10-20 (seb ok, option B'): 41 points on 0..4480 instead of 100 on 0..14850 (60 % of them at zero parity),
             # 2000 reps, least-squares width fit with the offset fixed (~0.6 % stat. + ~0.4 % offset bias, ~7 min). rounds > 1
             # fails in ParityGainExperiment with active reset (10-20: 'cannot reshape array of size 82000 into (4,41,500,4)')
             lambda s: dict(pulse_correction=True, reps=2000, rounds=1, start=G2A_START,
                            step=max(1, int(round(disp_gain(s, G2A_MAX_ALPHA) / (G2A_PTS - 1)))), expts=G2A_PTS,
                            parity_fast=False, **AR),
             _parity_gain_eval, preprocessor=parity_gain_pre, source=f'{src} cells 104-108 (grid and fit: autocal 10-20)',
             seconds=lambda cfg, kw: cfg.expts * cfg.reps * cfg.rounds * 2 * (cfg.relax_delay + 30) * 1e-6),
    ])]
