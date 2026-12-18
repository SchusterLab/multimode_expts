"""Shared pieces of the former readout and qubit steps (single_qubit_autocalibrate_v2.ipynb cells 14-56).

The readout and qubit phases are node graphs on the new core since 2026-12-17 (mmlab/calib/qubit.py,
docs/labdev/nodes.md). What stays here is used elsewhere: the single shot settings and check (``SINGLESHOT``,
``SS_RESET``, ``_ss_eval``: manipulate.single_shot_ar), the Ramsey and Rabi fits of a job (``ramsey_fit``, ``rabi_fit``:
ladder and manipulate steps), and the ge/ef Ramsey and amplitude Rabi step settings that guan's notebooks import
(``GERAMSEY``, ``EFRAMSEY``, ``ramsey_pre``, ``AMPRABI``, ``amprabi_pre``, ``_amprabi_eval``).
- the Ramsey preprocessor sets prepulse / postpulse to booleans (the notebook's trailing commas made 1-tuples).
"""
import numpy as np

from fitting.rabi import AUTOCAL as RABI_AUTOCAL

from fitting.fit_display_classes import RamseyFitting
from fitting.single_shot import AUTOCAL_FINAL, AUTOCAL_FIRST, check_single_shot, fit_single_shot
from experiments.autocal import _checks as chk
from experiments.autocal._core import Outcome, default_pre
from experiments.autocal._util import item, plot_fit

AVOID_YOKO = False

# --------------------------------------------------------------------------------------------- readout
SINGLESHOT = dict(reps=5000, relax_delay=500, check_f=False, active_reset=False, man_reset=False, storage_reset=False, qubit=0,
                  pulse_manipulate=False, cavity_freq=4984.373226159381, cavity_gain=400, cavity_length=2, prepulse=False,
                  pre_sweep_pulse=None, gate_based=True, qubits=[0], avoid_yoko=AVOID_YOKO)
# cell 1: active reset off while the readout is recalibrated
SS_RESET = dict(active_reset=False, ef_reset=True, storage_reset=False, coupler_reset=False, pre_selection_reset=True,
                man_reset=False, use_qubit_man_reset=True, pre_selection_parity=False)


def _ss_eval(station, expt, kw, final=False):
    """The first shot (pi pulse not yet calibrated): the blob separation in widths and the assignment of each blob
    (``single_shot.AUTOCAL_FIRST``); the rotation and threshold are what this shot is for. The final shot, after the
    qubit phase: the fidelity check of the transduction runs, F >= 0.85 (``AUTOCAL_FINAL``). The numbers come from
    ``fitting.single_shot.fit_single_shot`` on the rotated shots that Histogram leaves; the new readout values from
    Histogram (``expt.readout_cfg``)."""
    expt.analyze(plot=False, station=station, subdir=station.autocalib_path)
    d = expt.data; ro = station.hardware_cfg.device.readout
    r = fit_single_shot(d['Ig_rot'], d['Qg_rot'], d['Ie_rot'], d['Qe_rot'])
    ok, info = chk.verdict(r, dict(fid=r['fidelity'], separation_widths=r['separation_widths'], angle=float(d['angle']),
                                    p_e_given_g=r['p_e_given_g'], p_g_given_e=r['p_g_given_e']),
                            check_single_shot(r, **(AUTOCAL_FINAL if final else AUTOCAL_FIRST)) if r['ok'] else '')
    fid = r['fidelity']
    new = expt.readout_cfg
    ch = [item(ro.phase, 0, new.phase[0], 'readout phase')] + [
          item(ro, k, v, f'readout {k}', cast=lambda v: np.asarray(v, float).tolist()) for k, v in new.items() if k != 'phase']

    def _plot(ax):
        ax.hist(np.asarray(d['Ig_rot']).ravel(), 80, alpha=0.6, label='g'); ax.hist(np.asarray(d['Ie_rot']).ravel(), 80, alpha=0.6, label='e')
        ax.set_xlabel('I rotated'); ax.legend(); ax.text(0.02, 0.92, f'fid {fid:.4f}', transform=ax.transAxes)
    return Outcome(ok=ok, info=info, changes=ch, plot=_plot)


# --------------------------------------------------------------------------------------------- qubit ge / ef
def ramsey_pre(station, defaults, **kw):
    cfg = default_pre(station, defaults, **kw)
    ef = bool(cfg.if_ef)
    cfg.checkEF = ef
    cfg.qubit_ge_init = cfg.qubit_ge_after = bool(ef and cfg.ef_init)
    cfg.prepulse = False if cfg.pre_sweep_pulse is None else (True if cfg.prepulse is None else bool(cfg.prepulse))
    cfg.postpulse = False if cfg.post_sweep_pulse is None else (True if cfg.postpulse is None else bool(cfg.postpulse))
    return cfg


GERAMSEY = dict(ramsey_freq=0.2, start=0.01, step=0.5, expts=101, reps=200, rounds=1, pre_sweep_pulse=None, post_sweep_pulse=None,
                if_ef=False, ef_init=True, qubits=[0], user_defined_freq=[False, 3568.2038290468167, 5304, 0.035], f0g1_cavity=0,
                normalize=False, active_reset=False, man_reset=False, storage_reset=False, prepulse=None, postpulse=None,
                pre_active_reset_pulse=False, gate_based=False, advance_phase=0, echoes=[False, 0], relax_delay=200,
                avoid_yoko=AVOID_YOKO)
EFRAMSEY = dict(GERAMSEY, if_ef=True, ef_init=True, ramsey_freq=3)


def ramsey_fit(expt):
    """The Ramsey fit of the I channel of a job (RamseyFitting: ``fitting.ramsey.fit_ramsey``, echo times scaled);
    its f_adjust is the frequency correction (the candidate of smaller |value|)."""
    an = RamseyFitting(expt.data, config=expt.cfg); an.analyze()
    return an.estimates['avgi']


def amprabi_pre(station, defaults, **kw):
    cfg = default_pre(station, defaults, **kw)
    if cfg.sigma_test is None:
        cfg.sigma_test = station.hardware_cfg.device.qubit.pulses.pi_ge.sigma[0]
    cfg.checkEF = cfg.pulse_ge_init = cfg.pulse_ge_after = bool(cfg.if_ef)
    return cfg


AMPRABI = dict(start=0, step=60, expts=151, reps=200, rounds=1, sigma_test=None, qubit=0, pulse_type='gauss', drag_beta=0.0,
               pulse_ge_init=False, pulse_ge_after=False, checkZZ=False, checkEF=False, qubits=[0], flat_length=0,
               normalize=False, single_shot=False, singleshot_reps=10000, span=50, user_defined_freq=[False, 3568.203829046816],
               prepulse=False, postpulse=False, if_ef=False, avoid_yoko=AVOID_YOKO)
def rabi_fit(expt):
    """The amplitude Rabi fit of the I channel of a job (``fitting.rabi.fit_amplitude_rabi`` through the
    Experiment's analyze)."""
    if getattr(expt, 'estimates', None) is None:
        expt.analyze(data=expt.data)
    return expt.estimates['avgi']


def _amprabi_eval(leg):
    def _eval(station, expt, kw):
        d = expt.data; pu = station.hardware_cfg.device.qubit.pulses
        r = rabi_fit(expt)
        ok, info = chk.rabi(r, **RABI_AUTOCAL)
        pi, hpi = r['pi_gain'], r['hpi_gain']
        return Outcome(ok=ok, info=info,
                       changes=[item(pu[f'pi_{leg}'].gain, 0, pi, f'pi_{leg} gain', cast=int),
                                item(pu[f'hpi_{leg}'].gain, 0, hpi, f'hpi_{leg} gain', cast=int)],
                       plot=plot_fit(d['xpts'], d['avgi'], r, vline=pi, xlabel='gain'))
    return _eval
