# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
# ---

# %% [markdown]
# Historical (12-10, v1 job server): needs experiments/autocal (_ladder.py, _manipulate.py and _qubit.py, deleted by stream G, branch labdev-guan/m1-nodes; the rest of the package, deleted by stream J when mmlab.autocal moved to the mmlab.calib graphs, branch labdev-guan/storage-nodes); check out labdev 12cefe8 to run it again.

# %% [markdown]
# # Does the qubit pi pulse see a drive-induced shift? Frequency error amplification vs pulse width
# (guan + Claude, 2026-12-10; runs in parallel with the autocal run of `20261210_autocal_0p15mA.py`, jobs interleave)
#
# Question: should the canonical autocal include frequency error amplification of the qubit pulses, or only the Ramsey
# (rest frame)? The frequency error amplification (N pairs X, -X) cancels amplitude errors and measures the tilt of the
# rotation axis. 12-10 (JOB-20261210-00557, sigma 35 ns): the optimum is +536 kHz from the Ramsey f_ge (two-level fit:
# 0.50 MHz effective detuning during the pulse); 11-24: +550 kHz, then +150-200 kHz one hour later. The three-level
# transmon model (f-level Stark shift) gives +100 kHz, scaling as 1/sigma^2 at fixed pulse area.
#
# Test: sigma = 35, 50, 70 ns. Per sigma: amplitude Rabi at f_ge -> pi gain; frequency error amplification over
# f_ge +- 1.5 MHz. Then the set again after ~30 min. Outcomes: shift ~ 1/sigma^2 and stable -> drive-induced;
# the same at every sigma -> an offset between the pulse and the frame; changes in time -> a fluctuating cause.
# Measure only: the station's multiphoton g0-e0 entry is set per job in memory and restored; no config is saved.

# %% Cell 1: queue, station pinned to the autocal ladder snapshot of 20:59 (rest-frame g0-e0)
import copy
import datetime
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from experiments import MultimodeStation
from experiments.autocal import AutocalRun, Step
from experiments.autocal._ladder import ERRAMP, erramp_pre
from experiments.autocal._qubit import AMPRABI, amprabi_pre, _amprabi_eval
from job_server import JobClient

IDS = dict(hardware_config='CFG-HW-20261210-00046', multiphoton_config='CFG-MP-20260121-00001',
           storage_man_file='CFG-M1-20261210-00005', floquet_file='CFG-FL-20261208-00250')
client = JobClient()
client.print_queue()
station = MultimodeStation(user='guan', experiment_name='261210_pulse_sigma', project='AutoCal', log_measurements=True, **IDS)
q = station.hardware_cfg.device.qubit
mp_ge = station.hardware_cfg.device.multiphoton.pi['gn-en']
F_GE = float(q.f_ge[0])
print('coupler', station.hardware_cfg.hw.yoko_coupler.current, ' f_ge', F_GE, ' mp g0-e0', mp_ge.frequency[0], mp_ge.gain[0], mp_ge.sigma[0])
OUT = Path(station.autocalib_path) / 'pulse_sigma'
OUT.mkdir(parents=True, exist_ok=True)

# %% Cell 2: one sigma: amplitude Rabi -> pi gain; frequency error amplification (measure only)
rabi_step = Step('sig.rabi', 'AmplitudeRabiExperiment', AMPRABI, lambda s: {}, None, preprocessor=amprabi_pre)
ea_step = Step('sig.ea_freq', 'ErrorAmplificationExperiment', ERRAMP, lambda s: {}, None, preprocessor=erramp_pre)
_r = AutocalRun(station, client, [], out_dir=OUT, coupler_A=None)
results = []


def measure(sigma, tag, path='multiphoton', span=1.5, step=0.05):
    """Rabi at f_ge with this sigma, then N x (X, -X) frequency scan of that pulse. Returns a record (no config change)."""
    rec = dict(sigma=sigma, tag=tag, path=path, time=datetime.datetime.now().isoformat(timespec='seconds'), f_ge=F_GE)
    runner = _r._runner(rabi_step)
    ex = runner.execute(postprocess=False, sigma_test=sigma, step=int(round(120 * 0.035 / sigma)), relax_delay=2500)
    out = _amprabi_eval('ge')(station, ex, {})
    rec.update(rabi_jobs=list(runner.last_job_ids), rabi_ok=bool(out.ok), pi_gain=int(ex.data['pi_gain_avgi']))
    print(f'[{tag}] sigma {sigma * 1e3:.0f} ns: Rabi pi gain {rec["pi_gain"]} ok={out.ok} {out.info.get("reason", "")}')
    keep_mp = (mp_ge.frequency[0], mp_ge.gain[0], mp_ge.sigma[0])
    keep_q = (q.pulses.pi_ge.gain[0], q.pulses.pi_ge.sigma[0])
    try:
        if path == 'multiphoton':
            mp_ge.frequency[0], mp_ge.gain[0], mp_ge.sigma[0] = F_GE, rec['pi_gain'], sigma
            pt = ['multiphoton', 'g0-e0', 'pi', 0]
        else:
            q.pulses.pi_ge.gain[0], q.pulses.pi_ge.sigma[0] = rec['pi_gain'], sigma
            pt = ['qubit', 'ge', 'pi', 0]
        n = int(round(2 * span / step)) + 1
        runner = _r._runner(ea_step)
        ex2 = runner.execute(postprocess=False, transition='g0-e0', parameter_to_test='frequency', pulse_type=pt,
                             start=F_GE - span, step=step, expts=n, reps=50)
        rec['ea_jobs'] = list(runner.last_job_ids)
        d = ex2.data
        rec.update(x=np.asarray(d['x_pts'], float).tolist(), N=np.asarray(d['N_pts']).tolist(), avgi=np.asarray(d['avgi'], float).tolist(),
                   Ig=float(ex2.cfg.device.readout.Ig[0]), Ie=float(ex2.cfg.device.readout.Ie[0]))
        print(f'[{tag}] sigma {sigma * 1e3:.0f} ns: EA jobs {rec["ea_jobs"]}')
    finally:
        mp_ge.frequency[0], mp_ge.gain[0], mp_ge.sigma[0] = keep_mp
        q.pulses.pi_ge.gain[0], q.pulses.pi_ge.sigma[0] = keep_q
    results.append(rec)
    (OUT / 'results.json').write_text(json.dumps(results, indent=1))
    return rec

# %% Cell 3: first set (35, 50, 70 ns; plus the qubit-pulse path at 35 ns)
for sg in (0.035, 0.05, 0.07):
    measure(sg, 'set1')
measure(0.035, 'set1', path='qubit')
print('restored:', mp_ge.frequency[0], mp_ge.gain[0], mp_ge.sigma[0], q.pulses.pi_ge.gain[0], q.pulses.pi_ge.sigma[0])

# %% Cell 4: analysis: two-level model with the matching Gaussian; fit the shift delta of the effective resonance
from scipy.linalg import expm


def pair_model(sigma, dets, Ns, nt=120):
    """P(e) after N pairs X(pi), -X(pi) of a Gaussian (4 sigma, two-level) at carrier detuning det (MHz) from the pulse's
    effective resonance; amplitude = exact pi area."""
    t = np.linspace(-2 * sigma, 2 * sigma, nt); env = np.exp(-t ** 2 / (2 * sigma ** 2)); env = (env - env[0]) / (1 - env[0])
    dt = t[1] - t[0]; a0 = 0.5 / np.trapz(env, t)
    out = np.zeros((len(Ns), len(dets)))
    for j, de in enumerate(dets):
        ua, ub = np.eye(2, dtype=complex), np.eye(2, dtype=complex)
        for e in env:
            ha = 2 * np.pi * np.array([[0, a0 * e / 2], [a0 * e / 2, -de]])
            hb = 2 * np.pi * np.array([[0, -a0 * e / 2], [-a0 * e / 2, -de]])
            ua = expm(-1j * ha * dt) @ ua; ub = expm(-1j * hb * dt) @ ub
        pair = ub @ ua
        for i, n in enumerate(Ns):
            out[i, j] = abs(np.linalg.matrix_power(pair, n)[1, 0]) ** 2
    return out


def fit_shift(rec):
    x, N = np.asarray(rec['x']), np.asarray(rec['N']); P = (np.asarray(rec['avgi']) - rec['Ig']) / (rec['Ie'] - rec['Ig'])
    grid = np.arange(-2.5, 2.5001, 0.01); M = pair_model(rec['sigma'], grid, N)
    best = None
    for dl in np.arange(-1.0, 1.0001, 0.005):
        m = np.array([np.interp(x - F_GE - dl, grid, row) for row in M])
        A = np.vstack([m.ravel(), np.ones(m.size)]).T; c, *_ = np.linalg.lstsq(A, P.ravel(), rcond=None)
        r = np.sum((A @ c - P.ravel()) ** 2)
        if best is None or r < best[0]:
            best = (r, dl, c)
    r, dl, c = best
    curv = []
    for d2 in (dl - 0.01, dl + 0.01):
        m = np.array([np.interp(x - F_GE - d2, grid, row) for row in M]); A = np.vstack([m.ravel(), np.ones(m.size)]).T
        c2, *_ = np.linalg.lstsq(A, P.ravel(), rcond=None); curv.append(np.sum((A @ c2 - P.ravel()) ** 2))
    s2 = r / (P.size - 3); k = (curv[0] + curv[1] - 2 * r) / 0.01 ** 2
    err = np.sqrt(2 * s2 / k) if k > 0 else np.nan
    return dl, err, c, P


fig, axs = plt.subplots(1, len(results), figsize=(4.2 * len(results), 4), squeeze=False)
rows = []
for ax, rec in zip(axs[0], results):
    dl, err, c, P = fit_shift(rec)
    rec['shift_MHz'], rec['shift_err_MHz'] = float(dl), float(err)
    rows.append((rec['tag'], rec['path'], rec['sigma'], rec['pi_gain'], dl, err))
    x = np.asarray(rec['x'])
    for i in range(0, len(rec['N']), 3):
        ax.plot(x - F_GE, P[i], '.', ms=3, label=f'N={rec["N"][i]}')
    ax.axvline(0, color='k', ls=':'); ax.axvline(dl, color='r', ls='--')
    ax.set_title(f'{rec["tag"]} {rec["path"]} sigma {rec["sigma"] * 1e3:.0f} ns\nshift {dl * 1e3:+.0f} +- {err * 1e3:.0f} kHz', fontsize=9)
    ax.set_xlabel('carrier - f_ge (MHz)'); ax.legend(fontsize=6)
axs[0][0].set_ylabel('P(e)')
fig.tight_layout(); fig.savefig(OUT / f'shift_vs_sigma_{len(results)}.png', dpi=90)
(OUT / 'results.json').write_text(json.dumps(results, indent=1))
print(' set   path         sigma  pi gain   shift (kHz)   x sigma^2/35^2 (kHz)   model 3-level (kHz)')
MODEL = {0.035: 109, 0.05: 53, 0.07: 27}
for tg, pa, sg, g, dl, err in rows:
    print(f' {tg:5s} {pa:11s} {sg * 1e3:4.0f}   {g:6d}   {dl * 1e3:+6.0f} +- {err * 1e3:3.0f}   {dl * 1e3 * (sg / 0.035) ** 2:+8.0f}        {MODEL.get(sg, np.nan):+6.0f}')
print(OUT / f'shift_vs_sigma_{len(results)}.png')

# %% Cell 5: second set, ~30 min after the first (same settings)
for sg in (0.035, 0.05, 0.07):
    measure(sg, 'set2')
print('restored:', mp_ge.frequency[0], mp_ge.gain[0], mp_ge.sigma[0])

# %% Cell 6: vault entry for both sets
job_ids = [j for rec in results for j in rec['rabi_jobs'] + rec.get('ea_jobs', [])]
station.log_analysis(fig, 'Drive-induced shift of the ge pi pulse vs sigma', job_ids, author='Claude', note=(
    "Frequency error amplification (N pairs of X, -X) of the ge pi pulse around the rest-frame f_ge 3563.028 (Ramsey), "
    "at sigma 35 / 50 / 70 ns; pi gain from Rabi at each sigma. A two-level fit with the same Gaussian gives the shift delta "
    "of the driven resonance.\n"
    "Set 1 (21:06): +495 +- 4 / +270 +- 7 / +150 +- 8 kHz; qubit.pulses path at 35 ns +500 +- 5 (same as the multiphoton path). "
    "Set 2 (21:32, same settings): +505 +- 6 / +275 +- 8 / +150 +- 9 kHz. Stable over 30 min.\n"
    "delta goes as about sigma^-1.7 (constant area: AC Stark ~ amplitude^2 ~ sigma^-2). It is about 5 times the 3-level "
    "transmon model (+109 / +53 / +27 kHz), so the f level alone does not explain it; the cause of the extra part is not known.\n"
    "Meaning: a frequency EA on a qubit pulse gives the driven frame, not f_ge. Keep f_ge from Ramsey (rest frame); record "
    "delta per pulse (sigma, gain) as a pulse property, not as a change to f_ge. Rest-frame pi error from delta + decay: "
    "0.86% / 0.55% / 0.37% at 35 / 50 / 70 ns."))
