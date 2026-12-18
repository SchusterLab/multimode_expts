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
# # Autocal at 0.15 mA: first device run of `experiments/autocal` since 2026-10-20
# (guan + Claude, 2026-12-10)
#
# Goal: check that the automated calibration (`AutocalRun`, `docs/autocal.md`) still works on the device after the
# 12-09 changes (uv, runtime paths, board service), and see where it fails. No error handling is added in advance.
#
# Start point: jonginn's 0.15 mA bring-up of 2026-12-08 (vault: `Jonginn/.../20261208 After cooldown.md`, last IDs).
# Plan: `default_phases` = readout -> qubit -> ladder (to |2>) -> manipulate -> storage (M1-S4 only).
# Config rules: snapshots are `update_main=False`; the main pointer is not used. The result goes to the config
# branch `261210-0.15mA` (start point: `261210-0.15mA-start`).

# %% Cell 1: queue, station pinned to the 12-08 configs at 0.15 mA
from pathlib import Path

from experiments import MultimodeStation
from experiments.autocal import AutocalRun, AutocalStop, default_phases
from experiments.branch_manager import BranchManager
from job_server import JobClient

COUPLER_A = 0.15e-3
START_IDS = dict(hardware_config='CFG-HW-20261208-00110', multiphoton_config='CFG-MP-20260121-00001',
                 storage_man_file='CFG-M1-20261208-00112', floquet_file='CFG-FL-20261208-00250')

client = JobClient()
client.print_queue()
station = MultimodeStation(user='guan', experiment_name='261210_autocal_0p15mA', project='AutoCal',
                           log_measurements=True, **START_IDS)
print('coupler current in config:', station.hardware_cfg.hw.yoko_coupler.current)
bm = BranchManager(station)

# %% Cell 2: start branch (the 12-08 state, unchanged)
bm.commit('261210-0.15mA-start', note="jonginn's 0.15 mA bring-up of 12-08 (last IDs of the 20261208 After cooldown note); "
          'start point of the autocal run')
print(bm.show('261210-0.15mA-start'))

# %% Cell 3: the plan and the time estimate (no job)
plan = default_phases(station)
dry = AutocalRun(station, client, plan, out_dir=station.autocalib_path, coupler_A=COUPLER_A)
rows = dry.budget()

# %% Cell 4: mock check of every acquisition step (flat data: each check must reject; a code error shows as 'error')
station.use_mock_instruments()
mock_dir = Path(station.autocalib_path) / 'mock_check'
mock_result = {}
try:
    for ph in default_phases(station):
        for st in ph.steps:
            if st.expt is None:
                continue
            r = AutocalRun(station, None, default_phases(station), out_dir=mock_dir, coupler_A=COUPLER_A, log=False)
            try:
                r.run(start_at=st.name, stop_at=st.name)
                mock_result[st.name] = 'passed on flat data (?)'
            except AutocalStop:
                rec = r.record['steps'][-1]
                mock_result[st.name] = ('ERROR ' + rec['error']) if 'error' in rec else 'rejected: ' + str(rec.get('info', {}).get('reason'))
finally:
    station.use_real_instruments()
for k, v in mock_result.items():
    print(f'{k:40s} {v}')
print('code errors:', [k for k, v in mock_result.items() if v.startswith('ERROR')])

# %% Cell 5: the real run (blocks for the whole run; STOP file in run.dir stops it between steps)
run = AutocalRun(station, client, default_phases(station), out_dir=station.autocalib_path, coupler_A=COUPLER_A)
print('report:', run.report)
try:
    run.run()
    print('FINISHED')
except AutocalStop as exc:
    print('STOPPED:', exc)
print('snapshots:', run.record['snapshots'])

# %% Cell 6: commit the result to the config branch (all four configs of the station now)
bm.commit('261210-0.15mA', note=f'autocal run {run.dir.name}: '
          + ('finished' if 'finished' in run.record else f"stopped at {run.record['steps'][-1]['step']}"))
print(bm.show('261210-0.15mA'))

# %% [markdown]
# ## Stop 1 (19:03): `ladder.g0-e0.ea_hpi_freq`, "center at the edge"
# The pi/2 g0-e0 frequency in the config is 3566.288 MHz, unchanged since CFG-HW-20261102-00005 (0.25 mA); every
# later config copied it. f_ge = 3563.02 now. In October the pi/2 was f_ge + 0.2 MHz. The +-1 MHz scan around
# 3566.29 shows only a rising flank to 3567.26. Direct test: the same error amplification over f_ge +- 6 MHz.
# Measure only: the outcome is not applied.

# %% Cell 7: wide pi/2 g0-e0 frequency scan (diagnostic, no config change)
import matplotlib.pyplot as plt
from experiments.autocal import Step
from experiments.autocal._ladder import ERRAMP, erramp_pre, _ea_eval

F0 = float(station.hardware_cfg.device.qubit.f_ge[0])
wide = Step('diag.g0-e0.hpi_freq_wide', 'ErrorAmplificationExperiment', ERRAMP,
            lambda s: dict(transition='g0-e0', parameter_to_test='frequency', step=0.2, start=F0 - 6, expts=60,
                           pulse_type=['multiphoton', 'g0-e0', 'hpi', 0]),
            _ea_eval('g0-e0', 'hpi', 'frequency'), preprocessor=erramp_pre)
diag = AutocalRun(station, client, [], out_dir=Path(station.autocalib_path) / 'diag', coupler_A=COUPLER_A)
kw = wide.kwargs(station)
runner = diag._runner(wide)
expt_wide = runner.execute(postprocess=False, **kw)
print('jobs:', runner.last_job_ids)
out_wide = st_out = wide.evaluate(station, expt_wide, kw)          # Outcome only; changes are NOT set
print('ok:', out_wide.ok, out_wide.info)
fig, ax = plt.subplots(figsize=(8, 5))
if out_wide.plot is not None:
    out_wide.plot(ax)
for f, lab in ((F0, 'f_ge'), (3566.288, 'stored pi/2'), (float(station.hardware_cfg.device.multiphoton.pi['gn-en'].frequency[0]), 'pi (tonight)')):
    ax.axvline(f, ls=':', color='k'); ax.text(f, 0.02, lab, rotation=90)
ax.set_title('pi/2 g0-e0 error amplification, f_ge +- 6 MHz')
fig.savefig(diag.dir / 'hpi_freq_wide.png', dpi=90)
print(diag.dir / 'hpi_freq_wide.png')

# %% [markdown]
# ## Wide scan result and the EF line split
# Wide pi/2 scan (JOB-20261210-00560): the metric is ~0 over f_ge +- 2.5 MHz, with side peaks at about -4 and +4.5 MHz and
# one high point next to f_ge (the true peak is narrower than the 0.2 MHz step). The stored 3566.288 MHz (11-02) is the
# upper side peak. The seed rule adds the start-of-run pi/2 - pi offset (+3.27 MHz), so it keeps the side peak.
#
# EF Ramsey (JOB-20261210-00554): two lines, split 10.6 +- 1.3 kHz, weights 0.52 / 0.48; ge has one line. Charge parity
# (transmon model, EJ/EC = 100) gives at most 0.16 kHz: ruled out. Shots in a row (2.6 ms apart) correlate only at the
# delays where the two lines give different signals (lag 1: 0.19, lag 2: 0.11; control 0.01): a two-state switch with a
# correlation time of ~5 ms. Cell 8: a dedicated test (consecutive shots at fixed delays), f_ef pinned to the 00554 value
# so that the phases are the same (sensitive delay 41 us: p = 0.85 vs 0.23; control 5 us: both 0.10).

# %% Cell 8: EF line switching test (measure only)
import numpy as np
from experiments.autocal._qubit import EFRAMSEY, ramsey_pre

F_EF_00554 = 3419.6091571777906
st_ef = Step('diag.ef_switch', 'RamseyExperiment', EFRAMSEY, lambda s: {}, None, preprocessor=ramsey_pre)
r8 = AutocalRun(station, client, [], out_dir=Path(station.autocalib_path) / 'diag', coupler_A=COUPLER_A)
q = station.hardware_cfg.device.qubit
f_ef_now = float(q.f_ef[0])
ef_jobs = {}
try:
    q.f_ef[0] = F_EF_00554
    for name, kw in (('sensitive', dict(start=36.01, step=1.0, expts=11, reps=2000)),
                     ('control', dict(start=5.01, step=1.0, expts=1, reps=5000))):
        runner = r8._runner(st_ef)
        ef_jobs[name] = (runner.execute(postprocess=False, ramsey_freq=0.1, relax_delay=2500, **kw), list(runner.last_job_ids))
        print(name, ef_jobs[name][1])
finally:
    q.f_ef[0] = f_ef_now
print('f_ef restored:', q.f_ef[0])

# %% Cell 8b: autocorrelation of consecutive shots at each delay
def shot_acf(b, kmax):
    y = b - b.mean(); v = np.var(b)
    return np.array([np.mean(y[:-k] * y[k:]) / v for k in range(1, kmax + 1)])

DT_MS = (2500 + 100) / 1000          # shot spacing (relax delay + sequence), approximate
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for name, (e, jobs) in ef_jobs.items():
    d, c = e.data, e.cfg
    x = np.atleast_1d(d['xpts']); nr = int(c.expt.reps); thr = float(c.device.readout.threshold[0])
    B = (np.asarray(d['idata']).reshape(len(x), nr) > thr).astype(float)
    for i, t in enumerate(x):
        a = shot_acf(B[i], 200)
        ax[0].plot(np.arange(1, 201) * DT_MS, a, label=f'{name} {t:.0f} us, p={B[i].mean():.2f}')
        print(f'{name:9s} t={t:5.1f} us  p={B[i].mean():.3f}  acf lag1..5 = {np.round(a[:5], 3)}')
    ax[1].plot(x, B.mean(1), 'o-', label=name)
ax[0].set_xscale('log'); ax[0].axhline(0, color='k', lw=0.5); ax[0].set_xlabel('lag (ms)'); ax[0].set_ylabel('shot autocorrelation')
ax[0].legend(fontsize=6); ax[1].set_xlabel('delay (us)'); ax[1].set_ylabel('P(above threshold)'); ax[1].legend()
fig.tight_layout(); fig.savefig(r8.dir / 'ef_switch_acf.png', dpi=90); print(r8.dir / 'ef_switch_acf.png')

# %% [markdown]
# ## Resume the autocal run from the ladder (guan 12-10)
# - Rest frame on the qubit rungs: the pulses use the Ramsey frequency (as `qubit.f_ge` does), not the driven-frame
#   (error-amplification) frequency. Ladder with `bare_frame=True` (Ramsey and amplitude Rabi per rung) and without the
#   qubit-rung frequency error amplification; the gain error amplification stays.
# - pi and pi/2 g0-e0 start at f_ge; the pi gain goes back to the 12-08 value (9289 was measured at the driven frame).
# - Reference table (seed offsets): the 12-08 table with pi/2 g0-e0 = pi g0-e0 (the 11-02 pi/2 value is a side peak).
# - No resonator spectroscopy: readout was done at 18:52 tonight.

# %% Cell 9: resume plan (no job)
import yaml
from job_server.runtime_paths import config_archive

ref = yaml.safe_load(open(config_archive() / 'hardware_config' / 'CFG-HW-20261208-00110.yml'))['device']['multiphoton']
ref['hpi']['gn-en']['frequency'][0] = ref['pi']['gn-en']['frequency'][0]
mpt = station.hardware_cfg.device.multiphoton
f_ge = float(station.hardware_cfg.device.qubit.f_ge[0])
print('before: pi', mpt.pi['gn-en'].frequency[0], mpt.pi['gn-en'].gain[0], ' hpi', mpt.hpi['gn-en'].frequency[0], mpt.hpi['gn-en'].gain[0])
mpt.pi['gn-en'].frequency[0] = f_ge
mpt.hpi['gn-en'].frequency[0] = f_ge
mpt.pi['gn-en'].gain[0] = int(ref['pi']['gn-en']['gain'][0])
print('after:  pi', mpt.pi['gn-en'].frequency[0], mpt.pi['gn-en'].gain[0], ' hpi', mpt.hpi['gn-en'].frequency[0], mpt.hpi['gn-en'].gain[0])

plan2 = [ph for ph in default_phases(station, ladder_bare_frame=True, ladder_reference=ref) if ph.name != 'readout']
for ph in plan2:
    if ph.name == 'ladder':
        ph.steps = [s for s in ph.steps if not s.name.endswith(('.ea_pi_freq', '.ea_hpi_freq'))]
run2 = AutocalRun(station, client, plan2, out_dir=station.autocalib_path, coupler_A=COUPLER_A)
rows2 = run2.budget(start_at='ladder.g0-e0.seed')

# %% Cell 10: resumed run (blocks; STOP file in run2.dir stops it between steps)
print('report:', run2.report)
try:
    run2.run(start_at='ladder.g0-e0.seed')
    print('FINISHED')
except AutocalStop as exc:
    print('STOPPED:', exc)
print('snapshots:', run2.record['snapshots'])

# %% Cell 11: commit the result to the config branch
bm.commit('261210-0.15mA', note=f'autocal {run.dir.name} (readout, qubit) + {run2.dir.name} (ladder on): '
          + ('finished' if 'finished' in run2.record else f"stopped at {run2.record['steps'][-1]['step']}"))
print(bm.show('261210-0.15mA'))

# %% [markdown]
# Cell 8 result: the control job (expts=1) failed in the worker analysis (the Ramsey fit needs >= 2 points). The ef
# delays 36-46 us: lag-1 correlation 0.04-0.11 at every delay (mean ~0.07; noise 0.022 per value), gone by ~10-20 ms.
# Cell 8c: controls with the same shot timing: ef at 5 and 6 us (both lines give the same signal), and ge at 36-46 us.

# %% Cell 8c: controls (measure only)
from experiments.autocal._qubit import GERAMSEY

st_ge = Step('diag.ge_switch', 'RamseyExperiment', GERAMSEY, lambda s: {}, None, preprocessor=ramsey_pre)
try:
    q.f_ef[0] = F_EF_00554
    runner = r8._runner(st_ef)
    ef_jobs['control'] = (runner.execute(postprocess=False, ramsey_freq=0.1, relax_delay=2500, start=5.01, step=1.0, expts=2,
                                         reps=5000), list(runner.last_job_ids))
    print('ef control', ef_jobs['control'][1])
finally:
    q.f_ef[0] = f_ef_now
runner = r8._runner(st_ge)
ef_jobs['ge'] = (runner.execute(postprocess=False, ramsey_freq=0.1, relax_delay=2500, start=36.01, step=1.0, expts=11, reps=2000),
                 list(runner.last_job_ids))
print('ge', ef_jobs['ge'][1], ' f_ef', q.f_ef[0])

# %% [markdown]
# ## Stop 2 (20:21): `ladder.e0-f0.ea_pi_gain`, low signal-to-noise; the cause is the step before it
# The e0-f0 amplitude Rabi gave pi gain 9283 (= the ge pi gain; it was 7632 = qubit pi_ef). Cause: RamseyProgram and
# AmplitudeRabiProgram drive f_ge unless `checkEF` or `user_defined_freq[0]` is set (t2_ramsey.py:50-82,
# amplitude_rabi.py:38-44); `transition` is not read. The ladder preprocessors set checkEF=False and leave
# user_defined_freq off, so on e0-f0 the "Ramsey" and "Rabi" were ge experiments from |e> (and on g1-e1 they would drive
# the bare f_ge). g0-e0 is right (its table frequency is f_ge). seb's 10-19 runs did not use these steps (bare_frame off).
# Fix here (script only): the swept pulse at the rung's table frequency; Ramsey pi/2 = half the rung's pi gain, pi sigma.
# Reset e0-f0 to f_ef (the e0-f0 Ramsey wrote f_ef + a ge detuning); the seed resets the gain (> 10 % from pi_ef).

# %% Cell 12: rung preprocessors with the rung frequency; reset e0-f0; plan from ladder.e0-f0.seed (no job)
from experiments.autocal import _ladder


def _rung_pulse(station, tr):
    t = _ladder.mp(station, 'pi')[_ladder.key_of(tr)]; n = int(tr[1])
    return float(t['frequency'][n]), int(t['gain'][n]), float(t['sigma'][n])


def rung_amprabi_pre(station, defaults, **kw):
    cfg = _ladder.amprabi_pre(station, defaults, **kw)
    f, g, s = _rung_pulse(station, cfg.transition)
    cfg.user_defined_freq = [True, f]; cfg.sigma_test = s
    return cfg


def rung_ramsey_pre(station, defaults, **kw):
    cfg = _ladder.ramsey_pre(station, defaults, **kw)
    f, g, s = _rung_pulse(station, cfg.transition)
    cfg.user_defined_freq = [True, f, g // 2, s]
    return cfg


en = mpt.pi['en-fn']
print('e0-f0 before:', en.frequency[0], en.gain[0])
en.frequency[0] = float(station.hardware_cfg.device.qubit.f_ef[0])
print('e0-f0 after: ', en.frequency[0], en.gain[0], '(gain: the seed sets it)')
for ph in plan2:
    for st in ph.steps:
        if ph.name == 'ladder' and st.name.endswith('.amprabi'):
            st.preprocessor = rung_amprabi_pre
        elif ph.name == 'ladder' and st.name.endswith('.ramsey'):
            st.preprocessor = rung_ramsey_pre
run3 = AutocalRun(station, client, plan2, out_dir=station.autocalib_path, coupler_A=COUPLER_A)
for ph, st in run3.steps(start_at='ladder.e0-f0.seed'):
    if st.name.endswith(('.ramsey', '.amprabi')):
        _, cfg, _ = run3.build(st)
        print(f'{st.name:24s} user_defined_freq={list(cfg.user_defined_freq)}  pre={len(cfg.pre_sweep_pulse or [])} post={len(cfg.post_sweep_pulse or [])}')
rows3 = run3.budget(start_at='ladder.e0-f0.seed', verbose=False)
print(f'{len(rows3)} steps, {sum(r[2] for r in rows3) / 3600:.2f} h')

# %% Cell 13: resumed run from ladder.e0-f0.seed (blocks)
print('report:', run3.report)
try:
    run3.run(start_at='ladder.e0-f0.seed')
    print('FINISHED')
except AutocalStop as exc:
    print('STOPPED:', exc)
print('snapshots:', run3.record['snapshots'])

# %% Cell 14: commit the result to the config branch
bm.commit('261210-0.15mA', note=f'autocal {run.dir.name} (readout, qubit) + {run2.dir.name} (g0-e0) + {run3.dir.name} (from e0-f0): '
          + ('finished' if 'finished' in run3.record else f"stopped at {run3.record['steps'][-1]['step']}"))
print(bm.show('261210-0.15mA'))

# %% [markdown]
# ## Stop 3 (20:37): `ladder.g1-e1.ramsey`, "detuning too large"
# Clean fringe (snr 17): 0.715 MHz at ramsey_freq 0.2 -> g1-e1 at 3562.735 MHz. f_ge + chi_ge (-0.3175, config) = 3562.71.
# The seed (3563.25) is g0-e0 + the 12-08 offset; jonginn's g1-e1 entry is driven-frame (3562.71 + 0.53), his g0-e0 entry
# a copy of f_ge (rest frame), so the offset mixes the two frames. Start g1-e1 at f(g0-e0) + chi_ge; resume at its Ramsey.

# %% Cell 15: g1-e1 start value from chi_ge; resume at ladder.g1-e1.ramsey (blocks)
chi_ge = float(station.hardware_cfg.device.manipulate.chi_ge[0])
gn = mpt.pi['gn-en']
print('g1-e1 before:', gn.frequency[1], ' after:', gn.frequency[0] + chi_ge)
gn.frequency[1] = float(gn.frequency[0] + chi_ge)
run4 = AutocalRun(station, client, plan2, out_dir=station.autocalib_path, coupler_A=COUPLER_A)
print('report:', run4.report)
try:
    run4.run(start_at='ladder.g1-e1.ramsey')
    print('FINISHED')
except AutocalStop as exc:
    print('STOPPED:', exc)
print('snapshots:', run4.record['snapshots'])

# %% [markdown]
# ## Stop 4 (21:01): `manipulate.cavity_ramsey`, low signal-to-noise
# The ladder passed to |2> (g1-e1 3562.70 = f_ge + chi_ge; e1-f1 3419.32 = f_ef + chi_ef). The cavity Ramsey shows narrow
# revival peaks every 0.3225 us (3.10 MHz: delta -0.10 MHz, the fit has it), not a sine: the displacement is large. The step
# has a fixed gain 1500 (October: displace_sigma 12.5 ns, gain_to_alpha 2.56e-4 -> alpha 0.38). Now displace_sigma 50 ns and
# gain_to_alpha 9.5e-4 -> alpha 1.43 (|alpha|^2 2.0; the peak shape gives ~1.7). The gain-to-alpha grid (0..4480) has the same
# scale problem (alpha up to 4.3). Fix: scale both gains by 2.56e-4 / gain_to_alpha (the October alpha values).

# %% Cell 16: displacement gains scaled to the current gain_to_alpha; resume at manipulate.cavity_ramsey (blocks)
from experiments.autocal import _manipulate

G2A_OCT = 2.557663540761793e-4
g2a = float(station.hardware_cfg.device.manipulate.gain_to_alpha[0])
ratio = G2A_OCT / g2a
for ph in plan2:
    for st in ph.steps:
        if st.name == 'manipulate.cavity_ramsey':
            _kw0 = st.kwargs
            def _cav_kw(s, _kw0=_kw0):
                kw = _kw0(s); u = list(kw['user_defined_pulse']); u[2] = int(round(1500 * ratio)); kw['user_defined_pulse'] = u
                return kw
            st.kwargs = _cav_kw
        elif st.name == 'manipulate.gain_to_alpha':
            _kw1 = st.kwargs
            def _g2a_kw(s, _kw1=_kw1):
                kw = _kw1(s); kw['step'] = int(round(_manipulate.G2A_STEP * ratio)); return kw
            st.kwargs = _g2a_kw
print(f'ratio {ratio:.3f}: cavity Ramsey gain {int(round(1500 * ratio))} (alpha {1500 * ratio * g2a:.2f}); '
      f'gain-to-alpha step {int(round(_manipulate.G2A_STEP * ratio))} (max gain {int(round(_manipulate.G2A_STEP * ratio)) * (_manipulate.G2A_PTS - 1)}, '
      f'alpha {int(round(_manipulate.G2A_STEP * ratio)) * (_manipulate.G2A_PTS - 1) * g2a:.2f})')
run5 = AutocalRun(station, client, plan2, out_dir=station.autocalib_path, coupler_A=COUPLER_A)
print('report:', run5.report)
try:
    run5.run(start_at='manipulate.cavity_ramsey')
    print('FINISHED')
except AutocalStop as exc:
    print('STOPPED:', exc)
print('snapshots:', run5.record['snapshots'])

# %% [markdown]
# ## Stop 5 (21:18): `storage.M1-S4.ea_freq_coarse`, "symmetry centre at the edge"
# Manipulate passed (cavity Ramsey 4992.57; active-reset single shot 0.998 / 0.984; gain_to_alpha 9.82e-4, alpha_scale 0.939).
# M1-S4 spectroscopy (gain 1000, 5 us): narrow line at 868.295 (47 kHz wide, ~1-2 points in the dip at a 0.08 MHz step).
# The coarse swap scan at the stored gain 9073 (868.145-868.445) rises to its low edge: optimum < 868.15. jonginn's 12-08
# value 868.674 is above the line. Diagnostic: the same swap error amplification over 867.6-868.9 (131 points), measure only.

# %% Cell 17: wide M1-S4 swap frequency scan (diagnostic, no config change)
st_c = next(s for ph in plan2 for s in ph.steps if s.name == 'storage.M1-S4.ea_freq_coarse')
kw = st_c.kwargs(station)
kw.update(start=867.6, step=0.01, span=1.3)
runner = run5._runner(st_c)
_kwr = {k: v for k, v in kw.items() if k != 'span'}
ex_s4 = runner.execute(postprocess=False, expts=131, **_kwr)
print('jobs', runner.last_job_ids)
d = ex_s4.data
if 'prod_avgi' not in d:
    try:
        ex_s4.analyze(data=d, periodic=False)
    except Exception as exc:
        print('analyze failed:', exc); d['prod_avgi'] = np.zeros(len(d['x_pts']))
x, N, I = np.asarray(d['x_pts'], float), np.asarray(d['N_pts']), np.asarray(d['avgi'], float)
P = (I - float(ex_s4.cfg.device.readout.Ig[0])) / (float(ex_s4.cfg.device.readout.Ie[0]) - float(ex_s4.cfg.device.readout.Ig[0]))
fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
for i in range(len(N)):
    ax[0].plot(x, P[i], '.-', lw=0.6, ms=2, label=f'N={N[i]}')
ax[1].plot(x, np.asarray(d['prod_avgi'], float), 'k.-')
for a in ax:
    for f, lab, c in ((868.295, 'spec (gain 1000)', 'g'), (868.674, 'jonginn 12-08', 'r'), (868.135, 'coarse fit', 'b')):
        a.axvline(f, color=c, ls=':'); 
ax[0].legend(fontsize=6, ncol=3); ax[0].set_ylabel('P(e)'); ax[1].set_ylabel('product'); ax[1].set_xlabel('M1-S4 frequency (MHz)')
ax[0].set_title(f'M1-S4 swap error amplification, gain {station.ds_storage.get_gain("M1-S4")}, pi {station.ds_storage.get_pi("M1-S4")} us')
fig.tight_layout(); p = Path(station.autocalib_path) / 'diag' / 'm1s4_wide.png'; fig.savefig(p, dpi=90); print(p)

# %% [markdown]
# Cell 17 result (JOB-20261210-00627): a sharp product peak at ~868.66 (0.97) = jonginn's 868.674. The broad hump at
# 867.7-868.1 is the no-swap region: off resonance nothing swaps, and the readout of "no swap" equals "perfect swaps" in this
# sequence (P(e) flat 0.8-1 in every row). The spectroscopy (gain 1000) finds the weak-drive line 868.295; at the swap gain
# 9073 the sideband is +0.37 MHz higher (drive-induced shift). The spec step wrote the weak-drive value into the swap
# frequency, so the +-0.15 MHz coarse window missed the peak and ran into the plateau. Fix: back to 868.674; resume there.

# %% Cell 18: M1-S4 swap frequency back to the 12-08 value; resume at storage.M1-S4.ea_freq_coarse (blocks)
print('M1-S4 freq before:', station.ds_storage.get_freq('M1-S4'))
station.ds_storage.update_freq('M1-S4', 868.6735985499945)
print('M1-S4 freq after: ', station.ds_storage.get_freq('M1-S4'))
run6 = AutocalRun(station, client, plan2, out_dir=station.autocalib_path, coupler_A=COUPLER_A)
print('report:', run6.report)
try:
    run6.run(start_at='storage.M1-S4.ea_freq_coarse')
    print('FINISHED')
except AutocalStop as exc:
    print('STOPPED:', exc)
print('snapshots:', run6.record['snapshots'])

# %% Cell 19: commit the finished calibration to the config branch
bm.commit('261210-0.15mA', note=f'autocal finished in 6 runs: {run.dir.name} (readout, qubit), {run2.dir.name} (g0-e0), '
          f'{run3.dir.name} (e0-f0 to f0-g1), {run4.dir.name} (g1-e1 to parity), {run5.dir.name} (cavity, M1-S4 spec), '
          f'{run6.dir.name} (M1-S4 swap). Rest-frame qubit rungs; fixes in this script only.')
print(bm.show('261210-0.15mA'))

# %% Cell 20: vault notes (autocal summary under the last storage job; EF switching under its last test job)
station.add_note('JOB-20261210-00636', author='Claude', text=(
    "Autocal at 0.15 mA finished. Config branch **261210-0.15mA**: HW-20261210-00051, MP-20260121-00001, "
    "M1-20261210-00012, FL-20261208-00250 (start point: branch 261210-0.15mA-start = jonginn's 12-08 IDs).\n"
    "Six runs (script `measurement_notebooks/guan/20261210_autocal_0p15mA.py`, cells 5-18), jobs 00544-00636. "
    "Qubit: f_ge 3563.028 (Ramsey, rest frame), f_ef 3419.60, T1 329 us, T1_ef 131 us, readout phase 182.\n"
    "Ladder (rest-frame Ramsey for the qubit rungs, gain by Rabi + EA): g0-e0 pi 9263 / hpi 7733; e0-f0 3419.62, 7559; "
    "f0-g1 1986.22 MHz, 0.5035 us; g1-e1 3562.70, 9218; e1-f1 3419.32, 7577; f1-g2 1985.66 MHz, 0.359 us.\n"
    "Manipulate: revival 1.365 us, M1 4992.57 (cavity Ramsey), gain_to_alpha 9.82e-4, alpha_scale 0.939, "
    "parity single shot 0.998 / 0.984. M1-S4 swap 868.656 MHz, gain 9034 (EA, converged).\n"
    "Fixes made in the script only (not in repo code): no readout res_spec update; hpi g0-e0 seed = pi freq (the stored "
    "3566.29 was a side peak); ladder Ramsey/Rabi drive the rung frequency (the code drove f_ge on every rung); "
    "g1-e1 seed = f_ge + chi_ge; cavity Ramsey and gain_to_alpha gains scaled to the current displacement; "
    "M1-S4 reset to 868.674 after the weak-drive spec (868.295) moved it off the driven swap line."))
station.add_note('JOB-20261210-00564', author='Claude', text=(
    "EF Ramsey beating (JOB-00554): two lines 10.6 +- 1.3 kHz apart, weights 0.52 / 0.48, T2_ef 108 us each. "
    "ge Ramsey has one line (T2 270 us). Charge parity ruled out (EJ/EC ~ 100 gives <= 0.16 kHz on ef).\n"
    "Shot-to-shot test (consecutive shots at one delay): ef at 36-46 us (JOB-00561) lag-1 correlation 0.068 +- 0.007; "
    "ef at 5-6 us (JOB-00563) 0.011; ge at the same timing (JOB-00564) 0.005. So the f level switches between two "
    "states with a correlation time of about 5 ms; e is not affected. TLS-like, not proven. Next: split vs time and vs fridge temperature."))
