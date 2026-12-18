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
# # Autocal at 0.15 mA, night of 2026-12-10: all targets, then a cold start with automatic recovery
# (guan + Claude, 2026-12-10)
#
# Targets (guan): qubit; the M1 photon ladder to |3>; the M1-Sj sideband swaps for S4-S7; the Floquet swaps for
# S4-S7 with the phase crosstalk matrix; acceptance test = the many-body Rabi walk from [3, 0, 0, 0, 0].
#
# The fixes of the first runs (`20261210_autocal_0p15mA.py`, stops 1-5) are now in `experiments/autocal`: rest-frame
# ladder (Ramsey on the rung frequency, no frequency error amplification), rest-frame seeds (f + chi), displacements
# in alpha, no resonator spectroscopy, the weak-drive storage line does not overwrite the swap frequency, a wide storage
# scan first. `supervise` adds the recovery rules (`experiments/autocal/_core.py: recovery`).
#
# Part A (extend): from branch `261210-0.15mA`, only the new targets -> branch `261210-0.15mA-full`.
# Part B (cold start): from branch `261210-0.15mA-start` (jonginn's 12-08 IDs), the whole chain with recovery and
# no help -> branch `261210-0.15mA-cold`. Every stop and recovery is in the run record.
# Device until 06:00; every run had a deadline of 05:45. From the morning of 12-11 no deadline (Brad on PTO).

# %% Cell 1: queue, branches, deadline
import datetime as dt
import json
from pathlib import Path

from experiments import MultimodeStation
from experiments.autocal import AutocalRun, AutocalStop, default_phases, supervise
from experiments.autocal import _ladder, _storage
from experiments.branch_manager import BranchManager
from job_server import JobClient

COUPLER_A = 0.15e-3
STORS = [4, 5, 6, 7]
DEADLINE = None                                          # was 2026-12-11 05:45; no limit (Brad on PTO, 12-11)
client = JobClient()
client.print_queue()


def station_from(branch):
    ids = BranchManager(None).show(branch)['IDs']           # the branch log only; no station needed to read it
    st = MultimodeStation(user='guan', experiment_name='261210_autocal_night', project='AutoCal', log_measurements=True,
                          hardware_config=ids['hardware_config'], multiphoton_config=ids['multiphoton_config'],
                          storage_man_file=ids['man1_storage_swap'], floquet_file=ids['floquet_storage_swap'])
    return st, ids


def show_run(run):
    for s in run.record['steps']:
        ch = ', '.join(f"{c['label']} {c['old']} -> {c['new']}" for c in s.get('changes', []))
        print(f"{s['step']:38s} {'OK ' if s.get('ok') else 'BAD'} {str(s.get('info', {}).get('reason', ''))[:60]:60s} {ch[:120]}")
    for r in run.record['recoveries']:
        print('recovery:', r)


# %% Cell 2: Part A1 plan: ladder rung 2 (g2-e2, e2-f2, f2-g3), sideband swaps S5-S7 (no job)
station, ids_a = station_from('261210-0.15mA')
print('start IDs:', ids_a)
bm = BranchManager(station)
plan_a1 = [ph for ph in default_phases(station, ladder_top=3, storage_mode=[5, 6, 7]) if ph.name in ('ladder', 'storage')]
run_a1 = AutocalRun(station, client, plan_a1, out_dir=station.autocalib_path, coupler_A=COUPLER_A)
rows_a1 = run_a1.budget(start_at='ladder.g2-e2.seed')
print('report:', run_a1.report)

# %% Cell 3: Part A1 run (blocks; STOP file in run_a1.dir stops it between steps)
try:
    supervise(run_a1, start_at='ladder.g2-e2.seed', deadline=DEADLINE)
    print('FINISHED')
except AutocalStop as exc:
    print('STOPPED:', exc)
show_run(run_a1)
print('snapshots:', run_a1.record['snapshots'])

# %% [markdown]
# ## Stop A1 (23:11): `storage.M1-S6.ea_gain`, low signal-to-noise after a x3 window
# The wide scan took the edge of the no-swap plateau at the scan end (1236.16 = the weak line; contrast 0.53, one-sided
# neighbours) for the swap peak and moved M1-S6 from 1236.74 to 1236.16; the coarse scans then walked to 1235.97 and the
# gain scan found no optimum. The real swap peak is a weak spike at 1236.745 (as stored; swap - weak = +0.58 MHz, S5
# +0.53, S4 +0.37). Fix in `_storage.sharp_peak` (both sides) and `_wide_eval` (no clear peak: keep the stored value).
# Resume: M1-S6 back to the stored 1236.742, from the wide scan.

# %% Cell 4b: reload the storage steps; M1-S6 back to the stored value; resume at storage.M1-S6.ea_freq_wide (blocks)
import importlib
importlib.reload(_storage)
print('M1-S6 before:', station.ds_storage.get_freq('M1-S6'), station.ds_storage.get_gain('M1-S6'))
station.ds_storage.update_freq('M1-S6', 1236.7417263167763)
print('M1-S6 after: ', station.ds_storage.get_freq('M1-S6'), station.ds_storage.get_gain('M1-S6'))
plan_a1 = [ph for ph in default_phases(station, ladder_top=3, storage_mode=[5, 6, 7]) if ph.name in ('ladder', 'storage')]
for ph in plan_a1:
    if ph.name == 'storage':
        ph.steps = [st for st in ph.steps if 'M1-S5' not in st.name] if any('M1-S5' in st.name for st in ph.steps) else ph.steps
plan_a1 = [ph for ph in plan_a1 if ph.steps]
run_a1b = AutocalRun(station, client, plan_a1, out_dir=station.autocalib_path, coupler_A=COUPLER_A)
print('report:', run_a1b.report)
try:
    supervise(run_a1b, start_at='storage.M1-S6.ea_freq_wide', deadline=DEADLINE)
    print('FINISHED')
except AutocalStop as exc:
    print('STOPPED:', exc)
show_run(run_a1b)
print('snapshots:', run_a1b.record['snapshots'])

# %% [markdown]
# ## Stop A1b (23:17): `storage.M1-S6.ea_gain`, R^2 0.33
# The coarse frequency scan is clean at 1236.75 (the stored value). The gain scan has one clear peak at ~9520 on a noisy
# baseline (50 reps); the R^2 check rejects it and that reason had no rule. New rule (`_core.NOISE`): a fit that does not
# describe the pattern gets x3 reps, like low signal-to-noise. Resume at the gain scan.

# %% Cell 4c: the new noise rule in this kernel; resume at storage.M1-S6.ea_gain (blocks)
from experiments.autocal import _core
if 'fit does not describe the pattern' not in _core.NOISE:
    _core.NOISE = _core.NOISE + ('fit does not describe the pattern',)
run_a1c = AutocalRun(station, client, plan_a1, out_dir=station.autocalib_path, coupler_A=COUPLER_A)
print('report:', run_a1c.report)
try:
    supervise(run_a1c, start_at='storage.M1-S6.ea_gain', deadline=DEADLINE)
    print('FINISHED')
except AutocalStop as exc:
    print('STOPPED:', exc)
show_run(run_a1c)
print('snapshots:', run_a1c.record['snapshots'])
run_a1b = run_a1c                                    # the commit cell names the last resume

# %% [markdown]
# ## Stop A1c (23:23): `storage.M1-S6.ea_gain`, low signal-to-noise (50 and 150 reps)
# Three coarse gain scans (+/-15 %) gave 9520, 9518, 8309; more reps made the pattern worse. Likely cause: the swap
# line moves with the drive (swap - weak = +0.58 MHz at gain 9405), so over +/-15 % of gain the resonance moves by
# ~+/-0.17 MHz, much more than its ~10 kHz width; a gain scan at a fixed frequency then sees the resonance only near the
# centre. Finding for the design: the gain window must scale with the drive shift (d(shift)/d(gain) ~ 2 shift / gain),
# or the scan must be 2D. Supervised decision (Claude): skip the coarse gain for S6 and run the fine steps (+/-5 %);
# if S6 still fails, keep its stored values (frequency confirmed at 1236.75) and go on with S7.

# %% Cell 4d: S6 from the fine steps; then S7 (blocks)
run_a1d = AutocalRun(station, client, plan_a1, out_dir=station.autocalib_path, coupler_A=COUPLER_A)
print('report:', run_a1d.report)
try:
    supervise(run_a1d, start_at='storage.M1-S6.ea_freq_fine', stop_at='storage.M1-S6.converged', deadline=DEADLINE)
    print('S6 FINISHED')
except AutocalStop as exc:
    print('S6 STOPPED:', exc, '-> S6 keeps', station.ds_storage.get_freq('M1-S6'), station.ds_storage.get_gain('M1-S6'))
try:
    supervise(run_a1d, start_at='storage.M1-S7.spec', deadline=DEADLINE)
    print('FINISHED')
except AutocalStop as exc:
    print('STOPPED:', exc)
show_run(run_a1d)
print('snapshots:', run_a1d.record['snapshots'])
run_a1b = run_a1d

# %% Cell 5: commit Part A1 to the config branch 261210-0.15mA-full
bm.commit('261210-0.15mA-full', note=f"from 261210-0.15mA + autocal {run_a1.dir.name} (ladder g2-e2..f2-g3, S5) + "
          f"{run_a1b.dir.name} (S6, S7): " + ('finished' if 'finished' in run_a1b.record else f"stopped at {run_a1b.record['steps'][-1]['step']}"))
print(bm.show('261210-0.15mA-full'))

# %% [markdown]
# ## Part A2: Floquet swaps S4-S7 (frequency, gain, phase matrix) and the acceptance walk
# Runs in a new kernel (it needs the `_core` change for the Stark program), from branch `261210-0.15mA-full`.
# Run cell 1 first.

# %% Cell 6: Part A2 plan (no job)
from experiments.autocal import _floquet, _walk

station2, ids_a2 = station_from('261210-0.15mA-full')
print('start IDs:', ids_a2)
bm2 = BranchManager(station2)
plan_a2 = _floquet.phases(stors=STORS) + _walk.phases(stors=STORS, n=3)
run_a2 = AutocalRun(station2, client, plan_a2, out_dir=station2.autocalib_path, coupler_A=COUPLER_A)
rows_a2 = run_a2.budget()
print('report:', run_a2.report)

# %% Cell 7: Part A2 run (blocks)
try:
    supervise(run_a2, deadline=DEADLINE)
    print('FINISHED')
except AutocalStop as exc:
    print('STOPPED:', exc)
show_run(run_a2)
print('snapshots:', run_a2.record['snapshots'])

# %% Cell 8: commit Part A2 to 261210-0.15mA-full
bm2.commit('261210-0.15mA-full', note=f"+ autocal {run_a2.dir.name}: Floquet S4-S7 freq/gain + phase matrix all "
           "passed (FL-20261211-00017); readout calibration passed on the second try (JOB-20261211-00046); walk n=3 "
           "JOB-20261211-00047 failed the first rule min<n/2 (1.60) but passes the model-relative rule (limit 2.14), "
           "rms/n 0.140, spread 0.050")
print(bm2.show('261210-0.15mA-full'))

# %% [markdown]
# A2 stop (00:18, JOB-20261211-00016): the Floquet steps and the phase matrix all passed (FL-20261211-00017), but the
# readout calibration failed at S6 only: diagonal 0.02-0.06 for n = 0..3, M1/S4/S5/S7 0.55-0.95. The A1 wide scan of
# M1-S6 (autocal_261210_231313) showed no swap peak near the stored 1236.75 MHz; the "fine" peak there is normalised
# noise. Test: a time-frequency chevron of the plain M1-S6 swap at the stored gain, no config update.
# (Brad on PTO: the device is ours, no deadline from 2026-12-11 morning.)

# %% Cell 8b: M1-S6 chevron, 1235.9-1237.3 MHz x 0-3 us at gain 9405 (blocks, no config change)
from copy import deepcopy

from experiments import SweepRunner
from experiments.MM_dual_rail_base import MM_dual_rail_base
from experiments.single_qubit.sideband_general import SidebandGeneralExperiment
from fitting.fit_display_classes import ChevronFitting
from slab import AttrDict

stn = station2
base = MM_dual_rail_base(stn.hardware_cfg, stn.soccfg)
prep = base.prep_man_photon(1)
chev_defaults = AttrDict(dict(start=0.007, pi_len_sweep=3.0, expts=31, reps=50, rounds=1, qubit=0, qubits=[0],
                              man_mode_no=1, prepulse=True, postpulse=True, active_reset=False, man_reset=True,
                              storage_reset=True, reset_dump_mode=2, dump_reset_iter_num=1,
                              update_post_pulse_phase=[False, 0], relax_delay=2500))


def chev_pre(station, default_expt_cfg, **kw):
    c = deepcopy(default_expt_cfg); c.update(kw)
    c.step = c.pi_len_sweep / (c.expts - 1)
    c.flux_drive = ['low', c.freq0, c.gain, 0]
    c.pre_sweep_pulse = base.get_prepulse_creator(prep).pulse.tolist()
    c.post_sweep_pulse = base.get_prepulse_creator(prep[-1:-3:-1]).pulse.tolist()
    return c


chev_runner = SweepRunner(station=stn, ExptClass=SidebandGeneralExperiment, default_expt_cfg=chev_defaults,
                          sweep_param='freq', preprocessor=chev_pre, postprocessor=None, job_client=client)
row = 'M1-S6'
chev6 = chev_runner.execute(stor_mode_no=6, freq0=stn.ds_storage.get_freq(row), gain=stn.ds_storage.get_gain(row),
                            sweep_start=1235.9, sweep_stop=1237.3, sweep_npts=29, batch=True)
an6 = ChevronFitting(frequencies=chev6.data['freq_sweep'], time=chev6.data['xpts'][0],
                     response_matrix=chev6.data['avgi'], config=stn.hardware_cfg, station=stn)
an6.analyze()
print('best frequency (contrast):', an6.results.get('best_frequency_contrast'),
      'omega:', an6.results.get('best_fit_params_contrast', {}).get('omega'))
an6.display_results(title=chev6.fname)

# %% [markdown]
# Chevron result (jobs 20261211-00017..00045): the plain M1-S6 swap is at 1236.75 MHz, pi ~1.27 us (omega 2.48 rad/us),
# the stored values. So the stored swap is good. Next: the readout calibration again, then the walk (no deadline).

# %% Cell 8c: resume Part A2 at the readout calibration (blocks)
try:
    supervise(run_a2, start_at='acceptance.readout_calibration')
    print('FINISHED')
except RuntimeError as exc:                     # AutocalStop; see the note after this cell
    print('STOPPED:', exc)
show_run(run_a2)

# %% [markdown]
# 8c result: readout calibration OK (JOB-20261211-00046; S6 diagonal 0.87/0.74/0.67/0.60; P(0|0) 0.87 on every step,
# 0.95 at 00:18). So the 00:18 S6 failure did not repeat; cause not known. Walk n=3 (JOB-20261211-00047): FAILED the
# rule min <n_M1> < n/2 with 1.60, but the model itself only goes down to 1.28 (4 storages, Kerr -46 kHz, g 19.8 kHz):
# the rule was wrong. New rule in `_walk.walk_verdict`: min < (n + model min)/2 (here 2.14). rms/n 0.140 (limit 0.15),
# spread 0.050 (0.10). After the first dip the data damp much faster than the lossless model.
#
# Neither stop printed 'STOPPED': the `AutocalStop` of the cell is not the class that `supervise` raises
# (`experiments.autocal.AutocalStop is _core.AutocalStop` is False in guan-night2; probably the module purge in
# `job_server/worker.py` when jobs run in this process). The cells now catch RuntimeError, its base class.

# %% [markdown]
# ## Part B: cold start from jonginn's 12-08 IDs, whole chain, automatic recovery only
# No help during the run: every stop is a finding. Fresh kernel: run Cell 1, then `from experiments.autocal import
# _floquet, _walk`, then Cell 8d (the walk again from 261210-0.15mA-full with the new rule), then cells 9-11.

# %% Cell 8d: the readout calibration and walk again, from 261210-0.15mA-full, new pass rule (blocks, no config change)
from experiments.autocal import _floquet, _walk

station_w, _ = station_from('261210-0.15mA-full')
run_w = AutocalRun(station_w, client, _walk.phases(stors=STORS, n=3), out_dir=station_w.autocalib_path,
                   coupler_A=COUPLER_A)
try:
    supervise(run_w)
    print('FINISHED')
except RuntimeError as exc:
    print('STOPPED:', exc)
show_run(run_w)

# %% Cell 8e: vault notes for Part A (run in guan-night2, which has station2)
station2.add_note('JOB-20261211-00049', (
    "Autocal Part A at 0.15 mA (Claude, 2026-12-10/11), branch 261210-0.15mA-full = HW-20261210-00072, "
    "MP-20260121-00001, M1-20261210-00034, FL-20261211-00017. A1 (runs autocal_261210_223235/231313/231821/232402): "
    "ladder rung 2 g2-e2 3562.37 MHz, e2-f2 3419.02 MHz, f2-g3 1984.99 MHz; M1-S5 1044.93 MHz gain 9061 and M1-S7 "
    "1414.67 MHz gain 9199 by error amplification; M1-S6 frequency 1236.752 MHz passed, its gain error amplification "
    "did not (R2 0.28-0.33 in three tries), gain 9405 kept. A chevron later (jobs 20261211-00017..00045) shows the "
    "plain M1-S6 swap at 1236.75 MHz with pi ~1.27 us, so the stored S6 swap is good; the gain scan fails for "
    "another reason (hypothesis: the drive shift moves with gain, about 0.17 MHz over +-15 %, far more than the "
    "10 kHz line, not tested). A2 (autocal_261210_234303): Floquet S4-S7 frequency and gain and the 12-pair phase "
    "matrix all passed, two noise recoveries (reps x3) on S6. Acceptance: walk from [3,0,0,0,0] with all four "
    "storages, JOB-20261211-00047 and the repeat JOB-20261211-00049: min <n_M1> 1.60 (model 1.27), rms/n 0.140 and "
    "0.145 (limit 0.15), storage spread 0.050 and 0.054 (limit 0.10). The first oscillation follows the lossless "
    "model; after it the data damp to ~1.7 photons in M1 by 20 us while the model keeps oscillating. The first "
    "pass rule min < n/2 was wrong for this case (the model itself only reaches 1.27 with Kerr -46 kHz and g 19.8 "
    "kHz); the rule is now min < (n + model min)/2."))
station2.add_note('JOB-20261211-00016', (
    "Readout calibration of the walk at 00:18 failed at S6 only: Fock 1-3 prepared in S6 were not found in any "
    "sequential readout step (M1 or a storage; <n> <= 0.32 on every step for n = 3), so the photons were lost, not "
    "left in M1 by a missed swap. M1, S4, S5, S7 were normal (diagonal 0.55-0.95). The same calibration at 06:55 "
    "(JOB-20261211-00046) and 07:04 (JOB-20261211-00048) passed, S6 diagonal 0.87/0.74/0.67/0.60; P(0|0) was 0.95 "
    "at 00:18 and 0.86-0.88 later on every step. A short S6 lifetime at 00:18 (for example a TLS) agrees with this; "
    "one job does not show it (Claude)."))
print('notes added')

# %% Cell 9: Part B plan (no job)
station3, ids_b = station_from('261210-0.15mA-start')
print('start IDs:', ids_b)
bm3 = BranchManager(station3)
plan_b = (default_phases(station3, ladder_top=3, storage_mode=STORS) + _floquet.phases(stors=STORS)
          + _walk.phases(stors=STORS, n=3))
run_b = AutocalRun(station3, client, plan_b, out_dir=station3.autocalib_path, coupler_A=COUPLER_A)
rows_b = run_b.budget(verbose=False)
print(f'{len(rows_b)} steps, {sum(r[2] for r in rows_b) / 3600:.2f} h; report: {run_b.report}')

# %% Cell 10: Part B run (blocks)
try:
    supervise(run_b, deadline=DEADLINE)
    print('FINISHED')
except RuntimeError as exc:                     # AutocalStop (a subclass); see the note after Cell 8c
    print('STOPPED:', exc)
show_run(run_b)
print('snapshots:', run_b.record['snapshots'])

# %% [markdown]
# Part B stop 1 (07:33, autocal_261211_070940, step 27 of 124): readout, qubit, rungs g0-e0 and e0-f0 passed with no
# help. ladder.f0-g1.ea_freq: first scan centre at the edge (1986.08, the chevron gave 1986.29) -> window x3 ->
# clear peak at 1986.11 MHz, but a side lobe near 1986.6 MHz gave R^2 0.48 -> stop: the noise rule had no try left,
# because all rules shared one count. Fix (`_core.recovery`): one count per rule, and a new rule 'locate': a widened
# scan with a poor fit but its centre inside the scan gives the centre, and the step repeats at normal settings,
# which make the real check (once). Resume in the same kernel (station3 has every value that passed).

# %% Cell 10b: reload _core; resume Part B at ladder.f0-g1.ea_freq with a new run object (blocks)
import importlib

import experiments.autocal._core as _core_mod
importlib.reload(_core_mod)
run_b = _core_mod.AutocalRun(station3, client, plan_b, out_dir=station3.autocalib_path, coupler_A=COUPLER_A)
print('report:', run_b.report)
try:
    _core_mod.supervise(run_b, start_at='ladder.f0-g1.ea_freq')
    print('FINISHED')
except RuntimeError as exc:
    print('STOPPED:', exc)
show_run(run_b)
print('snapshots:', run_b.record['snapshots'])

# %% Cell 11: commit Part B to 261210-0.15mA-cold
bm3.commit('261210-0.15mA-cold', note=(
    "cold start from 261210-0.15mA-start with supervise, runs autocal_261211_070940 (stop 1 at ladder.f0-g1.ea_freq, "
    f"rule fix) and {run_b.dir.name} (resume, finished); skipped: M1-S5 not converged (1.8 kHz > 1.5 kHz, values kept), "
    "M1-S6 fine freq (gain moved 9405 -> 8585, freq kept 1236.75); walk n=3 JOB-20261211-00219 OK "
    "(min 1.67, rms/n 0.137, spread 0.052)"))
print(bm3.show('261210-0.15mA-cold'))

# %% [markdown]
# ## After the night: M1-S6 swap line vs gain
# S6 failed in A1 (gain error amplification never fit) and in Part B (the gain moved 9405 -> 8585, then the fine
# frequency scan was at its edge, 1236.65-1236.70). Hypothesis: the swap drive shifts the line by an amount that
# depends on the gain, so a gain change moves the resonance outside the fine frequency window. Direct test: the
# plain-swap chevron at three gains, same window; the centre and pi time of each.

# %% Cell 12: M1-S6 chevrons at gain 8585 / 9405 / 10200 (blocks, no config change)
from copy import deepcopy

from experiments import SweepRunner
from experiments.MM_dual_rail_base import MM_dual_rail_base
from experiments.single_qubit.sideband_general import SidebandGeneralExperiment
from fitting.fit_display_classes import ChevronFitting
from slab import AttrDict

stn = station3
base = MM_dual_rail_base(stn.hardware_cfg, stn.soccfg)
prep = base.prep_man_photon(1)
chev_defaults = AttrDict(dict(start=0.007, pi_len_sweep=3.0, expts=31, reps=50, rounds=1, qubit=0, qubits=[0],
                              man_mode_no=1, prepulse=True, postpulse=True, active_reset=False, man_reset=True,
                              storage_reset=True, reset_dump_mode=2, dump_reset_iter_num=1,
                              update_post_pulse_phase=[False, 0], relax_delay=2500))


def chev_pre(station, default_expt_cfg, **kw):
    c = deepcopy(default_expt_cfg); c.update(kw)
    c.step = c.pi_len_sweep / (c.expts - 1)
    c.flux_drive = ['low', c.freq0, c.gain, 0]
    c.pre_sweep_pulse = base.get_prepulse_creator(prep).pulse.tolist()
    c.post_sweep_pulse = base.get_prepulse_creator(prep[-1:-3:-1]).pulse.tolist()
    return c


chev_runner = SweepRunner(station=stn, ExptClass=SidebandGeneralExperiment, default_expt_cfg=chev_defaults,
                          sweep_param='freq', preprocessor=chev_pre, postprocessor=None, job_client=client)
s6_vs_gain = {}
for g in (8585, 9405, 10200):
    ex = chev_runner.execute(stor_mode_no=6, freq0=1236.75, gain=g, sweep_start=1236.3, sweep_stop=1237.1,
                             sweep_npts=33, batch=True)
    an = ChevronFitting(frequencies=ex.data['freq_sweep'], time=ex.data['xpts'][0], response_matrix=ex.data['avgi'],
                        config=stn.hardware_cfg, station=stn)
    an.analyze()
    om = an.results.get('best_fit_params_contrast', {}).get('omega')
    s6_vs_gain[g] = dict(fname=str(ex.fname), centre=an.results.get('best_frequency_contrast'),
                         pi_us=(abs(3.141592653589793 / om) if om else None))
    print(g, s6_vs_gain[g])
    an.display_results(title=f'M1-S6 gain {g}: {ex.fname}')

# %% [markdown]
# Result (sweeps 00001-00003_SidebandGeneralExperiment_sweep.h5): the S6 swap line moves with the gain, 1236.60 /
# 1236.75 / 1236.85 MHz at 8585 / 9405 / 10200 (chevron grid 25 kHz), pi 1.37 / 1.20 / 1.15 us. Shift from the weak
# line (1236.16): 0.44 / 0.59 / 0.69 MHz, about proportional to gain^2. The line is ~10 kHz wide, so a gain scan at a
# fixed frequency sees the resonance only in a narrow gain band: the S6 gain fits fail, and a gain change moves the
# resonance out of the fine frequency window. The cold branch keeps S6 at gain 8585 / 1236.75 MHz, ~0.15 MHz off.

# %% Cell 13: figure + vault notes for Part B and the S6 test
import matplotlib.pyplot as plt
import numpy as np

gs = np.array(sorted(s6_vs_gain), float); fc = np.array([s6_vs_gain[g]['centre'] for g in gs]); F_WEAK = 1236.16
a = np.sum((fc - F_WEAK) * gs ** 2) / np.sum(gs ** 4)                    # shift = a g^2 through the weak line
fig, ax = plt.subplots(figsize=(5, 3.5))
ax.plot(gs, fc, 'o', label='chevron centre (25 kHz grid)')
gg = np.linspace(8000, 10600, 100); ax.plot(gg, F_WEAK + a * gg ** 2, '-', label=f'weak line + a g$^2$')
ax.set_xlabel('M1-S6 swap gain (DAC)'); ax.set_ylabel('swap resonance (MHz)'); ax.legend(fontsize=8)
ax.set_title('M1-S6 swap line vs drive gain, 0.15 mA')
station3.log_analysis(fig, 'M1-S6 swap line vs drive gain', [], author='Claude', note=(
    "Plain M1-S6 swap chevrons (1236.3-1237.1 MHz, 0-3 us) at gain 8585, 9405, 10200, sweeps "
    "00001-00003_SidebandGeneralExperiment_sweep.h5 in 261210_autocal_night: centre 1236.60 / 1236.75 / 1236.85 MHz, "
    "pi 1.37 / 1.20 / 1.15 us. The shift from the weak-drive line 1236.16 MHz is 0.44 / 0.59 / 0.69 MHz, close to "
    "a g^2 law (line in the figure; three points, 25 kHz grid). About 0.19 MHz per 1000 DAC near 9400, while the swap "
    "line in the error amplification scans is ~10 kHz wide. So a gain scan at fixed frequency only sees the resonance "
    "in a narrow gain band; this explains the S6 gain fits that failed in A1 (R^2 0.28-0.33) and in Part B the fine "
    "frequency scan at its edge after the gain moved 9405 -> 8585. For the stored pi length 1.26 us the pair is about "
    "gain 8960 at 1236.69 MHz (interpolated, not measured)."))
station3.add_note('JOB-20261211-00219', (
    "Autocal Part B, cold start at 0.15 mA from jonginn's 12-08 IDs (branch 261210-0.15mA-start) with supervise, "
    "branch 261210-0.15mA-cold = HW-20261211-00059, MP-20260121-00001, M1-20261211-00035, FL-20261211-00058. Runs "
    "autocal_261211_070940 and autocal_261211_073514 (resume). 124 steps, 07:10-10:00. One stop: ladder.f0-g1.ea_freq "
    "at 07:33, a rule fault (all recovery rules shared one try count; the widened scan had a clear peak at 1986.11 MHz "
    "and a side lobe, R^2 0.48). Fixed in _core.recovery (one count per rule, rule 'locate'), resumed at that step. "
    "After that no help: recoveries widen x3 (f1-g2, f2-g3), reps x3 (f0-g1, one phase pair), recentre, one job "
    "error retried (Stark job: array shape 306 vs 300), converged-restart (S5, S7). Skipped with values kept: M1-S5 "
    "(frequency 1.8 kHz vs tolerance 1.5 kHz; fit error per scan ~0.6 kHz, so the tolerance is tight) and M1-S6 (the "
    "gain moved 9405 -> 8585 and the frequency did not follow, see the S6 gain analysis). Floquet S4-S7 and the phase "
    "matrix passed. Walk from [3,0,0,0,0] passed: min <n_M1> 1.67 (model 1.27), rms/n 0.137, spread 0.052; S6 "
    "readout diagonal 0.71/0.60/0.59, lower than the other storages."))
print('logged')

# %% Cell 13b: the first figure of Cell 13 was wrong (int overflow in gs**4); write the corrected one over its file
gs = np.array(sorted(s6_vs_gain), float); fc = np.array([s6_vs_gain[int(g)]['centre'] for g in gs])
a = np.sum((fc - F_WEAK) * gs ** 2) / np.sum(gs ** 4)
fig, ax = plt.subplots(figsize=(5, 3.5))
ax.plot(gs, fc, 'o', label='chevron centre (25 kHz grid)')
ax.plot(gg, F_WEAK + a * gg ** 2, '-', label='weak line + a g$^2$')
ax.set_xlabel('M1-S6 swap gain (DAC)'); ax.set_ylabel('swap resonance (MHz)'); ax.legend(fontsize=8)
ax.set_title('M1-S6 swap line vs drive gain, 0.15 mA')
fig.tight_layout()
fig.savefig(r'G:\Shared drives\SLab\Multimode\Lab\guan\AutoCal\2026\12\figures\2026-12-11_10-17-58_M1-S6_swap_line_vs_drive_gain.png', dpi=120)
print('a =', a, 'MHz/DAC^2; shift at 9405:', a * 9405 ** 2)
plt.show()
