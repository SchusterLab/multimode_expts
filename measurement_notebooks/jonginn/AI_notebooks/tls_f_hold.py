# ---
# jupyter:
#   jupytext:
#     formats: py:percent,ipynb
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Multimode (direct remote)
#     language: python
#     name: multimode-direct
# ---

# %% [markdown]
# # TLS check: decay of |f,n> at 0.45 mA and 0.35 mA (Claude for jonginn, 2026-12-04)
#
# The same measurement as guan's on 2026-10-28/29 and 2026-11-13: prepare |f,n> (qubit in f,
# n photons in M1), wait, then read g/e/f in one shot. With photons in M1, |f,n> decays to
# |g,n-1> (one photon is lost); the rate depends on nu_n = E(f,n) - E(g,n-1), and fits a
# resonance near 11961.4 MHz (suspected TLS). |f,0> decays only to e (the e-f T1).
#
# - Experiment: `FStateHoldExperiment` (`experiments/qsim/f_state_hold.py`). One job has the
#   g/e/f reference clouds and all (n, wait) points. Each shot goes to the nearest reference
#   cloud of the same job, so the readout phase and threshold do not enter: no single shot is
#   necessary first.
# - Copied from cell 2 of `measurement_notebooks/guan/20261113_tls_recheck.py`. Changes: two set
#   points, and waits up to 300 us (the 0.35 mA decay is slower; see below).
# - Reports: vault `Lab/guan/AGP/2026/10/2026-10-29_TLS_12GHz_report` and
#   `Lab/guan/AGP/2026/11/2026-11-13_f_state_floor_report`.
#
# ## Reference values
#
# "tau to g" is the time constant of the |f,n> -> |g,n-1> part only. The model rows use the
# 10-29 Lorentzian (nu_0 = 11961.4 MHz, FWHM 3.5 MHz, peak 0.43 /us per photon; rate of |f,n>
# = n x the rate per photon at nu_n), evaluated at the nu_n of the configs below. They are a
# model, not a measurement. All 10-29 points were on the high-frequency side of nu_0; 0.35 mA is
# farther up on that side, so it tests the tail of the line, not the peak.
#
# | row | set point | nu_1 / nu_2 (MHz) | tau to g, \|f,1> / \|f,2> (us) |
# |---|---|---|---|
# | 10-28, measured (before the cooldown) | 0.45 mA | 11963.3 / 11961.1 | 5.4 / 1.9 |
# | 11-13, measured (CFG-HW-20261112-00016) | 0.45 mA | 11967.0 / 11966.6 | 27.6 / 13.5 |
# | model, CFG-HW-20261204-00036 | 0.45 mA | 11967.1 / 11966.6 | 27 / 11.5 |
# | model, CFG-HW-20261203-00003 | 0.35 mA | 11970.3 / 11969.8 | 63 / 28 |
#
# With the e-f T1 (about 120 us) the total P(f) decay at 0.35 mA is about 41 us (|f,1>) and
# 23 us (|f,2>), so the waits go to 300 us.
#
# What the result tells:
# - 0.45 mA near 27 / 12 us: the TLS did not move since 11-13.
# - 0.35 mA near 63 / 28 us: the line has the 10-29 shape on its high side. Much faster: the line
#   is wider or moved up. Much slower: it is narrower, or not Lorentzian in the tail.
#
# ## How to run
#
# 1. Cell 1: paste your two config_dicts. The cell stops if the coupler current of a config is
#    not its label.
# 2. Cell 2: settings; it prints the time per job.
# 3. Cell 3: mock test of both configs (compiles all points; no device, no jobs).
# 4. Cell 4: the real jobs. One job per set point and repeat, about 2 min each. The worker ramps
#    the coupler to each job's set point.
# 5. Cell 5: the table of both set points.

# %% Cell 1: configs and one station per set point
import numpy as np
from slab import AttrDict

from experiments import CharacterizationRunner, MultimodeStation
from experiments.qsim.f_state_hold import FStateHoldExperiment
from job_server import JobClient

EXPERIMENT_NAME = "261204_tls_f_hold"

# ===== PASTE your config_dicts here (label: config_dict) =====
CONFIGS = {
    "0.45mA": {'hardware_config': 'CFG-HW-20261204-00036',
               'multiphoton_config': 'CFG-MP-20260121-00001',
               'man1_storage_swap': 'CFG-M1-20261204-00013',
               'floquet_storage_swap': 'CFG-FL-20261204-00030'},
    "0.35mA": {'hardware_config': 'CFG-HW-20261204-00049',
                 'multiphoton_config': 'CFG-MP-20260121-00001',
                 'man1_storage_swap': 'CFG-M1-20261203-00001',
                 'floquet_storage_swap': 'CFG-FL-20261203-00053'},
}
# =============================================================
SET_POINT_A = {"0.45mA": 0.45e-3, "0.35mA": 0.35e-3}   # the coupler current each label must have

client = JobClient()
client.print_queue()

stations = {}
for label, configs in CONFIGS.items():
    st = MultimodeStation(
        user="jonginn", experiment_name=EXPERIMENT_NAME, project="TLS", log_measurements=True,
        hardware_config=configs["hardware_config"], multiphoton_config=configs["multiphoton_config"],
        storage_man_file=configs["man1_storage_swap"], floquet_file=configs["floquet_storage_swap"],
    )
    current = float(st.hardware_cfg.hw.yoko_coupler.current)
    if abs(current - SET_POINT_A[label]) > 1e-6:
        raise ValueError(f"{label}: {configs['hardware_config']} has coupler current {current} A")
    stations[label] = st
    print(f"{label}: coupler {current * 1e3:.3f} mA, configs {configs}")

# %% Cell 2: settings and one runner per set point
# No reset with photons in M1: relax_delay 2500 us, as on 10-28 and 11-13.
# hold_waits has all of guan's points (0..60 us), so the 0.45 mA result compares directly with 11-13.
hold_defaults = AttrDict(dict(
    reps=1000, rounds=1, qubit=0, qubits=[0], relax_delay=2500,
    active_reset=False, man_reset=False, storage_reset=False,
    hold_ns=[0, 1, 2], hold_waits=[0, 2, 5, 10, 20, 40, 60, 100, 150, 200, 300],
))
runners = {
    label: CharacterizationRunner(
        station=st, ExptClass=FStateHoldExperiment, default_expt_cfg=hold_defaults,
        job_client=client, use_queue=True, show=True,
    )
    for label, st in stations.items()
}

n_points = 3 + len(hold_defaults.hold_ns) * len(hold_defaults.hold_waits)
mean_wait = np.mean(hold_defaults.hold_waits)
shot_s = (hold_defaults.relax_delay + mean_wait) * 1e-6
print(f"{n_points} points x {hold_defaults.reps} reps: about "
      f"{n_points * hold_defaults.reps * shot_s / 60:.1f} min of shots per job (plus compile time)")

# %% Cell 3: mock test of both configs (all points compile; no device, no jobs)
for label, st in stations.items():
    st.use_mock_instruments()
    try:
        runners[label].execute(overrides=[dict(reps=2)], go_kwargs=dict(analyze=True), log=False, show=False)
    finally:
        st.use_real_instruments()
    print(label, "mock ok")

# %% Cell 4: the real jobs. REPEATS > 1 alternates the set points, to see the scatter and the drift.
REPEATS = 1
results = {label: [] for label in stations}
for repeat in range(REPEATS):
    for label, runner in runners.items():
        expt = runner.execute()
        job_id = runner.last_job_ids[0] if runner.last_job_ids else ""
        results[label].append(dict(job=job_id, expt=expt, file=str(getattr(expt, "fname", ""))))
        print(f"{label} repeat {repeat}: {job_id} {getattr(expt, 'fname', '')}")

# %% Cell 5: table of both set points
# tau: the total P(f) decay. share to g: the part of the P(f) loss that appears in g.
# tau to g = tau / share: the |f,n> -> |g,n-1> part. per photon: (rate to g) / n.
print("set point  rep  job                     n   nu_n (MHz)   tau (us)        share to g   tau to g (us)   per photon (1/us)")
for label, runs in results.items():
    for repeat, run in enumerate(runs):
        d = run["expt"].data
        if "decay_rate" not in d:
            print(f"{label:9s}  {repeat:3d}  {run['job']}  no analysis keys: see the job output")
            continue
        for i, n in enumerate(d["hold_ns"]):
            rate, rate_err, rate_g = d["decay_rate"][i], d["decay_rate_err"][i], d["rate_to_g"][i]
            line = (f"{label:9s}  {repeat:3d}  {run['job']}  {n}   {d['nu'][i]:9.2f}   "
                    f"{1 / rate:6.1f} +- {rate_err / rate**2:5.1f}   {d['share_to_g'][i]:6.2f}")
            if n > 0 and rate_g > 0:
                line += f"       {1 / rate_g:7.1f}        {rate_g / n:.4f}"
            print(line)
        print(f"{'':9s}  {repeat:3d}  assignment diagonal (g, e, f): {np.diag(d['assignment_matrix']).round(3)}")

# %% jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}
