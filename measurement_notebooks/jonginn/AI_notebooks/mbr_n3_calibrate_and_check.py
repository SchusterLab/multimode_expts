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
# # N=1 check, then N=3: phase calibration and zero-disorder tomography
#
# Made on 2026-12-03 from two of jonginn's notebooks, so that one "Run All"
# after the autocalibration does all of it. Changed on 2026-12-04: the modes
# are [2, 4, 5, 7] (S6 out), an N=1 check runs first, and every save adds the
# time of the save to the name (`fresh_tag()`).
#
# - **Part 1, N=1** (about 0.8 h):
#   - N=1 StarkCal over the modes (5 jobs): `../ManybodyRamsey/mbr.py`,
#     "Run a new calibration", with N=1.
#   - `../ManybodyRamsey/mbr_tomography.py` 8-1 to 8-4: M_q at q = 0, 10, 20
#     (5 jobs each) and the shared-step fit.
#   - A gate: if the N=1 check is bad, Run All stops with an error before
#     part 2. The N=1 data sets are saved first.
# - **Part 2, N=3** (about 6.3 h):
#   - N=3 StarkCal (35 jobs): `mbr.py`, "Run a new calibration".
#   - `mbr_tomography.py` 9-1 to 9-4b (zero-disorder check: M_0, M_10 and
#     M_20, 35 jobs each) and the two display cells after 9-4b.
#
# Not here: the disorder ensemble (9-5, 9-6) and the other sections of `mbr.py`.
#
# **How to run:** paste the `config_dict` from Autocalibrate into the
# "PASTE" cell, then Run All. Nothing else to change.
#
# Changes from the source cells (the rest is copied as it was):
#
# - One station for all parts: `experiment_name="261130_tomography_revist"`.
# - Every data set name starts with `fresh_tag()`: `run_tag` (the time of the
#   station cell) plus the time of the save. `save()` refuses a name that
#   exists, so with this a cell can run again. The calibration names get the
#   modes from `campaign.modes`.
# - Part 1: `hamtom_calibration` is the N=1 StarkCal set that this run saves
#   (the source loads the 12-01 set). The parts are saved as
#   `{fresh_tag}_n1_check_q{q}`, the tomography as `{fresh_tag}_n1_check`.
# - 9-1: `dis_calibration_manifest` is the manifest that part 2 saved, and
#   `dis_deadline` is 6.5 h after the cell runs. Only a print in 9-3 uses the
#   deadline; no cell here stops at it.
# - The two display cells after 9-4b do not fall back to the 12-01 manifest.
# - Reps: N=1 1000 everywhere (as in the sources). N=3: StarkCal 500 (was
#   1000), M_0 1000, M_10 and M_20 550 (were 500). Why: at 1000 reps the 12-01
#   N=3 StarkCal had a phase error of 0.03 deg/cycle median (0.26 kHz; worst
#   state 1.4 kHz). At 500 reps that is about 0.4 kHz median, far below the
#   tomography noise (about 3 kHz at 500 reps).
#
# Time: part 2 took 6.3 h on 2026-12-03/04 with the same reps (StarkCal 2.4 h,
# M_0 1.7 h, M_10 1.1 h, M_20 1.2 h). Part 1 is an estimate from the time per
# shot of that run: StarkCal about 0.65 h, the three M_q about 0.15 h. Total
# about 7.1 h.

# %%
# %load_ext autoreload
# %autoreload 2

import contextlib
import datetime
import io

import numpy as np
import matplotlib.pyplot as plt

from experiments import MultimodeStation

from job_server import JobClient
from experiments.qsim.notebook_helpers.defaults import (
    ACTIVE_RESET_DEFAULTS as active_reset_default_dict,
    FLOQUET_DEFAULTS as floquet_default_dict,
    MEASUREMENT_CONFIG_DEFAULTS as measurement_config_default_dict,
)
from experiments.qsim.notebook_helpers.run_mode import run_settings

# Set by tools/run_qsim_suite.py. Unset: through the queue in the main
# checkout, directly on this kernel in a worktree (see run_mode.py).
RUN = run_settings()
from experiments.qsim.mbr_calibration_set import MBRCalibrationSetExperiment
from experiments.qsim.mbr_ham_tomo import MBRHamTomoExperiment
from experiments.qsim.mbr_ortho_column import MBROrthoColumnExperiment
from experiments.qsim.mbr_stark_cal import MBRStarkCalExperiment
from experiments.qsim.mbr_campaign import (
    build_campaign,
    campaign_runner,
    encoder_pads_us,
    fixed_n_occupations,
)
from experiments.qsim.mbr_orthogonality import MBROrthogonalityExperiment
from fitting.qsim import mbr_disorder
from theory.qsim.central_boson import fixed_n_hamiltonian


def acquire_padded(part, runner, pads, batch_size):
    """``part.acquire(runner)`` plus each column's ``encoder_pad_us``.

    Stopgap: ``MBROrthogonalityExperiment.acquire`` cannot pass a per-column
    pad yet (open item in docs/status/measurement.md). ``pads`` is
    ``{occupation: pad_us}`` from ``encoder_pads_us``.
    """
    if runner.ExptClass is not part.child_class:
        raise TypeError(f"runner.ExptClass is {runner.ExptClass.__name__}; "
                        f"{type(part).__name__} needs {part.child_class.__name__}")
    overrides = part.job_overrides()
    for occupation, override in zip(part.occupations, overrides):
        override["encoder_pad_us"] = pads[tuple(occupation)]
    part.children = list(runner.execute(overrides=overrides, batch_size=batch_size,
                                        log=True, show=False))
    part.job_ids = list(runner.last_job_ids)
    part.data = {}
    return part


def fresh_tag():
    """``run_tag`` plus the time now. Every save uses it, so a cell that runs again saves under a new name."""
    return f"{run_tag}_{datetime.datetime.now():%Y-%m-%d-%H%M%S}"


# %%
# ===== PASTE the config_dict from Autocalibrate here =====
config_dict = {'hardware_config': 'CFG-HW-20261204-00036',
 'multiphoton_config': 'CFG-MP-20260121-00001',
 'man1_storage_swap': 'CFG-M1-20261204-00013',
 'floquet_storage_swap': 'CFG-FL-20261204-00030'}
# ==========================================================

floquet_default_dict['scramble_sync_cycles'] = 2

station = MultimodeStation(
    user="jonginn",
    experiment_name="261130_tomography_revist",
    project="EncSpec",
    log_measurements=not RUN.smoke,
    **RUN.station_configs(config_dict),
)
client = JobClient()

# Start of every saved name; fresh_tag() adds the time of each save.
run_tag = datetime.datetime.now().strftime("%Y%m%d_%H%M")
print("run tag:", run_tag)
print("configs:", config_dict)

# %%
campaign = build_campaign(
    floquet_settings=floquet_default_dict,
    active_reset_settings=active_reset_default_dict,
    measurement_settings=measurement_config_default_dict,
    modes=[2, 4, 5, 7],   # S6 out (2026-12-04)
    reps=1000,
)
stor_tag = "".join(map(str, campaign.modes))   # for the calibration names


def runner_for(JobClass):
    """The runner for one job class, over the campaign defaults."""
    return campaign_runner(campaign, station, client, JobClass, use_queue=RUN.use_queue)


print("mode order:", campaign.mode_labels)

# %% [markdown]
# ## Part 1. N=1 check
#
# ### N=1 phase calibration (from `mbr.py`, "Run a new calibration", N=1)
#
# 5 StarkCal jobs. The set is saved as a manifest; the N=1 tomography loads it
# from there.

# %%
hamtom_N = 1
hamtom_calibration_name = f"1photon_calibration_0p45mA_stor_{stor_tag}_man_1"
hamtom_calibration = MBRCalibrationSetExperiment(
    fixed_n_occupations(hamtom_N, len(campaign.mode_labels)),
    cycle_pairs=np.arange(0, 65, dtype=int),  # physical cycles: 0, 2, ..., 128
    swap_stors=campaign.modes,
    sync_cycles=campaign.sync_cycles,
    reps=RUN.pick(1000, smoke=100),
)
hamtom_calibration.acquire(runner_for(MBRStarkCalExperiment), batch_size=10, log=True, show=False)
hamtom_calibration.analyze()
hamtom_calibration.display()
plt.show()

# %%
print("N=1 manifest:", hamtom_calibration.save(f"{fresh_tag()}_{hamtom_calibration_name}"))

# %% [markdown]
# ### 8-1. Build the $q=[0,s,2s]$ plan and check acquisition size — no jobs

# %%
hamtom_step = 10
hamtom_batch_size = 5
hamtom_parts = MBRHamTomoExperiment.plan_three_depth(
    hamtom_calibration, campaign, N=hamtom_N, step=hamtom_step,
    reps=RUN.pick(1000, smoke=100), batch_size=hamtom_batch_size,
)
hamtom_runner = campaign_runner(campaign, station, client, MBROrthoColumnExperiment,
                                use_queue=RUN.use_queue)

# %% [markdown]
# ### 8-2a. Encoder pads — no jobs
#
# Each column i gets a wait `encoder_pad_us = L_max - L_i` before its first
# half-pi, so every encoder has the length of the longest one. The pads are
# compiled on the mock station.

# %%
hamtom_station_was_real = not station.is_mock
station.use_mock_instruments()
try:
    hamtom_pads = encoder_pads_us(station, campaign, hamtom_parts[0].occupations)
finally:
    if hamtom_station_was_real:
        station.use_real_instruments()
print("encoder pads (us):", {"".join(map(str, o)): round(p, 3) for o, p in hamtom_pads.items()})

# %% [markdown]
# ### 8-2b. Acquire the three $5\times5$ matrices — submits fifteen jobs

# %%
hamtom_tag = fresh_tag()   # one time stamp for the three parts of this run of the cell
for hamtom_part in hamtom_parts:
    acquire_padded(hamtom_part, hamtom_runner, hamtom_pads, hamtom_batch_size)
    hamtom_part.analyze()
    print(f"q={hamtom_part.cycle}: jobs {hamtom_part.job_ids};",
          hamtom_part.save(f"{hamtom_tag}_n1_check_q{hamtom_part.cycle}"))

hamtom_expt = MBRHamTomoExperiment.from_parts(hamtom_parts, calibration=hamtom_calibration)

# %% [markdown]
# ### 8-3. Analyze three depths and fit one shared transfer matrix — no jobs

# %%
hamtom_data = hamtom_expt.analyze_shared_step(step=hamtom_step)
print("manifest:", hamtom_expt.save(f"{fresh_tag()}_n1_check", notes="N=1 check before the N=3 part"))

# %% [markdown]
# ### 8-4. Three-depth diagnostics — no jobs

# %%
hamtom_expt.display_shared_step()
plt.show()

# %% [markdown]
# ### N=1 gate — no jobs
#
# Run All stops here with an error if the N=1 check is bad, so part 2 does
# not run. The limits come from the saved N=1 pilots (q = 0, 10, 20, 1000
# reps): the 12-01 run with encoder pads gave RMS 4.0 kHz vs the model and
# smallest $|\lambda|$ 0.91. The two bad pilots (11-30, and 12-01 without
# pads) gave 8.7 and 17.7 kHz, and 0.43 and 0.20. Set `n1_gate = False` to go
# on to N=3 whatever the result.

# %%
n1_gate = True
n1_max_rms_kHz = 8.0
n1_min_pole_radius = 0.8

n1_fit, n1_hw = hamtom_data.shared_step.corrected, hamtom_data.hardware
n1_measured_kHz = np.sort(1e3 * np.asarray(n1_fit["frequencies_MHz"]).real)
n1_model_kHz = np.sort(1e3 * fixed_n_hamiltonian(
    hamtom_N, len(campaign.mode_labels), [0.0] * len(campaign.modes),
    n1_hw.couplings_MHz, n1_hw.physical_kerr_MHz).energies_MHz)
n1_rms_kHz = float(np.sqrt(np.mean((n1_measured_kHz - n1_model_kHz) ** 2)))
n1_min_radius = float(np.min(n1_fit["pole_radii"]))
n1_m0_diag = np.abs(np.diag(hamtom_data.matrices[0]))
print("model    E/h (kHz):", np.round(n1_model_kHz, 1))
print("measured E/h (kHz):", np.round(n1_measured_kHz, 1))
print("|lambda|:", np.round(np.sort(n1_fit["pole_radii"]), 3))
print("|M_0 ii| per mode:", {campaign.mode_labels[list(o).index(1)]: round(float(v), 2)
                             for o, v in zip(hamtom_parts[0].occupations, n1_m0_diag)})
print(f"N=1 check: RMS vs model {n1_rms_kHz:.1f} kHz (limit {n1_max_rms_kHz}), "
      f"smallest |lambda| {n1_min_radius:.3f} (limit {n1_min_pole_radius})")
n1_bad = n1_rms_kHz > n1_max_rms_kHz or n1_min_radius < n1_min_pole_radius
if n1_bad and n1_gate:
    raise RuntimeError("N=1 check failed: part 2 (N=3) is not started. The N=1 data sets are saved.")
print("N=1 check passed" if not n1_bad else "N=1 check failed, but n1_gate is False: going on to N=3")

# %% [markdown]
# ## Part 2. N=3
#
# ### N=3 phase calibration (from `mbr.py`, "Run a new calibration")
#
# 35 StarkCal jobs. The set is saved as a manifest; 9-2 loads it from there.

# %%
encspec_N = 3
calibration_name = f"3photon_calibration_0p45mA_stor_{stor_tag}_man_1"
calibration = MBRCalibrationSetExperiment(
    fixed_n_occupations(encspec_N, len(campaign.mode_labels)),
    cycle_pairs=np.arange(0, 65, dtype=int),  # physical cycles: 0, 2, ..., 128
    swap_stors=campaign.modes,
    sync_cycles=campaign.sync_cycles,
    reps=RUN.pick(500, smoke=100),  # mbr.py: 1000; 500 here, see the notes at the top
)
calibration.acquire(runner_for(MBRStarkCalExperiment), batch_size=10, log=True, show=False)
calibration.analyze()
calibration.display()
plt.show()

# %%
calibration_manifest = calibration.save(f"{fresh_tag()}_{calibration_name}")
print("manifest:", calibration_manifest)

# %% [markdown]
# ### Zero-disorder tomography check (from `mbr_tomography.py`, 9-1 to 9-4b)
#
# One $M_0$ at zero detuning, then $M_q$ at `dis_check_cycles` with no
# detuning, and the shared-step fit compared level by level with the model.
# The realizations of 9-1 are built only for the alias check of 9-3; no cell
# here measures them.

# %% [markdown]
# ### 9-1. Settings — no jobs

# %%
dis_N = 3
dis_strength_kHz = 60.0          # RMS onsite disorder over the storage modes
dis_master_seed = 20261130       # realization r uses seed dis_master_seed + r
dis_realization_count = RUN.pick(50, smoke=1)   # 9-5 stops earlier at dis_deadline
dis_cycles = [4, 20]             # q > 0 per realization, even; N=2 at 50 kHz: [6, 12]
dis_reference_every = 5          # a new M_0 every this many realizations (0: one M_0 only)
# Zero-disorder check (9-4b), before the ensemble: M_q at [s, 2s] with no
# detuning, shared-step fit, compared with the model. Its M_0 is the first
# reference of the ensemble. At W=0 the N=3 levels are within about +/-140 kHz,
# inside the s=10 zone (+/-158 kHz).
dis_check_cycles = [10, 20]
dis_check_reps = RUN.pick(550, smoke=100)   # mbr_tomography.py: 500; see the notes at the top
# 9-5 starts a realization only if it can end before this time (only a print in 9-3 here).
dis_deadline = datetime.datetime.now() + datetime.timedelta(hours=6.5)
# Reps per depth. M_0 is the reference of every depth, measured only every
# dis_reference_every realizations. q=4 only picks the turn of each q=20 level
# (its error must stay well below 79 kHz); q=20 sets the precision. From the
# 2026-12-01 shot-subset test on Guan's padded N=3 set (q=20 GEVP vs model:
# 2.5 kHz RMS at 1000 reps, 3.1 kHz at 500, 8.5 kHz at 100).
dis_reps_by_cycle = RUN.pick({0: 1000, 4: 250, 20: 500}, smoke={0: 100, 4: 100, 20: 100})
dis_calibration_reps = RUN.pick(1000, smoke=100)   # used only if 9-2 acquires a calibration
dis_batch_size = 5
dis_name = f"dis_n{dis_N}_w{int(dis_strength_kHz)}"   # in every saved name; fresh_tag() goes before it
# The N-photon StarkCal set that part 2 saved.
dis_calibration_manifest = calibration_manifest

if any(q <= 0 or q % 2 for q in dis_cycles):
    raise ValueError("dis_cycles must be positive and even "
                     "(the StarkCal is known modulo 180 deg/cycle)")
if set(dis_reps_by_cycle) != {0, *dis_cycles}:
    raise ValueError(f"dis_reps_by_cycle needs one entry for q=0 and for each of {dis_cycles}")
if (len(dis_check_cycles) != 2 or dis_check_cycles[0] <= 0 or dis_check_cycles[0] % 2
        or dis_check_cycles[1] != 2 * dis_check_cycles[0]):
    raise ValueError("dis_check_cycles must be [s, 2s] with s positive and even")
dis_occupations = fixed_n_occupations(dis_N, len(campaign.mode_labels))
dis_realizations = []
for dis_r in range(dis_realization_count):
    dis_seed = dis_master_seed + dis_r
    dis_onsite_MHz = 1e-3 * dis_strength_kHz * mbr_disorder.disorder_direction(
        dis_seed, len(campaign.modes), normalization="rms")
    dis_realizations.append(dict(realization=dis_r, seed=dis_seed,
                                 onsite_MHz=dis_onsite_MHz.tolist(),
                                 detunings=(-dis_onsite_MHz).tolist()))
print("mode order:", campaign.mode_labels, "| states:", len(dis_occupations),
      "| realizations:", dis_realization_count)

# %% [markdown]
# ### 9-2. N-photon calibration — submits jobs only if `dis_calibration_manifest` is None

# %%
if dis_calibration_manifest is not None:
    dis_calibration = MBRCalibrationSetExperiment.from_manifest(dis_calibration_manifest)
else:
    dis_calibration = MBRCalibrationSetExperiment(
        dis_occupations, cycle_pairs=np.arange(0, 65, dtype=int), swap_stors=campaign.modes,
        sync_cycles=campaign.sync_cycles, reps=dis_calibration_reps)
    dis_calibration.acquire(
        campaign_runner(campaign, station, client, MBRStarkCalExperiment,
                        use_queue=RUN.use_queue),
        batch_size=dis_batch_size, log=True, show=False)
    dis_calibration.analyze()
    print("calibration manifest:", dis_calibration.save(f"{fresh_tag()}_{dis_name}_starkcal"))
dis_calibration.analyze()
if set(dis_calibration.occupations) != {tuple(o) for o in dis_occupations}:
    raise ValueError(f"the calibration set is not the N={dis_N} basis")
if list(dis_calibration.swap_stors) != list(campaign.modes):
    raise ValueError(f"the calibration set uses modes {dis_calibration.swap_stors}, "
                     f"the campaign {campaign.modes}")

# %% [markdown]
# ### 9-3. Alias check and size — no jobs
#
# The model levels of each realization (saved g and K, the realization's
# detunings) must fit inside the zone the analysis reads: +/- 1/(2 s T) for
# the shared-step fit, +/- 1/(2 q T) for the GEVP at q.

# %%
dis_hardware = dis_calibration.data.hardware
dis_cycle_us = float(dis_hardware.floquet_cycle_us)
for dis_record in dis_realizations:
    dis_model = fixed_n_hamiltonian(dis_N, len(campaign.mode_labels), dis_record["detunings"],
                                    dis_hardware.couplings_MHz, dis_hardware.physical_kerr_MHz)
    dis_record["model_kHz"] = np.sort(1e3 * dis_model.energies_MHz).tolist()
dis_max_abs_kHz = max(np.max(np.abs(record["model_kHz"])) for record in dis_realizations)
for q in dis_cycles:
    dis_zone_kHz = 1e3 / (2 * q * dis_cycle_us)
    print(f"q={q}: zone +/-{dis_zone_kHz:.0f} kHz, largest model |E| {dis_max_abs_kHz:.0f} kHz -> "
          f"{'fits' if 1.2 * dis_max_abs_kHz < dis_zone_kHz else 'ALIASES'} (20 % margin)")
dis_shared_step = len(dis_cycles) == 2 and dis_cycles[1] == 2 * dis_cycles[0]
print("analysis:", f"shared-step fit at s={dis_cycles[0]} (zone of q={dis_cycles[0]})"
      if dis_shared_step else "GEVP at the last depth only (unwrap not written)")

dis_m0_count = 1 + ((dis_realization_count - 1) // dis_reference_every
                    if dis_reference_every else 0)
dis_states = len(dis_occupations)
dis_jobs = dis_states * (dis_m0_count + len(dis_cycles) * dis_realization_count)
# Rough: about 11 s per job plus 0.77 ms per point and rep (past OrthoColumn jobs).
dis_matrix_hours = {q: dis_states * (11 + 0.77e-3 * 4 * dis_states * reps) / 3600
                    for q, reps in dis_reps_by_cycle.items()}
dis_realization_hours = sum(dis_matrix_hours[q] for q in dis_cycles)
dis_hours = dis_m0_count * dis_matrix_hours[0] + dis_realization_count * dis_realization_hours
print("reps per depth:", dis_reps_by_cycle)
print(f"{dis_jobs} jobs ({dis_m0_count} M_0, {len(dis_cycles)} M_q x {dis_realization_count} "
      f"realizations), about {dis_hours:.1f} h; one realization about {dis_realization_hours:.1f} h")

# How many realizations fit before the deadline if the check (9-4b) starts now.
dis_check_hours = dis_matrix_hours[0] + len(dis_check_cycles) * dis_states * (
    11 + 0.77e-3 * 4 * dis_states * dis_check_reps) / 3600
dis_left_hours = (dis_deadline - datetime.datetime.now()).total_seconds() / 3600 - dis_check_hours
dis_fit_count, dis_age = 0, 0
while dis_fit_count < dis_realization_count:
    dis_new = bool(dis_reference_every) and dis_age >= dis_reference_every
    dis_need = dis_realization_hours + (dis_matrix_hours[0] if dis_new else 0.0)
    if dis_need > dis_left_hours:
        break
    dis_left_hours -= dis_need
    dis_age = 1 if dis_new else dis_age + 1
    dis_fit_count += 1
print(f"zero-disorder check about {dis_check_hours:.1f} h; then about {dis_fit_count} realizations "
      f"before {dis_deadline:%m-%d %H:%M} (rough: past jobs; this setup ran the StarkCal ~17 % slower)")

# %% [markdown]
# ### 9-4. Encoder pads and runner — no jobs
#
# The pads depend on the encoders only, not on the detunings, so one set
# serves every realization.

# %%
dis_station_was_real = not station.is_mock
station.use_mock_instruments()
try:
    dis_pads = encoder_pads_us(station, campaign, dis_occupations)
finally:
    if dis_station_was_real:
        station.use_real_instruments()
print("encoder pads (us):", {"".join(map(str, o)): round(p, 3) for o, p in dis_pads.items()})
dis_runner = campaign_runner(campaign, station, client, MBROrthoColumnExperiment,
                             use_queue=RUN.use_queue)
dis_parts = {}          # realization -> [M_q parts]
dis_reference = None    # the M_0 in use
dis_reference_age = 0   # realizations measured with it
dis_reference_hours = dis_matrix_hours[0]   # estimate until one is measured

# %% [markdown]
# ### 9-4b. Zero-disorder check — submits jobs
#
# M_0 (also the first reference of the ensemble) and M_q at `dis_check_cycles`
# with no detuning; the shared-step fit is compared level by level with the
# model. Guan's padded N=3 set gave 2.7 kHz RMS vs the model at 1000 reps,
# about 3.4 kHz at 500 reps; much more than that means the calibration or the
# configs are off.

# %%
dis_check_tag = f"{fresh_tag()}_{dis_name}"   # one time stamp for the saves of this run of the cell
dis_start = datetime.datetime.now()
dis_reference = MBROrthogonalityExperiment(
    dis_occupations, campaign.modes, cycle=0, calibration=dis_calibration,
    sync_cycles=campaign.sync_cycles, reps=dis_reps_by_cycle[0])
acquire_padded(dis_reference, dis_runner, dis_pads, dis_batch_size)
dis_reference.analyze()
dis_reference_hours = (datetime.datetime.now() - dis_start).total_seconds() / 3600
dis_reference_age = 0
print(f"M_0 ({dis_reference_hours:.2f} h):", dis_reference.save(f"{dis_check_tag}_q0_check"))
dis_check_parts = []
for q in dis_check_cycles:
    dis_part = MBROrthogonalityExperiment(
        dis_occupations, campaign.modes, cycle=q, calibration=dis_calibration,
        sync_cycles=campaign.sync_cycles, reps=dis_check_reps)
    acquire_padded(dis_part, dis_runner, dis_pads, dis_batch_size)
    dis_part.analyze()
    print(f"check q={q}:", dis_part.save(f"{dis_check_tag}_check_q{q}"))
    dis_check_parts.append(dis_part)

dis_check = MBRHamTomoExperiment.from_parts([dis_reference] + dis_check_parts,
                                            calibration=dis_calibration)
with contextlib.redirect_stdout(io.StringIO()):
    dis_check_data = dis_check.analyze_shared_step(step=dis_check_cycles[0])
dis_check_fit = dis_check_data.shared_step.corrected
dis_check_measured_kHz = np.sort(1e3 * dis_check_fit["frequencies_MHz"])
dis_check_model_kHz = np.sort(1e3 * fixed_n_hamiltonian(
    dis_N, len(campaign.mode_labels), [0.0] * len(campaign.modes),
    dis_hardware.couplings_MHz, dis_hardware.physical_kerr_MHz).energies_MHz)
dis_check_diff_kHz = dis_check_measured_kHz - dis_check_model_kHz
print(f"cond(M_0) {dis_check_data.zero_cycle_condition_number:.3g}; recurrence "
      f"{dis_check_fit['recurrence_residual']:.3f}, semigroup {dis_check_fit['semigroup_residual']:.3f} "
      f"(Guan N=3, 1000 reps: 0.286 / 0.603)")
print(f"vs model: RMS {np.sqrt(np.mean(dis_check_diff_kHz ** 2)):.1f} kHz, "
      f"largest {np.max(np.abs(dis_check_diff_kHz)):.1f} kHz")
print("model    E/h (kHz):", np.round(dis_check_model_kHz, 1))
print("measured E/h (kHz):", np.round(dis_check_measured_kHz, 1))
print("|lambda|:", np.round(dis_check_fit["pole_radii"], 3))
print("manifest:", dis_check.save(f"{dis_check_tag}_check", notes="zero-disorder check before the ensemble"))

# %%
# Show the zero-disorder check: measured levels vs model
with contextlib.redirect_stdout(io.StringIO()):
    chk = dis_check.analyze_shared_step(step=dis_check.cycles[1])
fit, hw = chk.shared_step.corrected, chk.hardware
measured = np.sort(1e3 * np.asarray(fit["frequencies_MHz"]).real)
model = np.sort(1e3 * fixed_n_hamiltonian(3, 5, np.zeros(4), hw.couplings_MHz,
                                          hw.physical_kerr_MHz).energies_MHz)
diff = measured - model
print(f"cond(M_0) {chk.zero_cycle_condition_number:.3g}; recurrence {fit['recurrence_residual']:.3f}, "
      f"semigroup {fit['semigroup_residual']:.3f}   (Guan N=3: 0.286 / 0.603)")
print(f"vs model: RMS {np.sqrt(np.mean(diff**2)):.1f} kHz, mean {diff.mean():+.1f} kHz, "
      f"largest {np.max(np.abs(diff)):.1f} kHz   (Guan N=3: RMS 2.7 kHz)")
print(f"|M_0 ii| {np.abs(np.diag(chk.matrices[0])).min():.2f}..{np.abs(np.diag(chk.matrices[0])).max():.2f}; "
      f"|lambda| {fit['pole_radii'].min():.2f}..{fit['pole_radii'].max():.2f}")

fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
lim = 1.1 * max(np.abs(model).max(), np.abs(measured).max())
a.plot([-lim, lim], [-lim, lim], color="0.75")
a.plot(model, measured, "o")
a.set(xlabel="model E/h (kHz)", ylabel="measured E/h (kHz)", title="N=3, W=0 check", aspect="equal")
b.axhline(0, color="0.6")
b.plot(model, diff, "o")
b.set(xlabel="model E/h (kHz)", ylabel="measured - model (kHz)", ylim=(-25, 25))
plt.show()

# %%
# The display_shared_step figure for the N=3 check, with the N=3 model in the "theory" column
with contextlib.redirect_stdout(io.StringIO()):
    dis_check.analyze_shared_step(step=dis_check.cycles[1])
hw = dis_check.data.hardware
n_photons = sum(dis_check.occupations[0])
dis_check.data.shared_step.theory_frequencies_MHz = np.sort(fixed_n_hamiltonian(
    n_photons, len(dis_check.occupations[0]), np.zeros(len(dis_check.swap_stors)),
    hw.couplings_MHz, hw.physical_kerr_MHz).energies_MHz)   # in memory only, for the plot
dis_check.display_shared_step()

# %% jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}
