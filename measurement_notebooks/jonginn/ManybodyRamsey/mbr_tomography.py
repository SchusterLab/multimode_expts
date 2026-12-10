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
# # Hamiltonian tomography
#
# Split out of `measurement_notebooks/jonginn/qsim_experiments.ipynb` cells
# 350-358 by the stage-2 notebook decomposition. One of the adjacent
# extensions on the surface map, kept as its own recipe because its
# measurement and analysis identity is distinct from the four core MBR
# products.
#
# This $N=1$ pilot measures $q=[0,s,2s]$. Besides the ordinary generalized
# eigenproblem it fits one shared $s$-cycle transfer matrix $F$ to both
# $M_s\approx F M_0$ and $M_{2s}\approx F M_s$. Comparing that fit for raw
# versus phase-corrected matrices tests whether the fixed-depth phase
# correction preserves a time-homogeneous matrix model. The reported
# $E/h=-\arg(\lambda)/(2\pi sT)$ is in the principal Floquet zone and is
# defined modulo $1/(sT)$.
#
# **Run 8-1 through 8-4 in order.** A data set without all three depths
# cannot be passed to 8-3.
#
# Each depth is one `MBROrthogonalityExperiment` (the matrix $M_q$), acquired
# and saved on its own; `MBRHamTomoExperiment.from_parts` combines them
# (docs/qsim/mbr_redesign.md). The campaign base is an explicit
# `build_campaign` call, so this notebook stands alone -- though it needs a
# saved N=1 `MBRCalibrationSetExperiment`, and says so rather than guessing
# if none is given.
#
# The plan, the shared-step fit and its display are on `MBRHamTomoExperiment`
# (`plan_three_depth`, `analyze_shared_step`, `display_shared_step`; since
# step 9); the fit itself is `fitting.qsim.mbr_propagator.fit_shared_step`.
#
# Its neighbours: `mbr.py`, `mbr_disorder.py`,
# `floquet_displacement_kerr.py`.

# %%
# %load_ext autoreload
# %autoreload 2

import numpy as np
import matplotlib.pyplot as plt
from tqdm.notebook import tqdm
from copy import deepcopy
from itertools import product

import experiments as meas
from slab import AttrDict
from experiments import CharacterizationRunner, SweepRunner, MultimodeStation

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
import contextlib
import datetime
import io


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

# %%
floquet_default_dict['scramble_sync_cycles'] = 2

config_dict = {'hardware_config': 'CFG-HW-20261203-00003',
 'multiphoton_config': 'CFG-MP-20260121-00001',
 'man1_storage_swap': 'CFG-M1-20261202-00142',
 'floquet_storage_swap': 'CFG-FL-20261203-00052'}

station = MultimodeStation(
    user="jonginn",
    experiment_name="261130_tomography_revist",
    project="EncSpec",
    log_measurements=not RUN.smoke,
    **RUN.station_configs(config_dict),
)
client = JobClient()

# %%
# The campaign base, and the N=1 calibration this pilot needs. The
# calibration is a dataset choice: the manifest YAML of a saved
# MBRCalibrationSetExperiment (under <experiment>/assembled_data/).
hamtom_calibration_manifest = r"C:\experiments\261130_mbr_revisit\assembled_data\MBRCalibrationSetExperiment_20261201_singlephoton_calibration_0p25mA_stor_2567_man_1.yaml"

campaign = build_campaign(
    floquet_settings=floquet_default_dict,
    active_reset_settings=active_reset_default_dict,
    measurement_settings=measurement_config_default_dict,
    modes=[2, 5, 6, 7],
    reps=1000,
)

hamtom_N = 1
if RUN.smoke:
    # Smoke run: no saved calibration to load, so acquire one on the same
    # cycle grid as mbr.py's "Run a new calibration" cell.
    hamtom_calibration = MBRCalibrationSetExperiment(
        fixed_n_occupations(hamtom_N, len(campaign.mode_labels)),
        cycle_pairs=np.arange(0, 65, dtype=int), swap_stors=campaign.modes,
        sync_cycles=campaign.sync_cycles, reps=RUN.pick(1000, smoke=100),
    )
    hamtom_calibration.acquire(
        campaign_runner(campaign, station, client, MBRStarkCalExperiment,
                        use_queue=RUN.use_queue),
        batch_size=10, log=True, show=False,
    )
    hamtom_calibration.analyze()
    hamtom_calibration.save("smoke_n1_starkcal")
elif hamtom_calibration_manifest is None:
    raise RuntimeError("set hamtom_calibration_manifest to a saved N=1 calibration set")
else:
    hamtom_calibration = MBRCalibrationSetExperiment.from_manifest(
        hamtom_calibration_manifest)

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
# half-pi, so every encoder has the length of the longest one. Without it,
# element (j, i) picks up a phase of about omega_j L_i that the GEVP and the
# shared-step fit cannot remove (vault: "HamTomo - off-diagonal phase and the
# encoder pad"). The pads are compiled on the mock station; they depend on the
# swap dataset and `storage_pulse_wait_us`, so plan them with the configs you
# submit with.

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
#
# One saved `MBROrthogonalityExperiment` per depth, then the tomography that
# combines them. Each part's manifest is saved as soon as it is acquired.
# The jobs are submitted with `acquire_padded` (defined with the imports), not
# `part.acquire`, because `acquire` does not pass the per-column pad yet.

# %%
for hamtom_part in hamtom_parts:
    acquire_padded(hamtom_part, hamtom_runner, hamtom_pads, hamtom_batch_size)
    hamtom_part.analyze()
    hamtom_part.save(f"{hamtom_part.job_ids[-1]}_assembled_orthocolumn")
    print(f"q={hamtom_part.cycle}: jobs {hamtom_part.job_ids}")

hamtom_expt = MBRHamTomoExperiment.from_parts(hamtom_parts, calibration=hamtom_calibration)

# %% [markdown]
# ### 8-3. Analyze three depths and fit one shared transfer matrix — no jobs

# %%
hamtom_data = hamtom_expt.analyze_shared_step(step=hamtom_step)


# %% jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}
name_of_expt = "20261201Neq1pilotexpt_changed"

hamtom_expt.save(name_of_expt)

# %% [markdown]
# ### 8-4. Three-depth diagnostics — no jobs

# %%
hamtom_expt.display_shared_step()

# %% jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}

# %% [markdown]
# ## 9. Tomography over disorder realizations
#
# One $M_0$ at zero detuning is the reference for every realization: it has
# no Floquet cycle, so the disorder does not enter it. Then, per realization,
# one $M_q$ at each q in `dis_cycles`. The disorder draw is the one of
# `mbr_disorder.py` (`plan_diagonal_disorder`): realization r has onsite
# energies `strength * disorder_direction(master_seed + r, "rms")`, and its
# jobs play detunings = -onsite.
#
# - `dis_cycles = [s, 2s]`: each realization is analyzed with
#   `analyze_shared_step(step=s)`. N=2 at 50 kHz RMS: s = 6.
# - Other depths (N=3 at 50 kHz: [4, 20]) are acquired and saved the same
#   way, but 9-6 gives only the GEVP at the last depth, wrapped: the
#   two-depth unwrap is not written yet.
#
# This is a stopgap, not the final structure (docs/status/measurement.md):
# the pads are added by `acquire_padded`, there is no assembled class over
# realizations, and the pooled level statistics are not here.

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
dis_check_reps = RUN.pick(500, smoke=100)
# 9-5 starts a realization only if it can end before this time.
dis_deadline = datetime.datetime(2026, 12, 2, 6, 0)
# Reps per depth. M_0 is the reference of every depth, measured only every
# dis_reference_every realizations. q=4 only picks the turn of each q=20 level
# (its error must stay well below 79 kHz); q=20 sets the precision. From the
# 2026-12-01 shot-subset test on Guan's padded N=3 set (q=20 GEVP vs model:
# 2.5 kHz RMS at 1000 reps, 3.1 kHz at 500, 8.5 kHz at 100).
dis_reps_by_cycle = RUN.pick({0: 1000, 4: 250, 20: 500}, smoke={0: 100, 4: 100, 20: 100})
dis_calibration_reps = RUN.pick(1000, smoke=100)   # used only if 9-2 acquires a calibration
dis_batch_size = 5
dis_name = f"20261201_dis_n{dis_N}_w{int(dis_strength_kHz)}"   # prefix of every saved data set
# A saved N-photon StarkCal set over campaign.modes (zero detuning), or None:
# then 9-2 acquires one. Leave the file where save() wrote it: the manifest
# finds its job files by relative paths. This set ran with CFG-FL-20261201-00018.
dis_calibration_manifest = r"C:\experiments\261130_mbr_revisit\assembled_data\MBRCalibrationSetExperiment_20261201_3photon_calibration_0p25mA_stor_2567_man_1.yaml"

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
    print("calibration manifest:", dis_calibration.save(f"{dis_name}_starkcal"))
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
# model. Look at the result before 9-5. Guan's padded N=3 set gave 2.7 kHz RMS
# vs the model at 1000 reps, about 3.4 kHz at 500 reps; much more than that
# means the calibration or the configs are off.

# %% jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}
dis_start = datetime.datetime.now()
dis_reference = MBROrthogonalityExperiment(
    dis_occupations, campaign.modes, cycle=0, calibration=dis_calibration,
    sync_cycles=campaign.sync_cycles, reps=dis_reps_by_cycle[0])
acquire_padded(dis_reference, dis_runner, dis_pads, dis_batch_size)
dis_reference.analyze()
dis_reference_hours = (datetime.datetime.now() - dis_start).total_seconds() / 3600
dis_reference_age = 0
print(f"M_0 ({dis_reference_hours:.2f} h):", dis_reference.save(f"{dis_name}_q0_check"))
dis_check_parts = []
for q in dis_check_cycles:
    dis_part = MBROrthogonalityExperiment(
        dis_occupations, campaign.modes, cycle=q, calibration=dis_calibration,
        sync_cycles=campaign.sync_cycles, reps=dis_check_reps)
    acquire_padded(dis_part, dis_runner, dis_pads, dis_batch_size)
    dis_part.analyze()
    print(f"check q={q}:", dis_part.save(f"{dis_name}_check_q{q}"))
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
print("manifest:", dis_check.save(f"{dis_name}_check", notes="zero-disorder check before the ensemble"))

# %% jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}
# Show the zero-disorder check: measured levels vs model
import contextlib, io
import numpy as np
import matplotlib.pyplot as plt
from experiments.qsim.mbr_ham_tomo import MBRHamTomoExperiment
from theory.qsim.central_boson import fixed_n_hamiltonian

if "dis_check" not in globals():
    dis_check = MBRHamTomoExperiment.from_manifest(
        r"C:\experiments\261130_tomography_revist\assembled_data\MBRHamTomoExperiment_20261201_dis_n3_w60_check.yaml")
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

# %% jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}
# The display_shared_step figure for the N=3 check, with the N=3 model in the "theory" column
import contextlib, io
import numpy as np
import matplotlib.pyplot as plt
from experiments.qsim.mbr_ham_tomo import MBRHamTomoExperiment
from theory.qsim.central_boson import fixed_n_hamiltonian

if "dis_check" not in globals():
    dis_check = MBRHamTomoExperiment.from_manifest(
        r"C:\experiments\261130_tomography_revist\assembled_data\MBRHamTomoExperiment_20261201_dis_n3_w60_check.yaml")
with contextlib.redirect_stdout(io.StringIO()):
    dis_check.analyze_shared_step(step=dis_check.cycles[1])
hw = dis_check.data.hardware
n_photons = sum(dis_check.occupations[0])
dis_check.data.shared_step.theory_frequencies_MHz = np.sort(fixed_n_hamiltonian(
    n_photons, len(dis_check.occupations[0]), np.zeros(len(dis_check.swap_stors)),
    hw.couplings_MHz, hw.physical_kerr_MHz).energies_MHz)   # in memory only, for the plot
dis_check.display_shared_step()

# %% jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}
station.ds_storage.df

# %% [markdown] jp-MarkdownHeadingCollapsed=true
# ### 9-5. Acquire the realizations until the deadline — submits jobs
#
# Each part is saved as soon as it is acquired. A realization starts only if
# it can end before `dis_deadline` (from the time the last one took). The M_0
# of 9-4b is the first reference; a new one is measured after
# `dis_reference_every` realizations. To continue after an interruption in the
# same kernel, set `dis_first_realization` to the first realization that is
# not saved and run this cell again.

# %% jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}
dis_first_realization = 0
dis_last_hours = dis_realization_hours   # the 9-3 estimate until one realization is measured

for dis_record in dis_realizations[dis_first_realization:]:
    dis_r = dis_record["realization"]
    dis_new_reference = dis_reference is None or (
        bool(dis_reference_every) and dis_reference_age >= dis_reference_every)
    dis_need_hours = dis_last_hours + (dis_reference_hours if dis_new_reference else 0.0)
    if datetime.datetime.now() + datetime.timedelta(hours=dis_need_hours) > dis_deadline:
        print(f"stopped before r={dis_r}: it needs about {dis_need_hours:.1f} h, "
              f"deadline {dis_deadline:%m-%d %H:%M}")
        break
    if dis_new_reference:
        dis_start = datetime.datetime.now()
        dis_reference = MBROrthogonalityExperiment(
            dis_occupations, campaign.modes, cycle=0, calibration=dis_calibration,
            sync_cycles=campaign.sync_cycles, reps=dis_reps_by_cycle[0])
        acquire_padded(dis_reference, dis_runner, dis_pads, dis_batch_size)
        dis_reference.analyze()
        dis_reference_hours = (datetime.datetime.now() - dis_start).total_seconds() / 3600
        dis_reference_age = 0
        print(f"M_0 before r={dis_r}:", dis_reference.save(f"{dis_name}_q0_before_r{dis_r:02d}"))
    dis_record["reference"] = dis_reference
    dis_start = datetime.datetime.now()
    dis_record_parts = []
    for q in dis_cycles:
        dis_part = MBROrthogonalityExperiment(
            dis_occupations, campaign.modes, cycle=q, calibration=dis_calibration,
            detunings=dis_record["detunings"], sync_cycles=campaign.sync_cycles,
            reps=dis_reps_by_cycle[q])
        acquire_padded(dis_part, dis_runner, dis_pads, dis_batch_size)
        dis_part.analyze()
        print(f"r={dis_r} q={q}:", dis_part.save(f"{dis_name}_r{dis_r:02d}_q{q}"))
        dis_record_parts.append(dis_part)
    dis_parts[dis_r] = dis_record_parts
    dis_reference_age += 1
    dis_last_hours = (datetime.datetime.now() - dis_start).total_seconds() / 3600
    print(f"r={dis_r} done in {dis_last_hours:.2f} h at {datetime.datetime.now():%H:%M}")

# %% [markdown]
# ### 9-6. Analyze each realization and save its tomography — no jobs
#
# One `MBRHamTomoExperiment` per realization: the M_0 it was measured with,
# plus its own M_q. Each line compares the sorted levels with the model of
# that realization. (The model `analyze_shared_step` prints is the
# zero-detuning N=1 one, so its output is hidden here.) For the details of
# one realization: `dis_tomos[r].analyze_shared_step(step=dis_cycles[0])`.
# A data set name is never overwritten: to run this cell again, change
# `dis_name`.

# %%
dis_tomos = {}
for dis_record in dis_realizations:
    dis_r = dis_record["realization"]
    if dis_r not in dis_parts:
        continue
    if any(part.detunings != dis_record["detunings"] for part in dis_parts[dis_r]):
        raise ValueError(f"r={dis_r}: a part has other detunings than the realization")
    dis_tomo = MBRHamTomoExperiment.from_parts([dis_record["reference"]] + dis_parts[dis_r],
                                               calibration=dis_calibration)
    with contextlib.redirect_stdout(io.StringIO()):
        if dis_shared_step:
            dis_data = dis_tomo.analyze_shared_step(step=dis_cycles[0])
        else:
            dis_data = dis_tomo.analyze(eigenphase_cycle=dis_cycles[-1])
    if dis_shared_step:
        dis_fit = dis_data.shared_step.corrected
        dis_measured_kHz = np.sort(1e3 * dis_fit["frequencies_MHz"])
        dis_rms_kHz = np.sqrt(np.mean((dis_measured_kHz - np.asarray(dis_record["model_kHz"])) ** 2))
        dis_line = (f"recurrence {dis_fit['recurrence_residual']:.3f}, semigroup "
                    f"{dis_fit['semigroup_residual']:.3f}, rms vs model {dis_rms_kHz:.1f} kHz")
    else:
        dis_measured_kHz = np.sort(1e3 * dis_data.eigenphase.eigenfrequencies_MHz)
        dis_line = (f"GEVP q={dis_cycles[-1]}, wrapped into "
                    f"+/-{0.5e3 * dis_data.eigenphase.alias_period_MHz:.0f} kHz (not unwrapped)")
    dis_record["measured_kHz"] = dis_measured_kHz.tolist()
    dis_manifest = dis_tomo.save(f"{dis_name}_r{dis_r:02d}", notes=(
        f"disorder r={dis_r} seed={dis_record['seed']} W={dis_strength_kHz} kHz RMS; onsite_kHz="
        f"{np.round(1e3 * np.asarray(dis_record['onsite_MHz']), 3).tolist()}"))
    dis_tomos[dis_r] = dis_tomo
    print(f"r={dis_r}: {dis_line} | {dis_manifest}")
