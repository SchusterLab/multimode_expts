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
# # N=3 MBR Hamiltonian tomography demo at 0.15 mA (2026-12-09, AI)
#
# Made by Claude on 2026-12-09 01:10 for jonginn. A short N=3 run of
# `mbr_n3_calibrate_and_check.py` part 2 (N=3 StarkCal, then M_q at
# q = [0, s, 2s] with encoder pads and the shared-step fit), sized so that every
# job ends before **05:50 on 2026-12-09**.
#
# - Coupler: **0.15 mA, not changed**. Every config below has
#   `hw.yoko_coupler.current = 0.00015`; cell 1 stops if not.
# - Modes: **[2, 3, 5, 7]** (the walk set of 12-08/09; S6 out, it is lossy).
# - Changes from the source, for time (source: StarkCal 500 reps over 0-128
#   cycles, M_q 550-1000 reps, about 6.3 h):
#   - StarkCal: cycle pairs 0..32 (physical cycles 0-64; the 2-cycle spacing
#     is kept, so the phase is still known modulo 180 deg/cycle), 300 reps.
#   - Step **s = 6** (q = 0, 6, 12), not 10: at K/2pi = -46 kHz the N=3 levels
#     reach -186 kHz, outside the s=10 zone (+/-158 kHz). Cell 5 checks this
#     with the calibration's model and stops if s=6 aliases.
#   - M_q reps: set in cell 5 from the time left (150..600), and set again
#     before each matrix from the measured time per job.
# - Each stage saves at once. To go on after a crash, put the saved manifest
#   paths into `RESUME` (cell 1) and run again: saved stages are loaded, not
#   measured again.
# - Run on 2026-12-09 as a script (`pixi run python mbr_n3_demo_0p15mA.py`),
#   because the kernels of the 2405 Lab server cannot be reached from the
#   agent. Report: Obsidian, `Jonginn/000000 Separate Lab Notebook/AI's oracle/`.

# %% Cell 1: settings, station, deadline
import contextlib
import datetime
import io
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from experiments import MultimodeStation
from experiments.qsim.mbr_calibration_set import MBRCalibrationSetExperiment
from experiments.qsim.mbr_campaign import (
    build_campaign,
    campaign_runner,
    encoder_pads_us,
    fixed_n_occupations,
)
from experiments.qsim.mbr_ham_tomo import MBRHamTomoExperiment
from experiments.qsim.mbr_ortho_column import MBROrthoColumnExperiment
from experiments.qsim.mbr_orthogonality import MBROrthogonalityExperiment
from experiments.qsim.mbr_stark_cal import MBRStarkCalExperiment
from experiments.qsim.notebook_helpers.defaults import (
    ACTIVE_RESET_DEFAULTS as active_reset_default_dict,
    FLOQUET_DEFAULTS as floquet_default_dict,
    MEASUREMENT_CONFIG_DEFAULTS as measurement_config_default_dict,
)
from job_server import JobClient
from theory.qsim.central_boson import fixed_n_hamiltonian

# The configs of the 12-08/09 walks (coupler 0.15 mA). Update here if a
# calibration of tonight makes a new version.
CONFIGS = {'hardware_config': 'CFG-HW-20261208-00110',
           'multiphoton_config': 'CFG-MP-20260121-00001',
           'man1_storage_swap': 'CFG-M1-20261208-00112',
           'floquet_storage_swap': 'CFG-FL-20261208-00250'}
MODES = [2, 3, 5, 7]
N = 3
STEP = 6
CYCLE_PAIRS = np.arange(0, 33, dtype=int)   # physical cycles 0, 2, ..., 64
STARKCAL_REPS = 300
BATCH_SIZE = 5
DEADLINE = datetime.datetime(2026, 12, 9, 5, 50)
MARGIN = datetime.timedelta(minutes=15)     # plan to end 15 min before the deadline
# Saved manifests from an earlier run of this notebook: {"calibration": path, 0: path, 6: path, 12: path}
RESUME = {}
FIGURES = Path("G:/Shared drives/SLab/Multimode/Lab/Jonginn/000000 Separate Lab Notebook/"
               "AI's oracle/2026-12-09-hamtomo-n3-figures")
FIGURES.mkdir(parents=True, exist_ok=True)

floquet_default_dict['scramble_sync_cycles'] = 2   # as in the walks and mbr_n3_calibrate_and_check

client = JobClient()
client.print_queue()
station = MultimodeStation(
    user="jonginn", experiment_name="261209_ai_hamtomo_n3", project="EncSpec", log_measurements=True,
    hardware_config=CONFIGS["hardware_config"], multiphoton_config=CONFIGS["multiphoton_config"],
    storage_man_file=CONFIGS["man1_storage_swap"], floquet_file=CONFIGS["floquet_storage_swap"],
)
coupler_A = float(station.hardware_cfg.hw.yoko_coupler.current)
print("coupler (A):", coupler_A)
if not np.isclose(coupler_A, 0.00015, rtol=0, atol=1e-9):
    raise RuntimeError(f"coupler current is {coupler_A} A, not 0.15 mA: stop")

run_tag = datetime.datetime.now().strftime("%Y%m%d_%H%M")
stor_tag = "".join(map(str, MODES))


def fresh_tag():
    """``run_tag`` plus the time now, so that a save never reuses a name."""
    return f"{run_tag}_{datetime.datetime.now():%Y-%m-%d-%H%M%S}"


def stamp(text):
    print(f"[{datetime.datetime.now():%H:%M:%S}] {text}", flush=True)


def check_time(label, seconds):
    """Stop if a stage of about ``seconds`` cannot end before DEADLINE - MARGIN."""
    end = datetime.datetime.now() + datetime.timedelta(seconds=seconds)
    stamp(f"{label}: about {seconds / 60:.0f} min, ends about {end:%H:%M} "
          f"(limit {DEADLINE - MARGIN:%H:%M})")
    if end > DEADLINE - MARGIN:
        raise RuntimeError(f"{label} would end after {DEADLINE - MARGIN:%H:%M}: not started")


def acquire_padded(part, runner, pads, batch_size):
    """``part.acquire(runner)`` plus each column's ``encoder_pad_us`` (as in mbr_n3_calibrate_and_check)."""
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


def no_fit(calibration_set):
    """-> the occupations of a StarkCal set whose job has no phase fit."""
    failed = []
    for child in calibration_set.children:
        if "complex_return" not in child.data:
            child.analyze()
        if not np.isfinite(float(child.data["phase_per_cycle"])):
            failed.append(tuple(child.occupation))
    return failed


campaign = build_campaign(
    floquet_settings=floquet_default_dict,
    active_reset_settings=active_reset_default_dict,
    measurement_settings=measurement_config_default_dict,
    modes=MODES,
    reps=STARKCAL_REPS,
)
occupations = fixed_n_occupations(N, len(campaign.mode_labels))
print("mode order:", campaign.mode_labels, "| states:", len(occupations), "| run tag:", run_tag)

# %% Cell 2: mock test (compile, board resources, analysis); no device, no jobs
# Two StarkCal jobs and two OrthoColumn columns on the mock station, then the
# encoder pads (they compile on the mock station in any case).
station.use_mock_instruments()
try:
    mock_cal = MBRCalibrationSetExperiment(
        occupations[:2], cycle_pairs=CYCLE_PAIRS[:3], swap_stors=campaign.modes,
        sync_cycles=campaign.sync_cycles, reps=2)
    mock_cal.acquire(campaign_runner(campaign, station, client, MBRStarkCalExperiment, use_queue=False),
                     batch_size=2, log=False, show=False)
    print("mock StarkCal states with no fit (expected on mock data):", no_fit(mock_cal))
    pads = encoder_pads_us(station, campaign, occupations)
    mock_runner = campaign_runner(campaign, station, client, MBROrthoColumnExperiment, use_queue=False)
    stamp("mock StarkCal and pads ok")
finally:
    station.use_real_instruments()
print("encoder pads (us):", {"".join(map(str, o)): round(p, 3) for o, p in pads.items()})

# %% Cell 3: N=3 StarkCal (35 jobs) — submits jobs unless RESUME has it
# Prior from past jobs: 131 s + 0.198 s/rep for 65 points, so about half for 33.
if "calibration" in RESUME:
    calibration = MBRCalibrationSetExperiment.from_manifest(RESUME["calibration"])
    calibration_manifest = RESUME["calibration"]
else:
    starkcal_job_s = (len(CYCLE_PAIRS) / 65) * (131 + 0.198 * STARKCAL_REPS) + 8
    check_time("N=3 StarkCal", len(occupations) * starkcal_job_s)
    calibration = MBRCalibrationSetExperiment(
        occupations, cycle_pairs=CYCLE_PAIRS, swap_stors=campaign.modes,
        sync_cycles=campaign.sync_cycles, reps=STARKCAL_REPS)
    t0 = datetime.datetime.now()
    calibration.acquire(campaign_runner(campaign, station, client, MBRStarkCalExperiment),
                        batch_size=BATCH_SIZE, log=True, show=False)
    starkcal_wall_s = (datetime.datetime.now() - t0).total_seconds()
    stamp(f"StarkCal done in {starkcal_wall_s / 60:.1f} min")
    # A state with no phase fit stops analyze(). Measure such states again
    # at 900 reps (same cycle pairs) and put them into the set.
    failed = no_fit(calibration)
    if failed:
        stamp(f"no phase fit for {failed}: measure them again at 900 reps")
        check_time("StarkCal repeat", len(failed) * starkcal_wall_s / len(occupations) * 900 / STARKCAL_REPS)
        repeat = MBRCalibrationSetExperiment(
            failed, cycle_pairs=CYCLE_PAIRS, swap_stors=campaign.modes,
            sync_cycles=campaign.sync_cycles, reps=900)
        repeat.acquire(campaign_runner(campaign, station, client, MBRStarkCalExperiment),
                       batch_size=BATCH_SIZE, log=True, show=False)
        if no_fit(repeat):
            raise RuntimeError(f"still no phase fit for {no_fit(repeat)}; jobs {repeat.job_ids}")
        calibration = calibration.with_replacements(repeat)
    calibration.analyze()
    calibration_manifest = calibration.save(
        f"{fresh_tag()}_3photon_calibration_0p15mA_stor_{stor_tag}_man_1")
calibration.analyze()
print("calibration manifest:", calibration_manifest, flush=True)
calibration.display()
plt.savefig(FIGURES / "starkcal_n3.png", dpi=110)
plt.show()

# %% Cell 4: test the StarkCal for a few M_0 columns on the mock station — no jobs
station.use_mock_instruments()
try:
    mock_part = MBROrthogonalityExperiment(occupations, campaign.modes, cycle=STEP,
                                           calibration=calibration,
                                           sync_cycles=campaign.sync_cycles, reps=2)
    mock_overrides = mock_part.job_overrides()[:2]
    for occupation, override in zip(mock_part.occupations, mock_overrides):
        override["encoder_pad_us"] = pads[tuple(occupation)]
    mock_runner.execute(overrides=mock_overrides, go_kwargs=dict(analyze=True), log=False, show=False)
    stamp("mock OrthoColumn ok")
finally:
    station.use_real_instruments()

# %% Cell 5: alias check and reps from the time left — no jobs
hardware = calibration.data.hardware
cycle_us = float(hardware.floquet_cycle_us)
model_kHz = np.sort(1e3 * fixed_n_hamiltonian(
    N, len(campaign.mode_labels), [0.0] * len(campaign.modes),
    hardware.couplings_MHz, hardware.physical_kerr_MHz).energies_MHz)
zone_kHz = 1e3 / (2 * STEP * cycle_us)
print(f"Floquet cycle {cycle_us:.4f} us; g/2pi (kHz) {np.round(1e3 * np.asarray(hardware.couplings_MHz), 1)}; "
      f"K/2pi {1e3 * hardware.physical_kerr_MHz:.1f} kHz")
print(f"s={STEP}: zone +/-{zone_kHz:.0f} kHz; largest model |E| {np.abs(model_kHz).max():.0f} kHz")
if 1.2 * np.abs(model_kHz).max() >= zone_kHz:
    raise RuntimeError(f"the N=3 levels alias at s={STEP}: use a smaller STEP")

ORTHO_FIXED_S, ORTHO_PER_REP_S = 60.0, 0.113   # past jobs: 52 s + 0.113 s/rep, plus gaps


def reps_for(matrices_left, fixed_s=ORTHO_FIXED_S, per_rep_s=ORTHO_PER_REP_S):
    """The most reps (150..600, a multiple of 50) for which the matrices left end in time."""
    left_s = (DEADLINE - MARGIN - datetime.datetime.now()).total_seconds()
    per_job_s = left_s / (matrices_left * len(occupations))
    reps = int(min(600, (per_job_s - fixed_s) / per_rep_s) // 50 * 50)
    if reps < 150:
        raise RuntimeError(f"only {left_s / 60:.0f} min left: fewer than 150 reps per job; not started")
    return reps


cycles = [0, STEP, 2 * STEP]
todo = [q for q in cycles if q not in RESUME]
print("M_q to measure:", todo, "| reps now:", reps_for(len(todo)) if todo else "-")

# %% Cell 6: M_0, M_s, M_2s (35 jobs each) — submits jobs
ortho_runner = campaign_runner(campaign, station, client, MBROrthoColumnExperiment)
hamtomo_tag = fresh_tag()
parts = {}
for q in cycles:
    if q in RESUME:
        parts[q] = MBROrthogonalityExperiment.from_manifest(RESUME[q])
        continue
    matrices_left = len([c for c in cycles if c not in RESUME and c not in parts])
    reps = reps_for(matrices_left)
    check_time(f"M_{q} at {reps} reps", len(occupations) * (ORTHO_FIXED_S + ORTHO_PER_REP_S * reps))
    part = MBROrthogonalityExperiment(occupations, campaign.modes, cycle=q, calibration=calibration,
                                      sync_cycles=campaign.sync_cycles, reps=reps)
    t0 = datetime.datetime.now()
    acquire_padded(part, ortho_runner, pads, BATCH_SIZE)
    wall_s = (datetime.datetime.now() - t0).total_seconds()
    part.analyze()
    manifest = part.save(f"{hamtomo_tag}_n3_0p15mA_q{q}")
    stamp(f"M_{q}: {wall_s / 60:.1f} min, jobs {part.job_ids[0]}..{part.job_ids[-1]}; {manifest}")
    parts[q] = part
    # Measured time per job, used for the reps of the next matrix (same fixed part).
    ORTHO_PER_REP_S = max(0.05, (wall_s / len(occupations) - ORTHO_FIXED_S) / reps)

# %% Cell 7: shared-step fit, model comparison, |M_0 ii| per state — no jobs
hamtomo = MBRHamTomoExperiment.from_parts([parts[q] for q in cycles], calibration=calibration)
with contextlib.redirect_stdout(io.StringIO()):
    hamtomo_data = hamtomo.analyze_shared_step(step=STEP)
fit = hamtomo_data.shared_step.corrected
measured_kHz = np.sort(1e3 * np.asarray(fit["frequencies_MHz"]).real)
diff_kHz = measured_kHz - model_kHz
print(f"cond(M_0) {hamtomo_data.zero_cycle_condition_number:.3g}; recurrence "
      f"{fit['recurrence_residual']:.3f}, semigroup {fit['semigroup_residual']:.3f}")
print(f"vs model: RMS {np.sqrt(np.mean(diff_kHz ** 2)):.1f} kHz, mean {diff_kHz.mean():+.1f} kHz, "
      f"largest {np.max(np.abs(diff_kHz)):.1f} kHz")
print("model    E/h (kHz):", np.round(model_kHz, 1))
print("measured E/h (kHz):", np.round(measured_kHz, 1))
print("|lambda|:", np.round(np.sort(fit["pole_radii"]), 3))
m0_diag = np.abs(np.diag(hamtomo_data.matrices[0]))
print("|M_0 ii| per state (M1, S2, S3, S5, S7):")
for occupation, value in sorted(zip(occupations, m0_diag), key=lambda item: item[1]):
    print(f"  {tuple(occupation)}  {value:.2f}")
print("mean |M_0 ii| by photons in each storage:")
for index, label in enumerate(campaign.mode_labels):
    by_n = {n: float(np.mean([v for o, v in zip(occupations, m0_diag) if o[index] == n]))
            for n in range(N + 1)}
    print(f"  {label}: " + ", ".join(f"n={n}: {v:.2f}" for n, v in by_n.items()))
print("manifest:", hamtomo.save(f"{fresh_tag()}_n3_0p15mA_demo",
                                notes="AI demo 2026-12-09: N=3, modes 2357, s=6, coupler 0.15 mA"))

fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
lim = 1.1 * max(np.abs(model_kHz).max(), np.abs(measured_kHz).max())
a.plot([-lim, lim], [-lim, lim], color="0.75")
a.plot(model_kHz, measured_kHz, "o")
a.set(xlabel="model E/h (kHz)", ylabel="measured E/h (kHz)", title="N=3, 0.15 mA, s=6", aspect="equal")
b.axhline(0, color="0.6")
b.plot(model_kHz, diff_kHz, "o")
b.set(xlabel="model E/h (kHz)", ylabel="measured - model (kHz)")
plt.savefig(FIGURES / "levels_vs_model.png", dpi=110)
plt.show()

# %% Cell 8: the display_shared_step figure, with the N=3 model as theory — no jobs
hamtomo.data.shared_step.theory_frequencies_MHz = model_kHz / 1e3   # in memory only, for the plot
hamtomo.display_shared_step()
plt.savefig(FIGURES / "shared_step.png", dpi=110)
plt.show()
stamp("done")
