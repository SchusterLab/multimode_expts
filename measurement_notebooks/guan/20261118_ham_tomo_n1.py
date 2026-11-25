# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # N = 1 Hamiltonian tomography, again (guan + Claude, 2026-11-18)
#
# Goal: reproduce the single-photon propagator / Hamiltonian tomography that jonginn tried in
# Aug-Sep 2026 (vault: `onenote_export/.../12 Ongoing/29 8_20_2026 spectroscopy continued.md`,
# 8/28: "does not even work for N=1"). Prepare (|vac> + |n>) by the swap, evolve, decode with the
# inverse swap of another state m: the signal is <m|U(q)|n>. Three depths q = [0, s, 2s] and the
# generalized eigenproblem M_q v = lambda M_0 v give the quasi-energies (MBRHamTomoExperiment).
#
# Set point: coupler 0.45 mA, jonginn's configs as used for his jobs this morning (to 14:38).
# Modes M1, S1, S2, S4, S5 (his STORAGE_MODES), scramble_sync_cycles = 2.
#
# Order: 1 station, 2 single shot, 3-5 quantum-walk check, 6+ MBR (StarkCal, ortho matrices).
# Driven cell by cell into the kernel `guan-hamtomo` (main checkout, jobs through the queue).
# Records: vault `Lab/guan/HamTomo/2026/11/2026-11-18.md`.

# %% Cell 1: station on jonginn's 0.45 mA configs of 2026-11-18
from copy import deepcopy

import numpy as np
import matplotlib.pyplot as plt

import experiments as meas
from slab import AttrDict
from experiments import CharacterizationRunner, MultimodeStation
from experiments.qsim.notebook_helpers.defaults import (
    ACTIVE_RESET_DEFAULTS, FLOQUET_DEFAULTS, MEASUREMENT_CONFIG_DEFAULTS)
from job_server import JobClient

config_dict = {
    "hardware_config": "CFG-HW-20261118-00003",
    "multiphoton_config": "CFG-MP-20260121-00001",
    "man1_storage_swap": "CFG-M1-20261117-00021",
    "floquet_storage_swap": "CFG-FL-20261117-00041",
}

client = JobClient()
client.print_queue()

station = MultimodeStation(
    user="guan",
    experiment_name="261118_ham_tomo",
    project="HamTomo",
    log_measurements=True,
    hardware_config=config_dict["hardware_config"],
    multiphoton_config=config_dict["multiphoton_config"],
    storage_man_file=config_dict["man1_storage_swap"],
    floquet_file=config_dict["floquet_storage_swap"],
)
print("coupler (A):", station.hardware_cfg.hw.yoko_coupler.current)

STORAGE_MODES = [1, 2, 4, 5]
RO_STORS = [0, *STORAGE_MODES]
FLOQUET = dict(FLOQUET_DEFAULTS, scramble_sync_cycles=2)  # jonginn's 0.45 mA value

# %% Cell 2: daily single shot at 0.45 mA (no active reset). The postprocessor writes the
# readout (phase, threshold, Ig, Ie) into the station in memory; compare with the config.
singleshot_defaults = AttrDict(dict(
    reps=5000, relax_delay=2000, check_f=False, active_reset=False, man_reset=False,
    storage_reset=False, qubit=0, pulse_manipulate=False, cavity_freq=4984.373226159381,
    cavity_gain=400, cavity_length=2, prepulse=False, pre_sweep_pulse=None, gate_based=True,
    qubits=[0],
))


def singleshot_postproc(station, expt):
    expt.analyze(station=station, subdir=station.autocalib_path)
    station.hardware_cfg.device.readout.update(expt.readout_cfg)


ss_runner = CharacterizationRunner(station=station, ExptClass=meas.HistogramExperiment,
                                   default_expt_cfg=singleshot_defaults,
                                   postprocessor=singleshot_postproc, job_client=client)
readout_before = {k: deepcopy(station.hardware_cfg.device.readout[k])
                  for k in ("phase", "threshold", "Ig", "Ie")}
ss = ss_runner.execute(go_kwargs=dict(analyze=False, display=False))
for k, old in readout_before.items():
    print(f"{k}: config {old} -> {station.hardware_cfg.device.readout[k]}")

# %% Cell 3: quantum-walk check, setup (jonginn's agp_sequential_ensemble_measurement.py
# sections 1-3): heralded sequential multiparity readout M1 -> S1 -> S2 -> S4 -> S5.
from experiments.qsim.fock_population_sequential_ensemble import (
    FockPopulationSequentialHeraldExperiment)
from experiments.qsim.multiparity_confusion_matrix_sequential import (
    HeraldedMultiParityConfusionMatrixSequentialExperiment)
from theory.qsim.central_boson import fixed_n_hamiltonian, fock_number_traces

common_defaults = AttrDict(dict(
    expts=1, reps=1, rounds=1, qubits=[0], f0g1_cavity=1,
    normalize=False, active_reset=True, man_reset=True,
    storage_reset=STORAGE_MODES, pre_relax_delay=100, relax_delay=200,
    postpulse=True, init_fock=False, init_stor=0, ro_stor=0,
    readout="multiparity", parity_fast=False,
    cond_sec_phase=-90, phase_second_pulse=180,
    swap_stors=STORAGE_MODES, update_phases=True,
    detunings=[0.0] * len(STORAGE_MODES),
))
common_defaults.update(ACTIVE_RESET_DEFAULTS)
common_defaults.update(FLOQUET)
population_defaults = AttrDict(dict(
    common_defaults, prepulse=False, occupations=[1] + [0] * len(STORAGE_MODES),
    ro_stors=RO_STORS, floquet_cycles=[0], swept_params=["floquet_cycle"],
    prep_herald="end", multiparity_confusion_matrix=None, multiparity_confusion_matrices=None,
))
calibration_defaults = AttrDict(dict(population_defaults,
                                     background_occupations=[0] * len(RO_STORS)))

confusion_runner = CharacterizationRunner(
    station=station, ExptClass=HeraldedMultiParityConfusionMatrixSequentialExperiment,
    default_expt_cfg=calibration_defaults, job_client=client, use_queue=True, show=False)
walk_runner = CharacterizationRunner(
    station=station, ExptClass=FockPopulationSequentialHeraldExperiment,
    default_expt_cfg=population_defaults, job_client=client, use_queue=True, show=False)

# %% Cell 4: readout confusion for every sequential step (one job)
calibration_expt = confusion_runner.execute(reps=3000, postprocess=False,
                                            go_kwargs=dict(analyze=True, save=True))
CONFUSION_FNAME = str(calibration_expt.fname)
print(CONFUSION_FNAME)
condition_numbers = np.linalg.cond(
    np.moveaxis(calibration_expt.data["multiparity_confusion_matrices"], -1, 0))
print("condition numbers per readout step:", np.round(condition_numbers, 3))

# %% Cell 5: N = 1 walk from M1, all detunings 0: collective Rabi flop M1 <-> storage at
# 2 sqrt(sum g^2). Compare with the fixed-N model at the saved couplings (no fit).
walk_expt = walk_runner.execute(
    reps=500, occupations=[1, 0, 0, 0, 0], floquet_cycles=list(range(0, 200, 1)),
    multiparity_confusion_matrices=CONFUSION_FNAME, postprocess=False, show=False, log=True,
    go_kwargs=dict(analyze=True, save=True))
print(walk_expt.fname)

settings = walk_expt.cfg.expt
timing = walk_expt.recorded_derived_params()
couplings_mhz = np.array([timing["couplings_MHz"][s - 1] for s in STORAGE_MODES])
model = fixed_n_hamiltonian(photon_number=1, mode_count=1 + len(STORAGE_MODES),
                            detunings=settings.detunings, couplings_MHz=couplings_mhz,
                            physical_kerr_MHz=0.0)
cycles = np.asarray(walk_expt.data["xpts"], dtype=float)
fine = np.linspace(cycles.min(), cycles.max(), 1000)
walk_fig, walk_axes = walk_expt.display()
for step, mode in enumerate(walk_expt.data["ro_stors"]):
    theory = fock_number_traces(model, [settings.occupations], RO_STORS.index(mode),
                                fine * timing["floquet_cycle_us"])[0]
    walk_axes.plot(fine, theory, color=walk_axes.lines[step].get_color(), alpha=0.45, lw=3)
print(f"cycle {timing['floquet_cycle_us']:.5f} us, g = {np.round(1e3 * couplings_mhz, 3)} kHz, "
      f"collective Rabi period {1 / (2 * np.sqrt(np.sum(couplings_mhz ** 2))) / timing['floquet_cycle_us']:.1f} cycles")
plt.show()

# %% Cell 6: MBR campaign over M1, S1, S2, S4, S5 (no jobs). Mock check of the whole MBR
# acquisition path first (smoke: StarkCal, TimeTrace, ortho columns at q = 0 and 4).
from experiments.qsim.mbr_calibration_set import MBRCalibrationSetExperiment
from experiments.qsim.mbr_ham_tomo import MBRHamTomoExperiment
from experiments.qsim.mbr_ortho_column import MBROrthoColumnExperiment
from experiments.qsim.mbr_orthogonality import MBROrthogonalityExperiment
from experiments.qsim.mbr_stark_cal import MBRStarkCalExperiment
from experiments.qsim.mbr_campaign import (build_campaign, campaign_runner,
                                           fixed_n_occupations, smoke)

campaign = build_campaign(floquet_settings=FLOQUET, active_reset_settings=ACTIVE_RESET_DEFAULTS,
                          measurement_settings=MEASUREMENT_CONFIG_DEFAULTS,
                          modes=STORAGE_MODES, reps=1000)
N1_OCCUPATIONS = fixed_n_occupations(1, len(campaign.mode_labels))
print("modes:", campaign.mode_labels, "| sync cycles:", campaign.sync_cycles)
print("N = 1 basis:", N1_OCCUPATIONS)


def runner_for(JobClass):
    return campaign_runner(campaign, station, client, JobClass, use_queue=True)


# %% Cell 6b: mock smoke of the MBR path on the N = 1 basis (local, no queue, not logged)
station.use_mock_instruments()
try:
    smoke_products = smoke(station, swap_stors=STORAGE_MODES, occupations=N1_OCCUPATIONS[:2],
                           reps=10, sync_cycles=campaign.sync_cycles)
    print("smoke ok:", list(smoke_products))
finally:
    station.use_real_instruments()

# %% Cell 7: StarkCal of the five N = 1 occupations (5 jobs): closed cycle pairs 0..64
# (physical cycles 0..128), as in mbr_s4s7_n2.py cell 16. Saved: the tomography needs the manifest.
n1_calibration = MBRCalibrationSetExperiment(
    N1_OCCUPATIONS, cycle_pairs=np.arange(0, 65, dtype=int), swap_stors=campaign.modes,
    sync_cycles=campaign.sync_cycles, reps=1000)
n1_calibration.acquire(runner_for(MBRStarkCalExperiment), batch_size=1, log=True, show=False)
n1_calibration.analyze()
n1_calibration.display()
print("StarkCal jobs:", n1_calibration.job_ids)
print("phase deg/cycle:", {o: round(float(n1_calibration.phase_for(o)), 3)
                           for o in n1_calibration.occupations})
print("calibration manifest:", n1_calibration.save("n1_starkcal_0p45mA"))
plt.show()

# %% Cell 8: plan the q = [0, s, 2s] propagator matrices (no jobs): 15 ortho-column jobs
HAMTOMO_STEP = 10  # as jonginn's 08-28 / 09-16 N = 1 runs (q = 0, 10, 20)
hamtom_parts = MBRHamTomoExperiment.plan_three_depth(
    n1_calibration, campaign, N=1, step=HAMTOMO_STEP, reps=1000, batch_size=1)

# %% Cell 9: acquire the three 5 x 5 matrices, one Orthogonality per depth, each saved
ortho_runner = runner_for(MBROrthoColumnExperiment)
for part in hamtom_parts:
    part.acquire(ortho_runner, batch_size=1, log=True, show=False)
    part.analyze()
    print(f"q = {part.cycle}: jobs {part.job_ids} | manifest", part.save(f"n1_ortho_q{part.cycle}"))
hamtom = MBRHamTomoExperiment.from_parts(hamtom_parts, calibration=n1_calibration)

# %% Cell 10: tomography analysis (no jobs): GEVP at q = s, finite difference, shared step
hamtom_data = hamtom.analyze_shared_step(step=HAMTOMO_STEP)
print("manifest:", hamtom.save("n1_hamtomo_0p45mA"))
hamtom.display()
hamtom.display_shared_step()
plt.show()

# %% Cell 11: N = 1 at two more depths, q = 30 and 40 (10 jobs). Even q only: the StarkCal phase is
# known modulo 180 deg/cycle. Test: the GEVP eigenphase of M_q against M_0 must grow linearly in q
# (real energies); a q-dependent frame or SPAM error breaks the line.
import scipy.linalg

extra_parts = [MBROrthogonalityExperiment(N1_OCCUPATIONS, campaign.modes, cycle=q,
                                          calibration=n1_calibration,
                                          sync_cycles=campaign.sync_cycles, reps=1000)
               for q in (30, 40)]
for part in extra_parts:
    part.acquire(ortho_runner, batch_size=1, log=True, show=False)
    part.analyze()
    print(f"q = {part.cycle}: jobs {part.job_ids} | manifest", part.save(f"n1_ortho_q{part.cycle}"))
n1_parts = sorted(hamtom_parts + extra_parts, key=lambda part: part.cycle)


def gevp_phases_deg(parts):
    """-> {q: sorted eigenphases (deg) of M_q v = lambda M_0 v} for q > 0, and |lambda|."""
    m0 = parts[0].data.matrix
    out = {}
    for part in parts[1:]:
        values = scipy.linalg.eigvals(part.data.matrix, m0)
        order = np.argsort(np.angle(values))
        out[part.cycle] = (np.degrees(np.angle(values[order])), np.abs(values[order]))
    return out


n1_phases = gevp_phases_deg(n1_parts)
cycle_us = float(n1_calibration.children[0].recorded_derived_params()["floquet_cycle_us"])
for q, (phase, size) in n1_phases.items():
    print(f"q = {q:2d}: E/h (kHz) = {np.round(-phase / 360 / (q * cycle_us) * 1e3, 2)} | |lambda| {np.round(size, 3)}")
print("(the bright pair aliases past q = 40: 39.5 kHz x 40 x 0.316 us = 0.5 turn)")

# %% Cell 12: N = 2 walk from [2,0,0,0,0] (1 job), then |K| of M1 by a model fit with the couplings
# and cycle time fixed at the saved values. At zero detuning the star walk is the same for +K and -K.
walk2_expt = walk_runner.execute(
    reps=600, occupations=[2, 0, 0, 0, 0], floquet_cycles=list(range(0, 200, 1)),
    multiparity_confusion_matrices=CONFUSION_FNAME, postprocess=False, show=False, log=True,
    go_kwargs=dict(analyze=True, save=True))
print(walk2_expt.fname)
walk2_timing = walk2_expt.recorded_derived_params()
walk2_cycles = np.asarray(walk2_expt.data["xpts"], dtype=float)
walk2_mean = np.asarray(walk2_expt.data["n_mean_corrected"])
walk2_err = np.asarray(walk2_expt.data["n_err"])
walk2_couplings = np.array([walk2_timing["couplings_MHz"][s - 1] for s in STORAGE_MODES])


def walk2_model(kerr_khz, cycles=walk2_cycles):
    model = fixed_n_hamiltonian(photon_number=2, mode_count=1 + len(STORAGE_MODES),
                                detunings=[0.0] * len(STORAGE_MODES), couplings_MHz=walk2_couplings,
                                physical_kerr_MHz=kerr_khz / 1000)
    time_us = np.asarray(cycles) * walk2_timing["floquet_cycle_us"]
    return np.column_stack([fock_number_traces(model, [[2, 0, 0, 0, 0]], k, time_us)[0]
                            for k in range(len(RO_STORS))])


kerr_scan_khz = np.arange(0.0, 40.01, 0.25)
chi2 = np.array([np.nansum(((walk2_mean - walk2_model(-k)) / walk2_err) ** 2) for k in kerr_scan_khz])
best_kerr = kerr_scan_khz[np.argmin(chi2)]
inside = kerr_scan_khz[chi2 - chi2.min() < chi2.min() / walk2_mean.size]  # residual-scaled 1 sigma
print(f"|K| best {best_kerr:.2f} kHz, range {inside.min():.2f}..{inside.max():.2f} kHz, "
      f"chi2/point {chi2.min() / walk2_mean.size:.2f}")
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
axes[0].plot(kerr_scan_khz, chi2)
axes[0].set(xlabel="|K| / 2pi (kHz)", ylabel="chi2", yscale="log", title="[2,0,0,0,0] walk")
fine = np.linspace(0, walk2_cycles.max(), 800)
theory = walk2_model(-best_kerr, fine)
for k, mode in enumerate(RO_STORS):
    axes[1].plot(walk2_cycles, walk2_mean[:, k], ".", ms=3, color=f"C{k}", label=f"mode {mode}")
    axes[1].plot(fine, theory[:, k], color=f"C{k}", alpha=0.5, lw=2)
axes[1].set(xlabel="Floquet cycles", ylabel="mean n (corrected)", title=f"model at K = -{best_kerr:.2f} kHz")
axes[1].legend(ncol=5)
fig.tight_layout()
plt.show()
KERR_KHZ = -best_kerr  # sign from jonginn's 0.45 mA value (-3 kHz)

# %% Cell 13: StarkCal of the 15 N = 2 occupations (15 jobs, about 6 min each)
N2_OCCUPATIONS = fixed_n_occupations(2, len(campaign.mode_labels))
n2_calibration = MBRCalibrationSetExperiment(
    N2_OCCUPATIONS, cycle_pairs=np.arange(0, 65, dtype=int), swap_stors=campaign.modes,
    sync_cycles=campaign.sync_cycles, reps=1000)
n2_calibration.acquire(runner_for(MBRStarkCalExperiment), batch_size=1, log=True, show=False)
n2_calibration.analyze()
n2_calibration.display()
print("StarkCal jobs:", n2_calibration.job_ids)
print("phase deg/cycle:", {o: round(float(n2_calibration.phase_for(o)), 3)
                           for o in n2_calibration.occupations})
print("calibration manifest:", n2_calibration.save("n2_starkcal_0p45mA"))
plt.show()

# %% Cell 14: N = 2 matrices at q = 0, 10, 20 (45 jobs, 15 x 15 each)
n2_parts = MBRHamTomoExperiment.plan_three_depth(
    n2_calibration, campaign, N=2, step=HAMTOMO_STEP, reps=1000, batch_size=1)
for part in n2_parts:
    part.acquire(ortho_runner, batch_size=1, log=True, show=False)
    part.analyze()
    print(f"N2 q = {part.cycle}: jobs {part.job_ids} | manifest", part.save(f"n2_ortho_q{part.cycle}"))
n2_hamtom = MBRHamTomoExperiment.from_parts(n2_parts, calibration=n2_calibration)

# %% Cell 15: N = 2 tomography, and the fixed-N model at the walk Kerr (no fit of the spectrum)
n2_data = n2_hamtom.analyze_shared_step(step=HAMTOMO_STEP)
print("manifest:", n2_hamtom.save("n2_hamtomo_0p45mA"))
n2_model = fixed_n_hamiltonian(photon_number=2, mode_count=1 + len(STORAGE_MODES),
                               detunings=[0.0] * len(STORAGE_MODES),
                               couplings_MHz=n2_data.hardware.couplings_MHz,
                               physical_kerr_MHz=KERR_KHZ / 1000)
print(f"model E/h (kHz) at K = {KERR_KHZ:.2f} kHz:", np.round(np.sort(n2_model.energies_MHz) * 1e3, 2))
n2_hamtom.display()
n2_hamtom.display_shared_step()
plt.show()

# %% [markdown]
# ## Module gaps (TODO for a code session)
#
# Logic that lives in this notebook for now, and where it should go:
#
# 1. **Theory overlay on a walk** (cells 5, 12: `fixed_n_hamiltonian` + `fock_number_traces` per
#    readout step). The same code is in jonginn's `agp_sequential_ensemble_measurement.py`. ->
#    `FockPopulationSequentialReadoutExperiment.display(model=...)`, or a helper in
#    `fitting/qsim/`.
# 2. **Kerr fit from an N = 2 walk** (cell 12). The model has no loss, so damping takes the place of
#    Kerr dephasing and the fit is weak. -> an estimator in `fitting/qsim/` with an M1 and storage
#    decay (or a Lindblad model from `theory/`), so that |K| is not biased by loss.
# 3. **GEVP per depth** (`gevp_phases_deg`, cell 11), the direct test of the depth independence
#    of D and E. -> `fitting/qsim/mbr_propagator.py`, and a method on `MBRHamTomoExperiment`
#    for any list of q (not only [0, s, 2s]).
# 4. **Depth series beyond three depths** (cell 11 builds `MBROrthogonalityExperiment` by hand).
#    -> `MBRHamTomoExperiment.plan_depths(calibration, campaign, N, cycles)` next to
#    `plan_three_depth`.
# 5. **Theory for N >= 2** (cell 15): `analyze_shared_step` has a theory only for N = 1 (the
#    zero-detuning star). -> pass `kerr_MHz` (and detunings) and use `fixed_n_hamiltonian` for every N.
# 6. **Set-point settings** (`scramble_sync_cycles = 2` at 0.45 mA, cell 1). Each notebook sets
#    them again (jonginn changes the shared `FLOQUET_DEFAULTS` dict in place). -> keep them with
#    the set point in the config.
# 7. **Job id of an experiment object** (the vault note of cell 12 takes it from the file name).
#    -> a `job_id` attribute on the experiment that the runner returns.

# %% Cell 16: diagonal MBR time traces of [2,0,0,0,0] and [1,1,0,0,0] (2 jobs), with the N = 2
# StarkCal played on the pulse. Independent check of the N = 2 lines: the model at K ~ 0 gives
# lines at about -80, ~0, +78 kHz for [2,0,0,0,0]; the N = 2 tomography gave only -55 and +63.
from experiments.qsim.mbr_spectrum import MBRSpectrumExperiment
from experiments.qsim.mbr_time_trace import MBRTimeTraceExperiment

n2_trace = MBRSpectrumExperiment([[2, 0, 0, 0, 0], [1, 1, 0, 0, 0]], np.arange(0, 300, 2),
                                 campaign.modes, calibration=n2_calibration,
                                 sync_cycles=campaign.sync_cycles, reps=500)
n2_trace.acquire(runner_for(MBRTimeTraceExperiment), batch_size=1, log=True, show=False)
n2_trace.analyze()
n2_trace.display_occupations(occupations=n2_trace.occupations)
print("trace jobs:", n2_trace.job_ids, "| manifest:", n2_trace.save("n2_trace_20000_11000"))
plt.show()

# %% Cell 17: repeat of the N = 2 matrix at q = 10 (15 jobs): noise or systematic error?
n2_q10_repeat = MBROrthogonalityExperiment(N2_OCCUPATIONS, campaign.modes, cycle=HAMTOMO_STEP,
                                           calibration=n2_calibration,
                                           sync_cycles=campaign.sync_cycles, reps=1000)
n2_q10_repeat.acquire(ortho_runner, batch_size=1, log=True, show=False)
n2_q10_repeat.analyze()
print("N2 q = 10 repeat: jobs", n2_q10_repeat.job_ids, "| manifest", n2_q10_repeat.save("n2_ortho_q10_repeat"))

# %% Cell 18: N = 2 at a smaller step, q = 4 and 8 (30 jobs; q = 0 is reused). Is the N = 2 error a
# rate (frame-like: the same wrong energies) or does it build up with evolution time?
n2_small = [MBROrthogonalityExperiment(N2_OCCUPATIONS, campaign.modes, cycle=q,
                                       calibration=n2_calibration,
                                       sync_cycles=campaign.sync_cycles, reps=1000)
            for q in (4, 8)]
for part in n2_small:
    part.acquire(ortho_runner, batch_size=1, log=True, show=False)
    part.analyze()
    print(f"N2 small q = {part.cycle}: jobs {part.job_ids} | manifest", part.save(f"n2_ortho_q{part.cycle}"))
n2_small_tomo = MBRHamTomoExperiment.from_parts([n2_parts[0]] + n2_small, calibration=n2_calibration)
n2_small_data = n2_small_tomo.analyze_shared_step(step=4)
print("manifest:", n2_small_tomo.save("n2_hamtomo_step4_0p45mA"))

# %% Cell 19: two-mode dimer M1-S1 (Floquet with S1 only). N = 1 (2 states) and N = 2 (3 states:
# |2,0>, |1,1>, |0,2>): StarkCal, then M_q at q = 0, 10, 20 (5 + 15 jobs). Model: N = 1 at +/-g,
# N = 2 at 0 and about +/-sqrt(2) g (plus K). Does the small N = 2 sector fail the same way?
dimer = build_campaign(floquet_settings=FLOQUET, active_reset_settings=ACTIVE_RESET_DEFAULTS,
                       measurement_settings=MEASUREMENT_CONFIG_DEFAULTS, modes=[1], reps=1000)
dimer_runner = lambda JobClass: campaign_runner(dimer, station, client, JobClass, use_queue=True)
dimer_results = {}
for N in (1, 2):
    occupations = fixed_n_occupations(N, 2)
    calibration = MBRCalibrationSetExperiment(occupations, cycle_pairs=np.arange(0, 65, dtype=int),
                                              swap_stors=dimer.modes, sync_cycles=dimer.sync_cycles,
                                              reps=1000)
    calibration.acquire(dimer_runner(MBRStarkCalExperiment), batch_size=1, log=True, show=False)
    calibration.analyze()
    print(f"dimer N={N} StarkCal jobs {calibration.job_ids}, phase deg/cycle",
          {o: round(float(calibration.phase_for(o)), 3) for o in calibration.occupations},
          "| manifest", calibration.save(f"dimer_n{N}_starkcal"))
    parts = MBRHamTomoExperiment.plan_three_depth(calibration, dimer, N=N, step=HAMTOMO_STEP,
                                                  reps=1000, batch_size=1)
    for part in parts:
        part.acquire(dimer_runner(MBROrthoColumnExperiment), batch_size=1, log=True, show=False)
        part.analyze()
        part.save(f"dimer_n{N}_ortho_q{part.cycle}")
    tomo = MBRHamTomoExperiment.from_parts(parts, calibration=calibration)
    data = tomo.analyze_shared_step(step=HAMTOMO_STEP)
    print(f"dimer N={N} manifest:", tomo.save(f"dimer_n{N}_hamtomo"))
    model = fixed_n_hamiltonian(photon_number=N, mode_count=2, detunings=[0.0],
                                couplings_MHz=data.hardware.couplings_MHz, physical_kerr_MHz=-0.003)
    print(f"dimer N={N} model E/h (kHz):", np.round(np.sort(model.energies_MHz) * 1e3, 2))
    dimer_results[N] = (calibration, parts, tomo)

# %% Cell 20: dimer off-diagonal and cross-sector time traces (12 jobs, cycles 0..98). Model-light
# test of N = 1 contamination in the N = 2 matrices: prepare an N = 2 state, decode an N = 1
# state. Pure N = 2 gives zero there; N = 2 -> N = 2 traces must show only 0 and +/-158 kHz.
def dimer_trace_overrides(pairs, cycles, reps=500):
    cal = {1: dimer_results[1][0], 2: dimer_results[2][0]}
    out = []
    for initial, final in pairs:
        c = cal[sum(final)]
        out.append(MBRTimeTraceExperiment.job_config(
            initial, final, cycles, dimer.modes, phase_per_cycle_deg=float(c.phase_for(tuple(final))),
            calibration_manifest=c.manifest_path, sync_cycles=dimer.sync_cycles, reps=reps))
    return out


DIMER_PAIRS = ([((2, 0), (1, 1)), ((1, 1), (2, 0)), ((1, 1), (0, 2)), ((0, 2), (1, 1)), ((2, 0), (0, 2))]
               + [((a), (b)) for a in ((2, 0), (1, 1), (0, 2)) for b in ((1, 0), (0, 1))]
               + [((1, 0), (0, 1))])
DIMER_CYCLES = list(range(0, 100, 2))
dimer_trace_runner = dimer_runner(MBRTimeTraceExperiment)

# %% Cell 20a: mock run of two pairs at two depths
station.use_mock_instruments()
try:
    mock_traces = dimer_trace_runner.execute(overrides=dimer_trace_overrides(DIMER_PAIRS[:1] + DIMER_PAIRS[5:6], [0, 2], reps=5),
                                             batch_size=2, log=False, show=False)
    print("mock ok:", [type(t).__name__ for t in mock_traces])
finally:
    station.use_real_instruments()

# %% Cell 20b: the 12 traces on the device, then FFT of each complex return
dimer_traces = dimer_trace_runner.execute(overrides=dimer_trace_overrides(DIMER_PAIRS, DIMER_CYCLES),
                                          batch_size=1, log=True, show=False)
dimer_trace_ids = list(dimer_trace_runner.last_job_ids)
print("dimer trace jobs:", dimer_trace_ids)
dt_us = 2 * float(dimer_results[1][0].children[0].recorded_derived_params()["floquet_cycle_us"])
fig, axes = plt.subplots(3, 4, figsize=(18, 10))
for axis, (pair, trace) in zip(axes.flat, zip(DIMER_PAIRS, dimer_traces)):
    trace.analyze()
    a = np.asarray(trace.data["complex_return"])
    f = np.fft.fftshift(np.fft.fftfreq(4 * len(a), dt_us)) * 1e3
    spectrum = np.abs(np.fft.fftshift(np.fft.fft(a - 0 * a.mean(), 4 * len(a)))) / len(a)
    axis.plot(f, spectrum, "k-")
    for line in (-158.9, -79.1, 0, 79.1, 157.4):
        axis.axvline(line, color="C3" if abs(abs(line) - 79.1) < 1 else "C0", alpha=0.4)
    axis.set(title=f"{pair[0]} -> {pair[1]}  max|A| {np.abs(a).max():.2f}", xlim=(-400, 400), xlabel="kHz")
fig.suptitle("dimer traces: blue = N = 2 lines (0, +/-158), red = N = 1 lines (+/-79)")
fig.tight_layout()
plt.show()

# %% [markdown]
# 2026-11-22/23: the cause of the N = 2 failure is a timing phase omega_j L_i in off-diagonal
# elements (vault note "HamTomo - off-diagonal phase and the encoder pad"); fix encoder_pad_us,
# commit 409e2de. At 0.25 mA N = 1, 2, 3 work with pads (20261122_ham_tomo_dimer_0p25mA.py).
# Cell 21 repeats N = 2 here, at 0.45 mA, with pads. Run cells 2 (single shot: the board restart of
# 2026-11-22 rotated the readout), 4 and 5 (walk check) first.

# %% Cell 21: N = 2 with encoder pads at 0.45 mA (M1, S1, S2, S4, S5): fresh StarkCal (15 jobs),
# pads, M_q at q = 0, 10, 20 (45 jobs), shared-step fit, model at K = -3 kHz. Stops before 05:15.
import datetime
import importlib
import experiments.qsim.mbr_ramsey, experiments.qsim.mbr_time_trace, experiments.qsim.mbr_stark_cal
import experiments.qsim.mbr_ortho_column, experiments.qsim.mbr_campaign
import experiments.qsim.mbr_calibration_set, experiments.qsim.mbr_orthogonality, experiments.qsim.mbr_ham_tomo
for module in (experiments.qsim.mbr_ramsey, experiments.qsim.mbr_time_trace, experiments.qsim.mbr_stark_cal,
               experiments.qsim.mbr_ortho_column, experiments.qsim.mbr_campaign,
               experiments.qsim.mbr_calibration_set, experiments.qsim.mbr_orthogonality,
               experiments.qsim.mbr_ham_tomo):
    importlib.reload(module)
from experiments.qsim.mbr_stark_cal import MBRStarkCalExperiment
from experiments.qsim.mbr_ortho_column import MBROrthoColumnExperiment
from experiments.qsim.mbr_calibration_set import MBRCalibrationSetExperiment
from experiments.qsim.mbr_orthogonality import MBROrthogonalityExperiment
from experiments.qsim.mbr_ham_tomo import MBRHamTomoExperiment
from experiments.qsim.mbr_campaign import campaign_runner, encoder_pads_us, fixed_n_occupations

DEADLINE = datetime.datetime(2026, 11, 23, 5, 15)
pad045 = {}
occupations = fixed_n_occupations(2, len(campaign.mode_labels))
calibration = MBRCalibrationSetExperiment(occupations, cycle_pairs=np.arange(0, 65, dtype=int),
                                          swap_stors=campaign.modes, sync_cycles=campaign.sync_cycles,
                                          reps=1000)
calibration.acquire(campaign_runner(campaign, station, client, MBRStarkCalExperiment),
                    batch_size=1, log=True, show=False)
calibration.analyze()
print("P045 StarkCal jobs", calibration.job_ids[0], "..", calibration.job_ids[-1], "| manifest",
      calibration.save("pad_n2_starkcal_0p45mA"))
station.use_mock_instruments()
try:
    pads = encoder_pads_us(station, campaign, occupations)
finally:
    station.use_real_instruments()
print("P045 pads (us): max", round(max(pads.values()), 3))
ortho_runner = campaign_runner(campaign, station, client, MBROrthoColumnExperiment)
parts = MBRHamTomoExperiment.plan_three_depth(calibration, campaign, N=2, step=10, reps=1000, batch_size=1)
for part in parts:
    overrides = part.job_overrides()
    for initial, override in zip(part.occupations, overrides):
        override["encoder_pad_us"] = pads[tuple(initial)]
    children, ids = [], []
    for override in overrides:
        if datetime.datetime.now() > DEADLINE:
            break
        children += list(ortho_runner.execute(overrides=[override], batch_size=1, log=True, show=False))
        ids += list(ortho_runner.last_job_ids)
    part.children, part.job_ids, part.data = children, ids, {}
    print(f"P045 q = {part.cycle}: jobs {ids[0]}..{ids[-1]} ({len(ids)} of {len(overrides)})")
    if len(ids) < len(overrides):
        print("P045 DEADLINE reached; stopped")
        break
    part.analyze()
    part.save(f"pad_n2_ortho_q{part.cycle}_0p45mA")
else:
    tomo = MBRHamTomoExperiment.from_parts(parts, calibration=calibration)
    data = tomo.analyze_shared_step(step=10)
    print("P045 manifest:", tomo.save("pad_n2_hamtomo_0p45mA"))
    model = fixed_n_hamiltonian(photon_number=2, mode_count=5, detunings=[0.0] * 4,
                                couplings_MHz=data.hardware.couplings_MHz, physical_kerr_MHz=-0.003)
    print("P045 model E/h (kHz) at K = -3 kHz:", np.round(np.sort(model.energies_MHz) * 1e3, 2))
    pad045 = dict(calibration=calibration, pads=pads, parts=parts, tomo=tomo)
