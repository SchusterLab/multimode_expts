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
# # Multiparity calibration and central-boson population measurements
#
# Run the acquisition cells you need. Each runner returns the measured Experiment;
# its analyze() calculates the multiparity results before the worker saves the JOB.
# Pass the calibration HDF5 filename so corrected populations and moments are saved
# with each measurement. Plot the saved results directly.
#
# One calibration JOB prepares Fock 0..3. Each FockPopulationExperiment JOB measures
# one occupation and read mode over cycles. AGP classes orchestrate those JOBs from
# this notebook and assemble their moments into C1/C2; they do not run on the worker.
# Assembled HDF5s contain their own arrays, with manifests pointing to the layer below.
# ro_stor=0 selects M1; positive values are physical storage IDs.

# %% tags=["imports"]
# %load_ext autoreload
# %autoreload 2

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import display
from slab import AttrDict

from experiments import CharacterizationRunner, MultimodeStation
from experiments.qsim.agp import CentralBosonAGPDisorderScan
from experiments.qsim.fock_population import FockPopulationExperiment
from experiments.qsim.fock_prep_herald import FockPrepHeraldProgram, HeraldedConfusionMatrixExperiment
from experiments.qsim.multiparity_confusion_matrix import MultiParityConfusionMatrixExperiment
from experiments.qsim.notebook_helpers.defaults import ACTIVE_RESET_DEFAULTS, FLOQUET_DEFAULTS
from theory.qsim.central_boson import fixed_n_hamiltonian
from job_server import JobClient

# %% [markdown]
# ## 1. Station and worker
#
# These are the configuration versions used by the existing measurement notebook.
# Constructing the runners below does not submit measurements.

# %% tags=["station"]
user = "jonginn"
config_dict = {'hardware_config': 'CFG-HW-20261208-00110',
 'multiphoton_config': 'CFG-MP-20260121-00001',
 'man1_storage_swap': 'CFG-M1-20261208-00112',
 'floquet_storage_swap': 'CFG-FL-20261208-00250'}

client = JobClient()
health = client.health_check()
print(f"Server status: {health['status']}")
client.print_queue()


station = MultimodeStation(
    user=user,
    experiment_name="261111AGPlowKerr",
    project="AGP",
    log_measurements=True,
    hardware_config=config_dict["hardware_config"],
    multiphoton_config=config_dict["multiphoton_config"],
    storage_man_file=config_dict["man1_storage_swap"],
    floquet_file=config_dict["floquet_storage_swap"],
)

# %% jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}
FLOQUET_DEFAULTS['scramble_sync_cycles'] = 2

# %% tags=["defaults"]
# HERALD = True: one qubit readout after each Fock ladder (prep_herald="end"). The population
# jobs and the confusion matrix then use only the shots where it reads g; all shots stay in
# the files. HERALD = False: the measurement as before.
HERALD = True

STORAGE_MODES = [2, 3, 5, 7]
common_defaults = AttrDict(dict(
    expts=1, reps=1, rounds=1, qubits=[0], f0g1_cavity=1,
    normalize=False, active_reset=True, man_reset=True,
    storage_reset=STORAGE_MODES, pre_relax_delay=100, relax_delay=200,
    postpulse=True, init_fock=False, init_stor=0, ro_stor=0,
    readout="multiparity", parity_fast=False,
    cond_sec_phase=-90, phase_second_pulse=180,
    swap_stors=STORAGE_MODES, update_phases=True,
    detunings=[0.0, 0.0, 0.0, 0.0],
))
common_defaults.update(ACTIVE_RESET_DEFAULTS)
common_defaults.update(FLOQUET_DEFAULTS)

# Calibration uses Qsim's prepulse; FockPopulationProgram prepares in core_pulses.
calibration_defaults = AttrDict(dict(common_defaults, prepulse=True))
population_defaults = AttrDict(dict(
    common_defaults, prepulse=False, occupations=[3, 0, 0, 0, 0],
    floquet_cycles=[0], swept_params=["floquet_cycle"],
))
if HERALD:
    # The heralded calibration prepares Fock 0..3 with the population ladder, not the prepulse.
    calibration_defaults.update(prepulse=False, prep_herald="end")
    population_defaults.prep_herald = "end"

# %% tags=["runners"]
confusion_matrix_runner = CharacterizationRunner(
    station=station,
    ExptClass=HeraldedConfusionMatrixExperiment if HERALD else MultiParityConfusionMatrixExperiment,
    default_expt_cfg=calibration_defaults,
    job_client=client,
    use_queue=True,
    show=False,
)

population_runner = CharacterizationRunner(
    station=station,
    ExptClass=FockPopulationExperiment,
    ExptProgram=FockPrepHeraldProgram if HERALD else None,  # None: FockPopulationProgram
    default_expt_cfg=population_defaults,
    job_client=client,
    use_queue=True,
    show=False,
)

# %% [markdown]
# ## 2. Fock 0..3 readout calibration: one JOB
#
# The Experiment owns the prepared-state sweep and stores C[prepared, measured]
# in data["multiparity_confusion_matrix"]. No additional population JOBs or
# manual matrix construction are needed. With HERALD, the job is
# HeraldedConfusionMatrixExperiment: the same matrix from the shots whose herald reads g,
# and the kept shots of each row in data["multiparity_confusion_matrix_shot_counts"].

# %% tags=["calibration"]
calibration_expt = confusion_matrix_runner.execute(reps=8000, postprocess=False)
print(calibration_expt.fname)

# %% tags=["calibration_display"]
calibration_expt.display()
print("Confusion matrix condition number:",
      np.linalg.cond(calibration_expt.data["multiparity_confusion_matrix"]))

# %% tags=["calibration_reference"]
CONFUSION_MATRIX_FNAME = str(calibration_expt.fname)
# To reuse a saved calibration, replace the assignment above with its full HDF5 filename.

# %% [markdown]
# ## 3. Population evolution from one initial occupation
#
# Each measured mode uses a fresh preparation and a separate JOB. The worker
# saves raw and corrected populations, mean n mod 4, and shot errors through
# FockPopulationExperiment.analyze(). postpulse=True swaps the selected storage
# into M1 before readout.

# %% tags=["walk_settings"]
swap_stors = list(STORAGE_MODES)
meas_stors = [0] + swap_stors
occupations = [3, 0, 0, 0, 0]
detunings = [0.0, 0.0, 0.0, 0.0]  # MHz
floquet_cycles = list(range(0, 300, 1))

# %% tags=["walk_acquire"]
walk_expts = []
for meas_stor in meas_stors:
    walk_expt = population_runner.execute(
        reps=1000,
        occupations=occupations,
        swap_stors=swap_stors,
        storage_reset=swap_stors,
        ro_stor=meas_stor,
        detunings=detunings,
        floquet_cycles=floquet_cycles,
        multiparity_confusion_matrix=CONFUSION_MATRIX_FNAME,
        postprocess=False, show=False, log=True,
    )
    walk_expts.append(walk_expt)
    print(walk_expt.fname)
    if HERALD:
        print(f"  kept fraction (herald reads g): {np.mean(walk_expt.data['kept_fraction']):.3f}")

# %% tags=["walk_display"]
walk_fig, walk_axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
for walk_expt in walk_expts:
    data = walk_expt.data
    mode = walk_expt.cfg.expt.ro_stor
    
    # walk_axes[0].scatter(data["xpts"], data["nmod4_mean"], label=f"Raw, Mode {mode}")
    # walk_axes[1].scatter(data["xpts"], data["nmod4_mean_corrected"],
    #                   label=f"Corrected, Mode {mode}")
    walk_axes[0].plot(data["xpts"], data["nmod4_mean"], label=f"Raw, Mode {mode}")
    walk_axes[1].plot(data["xpts"], data["nmod4_mean_corrected"],
                      label=f"Corrected, Mode {mode}")
for axis in walk_axes:
    axis.set(xlabel="Floquet cycles", ylabel="Mean n mod 4")
    axis.legend()
walk_fig.tight_layout()
plt.show()

# %% jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}
for walk_expt in walk_expts:
    print(walk_expt.fname)

# %% [markdown]
# ### Optional: compare population evolution with the fixed-N Hamiltonian
#
# Use each JOB's recorded Floquet timing and couplings. The physical Kerr is
# supplied separately. This comparison uses H/h in MHz with onsite storage
# energies -detuning. For the N=3 input above, number and number modulo 4 agree.

# %% tags=["theory_settings"]
KERR_KHZ = -47.0  # K / (2*pi), including its sign.

# %% tags=["walk_theory"]
theory_axis = walk_axes[1]
for line in list(theory_axis.lines):
    if line.get_label().startswith("Theory,"):
        line.remove()
measured_colors = {line.get_label(): line.get_color() for line in theory_axis.lines}

for plot_index, walk_expt in enumerate(walk_expts):
    settings = walk_expt.cfg.expt
    storages = list(settings.swap_stors)
    initial_occupation = tuple(settings.occupations)
    readout_storage = settings.ro_stor
    readout_index = [0, *storages].index(readout_storage)
    timing = walk_expt.recorded_derived_params()
    cycle_us = float(timing["floquet_cycle_us"])
    couplings_mhz = np.array([timing["couplings_MHz"][storage - 1] for storage in storages])
    if settings.get("zero_floquet_gain", False):
        couplings_mhz[:] = 0.0
    detunings_mhz = settings.get("detunings")
    if detunings_mhz is None or detunings_mhz is False or len(detunings_mhz) == 0:
        detunings_mhz = np.zeros(len(storages))

    model = fixed_n_hamiltonian(
        photon_number=sum(initial_occupation),
        mode_count=1 + len(storages),
        detunings=detunings_mhz,
        couplings_MHz=couplings_mhz,
        physical_kerr_MHz=KERR_KHZ / 1000,
    )
    cycles = np.asarray(walk_expt.data["xpts"], dtype=float)
    theory_cycles = np.linspace(cycles.min(), cycles.max(), max(1000, len(cycles)))
    time_us = theory_cycles * cycle_us
    initial_index = model.fock_index[initial_occupation]
    eigenstate_amplitudes = model.states[initial_index, :].conj()
    phases = np.exp(-2j * np.pi * model.energies_MHz[:, None] * time_us[None, :])
    state = model.states @ (eigenstate_amplitudes[:, None] * phases)
    probability = np.abs(state) ** 2
    theory_mean_number = np.asarray(model.fock_basis)[:, readout_index] @ probability
    color = measured_colors.get(f"Corrected, Mode {readout_storage}", f"C{plot_index % 10}")
    theory_axis.plot(theory_cycles, theory_mean_number, color=color, alpha=0.45,
                     linewidth=3, label=f"Theory, Mode {readout_storage}")
    print(f"Mode {readout_storage}: input={initial_occupation}, K={KERR_KHZ:g} kHz, "
          f"cycle={cycle_us:.6f} us, g={np.round(1000 * couplings_mhz, 3)} kHz")

theory_axis.legend(ncol=2)
walk_fig.tight_layout()
display(walk_fig)

# %% [markdown]
# ## 4. Central-boson population JOBs and correlations
#
# One population JOB per selected occupation, disorder strength and direction.
# from_pattern() plans the fixed-photon-number occupations, excluding states with
# zero initial probe. acquire() submits them through the
# population runner in batches. Here ro_stor=direction measures autocorrelations;
# direction=0 selects M1 Kerr, n_M1(n_M1-1)/2; other directions select storage number.
#
# Each JOB saves first and second moments. scan.analyze() combines them into
# sector-averaged C1/C2 and integrates C1 with the AGP kernel over the measured
# time window. The stored agp is g^2 ||A_mu||^2, without a fit or decay correction.

# %% tags=["agp_settings"]
BASE_FILE_NAME = '261114_Storage_and_Kerr_directions_at_45e-3mA' + ('_herald' if HERALD else '')
name_genrator = lambda string: BASE_FILE_NAME+str(string)

TOTAL_PHOTONS = 3
# AGP_DIRECTIONS = [2, 5, 1, 4]  # 0: M1 Kerr; storage number: e.g. 7. Both: [0, 7].
# # DISORDER_RMS_KHZ = np.arange(0, 41, 4)# [0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200] #for kerr it was [20, 40, 60, 80, 100, 120, 140, 160, 180, 200]
# DISORDER_RMS_KHZ_DICT = {
#     0: [0, 6, 13, 17, 22, 28, 31, 33, 34, 35, 37, 41, 47, 57, 70, 88, 110, 140, 170, 200],
#     2: [0, 4, 6, 8, 9, 10, 11, 13, 16, 20, 26, 33, 42, 60, 85, 120],
#     5: [0, 5, 10, 13, 15, 16, 17, 18, 19, 20, 22, 25, 30, 35, 50, 75, 110],
#     1: [0, 5, 9, 11, 13, 14, 15, 16, 19, 23, 28, 36, 45, 60, 85, 120],
#     4: [0, 4, 8, 11, 14, 18, 23, 28, 33, 38, 44, 50, 56, 63, 72, 85, 110],
# }
AGP_DIRECTIONS = [2, 5, 1, 4]  # 0 (Kerr) is complete
DISORDER_RMS_KHZ_DICT = {
    # 0: done, JOB-20261114-00021 – 00120
    2: [33, 42, 60, 85, 120],  # 0–26 done, JOB-20261114-00121 – 00285
    5: [0, 5, 10, 13, 15, 16, 17, 18, 19, 20, 22, 25, 30, 35, 50, 75, 110],
    1: [0, 5, 9, 11, 13, 14, 15, 16, 19, 23, 28, 36, 45, 60, 85, 120],
    4: [0, 4, 8, 11, 14, 18, 23, 28, 33, 38, 44, 50, 56, 63, 72, 85, 110],
}

# {
    
#     5 : [0, 4, 7, 9, 10, 11, 12, 13, 15, 17, 21, 26, 33, 40],
#     7: [0, 4, 8, 11, 13, 14, 15, 16, 17, 18, 20, 22, 25, 29, 35, 40],
#     0: [0, 10, 25, 38, 48, 54, 57, 59, 60, 61, 63, 66, 72, 82, 95, 110], #[10, 30, 47, 55, 59, 61, 65, 73, 90, 110]
#     # 4: [0, 4, 8, 11, 14, 18, 25, 35, 50],
#     # 6: [0, 4, 9, 15, 22, 29, 36, 46, 60],
# }
AGP_REPS = 500 #for Kerr it was 1000
AGP_CYCLES = list(range(0, 800, 4)) #for Kerr it was (0, 800, 1)
AGP_BATCH_SIZE = 1
AGP_MU_KHZ = 10  # None: g * L / D; set e.g. 5.915 to choose mu explicitly.

DISORDER_PATTERN = np.array([-0.70675335, 0.19463085, -1.03457499, 1.54669749])
DISORDER_PATTERN -= np.mean(DISORDER_PATTERN)
# from_pattern() normalizes the pattern to unit RMS before scaling by W.

# %% tags=["agp_acquire"]
disorder_scans = {}
for direction in AGP_DIRECTIONS:
    DISORDER_RMS_KHZ = DISORDER_RMS_KHZ_DICT[direction]
    scan = CentralBosonAGPDisorderScan.from_pattern(
        DISORDER_RMS_KHZ, DISORDER_PATTERN,
        photon_sector_number=TOTAL_PHOTONS,
        direction=direction,
        ro_stor=direction,
        swap_stors=STORAGE_MODES,
        cycles=AGP_CYCLES,
        calibration=CONFUSION_MATRIX_FNAME,
        notes=f"Central-boson correlations, direction {direction}",
    )
    scan.acquire(
        population_runner, 
        name = name_genrator(direction),
        batch_size=AGP_BATCH_SIZE, reps=AGP_REPS,
        storage_reset=STORAGE_MODES, postprocess=False, show=False, log=True,
    )
    scan.analyze(mu=AGP_MU_KHZ)
    disorder_scans[direction] = scan
    for part in scan.children:
        kept = (f", kept fraction {np.mean(part.data['kept_fraction']):.3f}"
                if "kept_fraction" in part.data else "")
        print(f"Direction {direction}, W={part.disorder_khz:g} kHz: "
              f"{len(part.children)} population JOBs, {len(part.cycles)} cycles{kept}")

# %% jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}
# change mu and reanalyze if needed
REANALYZE = False
if REANALYZE:
    AGP_MU_KHZ = 20
    scan.analyze(mu=AGP_MU_KHZ)

# %% tags=["agp_display"]
raw = False  # True selects uncorrected correlations.
suffix = "" if raw else "_corrected"
for direction, scan in disorder_scans.items():
    moments = (1, 2) if "C2" in scan.data else (1,)
    fig, axes = plt.subplots(1, len(moments), figsize=(6 * len(moments), 4),
                             sharex=True, squeeze=False)
    for axis, moment in zip(axes[0], moments):
        key = f"C{moment}"
        for part in scan.children:
            axis.plot(part.data["cycles"], part.data[key + suffix],
                      label=f"W={part.disorder_khz:g} kHz")
        axis.set(xlabel="Floquet cycles", ylabel="Ensemble-averaged correlation",
                 title=f"Direction {direction}, moment {moment} ({'raw' if raw else 'corrected'})")
        axis.legend()
    fig.tight_layout()
    plt.show()

# %% tags=["agp_integral_display"]
for scan in disorder_scans.values():
    scan.display()
    plt.show()

# %% [markdown]
# ## 5. Save the assembled layers
#
# Each direction has its own scan. save() writes each unsaved AGP part and then
# the disorder scan under the experiment's assembled_data directory. Each layer
# stores its arrays (including agp or agp_list) in HDF5 and a YAML manifest
# pointing to the layer below. The used mu is stored beside each AGP value.
# Shots remain in the original population JOB files.
#
# Use from_h5file("path/to/scan.h5") for an arrays-only view, or
# from_manifest("path/to/scan.yaml") to load the layers for reanalysis.

# %% tags=["assemble"]
for direction, scan in disorder_scans.items():
    manifest_path = scan.save(name_genrator(direction))
    print(f"Direction {direction}: {manifest_path}")

# %% tags=["disorder_display"]
for scan in disorder_scans.values():
    moments = (1, 2) if "C2" in scan.data else (1,)
    for moment in moments:
        fig, axis = scan.display_correlation(moment=moment, raw=False)
        plt.show()
        plt.close(fig)

# %% jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}
disorder_scans[0].display_spectrum()

# %% [markdown] jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}
# ## 6. Addendum

# %% jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}
# Second scan: higher W. It needs a new name, because the first scan's names are taken.
# TOTAL_PHOTONS, AGP_DIRECTIONS, AGP_REPS, AGP_CYCLES, AGP_BATCH_SIZE, AGP_MU_KHZ and
# DISORDER_PATTERN are the same as in the first scan.
BASE_FILE_NAME_HIGH_W = '261113_Storage_and_Kerr_directions_highW_at_0p25mA' + ('_herald' if HERALD else '')
name_generator_high_w = lambda direction: BASE_FILE_NAME_HIGH_W + str(direction)
DISORDER_RMS_KHZ_DICT_HIGH_W = {
    5: [60, 80, 100, 120, 140, 160, 180, 200],
    7: [60, 80, 100, 120, 140, 160, 180, 200],
    0: [120, 140, 150, 160, 180, 200],
}



# %% jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}
disorder_scans_high_w = {}
for direction in AGP_DIRECTIONS:
    scan = CentralBosonAGPDisorderScan.from_pattern(
        DISORDER_RMS_KHZ_DICT_HIGH_W[direction], DISORDER_PATTERN,
        photon_sector_number=TOTAL_PHOTONS,
        direction=direction,
        ro_stor=direction,
        swap_stors=STORAGE_MODES,
        cycles=AGP_CYCLES,
        calibration=CONFUSION_MATRIX_FNAME,
        notes=f"Central-boson correlations, direction {direction}, high W",
    )
    # acquire() saves each W when its jobs are done, then the whole scan.
    scan.acquire(
        population_runner,
        name=name_generator_high_w(direction),
        batch_size=AGP_BATCH_SIZE, reps=AGP_REPS,
        storage_reset=STORAGE_MODES, postprocess=False, show=False, log=True,
    )
    scan.analyze(mu=AGP_MU_KHZ)
    disorder_scans_high_w[direction] = scan


# %% jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}
raw = False  # True selects uncorrected correlations.
suffix = "" if raw else "_corrected"
for direction, scan in disorder_scans_high_w.items():
    moments = (1, 2) if "C2" in scan.data else (1,)
    fig, axes = plt.subplots(1, len(moments), figsize=(6 * len(moments), 4),
                             sharex=True, squeeze=False)
    for axis, moment in zip(axes[0], moments):
        key = f"C{moment}"
        for part in scan.children:
            axis.plot(part.data["cycles"], part.data[key + suffix],
                      label=f"W={part.disorder_khz:g} kHz")
        axis.set(xlabel="Floquet cycles", ylabel="Ensemble-averaged correlation",
                 title=f"Direction {direction}, moment {moment} ({'raw' if raw else 'corrected'})")
        axis.legend()
    fig.tight_layout()
    plt.show()
    scan.display()
    plt.show()


# %% jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}
# acquire() already saved every W and each scan, and saved data is never overwritten.
# So this cell saves only a scan that is not saved yet, and prints where each scan is.
for direction, scan in disorder_scans_high_w.items():
    if scan.manifest_path is None:
        scan.save(name_generator_high_w(direction))
    print(f"Direction {direction}: {scan.manifest_path}")


# %% [markdown] jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}
# # (Optional) Debuggings

# %% [markdown] jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}
# ## 1. Disorder Strength

# %% jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}
from experiments.qsim.fock_population_2d import FockPopulation2DExperiment

population_2d_runner = CharacterizationRunner(
    station=station,
    ExptClass=FockPopulation2DExperiment,
    default_expt_cfg=population_defaults,
    job_client=client,
    use_queue=True,
    show=False,
)

# %% jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}
# the below expt config over
mode = [4, 5, 6, 7]
detuningss = [[detuning]*4 for detuning in np.linspace(-0.008, 0.012, 41)] 
cycles = list(range(0, 1200, 4))

population_2d_expt = population_2d_runner.execute(
    reps=300,
    swap_stors=mode,
    storage_reset=mode,
    occupations=[1, 0, 0, 0, 0],
    ro_stor=0,
    detuningss=detuningss,
    floquet_cycles=cycles,
    multiparity_confusion_matrix=CONFUSION_MATRIX_FNAME,
    postprocess=False,
    show=False,
    log=True,
)


# %% jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}
population_2d_expt.display()
plt.show()

# %% jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}
from pathlib import Path
from experiments.qsim.agp import CentralBosonAGPDisorderScan


DIRECTORY = Path(r'C:\experiments\261111AGPlowKerr\assembled_data')
s2 = CentralBosonAGPDisorderScan.from_saved_parts(
    '261114_Storage_and_Kerr_directions_at_45em3mA_herald2', DIRECTORY,  # "45em3mA", not "45e-3mA"
    notes="S2, all 16 W: W 0-26 before the stop (matrix JOB-20261114-00015), W 33-120 after (JOB-20261114-00298)")
s2.analyze(mu=10); s2.display()
s2.save('261114_Storage_and_Kerr_directions_at_45e-3mA_herald2_all', directory=DIRECTORY)

# %% jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}
