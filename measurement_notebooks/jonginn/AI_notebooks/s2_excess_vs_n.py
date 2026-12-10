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
# # S2 readout excess vs photon number: Fock 2 in M1 (Claude for jonginn, 2026-12-09)
#
# Follows `walk_s2_check.py`. At cycle 0 (no Floquet pulse) S2 reads 0.00 photon with Fock 1
# in M1 and 0.34-0.44 with Fock 3; S3, S5, S7 read 0.14-0.17 with Fock 3. This adds Fock 2:
# read S2, S3, S5, S7 at cycles 0..9, with the expt settings of JOB-20261209-00001 (only
# `occupations`, `ro_stor` and `floquet_cycles` change). 4 short jobs. Coupler 0.15 mA, not changed.
#
# Run as a script (`pixi run python s2_excess_vs_n.py` in this folder) or cell by cell.

# %% Cell 1: station on the configs of the 12-08/09 walks
from slab import AttrDict

from experiments import CharacterizationRunner, MultimodeStation
from experiments.qsim.fock_population import FockPopulationExperiment
from experiments.qsim.fock_prep_herald import FockPrepHeraldProgram
from job_server import JobClient

CONFIGS = {'hardware_config': 'CFG-HW-20261208-00110',
           'multiphoton_config': 'CFG-MP-20260121-00001',
           'man1_storage_swap': 'CFG-M1-20261208-00112',
           'floquet_storage_swap': 'CFG-FL-20261208-00250'}

client = JobClient()
client.print_queue()
station = MultimodeStation(
    user="jonginn", experiment_name="261209_ai_walk_check", project="AGP", log_measurements=True,
    hardware_config=CONFIGS["hardware_config"], multiphoton_config=CONFIGS["multiphoton_config"],
    storage_man_file=CONFIGS["man1_storage_swap"], floquet_file=CONFIGS["floquet_storage_swap"],
)
print("coupler (A):", station.hardware_cfg.hw.yoko_coupler.current)

# %% Cell 2: the expt settings of JOB-20261209-00001 (as submitted), and the runner
WALK_EXPT = dict(
    expts=1, reps=1000, rounds=1, qubits=[0], f0g1_cavity=1, normalize=False,
    active_reset=True, man_reset=True, storage_reset=[2, 3, 5, 7], pre_relax_delay=100,
    relax_delay=200, postpulse=True, init_fock=False, init_stor=0, ro_stor=2,
    readout="multiparity", parity_fast=False, cond_sec_phase=-90, phase_second_pulse=180,
    swap_stors=[2, 3, 5, 7], update_phases=True, detunings=[0.0, 0.0, 0.0, 0.0],
    reset_dump_mode=2, dump_reset_iter_num=1, include_10cycles_buffer=True,
    include_10cycles_buffer_in_pi_half=True, floquet_waveform="preload_flattop",
    floquet_hardware_loop=True, scramble_sync_cycles=2, palindrome_scramble=False,
    prepulse=False, occupations=[3, 0, 0, 0, 0], prep_herald="end",
    multiparity_confusion_matrix=r"C:\experiments\261111AGPlowKerr\data\JOB-20261208-00828_HeraldedConfusionMatrixExperiment.h5",
    floquet_cycles=list(range(300)),
)
runner = CharacterizationRunner(
    station=station, ExptClass=FockPopulationExperiment, ExptProgram=FockPrepHeraldProgram,
    default_expt_cfg=AttrDict(WALK_EXPT), job_client=client, use_queue=True, show=False,
)

if abs(float(station.hardware_cfg.hw.yoko_coupler.current) - 0.00015) > 1e-9:
    raise RuntimeError("coupler is not 0.15 mA: stop")
JOBS = [dict(occupations=[2, 0, 0, 0, 0], ro_stor=stor, floquet_cycles=list(range(10)))
        for stor in (2, 3, 5, 7)]

# %% Cell 3: mock test (compile, board resources, analysis); no device, no jobs
station.use_mock_instruments()
try:
    runner.execute(overrides=[dict(job, reps=2, floquet_cycles=[0, 1]) for job in JOBS[:1]],
                   go_kwargs=dict(analyze=True), log=False, show=False)
finally:
    station.use_real_instruments()
print("mock ok", flush=True)

# %% Cell 4: the real jobs
checks = runner.execute(overrides=JOBS, batch_size=4)
for job, expt in zip(runner.last_job_ids, checks):
    print(job, expt.cfg.expt.occupations, "read", expt.cfg.expt.ro_stor, getattr(expt, "fname", ""), flush=True)
