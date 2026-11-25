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
# # N = 2 propagator phase, M1 dimer at 0.25 mA (guan + Claude, 2026-11-22)
#
# Follows `20261118_ham_tomo_n1.py` (0.45 mA). There, N = 1 tomography works, N = 2 fails, and in
# the M1-S1 dimer the SPAM-free phase ratio M_ji M_ij / (M_ii M_jj) is wrong only for the
# (2,0)-(1,1) pair (vault `Lab/guan/HamTomo/2026/11/2026-11-19.md`). Here: the same dimer at
# 0.25 mA (K about -28 kHz, no TLS that gives |f,n> -> |g,n-1>), with long time traces of every
# element of the N = 2 sector, so the phase ratio can be followed in time.
#
# Set point: jonginn's 0.25 mA configs of 2026-11-20 (his jobs to 2026-11-21 08:48). Storage modes
# S4..S7 (his swap_stors), scramble_sync_cycles = 2. Kernel `guan-hamtomo-025`.

# %% Cell 1: station on jonginn's 0.25 mA configs of 2026-11-20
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
    "hardware_config": "CFG-HW-20261120-00022",
    "multiphoton_config": "CFG-MP-20260121-00001",
    "man1_storage_swap": "CFG-M1-20261120-00011",
    "floquet_storage_swap": "CFG-FL-20261120-00022",
}
client = JobClient()
client.print_queue()
station = MultimodeStation(
    user="guan", experiment_name="261122_ham_tomo", project="HamTomo", log_measurements=True,
    hardware_config=config_dict["hardware_config"],
    multiphoton_config=config_dict["multiphoton_config"],
    storage_man_file=config_dict["man1_storage_swap"],
    floquet_file=config_dict["floquet_storage_swap"],
)
print("coupler (A):", station.hardware_cfg.hw.yoko_coupler.current)
STORAGE_MODES = [4, 5, 6, 7]
RO_STORS = [0, *STORAGE_MODES]
FLOQUET = dict(FLOQUET_DEFAULTS, scramble_sync_cycles=2)

# %% Cell 2: daily single shot (no active reset); readout written into the station in memory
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

# %% Cell 3: walk check setup and the heralded sequential confusion matrix (1 job)
from experiments.qsim.fock_population_sequential_ensemble import (
    FockPopulationSequentialHeraldExperiment)
from experiments.qsim.multiparity_confusion_matrix_sequential import (
    HeraldedMultiParityConfusionMatrixSequentialExperiment)
from theory.qsim.central_boson import fixed_n_hamiltonian, fock_number_traces

common_defaults = AttrDict(dict(
    expts=1, reps=1, rounds=1, qubits=[0], f0g1_cavity=1, normalize=False, active_reset=True,
    man_reset=True, storage_reset=STORAGE_MODES, pre_relax_delay=100, relax_delay=200,
    postpulse=True, init_fock=False, init_stor=0, ro_stor=0, readout="multiparity",
    parity_fast=False, cond_sec_phase=-90, phase_second_pulse=180, swap_stors=STORAGE_MODES,
    update_phases=True, detunings=[0.0] * len(STORAGE_MODES),
))
common_defaults.update(ACTIVE_RESET_DEFAULTS)
common_defaults.update(FLOQUET)
population_defaults = AttrDict(dict(
    common_defaults, prepulse=False, occupations=[1] + [0] * len(STORAGE_MODES),
    ro_stors=RO_STORS, floquet_cycles=[0], swept_params=["floquet_cycle"], prep_herald="end",
    multiparity_confusion_matrix=None, multiparity_confusion_matrices=None,
))
calibration_defaults = AttrDict(dict(population_defaults,
                                     background_occupations=[0] * len(RO_STORS)))
confusion_runner = CharacterizationRunner(
    station=station, ExptClass=HeraldedMultiParityConfusionMatrixSequentialExperiment,
    default_expt_cfg=calibration_defaults, job_client=client, use_queue=True, show=False)
walk_runner = CharacterizationRunner(
    station=station, ExptClass=FockPopulationSequentialHeraldExperiment,
    default_expt_cfg=population_defaults, job_client=client, use_queue=True, show=False)
calibration_expt = confusion_runner.execute(reps=3000, postprocess=False,
                                            go_kwargs=dict(analyze=True, save=True))
CONFUSION_FNAME = str(calibration_expt.fname)
print(CONFUSION_FNAME)
print("condition numbers:", np.round(np.linalg.cond(
    np.moveaxis(calibration_expt.data["multiparity_confusion_matrices"], -1, 0)), 3))

# %% Cell 4: N = 1 walk from M1 over S4..S7, zero detunings, against the model at the saved g
walk_expt = walk_runner.execute(
    reps=500, occupations=[1, 0, 0, 0, 0], floquet_cycles=list(range(0, 200, 1)),
    multiparity_confusion_matrices=CONFUSION_FNAME, postprocess=False, show=False, log=True,
    go_kwargs=dict(analyze=True, save=True))
timing = walk_expt.recorded_derived_params()
couplings_mhz = np.array([timing["couplings_MHz"][s - 1] for s in STORAGE_MODES])
model = fixed_n_hamiltonian(photon_number=1, mode_count=5, detunings=[0.0] * 4,
                            couplings_MHz=couplings_mhz, physical_kerr_MHz=0.0)
fine = np.linspace(0, 199, 1000)
walk_fig, walk_axes = walk_expt.display()
for step, mode in enumerate(walk_expt.data["ro_stors"]):
    theory = fock_number_traces(model, [[1, 0, 0, 0, 0]], RO_STORS.index(mode),
                                fine * timing["floquet_cycle_us"])[0]
    walk_axes.plot(fine, theory, color=walk_axes.lines[step].get_color(), alpha=0.45, lw=3)
print(f"cycle {timing['floquet_cycle_us']:.5f} us, g = {np.round(1e3 * couplings_mhz, 3)} kHz")
plt.show()

# %% Cell 5: M1-S4 dimer: StarkCal N = 1 and N = 2, and M_q at q = 0, 10, 20 (5 + 15 jobs)
from experiments.qsim.mbr_calibration_set import MBRCalibrationSetExperiment
from experiments.qsim.mbr_ham_tomo import MBRHamTomoExperiment
from experiments.qsim.mbr_ortho_column import MBROrthoColumnExperiment
from experiments.qsim.mbr_stark_cal import MBRStarkCalExperiment
from experiments.qsim.mbr_time_trace import MBRTimeTraceExperiment
from experiments.qsim.mbr_campaign import build_campaign, campaign_runner, fixed_n_occupations

DIMER_STOR = 4
KERR_KHZ = -28.0  # jonginn's value at 0.25 mA (file names of 2026-11-20/21)
dimer = build_campaign(floquet_settings=FLOQUET, active_reset_settings=ACTIVE_RESET_DEFAULTS,
                       measurement_settings=MEASUREMENT_CONFIG_DEFAULTS, modes=[DIMER_STOR], reps=1000)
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
          "| manifest", calibration.save(f"dimer_s{DIMER_STOR}_n{N}_starkcal"))
    parts = MBRHamTomoExperiment.plan_three_depth(calibration, dimer, N=N, step=10, reps=1000,
                                                  batch_size=1)
    for part in parts:
        part.acquire(dimer_runner(MBROrthoColumnExperiment), batch_size=1, log=True, show=False)
        part.analyze()
        part.save(f"dimer_s{DIMER_STOR}_n{N}_ortho_q{part.cycle}")
    tomo = MBRHamTomoExperiment.from_parts(parts, calibration=calibration)
    data = tomo.analyze_shared_step(step=10)
    print(f"dimer N={N} manifest:", tomo.save(f"dimer_s{DIMER_STOR}_n{N}_hamtomo"))
    dimer_model = fixed_n_hamiltonian(photon_number=N, mode_count=2, detunings=[0.0],
                                      couplings_MHz=data.hardware.couplings_MHz,
                                      physical_kerr_MHz=KERR_KHZ / 1000)
    print(f"dimer N={N} model E/h (kHz):", np.round(np.sort(dimer_model.energies_MHz) * 1e3, 2))
    dimer_results[N] = (calibration, parts, tomo)

# %% Cell 6: long time traces of every N = 2 element and of the N = 1 sector (13 jobs).
# Cycles 0..396 in steps of 4 (31 us at the 0.079 us dimer cycle: about 32 kHz resolution).
N2_DIMER = [(2, 0), (1, 1), (0, 2)]
N1_DIMER = [(1, 0), (0, 1)]
TRACE_PAIRS = ([(a, b) for a in N2_DIMER for b in N2_DIMER]
               + [(a, b) for a in N1_DIMER for b in N1_DIMER])
TRACE_CYCLES = list(range(0, 400, 4))


def trace_overrides(pairs, cycles, reps=500):
    out = []
    for initial, final in pairs:
        calibration = dimer_results[sum(final)][0]
        out.append(MBRTimeTraceExperiment.job_config(
            initial, final, cycles, dimer.modes,
            phase_per_cycle_deg=float(calibration.phase_for(tuple(final))),
            calibration_manifest=calibration.manifest_path, sync_cycles=dimer.sync_cycles,
            reps=reps))
    return out


trace_runner = dimer_runner(MBRTimeTraceExperiment)

# %% Cell 6a: mock run of two pairs at two depths
station.use_mock_instruments()
try:
    mock = trace_runner.execute(overrides=trace_overrides(TRACE_PAIRS[:2], [0, 4], reps=5),
                                batch_size=2, log=False, show=False)
    print("mock ok:", len(mock))
finally:
    station.use_real_instruments()

# %% Cell 6b: the 13 traces on the device
traces = trace_runner.execute(overrides=trace_overrides(TRACE_PAIRS, TRACE_CYCLES),
                              batch_size=1, log=True, show=False)
trace_ids = list(trace_runner.last_job_ids)
print("trace jobs:", trace_ids)

# %% Cell 7: phase ratio in time, R_ji(t) = A_ji A_ij / (A_ii A_jj), measured and model (no fit).
# It does not depend on diagonal SPAM or on a frame rate per state. Model: the dimer at the saved
# g and KERR_KHZ.
for trace in traces:
    trace.analyze()
amplitude = {pair: np.asarray(trace.data["complex_return"]) for pair, trace in zip(TRACE_PAIRS, traces)}
cycle_us = float(traces[0].recorded_derived_params()["floquet_cycle_us"])
g_mhz = float(dimer_results[1][2].data.hardware.couplings_MHz[0])
time_us = np.asarray(TRACE_CYCLES) * cycle_us


def model_propagator(N):
    m = fixed_n_hamiltonian(photon_number=N, mode_count=2, detunings=[0.0], couplings_MHz=[g_mhz],
                            physical_kerr_MHz=KERR_KHZ / 1000)
    return m, np.stack([m.states @ np.diag(np.exp(-2j * np.pi * m.energies_MHz * t)) @ m.states.conj().T
                        for t in time_us])


fig, axes = plt.subplots(2, 2, figsize=(13, 8))
for axis, (a, b) in zip(axes.flat, [((2, 0), (1, 1)), ((1, 1), (0, 2)), ((2, 0), (0, 2)), ((1, 0), (0, 1))]):
    m, U = model_propagator(sum(a))
    i, j = m.fock_index[a], m.fock_index[b]
    measured = amplitude[(a, b)] * amplitude[(b, a)] / (amplitude[(a, a)] * amplitude[(b, b)])
    model_ratio = U[:, j, i] * U[:, i, j] / (U[:, i, i] * U[:, j, j])
    keep = np.abs(amplitude[(a, a)] * amplitude[(b, b)]) > 0.05
    axis.plot(time_us[keep], np.degrees(np.angle(measured[keep])), "o", ms=3, label="measured")
    axis.plot(time_us, np.degrees(np.angle(model_ratio)), "-", label="model")
    axis.set(title=f"arg R: {a} - {b}", xlabel="time (us)", ylabel="deg", ylim=(-185, 185))
    axis.legend()
fig.tight_layout()
plt.show()

# %% [markdown]
# ## Module gaps (TODO for a code session)
#
# 1. Off-diagonal (initial != final) time traces have no assembled class: cell 6 builds the
#    overrides with `MBRTimeTraceExperiment.job_config` by hand. -> an assembled class for a set
#    of (initial, final) traces, with the decoder phase taken from the right calibration set.
# 2. The SPAM-free phase ratio (cell 7) -> `fitting/qsim/mbr_propagator.py`.
# 3. A prep herald (`fock_prep_herald.py`) exists only for the population programs, not for
#    `MBRRamseyProgram`.
# 4. Walk theory overlay (cell 4), as in `20261118_ham_tomo_n1.py` gap 1.

# %% [markdown]
# Cell 5 result (2026-11-22): the M1-S4 dimer fails already at N = 1 at this set point (lines -85.7,
# +17.8 kHz against +/-79; M1 and S4 frames 12.7 deg/cycle apart). A Floquet cycle with S4 alone
# is not a valid configuration here (no walk check), so cell 8 uses the checked 4-mode cycle.

# %% Cell 8: the same pairs in the 4-mode cycle (S4..S7, walk-checked). StarkCal of the 5 states
# (5 jobs), then 13 time traces: every element among [2,0,0,0,0], [1,1,0,0,0], [0,2,0,0,0] (N = 2)
# and among [1,0,0,0,0], [0,1,0,0,0] (N = 1). Cycles 0..198 in steps of 2 (63 us).
four = build_campaign(floquet_settings=FLOQUET, active_reset_settings=ACTIVE_RESET_DEFAULTS,
                      measurement_settings=MEASUREMENT_CONFIG_DEFAULTS, modes=STORAGE_MODES, reps=1000)
four_runner = lambda JobClass: campaign_runner(four, station, client, JobClass, use_queue=True)
N2_FOUR = [(2, 0, 0, 0, 0), (1, 1, 0, 0, 0), (0, 2, 0, 0, 0)]
N1_FOUR = [(1, 0, 0, 0, 0), (0, 1, 0, 0, 0)]
four_cal = {}
for N, states in ((1, N1_FOUR), (2, N2_FOUR)):
    calibration = MBRCalibrationSetExperiment([list(s) for s in states],
                                              cycle_pairs=np.arange(0, 65, dtype=int),
                                              swap_stors=four.modes, sync_cycles=four.sync_cycles,
                                              reps=1000)
    calibration.acquire(four_runner(MBRStarkCalExperiment), batch_size=1, log=True, show=False)
    calibration.analyze()
    print(f"four N={N} StarkCal jobs {calibration.job_ids}, phase deg/cycle",
          {o: round(float(calibration.phase_for(o)), 3) for o in calibration.occupations},
          "| manifest", calibration.save(f"four_n{N}_pair_starkcal"))
    four_cal[N] = calibration

FOUR_PAIRS = [(a, b) for a in N2_FOUR for b in N2_FOUR] + [(a, b) for a in N1_FOUR for b in N1_FOUR]
FOUR_CYCLES = list(range(0, 200, 2))


def four_overrides(pairs, cycles, reps=500):
    return [MBRTimeTraceExperiment.job_config(
        initial, final, cycles, four.modes,
        phase_per_cycle_deg=float(four_cal[sum(final)].phase_for(tuple(final))),
        calibration_manifest=four_cal[sum(final)].manifest_path, sync_cycles=four.sync_cycles,
        reps=reps) for initial, final in pairs]


four_trace_runner = four_runner(MBRTimeTraceExperiment)
station.use_mock_instruments()
try:
    print("mock ok:", len(four_trace_runner.execute(overrides=four_overrides(FOUR_PAIRS[:2], [0, 2], reps=5),
                                                    batch_size=2, log=False, show=False)))
finally:
    station.use_real_instruments()
four_traces = four_trace_runner.execute(overrides=four_overrides(FOUR_PAIRS, FOUR_CYCLES),
                                        batch_size=1, log=True, show=False)
four_trace_ids = list(four_trace_runner.last_job_ids)
print("four trace jobs:", four_trace_ids)

# %% Cell 9: phase ratio R_ji(t) = A_ji A_ij / (A_ii A_jj) in time, measured and model (no fit), and
# the magnitudes |A_ji(t)| against the model. Model: the 4-mode star at the saved g, KERR_KHZ.
for trace in four_traces:
    trace.analyze()
amp = {pair: np.asarray(t.data["complex_return"]) for pair, t in zip(FOUR_PAIRS, four_traces)}
params = four_traces[0].recorded_derived_params()
four_cycle_us = float(params["floquet_cycle_us"])
four_g = np.array([params["couplings_MHz"][s - 1] for s in STORAGE_MODES])
t_us = np.asarray(FOUR_CYCLES) * four_cycle_us


def star_propagator(N, kerr_khz=KERR_KHZ):
    m = fixed_n_hamiltonian(photon_number=N, mode_count=5, detunings=[0.0] * 4, couplings_MHz=four_g,
                            physical_kerr_MHz=kerr_khz / 1000)
    return m, np.stack([m.states @ np.diag(np.exp(-2j * np.pi * m.energies_MHz * t)) @ m.states.conj().T
                        for t in t_us])


PANELS = [((2, 0, 0, 0, 0), (1, 1, 0, 0, 0)), ((1, 1, 0, 0, 0), (0, 2, 0, 0, 0)),
          ((2, 0, 0, 0, 0), (0, 2, 0, 0, 0)), ((1, 0, 0, 0, 0), (0, 1, 0, 0, 0))]
fig, axes = plt.subplots(2, 4, figsize=(20, 8))
for col, (a, b) in enumerate(PANELS):
    m, U = star_propagator(sum(a))
    i, j = m.fock_index[a], m.fock_index[b]
    ratio = amp[(a, b)] * amp[(b, a)] / (amp[(a, a)] * amp[(b, b)])
    model_ratio = U[:, j, i] * U[:, i, j] / (U[:, i, i] * U[:, j, j])
    keep = np.abs(amp[(a, a)] * amp[(b, b)]) > 0.05
    axes[0, col].plot(t_us[keep], np.degrees(np.angle(ratio[keep])), "o", ms=3, label="measured")
    axes[0, col].plot(t_us, np.degrees(np.angle(model_ratio)), "-", label="model")
    axes[0, col].set(title=f"arg R: {a}-{b}", ylabel="deg", ylim=(-185, 185))
    d0 = np.sqrt(np.abs(amp[(a, a)][0] * amp[(b, b)][0]))
    axes[1, col].plot(t_us, np.abs(amp[(a, b)]) / d0, ".", ms=3, label=f"|A| {a}->{b}")
    axes[1, col].plot(t_us, np.abs(amp[(b, a)]) / d0, ".", ms=3, label=f"|A| {b}->{a}")
    axes[1, col].plot(t_us, np.abs(U[:, j, i]), "k-", lw=1, label="model")
    axes[1, col].set(xlabel="time (us)", ylabel="|A| / endpoint")
    axes[0, col].legend(); axes[1, col].legend(fontsize=7)
fig.tight_layout()
plt.show()

# %% [markdown]
# Cell 9 result (2026-11-22): every element is the model times a constant phase (slope <= 2.7 kHz),
# but the constants are not of the SPAM form delta_j + eps_i: the N = 1 control already has
# arg R off by about 138 deg. Hypothesis: a phase omega_j * L_i from the timing (the decoder of j
# plays later when the encoder of i is longer; pulse phases follow the free-running DDS).

# %% Cell 10: timing test. The N = 1 M1/S4 traces again with storage_pulse_wait_us = 0.45 and 0.70
# (0.2 in cell 8). The wait sits after each storage pulse of the encoder and decoder, so it changes
# the S4 encoder/decoder lengths but not those of M1. Prediction if the hypothesis holds: the
# error of arg R moves linearly with the wait. 8 jobs, cycles 0..98.
WAIT_CYCLES = list(range(0, 100, 2))
N1_PAIRS = [(a, b) for a in N1_FOUR for b in N1_FOUR]
wait_amp = {0.2: {pair: amp[pair][:len(WAIT_CYCLES)] for pair in N1_PAIRS}}
wait_ids = {}
for wait_us in (0.45, 0.70):
    overrides = four_overrides(N1_PAIRS, WAIT_CYCLES)
    for o in overrides:
        o["storage_pulse_wait_us"] = wait_us
    expts = four_trace_runner.execute(overrides=overrides, batch_size=1, log=True, show=False)
    wait_ids[wait_us] = list(four_trace_runner.last_job_ids)
    for e in expts:
        e.analyze()
    wait_amp[wait_us] = {pair: np.asarray(e.data["complex_return"]) for pair, e in zip(N1_PAIRS, expts)}
    print(f"wait {wait_us} us jobs {wait_ids[wait_us]}")

m1, U1 = star_propagator(1)
a, b = N1_FOUR
i, j = m1.fock_index[a], m1.fock_index[b]
model_ratio = (U1[:, j, i] * U1[:, i, j] / (U1[:, i, i] * U1[:, j, j]))[:len(WAIT_CYCLES)]
for wait_us, A in sorted(wait_amp.items()):
    ratio = A[(a, b)] * A[(b, a)] / (A[(a, a)] * A[(b, b)])
    keep = np.abs(A[(a, a)] * A[(b, b)]) > 0.05
    err = np.angle(ratio[keep] / model_ratio[keep])
    print(f"wait {wait_us:.2f} us: arg(R / R_model) = {np.degrees(np.angle(np.mean(np.exp(1j * err)))):+7.1f} deg "
          f"(circular spread {np.degrees(np.sqrt(-2 * np.log(abs(np.mean(np.exp(1j * err)))))):.1f} deg, {keep.sum()} points)")

# %% [markdown]
# Cell 10 result: arg(R / R_model) = +133.2, +96.6, +55.6 deg at storage_pulse_wait_us = 0.2, 0.45,
# 0.70: linear, -155 deg/us, the M1-S4 frame rate. Fix (commit 409e2de, on main): encoder_pad_us,
# a wait before the first half-pi, planned by mbr_campaign.encoder_pads_us.

# %% Cell 11: the same N = 1 M1/S4 traces with encoder pads, at waits 0.2 and 0.7 us (8 jobs).
# Pass: arg(R / R_model) near 0 at both waits (no dependence on the wait).
import importlib
import experiments.qsim.mbr_ramsey, experiments.qsim.mbr_time_trace, experiments.qsim.mbr_stark_cal
import experiments.qsim.mbr_ortho_column, experiments.qsim.mbr_campaign
for module in (experiments.qsim.mbr_ramsey, experiments.qsim.mbr_time_trace, experiments.qsim.mbr_stark_cal,
               experiments.qsim.mbr_ortho_column, experiments.qsim.mbr_campaign):
    importlib.reload(module)
from experiments.qsim.mbr_time_trace import MBRTimeTraceExperiment
from experiments.qsim.mbr_ortho_column import MBROrthoColumnExperiment
from experiments.qsim.mbr_stark_cal import MBRStarkCalExperiment
from experiments.qsim.mbr_campaign import encoder_pads_us, campaign_runner
four_trace_runner = campaign_runner(four, station, client, MBRTimeTraceExperiment, use_queue=True)

padded_amp, padded_ids, pads_by_wait = {}, {}, {}
for wait_us in (0.2, 0.70):
    station.use_mock_instruments()
    try:
        four.defaults["storage_pulse_wait_us"] = wait_us
        pads_by_wait[wait_us] = encoder_pads_us(station, four, N1_FOUR)
    finally:
        four.defaults.pop("storage_pulse_wait_us", None)
        station.use_real_instruments()
    print(f"wait {wait_us} us: pads (us)", pads_by_wait[wait_us])
    overrides = four_overrides(N1_PAIRS, WAIT_CYCLES)
    for (initial, _), o in zip(N1_PAIRS, overrides):
        o["storage_pulse_wait_us"] = wait_us
        o["encoder_pad_us"] = pads_by_wait[wait_us][tuple(initial)]
    expts = four_trace_runner.execute(overrides=overrides, batch_size=1, log=True, show=False)
    padded_ids[wait_us] = list(four_trace_runner.last_job_ids)
    for e in expts:
        e.analyze()
    padded_amp[wait_us] = {pair: np.asarray(e.data["complex_return"]) for pair, e in zip(N1_PAIRS, expts)}
    A = padded_amp[wait_us]
    ratio = A[(a, b)] * A[(b, a)] / (A[(a, a)] * A[(b, b)])
    keep = np.abs(A[(a, a)] * A[(b, b)]) > 0.05
    err = np.angle(ratio[keep] / model_ratio[keep])
    mean = np.mean(np.exp(1j * err))
    print(f"PADDED wait {wait_us:.2f} us, jobs {padded_ids[wait_us]}: arg(R / R_model) = "
          f"{np.degrees(np.angle(mean)):+7.1f} deg (circular spread {np.degrees(np.sqrt(-2 * np.log(abs(mean)))):.1f} deg)")

# %% Cell 12: full N = 1 and N = 2 Hamiltonian tomography at 0.25 mA with encoder pads (4-mode
# cycle S4..S7). Per N: StarkCal of the whole basis, pads, M_q at q = 0, 10, 20, shared-step fit.
# N = 1: 5 + 15 jobs; N = 2: 15 + 45 jobs.
import experiments.qsim.mbr_calibration_set, experiments.qsim.mbr_orthogonality, experiments.qsim.mbr_ham_tomo
for module in (experiments.qsim.mbr_calibration_set, experiments.qsim.mbr_orthogonality,
               experiments.qsim.mbr_ham_tomo):
    importlib.reload(module)
from experiments.qsim.mbr_calibration_set import MBRCalibrationSetExperiment
from experiments.qsim.mbr_orthogonality import MBROrthogonalityExperiment
from experiments.qsim.mbr_ham_tomo import MBRHamTomoExperiment
from experiments.qsim.mbr_campaign import fixed_n_occupations


def padded_acquire(part, runner, pads):
    """Acquire an Orthogonality part with the encoder pad of each column (module gap)."""
    overrides = part.job_overrides()
    for initial, override in zip(part.occupations, overrides):
        override["encoder_pad_us"] = pads[tuple(initial)]
    part.children = list(runner.execute(overrides=overrides, batch_size=1, log=True, show=False))
    part.job_ids = list(runner.last_job_ids)
    part.data = {}


padded = {}
for N in (1, 2):
    occupations = fixed_n_occupations(N, len(four.mode_labels))
    calibration = MBRCalibrationSetExperiment(occupations, cycle_pairs=np.arange(0, 65, dtype=int),
                                              swap_stors=four.modes, sync_cycles=four.sync_cycles,
                                              reps=1000)
    calibration.acquire(four_runner(MBRStarkCalExperiment), batch_size=1, log=True, show=False)
    calibration.analyze()
    print(f"PAD N={N} StarkCal jobs {calibration.job_ids[0]}..{calibration.job_ids[-1]} | manifest",
          calibration.save(f"pad_n{N}_starkcal_0p25mA"))
    station.use_mock_instruments()
    try:
        pads = encoder_pads_us(station, four, occupations)
    finally:
        station.use_real_instruments()
    print(f"PAD N={N} pads (us):", {"".join(map(str, o)): round(p, 3) for o, p in pads.items()})
    parts = MBRHamTomoExperiment.plan_three_depth(calibration, four, N=N, step=10, reps=1000,
                                                  batch_size=1)
    ortho_runner = four_runner(MBROrthoColumnExperiment)
    for part in parts:
        padded_acquire(part, ortho_runner, pads)
        part.analyze()
        print(f"PAD N={N} q = {part.cycle}: jobs {part.job_ids[0]}..{part.job_ids[-1]} | manifest",
              part.save(f"pad_n{N}_ortho_q{part.cycle}_0p25mA"))
    tomo = MBRHamTomoExperiment.from_parts(parts, calibration=calibration)
    data = tomo.analyze_shared_step(step=10)
    print(f"PAD N={N} manifest:", tomo.save(f"pad_n{N}_hamtomo_0p25mA"))
    model = fixed_n_hamiltonian(photon_number=N, mode_count=5, detunings=[0.0] * 4,
                                couplings_MHz=data.hardware.couplings_MHz,
                                physical_kerr_MHz=KERR_KHZ / 1000)
    print(f"PAD N={N} model E/h (kHz) at K = {KERR_KHZ} kHz:", np.round(np.sort(model.energies_MHz) * 1e3, 2))
    padded[N] = (calibration, pads, parts, tomo)

# %% Cell 13: N = 3 (35 states) with a time budget: StarkCal of the whole basis (1000 reps), pads,
# M_q at q = 0, 10, 20 (1000 reps), shared-step fit. Jobs one at a time; no job is submitted
# after DEADLINE (the device is guan's until Monday 06:00).
import datetime

DEADLINE = datetime.datetime(2026, 11, 23, 5, 15)
N3_REPS = 1000


def run_before_deadline(runner, overrides, label):
    """Submit the overrides one by one; stop before DEADLINE. -> (experiments, job ids)."""
    expts, ids = [], []
    for k, override in enumerate(overrides):
        if datetime.datetime.now() > DEADLINE:
            print(f"N3 DEADLINE reached in {label} at job {k} of {len(overrides)}; stopped")
            break
        expts += list(runner.execute(overrides=[override], batch_size=1, log=True, show=False))
        ids += list(runner.last_job_ids)
    return expts, ids


n3_occupations = fixed_n_occupations(3, len(four.mode_labels))
n3_calibration = MBRCalibrationSetExperiment(n3_occupations, cycle_pairs=np.arange(0, 65, dtype=int),
                                             swap_stors=four.modes, sync_cycles=four.sync_cycles,
                                             reps=N3_REPS)
children, ids = run_before_deadline(four_runner(MBRStarkCalExperiment), n3_calibration.job_overrides(),
                                    "StarkCal")
n3_calibration.children, n3_calibration.job_ids, n3_calibration.data = children, ids, {}
print(f"N3 StarkCal jobs {ids[0]}..{ids[-1]} ({len(ids)} of {len(n3_occupations)})")
if len(ids) == len(n3_occupations):
    n3_calibration.analyze()
    print("N3 calibration manifest:", n3_calibration.save("pad_n3_starkcal_0p25mA"))
    station.use_mock_instruments()
    try:
        n3_pads = encoder_pads_us(station, four, n3_occupations)
    finally:
        station.use_real_instruments()
    print("N3 pads: max", round(max(n3_pads.values()), 3), "us")
    n3_parts = []
    for q in (0, 10, 20):
        part = MBROrthogonalityExperiment(n3_occupations, four.modes, cycle=q, calibration=n3_calibration,
                                          sync_cycles=four.sync_cycles, reps=N3_REPS)
        overrides = part.job_overrides()
        for initial, override in zip(part.occupations, overrides):
            override["encoder_pad_us"] = n3_pads[tuple(initial)]
        children, ids = run_before_deadline(four_runner(MBROrthoColumnExperiment), overrides, f"q={q}")
        part.children, part.job_ids, part.data = children, ids, {}
        print(f"N3 q = {q}: jobs {ids[0]}..{ids[-1]} ({len(ids)} of {len(overrides)})")
        if len(ids) < len(overrides):
            break
        part.analyze()
        print(f"N3 q = {q} manifest:", part.save(f"pad_n3_ortho_q{q}_0p25mA"))
        n3_parts.append(part)
    if len(n3_parts) == 3:
        n3_tomo = MBRHamTomoExperiment.from_parts(n3_parts, calibration=n3_calibration)
        n3_data = n3_tomo.analyze_shared_step(step=10)
        print("N3 cond(M0):", round(float(n3_data.zero_cycle_condition_number), 3))
        print("N3 GEVP E/h (kHz):", np.round(1e3 * np.sort(n3_data.eigenphase.eigenfrequencies_MHz), 1))
        print("N3 manifest:", n3_tomo.save("pad_n3_hamtomo_0p25mA"))
        n3_model = fixed_n_hamiltonian(photon_number=3, mode_count=5, detunings=[0.0] * 4,
                                       couplings_MHz=n3_data.hardware.couplings_MHz,
                                       physical_kerr_MHz=KERR_KHZ / 1000)
        print(f"N3 model E/h (kHz) at K = {KERR_KHZ}:", np.round(np.sort(n3_model.energies_MHz) * 1e3, 1))
