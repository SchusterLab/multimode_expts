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
# # M1 parameter drift (guan + Claude, 2026-11-25)
#
# Brad and jonginn report that the M1 parameters moved by about 1 MHz. Plan:
# 1. Compare the frequencies now with those of about a week ago at the same set point.
# 2. Measure the M1 mode T1 and T2* at the calibrated set points.
#
# Start (jonginn's config IDs; he did NOT recalibrate the qubit frequencies, so a qubit shift
# is not in the config diff):
#
# | | before | after |
# |---|---|---|
# | hardware | CFG-HW-20261120-00022 | CFG-HW-20261125-00009 |
# | multiphoton | CFG-MP-20260121-00001 | CFG-MP-20260121-00001 |
# | man1_storage_swap | CFG-M1-20261120-00010 | CFG-M1-20261125-00046 |
# | floquet_storage_swap | CFG-FL-20261120-00021 | CFG-FL-20261124-00035 |
#
# (Corrected twice on 11-25. Jonginn's final pair: "before shift" = the 11-20 set, "after shift" =
# the 11-25 set. Checked in `configs/versions`: both have yoko_coupler.current = 0.25 mA.)
# Kernel `guan-m1drift`.

# %% Cell 1: configs and station (pinned to the "after" set point, 0.25 mA)
from copy import deepcopy
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import yaml

import experiments as meas
from slab import AttrDict
from experiments import CharacterizationRunner, MultimodeStation
from job_server import JobClient
from job_server.runtime_paths import config_archive

VERSIONS = config_archive()
BEFORE = {
    "hardware_config": "CFG-HW-20261120-00022",
    "multiphoton_config": "CFG-MP-20260121-00001",
    "man1_storage_swap": "CFG-M1-20261120-00010",
    "floquet_storage_swap": "CFG-FL-20261120-00021",
}
AFTER = {
    "hardware_config": "CFG-HW-20261125-00009",
    "multiphoton_config": "CFG-MP-20260121-00001",
    "man1_storage_swap": "CFG-M1-20261125-00046",
    "floquet_storage_swap": "CFG-FL-20261124-00035",
}
client = JobClient()
client.print_queue()
station = MultimodeStation(
    user="guan", experiment_name="261125_m1_drift", project="M1Drift", log_measurements=True,
    hardware_config=AFTER["hardware_config"],
    multiphoton_config=AFTER["multiphoton_config"],
    storage_man_file=AFTER["man1_storage_swap"],
    floquet_file=AFTER["floquet_storage_swap"],
)
print("coupler (A):", station.hardware_cfg.hw.yoko_coupler.current)

# %% Cell 2: daily readout baseline at 0.25 mA (ge single shot; readout written into the station in memory)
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

# %% Cell 3: qubit ge pulse-probe (measure only; the config is not changed)
gespec_defaults = AttrDict(dict(
    expts=200, reps=100, rounds=1, length=1, gain=100, sigma=0.1, qubit=[0], qubits=[0],
    prepulse=False, pre_sweep_pulse=[], gate_based=False, relax_delay=250,
))


def gespec_preproc(station, default_expt_cfg, **kwargs):
    expt_cfg = deepcopy(default_expt_cfg)
    span = kwargs.pop("span", 10)  # MHz
    center = kwargs.pop("center", station.hardware_cfg.device.qubit.f_ge[0])
    expts = kwargs.pop("expts", default_expt_cfg.expts)
    expt_cfg.start = center - span / 2
    expt_cfg.step = span / expts
    expt_cfg.update(kwargs)
    return expt_cfg


gespec_runner = CharacterizationRunner(station=station, ExptClass=meas.PulseProbeSpectroscopyExperiment,
                                       default_expt_cfg=gespec_defaults, preprocessor=gespec_preproc,
                                       postprocessor=None, job_client=client)
gespec = gespec_runner.execute(gain=100, span=10, relax_delay=250)
print("f_ge in config:", station.hardware_cfg.device.qubit.f_ge[0])
print("f_ge fitted   :", gespec.data["fit_avgi"][2])

# %% Cell 4: qubit ge Ramsey (measure only; shows the detuning from the config f_ge)
# Define defaults, smart config preprocessing and post-measurement updates
# =====================================

geramsey_defaults = AttrDict(dict(
    ramsey_freq=0.2,  # [MHz]
    start=0.01, # us
    step=0.5,
    expts=101,
    reps=200,
    rounds=1,
    pre_sweep_pulse=None,
    post_sweep_pulse=None,
    if_ef=False,
    ef_init=True, # redundant
    qubits=[0],
    user_defined_freq=[False, 3568.2038290468167, 5304, 0.035],
    f0g1_cavity=0,
    normalize=False,
    active_reset=False,
    man_reset=False,
    storage_reset=False,
    prepulse=None,
    postpulse=None,
    pre_active_reset_pulse=False,
    gate_based=False,
    advance_phase=0,
    echoes=[False, 0],
    relax_delay=200
)) # Shouldn't be modifying this on the fly!
# You can use kwargs in the run function to override these values

def geramsey_preproc(station, default_expt_cfg, **kwargs):
    expt_cfg = deepcopy(default_expt_cfg)
    expt_cfg.update(kwargs)

    # Copied over but what's all this below????
    # Which ones are actually used? 
    # Can we straighten out all the nested boolean logic???
    checkEF = False
    qubit_ge_init = False
    qubit_ge_after = False
    if expt_cfg.if_ef:
        checkEF = True
        qubit_ge_init = True if expt_cfg.ef_init else False
        qubit_ge_after = True if expt_cfg.ef_init else False
    expt_cfg.checkEF = checkEF
    expt_cfg.qubit_ge_init = qubit_ge_init
    expt_cfg.qubit_ge_after = qubit_ge_after

    expt_cfg.prepulse = False if expt_cfg.pre_sweep_pulse is None else True if expt_cfg.prepulse is None else expt_cfg.prepulse,
    expt_cfg.postpulse = False if expt_cfg.post_sweep_pulse is None else True if expt_cfg.postpulse is None else expt_cfg.postpulse,

    return expt_cfg


geramsey_runner = CharacterizationRunner(station=station, ExptClass=meas.RamseyExperiment,
                                         default_expt_cfg=geramsey_defaults,
                                         preprocessor=geramsey_preproc, postprocessor=None,
                                         job_client=client)
geramsey = geramsey_runner.execute(ramsey_freq=0.05, step=4, expts=101, reps=200,
                                   active_reset=False, relax_delay=2500, if_ef=False)
geramsey.analyze()
print("Ramsey f_adjust (MHz):", geramsey.data["f_adjust_ramsey_avgi"], " T2*:", geramsey.data["fit_avgi"][3])

# %% Cell 5: M1 f0g1 pulse-probe spectroscopy (measure only)
f0g1spec_defaults = AttrDict(dict(
    start=None, step=0.05, expts=160, reps=100, rounds=1, length=1, gain=3000,
    pulse_type="gaussian", qubit_f=True, qubits=[0], prepulse=False, relax_delay=200, man_mode_no=1,
))
f0g1_config_freq = station.hardware_cfg.device.multiphoton["pi"]["fn-gn+1"]["frequency"][0]
f0g1spec_runner = CharacterizationRunner(station=station, ExptClass=meas.PulseProbeF0g1SpectroscopyExperiment,
                                         default_expt_cfg=f0g1spec_defaults, postprocessor=None,
                                         job_client=client)
man_spec = f0g1spec_runner.execute(man_mode_no=1, start=f0g1_config_freq - 4, active_reset=False,
                                   relax_delay=800, go_kwargs=dict(progress=True))
print("M1 f0g1 in config:", f0g1_config_freq)
print("M1 f0g1 fitted   :", man_spec.data["fit_avgi"][2])

# %% Cell 6: M1 T1 (|1>, map readout; measure only)
m1t1_defaults = AttrDict(dict(
    start=0, step=8, expts=60, reps=300, rounds=1, qubits=[0], mode="manipulate", man_mode_idx=1,
    fock=1, readout="map", active_reset=False, relax_delay=2500,
))
m1t1_runner = CharacterizationRunner(station=station, ExptClass=meas.single_qubit.t1_cavity_mode.CavityModeT1Experiment,
                                     default_expt_cfg=m1t1_defaults, postprocessor=None, job_client=client)
m1t1 = m1t1_runner.execute()
m1t1.analyze()
print(f"M1 T1 = {m1t1.data['T1']:.1f} +/- {m1t1.data['T1_err']:.1f} us")

# %% Cell 7: M1 T2* (Ramsey on 0-1, parity readout; measure only)
m1t2_defaults = AttrDict(dict(
    start=0, step=3, expts=100, reps=200, rounds=1, mode="manipulate", man_mode_no=1, man_mode_idx=1,
    qubits=[0], ramsey_freq=0.1, parity_meas=True, use_auto_prep=True, prepulse=False,
    active_reset=False, relax_delay=2500,
))
m1t2_runner = CharacterizationRunner(station=station, ExptClass=meas.single_qubit.t2_cavity_mode.CavityModeRamseyExperiment,
                                     default_expt_cfg=m1t2_defaults, postprocessor=None, job_client=client)
m1t2 = m1t2_runner.execute()
m1t2.analyze()
print("M1 Ramsey fit (f_adjust, MHz):", m1t2.data["f_adjust_ramsey_avgi"], "fit:", m1t2.data["fit_avgi"])

# %% Cell 8: M1 cavity frequency from parity spectroscopy (measure only)
from fitting.fit_display_classes import Spectroscopy
from experiments.single_qubit.parity_gain import ParityGainExperiment
from experiments.single_qubit.t2_cavity import CavityRamseyGainSweepExperiment

m1_cfg_freq = station.hardware_cfg.device.manipulate.f_ge[0]
parity_spec_runner = CharacterizationRunner(
    station=station, ExptClass=meas.ParityFreqExperiment,
    default_expt_cfg=AttrDict(dict(
        step=0.6, reps=500, rounds=1, qubits=[0], normalize=False,
        single_shot=False, displace=(True, 0.1, 1000), const_pulse=(False, 1),
        f0g1_cavity=0, prepulse=False, pre_sweep_pulse=None, parity_fast=False,
        relax_delay=2500,
    )),
    postprocessor=None, job_client=client,
)
parity_spec = parity_spec_runner.execute(
    man_mode_no=1, start=m1_cfg_freq - 30, stop=m1_cfg_freq + 30,
    go_kwargs=dict(analyze=False, display=False),
)
spec = Spectroscopy(parity_spec.data, config=parity_spec.cfg)
spec.analyze()
m1_fit_freq = float(spec.data["fit_avgi"][2])
print(f"M1 cavity drive frequency: config {m1_cfg_freq:.4f} MHz, parity spectroscopy {m1_fit_freq:.4f} MHz "
      f"(d = {(m1_fit_freq - m1_cfg_freq) * 1e3:+.0f} kHz); sweep {min(parity_spec.data['xpts']):.1f}-{max(parity_spec.data['xpts']):.1f}")

# %% Cell 9: gain to alpha (measure only; shows whether the displacement calibration moved)
gain_to_alpha_runner = CharacterizationRunner(
    station=station, ExptClass=ParityGainExperiment,
    default_expt_cfg=AttrDict(dict(
        start=0, step=100, expts=40, reps=250, rounds=1, qubit=0, qubits=[0],
        normalize=False, single_shot=False, prep_e=False, active_reset=False,
        man_reset=True, storage_reset=True, const_pulse=(False, 1),
        f0g1_cavity=0, prepulse=False, pre_sweep_pulse=None, relax_delay=2500,
        pulse_correction=True, parity_fast=False, scaling_amplitude=True,
    )),
    postprocessor=None, job_client=client,
)
displace_sigma = station.hardware_cfg.device.manipulate.displace_sigma[0]
g2a = gain_to_alpha_runner.execute(man_mode_no=1, manipulate=1, displace=(True, displace_sigma),
                                   go_kwargs=dict(analyze=False, display=False), display_kwargs=dict(fit=False))
g2a.analyze(scale=True, plot=True)
print("gain_to_alpha: config", station.hardware_cfg.device.manipulate.gain_to_alpha[0],
      "measured", g2a.data["gain_to_alpha"], "scale", g2a.data["scale"])

# %% Cell 10: M1 self-Kerr from cavity Ramsey versus gain (measure only; jonginn's settings)
m1_kerr_runner = CharacterizationRunner(
    station=station, ExptClass=CavityRamseyGainSweepExperiment,
    default_expt_cfg=AttrDict(dict(
        start=0.01, step=0.02, expts=150, ramsey_freq=2, reps=100, rounds=1,
        qubits=[0], checkEF=False, f0g1_cavity=0, init_gf=False, active_reset=True,
        man_reset=True, storage_reset=False, parity_meas=True, parity_fast=False,
        storage_ramsey=[False, 1, True], coupler_ramsey=False, echoes=[False, 0],
        prepulse=False, postpulse=False, gate_based=False, pre_sweep_pulse=[],
        post_sweep_pulse=[], relax_delay=200, do_g_and_e=False,
    )),
    postprocessor=None, job_client=client,
)
manip = station.hardware_cfg.device.manipulate
kerr_gains = (1000, 4000, 500)  # start, stop, step
kerr_drive = [True, m1_cfg_freq, kerr_gains[0], manip.displace_sigma[0], 0, 4]
m1_kerr = m1_kerr_runner.execute(
    man_mode_no=1, man_ramsey=[False, 0], user_defined_pulse=kerr_drive,
    gain_to_alpha=manip.gain_to_alpha[0], gain_start=kerr_gains[0], gain_step=kerr_gains[2],
    gain_expts=(kerr_gains[1] - kerr_gains[0]) // kerr_gains[2] + 1,
    reset_dump_mode=2, man_reset_modes=[1],
    go_kwargs=dict(analyze=False, display=False), show=False, log=True,
)
m1_kerr.data = m1_kerr.analyze()
m1_kerr.display(save_fig=False)
print(f"M1 self-Kerr: {m1_kerr.data['kerr_khz']:.2f} +/- {m1_kerr.data['kerr_khz_err']:.2f} kHz "
      f"(fit ok: {m1_kerr.data['kerr_fit_ok']}; config {manip.kerr[0] * 1e3:.2f} kHz)")

# %% [markdown]
# ## Single-mode quantum walk: M1 + S4 (guan, 2026-11-25)
#
# Sanity check of the M1 coherence: one photon in M1, M1-S4 Floquet beam splitter (pi/40 per
# cycle), read M1 (and S4) versus Floquet cycles. Only the S4 Floquet pulse needs calibration
# (no cross-mode Stark phases for one mode). Cells 11-14.

# %% Cell 11: repin to the newest versions (jonginn's re-calibration of 11-25), fresh single shot
from experiments.qsim.notebook_helpers.defaults import (
    ACTIVE_RESET_DEFAULTS as active_reset_default_dict, FLOQUET_DEFAULTS as floquet_default_dict)
from experiments.floquet_timing import station_floquet_hardware

LATEST = {
    "hardware_config": "CFG-HW-20261125-00023",
    "multiphoton_config": "CFG-MP-20260121-00001",
    "man1_storage_swap": "CFG-M1-20261125-00053",
    "floquet_storage_swap": "CFG-FL-20261125-00048",
}
floquet_default_dict = dict(floquet_default_dict, scramble_sync_cycles=3)
station = MultimodeStation(
    user="guan", experiment_name="261125_m1_drift", project="M1Drift", log_measurements=True,
    hardware_config=LATEST["hardware_config"], multiphoton_config=LATEST["multiphoton_config"],
    storage_man_file=LATEST["man1_storage_swap"], floquet_file=LATEST["floquet_storage_swap"],
)
print("coupler (A):", station.hardware_cfg.hw.yoko_coupler.current)
WALK_STOR = 4
walk_timing = station_floquet_hardware(station, [WALK_STOR], floquet_default_dict["scramble_sync_cycles"],
                                       storage_man_modes={WALK_STOR: 1})
print(f"Floquet cycle: {walk_timing.floquet_cycle_us:.6f} us; coupling (kHz):", 1000 * np.asarray(walk_timing.couplings_MHz))
print(station.ds_floquet.df.loc[station.ds_floquet.df.stor_name == f"M1-S{WALK_STOR}",
                                ["stor_name", "freq (MHz)", "gain (DAC units)", "last_update"]].to_string())
ss_runner = CharacterizationRunner(station=station, ExptClass=meas.HistogramExperiment,
                                   default_expt_cfg=singleshot_defaults,
                                   postprocessor=singleshot_postproc, job_client=client)
ss = ss_runner.execute(go_kwargs=dict(analyze=False, display=False))
print("readout phase now:", station.hardware_cfg.device.readout.phase)

# %% Cell 12: S4 Floquet gain chevron (frequency and pi/40 gain). Accepts into the in-memory ds_floquet.
from experiments.qsim.floquet_gain_chevron import FloquetGainChevronExperiment, FloquetGainChevronProgram

chev_defaults = AttrDict(dict(
    expts=1, reps=100, rounds=1, qubits=[0], ro_stor=0, f0g1_cavity=1,
    detunes=np.linspace(-0.3, 0.3, 11).tolist(), swept_params=["detune", "gain"],
    normalize=False, active_reset=False, man_reset=False, storage_reset=False,
    prepulse=True, postpulse=True, init_fock=True,
))
chev_defaults.update(active_reset_default_dict)
chev_defaults.update(floquet_default_dict)


def chev_preproc(station, default_expt_cfg, **kwargs):
    assert "init_stor" in kwargs
    expt_cfg = deepcopy(default_expt_cfg)
    expt_cfg.update(kwargs)
    max_gain = expt_cfg.get("max_gain", 15000)
    expt_cfg.gains = np.linspace(0, max_gain, expt_cfg.get("gain_expts", 11)).astype(int).tolist()
    return expt_cfg


chev_runner = CharacterizationRunner(station=station, ExptClass=FloquetGainChevronExperiment,
                                     ExptProgram=FloquetGainChevronProgram, default_expt_cfg=chev_defaults,
                                     preprocessor=chev_preproc, job_client=client)
s4_row_before = station.ds_floquet.df.loc[station.ds_floquet.df.stor_name == "M1-S4"].iloc[0].to_dict()
chev = chev_runner.execute(
    init_stor=WALK_STOR, detunes=np.linspace(-1.0, 1.0, 21).tolist(), reps=50, gain_expts=21, max_gain=8000,
    debug=False, man_mode_no=1, f0g1_cavity=1, readout_man_mode=1, storage_man_modes={str(WALK_STOR): 1},
    relax_delay=200, active_reset=True, man_reset=True, man_reset_modes=[1], storage_reset=[WALK_STOR],
    reset_dump_mode=active_reset_default_dict["reset_dump_mode"],
)
chev.analyze(station=station)
results = chev.chevron_analysis.results
best_detune = results.get("best_frequency_contrast")
frac_pi_gain = abs(np.pi / results["best_fit_params_contrast"]["omega"])
print(f"M1-S4 Floquet: freq {s4_row_before['freq (MHz)']:.4f}, best detune {best_detune}, "
      f"gain {s4_row_before['gain (DAC units)']} -> pi/40 gain from chevron {frac_pi_gain:.1f}")
chev.chevron_analysis.display_results()

# %% Cell 13: accept the chevron, then error amplification (frequency, then gain), coarse then fine
from experiments.single_qubit.error_amplification import ErrorAmplificationExperiment

stor_name = f"M1-S{WALK_STOR}"
chevron_ok = (best_detune is not None and np.isfinite(best_detune) and abs(best_detune) < 0.95
              and np.isfinite(frac_pi_gain) and 0 < frac_pi_gain < 8000)
if chevron_ok:
    station.ds_floquet.update_freq(stor_name, station.ds_floquet.get_freq(stor_name) + best_detune)
    station.ds_floquet.update_gain(stor_name, frac_pi_gain)
else:
    print(f"chevron not accepted (best detune {best_detune}, gain {frac_pi_gain}); keeping the row as it is")

ea_defaults = AttrDict(dict(
    reps=100, rounds=1, qubits=[0], active_reset=False, man_mode_no=1, stor_is_dump=False,
    man_reset=True, storage_reset=True, relax_delay=2500, expts=25, qubit_start_storage="g",
    floquet_hardware_loop=floquet_default_dict["floquet_hardware_loop"],
    scramble_sync_cycles=floquet_default_dict["scramble_sync_cycles"],
))
ea_defaults.update(active_reset_default_dict)
ea_defaults.update(floquet_default_dict)
ea_block = {"gain": dict(n_pulses=8, span=4000, expts=30), "frequency": dict(n_pulses=7, span=0.25, expts=50)}


def ea_preproc(station, default_expt_cfg, **kwargs):
    expt_cfg = deepcopy(default_expt_cfg)
    expt_cfg.update(ea_block[kwargs["parameter_to_test"]])
    expt_cfg.update(kwargs)
    name = f"M{expt_cfg.man_mode_no}-S{expt_cfg.stor_mode_no}"
    pi_frac = int(station.ds_floquet.get_pi_frac(name))
    expt_cfg.pulse_type = ["floquet", name, f"pi/{pi_frac}", 0]
    if expt_cfg.parameter_to_test == "frequency":
        expt_cfg.start = station.ds_floquet.get_freq(name) - expt_cfg.span / 2
        expt_cfg.step = expt_cfg.span / (expt_cfg.expts - 1)
    else:
        expt_cfg.start = int(station.ds_floquet.get_gain(name) - expt_cfg.span / 2)
        expt_cfg.step = int(expt_cfg.span / (expt_cfg.expts - 1))
    return expt_cfg


ea_runner = CharacterizationRunner(station=station, ExptClass=ErrorAmplificationExperiment,
                                   default_expt_cfg=ea_defaults, preprocessor=ea_preproc, job_client=client)
ea_routing = dict(man_mode_no=1, f0g1_cavity=1, readout_man_mode=1, storage_man_modes={str(WALK_STOR): 1},
                  man_reset=True, man_reset_modes=[1], storage_reset=[WALK_STOR],
                  reset_dump_mode=active_reset_default_dict["reset_dump_mode"])


def ea_step(parameter, span, relax_delay, active_reset, **extra):
    expt = ea_runner.execute(stor_mode_no=WALK_STOR, parameter_to_test=parameter, span=span,
                             relax_delay=relax_delay, active_reset=active_reset,
                             go_kwargs=dict(analyze=False, progress=True, display=False), **ea_routing, **extra)
    expt.analyze(data=expt.data, state_fin="e")
    opt = float(expt.data["fit_avgi"][2])
    old = station.ds_floquet.get_freq(stor_name) if parameter == "frequency" else station.ds_floquet.get_gain(stor_name)
    if not np.isfinite(opt) or abs(opt - old) > (0.2 if parameter == "frequency" else 0.4 * old):
        print(f"{stor_name} {parameter}: fit {opt} not accepted (row stays {old})")
        return expt
    (station.ds_floquet.update_freq if parameter == "frequency" else station.ds_floquet.update_gain)(stor_name, opt)
    print(f"{stor_name} {parameter}: {old:.5f} -> {opt:.5f}")
    return expt


ea_f1 = ea_step("frequency", 0.1, 8000, False)          # coarse
ea_f2 = ea_step("frequency", 0.05, 200, True)           # fine
gain_now = station.ds_floquet.get_gain(stor_name)
ea_g2 = ea_step("gain", int(gain_now * 0.2 / 2), 200, True, expts=60)  # fine
print(station.ds_floquet.df.loc[station.ds_floquet.df.stor_name == stor_name,
                                ["stor_name", "freq (MHz)", "gain (DAC units)"]].to_string())

# %% Cell 14: quantum walk, one photon in M1, M1-S4 beam splitter; read M1 and S4 versus Floquet cycles
from experiments.qsim.bare_readout_check import floquet_cycle_us, pool_by_readout

walk_defaults = AttrDict(dict(
    expts=1, reps=100, rounds=1, qubits=[0], ro_stor=0, init_fock=True, normalize=False,
    active_reset=False, man_reset=False, storage_reset=False, prepulse=True, postpulse=True,
))
walk_defaults.update(active_reset_default_dict)
walk_defaults.update(floquet_default_dict)


def walk_preproc(station, default_expt_cfg, **kwargs):
    assert kwargs.get("swept_params") and "init_stor" in kwargs
    expt_cfg = deepcopy(default_expt_cfg)
    expt_cfg.update(kwargs)
    return expt_cfg


walk_runner = CharacterizationRunner(station=station, ExptClass=meas.QsimExperiment,
                                     ExptProgram=meas.DarkModeScrambleProgram,
                                     default_expt_cfg=walk_defaults, preprocessor=walk_preproc,
                                     postprocessor=None, job_client=client)
walk_chunks = [np.arange(first, first + 300, 1) for first in (0, 300)]  # 300 cycles per job (tProc memory)
walk = {}
for ro in (0, WALK_STOR):
    walk[ro] = [walk_runner.execute(
        reps=300, init_fock=True, init_stor=0, ro_stor=ro, man_mode_no=1, readout_man_mode=1,
        storage_man_modes={str(WALK_STOR): 1}, relax_delay=200, active_reset=True, pre_relax_delay=100,
        man_reset=True, man_reset_modes=[1], storage_reset=[WALK_STOR],
        reset_dump_mode=active_reset_default_dict["reset_dump_mode"],
        dump_reset_iter_num=active_reset_default_dict["dump_reset_iter_num"],
        swap_stors=[WALK_STOR], update_phases=True, detunings=[0], floquet_cycles=chunk,
        swept_params=["floquet_cycle"], custom_prepulse=False, custom_postpulse=False, debug=False,
        swap_man_dark=False, map_to_qubit_ge=True, prepulse=True, postpulse=True,
        palindrome_scramble=floquet_default_dict["palindrome_scramble"],
        scramble_sync_cycles=floquet_default_dict["scramble_sync_cycles"],
    ) for chunk in walk_chunks]
walk_us = floquet_cycle_us([j for jobs in walk.values() for j in jobs])
walk_pooled = {ro: pool_by_readout(jobs)[ro] for ro, jobs in walk.items()}
fig, ax = plt.subplots(figsize=(9, 4))
for ro, d in walk_pooled.items():
    ax.plot(d["floquet_cycle"] * walk_us, d["avgi"], ".-", ms=3, lw=0.5,
            label=f"read {'M1' if ro == 0 else f'S{ro}'}")
ax.set_xlabel("time (us)")
ax.set_ylabel("average I (ADC)")
ax.legend()
fig.tight_layout()

# %% Cell 15: M1-coupler swap line, broad flux-sideband scan (measure only; M1 in |1>, flux tone, read M1)
# Expected near 0.25 mA: roughly 650-750 MHz (guess from the old notes: 822 MHz at 0.3 mA, coupler 4165 MHz).
# The stale M1-C row (919 MHz, 2025-12-08) is only the centre of the window; it is not changed.
from scipy.ndimage import gaussian_filter1d

sideband_spec_defaults = AttrDict(dict(
    mode_name=None, bw=20, expts=250, step=None, reps=200, qubit=[0],
    flux_drive_ch=None, flux_drive_gain=None, flux_drive_duration=5,
    prepulse=True, postpulse=True, active_reset=False, relax_delay=500,
))


def sideband_mode_parameters(ds_storage, config, mode_name):
    freq, gain = ds_storage.get_freq(mode_name), ds_storage.get_gain(mode_name)
    prep_man_pi = [["qubit", "ge", "pi", 0], ["qubit", "ef", "pi", 0], ["man", "M1", "pi", 0]]
    from experiments.MM_base import MM_base
    base = MM_base(config, soccfg=station.soccfg)
    prepulse = base.get_prepulse_creator(prep_man_pi).pulse.tolist()
    postpulse = base.get_prepulse_creator(prep_man_pi[-1:-3:-1]).pulse.tolist()
    return freq, gain, "low", prepulse, postpulse


def sideband_spec_preproc(station, default_expt_cfg, **kwargs):
    expt_cfg = deepcopy(default_expt_cfg)
    expt_cfg.update(kwargs)
    freq, gain, ch, prepulse, postpulse = sideband_mode_parameters(station.ds_storage, station.hardware_cfg,
                                                                  expt_cfg.mode_name)
    expt_cfg.start = expt_cfg.get("center", freq) - expt_cfg.bw / 2
    expt_cfg.step = expt_cfg.bw / expt_cfg.expts
    if expt_cfg.flux_drive_gain is not None:
        gain = expt_cfg.flux_drive_gain
    expt_cfg.flux_drive = [ch, 1, gain, expt_cfg.flux_drive_duration]
    expt_cfg.pre_sweep_pulse, expt_cfg.post_sweep_pulse = prepulse, postpulse
    return expt_cfg


sideband_spec_runner = CharacterizationRunner(
    station=station, ExptClass=meas.FluxSpectroscopyF0g1Experiment, default_expt_cfg=sideband_spec_defaults,
    preprocessor=sideband_spec_preproc, postprocessor=None, job_client=client)
coupler_scan = sideband_spec_runner.execute(
    mode_name="M1-C", center=720, bw=700, expts=350, reps=50, relax_delay=2500,
    flux_drive_gain=1000, flux_drive_duration=5,
    go_kwargs=dict(analyze=False, display=False), show=False, log=True)
cx, cy = np.asarray(coupler_scan.data["xpts"], float), np.asarray(coupler_scan.data["avgi"], float)
cys = gaussian_filter1d(cy, 2)
k = int(np.argmin(cys)) if abs(cys.min() - np.median(cys)) > abs(cys.max() - np.median(cys)) else int(np.argmax(cys))
print(f"M1-C scan {cx[0]:.0f}-{cx[-1]:.0f} MHz: strongest feature at {cx[k]:.1f} MHz "
      f"(smoothed I {cys[k]:.1f}, median {np.median(cys):.1f}, scatter {np.std(cy - cys):.1f})")
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(cx, cy, ".", ms=3)
ax.plot(cx, cys, "-")
ax.axvline(cx[k], color="r", lw=0.5)
ax.set_xlabel("flux tone frequency (MHz)")
ax.set_ylabel("I after M1 |1> + flux tone")
fig.tight_layout()

# %% Cell 16: coupler g-e line directly, drive through the manipulate line (measure only). Expected near
# f_M1 - f_swap = 4989.05 - 663.0 = 4326 MHz at 0.25 mA (old notes: 4165 MHz at 0.3 mA, about 4450 MHz at 0.15 mA).
from experiments.single_qubit.pulse_probe_coupler_spectroscopy import PulseProbeCouplerSpectroscopyExperiment

cspec_defaults = AttrDict(dict(
    expts=160, reps=50, rounds=1, length=2, gain=1000, qubits=[0], man_mode_no=1,
    prepulse=False, coupler_f=False, active_reset=False, relax_delay=2500, start=4290, step=0.5,
))
cspec_runner = CharacterizationRunner(station=station, ExptClass=PulseProbeCouplerSpectroscopyExperiment,
                                      default_expt_cfg=cspec_defaults, postprocessor=None, job_client=client)
cspec = {}
for gain in (200, 1000, 5000):
    e = cspec_runner.execute(gain=gain, go_kwargs=dict(analyze=False, display=False), show=False, log=True)
    x, y = np.asarray(e.data["xpts"], float), np.asarray(e.data["avgi"], float)
    ys = gaussian_filter1d(y, 1.5)
    k = int(np.argmax(np.abs(ys - np.median(ys))))
    print(f"gain {gain}: strongest feature {x[k]:.1f} MHz, smoothed I {ys[k]:.1f}, median {np.median(ys):.1f}, "
          f"scatter {np.std(y - ys):.1f}, contrast/scatter {abs(ys[k] - np.median(ys)) / max(np.std(y - ys), 1e-9):.1f}")
    cspec[gain] = (x, y)
fig, ax = plt.subplots(figsize=(9, 4))
for gain, (x, y) in cspec.items():
    ax.plot(x, y, ".-", ms=3, lw=0.4, label=f"gain {gain}")
ax.legend()
ax.set_xlabel("probe frequency on the manipulate line (MHz)")
ax.set_ylabel("I")
fig.tight_layout()

# %% Cell 17: coupler length Rabi through the manipulate line, on the coupler line found in cell 16 (measure only)
from experiments.single_qubit.length_rabi_coupler import LengthRabiCouplerExperiment

crabi_runner = CharacterizationRunner(
    station=station, ExptClass=LengthRabiCouplerExperiment,
    default_expt_cfg=AttrDict(dict(start=0.02, step=0.05, expts=60, reps=100, rounds=1, qubits=[0], man_mode_no=1,
                                   pulse_type="const", freq=4326.2, gain=1000, prepulse=False, active_reset=False,
                                   relax_delay=2500)),
    postprocessor=None, job_client=client)
crabi = crabi_runner.execute(go_kwargs=dict(analyze=False, display=False), show=False, log=True)
rx, ry = np.asarray(crabi.data["xpts"], float), np.asarray(crabi.data["avgi"], float)
print(f"coupler Rabi: I range {ry.min():.0f}..{ry.max():.0f} over {rx[0]:.2f}-{rx[-1]:.2f} us; "
      f"first {ry[:3].round(0)}, last {ry[-3:].round(0)}")
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.plot(rx, ry, ".-")
ax.set_xlabel("drive length (us)")
ax.set_ylabel("I (coupler-selective readout)")
fig.tight_layout()

# %% Cell 18: coupler T1 (ad-hoc saturating drive pulse on the coupler line, measure only)
from experiments.single_qubit.t1_coupler import T1CouplerExperiment

ct1_runner = CharacterizationRunner(
    station=station, ExptClass=T1CouplerExperiment,
    default_expt_cfg=AttrDict(dict(start=0.0, step=0.5, expts=40, reps=100, rounds=1, qubits=[0], man_mode_no=1,
                                   pulse_type="const", freq=4326.2, gain=1000, length=2.0, prepulse=False,
                                   active_reset=False, relax_delay=2500)),
    postprocessor=None, job_client=client)
ct1 = ct1_runner.execute(go_kwargs=dict(analyze=False, display=False), show=False, log=True)
tx, ty = np.asarray(ct1.data["xpts"], float), np.asarray(ct1.data["avgi"], float)
print(f"coupler T1 trace: I {ty[:3].round(0)} ... {ty[-3:].round(0)}  (range {ty.min():.0f}..{ty.max():.0f})")
try:
    from scipy.optimize import curve_fit as _cfit
    f = lambda t, y0, a, T: y0 + a * np.exp(-t / T)
    p, c = _cfit(f, tx, ty, p0=[ty[-1], ty[0] - ty[-1], 3.0], maxfev=20000)
    print(f"single-exponential fit: T1 = {p[2]:.2f} +/- {np.sqrt(abs(c[2, 2])):.2f} us")
except Exception as exc:
    print("fit failed:", exc)
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.plot(tx, ty, ".-")
ax.set_xlabel("wait (us)")
ax.set_ylabel("I (coupler-selective readout)")
fig.tight_layout()
