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
# # M2 bring-up: qubit and f0-g1 checks, M2-S sidebands, Floquet pulses, one- and two-photon walks
# (guan + Claude, 2026-11-26; built on `measurement_notebooks/jonginn/floquet_calibration_v2.py`)
#
# Goal: a quantum walk with M2 as the hub and four storage modes, using the Floquet pi/40 beam splitters, as a
# check that M2 can replace M1 (M1 T1 and T2* switch with a TLS-like fluctuator; M2 did not on 2026-11-26).
#
# 0. Checks (measure only): qubit ge frequency, M2 f0-g1 line and pi pulse contrast, M2-S sideband centres.
# 1. Floquet pulses of M2-S`STORAGES`: gain chevron, error amplification of frequency and gain, Stark phases of
#    every ordered storage pair (the M2 rows had zero phases and no row for S5 at the start).
# 2. Single-photon walk with bare readout of M2 and every storage, with a model check.
# 3. Two-photon walk and its non-interacting-boson prediction.
#
# Config rules: every cell works on the station in memory; snapshots are `update_main=False`; the shared main
# versions are never changed here. Run on mock first (`station.use_mock_instruments()`), then
# `station.use_real_instruments()`. Change `STORAGES` below to use other storage modes.

# %%
# %load_ext autoreload
# %autoreload 2

from copy import deepcopy

import numpy as np
import matplotlib.pyplot as plt
from tqdm.notebook import tqdm

import experiments as meas
from slab import AttrDict
from experiments import CharacterizationRunner, MultimodeStation

from job_server import JobClient
# Imported under the names the relocated cells already use.
from experiments.qsim.notebook_helpers.defaults import (
    ACTIVE_RESET_DEFAULTS as active_reset_default_dict,
    FLOQUET_DEFAULTS as floquet_default_dict,
)
from experiments.qsim.notebook_helpers.run_mode import main_config_ids, run_settings
from experiments.qsim.bare_readout_check import floquet_cycle_us, pool_by_readout
from experiments.floquet_timing import station_floquet_hardware
from experiments.qsim.floquet_gain_chevron import (
    FloquetGainChevronExperiment,
    FloquetGainChevronProgram,
)

# Set by tools/run_qsim_suite.py. Unset: through the queue in the main
# checkout, directly on this kernel in a worktree (see run_mode.py).
RUN = run_settings()

# %% jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}
STORAGES = [2, 3, 6, 7]  # four storages of the walk: S4 and S5 are problematic (S5 gives no swap, S4 does not match the equal-coupling walk), S1 has a cluttered chevron
man_modes = [2]  # Manipulates used in the walk.
storage_modes_by_man = {2: STORAGES}
initial_m1_photon_number = 1 if 1 in man_modes else 0
initial_m2_photon_number = 1 if 2 in man_modes else 0

# Each storage belongs to one manipulate for the duration of a walk.
storage_man_modes = {}
for man in man_modes:
    for storage in storage_modes_by_man[man]:
        if storage in storage_man_modes:
            raise ValueError(f"S{storage} appears more than once in the walk")
        storage_man_modes[storage] = man
swap_stors = list(storage_man_modes)
if not swap_stors or any(man not in (1, 2) for man in man_modes):
    raise ValueError("Select M1 or M2 and at least one storage for the walk")
if any(storage not in range(1, 8) for storage in swap_stors):
    raise ValueError("Storage mode numbers run from 1 to 7")

floquet_default_dict = dict(floquet_default_dict, scramble_sync_cycles=3)

# %% jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}
floquet_default_dict['scramble_sync_cycles'] = 3

# %%
# Start from the configured main versions, or use the versions selected by RUN.
# To resume a calibration, enter its accepted snapshot IDs here.
config_dict = {'hardware_config': 'CFG-HW-20261126-00013',
 'multiphoton_config': 'CFG-MP-20260121-00001',
 'man1_storage_swap': 'CFG-M1-20261125-00095',
 'floquet_storage_swap': 'CFG-FL-20261125-00053'}
# config_dict = main_config_ids() if RUN.configs is None else {}
# config_dict['man1_storage_swap'] = 'CFG-M1-...'
# config_dict['floquet_storage_swap'] = 'CFG-FL-...'

station = MultimodeStation(
    user="guan",
    experiment_name="261126_m2_bringup",
    project="M2Bringup",
    log_measurements=not RUN.smoke,
    **RUN.station_configs(config_dict),
)
client = JobClient()

# %% [markdown]
# ## Initialize Floquet swap pulses
#
# New or empty rows for the chosen manipulates take their starting frequency
# and gain from the same M–S link in ds_storage.
# Existing Floquet fits are kept unless the link is listed for reseeding.

# %%
man_to_initialize_floquet_from_stor_ds = [2]  # Use [1], [2], [1, 2], or [] to skip.
reinitialize_links = []  # Add already calibrated rows to reseed, e.g. ['M2-S3'].
preload_flat_length_us = 0.06
preload_ramp_sigma_us = 0.002
preload_pi_frac = 40

ds_floquet = station.ds_floquet
links_to_initialize = [(man, storage) for man in man_to_initialize_floquet_from_stor_ds
                       for storage in storage_modes_by_man[man]]
for man, storage in links_to_initialize:
    link = f'M{man}-S{storage}'
    phase_column = f'phase_from_{link} (deg)'
    if phase_column not in ds_floquet.df:
        ds_floquet.df[phase_column] = 0.0  # initial correction until phase calibration

    new_link = link not in ds_floquet.df['stor_name'].values
    if new_link or ds_floquet.get_pi_frac(link) == -1 or link in reinitialize_links:
        freq = station.ds_storage.get_freq(link)
        gain = station.ds_storage.get_gain(link)
        if not (np.isfinite(freq) and freq > 0 and np.isfinite(gain) and gain > 0):
            raise ValueError(f'Calibrate the storage frequency and gain for {link} first')
        if new_link:
            phase_defaults = {column: 0.0 for column in ds_floquet.df if column.startswith('phase_from_')}
            ds_floquet.append_dataset(link, pi_frac=preload_pi_frac,
                                      **{'gain (DAC units)': int(gain)}, **phase_defaults)
        ds_floquet.update_freq(link, freq)
        ds_floquet.update_gain(link, gain)
        ds_floquet.update_pi_frac(link, preload_pi_frac)
        ds_floquet.update_waveform(link, 'preload_flattop')
        ds_floquet.update_len(link, preload_flat_length_us)
        ds_floquet.update_ramp_sigma(link, preload_ramp_sigma_us)
        print(f'Initialized {link} at {freq:.4f} MHz, gain {gain}')
ds_floquet.df

# %%
# To keep these starting values as a version before running any calibration:
# station.snapshot_floquet_storage_swap(update_main=False)
floquet_timing = station_floquet_hardware(
    station, swap_stors, floquet_default_dict['scramble_sync_cycles'],
    storage_man_modes=storage_man_modes,
)
print(f'Floquet cycle: {floquet_timing.floquet_cycle_us:.6f} us')
print('Effective couplings (kHz):', 1000 * np.asarray(floquet_timing.couplings_MHz))

# %% [markdown] jupyterlab_notify.notify={"defaultThreshold": "30s", "mode": "default"}
# # Single shot

# %% jupyterlab_notify.notify={"defaultThreshold": "30s", "mode": "default"}
# Define defaults, smart config preprocessing and post-measurement updates
# =====================================
singleshot_defaults = AttrDict(dict(
    reps=RUN.pick(5000, smoke=1000),
    relax_delay=500,
    check_f=False,
    active_reset=False,
    man_reset=False,
    storage_reset=False,
    qubit=0,
    pulse_manipulate=False,
    cavity_freq=4984.373226159381,
    cavity_gain=400,
    cavity_length=2,
    prepulse=False,
    pre_sweep_pulse=None,
    gate_based=True,
    qubits=[0],
)) # Shouldn't be modifying this on the fly!
# You can use kwargs in the run function to override these values

def singleshot_postproc(station, expt):
    expt.analyze(station=station, subdir=station.autocalib_path)
    station.hardware_cfg.device.readout.update(expt.readout_cfg)


# %% jupyterlab_notify.notify={"defaultThreshold": "30s", "mode": "default"}
# Execute
# =================================
ss_runner = CharacterizationRunner(
    station = station,
    ExptClass = meas.HistogramExperiment,
    default_expt_cfg = singleshot_defaults,
    postprocessor = singleshot_postproc,
    job_client=client,
    use_queue=RUN.use_queue,
)

ss = ss_runner.execute(
    go_kwargs=dict(analyze=False, display=False),
    check_f=False,
    active_reset=False, # on recalibration of readout, turn off active reset because it will be wrong for selecting when to apply the qubit pulse
    relax_delay=2000,
    # active_reset=True,
    # relax_delay=200,
    # coupler_current=coupler_current,
    # priority=1,
)
# ss.display()

# %% [markdown]
# # 0. Checks before the Floquet steps (measure only)
#
# What is already calibrated for M2 and for the walk storages (from the config versions) and whether it still
# holds: the qubit ge frequency, the M2 f0-g1 line, and the M2-S sidebands. Each check prints a verdict and
# changes the station only if its `ACCEPT_*` flag is set (in memory; snapshots are separate, `update_main=False`).

# %%
from scipy.optimize import curve_fit as _cf

ACCEPT_QUBIT = False       # write a ge Ramsey correction into device.qubit.f_ge
ACCEPT_SIDEBANDS = False   # write the fitted sideband centres into ds_storage (M2-S rows)
M2_F0G1_LINE_REF = 1820.41  # MHz, spectroscopy line of 2026-11-26 (gain 3000, 1 us gaussian)


def fit_line(x, y, w0=1.0):
    """Lorentzian peak or dip (sign from the largest excursion) -> centre, error, hwhm, amplitude."""
    m = np.median(y)
    d = y - m
    k = int(np.argmax(np.abs(d)))
    s = float(np.sign(d[k]))
    model = lambda xx, y0, a, x0, w: y0 + s * a / (1 + ((xx - x0) / w) ** 2)
    p, c = _cf(model, x, y, p0=[m, abs(d[k]), x[k], w0],
               bounds=([-np.inf, 0, x[0], 0.02], [np.inf, np.inf, x[-1], 20]), maxfev=20000)
    return float(p[2]), float(np.sqrt(abs(c[2, 2]))), float(abs(p[3])), float(p[1])


ds_s, ds_f = station.ds_storage.df, station.ds_floquet.df
names = ["M2"] + [f"M2-S{s}" for s in STORAGES]
print(ds_s[ds_s.stor_name.isin(names)][["stor_name", "freq (MHz)", "pi (mus)", "gain (DAC units)", "last_update"]].to_string())
print(ds_f[ds_f.stor_name.isin(names)][["stor_name", "freq (MHz)", "gain (DAC units)", "last_update"]].to_string())
print("M2 floquet rows still missing:", [n for n in names[1:] if n not in set(ds_f.stor_name)])
print("readout phase:", station.hardware_cfg.device.readout.phase, " qubit f_ge:", station.hardware_cfg.device.qubit.f_ge)

# %% Check 1: qubit ge Ramsey
# Defaults and preprocessor of the qubit Ramsey, as in single_qubit_autocalibrate_v2.py
geramsey_defaults = AttrDict(dict(
    ramsey_freq=0.2, start=0.01, step=0.5, expts=101, reps=200, rounds=1, pre_sweep_pulse=None,
    post_sweep_pulse=None, if_ef=False, ef_init=True, qubits=[0], user_defined_freq=[False, 3568.2038290468167, 5304, 0.035],
    f0g1_cavity=0, normalize=False, active_reset=False, man_reset=False, storage_reset=False, prepulse=None,
    postpulse=None, pre_active_reset_pulse=False, gate_based=False, advance_phase=0, echoes=[False, 0], relax_delay=200,
))


def geramsey_preproc(station, default_expt_cfg, **kwargs):
    expt_cfg = deepcopy(default_expt_cfg)
    expt_cfg.update(kwargs)
    expt_cfg.checkEF = False
    expt_cfg.qubit_ge_init = False
    expt_cfg.qubit_ge_after = False
    expt_cfg.prepulse = False
    expt_cfg.postpulse = False
    return expt_cfg


qramsey_runner = CharacterizationRunner(station=station, ExptClass=meas.RamseyExperiment,
                                        default_expt_cfg=geramsey_defaults, preprocessor=geramsey_preproc,
                                        postprocessor=None, job_client=client)
virtual = 0.1
qram = qramsey_runner.execute(ramsey_freq=virtual, step=3, expts=60, reps=100, active_reset=False,
                              relax_delay=2500, if_ef=False, go_kwargs=dict(analyze=False, display=False))
qram.analyze()
if not station.is_mock:
    fit_f = float(qram.data["fit_avgi"][1])
    adjust = min(abs(virtual - fit_f), virtual + fit_f)  # the two candidates differ by 2 x fit_f at most
    print(f"qubit ge Ramsey: fit frequency {fit_f:.5f} MHz at virtual {virtual} MHz -> detuning candidates "
          f"{virtual - fit_f:+.5f} / {virtual + fit_f:+.5f} MHz; T2* {qram.data['fit_avgi'][3]:.0f} us")
    print("verdict:", "qubit f_ge fine (< 5 kHz)" if abs(virtual - fit_f) < 0.005 else
          "qubit f_ge off: either candidate; rerun with another virtual detuning to pick the sign")
    if ACCEPT_QUBIT and abs(virtual - fit_f) >= 0.005:
        raise RuntimeError("choose the sign from a second Ramsey, then set the frequency by hand")

# %% Check 2: M2 f0-g1 line and a T1 contrast check of the M2 pi pulse
from experiments.single_qubit.t1_cavity_mode import CavityModeT1Experiment

m2_f0g1_runner = CharacterizationRunner(
    station=station, ExptClass=meas.PulseProbeF0g1SpectroscopyExperiment,
    default_expt_cfg=AttrDict(dict(start=None, step=0.1, expts=160, reps=60, rounds=1, length=1, gain=3000,
                                   pulse_type="gaussian", qubit_f=True, qubits=[0], prepulse=False,
                                   relax_delay=200, man_mode_no=2)),
    postprocessor=None, job_client=client)
e = m2_f0g1_runner.execute(man_mode_no=2, start=M2_F0G1_LINE_REF - 6, active_reset=False, relax_delay=800,
                           go_kwargs=dict(analyze=False, display=False))
if not station.is_mock:
    x, y = np.asarray(e.data["xpts"], float), np.asarray(e.data["avgi"], float)
    c0, e0, w, a = fit_line(x, y)
    print(f"M2 f0g1 line {c0:.3f} +/- {e0:.3f} MHz (ref {M2_F0G1_LINE_REF}), hwhm {w:.2f}, amplitude {a:.0f}; "
          f"verdict: {'ok' if abs(c0 - M2_F0G1_LINE_REF) < 0.2 and a > 50 else 'CHECK the M2 f0g1 pulse'}")

m2_t1_runner = CharacterizationRunner(
    station=station, ExptClass=CavityModeT1Experiment,
    default_expt_cfg=AttrDict(dict(start=0, step=25, expts=16, reps=150, rounds=1, qubits=[0], mode="manipulate",
                                   man_mode_idx=2, fock=1, readout="map", active_reset=False, relax_delay=2500)),
    postprocessor=None, job_client=client)
t1e = m2_t1_runner.execute(go_kwargs=dict(analyze=False, display=False))
if not station.is_mock:
    t1e.analyze()
    ro = station.hardware_cfg.device.readout
    i0, i1 = float(t1e.data["avgi"][0]), float(t1e.data["avgi"][-1])
    contrast = (i1 - i0) / (float(ro.Ie[0]) - float(ro.Ig[0]))
    print(f"M2 T1 {t1e.data['T1']:.0f} +/- {t1e.data['T1_err']:.0f} us; |1> -> I {i0:.0f}, vacuum -> I {i1:.0f}; "
          f"contrast {contrast:.2f} of the g/e separation (pi pulses fine if above about 0.85)")

# %% Check 3: M2-S sidebands, one narrow flux-sideband scan per storage (centre against the row of ds_storage)
side_runner = CharacterizationRunner(
    station=station, ExptClass=meas.FluxSpectroscopyF0g1Experiment,
    default_expt_cfg=AttrDict(dict(mode_name=None, bw=4, expts=100, step=None, reps=60, qubit=[0], flux_drive_ch=None,
                                   flux_drive_gain=None, flux_drive_duration=1.0, prepulse=True, postpulse=True,
                                   active_reset=False, relax_delay=2500)),
    preprocessor=None, postprocessor=None, job_client=client)
from experiments.MM_base import MM_base

_base = MM_base(station.hardware_cfg, soccfg=station.soccfg)
_prep = [["qubit", "ge", "pi", 0], ["qubit", "ef", "pi", 0], ["man", "M2", "pi", 0]]
m2_prepulse = _base.get_prepulse_creator(_prep).pulse.tolist()
m2_postpulse = _base.get_prepulse_creator(_prep[-1:-3:-1]).pulse.tolist()

def check_sidebands(storages, window=4.0, npts=100, accept=False):
    """Flux-sideband scan of every M2-S row: centre against the row. Convention of the storage spectroscopy of
    jonginn's notebook: half the row gain and a 2 us flux tone (a pi-length tone at the full gain does not
    reproduce a calibrated swap and gave false alarms on 2026-11-26)."""
    out = {}
    for stor in storages:
        name = f"M2-S{stor}"
        row_freq = float(station.ds_storage.get_freq(name))
        row_gain = int(station.ds_storage.get_gain(name))
        e = side_runner.execute(
            start=row_freq - window, step=2 * window / npts, expts=npts, flux_drive=["low", 1, int(0.5 * row_gain), 2.0],
            pre_sweep_pulse=m2_prepulse, post_sweep_pulse=m2_postpulse, mode_name=name,
            go_kwargs=dict(analyze=False, display=False))
        if station.is_mock:
            continue
        x, y = np.asarray(e.data["xpts"], float), np.asarray(e.data["avgi"], float)
        c0, e0, w, a = fit_line(x, y)
        out[stor] = (row_freq, c0, e0, w, a)
        verdict = "ok" if abs(c0 - row_freq) < 0.05 and a > 40 and w < 1.5 else "OFF or weak"
        print(f"{name}: row {row_freq:.4f} MHz, line {c0:.4f} +/- {e0:.4f} MHz (d = {1e3 * (c0 - row_freq):+.0f} kHz), "
              f"hwhm {w:.2f} MHz, amplitude {a:.0f} -> {verdict}")
        if accept and verdict == "ok" and abs(c0 - row_freq) > 0.01:
            station.ds_storage.update_freq(name, c0)
            print(f"   updated {name} frequency in ds_storage to {c0:.4f} MHz")
    if accept:
        station.snapshot_man1_storage_swap(update_main=False)
    return out


sideband_check = check_sidebands(STORAGES, accept=ACCEPT_SIDEBANDS)


# %%
from experiments import SweepRunner

def man_photon_pulses(station, man_mode_no):
    """Essentially `prep_man_photon` in `MM_dual_rail_base`, which does not
    provide M2 state prep ladder. Added this function to avoid editing Seb's
    personal module just in case.
    
    """
    
    from experiments.MM_dual_rail_base import MM_dual_rail_base

    base = MM_dual_rail_base(station.hardware_cfg, station.soccfg)
    if man_mode_no == 1:
        one_photon_prep_sequence = base.prep_man_photon(man_mode_no)
    else:
        one_photon_prep_sequence = [['qubit', 'ge', 'pi', 0], ['qubit', 'ef', 'pi', 0], ['man', f'M{man_mode_no}', 'pi', 0]]
    return (
        base.get_prepulse_creator(one_photon_prep_sequence).pulse.tolist(),
        base.get_prepulse_creator(one_photon_prep_sequence[-1:-3:-1]).pulse.tolist(),
    )


# %%
# Storage Spectroscopy - New Pattern with CharacterizationRunner
from experiments.MM_dual_rail_base import MM_dual_rail_base


def get_storage_mode_parameters(station, man_mode_no, stor_mode_no):
    """Get pulse parameters for a given storage mode."""
    stor_name = 'M' + str(man_mode_no) + '-S' + str(stor_mode_no)
    freq = station.ds_storage.get_freq(stor_name)
    gain = station.ds_storage.get_gain(stor_name)
    pi_len = station.ds_storage.get_pi(stor_name)
    h_pi_len = station.ds_storage.get_h_pi(stor_name)
    # flux_low_ch = station.hardware_cfg.hw.soc.dacs.flux_low.ch
    # flux_high_ch = station.hardware_cfg.hw.soc.dacs.flux_high.ch
    # ch = flux_low_ch if freq < 1000 else flux_high_ch
    ch = 'low' if freq < 1800 else 'high'

    prepulse, postpulse = man_photon_pulses(station, man_mode_no)

    return freq, gain, pi_len, h_pi_len, ch, prepulse, postpulse


# %% [markdown]
# ## Man-Stor Spectroscopy

# %%
# Configuration defaults
stor_spec_defaults = AttrDict(dict(
    step=0.08,  # bw/expts = 20/250
    expts=250,
    reps=200,
    qubit=[0],
    qubits=[0], # oh well
    man_mode_no=1, 
    stor_mode_no=1, 
    bw=20, 
    flux_drive_ch = None, # if None, will default to value in ds_storage
    flux_drive_gain = None, # if None, will default to value in ds_storage
    flux_drive_duration=5,
    prepulse=True,
    postpulse=True,
    active_reset=False,
    relax_delay=500,
))

def stor_spec_preproc(station, default_expt_cfg, **kwargs):
    """Preprocessor for storage spectroscopy."""
    expt_cfg = deepcopy(default_expt_cfg)
    expt_cfg.update(kwargs)
    
    # Get storage mode parameters
    freq, gain, pi_len, h_pi_len, ch, prepulse, postpulse = get_storage_mode_parameters(
        station, expt_cfg.man_mode_no, expt_cfg.stor_mode_no
    )
    # # manually chaning freq for testing
    if kwargs.get("center_freq", 0) != 0:
        print(" manually chaning freq for testing")
        freq = expt_cfg.center_freq
    
    
    # Set sweep range centered on current frequency
    expt_cfg.start = freq - expt_cfg.bw/2
    expt_cfg.step = expt_cfg.bw / expt_cfg.expts
    # Override flux drive channel and gain if specified
    if expt_cfg.flux_drive_gain:
        gain = expt_cfg.flux_drive_gain
    if expt_cfg.flux_drive_ch:
        ch = expt_cfg.flux_drive_ch
    
    gain = int(0.5 * gain)  # Manual uses half the selected gain, including explicit overrides.
    expt_cfg.flux_drive = [ch, 1, gain, expt_cfg.flux_drive_duration]
    # [ch, freq_placeholder, gain, length(us)]

    # and prepulse/postpulse
    expt_cfg.pre_sweep_pulse = prepulse
    expt_cfg.post_sweep_pulse = postpulse
    
    print(f'Storage spectroscopy for M{expt_cfg.man_mode_no}-S{expt_cfg.stor_mode_no}: freq={freq:.3f} MHz, bw={expt_cfg.bw} MHz')
    
    return expt_cfg

def stor_spec_postproc(station, expt):
    """Postprocessor for storage spectroscopy - updates frequency."""
    man_mode_no = expt.cfg.expt.man_mode_no
    stor_mode_no = expt.cfg.expt.stor_mode_no
    stor_name = f'M{man_mode_no}-S{stor_mode_no}'
    new_freq = expt.data['fit_avgi'][2]
    station.ds_storage.update_freq(stor_name, new_freq)
    station.snapshot_man1_storage_swap(update_main=False)
    print(f'Updated frequency for {stor_name}: {new_freq:.4f} MHz')

# Create runner
stor_spec_runner = CharacterizationRunner(
    station=station,
    ExptClass=meas.FluxSpectroscopyF0g1Experiment,
    default_expt_cfg=stor_spec_defaults,
    preprocessor=stor_spec_preproc,
    postprocessor=stor_spec_postproc,
    job_client=client,
)



# %%
from datetime import datetime

# Configuration defaults for sideband sweep
sideband_chevron_defaults = AttrDict(dict(
    start=0.007, # start time in us
    pi_len_sweep=2.0, # total sweep length in us
    expts=25, # num steps of time
    reps=50,
    rounds=1,
    qubit=0,
    qubits=[0],
    man_mode_no=1,
    prepulse=True,
    postpulse=True,
    active_reset=False,
    man_reset=True,
    storage_reset=True,
    update_post_pulse_phase=[False, 0],
    relax_delay=2500,
))

def sideband_chevron_preproc(station, default_expt_cfg, **kwargs):
    assert 'stor_mode_no' in kwargs
    
    expt_cfg = deepcopy(default_expt_cfg)
    expt_cfg.update(kwargs)
    
    # Get storage mode parameters
    freq, gain, pi_len, h_pi_len, ch, prepulse, postpulse = get_storage_mode_parameters(
        station, expt_cfg.man_mode_no, expt_cfg.stor_mode_no
    )

    stor_name = f'M{expt_cfg.man_mode_no}-S{expt_cfg.stor_mode_no}'
    
    pi_len_sweep = expt_cfg.pi_len_sweep
    expt_cfg.step = pi_len_sweep / (expt_cfg.expts - 1)
    if 'gain' in expt_cfg and expt_cfg.gain is not None:
        gain = expt_cfg.gain  # Override gain if provided
    if expt_cfg.get("freq", None) is not None:
        freq = expt_cfg.freq
        print(f"frequency overrided to {freq} MHz")
    expt_cfg.flux_drive = [ch, freq, gain, 0]
    expt_cfg.pre_sweep_pulse = prepulse
    expt_cfg.post_sweep_pulse = postpulse
    
    print(f'Sideband chevron for {stor_name}: freq={freq:.3f} MHz, gain={gain}')
    
    return expt_cfg

def sideband_chevron_postproc(station, mother_expt):
    expt_cfg = mother_expt.cfg.expt
    print('mom', expt_cfg)
    stor_name = f'M{expt_cfg.man_mode_no}-S{expt_cfg.stor_mode_no}'

    from fitting.fit_display_classes import ChevronFitting

    chevron_analysis = ChevronFitting(
        frequencies=mother_expt.data['freq_sweep'],
        time=mother_expt.data['xpts'][0],
        response_matrix=mother_expt.data['avgi'],
        config=station.hardware_cfg,
        station=station,
    )

    chevron_analysis.analyze()
    
    best_freq = chevron_analysis.results.get('best_frequency_contrast')
        
    if best_freq and not expt_cfg.get("skip_update", False):
        pi_len = abs(np.pi / chevron_analysis.results['best_fit_params_contrast']['omega'])
        if not all(np.isfinite(value) and value > 0 for value in (best_freq, pi_len, expt_cfg.flux_drive[2])):
            raise ValueError(f'{stor_name} chevron requires a positive finite frequency, pi length, and gain')
        print(f"Best frequency found: {best_freq:.4f} MHz")
        station.ds_storage.update_freq(stor_name, best_freq)
        print(f"Updated {stor_name} frequency to {best_freq:.4f} MHz")
        station.ds_storage.update_pi(stor_name, pi_len)
        print('Updated the pi length to:', pi_len)
        station.ds_storage.update_h_pi(stor_name, pi_len / 2)
        print('Updated the h_pi length to:', pi_len / 2)
        station.ds_storage.update_gain(stor_name, expt_cfg.flux_drive[2])
        print('Updated gain to:', expt_cfg.flux_drive[2])
    mother_expt.analysis = chevron_analysis
    # station.snapshot_man1_storage_swap(update_main=False)

sideband_chevron_runner = SweepRunner(
    station=station,
    ExptClass=meas.single_qubit.sideband_general.SidebandGeneralExperiment,
    default_expt_cfg=sideband_chevron_defaults,
    sweep_param='freq',
    preprocessor=sideband_chevron_preproc,
    postprocessor=sideband_chevron_postproc,
    job_client=client
)


# %%
error_amp_stor_defaults = AttrDict(dict(
    reps=50,
    rounds=1,
    qubits=[0],
    man_mode_no=1,
    stor_is_dump=False,
    active_reset=False,
    man_reset=True,
    storage_reset=True,
    relax_delay=2500, 
    expts=30,
)) # Shouldn't be modifying this on the fly!
# You can use kwargs in the run function to override these values

error_amp_gain_stor_coarse_defaults = AttrDict(dict(
    n_start=0,
    n_step=3,
    n_pulses=15,
    expts=50,
))

error_amp_freq_stor_coarse_defaults = AttrDict(dict(
    n_start=0,
    n_step=1,
    n_pulses=5,
    expts=50,
))


def error_amp_stor_preproc(station, default_expt_cfg, **kwargs):
    assert 'stor_mode_no' in kwargs
    assert 'parameter_to_test' in kwargs 

    # construct the defaults
    expt_cfg = deepcopy(default_expt_cfg)
    if kwargs['parameter_to_test'] == 'gain':
        expt_cfg.update(error_amp_gain_stor_coarse_defaults)
    elif kwargs['parameter_to_test'] == 'frequency':
        expt_cfg.update(error_amp_freq_stor_coarse_defaults)

    # override with the passed kwargs
    expt_cfg.update(kwargs)

    stor_mode_no = expt_cfg.stor_mode_no    
    man_mode_no = expt_cfg.man_mode_no

    freq, gain, pi_len, h_pi_len, ch, prepulse, postpulse = get_storage_mode_parameters(
        station, man_mode_no, stor_mode_no
        )
    print(f"Previous freq {freq}, gain {gain}, pi_len {pi_len}")
    expt_cfg.man_reset_modes = list(man_modes)
    expt_cfg.storage_man_modes = {str(stor_mode_no): man_mode_no}

    if 'span' not in expt_cfg:
        if expt_cfg.parameter_to_test == 'gain':
            expt_cfg.span = int(gain * 0.3)
        elif expt_cfg.parameter_to_test == 'frequency':
            expt_cfg.span = 0.15 # MHz
  
    stor_name = f'M{man_mode_no}-S{stor_mode_no}'
    pulse_type = ['storage', stor_name, 'pi', 0]

    if expt_cfg.parameter_to_test == 'frequency':
        start = freq - expt_cfg.span / 2
        step = expt_cfg.span / (expt_cfg.expts - 1)
    elif expt_cfg.parameter_to_test == 'gain':
        start = int(gain - expt_cfg.span / 2)
        step = int(expt_cfg.span / (expt_cfg.expts - 1))
    else:
        raise ValueError("parameter_to_test must be either 'frequency' or 'gain'.")
    expt_cfg.start = start
    expt_cfg.step = step
    expt_cfg.pulse_type = pulse_type 
    return expt_cfg

def error_amp_stor_postproc(station, expt):
    expt.analyze(data=expt.data, state_fin='e')

    stor_name = f'M{expt.cfg.expt.man_mode_no}-S{expt.cfg.expt.stor_mode_no}'
    fit = expt.data.get('fit_avgi')
    xpts = expt.data['x_pts']
    if fit is None or not (0 < fit[2] and min(xpts) <= fit[2] <= max(xpts)):
        print(f'{stor_name} error amplification not saved: no fitted center within the sweep')
        return
    opt_gain = fit[2]
    if expt.cfg.expt.parameter_to_test == 'gain':
        station.ds_storage.update_gain(stor_name, opt_gain)
    elif expt.cfg.expt.parameter_to_test == 'frequency':
        station.ds_storage.update_freq(stor_name, opt_gain)
    station.snapshot_man1_storage_swap(update_main=False)


error_amp_stor_runner = CharacterizationRunner(
    station=station,
    ExptClass=meas.ErrorAmplificationExperiment,
    default_expt_cfg=error_amp_stor_defaults,
    preprocessor=error_amp_stor_preproc,
    postprocessor=error_amp_stor_postproc,
    job_client=client,
)




# %% [markdown]
# # 0b. M2-S sideband (man1 rows) calibration: spectroscopy, chevron, error amplification
#
# The definitions above are taken from `measurement_notebooks/jonginn/single_qubit_manualcalibrate.py` (storage
# spectroscopy, frequency chevron, error amplification) and run with `man_mode_no = 2`. The M2-S rows prepare a
# storage photon (chevron and walk readout use them), so they must be right before the Floquet steps. Order per
# storage: spectroscopy (centre) -> chevron (centre, pi length at the row gain) -> error amplification (frequency,
# gain). Spectroscopy only writes into the station when `ACCEPT_SPEC` is True.

# %%
reset_dump_mode_by_man_mode = {1: 2, 2: 2}
stor_modes = tuple(STORAGES)
STOR_TO_CALIBRATE = list(STORAGES)   # restrict to the storages that failed the check, e.g. [2, 3, 5]
ACCEPT_SPEC = False

# %% Spectroscopy of every storage to calibrate (bw 20 MHz, half the row gain, 2 us flux tone), measure only
stor_spectra = {}
for stor in STOR_TO_CALIBRATE:
    print(f"spectroscopy M2-S{stor}")
    stor_spectra[stor] = stor_spec_runner.execute(
        man_mode_no=2, dump_mode_no=2, stor_mode_no=stor, flux_drive_gain=None, flux_drive_duration=2,
        postprocess=False, reps=200, bw=20, go_kwargs=dict(analyze=False, display=False))
    if station.is_mock:
        continue
    x, y = np.asarray(stor_spectra[stor].data["xpts"], float), np.asarray(stor_spectra[stor].data["avgi"], float)
    c0, e0, w, a = fit_line(x, y)
    row = float(station.ds_storage.get_freq(f"M2-S{stor}"))
    print(f"  M2-S{stor}: row {row:.4f} MHz, line {c0:.4f} +/- {e0:.4f} (d = {c0 - row:+.3f} MHz), hwhm {w:.2f}, amplitude {a:.0f}")
    if ACCEPT_SPEC and a > 40 and abs(c0 - row) < 3 and w < 3:
        station.ds_storage.update_freq(f"M2-S{stor}", c0)
        print("  -> row frequency updated in memory")
if ACCEPT_SPEC:
    station.snapshot_man1_storage_swap(update_main=False)

# %% Chevron (frequency x time) for every storage to calibrate: centre frequency, pi length at the row gain
chev_results = {}
for stor in STOR_TO_CALIBRATE:
    stor_name = f"M2-S{stor}"
    freq0 = float(station.ds_storage.get_freq(stor_name))
    freq_span, freq_step = 2.5, 0.25   # MHz
    print(f"chevron {stor_name} around {freq0:.3f} MHz")
    chev_results[stor] = sideband_chevron_runner.execute(
        man_mode_no=2, reps=50, stor_mode_no=stor, sweep_start=freq0 - freq_span / 2, sweep_stop=freq0 + freq_span / 2,
        sweep_npts=int(freq_span // freq_step + 1), pi_len_sweep=10, expts=50,
        gain=int(station.ds_storage.get_gain(stor_name)), skip_update=False, batch=True, relax_delay=3000)
    chev_results[stor].analysis.display_results(title=chev_results[stor].fname)
print(station.ds_storage.df[station.ds_storage.df.stor_name.isin([f"M2-S{s}" for s in STOR_TO_CALIBRATE])]
      [["stor_name", "freq (MHz)", "pi (mus)", "gain (DAC units)"]].to_string())

# %% Error amplification of frequency and gain (coarse) for every storage to calibrate
coarse_frequency_error_amp, coarse_gain_error_amp = {}, {}
for stor in STOR_TO_CALIBRATE:
    stor_name = f"M2-S{stor}"
    print("error amplification", stor_name)
    coarse_frequency_error_amp[stor] = error_amp_stor_runner.execute(
        man_mode_no=2, stor_mode_no=stor, parameter_to_test="frequency", span=0.2, expts=100, n_step=1, n_pulses=5,
        active_reset=True, man_reset=True, storage_reset=[stor], relax_delay=200,
        reset_dump_mode=reset_dump_mode_by_man_mode[2])
    coarse_gain_error_amp[stor] = error_amp_stor_runner.execute(
        man_mode_no=2, stor_mode_no=stor, parameter_to_test="gain",
        span=int(station.ds_storage.get_gain(stor_name) * 0.3), n_step=1, n_pulses=5,
        active_reset=True, man_reset=True, storage_reset=[stor], relax_delay=200,
        reset_dump_mode=reset_dump_mode_by_man_mode[2])
station.snapshot_man1_storage_swap(update_main=False)
print(station.ds_storage.df[station.ds_storage.df.stor_name.isin([f"M2-S{s}" for s in STOR_TO_CALIBRATE])]
      [["stor_name", "freq (MHz)", "pi (mus)", "gain (DAC units)"]].to_string())

# %% Re-check the sidebands with the narrow-scan check of section 0 (all four storages)
sideband_check = check_sidebands(STORAGES)

# %% [markdown]
# # Floquet calibration of M2 and the walk storages
# The cells below are those of `measurement_notebooks/jonginn/floquet_calibration_v2.py` with `man_modes = [2]`.

# %% [markdown]
# # Floquet pulse calibrations
#
# ## 1. Gain chevron

# %%
floquet_gain_chev_defaults = AttrDict(dict(
    expts = 1,
    reps = 100,
    rounds = 1,
    qubits = [0],
    ro_stor = 0, # storage mode number that gets read out in the end
    f0g1_cavity = 1,  # overridden by the selected manipulate
    detunes=np.linspace(-0.3, 0.3, 11).tolist(),
    swept_params = ['detune', 'gain'],
    normalize = False,
    active_reset = False,
    man_reset = False,
    storage_reset = False,
    prepulse=True,
    postpulse=True,
    init_fock=True,
)) # Shouldn't be modifying this on the fly!
floquet_gain_chev_defaults.update(active_reset_default_dict)
floquet_gain_chev_defaults.update(floquet_default_dict)
# You can use kwargs in the run function to override these values

def floquet_gain_chev_preproc(station, default_expt_cfg, **kwargs):
    """Gains from 0 up to ``max_gain`` (default: 10x the current gain, at most
    15000), in ``gain_expts`` points."""
    assert 'init_stor' in kwargs
    expt_cfg = deepcopy(default_expt_cfg)
    expt_cfg.update(kwargs)
    max_gain = expt_cfg.get("max_gain", 15000)
    gain_expts = expt_cfg.get("gain_expts", 11)
    if max_gain == 15000:
        max_gain = np.minimum(10.0 * station.ds_floquet.get_gain(f'M{expt_cfg.man_mode_no}-S{expt_cfg.init_stor}'), max_gain)
    expt_cfg.gains = np.linspace(0, max_gain, gain_expts).astype(int).tolist()
    return expt_cfg

def floquet_gain_chev_postproc(station, expt):
    """Accept the chevron: the best detuning into the frequency, pi/(omega) into the gain."""
    stor_name = f'M{expt.cfg.expt.man_mode_no}-S{expt.cfg.expt.init_stor}'
    expt.analyze(station=station)
    results = expt.chevron_analysis.results
    best_detune = results.get('best_frequency_contrast')
    if best_detune is not None:
        new_freq = station.ds_floquet.get_freq(stor_name) + best_detune
        station.ds_floquet.update_freq(stor_name, new_freq)
        print(f"Best detune {best_detune:.4f} MHz; {stor_name} frequency -> {new_freq:.4f} MHz")
        pi_frac = station.ds_floquet.get_pi_frac(stor_name)
        old_gain = station.ds_floquet.get_gain(stor_name)
        frac_pi_gain = abs(np.pi / results['best_fit_params_contrast']['omega'])
        station.ds_floquet.update_gain(stor_name, frac_pi_gain)
        print(f'pi/{pi_frac} gain {old_gain:.4f} -> {frac_pi_gain:.4f}')
    expt.chevron_analysis.display_results()
    station.snapshot_floquet_storage_swap(update_main=False)

# %%
floquet_gain_chev_runner = CharacterizationRunner(
    station=station,
    ExptClass=FloquetGainChevronExperiment,
    ExptProgram=FloquetGainChevronProgram,
    default_expt_cfg=floquet_gain_chev_defaults,
    preprocessor=floquet_gain_chev_preproc,
    job_client=client,
    use_queue=RUN.use_queue,
)

man_mode_for_gain_chevron = 2
stor_modes_for_gain_chevron = list(STORAGES)
detune_span = 1.0
freq_len_expt = {}
for stor in stor_modes_for_gain_chevron:
    man = man_mode_for_gain_chevron
    print(f'Running Floquet frequency vs gain chevron for M{man}-S{stor}')
    freq_len_expt[man, stor] = floquet_gain_chev_runner.execute(
        init_stor=stor,
        detunes=np.linspace(-detune_span, detune_span, 21).tolist(),
        reps=50,
        gain_expts=21,
        max_gain=8000,
        debug=False,
        man_mode_no=man,
        f0g1_cavity=man,
        readout_man_mode=man,
        storage_man_modes={str(stor): man},
        relax_delay=200,
        active_reset=True,
        man_reset=True,
        man_reset_modes=[man],
        storage_reset=[stor],
        reset_dump_mode=active_reset_default_dict["reset_dump_mode"],
    )

# %%
# Replace freq_len_expt with a list of (manipulate, storage) pairs to save a subset.
for pair in freq_len_expt:
    floquet_gain_chev_postproc(station, freq_len_expt[pair])

# %%
# station.ds_floquet.update_gain('M1-S7', 4800)
# station.ds_floquet.update_freq('M1-S5', 1048.0505)

# %% [markdown]
# ## 2. Error amplification

# %%
error_amp_floquet_defaults = AttrDict(dict(
    reps=100,
    rounds=1,
    qubits=[0],
    active_reset=False,
    man_mode_no=1,
    stor_is_dump=False,
    man_reset=True,
    storage_reset=True,
    relax_delay=2500,
    expts=25,
    qubit_start_storage='g',
    floquet_hardware_loop=floquet_default_dict["floquet_hardware_loop"],
    scramble_sync_cycles=floquet_default_dict["scramble_sync_cycles"],
)) # Shouldn't be modifying this on the fly!
error_amp_floquet_defaults.update(active_reset_default_dict)
error_amp_floquet_defaults.update(floquet_default_dict)
# You can use kwargs in the run function to override these values

error_amp_gain_floquet_coarse_defaults = AttrDict(dict(
    n_pulses=8,
    span=4000,#4000
    expts=30,#30
))

error_amp_freq_floquet_coarse_defaults = AttrDict(dict(
    n_pulses=7,
    span=0.25,
    expts=50,
))

def error_amp_floquet_preproc(station, default_expt_cfg, **kwargs):
    """The coarse block of the scanned parameter, then the kwargs; the scan is
    centred on the dataset's current value, ``span`` wide."""
    assert 'stor_mode_no' in kwargs
    assert 'parameter_to_test' in kwargs
    expt_cfg = deepcopy(default_expt_cfg)
    expt_cfg.update({'gain': error_amp_gain_floquet_coarse_defaults,
                     'frequency': error_amp_freq_floquet_coarse_defaults}[kwargs['parameter_to_test']])
    expt_cfg.update(kwargs)
    stor_name = f'M{expt_cfg.man_mode_no}-S{expt_cfg.stor_mode_no}'
    pi_frac = int(station.ds_floquet.get_pi_frac(stor_name))
    expt_cfg.pulse_type = ['floquet', f'M{expt_cfg.man_mode_no}-{"D" if expt_cfg.stor_is_dump else "S"}'
                                      f'{expt_cfg.stor_mode_no}', f'pi/{pi_frac}', 0]
    if expt_cfg.parameter_to_test == 'frequency':
        expt_cfg.start = station.ds_floquet.get_freq(stor_name) - expt_cfg.span / 2
        expt_cfg.step = expt_cfg.span / (expt_cfg.expts - 1)
    else:
        expt_cfg.start = int(station.ds_floquet.get_gain(stor_name) - expt_cfg.span / 2)
        expt_cfg.step = int(expt_cfg.span / (expt_cfg.expts - 1))
    return expt_cfg

def error_amp_floquet_postproc(station, expt):
    """Accept the fitted centre into ds_floquet.

    Uses analyze's default periodic=True fit, as before; see
    docs/qsim/mbr_step9_plan.md 0.4 before changing it.
    """
    expt.analyze(data=expt.data, state_fin='e')
    opt_val = expt.data['fit_avgi'][2]
    stor_name = f'M{expt.cfg.expt.man_mode_no}-S{expt.cfg.expt.stor_mode_no}'
    if expt.cfg.expt.parameter_to_test == 'gain':
        station.ds_floquet.update_gain(stor_name, opt_val)
    else:
        station.ds_floquet.update_freq(stor_name, opt_val)
    print(f'Updated {expt.cfg.expt.parameter_to_test} for {stor_name} to {opt_val}')
    station.snapshot_floquet_storage_swap(update_main=False)

error_amp_floquet_runner = CharacterizationRunner(
    station=station,
    ExptClass=meas.single_qubit.error_amplification.ErrorAmplificationExperiment,
    default_expt_cfg=error_amp_floquet_defaults,
    preprocessor=error_amp_floquet_preproc,
    postprocessor=error_amp_floquet_postproc,
    job_client=client,
    use_queue=RUN.use_queue,
)

# %%
man_mode_for_error_amp = 2
stor_modes_for_error_amp = list(STORAGES)

# Span per storage S1 through S7. Gain spans are fractions of the current gain.
freq_span_list = [0.1, 0.07, 0.07, 0.1, 0.1, 0.1, 0.1]
gain_span_list = [None, None, None, 0.2, 0.25, 0.25, 0.25]
freq_span_default = 0.1
gain_span_default = 0.3

# %% [markdown]
# ### Coarse

# %%
do_active_reset = False
relax_delay = 200 if do_active_reset else 8000
span_divisor = 1
RUN_ERROR_AMP_COARSE_FREQ = True
RUN_ERROR_AMP_COARSE_GAIN = False

error_amp_freq_coarse, error_amp_gain_coarse = {}, {}
for stor in stor_modes_for_error_amp:
    man = man_mode_for_error_amp
    freq_span = freq_span_list[stor - 1]
    if freq_span is None:
        freq_span = freq_span_default
    gain_span = gain_span_list[stor - 1]
    if gain_span is None:
        gain_span = gain_span_default
    routing_and_reset = dict(
        man_mode_no=man,
        f0g1_cavity=man,
        readout_man_mode=man,
        storage_man_modes={str(stor): man},
        relax_delay=relax_delay,
        active_reset=do_active_reset,
        man_reset=True,
        man_reset_modes=[man],
        storage_reset=[stor],
        reset_dump_mode=active_reset_default_dict["reset_dump_mode"],
    )

    if RUN_ERROR_AMP_COARSE_FREQ:
        error_amp_freq_coarse[man, stor] = error_amp_floquet_runner.execute(
            stor_mode_no=stor,
            parameter_to_test='frequency',
            go_kwargs=dict(analyze=False, progress=True, display=False),
            span=freq_span / span_divisor,
            **routing_and_reset,
        )
    if RUN_ERROR_AMP_COARSE_GAIN:
        gain = station.ds_floquet.get_gain(f'M{man}-S{stor}')
        error_amp_gain_coarse[man, stor] = error_amp_floquet_runner.execute(
            stor_mode_no=stor,
            parameter_to_test='gain',
            go_kwargs=dict(analyze=False, progress=True, display=False),
            span=int(gain * gain_span / span_divisor),
            expts=60,
            **routing_and_reset,
        )

# %% [markdown]
# ### Fine

# %% jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}
span_divisor = 2
error_amp_freq_fine, error_amp_gain_fine = {}, {}
for stor in stor_modes_for_error_amp:
    man = man_mode_for_error_amp
    freq_span = freq_span_list[stor - 1]
    if freq_span is None:
        freq_span = freq_span_default
    gain_span = gain_span_list[stor - 1]
    if gain_span is None:
        gain_span = gain_span_default
    routing_and_reset = dict(
        man_mode_no=man,
        f0g1_cavity=man,
        readout_man_mode=man,
        storage_man_modes={str(stor): man},
        relax_delay=200,
        active_reset=True,
        man_reset=True,
        man_reset_modes=[man],
        storage_reset=[stor],
        reset_dump_mode=active_reset_default_dict["reset_dump_mode"],
    )

    error_amp_freq_fine[man, stor] = error_amp_floquet_runner.execute(
        stor_mode_no=stor,
        parameter_to_test='frequency',
        go_kwargs=dict(analyze=False, progress=True, display=False),
        span=freq_span / span_divisor,
        **routing_and_reset,
    )
    gain = station.ds_floquet.get_gain(f'M{man}-S{stor}')
    error_amp_gain_fine[man, stor] = error_amp_floquet_runner.execute(
        stor_mode_no=stor,
        parameter_to_test='gain',
        go_kwargs=dict(analyze=False, progress=True, display=False),
        span=int(gain * gain_span / span_divisor),
        expts=60,
        **routing_and_reset,
    )

# %% jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}
station.update_all_station_snapshots()

# %% [markdown]
# ## 3. Phase accumulation

# %%
sideband_stark_error_amp_defaults = AttrDict(dict(
    expts=1,
    reps=100,
    rounds=1,
    qubits=[0],
    f0g1_cavity=1,  #  1/2 name of manipulate cavity
    init_stor=0, # storage mode number to initialize to n=1 Fock state (0=man)
    ro_stor=0, # storage mode number that gets read out in the end (0=man)
    advance_phases=np.linspace(-15, 15, 51).tolist(),
    n_pulses=np.arange(0, 24, 4).tolist(),
    swept_params=['n_pulse', 'advance_phase'],
    normalize=False, # not sure what this does
    active_reset=False,
    man_reset=False,
    storage_reset=False,
    prepulse=True,
    postpulse=True,
    init_fock=True,
))
sideband_stark_error_amp_defaults.update(active_reset_default_dict)
sideband_stark_error_amp_defaults.update(floquet_default_dict)

def sideband_stark_error_amp_preproc(station, default_expt_cfg, **kwargs):
    assert 'stor_A' in kwargs
    assert 'stor_B' in kwargs
    expt_cfg = deepcopy(default_expt_cfg)
    expt_cfg.update(kwargs)
    return expt_cfg

def sideband_stark_error_amp_postproc(station, expt):
    """Accept the Stark phase that a swap of stor_B leaves on stor_A."""
    cfg = expt.cfg.expt
    stor_name = f'M{cfg.man_mode_no}-S{cfg.stor_A}'
    from_stor_name = f'M{cfg.pulsed_man_mode}-S{cfg.stor_B}'
    expt.analyze(fit=True)
    expt.display(fit=True)
    # Open question (jonginn): the sequence plays pi/12, -pi/12 on the from_stor
    # swap, so /2 was expected; the undivided value calibrates correctly.
    opt_phase = expt.data['fit_avgi'][2]
    print("Opt phase on", stor_name, "from", from_stor_name, ":", opt_phase)
    station.ds_floquet.update_phase_from(stor_name, from_stor_name, opt_phase)

# %%
sideband_stark_error_amp_runner = CharacterizationRunner(
    station=station,
    ExptClass=meas.SidebandStarkAmplificationExperiment,
    ExptProgram=meas.SidebandStarkAmplificationProgram,
    default_expt_cfg=sideband_stark_error_amp_defaults,
    preprocessor=sideband_stark_error_amp_preproc,
    postprocessor=sideband_stark_error_amp_postproc,
    job_client=client,
    use_queue=RUN.use_queue,
)
phase_expts = {}

# %%
# Measure how a pulse on S_B shifts the phase of the M–S_A swap.
man_modes_for_phase = [1, 2]
phase_pairs = [(stor_a, stor_b) for man in man_modes if man in man_modes_for_phase
               for stor_a in storage_modes_by_man[man]
               for stor_b in storage_modes_by_man[man] if stor_a != stor_b]
# Add any cross-group pairs to measure, in (affected storage, pulsed storage) order.
cross_group_phase_pairs = []
do_active_reset = True
relax_delay = 200 if do_active_reset else 8000

for stor_a, stor_b in phase_pairs + cross_group_phase_pairs:
    man_a = storage_man_modes[stor_a]
    man_b = storage_man_modes[stor_b]
    print(f'Measuring phase on M{man_a}-S{stor_a} from M{man_b}-S{stor_b}')
    phase_expts[stor_a, stor_b] = sideband_stark_error_amp_runner.execute(
        stor_A=stor_a,
        stor_B=stor_b,
        pulsed_man_mode=man_b,
        reps=100,
        include_10cycles_buffer=floquet_default_dict["include_10cycles_buffer"],
        include_10cycles_buffer_in_pi_half=floquet_default_dict["include_10cycles_buffer_in_pi_half"],
        scramble_sync_cycles=floquet_default_dict["scramble_sync_cycles"],
        advance_phases=np.linspace(-10, 10, 51).tolist(),
        man_mode_no=man_a,
        f0g1_cavity=man_a,
        readout_man_mode=man_a,
        storage_man_modes={str(stor_a): man_a, str(stor_b): man_b},
        relax_delay=relax_delay,
        active_reset=do_active_reset,
        man_reset=True,
        man_reset_modes=list(man_modes),
        storage_reset=[stor_a, stor_b],
        reset_dump_mode=active_reset_default_dict["reset_dump_mode"],
    )

# %%
station.snapshot_floquet_storage_swap(update_main=False)

# %% [markdown]
# ### Redo or add calibration
#
# Set one (affected storage, pulsed storage) pair and run a wider phase scan.

# %% tags=["suite-skip"]
phase_pair_to_redo = None  # e.g. (2, 3)
if phase_pair_to_redo is not None:
    stor_a, stor_b = phase_pair_to_redo
    man_a = storage_man_modes[stor_a]
    man_b = storage_man_modes[stor_b]
    print(f'Measuring phase on M{man_a}-S{stor_a} from M{man_b}-S{stor_b}')
    phase_expts[stor_a, stor_b] = sideband_stark_error_amp_runner.execute(
        stor_A=stor_a,
        stor_B=stor_b,
        pulsed_man_mode=man_b,
        reps=100,
        include_10cycles_buffer=floquet_default_dict["include_10cycles_buffer"],
        include_10cycles_buffer_in_pi_half=floquet_default_dict["include_10cycles_buffer_in_pi_half"],
        scramble_sync_cycles=floquet_default_dict["scramble_sync_cycles"],
        advance_phases=np.linspace(-30, 30, 301).tolist(),
        man_mode_no=man_a,
        f0g1_cavity=man_a,
        readout_man_mode=man_a,
        storage_man_modes={str(stor_a): man_a, str(stor_b): man_b},
        relax_delay=100,
        active_reset=True,
        man_reset=True,
        man_reset_modes=list(man_modes),
        storage_reset=[stor_a, stor_b],
        reset_dump_mode=active_reset_default_dict["reset_dump_mode"],
    )
    station.snapshot_floquet_storage_swap(update_main=False)

# %% [markdown]
# ### Add modes
#
# Use storages already assigned above. Measure both directions for pairs
# involving an added storage and reuse the stored phase for existing pairs.

# %% tags=["suite-skip"]
pre_existing_stor_modes = []  # e.g. [2, 3]
stor_modes_to_add = []  # e.g. [4]
if stor_modes_to_add:
    total_stor_modes = list(dict.fromkeys(pre_existing_stor_modes + stor_modes_to_add))
    for stor_a in total_stor_modes:
        for stor_b in total_stor_modes:
            if stor_a == stor_b:
                continue
            if stor_a in pre_existing_stor_modes and stor_b in pre_existing_stor_modes:
                continue
            man_a = storage_man_modes[stor_a]
            man_b = storage_man_modes[stor_b]
            print(f'Measuring phase on M{man_a}-S{stor_a} from M{man_b}-S{stor_b}')
            phase_expts[stor_a, stor_b] = sideband_stark_error_amp_runner.execute(
                stor_A=stor_a,
                stor_B=stor_b,
                pulsed_man_mode=man_b,
                reps=100,
                include_10cycles_buffer=floquet_default_dict["include_10cycles_buffer"],
                include_10cycles_buffer_in_pi_half=floquet_default_dict["include_10cycles_buffer_in_pi_half"],
                scramble_sync_cycles=floquet_default_dict["scramble_sync_cycles"],
                advance_phases=np.linspace(-20, 20, 101).tolist(),
                man_mode_no=man_a,
                f0g1_cavity=man_a,
                readout_man_mode=man_a,
                storage_man_modes={str(stor_a): man_a, str(stor_b): man_b},
                relax_delay=100,
                active_reset=True,
                man_reset=True,
                man_reset_modes=list(man_modes),
                storage_reset=[stor_a, stor_b],
                reset_dump_mode=active_reset_default_dict["reset_dump_mode"],
            )
    station.snapshot_floquet_storage_swap(update_main=False)

# %% [markdown]
# # 4. Quantum walk with bare readout
#
# Both groups evolve in every shot. Each readout repeats the same preparation
# and Floquet sequence, then maps one physical mode onto the qubit.

# %%
dm_sideband_scramble_defaults = AttrDict(dict(
    expts=1,
    reps=100,
    rounds=1,
    qubits=[0],
    ro_stor=0, # storage mode number that gets read out in the end

    init_fock=True,

    normalize=False,
    active_reset=False,
    man_reset=False,
    storage_reset=False,
    prepulse=True,
    postpulse=True,
)) # Shouldn't be modifying this on the fly!
dm_sideband_scramble_defaults.update(active_reset_default_dict)
dm_sideband_scramble_defaults.update(floquet_default_dict)
# You can use kwargs in the run function to override these values

def sideband_scramble_preproc(station, default_expt_cfg, **kwargs):
    assert kwargs.get('swept_params')
    assert 'init_stor' in kwargs
    expt_cfg = deepcopy(default_expt_cfg)
    expt_cfg.update(kwargs)
    if not expt_cfg.init_fock:
        assert 'init_alpha' in kwargs or 'init_man_fock_state' in kwargs
    return expt_cfg

# %%
photon_numbers = {1: initial_m1_photon_number, 2: initial_m2_photon_number}
for man, count in photon_numbers.items():
    if not isinstance(count, (int, np.integer)) or count < 0 or (count and man not in man_modes):
        raise ValueError(f'Invalid initial photon number for M{man}: {count}')

# Keep the original one-photon preparation for a single manipulate.
fock_prep = {}
if len(man_modes) == 2 or photon_numbers[man_modes[0]] != 1:
    fock_prep = dict(initial_m1_photon_number=initial_m1_photon_number,
                     initial_m2_photon_number=initial_m2_photon_number)

dmscramble_runner = CharacterizationRunner(
    station=station,
    ExptClass=meas.QsimExperiment,
    ExptProgram=meas.DarkModeScrambleProgram,
    default_expt_cfg=dm_sideband_scramble_defaults,
    preprocessor=sideband_scramble_preproc,
    postprocessor=None,
    job_client=client,
    use_queue=RUN.use_queue,
)

# One job per chunk of Floquet cycles (the tProc instruction memory).
max_cycle = RUN.pick(300, smoke=3)
cycles_per_job = 300
floquet_cycles_list = [np.arange(first, min(first + cycles_per_job, max_cycle), 1)
                       for first in range(0, max_cycle, cycles_per_job)]

detunings = [0] * len(swap_stors)
readout_modes = [(man, stor) for man in man_modes for stor in [0, *storage_modes_by_man[man]]]

scramble_expts = {}
for man, meas_stor in tqdm(readout_modes):
    scramble_expts[man, meas_stor] = []
    for floquet_cycles in floquet_cycles_list:
        scramble_expts[man, meas_stor].append(dmscramble_runner.execute(
            reps=RUN.pick(300, smoke=100),
            init_fock=True,
            init_stor=0,
            ro_stor=meas_stor,
            man_mode_no=man_modes[0],
            readout_man_mode=man,
            storage_man_modes={str(storage): hub for storage, hub in storage_man_modes.items()},
            **fock_prep,
            relax_delay=200,
            active_reset=True,
            pre_relax_delay=100,
            man_reset=True,
            man_reset_modes=list(man_modes),
            storage_reset=swap_stors,
            reset_dump_mode=active_reset_default_dict["reset_dump_mode"],
            dump_reset_iter_num=active_reset_default_dict["dump_reset_iter_num"],
            swap_stors=swap_stors,
            update_phases=True,
            detunings=detunings,
            floquet_cycles=floquet_cycles,
            swept_params=['floquet_cycle'],
            custom_prepulse=False,
            custom_postpulse=False,
            debug=False,
            swap_man_dark=False,
            map_to_qubit_ge=True,
            prepulse=True,   # for debugging. Should always be true
            postpulse=True,  # for debugging. Should always be true
            palindrome_scramble=floquet_default_dict["palindrome_scramble"],
            scramble_sync_cycles=floquet_default_dict["scramble_sync_cycles"],
        ))
# %% [markdown]
# ## Quantum walk curves and color map
#
# Both views show the same average I in ADC units. The bare readout does
# not resolve photon number. The time axis uses the compiled cycle duration.

# %%
cycle_us = floquet_cycle_us([job for jobs in scramble_expts.values() for job in jobs])
walk_data = {mode: pool_by_readout(jobs)[mode[1]] for mode, jobs in scramble_expts.items()}
cycles = next(iter(walk_data.values()))['floquet_cycle']
time_us = cycles * cycle_us

fig, axes = plt.subplots(len(man_modes), 1, sharex=True, squeeze=False, figsize=(9, 3 * len(man_modes)))
labels, signals = [], []
for ax, man in zip(axes[:, 0], man_modes):
    for stor in [0, *storage_modes_by_man[man]]:
        trace = walk_data[man, stor]
        if not np.array_equal(trace['floquet_cycle'], cycles):
            raise ValueError(f'M{man}, readout {stor} has a different Floquet cycle sweep')
        label = f'M{man}' if stor == 0 else f'S{stor}'
        ax.plot(time_us, trace['avgi'], label=label)
        labels.append(label)
        signals.append(trace['avgi'])
    ax.set_ylabel('Avg I (ADC units)')
    ax.legend()
    ax.grid(alpha=0.25)
axes[-1, 0].set_xlabel('Time (µs)')
fig.tight_layout()
plt.show()

# %%
fig, ax = plt.subplots(figsize=(9, max(3, 0.45 * len(labels))))
mesh = ax.pcolormesh(time_us, np.arange(len(labels)), signals, shading='nearest', cmap='viridis')
ax.set_yticks(np.arange(len(labels)), labels)
ax.invert_yaxis()
if len(man_modes) == 2:
    ax.axhline(len(storage_modes_by_man[man_modes[0]]) + 0.5, color='white')
ax.set_xlabel('Time (µs)')
ax.set_ylabel('Readout mode')
fig.colorbar(mesh, ax=ax, label='Avg I (ADC units)')
fig.tight_layout()
plt.show()

# %%


# %% [markdown]
# # 5. Does the single-photon walk agree with the calibrated couplings? (a model check, not a measurement)
#
# One photon in M2, hopping to the `STORAGES` with the effective couplings g_i of `station_floquet_hardware`
# (the Floquet pi/40 pulses; population oscillates at 2 g for one storage). The data are the average I of each
# readout, I = a P + b with a and b fitted per trace; the model has two shared parameters, a scale s of all
# couplings and a photon lifetime tau.

# %%
from scipy.optimize import least_squares

timing = station_floquet_hardware(station, swap_stors, floquet_default_dict["scramble_sync_cycles"],
                                  storage_man_modes=storage_man_modes)
g_MHz = np.asarray(timing.couplings_MHz, float)
print("couplings (kHz):", dict(zip(swap_stors, (1e3 * g_MHz).round(1))),
      f"; cycle {timing.floquet_cycle_us:.4f} us (compiled {cycle_us:.4f} us)")


def star_probabilities(g, t_us, scale=1.0):
    """P(hub), P(storage 1..N) of a single photon that starts in the hub (rows: time)."""
    n = len(g) + 1
    H = np.zeros((n, n))
    H[0, 1:] = H[1:, 0] = 2 * np.pi * scale * np.asarray(g)  # rad / us
    w, V = np.linalg.eigh(H)
    amps = (np.exp(-1j * np.outer(t_us, w)) * V[0, :]) @ V.T
    return np.abs(amps) ** 2


def walk_traces(man):
    return [("M%d" % man, walk_data[man, 0])] + [(f"S{s}", walk_data[man, s]) for s in storage_modes_by_man[man]]


man = man_modes[0]
traces = walk_traces(man)


def residuals(params, return_fit=False):
    s, tau = params
    P = star_probabilities(g_MHz, time_us, s) * np.exp(-time_us / tau)[:, None]
    out, fits = [], []
    for k, (label, trace) in enumerate(traces):
        y = np.asarray(trace["avgi"], float)
        A = np.vstack([P[:, k], np.ones_like(y)]).T
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        fits.append(A @ coef)
        out.append((y - A @ coef) / max(np.ptp(y), 1e-9))
    return (fits, out) if return_fit else np.concatenate(out)


sol = least_squares(residuals, x0=[1.0, 100.0], bounds=([0.5, 10.0], [1.5, 5000.0]))
fits, res = residuals(sol.x, return_fit=True)
print(f"coupling scale s = {sol.x[0]:.3f} (1 = the calibrated couplings), photon lifetime tau = {sol.x[1]:.0f} us")
for (label, trace), fit_k, r in zip(traces, fits, res):
    print(f"  {label}: rms residual {np.sqrt(np.mean(r ** 2)):.3f} of the trace range")

fig, axes = plt.subplots(len(traces), 1, sharex=True, figsize=(9, 2.0 * len(traces)))
for ax, (label, trace), fit_k in zip(np.atleast_1d(axes), traces, fits):
    ax.plot(time_us, trace["avgi"], ".", ms=3, label="data")
    ax.plot(time_us, fit_k, "-", lw=1, label="model")
    ax.set_ylabel(label)
np.atleast_1d(axes)[0].legend()
np.atleast_1d(axes)[-1].set_xlabel("time (us)")
fig.tight_layout()
plt.show()

# %% [markdown]
# # 5b. Tune a storage inside the walk (frequency and gain), what the chevron and error amplification missed
#
# On 2026-11-26 the chevrons and error amplification left S4 and S6 off: S4 hit the edge of its error-amplification
# window, S6 had two bright lobes. A walk with only that storage (hub M2 + one storage) is a direct test: after
# 40 cycles of pi/40 pulses the hub photon is in the storage at resonance and at the right gain (M2 I at its vacuum
# level, about -105). `walk_two_mode` scans detuning or gain of one storage; `walk_full_scan` scans the detuning of
# one storage inside the full walk and reads that storage after 25 cycles (peak = best).

# %%
def walk_two_mode(stor, det=0.0, ncyc=40, ro=0, reps=200):
    return dmscramble_runner.execute(
        reps=reps, init_fock=True, init_stor=0, ro_stor=ro, man_mode_no=2, readout_man_mode=2,
        storage_man_modes={str(stor): 2}, relax_delay=200, active_reset=True, pre_relax_delay=100, man_reset=True,
        man_reset_modes=[2], storage_reset=[stor], reset_dump_mode=active_reset_default_dict["reset_dump_mode"],
        dump_reset_iter_num=active_reset_default_dict["dump_reset_iter_num"], swap_stors=[stor], update_phases=True,
        detunings=[det], floquet_cycles=np.array([ncyc]), swept_params=["floquet_cycle"], custom_prepulse=False,
        custom_postpulse=False, debug=False, swap_man_dark=False, map_to_qubit_ge=True, prepulse=True, postpulse=True,
        palindrome_scramble=floquet_default_dict["palindrome_scramble"],
        scramble_sync_cycles=floquet_default_dict["scramble_sync_cycles"])


def walk_full_scan(stor, det, ncyc=25, reps=300):
    dets = [0.0] * len(swap_stors)
    dets[swap_stors.index(stor)] = float(det)
    return dmscramble_runner.execute(
        reps=reps, init_fock=True, init_stor=0, ro_stor=stor, man_mode_no=2, readout_man_mode=2,
        storage_man_modes={str(s): h for s, h in storage_man_modes.items()}, relax_delay=200, active_reset=True,
        pre_relax_delay=100, man_reset=True, man_reset_modes=[2], storage_reset=swap_stors,
        reset_dump_mode=active_reset_default_dict["reset_dump_mode"], dump_reset_iter_num=active_reset_default_dict["dump_reset_iter_num"],
        swap_stors=swap_stors, update_phases=True, detunings=dets, floquet_cycles=np.array([ncyc]),
        swept_params=["floquet_cycle"], custom_prepulse=False, custom_postpulse=False, debug=False, swap_man_dark=False,
        map_to_qubit_ge=True, prepulse=True, postpulse=True, palindrome_scramble=floquet_default_dict["palindrome_scramble"],
        scramble_sync_cycles=floquet_default_dict["scramble_sync_cycles"], show=False, log=False)


WALK_TUNE = []   # storages to tune with a two-mode walk, e.g. [4, 6]
for stor in WALK_TUNE:
    name = f"M2-S{stor}"
    dets = np.round(np.linspace(-0.3, 0.3, 13), 3)
    vals = [float(np.ravel(walk_two_mode(stor, float(d)).data["avgi"])[0]) for d in dets]
    print(name, "M2 I at 40 cycles vs detuning (lower = more transferred):", dict(zip(dets.tolist(), np.round(vals).astype(int).tolist())))
    g0 = station.ds_floquet.get_gain(name)
    gains = np.round(g0 * np.linspace(0.7, 1.3, 13)).astype(int)
    gvals = []
    for g in gains:
        station.ds_floquet.update_gain(name, int(g))
        gvals.append(float(np.ravel(walk_two_mode(stor, 0.0).data["avgi"])[0]))
    station.ds_floquet.update_gain(name, g0)
    print(name, "M2 I at 40 cycles vs gain:", dict(zip(gains.tolist(), np.round(gvals).astype(int).tolist())))

# %% Per-storage detuning inside the full walk (set `FULL_TUNE`, then move each floquet row by the peak offset)
FULL_TUNE = []   # e.g. list(STORAGES)
full_scan = {}
for stor in FULL_TUNE:
    ds = np.round(np.linspace(-0.2, 0.2, 9), 3)
    vals = [float(np.ravel(walk_full_scan(stor, d).data["avgi"])[0]) for d in ds]
    full_scan[stor] = (ds, np.array(vals))
    print(f"M2-S{stor} (row {station.ds_floquet.get_freq(f'M2-S{stor}'):.4f} MHz): storage I at 25 cycles vs detuning:",
          dict(zip(ds.tolist(), np.round(vals).astype(int).tolist())))

# %% [markdown]
# # 6. Two-photon walk (M2 prepared with two photons)
#
# The preparation uses the two M2 f0-g1 swaps of `multiphoton_joint` (keys "0,0" and "0,1"). For non-interacting
# bosons the two-photon hub statistics follow from the one-photon hub probability p(t): P(n=1) = 2 p (1 - p),
# P(n=2) = p^2, P(n=0) = (1 - p)^2. Here p(t) comes from the measured one-photon M2 trace (no star model), so the
# check does not depend on the couplings being equal. The map readout may see P(n=1) or P(n >= 1): both are fitted.

# %%
def two_photon_job(ro, reps=300):
    return dmscramble_runner.execute(
        reps=reps, init_fock=True, init_stor=0, ro_stor=ro, man_mode_no=2, readout_man_mode=2,
        storage_man_modes={str(s): h for s, h in storage_man_modes.items()}, initial_m1_photon_number=0,
        initial_m2_photon_number=2, relax_delay=200, active_reset=True, pre_relax_delay=100, man_reset=True,
        man_reset_modes=[2], storage_reset=swap_stors, reset_dump_mode=active_reset_default_dict["reset_dump_mode"],
        dump_reset_iter_num=active_reset_default_dict["dump_reset_iter_num"], swap_stors=swap_stors, update_phases=True,
        detunings=[0] * len(swap_stors), floquet_cycles=np.arange(0, 300), swept_params=["floquet_cycle"],
        custom_prepulse=False, custom_postpulse=False, debug=False, swap_man_dark=False, map_to_qubit_ge=True,
        prepulse=True, postpulse=True, palindrome_scramble=floquet_default_dict["palindrome_scramble"],
        scramble_sync_cycles=floquet_default_dict["scramble_sync_cycles"])


two_job = two_photon_job(0)
d1 = walk_data[(2, 0)]
d2 = pool_by_readout([two_job])[0]
assert np.array_equal(d1["floquet_cycle"], d2["floquet_cycle"]), "one- and two-photon walks need the same cycle grid"
t_two = d1["floquet_cycle"] * cycle_us
y1, y2 = np.asarray(d1["avgi"], float), np.asarray(d2["avgi"], float)
floor = -105.0   # M2 readout with the photon gone, from the vacuum level of the traces
p_meas = np.clip((y1 - floor) / (np.mean(y1[:3]) - floor), 0, 1)
cands = {"P(1) = 2p(1-p)": 2 * p_meas * (1 - p_meas), "P(n>=1) = 1-(1-p)^2": 1 - (1 - p_meas) ** 2, "<n>/2 = p": p_meas}
best = {}
for label, P in cands.items():
    A = np.vstack([P, np.ones_like(P)]).T
    coef, *_ = np.linalg.lstsq(A, y2, rcond=None)
    best[label] = (A @ coef, np.sqrt(np.mean((y2 - A @ coef) ** 2)) / np.ptp(y2))
    print(f"{label:22s}: rms residual {best[label][1]:.3f} of the range, a = {coef[0]:.0f}, b = {coef[1]:.0f}")
fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
ax[0].plot(t_two, y1, ".-", ms=3, lw=0.5, label="one photon, M2")
ax[0].plot(t_two, y2, ".-", ms=3, lw=0.5, label="two photons, M2")
ax[0].legend()
ax[1].plot(t_two, y2, ".", ms=3, label="two photons")
for label, (fit_k, rms) in best.items():
    ax[1].plot(t_two, fit_k, "-", lw=1, label=label)
ax[1].legend(fontsize=8)
ax[1].set_xlabel("time (us)")
fig.tight_layout()

# %% [markdown]
# # 7. Save the calibrated versions (snapshots only, `update_main=False`)

# %%
# Optional config branch (a version log, not git):
# from experiments.branch_manager import BranchManager
# BranchManager(station).commit("m2_bringup_1126", note="M2 + S2, S3, S4, S6 floquet pulses and Stark phases, 0.25 mA")
station.update_all_station_snapshots()


# %% [markdown]
# # 8. M2 self-Kerr
#
# Bare Kerr from the cavity Ramsey versus displacement (the frequency of the ground-state Ramsey fringe against
# |alpha|^2), and the dressed Kerr from the two-photon walk (section 9). Both need the M2 displacement calibration:
# the cavity drive frequency (parity spectroscopy) and gain to alpha (parity versus displacement gain).

# %%
from experiments.single_qubit.parity_gain import ParityGainExperiment
from experiments.single_qubit.t2_cavity import CavityRamseyGainSweepExperiment
from fitting.fit_display_classes import Spectroscopy

manip = station.hardware_cfg.device.manipulate
m2_cfg_freq = float(manip.f_ge[1])

parity_spec_runner = CharacterizationRunner(
    station=station, ExptClass=meas.ParityFreqExperiment,
    default_expt_cfg=AttrDict(dict(step=0.6, reps=500, rounds=1, qubits=[0], normalize=False, single_shot=False,
                                   displace=(True, 0.1, 1000), const_pulse=(False, 1), f0g1_cavity=0, prepulse=False,
                                   pre_sweep_pulse=None, parity_fast=False, relax_delay=2500)),
    postprocessor=None, job_client=client)
parity_spec = parity_spec_runner.execute(man_mode_no=2, start=m2_cfg_freq - 30, stop=m2_cfg_freq + 30,
                                         go_kwargs=dict(analyze=False, display=False))
if not station.is_mock:
    spec = Spectroscopy(parity_spec.data, config=parity_spec.cfg)
    spec.analyze()
    m2_fit_freq = float(spec.data["fit_avgi"][2])
    print(f"M2 cavity drive frequency: config {m2_cfg_freq:.4f} MHz, parity spectroscopy {m2_fit_freq:.4f} MHz "
          f"(d = {(m2_fit_freq - m2_cfg_freq) * 1e3:+.0f} kHz)")

# %% gain to alpha for M2 (measure only)
gain_to_alpha_runner = CharacterizationRunner(
    station=station, ExptClass=ParityGainExperiment,
    default_expt_cfg=AttrDict(dict(start=0, step=100, expts=40, reps=250, rounds=1, qubit=0, qubits=[0], normalize=False,
                                   single_shot=False, prep_e=False, active_reset=False, man_reset=True, storage_reset=True,
                                   const_pulse=(False, 1), f0g1_cavity=0, prepulse=False, pre_sweep_pulse=None,
                                   relax_delay=2500, pulse_correction=True, parity_fast=False, scaling_amplitude=True)),
    postprocessor=None, job_client=client)
g2a_m2 = gain_to_alpha_runner.execute(man_mode_no=2, manipulate=2, displace=(True, float(manip.displace_sigma[1])),
                                      go_kwargs=dict(analyze=False, display=False), display_kwargs=dict(fit=False))
if not station.is_mock:
    g2a_m2.analyze(scale=True, plot=True)
    print("M2 gain_to_alpha: config", manip.gain_to_alpha[1], "measured", g2a_m2.data["gain_to_alpha"],
          "scale", g2a_m2.data["scale"])

# %% Cavity Ramsey versus gain: bare Kerr of M2 (measure only; the window is long because K is small)
KERR_GAINS = (400, 2000, 200)  # start, stop, step (DAC units)
m2_kerr_runner = CharacterizationRunner(
    station=station, ExptClass=CavityRamseyGainSweepExperiment,
    default_expt_cfg=AttrDict(dict(start=0.01, step=0.1, expts=150, ramsey_freq=0.5, reps=100, rounds=1, qubits=[0],
                                   checkEF=False, f0g1_cavity=0, init_gf=False, active_reset=True, man_reset=True,
                                   storage_reset=False, parity_meas=True, parity_fast=False, storage_ramsey=[False, 1, True],
                                   coupler_ramsey=False, echoes=[False, 0], prepulse=False, postpulse=False,
                                   gate_based=False, pre_sweep_pulse=[], post_sweep_pulse=[], relax_delay=200,
                                   do_g_and_e=False)),
    postprocessor=None, job_client=client)
m2_kerr = m2_kerr_runner.execute(
    man_mode_no=2, man_ramsey=[False, 1],
    user_defined_pulse=[True, float(manip.f_ge[1]), KERR_GAINS[0], float(manip.displace_sigma[1]), 0, 4],
    gain_to_alpha=float(manip.gain_to_alpha[1]), gain_start=KERR_GAINS[0], gain_step=KERR_GAINS[2],
    gain_expts=(KERR_GAINS[1] - KERR_GAINS[0]) // KERR_GAINS[2] + 1, reset_dump_mode=2, man_reset_modes=[2],
    go_kwargs=dict(analyze=False, display=False), show=False, log=True)
m2_kerr.data = m2_kerr.analyze(track_peaks=True)
m2_kerr.display(save_fig=False)
if not station.is_mock:
    print(f"M2 bare self-Kerr: {m2_kerr.data['Kerr'] * 1e3:.2f} +/- {float(m2_kerr.data.get('Kerr_err', float('nan'))) * 1e3:.2f} kHz "
          f"(config {manip.kerr[1] * 1e3:.2f} kHz)")


# %% [markdown]
# # 9. Dressed Kerr from the two-photon walk (model fit)
#
# Hub M2 plus the walk storages, up to two photons, H = 2 pi [ sum_k g_k (a0^+ a_k + h.c.) + (U / 2) a0^+ a0^+ a0 a0 ],
# photon loss with a hub rate and a storage rate (Lindblad). The one-photon walk fixes the couplings g_k (free
# scales of the calibrated 19.2 kHz) and the hub loss; then U is fitted to the two-photon M2 trace. The map readout
# is modelled as I = sum_n r_n P(n photons in the hub) with r_0 and r_1 from the one-photon fit and r_2 free.
# U is the energy of the two-photon state of the hub: it is the quantity that the cavity Ramsey versus |alpha|^2
# calls the self-Kerr K (negative here), so the two numbers can be compared (bare K against dressed U).

# %%
import itertools

N_MODES = 1 + len(swap_stors)  # hub + storages


def make_space(n_max):
    states = [s for total in range(n_max + 1) for s in itertools.product(range(n_max + 1), repeat=N_MODES) if sum(s) == total]
    return states, {s: i for i, s in enumerate(states)}


def ladder(states, index, mode):
    A = np.zeros((len(states), len(states)))
    for s, i in index.items():
        if s[mode] > 0:
            t = list(s)
            t[mode] -= 1
            A[index[tuple(t)], i] = np.sqrt(s[mode])
    return A


class WalkModel:
    """Lindblad model of the hub and its storages for up to n_max photons."""

    def __init__(self, n_max):
        self.n_max = n_max
        self.states, self.index = make_space(n_max)
        self.a = [ladder(self.states, self.index, m) for m in range(N_MODES)]
        self.hub_n = np.array([s[0] for s in self.states])

    def evolve(self, t_us, g_MHz, U_MHz, gamma_hub, gamma_stor, start):
        d = len(self.states)
        H = np.zeros((d, d))
        for k, g in enumerate(g_MHz, start=1):
            H += g * (self.a[0].T @ self.a[k] + self.a[k].T @ self.a[0])
        H += 0.5 * U_MHz * (self.a[0].T @ self.a[0].T @ self.a[0] @ self.a[0])
        H = 2 * np.pi * H  # rad / us
        Ls = [np.sqrt(gamma_hub) * self.a[0]] + [np.sqrt(gamma_stor) * self.a[k] for k in range(1, N_MODES)]
        I = np.eye(d)
        Lsup = -1j * (np.kron(I, H) - np.kron(H.T, I))
        for L in Ls:
            LdL = L.T @ L
            Lsup = Lsup + np.kron(L, L) - 0.5 * np.kron(I, LdL) - 0.5 * np.kron(LdL.T, I)
        w, V = np.linalg.eig(Lsup)
        rho0 = np.zeros(d * d, dtype=complex)
        rho0[self.index[start] * (d + 1)] = 1.0
        c = np.linalg.solve(V, rho0)
        diag = V[np.arange(d) * (d + 1), :]
        pops = (diag @ (np.exp(np.outer(w, t_us)) * c[:, None])).real  # (d, nt)
        return np.array([pops[self.hub_n == n].sum(axis=0) for n in range(self.n_max + 1)])  # P(n photons in hub)


model1, model2 = WalkModel(1), WalkModel(2)
start1 = tuple([1] + [0] * (N_MODES - 1))
start2 = tuple([2] + [0] * (N_MODES - 1))
t_walk = walk_data[(2, 0)]["floquet_cycle"] * cycle_us
y_one = np.asarray(walk_data[(2, 0)]["avgi"], float)
g_cal = np.asarray(timing.couplings_MHz, float)


def one_photon_residual(p, return_fit=False):
    scales, gamma_hub = p[: len(g_cal)], p[len(g_cal)]
    P = model1.evolve(t_walk, g_cal * scales, 0.0, gamma_hub, 1 / 900.0, start1)[1]
    A = np.vstack([P, np.ones_like(P)]).T
    coef, *_ = np.linalg.lstsq(A, y_one, rcond=None)
    fit = A @ coef
    return (fit, coef) if return_fit else (y_one - fit) / np.ptp(y_one)


best1 = None
for s0 in (0.8, 1.0, 1.2):
    r = least_squares(one_photon_residual, x0=[s0] * len(g_cal) + [0.01], bounds=([0.2] * len(g_cal) + [0.0], [3.0] * len(g_cal) + [0.2]))
    if best1 is None or r.cost < best1.cost:
        best1 = r
fit1, coef1 = one_photon_residual(best1.x, True)
scales_fit, gamma_hub_fit = best1.x[: len(g_cal)], best1.x[len(g_cal)]
print("one-photon walk: coupling scales", dict(zip(swap_stors, np.round(scales_fit, 2))), f"; hub T1 {1 / gamma_hub_fit:.0f} us;",
      f"rms {np.sqrt(np.mean(one_photon_residual(best1.x) ** 2)):.3f} of the range")
b0, a1 = coef1[1], coef1[0]  # I(vacuum) and I(one photon) - I(vacuum)

# %%
d2 = pool_by_readout([two_job])[0] if "two_job" in globals() else None
assert d2 is not None and np.array_equal(d2["floquet_cycle"], walk_data[(2, 0)]["floquet_cycle"])
y_two = np.asarray(d2["avgi"], float)


def two_photon_residual(p, return_fit=False):
    U_MHz, r2, sc = p
    P = model2.evolve(t_walk, g_cal * scales_fit * sc, U_MHz, gamma_hub_fit, 1 / 900.0, start2)
    fit = b0 + a1 * P[1] + (r2 - b0) * P[2]
    return fit if return_fit else (y_two - fit) / np.ptp(y_two)


results = {}
for U0 in (-0.02, -0.005, 0.0, 0.005, 0.02):
    r = least_squares(two_photon_residual, x0=[U0, float(np.mean(y_two[:2])), 1.0], bounds=([-0.2, -300, 0.8], [0.2, 300, 1.2]))
    results[U0] = r
best2 = min(results.values(), key=lambda r: r.cost)
J = best2.jac
cov = np.linalg.pinv(J.T @ J) * (2 * best2.cost / max(len(y_two) - 3, 1))
U_fit, U_err = best2.x[0] * 1e3, np.sqrt(abs(cov[0, 0])) * 1e3
rms_free = np.sqrt(np.mean(two_photon_residual(best2.x) ** 2))
rms_noU = np.sqrt(np.mean(two_photon_residual([0.0, best2.x[1], best2.x[2]]) ** 2))
print(f"dressed Kerr U (two-photon walk) = {U_fit:+.1f} +/- {U_err:.1f} kHz; rms {rms_free:.3f} of the range "
      f"(U = 0 with the same r2 and scale: rms {rms_noU:.3f}); r2 = {best2.x[1]:.0f}, coupling scale x {best2.x[2]:.3f}")
try:
    print(f"bare Kerr from the cavity Ramsey: {m2_kerr.data['Kerr'] * 1e3:+.2f} kHz; config {station.hardware_cfg.device.manipulate.kerr[1] * 1e3:+.2f} kHz")
except NameError:
    print("bare Kerr: run section 8 first; config value", station.hardware_cfg.device.manipulate.kerr[1] * 1e3, "kHz")
fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
ax[0].plot(t_walk, y_one, ".", ms=3, label="one photon, M2")
ax[0].plot(t_walk, fit1, "-", lw=1, label="model")
ax[0].legend()
ax[1].plot(t_walk, y_two, ".", ms=3, label="two photons, M2")
ax[1].plot(t_walk, two_photon_residual(best2.x, True), "-", lw=1, label=f"model, U = {U_fit:+.1f} kHz")
ax[1].plot(t_walk, two_photon_residual([0.0, best2.x[1], best2.x[2]], True), "--", lw=1, label="model, U = 0")
ax[1].legend()
ax[1].set_xlabel("time (us)")
fig.tight_layout()
