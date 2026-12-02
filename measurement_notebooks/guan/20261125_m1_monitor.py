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
# # M1 coherence monitor (guan + Claude, 2026-11-25)
#
# Question: does M1 T1 / T2* fluctuate in real time, or do the methods disagree? On 11-25 at
# 0.25 mA the same session gave M1 T1 = 61 us (`CavityModeT1Experiment`, map readout; twice, 2 h
# apart) and 115 us (jonginn's `T1CavityExperiment`, JOB-20261125-00188), while the M1-S4
# quantum walk is consistent with about 100 us or more (`20261125_m1_drift.py`, cell 14).
#
# One cycle (about 6 min, jobs interleave with other users):
# qubit ge T1 (control), M1 T1 with `T1CavityExperiment` (jonginn's prep), M1 T1 with
# `CavityModeT1Experiment` map and parity readout, M1 Ramsey (`CavityModeRamseyExperiment`).
# Results go to a CSV; the raw data are in the job HDF5 files. Stop early: create the file
# `.cache/stop_m1monitor`. Kernel `guan-m1monitor`. Configs are pinned (jonginn's set of
# JOB-20261125-00188), so a change in a number is not a change of config.

# %% Cell 1: station, pinned configs
import csv
import time
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

import experiments as meas
from slab import AttrDict
from experiments import CharacterizationRunner, MultimodeStation
from job_server import JobClient

PINNED = {
    "hardware_config": "CFG-HW-20261125-00025",
    "multiphoton_config": "CFG-MP-20260121-00001",
    "man1_storage_swap": "CFG-M1-20261125-00054",
    "floquet_storage_swap": "CFG-FL-20261124-00035",
}
client = JobClient()
client.print_queue()
station = MultimodeStation(
    user="guan", experiment_name="261125_m1_monitor", project="M1Drift", log_measurements=False,
    hardware_config=PINNED["hardware_config"], multiphoton_config=PINNED["multiphoton_config"],
    storage_man_file=PINNED["man1_storage_swap"], floquet_file=PINNED["floquet_storage_swap"],
)
print("coupler (A):", station.hardware_cfg.hw.yoko_coupler.current)
OUT = Path("C:/experiments/261125_m1_monitor")
OUT.mkdir(parents=True, exist_ok=True)
CSV = OUT / "monitor.csv"
STOP = Path("C:/python/multimode_expts/.cache/stop_m1monitor")

# %% Cell 2: runners
singleshot_defaults = AttrDict(dict(
    reps=5000, relax_delay=2000, check_f=False, active_reset=False, man_reset=False,
    storage_reset=False, qubit=0, pulse_manipulate=False, cavity_freq=4984.373226159381,
    cavity_gain=400, cavity_length=2, prepulse=False, pre_sweep_pulse=None, gate_based=True,
    qubits=[0],
))


def singleshot_postproc(station, expt):
    expt.analyze(station=station, subdir=station.autocalib_path)
    station.hardware_cfg.device.readout.update(expt.readout_cfg)


def qubit_t1_defaults(small):
    return AttrDict(dict(start=0, step=20, expts=10 if small else 100, reps=5 if small else 100, rounds=1,
                         qubit=0, qubit_ef=False, normalize=False, relax_delay=2500))


def t1cavity_defaults(small):
    return AttrDict(dict(start=0, step=16, expts=10 if small else 60, reps=5 if small else 250, rounds=1,
                         man_mode_no=1, f0g1_param=None, cavity_prepulse=[False, 300, 1.5], f0g1_prep=True,
                         resolved_pi=False, qubit=0, normalize=False))


def t1cavity_preproc(station, default_expt_cfg, **kwargs):
    expt_cfg = deepcopy(default_expt_cfg)
    expt_cfg.update(kwargs)
    pulse = station.hardware_cfg.device.multiphoton.pi["fn-gn+1"]
    expt_cfg.f0g1_param = [pulse.frequency[0], pulse.gain[0], pulse.length[0], pulse.sigma[0]]
    expt_cfg.cavity = expt_cfg.man_mode_no
    return expt_cfg


def modet1_defaults(small, readout):
    return AttrDict(dict(start=0, step=8, expts=10 if small else 60, reps=5 if small else 300, rounds=1,
                         qubits=[0], mode="manipulate", man_mode_idx=1, fock=1, readout=readout,
                         active_reset=False, relax_delay=2500))


def ramsey_defaults(small):
    return AttrDict(dict(start=0, step=1, expts=10 if small else 120, reps=5 if small else 200, rounds=1,
                         mode="manipulate", man_mode_no=1, man_mode_idx=1, qubits=[0], ramsey_freq=0.2,
                         parity_meas=True, use_auto_prep=True, prepulse=False, active_reset=False,
                         relax_delay=2500))


def make_runners(small=False):
    R = {}
    R["ss"] = CharacterizationRunner(station=station, ExptClass=meas.HistogramExperiment,
                                     default_expt_cfg=singleshot_defaults,
                                     postprocessor=singleshot_postproc, job_client=client)
    R["qubit_t1"] = CharacterizationRunner(station=station, ExptClass=meas.single_qubit.t1.T1Experiment,
                                           default_expt_cfg=qubit_t1_defaults(small), postprocessor=None,
                                           job_client=client)
    R["t1cavity"] = CharacterizationRunner(station=station, ExptClass=meas.single_qubit.t1_cavity.T1CavityExperiment,
                                           default_expt_cfg=t1cavity_defaults(small), preprocessor=t1cavity_preproc,
                                           postprocessor=None, job_client=client)
    for ro in ("map", "parity"):
        R[f"t1_{ro}"] = CharacterizationRunner(
            station=station, ExptClass=meas.single_qubit.t1_cavity_mode.CavityModeT1Experiment,
            default_expt_cfg=modet1_defaults(small, ro), postprocessor=None, job_client=client)
    R["ramsey"] = CharacterizationRunner(
        station=station, ExptClass=meas.single_qubit.t2_cavity_mode.CavityModeRamseyExperiment,
        default_expt_cfg=ramsey_defaults(small), postprocessor=None, job_client=client)
    return R


def job_id_of(expt):
    for attr in ("job_id", "last_job_id"):
        if getattr(expt, attr, None):
            return getattr(expt, attr)
    return ""


def record(kind, runner, **kw):
    """Run one job, analyze it, append one CSV row; never raises."""
    row = dict(time=datetime.now().isoformat(timespec="seconds"), kind=kind, job="", value="", err="", extra="", status="ok")
    try:
        expt = runner.execute(go_kwargs=dict(analyze=False, display=False), show=False, log=False, **kw)
        row["job"] = str(getattr(getattr(runner, "last_job_result", None), "job_id", "") or "")
        expt.analyze()
        d = expt.data
        if kind == "qubit_t1":
            row["value"], row["err"] = float(d["fit_avgi"][3]), float(np.sqrt(abs(d["fit_err_avgi"][3][3])))
        elif kind in ("t1cavity",) or kind.startswith("t1_"):
            row["value"], row["err"] = float(d["T1"]), float(d["T1_err"])
        elif kind == "ramsey":
            fit = np.asarray(d["fit_avgi"], float)
            err = d.get("fit_err_avgi")
            row["value"] = float(fit[3])
            row["err"] = float(np.sqrt(abs(np.asarray(err)[3][3]))) if err is not None and np.ndim(err) == 2 else ""
            row["extra"] = f"freq_MHz={fit[1]:.5f}; f_adjust={np.round(np.ravel(d.get('f_adjust_ramsey_avgi', [])), 5).tolist()}"
    except Exception as exc:  # keep the loop alive, write the error
        row["status"] = f"error: {type(exc).__name__}: {str(exc)[:120]}"
    new = not CSV.exists()
    with CSV.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)
    print(row["time"], kind, row["value"], "+/-", row["err"], row["status"], flush=True)
    return row


def one_cycle(R, small=False):
    record("qubit_t1", R["qubit_t1"])
    record("t1cavity", R["t1cavity"])
    record("t1_map", R["t1_map"])
    record("t1_parity", R["t1_parity"])
    record("ramsey", R["ramsey"])


# %% Cell 3: mock test, one tiny cycle (on mock nothing is analyzed, so values can be errors; the point is
# that every job compiles). Then switch to real.
station.use_mock_instruments()
CSV_REAL = CSV
CSV = OUT / "mock_test.csv"
R = make_runners(small=True)
one_cycle(R, small=True)
CSV = CSV_REAL
station.use_real_instruments()

# %% Cell 4: the monitor loop (real device). Single shot first and then every 60 minutes.
RUN_HOURS = 2.0
R = make_runners()
t_end = datetime.now() + timedelta(hours=RUN_HOURS)
next_ss = datetime.now()
cycle = 0
while datetime.now() < t_end and not STOP.exists():
    if datetime.now() >= next_ss:
        R["ss"].execute(go_kwargs=dict(analyze=False, display=False), show=False, log=False)
        print(datetime.now().isoformat(timespec="seconds"), "single shot; readout phase",
              station.hardware_cfg.device.readout.phase, flush=True)
        next_ss = datetime.now() + timedelta(minutes=60)
    one_cycle(R)
    cycle += 1
print("monitor finished after", cycle, "cycles; stop file present:", STOP.exists(), flush=True)


# %% Cell 5: LIGHT monitor loop (replaces Cell 4 from 11-25 ~16:00, to stay out of the way of other users)
# Why: the first loop (Cell 4, 14:53-15:50, 11 cycles of 5 jobs) showed that M1 T1 switches between about
# 115 and 65 us within minutes, all methods together, and that Ramsey T2 follows T1. So now: one M1 T1
# (CavityModeT1, map readout) with 16 points of 25 us and 150 reps, a pause between cycles, the qubit T1
# control only every 4th cycle with few points, a single shot once per hour. No separate Ramsey.
import time as _time


def light_t1_runner():
    return CharacterizationRunner(
        station=station, ExptClass=meas.single_qubit.t1_cavity_mode.CavityModeT1Experiment,
        default_expt_cfg=AttrDict(dict(start=0, step=25, expts=16, reps=150, rounds=1, qubits=[0],
                                       mode="manipulate", man_mode_idx=1, fock=1, readout="map",
                                       active_reset=False, relax_delay=2500)),
        postprocessor=None, job_client=client)


def light_qubit_runner():
    return CharacterizationRunner(
        station=station, ExptClass=meas.single_qubit.t1.T1Experiment,
        default_expt_cfg=AttrDict(dict(start=0, step=40, expts=12, reps=60, rounds=1, qubit=0,
                                       qubit_ef=False, normalize=False, relax_delay=2500)),
        postprocessor=None, job_client=client)


# --- M1-coupler swap line tracker (found 11-25 15:55: 662.94 +/- 0.06 MHz, HWHM 1.2 MHz at flux gain 300) ---
from scipy.optimize import curve_fit


def _lor(x, y0, a, x0, w):
    return y0 - a / (1 + ((x - x0) / w) ** 2)


def _mode_params(ds_storage, config, mode_name):
    freq, gain = ds_storage.get_freq(mode_name), ds_storage.get_gain(mode_name)
    prep = [["qubit", "ge", "pi", 0], ["qubit", "ef", "pi", 0], ["man", "M1", "pi", 0]]
    from experiments.MM_base import MM_base
    base = MM_base(config, soccfg=station.soccfg)
    return freq, gain, "low", base.get_prepulse_creator(prep).pulse.tolist(),         base.get_prepulse_creator(prep[-1:-3:-1]).pulse.tolist()


def _coupler_preproc(station, default_expt_cfg, **kwargs):
    cfg = deepcopy(default_expt_cfg)
    cfg.update(kwargs)
    freq, gain, ch, pre, post = _mode_params(station.ds_storage, station.hardware_cfg, cfg.mode_name)
    cfg.start = cfg.get("center", freq) - cfg.bw / 2
    cfg.step = cfg.bw / cfg.expts
    cfg.flux_drive = [ch, 1, cfg.flux_drive_gain if cfg.get("flux_drive_gain") is not None else gain, cfg.flux_drive_duration]
    cfg.pre_sweep_pulse, cfg.post_sweep_pulse = pre, post
    return cfg


def coupler_runner():
    return CharacterizationRunner(
        station=station, ExptClass=meas.FluxSpectroscopyF0g1Experiment,
        default_expt_cfg=AttrDict(dict(mode_name="M1-C", bw=20, expts=80, step=None, reps=60, qubit=[0],
                                       flux_drive_ch=None, flux_drive_gain=300, flux_drive_duration=5,
                                       prepulse=True, postpulse=True, active_reset=False, relax_delay=2500)),
        preprocessor=_coupler_preproc, postprocessor=None, job_client=client)


COUPLER_CENTER = [662.9]  # follows the fitted centre


def record_coupler(runner):
    row = dict(time=datetime.now().isoformat(timespec="seconds"), kind="coupler_line", job="", value="", err="",
               extra="", status="ok")
    try:
        expt = runner.execute(center=COUPLER_CENTER[0], go_kwargs=dict(analyze=False, display=False), show=False, log=False)
        row["job"] = str(getattr(getattr(runner, "last_job_result", None), "job_id", "") or "")
        x, y = np.asarray(expt.data["xpts"], float), np.asarray(expt.data["avgi"], float)
        k = int(np.argmin(y))
        p, c = curve_fit(_lor, x, y, p0=[np.median(y), np.median(y) - y.min(), x[k], 1.2], maxfev=20000)
        row["value"], row["err"] = float(p[2]), float(np.sqrt(abs(c[2, 2])))
        row["extra"] = f"hwhm_MHz={abs(p[3]):.3f}; depth={p[1]:.1f}; baseline={p[0]:.1f}"
        if x[0] + 3 < p[2] < x[-1] - 3 and abs(p[3]) < 6:
            COUPLER_CENTER[0] = float(p[2])
    except Exception as exc:
        row["status"] = f"error: {type(exc).__name__}: {str(exc)[:120]}"
    with CSV.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if handle.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
    print(row["time"], "coupler_line", row["value"], "+/-", row["err"], row["extra"], row["status"], flush=True)


LIGHT_PAUSE_S = 0  # was 120 s while jonginn was calibrating; 0 from 16:15 when he paused (dense time axis)
LIGHT_HOURS = 3.0
CSV = OUT / "monitor_dense.csv"
STOP.unlink(missing_ok=True)
RL = dict(ss=CharacterizationRunner(station=station, ExptClass=meas.HistogramExperiment,
                                    default_expt_cfg=singleshot_defaults, postprocessor=singleshot_postproc,
                                    job_client=client), t1=light_t1_runner(), qubit=light_qubit_runner(),
          coupler=coupler_runner())
t_end = datetime.now() + timedelta(hours=LIGHT_HOURS)
next_ss = datetime.now() + timedelta(minutes=60)
cycle = 0
while datetime.now() < t_end and not STOP.exists():
    if datetime.now() >= next_ss:
        RL["ss"].execute(go_kwargs=dict(analyze=False, display=False), show=False, log=False)
        print(datetime.now().isoformat(timespec="seconds"), "single shot; readout phase",
              station.hardware_cfg.device.readout.phase, flush=True)
        next_ss = datetime.now() + timedelta(minutes=60)
    record("t1_map", RL["t1"])
    record_coupler(RL["coupler"])
    if cycle % 8 == 0:
        record("qubit_t1", RL["qubit"])
    cycle += 1
    for _ in range(LIGHT_PAUSE_S // 5):
        if STOP.exists():
            break
        _time.sleep(5)
print("light monitor finished after", cycle, "cycles; stop file present:", STOP.exists(), flush=True)


# %% Cell 6: OVERNIGHT monitor (11-25 ~23:15 to 05:30): both coupler lines, M1 f0g1 line, qubit f_ge Ramsey, M1 Ramsey, M1 T1
# Aim: tell whether the M1 T1 switching (TLS-like) goes with the coupler, M1 or qubit frequency.
#   f_swap = f_M1 - f_C   (flux-sideband line, about 663 MHz, flux gain 300; this gain shifts it by an unknown
#                          small Stark amount, so only changes are meaningful)
#   f_C    = coupler g-e line driven through the manipulate line (about 4326 MHz, gain 1000, 2 us)
#   so f_M1 = f_C + f_swap (changes), to be cross-checked with the Ramsey frequency of M1;
#   f0g1 line = f_ge + f_ef - f_M1 (about 1992 MHz); the qubit f_ge Ramsey gives the qubit part.
from scipy.optimize import curve_fit as _cf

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


def log_row(kind, job, value, err, extra, status="ok"):
    row = dict(time=datetime.now().isoformat(timespec="seconds"), kind=kind, job=job, value=value, err=err,
               extra=extra, status=status)
    with CSV.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if handle.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
    print(row["time"], kind, value, "+/-", err, extra, status, flush=True)
    return status


def run_line(kind, runner, cur, **kw):
    """One line scan; returns (new centre, status). The centre is kept if the fit fails or sits at the edge."""
    try:
        expt = runner.execute(go_kwargs=dict(analyze=False, display=False), show=False, log=False, **kw)
        job = str(getattr(getattr(runner, "last_job_result", None), "job_id", "") or "")
        x, y = np.asarray(expt.data["xpts"], float), np.asarray(expt.data["avgi"], float)
        c0, e0, w, a = fit_line(x, y)
        log_row(kind, job, c0, e0, f"hwhm_MHz={w:.3f}; amp={a:.1f}; window={x[0]:.2f}-{x[-1]:.2f}")
        inside = x[0] + 0.25 * (x[-1] - x[0]) < c0 < x[-1] - 0.25 * (x[-1] - x[0])
        return (c0 if inside else cur), "ok"
    except Exception as exc:
        log_row(kind, "", "", "", "", f"error: {type(exc).__name__}: {str(exc)[:100]}")
        return cur, "error"


def cdirect_runner():
    from experiments.single_qubit.pulse_probe_coupler_spectroscopy import PulseProbeCouplerSpectroscopyExperiment
    return CharacterizationRunner(
        station=station, ExptClass=PulseProbeCouplerSpectroscopyExperiment,
        default_expt_cfg=AttrDict(dict(expts=80, reps=60, rounds=1, length=2, gain=1000, qubits=[0], man_mode_no=1,
                                       prepulse=False, coupler_f=False, active_reset=False, relax_delay=2500,
                                       start=4322, step=0.1)),
        postprocessor=None, job_client=client)


def f0g1_runner():
    return CharacterizationRunner(
        station=station, ExptClass=meas.PulseProbeF0g1SpectroscopyExperiment,
        default_expt_cfg=AttrDict(dict(start=None, step=0.05, expts=120, reps=60, rounds=1, length=1, gain=3000,
                                       pulse_type="gaussian", qubit_f=True, qubits=[0], prepulse=False,
                                       relax_delay=200, man_mode_no=1)),
        postprocessor=None, job_client=client)


def qramsey_runner():
    return CharacterizationRunner(station=station, ExptClass=meas.RamseyExperiment,
                                  default_expt_cfg=geramsey_defaults, preprocessor=geramsey_preproc,
                                  postprocessor=None, job_client=client)


def m1ramsey_runner():
    return CharacterizationRunner(
        station=station, ExptClass=meas.single_qubit.t2_cavity_mode.CavityModeRamseyExperiment,
        default_expt_cfg=AttrDict(dict(start=0, step=1, expts=60, reps=100, rounds=1, mode="manipulate",
                                       man_mode_no=1, man_mode_idx=1, qubits=[0], ramsey_freq=0.3,
                                       parity_meas=True, use_auto_prep=True, prepulse=False, active_reset=False,
                                       relax_delay=2500)),
        postprocessor=None, job_client=client)


def record_ramsey(kind, runner, **kw):
    try:
        expt = runner.execute(go_kwargs=dict(analyze=False, display=False), show=False, log=False, **kw)
        job = str(getattr(getattr(runner, "last_job_result", None), "job_id", "") or "")
        expt.analyze()
        fit = np.asarray(expt.data["fit_avgi"], float)
        err = expt.data.get("fit_err_avgi")
        ferr = float(np.sqrt(abs(np.asarray(err)[1][1]))) if err is not None and np.ndim(err) == 2 else ""
        log_row(kind, job, float(fit[1]), ferr, f"T2_us={fit[3]:.1f}; virtual_MHz={expt.cfg.expt.get('ramsey_freq', '')}; "
                f"f_adjust={np.round(np.ravel(expt.data.get('f_adjust_ramsey_avgi', [])), 5).tolist()}")
        return "ok"
    except Exception as exc:
        log_row(kind, "", "", "", "", f"error: {type(exc).__name__}: {str(exc)[:100]}")
        return "error"


def overnight(stop_hour=5, stop_minute=30, small=False):
    global CSV
    CSV = OUT / ("monitor_overnight_mock.csv" if small else "monitor_overnight.csv")
    STOP.unlink(missing_ok=True)
    R = dict(ss=CharacterizationRunner(station=station, ExptClass=meas.HistogramExperiment,
                                       default_expt_cfg=singleshot_defaults, postprocessor=singleshot_postproc,
                                       job_client=client),
             t1=light_t1_runner(),
             qubit_t1=CharacterizationRunner(
                 station=station, ExptClass=meas.single_qubit.t1.T1Experiment,
                 default_expt_cfg=AttrDict(dict(start=0, step=20, expts=100, reps=100, rounds=1, qubit=0,
                                                qubit_ef=False, normalize=False, relax_delay=2500)),
                 postprocessor=None, job_client=client),
             side=coupler_runner(), cdir=cdirect_runner(), f0g1=f0g1_runner(), qram=qramsey_runner(),
             m1ram=m1ramsey_runner())
    now = datetime.now()
    t_end = now.replace(hour=stop_hour, minute=stop_minute, second=0, microsecond=0)
    if t_end <= now:
        t_end += timedelta(days=1)
    if small:
        t_end = now + timedelta(seconds=1)  # one cycle only
    centers = dict(side=662.95, cdir=4326.1, f0g1=1991.9)
    halves = dict(side=10.0, cdir=4.0, f0g1=3.0)
    next_ss, cycle, bad_cycles = now, 0, 0
    while (datetime.now() < t_end or (small and cycle == 0)) and not STOP.exists():
        statuses = []
        if datetime.now() >= next_ss and not small:
            try:
                R["ss"].execute(go_kwargs=dict(analyze=False, display=False), show=False, log=False)
                log_row("single_shot", "", float(np.ravel(station.hardware_cfg.device.readout.phase)[0]), "", "readout phase")
            except Exception as exc:
                log_row("single_shot", "", "", "", "", f"error: {type(exc).__name__}: {str(exc)[:100]}")
            next_ss = datetime.now() + timedelta(minutes=60)
        statuses.append(record("t1_map", R["t1"])["status"])
        centers["side"], st = run_line("coupler_sideband", R["side"], centers["side"], center=centers["side"])
        statuses.append(st)
        centers["cdir"], st = run_line("coupler_direct", R["cdir"], centers["cdir"],
                                       start=centers["cdir"] - halves["cdir"])
        statuses.append(st)
        centers["f0g1"], st = run_line("f0g1_line", R["f0g1"], centers["f0g1"], man_mode_no=1,
                                       start=centers["f0g1"] - halves["f0g1"], active_reset=False, relax_delay=800)
        statuses.append(st)
        statuses.append(record_ramsey("qubit_ramsey", R["qram"], ramsey_freq=0.1, step=3, expts=60, reps=100,
                                      active_reset=False, relax_delay=2500, if_ef=False))
        statuses.append(record_ramsey("m1_ramsey", R["m1ram"]))
        if cycle % 6 == 0:
            record("qubit_t1", R["qubit_t1"])
        cycle += 1
        bad_cycles = bad_cycles + 1 if sum(s != "ok" for s in statuses) >= 4 else 0
        if small:
            break
        if bad_cycles >= 3:
            print("many failures in a row; waiting 10 min", flush=True)
            _time.sleep(600)
        if bad_cycles >= 12:
            print("giving up: 12 bad cycles in a row", flush=True)
            break
    print("overnight monitor finished after", cycle, "cycles; stop file:", STOP.exists(), flush=True)


# %% Cell 7: mock test of one overnight cycle, then the real loop (until 05:30; stop with .cache/stop_m1monitor)
station.use_mock_instruments()
overnight(small=True)
station.use_real_instruments()

# %% Cell 8: launch the overnight loop on the real device
overnight()


# %% Cell 9: DAY monitor (Thanksgiving 2026-11-26, device free): M1, M2 and S4 together, then yoko steps.
# Phase A: 150 min at 0.250 mA. Phase B: steps of +-3 and +-6 uA around 0.250 mA (35 min each) with returns to
# 0.250 mA (20 min) in between, to see whether the M1 switching (frequency shift about 90 kHz with the T1 drop,
# per the overnight data) and its rates depend on the M1 and coupler frequencies (M1 moves about 0.04 MHz/uA,
# the coupler line 2.1 MHz/uA). No f0g1 pi-pulse re-tuning: the M1 line moves by less than 0.25 MHz over +-6 uA,
# much less than the bandwidth of the 0.5 us pulse. Every job carries `coupler_current`; the shared configs are
# not changed. Per cycle (about 2 min): M1 T1, M2 T1, M1 and M2 f0g1 lines; every 2nd: M1 Ramsey; every 3rd:
# S4 T1; every 4th: qubit ge Ramsey and both coupler lines. Single shot every 60 min.
from experiments.single_qubit.t1_cavity_mode import CavityModeT1Experiment

PHASE = dict(label="", I=0.250)


def log_row(kind, job, value, err, extra, status="ok"):  # replaces the one of Cell 6: adds phase and current
    row = dict(time=datetime.now().isoformat(timespec="seconds"), kind=kind, job=job, value=value, err=err,
               extra=f"phase={PHASE['label']}; I_mA={PHASE['I']}; {extra}", status=status)
    with CSV.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if handle.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
    print(row["time"], kind, value, "+/-", err, row["extra"][:90], status, flush=True)
    return status


def _t1_runner(mode, idx, step, expts, reps):
    cfg = dict(start=0, step=step, expts=expts, reps=reps, rounds=1, qubits=[0], mode=mode, fock=1, readout="map",
               active_reset=False, relax_delay=2500)
    cfg["man_mode_idx" if mode == "manipulate" else "storage_mode_idx"] = idx
    return CharacterizationRunner(station=station, ExptClass=CavityModeT1Experiment, default_expt_cfg=AttrDict(cfg),
                                  postprocessor=None, job_client=client)


def record_t1(kind, runner, **kw):
    try:
        expt = runner.execute(go_kwargs=dict(analyze=False, display=False), show=False, log=False, **kw)
        job = str(getattr(getattr(runner, "last_job_result", None), "job_id", "") or "")
        expt.analyze()
        return log_row(kind, job, float(expt.data["T1"]), float(expt.data["T1_err"]), "")
    except Exception as exc:
        return log_row(kind, "", "", "", "", f"error: {type(exc).__name__}: {str(exc)[:100]}")


def day_monitor(phases, small=False):
    global CSV, PHASE
    CSV = OUT / ("monitor_day_mock.csv" if small else "monitor_day.csv")
    STOP.unlink(missing_ok=True)
    R = dict(ss=CharacterizationRunner(station=station, ExptClass=meas.HistogramExperiment,
                                       default_expt_cfg=singleshot_defaults, postprocessor=singleshot_postproc,
                                       job_client=client),
             t1m1=_t1_runner("manipulate", 1, 25, 16, 150), t1m2=_t1_runner("manipulate", 2, 25, 16, 150),
             t1s4=_t1_runner("storage", 4, 160, 20, 150),
             lm1=f0g1_runner(), lm2=f0g1_runner(), ram=m1ramsey_runner(), qram=qramsey_runner(),
             side=coupler_runner(), cdir=cdirect_runner())
    centers = dict(m1=1991.8, m2=1820.4, side=662.95, cdir=4326.22)
    next_ss, cycle, bad = datetime.now(), 0, 0
    for ph in phases:
        PHASE = dict(label=ph["label"], I=ph["I"])
        dI = (ph["I"] - 0.250) * 1e3  # uA
        centers["side"], centers["cdir"] = 662.95 + 2.1 * dI, 4326.22 - 2.1 * dI
        kwI = dict(coupler_current=ph["I"] * 1e-3)
        t_end = datetime.now() + timedelta(minutes=ph["minutes"])
        print(f"=== phase {ph['label']} at {ph['I']} mA until {t_end:%H:%M}", flush=True)
        first = True
        while (datetime.now() < t_end or (small and first)) and not STOP.exists():
            first = False
            statuses = []
            if datetime.now() >= next_ss and not small:
                try:
                    R["ss"].execute(go_kwargs=dict(analyze=False, display=False), show=False, log=False, **kwI)
                    log_row("single_shot", "", float(np.ravel(station.hardware_cfg.device.readout.phase)[0]), "", "readout phase")
                except Exception as exc:
                    log_row("single_shot", "", "", "", "", f"error: {type(exc).__name__}: {str(exc)[:100]}")
                next_ss = datetime.now() + timedelta(minutes=60)
            statuses.append(record_t1("t1_m1", R["t1m1"], **kwI))
            statuses.append(record_t1("t1_m2", R["t1m2"], **kwI))
            centers["m1"], st = run_line("f0g1_m1", R["lm1"], centers["m1"], man_mode_no=1,
                                         start=centers["m1"] - 3, active_reset=False, relax_delay=800, **kwI)
            statuses.append(st)
            centers["m2"], st = run_line("f0g1_m2", R["lm2"], centers["m2"], man_mode_no=2,
                                         start=centers["m2"] - 3, active_reset=False, relax_delay=800, **kwI)
            statuses.append(st)
            if cycle % 2 == 0:
                statuses.append(record_ramsey("m1_ramsey", R["ram"], **kwI))
            if cycle % 3 == 0:
                statuses.append(record_t1("t1_s4", R["t1s4"], **kwI))
            if cycle % 4 == 0:
                statuses.append(record_ramsey("qubit_ramsey", R["qram"], ramsey_freq=0.1, step=3, expts=60, reps=100,
                                              active_reset=False, relax_delay=2500, if_ef=False, **kwI))
                centers["side"], st = run_line("coupler_sideband", R["side"], centers["side"],
                                               center=centers["side"], **kwI)
                statuses.append(st)
                centers["cdir"], st = run_line("coupler_direct", R["cdir"], centers["cdir"],
                                               start=centers["cdir"] - 4, **kwI)
                statuses.append(st)
            cycle += 1
            bad = bad + 1 if sum(s != "ok" for s in statuses) >= 4 else 0
            if small:
                break
            if bad >= 3:
                print("many failures in a row; waiting 10 min", flush=True)
                _time.sleep(600)
            if bad >= 12:
                print("giving up: 12 bad cycles in a row", flush=True)
                return
    print("day monitor finished after", cycle, "cycles; stop file:", STOP.exists(), flush=True)


DAY_PHASES = [
    dict(label="A_0.250", I=0.250, minutes=150),
    dict(label="B1_0.253", I=0.253, minutes=35), dict(label="B2_0.250", I=0.250, minutes=20),
    dict(label="B3_0.247", I=0.247, minutes=35), dict(label="B4_0.250", I=0.250, minutes=20),
    dict(label="B5_0.256", I=0.256, minutes=35), dict(label="B6_0.244", I=0.244, minutes=35),
    dict(label="B7_0.250", I=0.250, minutes=20),
]

# %% Cell 10: mock test of one cycle in each of two phases, then the day loop on the real device
station.use_mock_instruments()
try:
    day_monitor([dict(label="mockA", I=0.250, minutes=0), dict(label="mockB", I=0.253, minutes=0)], small=True)
finally:
    station.use_real_instruments()

# %% Cell 11: launch the day loop (stop with .cache/stop_m1monitor)
day_monitor(DAY_PHASES)


# %% Cell 12: M1 versus M2 coherence, alternating rounds (2026-11-26 evening). Per round: T1 and Ramsey T2* and
# Hahn-echo T2 for M1, then the same for M2, so that both modes are compared under the same conditions and the
# M1 state (its T1 switches) is known for every T2.
from experiments.single_qubit.t2_cavity_mode import CavityModeRamseyExperiment


def t2_runner(idx, echoes, step):
    cfg = dict(start=0, step=step, expts=80, reps=150, rounds=1, mode="manipulate", man_mode_no=idx,
               man_mode_idx=idx, qubits=[0], ramsey_freq=0.1, parity_meas=True, use_auto_prep=True,
               prepulse=False, active_reset=False, relax_delay=2500, echoes=echoes)
    return CharacterizationRunner(station=station, ExptClass=CavityModeRamseyExperiment,
                                  default_expt_cfg=AttrDict(cfg), postprocessor=None, job_client=client)


def record_t2(kind, runner, **kw):
    try:
        expt = runner.execute(go_kwargs=dict(analyze=False, display=False), show=False, log=False, **kw)
        job = str(getattr(getattr(runner, "last_job_result", None), "job_id", "") or "")
        expt.analyze()
        d = expt.data
        fit = np.asarray(d["fit_avgi"], float)
        err = d.get("fit_err_avgi")
        terr = float(np.sqrt(abs(np.asarray(err)[3][3]))) if err is not None and np.ndim(err) == 2 else ""
        return log_row(kind, job, float(fit[3]), terr,
                       f"freq_MHz={fit[1]:.4f}; envelope={d.get('fit_envelope', '')}; "
                       f"window_us={float(np.asarray(d['xpts'])[-1]):.0f}")
    except Exception as exc:
        return log_row(kind, "", "", "", "", f"error: {type(exc).__name__}: {str(exc)[:100]}")


def t2_compare(rounds=8, small=False):
    global CSV, PHASE
    CSV = OUT / ("monitor_m2t2_mock.csv" if small else "monitor_m2t2.csv")
    PHASE = dict(label="m2t2", I=0.250)
    R = dict(
        t1_m1=light_t1_runner(), t1_m2=_t1_runner("manipulate", 2, 25, 16, 150),
        r_m1=t2_runner(1, 0, 2), r_m2=t2_runner(2, 0, 2), e_m1=t2_runner(1, 1, 4), e_m2=t2_runner(2, 1, 4),
        ss=CharacterizationRunner(station=station, ExptClass=meas.HistogramExperiment,
                                  default_expt_cfg=singleshot_defaults, postprocessor=singleshot_postproc,
                                  job_client=client))
    if not small:
        R["ss"].execute(go_kwargs=dict(analyze=False, display=False), show=False, log=False)
        log_row("single_shot", "", float(np.ravel(station.hardware_cfg.device.readout.phase)[0]), "", "readout phase")
    for k in range(rounds):
        print(f"--- round {k + 1}/{rounds}", flush=True)
        record_t1("t1_m1", R["t1_m1"])
        record_t1("t1_m2", R["t1_m2"])
        record_t2("ramsey_m1", R["r_m1"])
        record_t2("ramsey_m2", R["r_m2"])
        record_t2("echo_m1", R["e_m1"])
        record_t2("echo_m2", R["e_m2"])
        if STOP.exists():
            break
    print("t2 compare finished", flush=True)


# %% Cell 13: mock test of one round
station.use_mock_instruments()
try:
    t2_compare(rounds=1, small=True)
finally:
    station.use_real_instruments()

# %% Cell 14: the real comparison, 8 rounds (about 35 min)
STOP.unlink(missing_ok=True)
t2_compare(rounds=8)
