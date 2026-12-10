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
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # M1 frequency jitter monitor (Claude for jonginn, 2026-12-02)
#
# Repeated M1 Ramsey runs (`CavityModeRamseyExperiment`, the qubit |+> swapped into M1 with f0g1,
# parity readout). Each run gives one fitted M1 frequency and one T2*. Built from guan's
# `measurement_notebooks/guan/20261125_m1_monitor.py` (cells 6 and 12), without his pinned configs:
# this notebook uses the current main configs, so calibrate the M1 f0g1 row first.
#
# What the two numbers mean:
# - **Spread of the run frequencies** (robust sd, minus the fit error): jitter slower than one run.
# - **T2***: jitter faster than one run averages inside the run and makes T2* short (often a
#   Gaussian envelope). For Gaussian frequency noise of rms s_f, T2*(dephasing) ~ 1 / (sqrt(2) pi s_f):
#   10 kHz -> about 23 us, 5 kHz -> 45 us, 1 kHz -> 225 us. The T1 limit is 2 T1.
#
# References (0.25 mA): M1 Ramsey frequency spread 15.6 kHz, T2* 18 us (11-26, guan); M2 0.4 kHz,
# T2* 135 us (same session). Floquet error amplification row scatter: 0.1-0.7 kHz before 11-23,
# 2-10 kHz on 12-02.
#
# Two ways to run. (a) In the kernel where you calibrated: paste the imports and the OUT / STOP lines
# of cell 1 (not the station line), then cells 2, 4 and 5; the jobs then use that kernel's `station`
# and `client` with your in-memory calibration. (b) Here: cell 1 (set CONFIGS if your calibration is
# saved as versions but is not the main config), cell 2, cell 3 (mock test), cell 4 (real loop),
# cell 5 (analysis). Stop the loop
# early by creating the file `STOP` in the output folder (cell 1 prints the path), or interrupt
# the kernel. Each run is one queued job; the raw data are in the job HDF5 files.

# %% Cell 1: station, output folder
import csv
import time
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import experiments as meas
from experiments import CharacterizationRunner, MultimodeStation
from job_server import JobClient
from slab import AttrDict

EXPERIMENT_NAME = "261202_m1_jitter"
# None: the main configs. Or paste the versions of your calibration, for example
# CONFIGS = {"hardware_config": "CFG-HW-20261202-00014", "multiphoton_config": "CFG-MP-20260121-00001",
#            "man1_storage_swap": "CFG-M1-20261202-00001", "floquet_storage_swap": "CFG-FL-20261202-00001"}
CONFIGS = {'hardware_config': 'CFG-HW-20261205-00008',
 'multiphoton_config': 'CFG-MP-20260121-00001',
 'man1_storage_swap': 'CFG-M1-20261205-00001',
 'floquet_storage_swap': 'CFG-FL-20261202-00055'}

STATION_KEYS = dict(hardware_config="hardware_config", multiphoton_config="multiphoton_config",
                    man1_storage_swap="storage_man_file", floquet_storage_swap="floquet_file")
client = JobClient()
station = MultimodeStation(user="jonginn", experiment_name=EXPERIMENT_NAME, project="M1Jitter",
                           log_measurements=False,   # no vault entry per run
                           **{STATION_KEYS[k]: v for k, v in (CONFIGS or {}).items()})
print("coupler yoko current (A):", station.hardware_cfg.hw.yoko_coupler.current)
OUT = Path("C:/experiments") / EXPERIMENT_NAME
OUT.mkdir(parents=True, exist_ok=True)
STOP = OUT / "STOP"
print("output:", OUT, "| stop file:", STOP)

# %% Cell 2: settings and runner
# ramsey_freq: the virtual detuning. Keep it well below the Nyquist limit 1/(2 step): with 0.2 MHz
# and step 1-1.5 us a jump of +-0.1 MHz still fits. Window = step * expts; aim at about 3 T2*.
BASE = dict(rounds=1, mode="manipulate", qubits=[0], ramsey_freq=0.2, parity_meas=True,
            use_auto_prep=True, prepulse=False, active_reset=False, relax_delay=2500)
PRESETS = {
    # about 5-10 s per run: a frequency every few seconds, error about 1 kHz
    "short": dict(start=0, step=1.5, expts=40, reps=50),
    # about 40 s per run: better T2*, frequency error about 0.4 kHz
    "long": dict(start=0, step=1.0, expts=80, reps=150),
}


def ramsey_runner(preset="short", mode_idx=1, **overrides):
    """Runner for M1 (mode_idx=1) or M2 (mode_idx=2, a control) Ramsey with one preset."""
    cfg = AttrDict({**BASE, **PRESETS[preset], "man_mode_no": mode_idx, "man_mode_idx": mode_idx, **overrides})
    return CharacterizationRunner(station=station,
                                  ExptClass=meas.single_qubit.t2_cavity_mode.CavityModeRamseyExperiment,
                                  default_expt_cfg=cfg, postprocessor=None, job_client=client)


FIELDS = ["time", "job", "preset", "mode_idx", "yoko_mA", "freq_MHz", "freq_err_kHz", "T2_us",
          "T2_err_us", "envelope", "ramsey_freq_MHz", "window_us", "status"]


def run_once(runner, preset, mode_idx, path):
    """One Ramsey job, fitted; appends one CSV row and never raises."""
    row = dict.fromkeys(FIELDS, "")
    row.update(time=datetime.now().isoformat(timespec="seconds"), preset=preset, mode_idx=mode_idx,
               yoko_mA=1e3 * float(station.hardware_cfg.hw.yoko_coupler.current), status="ok")
    try:
        expt = runner.execute(go_kwargs=dict(analyze=False, display=False), show=False, log=False)
        row["job"] = str(getattr(getattr(runner, "last_job_result", None), "job_id", "") or "")
        data = expt.analyze() or expt.data
        fit = np.asarray(data["fit_avgi"], float)           # [yscale, freq MHz, phase deg, decay us, y0, ...]
        cov = np.asarray(data["fit_err_avgi"], float)
        row.update(freq_MHz=float(fit[1]), freq_err_kHz=1e3 * float(np.sqrt(abs(cov[1, 1]))),
                   T2_us=float(fit[3]), T2_err_us=float(np.sqrt(abs(cov[3, 3]))),
                   envelope=data.get("fit_envelope", ""), ramsey_freq_MHz=expt.cfg.expt.ramsey_freq,
                   window_us=float(np.asarray(data["xpts"])[-1]))
    except Exception as exc:  # keep the loop alive and record the error
        row["status"] = f"error: {type(exc).__name__}: {str(exc)[:120]}"
    new = not path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)
    print(row["time"], f"M{mode_idx}", row["freq_MHz"], "MHz +/-", row["freq_err_kHz"], "kHz | T2*",
          row["T2_us"], "us", row["envelope"], row["status"], flush=True)
    return row


def monitor(preset="short", minutes=20, mode_idx=1, control_every=0, csv_name=None):
    """Repeat Ramsey runs for `minutes`. control_every=n: one M2 run after every n M1 runs (0: none)."""
    path = OUT / (csv_name or f"m1_jitter_{preset}_{datetime.now():%m%d_%H%M}.csv")
    runners = {mode_idx: ramsey_runner(preset, mode_idx)}
    if control_every:
        runners[2] = ramsey_runner(preset, 2)
    STOP.unlink(missing_ok=True)
    end, n = time.time() + 60 * minutes, 0
    while time.time() < end and not STOP.exists():
        run_once(runners[mode_idx], preset, mode_idx, path)
        n += 1
        if control_every and n % control_every == 0:
            run_once(runners[2], preset, 2, path)
    print(f"{n} M{mode_idx} runs -> {path}")
    return path


# %% Cell 3: mock test (local, no queue; the fit values on mock are meaningless, the point is that it runs)
station_was_real = not station.is_mock
station.use_mock_instruments()
try:
    mock_csv = OUT / "mock_test.csv"
    run_once(ramsey_runner("short", expts=8, reps=2), "short", 1, mock_csv)
finally:
    if station_was_real:
        station.use_real_instruments()

# %% Cell 4: the real loop. 20 min of short runs; add runs. M1 control_every=5 for an M2 run after every 5
jitter_csv = monitor(preset="short", minutes=1)

# %% jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}

# %% Cell 5: analysis of one or more CSV files (reads only)
T1_US = 150.0   # M1 T1 for the dephasing estimate (12-02: 176-194 us at 0.25 mA); set yours
csv_paths = [jitter_csv]   # or e.g. [OUT / "m1_jitter_short_1202_1530.csv"]


def load_rows(paths):
    rows = []
    for p in paths:
        with open(p, newline="") as handle:
            rows += [r for r in csv.DictReader(handle) if r["status"] == "ok" and r["freq_MHz"]]
    return rows


def robust_sd(x):
    return 1.4826 * np.median(np.abs(x - np.median(x)))


rows = load_rows(csv_paths)
for idx in sorted({r["mode_idx"] for r in rows}):
    sel = [r for r in rows if r["mode_idx"] == idx]
    t = np.array([datetime.fromisoformat(r["time"]).timestamp() for r in sel])
    f_khz = 1e3 * np.array([float(r["freq_MHz"]) for r in sel])
    ferr = np.array([float(r["freq_err_kHz"]) for r in sel])
    t2 = np.array([float(r["T2_us"]) for r in sel])
    env = [r["envelope"] for r in sel]
    sd, err = robust_sd(f_khz), np.median(ferr)
    slow = np.sqrt(max(sd**2 - err**2, 0.0))
    t2_med = np.median(t2)
    gamma_phi = 1 / t2_med - 1 / (2 * T1_US)   # 1/us, exponential picture
    fast = 1 / (np.sqrt(2) * np.pi * t2_med) * 1e3 if gamma_phi > 0 else 0.0   # kHz, Gaussian picture, rough
    print(f"M{idx}: {len(sel)} runs | frequency robust sd {sd:.2f} kHz, median fit error {err:.2f} kHz "
          f"-> slow jitter about {slow:.2f} kHz")
    print(f"      T2* median {t2_med:.1f} us (range {t2.min():.0f}-{t2.max():.0f}); envelopes "
          f"{ {e: env.count(e) for e in set(env)} }; T1 limit 2T1 = {2 * T1_US:.0f} us; "
          f"fast jitter if all of T2* is dephasing: about {fast:.1f} kHz rms (rough)")

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6), constrained_layout=True,
                               gridspec_kw=dict(width_ratios=[3, 1]))
    a.errorbar((t - t[0]) / 60, f_khz - np.median(f_khz), yerr=ferr, fmt="o", ms=3)
    a.axhline(0, color="0.6", lw=0.8)
    a.set(xlabel="time (min)", ylabel="f - median (kHz)", title=f"M{idx} Ramsey frequency, {len(sel)} runs")
    b.hist(f_khz - np.median(f_khz), bins=max(5, len(sel) // 3), orientation="horizontal")
    b.set(xlabel="runs", title=f"robust sd {sd:.1f} kHz")
    plt.show()

# %% jupyterlab_notify.notify={"mode": "default", "defaultThreshold": "30s"}
