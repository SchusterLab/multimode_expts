# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
# ---

# %% [markdown]
# # M1, M2, S4 day monitor and yoko steps, 2026-11-26 (guan + Claude)
#
# Reads `monitor_day.csv` written by `measurement_notebooks/guan/20261125_m1_monitor.py` (cells 9-11).
# Phase A: 150 min at 0.250 mA. Phase B: steps of +-3 and +-6 uA around 0.250 mA with returns to 0.250 mA.
# Questions: (1) does M2 switch as M1 does (is M2 a usable replacement)? (2) does S4 see the switching?
# (3) do the M1 switching (low-state fraction, frequency shift, T1 levels) depend on the yoko current?
#
# All statistics are medians and robust sd (1.48 x MAD), because single bad line fits happen.

# %%
import csv
from datetime import datetime
from pathlib import Path

import matplotlib.dates as md
import matplotlib.pyplot as plt
import numpy as np

CSV = Path("C:/experiments/261125_m1_monitor/monitor_day.csv")
T1_LOW = 90.0  # us, M1 low state
rows = list(csv.DictReader(CSV.open()))


def field(text, key):
    try:
        return text.split(key + "=")[1].split(";")[0].strip()
    except Exception:
        return ""


def series(kind):
    sel = [r for r in rows if r["kind"] == kind and r["status"] == "ok" and r["value"] not in ("", "nan")]
    out = dict(
        t=np.array([datetime.fromisoformat(r["time"]).timestamp() for r in sel]),
        v=np.array([float(r["value"]) for r in sel]),
        e=np.array([float(r["err"]) if r["err"] not in ("", "inf", "nan") else np.nan for r in sel]),
        phase=np.array([field(r["extra"], "phase") for r in sel]),
        I=np.array([float(field(r["extra"], "I_mA") or "nan") for r in sel]),
    )
    return out


def rsd(x):
    x = x[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) else np.nan


def near(src, t_dst, maxlag=150):
    i = np.array([np.argmin(np.abs(src["t"] - x)) for x in t_dst])
    return src["v"][i], np.abs(src["t"][i] - t_dst) < maxlag


m1, m2, s4 = series("t1_m1"), series("t1_m2"), series("t1_s4")
l1, l2 = series("f0g1_m1"), series("f0g1_m2")
qr, ram = series("qubit_ramsey"), series("m1_ramsey")
cd, sb = series("coupler_direct"), series("coupler_sideband")
good = (m1["e"] < 25) & (m1["v"] > 20) & (m1["v"] < 300)
tt, T1, ph, Iph = m1["t"][good], m1["v"][good], m1["phase"][good], m1["I"][good]
low = T1 < T1_LOW
f1, ok1 = near(l1, tt)
f2, ok2 = near(l2, tt)
T2m, okm = near(m2, tt)
print(f"{len(T1)} M1 T1 points, {len(m2['v'])} M2, {len(s4['v'])} S4; M1 low fraction {low.mean():.2f}")

# %% [markdown]
# ## Per phase: M1 state, shifts, M2 and S4

# %%
phases = list(dict.fromkeys(ph))
print(f"{'phase':10s} {'I mA':>6s} {'n':>4s} {'M1 low%':>8s} {'M1 T1 med':>10s} {'f0g1 M1 hi':>11s} {'lo-hi':>8s} "
      f"{'M2 T1 med':>10s} {'sd':>6s} {'f0g1 M2 med':>12s} {'sd':>7s} {'S4 T1 med':>10s}")
for p in phases:
    m = ph == p
    hi, lo = m & ~low & ok1, m & low & ok1
    shift = (np.median(f1[lo]) - np.median(f1[hi])) if hi.sum() > 2 and lo.sum() > 2 else np.nan
    t_lo, t_hi = tt[m].min(), tt[m].max()
    s4m = (s4["t"] >= t_lo) & (s4["t"] <= t_hi)
    m2m = (m2["t"] >= t_lo) & (m2["t"] <= t_hi)
    l2m = (l2["t"] >= t_lo) & (l2["t"] <= t_hi)
    print(f"{p:10s} {np.median(Iph[m]):6.3f} {m.sum():4d} {100 * low[m].mean():8.0f} {np.median(T1[m]):10.0f} "
          f"{np.median(f1[hi]) if hi.sum() else np.nan:11.3f} {shift:8.3f} {np.median(m2['v'][m2m]) if m2m.sum() else np.nan:10.0f} "
          f"{rsd(m2['v'][m2m]):6.0f} {np.median(l2['v'][l2m]) if l2m.sum() else np.nan:12.3f} {rsd(l2['v'][l2m]):7.3f} "
          f"{np.median(s4['v'][s4m]) if s4m.sum() else np.nan:10.0f}")

# %% [markdown]
# ## Does M2 (or S4) follow the M1 state? (all phases at 0.250 mA)

# %%
ref = np.isclose(Iph, 0.250)
for name, vals, okv in (("M2 T1 (us)", T2m, okm), ("M2 f0g1 line (MHz)", f2, ok2), ("M1 f0g1 line (MHz)", f1, ok1)):
    h, l = vals[ref & ~low & okv], vals[ref & low & okv]
    if len(h) > 2 and len(l) > 2:
        d = np.median(l) - np.median(h)
        e = 1.25 * np.hypot(rsd(h) / np.sqrt(len(h)), rsd(l) / np.sqrt(len(l)))
        print(f"{name:22s} M1-high {np.median(h):10.3f} (sd {rsd(h):.3f})  M1-low {np.median(l):10.3f} (sd {rsd(l):.3f})  "
              f"low-high {d:+.3f} +/- {e:.3f}")
s4n, oks4 = near(s4, tt, 400)
h, l = s4n[ref & ~low & oks4], s4n[ref & low & oks4]
if len(h) > 2 and len(l) > 2:
    print(f"{'S4 T1 (us)':22s} M1-high {np.median(h):10.0f} (sd {rsd(h):.0f})  M1-low {np.median(l):10.0f} (sd {rsd(l):.0f})")
counts, edges = np.histogram(m2["v"], bins=np.arange(0, 260, 20))
print("M2 T1 histogram (bin start us: count):", {int(a): int(c) for a, c in zip(edges[:-1], counts) if c})

# %% [markdown]
# ## Time series (phase boundaries dashed, M1 low-T1 stretches shaded)

# %%
fig, ax = plt.subplots(6, 1, figsize=(12, 13), sharex=True)
X = lambda t: md.date2num([datetime.fromtimestamp(s) for s in t])
ax[0].plot(X(tt), T1, ".", ms=3, color="C1"); ax[0].set_ylabel("M1 T1 (us)")
ax[1].plot(X(m2["t"]), m2["v"], ".", ms=3, color="C0"); ax[1].set_ylabel("M2 T1 (us)")
ax[2].plot(X(s4["t"]), s4["v"], ".", ms=3, color="C5"); ax[2].set_ylabel("S4 T1 (us)")
ax[3].plot(X(l1["t"]), l1["v"], ".", ms=3, color="C2"); ax[3].set_ylabel("M1 f0g1 line (MHz)")
ax[4].plot(X(l2["t"]), l2["v"], ".", ms=3, color="C3"); ax[4].set_ylabel("M2 f0g1 line (MHz)")
ax[5].plot(X(qr["t"]), qr["v"], ".", ms=3, color="C4"); ax[5].set_ylabel("qubit Ramsey freq (MHz)")
for a in ax:
    start = None
    for k in range(len(tt)):
        if low[k] and start is None:
            start = X(tt)[k]
        if (not low[k] or k == len(tt) - 1) and start is not None:
            a.axvspan(start, X(tt)[k], color="C3", alpha=0.10, lw=0)
            start = None
    for p in phases:
        a.axvline(X(tt[ph == p][:1])[0], color="gray", lw=0.5, ls="--")
ax[0].set_title("phases: " + ", ".join(f"{p}" for p in phases), fontsize=8)
ax[-1].xaxis.set_major_formatter(md.DateFormatter("%H:%M"))
fig.tight_layout()
out = Path("G:/Shared drives/SLab/Multimode/Lab/guan/M1Drift/2026/11/figures/2026-11-26_m1_m2_s4_day_monitor.png")
try:
    fig.savefig(out, dpi=95)
    print("saved", out)
except OSError as exc:
    print("not saved:", exc)
