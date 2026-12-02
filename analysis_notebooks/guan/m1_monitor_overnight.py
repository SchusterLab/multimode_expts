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
# # M1 telegraph monitor, overnight 2026-11-25/26 (guan + Claude)
#
# Reads `monitor_overnight.csv` written by `measurement_notebooks/guan/20261125_m1_monitor.py` (cell 8).
# Question: when M1 T1 switches between the high (about 115 us) and low (about 65 us) state, which
# frequency moves with it: the coupler (direct line and flux-sideband line), M1 (their sum, the M1 Ramsey
# frequency, the f0g1 line) or the qubit (f_ge Ramsey)?
#
# Quantities per cycle (about 3 min):
# * `t1_map`: M1 |1> T1, us.
# * `coupler_direct`: coupler g-e line driven through the manipulate line, MHz (f_C).
# * `coupler_sideband`: M1-coupler flux-sideband line at flux gain 300, MHz (f_M1 - f_C plus a small Stark shift).
# * derived `f_M1 = f_C + f_swap` (changes only; the Stark shift of the sideband is a constant offset).
# * `f0g1_line`: line of f_ge + f_ef - f_M1, MHz.
# * `qubit_ramsey`: fit frequency of the qubit ge Ramsey (virtual 0.1 MHz), MHz.
# * `m1_ramsey`: fit frequency of the M1 0-1 Ramsey (virtual 0.3 MHz), MHz; `T2_us` is in its `extra` field.

# %%
import csv
from datetime import datetime
from pathlib import Path

import matplotlib.dates as md
import matplotlib.pyplot as plt
import numpy as np

CSV = Path("C:/experiments/261125_m1_monitor/monitor_overnight.csv")
T1_LOW = 90.0  # us; below this the cycle is "low state"
MAX_LAG_S = 100  # a line scan counts as simultaneous with a T1 point if it is this close in time

rows = list(csv.DictReader(CSV.open()))


def series(kind):
    sel = [r for r in rows if r["kind"] == kind and r["status"] == "ok" and r["value"] not in ("", "nan")]
    t = np.array([datetime.fromisoformat(r["time"]).timestamp() for r in sel])
    v = np.array([float(r["value"]) for r in sel])
    e = np.array([float(r["err"]) if r["err"] not in ("", "inf", "nan") else np.nan for r in sel])
    return t, v, e, [r["extra"] for r in sel]


def extra_field(extras, key):
    out = []
    for text in extras:
        try:
            out.append(float(text.split(key + "=")[1].split(";")[0].split()[0]))
        except Exception:
            out.append(np.nan)
    return np.array(out)


tT1, T1, eT1, _ = series("t1_map")
good = (eT1 < 25) & (T1 > 20) & (T1 < 300)
tT1, T1 = tT1[good], T1[good]
low = T1 < T1_LOW
print(f"{len(T1)} usable M1 T1 points; low-state fraction {low.mean():.2f}; "
      f"switches {int(np.abs(np.diff(low.astype(int))).sum())}")


def nearest(t_src, v_src, t_dst):
    idx = np.array([np.argmin(np.abs(t_src - x)) for x in t_dst])
    ok = np.abs(t_src[idx] - t_dst) < MAX_LAG_S
    return v_src[idx], ok


quantities = {}
for kind, label in [("coupler_direct", "f_C direct (MHz)"), ("coupler_sideband", "f_swap sideband (MHz)"),
                    ("f0g1_line", "f0g1 line (MHz)"), ("qubit_ramsey", "qubit Ramsey freq (MHz)"),
                    ("m1_ramsey", "M1 Ramsey freq (MHz)")]:
    t, v, e, ex = series(kind)
    if len(t):
        quantities[label] = (t, v, e, ex)
# derived M1 frequency from the two coupler lines
if "f_C direct (MHz)" in quantities and "f_swap sideband (MHz)" in quantities:
    t1_, v1_, _, _ = quantities["f_C direct (MHz)"]
    t2_, v2_, _, _ = quantities["f_swap sideband (MHz)"]
    v2n, ok = nearest(t2_, v2_, t1_)
    quantities["f_M1 = f_C + f_swap (MHz)"] = (t1_[ok], v1_[ok] + v2n[ok], np.full(ok.sum(), np.nan), [""] * ok.sum())
t2m, v2m, e2m, ex2m = series("m1_ramsey")
if len(t2m):
    quantities["M1 Ramsey T2 fit (us)"] = (t2m, extra_field(ex2m, "T2_us"), np.full(len(t2m), np.nan), [""] * len(t2m))

# %% [markdown]
# ## Low state against high state, per quantity (nearest scan to each T1 point)

# %%
print(f"{'quantity (median, robust sd)':32s} {'high':>12s} {'low':>12s} {'low-high':>10s} {'+/-':>7s} {'sd(high)':>9s} {'r(T1,q)':>8s}")
for label, (t, v, e, ex) in quantities.items():
    vn, ok = nearest(t, v, tT1)
    ok = ok & np.isfinite(vn)
    h, l = vn[ok & ~low], vn[ok & low]
    if len(h) < 3 or len(l) < 3:
        print(f"{label:32s}   not enough points (high {len(h)}, low {len(l)})")
        continue
    # medians and robust sd (1.48 x MAD): one bad line fit at the edge of a scan window must not move the result
    mh, ml = np.median(h), np.median(l)
    sh = 1.4826 * np.median(np.abs(h - mh))
    sl = 1.4826 * np.median(np.abs(l - ml))
    d = ml - mh
    err = 1.25 * np.hypot(sh / np.sqrt(len(h)), sl / np.sqrt(len(l)))
    keep = np.abs(vn - np.median(vn[ok])) < 6 * 1.4826 * np.median(np.abs(vn[ok] - np.median(vn[ok])))
    m = ok & keep
    r = np.corrcoef(T1[m], vn[m])[0, 1]
    print(f"{label:32s} {mh:12.4f} {ml:12.4f} {d:10.4f} {err:7.4f} {sh:9.4f} {r:8.2f}")

# %% [markdown]
# ## Time series; the low-T1 stretches are shaded

# %%
labels = list(quantities)
fig, axes = plt.subplots(len(labels) + 1, 1, figsize=(11, 2.2 * (len(labels) + 1)), sharex=True)
tt = md.date2num([datetime.fromtimestamp(x) for x in tT1])
axes[0].plot(tt, T1, ".", ms=3, color="C1")
axes[0].axhline(T1_LOW, color="gray", lw=0.5, ls="--")
axes[0].set_ylabel("M1 T1 (us)")
for ax, label in zip(axes[1:], labels):
    t, v, e, _ = quantities[label]
    x = md.date2num([datetime.fromtimestamp(s) for s in t])
    ax.errorbar(x, v, np.where(np.isfinite(e), e, 0), fmt=".", ms=3, lw=0.4)
    ax.set_ylabel(label, fontsize=8)
for ax in axes:
    start = None
    for k in range(len(tt)):
        if low[k] and start is None:
            start = tt[k]
        if (not low[k] or k == len(tt) - 1) and start is not None:
            ax.axvspan(start, tt[k], color="C3", alpha=0.12, lw=0)
            start = None
axes[-1].xaxis.set_major_formatter(md.DateFormatter("%H:%M"))
axes[-1].set_xlabel("local time")
fig.tight_layout()
out = Path("G:/Shared drives/SLab/Multimode/Lab/guan/M1Drift/2026/11/figures/2026-11-25_m1_monitor_overnight.png")
try:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100)
    print("saved", out)
except OSError as exc:
    print("not saved:", exc)
