import json, numpy as np, warnings, io, contextlib
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from fitting import fitting as fitter
from fitting.decay import fit_t1
from fitting.contract import curve
from fitting.quality import snr as _snr
from experiments.autocal import _checks as chk

def old_decision(t, y):
    x, yy = t[:-1], y[:-1]
    with contextlib.redirect_stdout(io.StringIO()):
        p, _ = fitter.fitexp(x, yy)
    if p is None or not np.all(np.isfinite(p)): return False, np.nan, p, 'no fit'
    s = _snr(yy, fitter.expfunc(x, *p), p[1]); span = float(x.max() - x.min()); T = abs(p[3])
    ok = 0.05 * span <= T <= 3 * span and s >= 4
    return ok, T, p, '' if ok else ('decay time not resolved by the scan' if s >= 4 else 'low signal-to-noise')

rows = []
for fx in ("runs.json", "autocal_runs.json"):
    for r in json.load(open(f"tests/data/trust_rules/{fx}"))["runs"]:
        if r["experiment"] != "T1": continue
        a = r["arrays"]; t = np.asarray(a["xpts"], float); y = np.asarray(a["avgi"], float)
        ok0, T0, p0, why0 = old_decision(t, y)
        f = fit_t1(t, y, drop_last=True); ok1, info = chk.decay(f)
        rows.append((r["code"], ok0, T0, why0, ok1, f["T1"], f["T1_err"], info.get("reason", ""), t, y, p0, f))
        print(f'{r["code"]:10s} old ok={ok0} T={T0:.4g} {why0:30s} | new ok={ok1} T={f["T1"]:.4g} +- {f["T1_err"]:.3g} {info.get("reason","")[:70]}')
fig, axs = plt.subplots(1, len(rows), figsize=(4.5 * len(rows), 3.4), squeeze=False)
for ax, (code, ok0, T0, w0, ok1, T1, e1, w1, t, y, p0, f) in zip(axs[0], rows):
    ax.plot(t, y, ".", ms=3, label="data")
    tt = np.linspace(t.min(), t.max(), 500)
    if p0 is not None and np.all(np.isfinite(p0)): ax.plot(tt, fitter.expfunc(tt, *p0), "--", label=f"old fitexp T1={T0:.3g} ({'ok' if ok0 else 'no'})")
    ax.plot(tt, curve(f, tt), "-", label=f"new fit_t1 T1={T1:.3g}+-{e1:.2g} ({'ok' if ok1 else 'no'})")
    ax.set_title(code, fontsize=9); ax.legend(fontsize=7); ax.set_xlabel("us")
fig.tight_layout(); fig.savefig("docs/log/2026-12-17_fitting-contract/t1_autocal_old_vs_new.png", dpi=90)
