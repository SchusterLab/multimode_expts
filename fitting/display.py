"""Figures of fitting-contract results (``fitting/contract.py``): the data, the model curve drawn from the named
parameters of the result (``contract.curve``), the value the result gives, and its verdict. For the Experiments'
``display()`` and for notebooks; it replaces the display halves of the positional ``*Fitting`` classes.

``show_fit(x, y, fit)``: one trace and its fit (any estimator with a model curve). ``show_chevron(freqs, t, z, fit)``:
a chevron map (``fitting.chevron.fit_chevron``) with f0 and the row rates with the generalised Rabi form.
matplotlib is imported when a figure is drawn.
"""
from __future__ import annotations

import numpy as np

from fitting.contract import curve
from fitting.models import rabi_rate


def show_fit(x, y, fit: dict, *, value: str | None = None, ax=None, xlabel: str = "", ylabel: str = "I (ADC)",
             title: str = "", vlines=(), show: bool = True):
    """The data, the fit curve and the line of ``fit[value]`` (with its error when the result has one); the title
    ends with the verdict. Returns the figure."""
    import matplotlib.pyplot as plt

    x, y = np.asarray(x, float), np.asarray(y, float)
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, y, "o", ms=3, label="data")
    xx = np.linspace(np.nanmin(x), np.nanmax(x), 600)
    yy = curve(fit, xx)
    if np.all(np.isfinite(yy)):
        ax.plot(xx, yy, "-", lw=1.8, label=f"fit ({fit.get('rule', '')})")
    if value and np.isfinite(fit.get(value, np.nan)):
        err = fit.get(f"{value}_err", np.nan)
        lab = f"{value} {fit[value]:.6g}" + (f" +/- {err:.2g}" if np.isfinite(err) else "")
        ax.axvline(fit[value], color="0.2", ls="--", label=lab)
    for v in vlines:
        ax.axvline(v, color="r", ls=":")
    verdict = "ok" if fit.get("ok") else str(fit.get("reason") or "not ok")
    ax.set_title(f"{title}: {verdict}" if title else verdict, fontsize=10)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
    if fig is not None:
        fig.tight_layout()
        if show:
            plt.show()
    return fig if fig is not None else ax.figure


def show_chevron(freqs, t, z, fit: dict, *, title: str = "chevron", show: bool = True):
    """The chevron map with f0, and the row rates with the generalised Rabi form of the fit. Returns the figure."""
    import matplotlib.pyplot as plt

    t = np.asarray(t, float)
    t = t[0] if t.ndim > 1 else t
    f = np.asarray(freqs, float)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
    m = a1.pcolormesh(t, f, np.asarray(z, float), shading="auto", cmap="viridis")
    fig.colorbar(m, ax=a1, label="I (ADC)")
    if np.isfinite(fit.get("f0", np.nan)):
        a1.axhline(fit["f0"], color="w", ls="--", label=f"f0 {fit['f0']:.4f} +/- {fit['f0_err']:.4f} MHz")
        a1.legend(fontsize=8)
    a1.set_xlabel("length (us)")
    a1.set_ylabel("frequency (MHz)")
    a1.set_title(title)
    rows = fit.get("_rows")
    if rows is not None:
        a2.plot(rows["freq"], rows["rate"], "o", mfc="none", label="row rate")
        a2.plot(rows["freq"][rows["used"]], rows["rate"][rows["used"]], "o", label="used")
    if np.isfinite(fit.get("f0", np.nan)) and np.isfinite(fit.get("rabi", np.nan)):
        ff = np.linspace(f.min(), f.max(), 300)
        a2.plot(ff, rabi_rate(ff, fit["f0"], fit["rabi"]), "-",
                label=f"rabi {fit['rabi']:.3f} MHz, pi {fit['pi_length']:.3f} us")
    a2.set_xlabel("frequency (MHz)")
    a2.set_ylabel("oscillation rate (MHz)")
    a2.set_title("ok" if fit.get("ok") else str(fit.get("reason")), fontsize=9)
    a2.legend(fontsize=8)
    fig.tight_layout()
    if show:
        plt.show()
    return fig
