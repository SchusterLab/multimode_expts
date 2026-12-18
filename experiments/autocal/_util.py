"""Small helpers shared by the step modules: config changes, pulse sequences, plots."""
import numpy as np

from experiments.autocal._core import Change
from fitting.contract import curve


def as_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def item(container, key, new, label, cast=float):
    """Change of container[key] (a list element, a dict / AttrDict entry) to cast(new)."""
    old = container[key]
    new = cast(new)

    def _set():
        container[key] = new

    def _undo():
        container[key] = old
    return Change(label=label, old=as_float(old), new=new, set=_set, undo=_undo)


def ds_item(station, row, column, new, cast=float):
    """Change of one value of the man1-storage-swap dataset (station.ds_storage)."""
    ds = station.ds_storage
    get = dict(freq=ds.get_freq, gain=ds.get_gain, pi=ds.get_pi, h_pi=ds.get_h_pi)[column]
    upd = dict(freq=ds.update_freq, gain=ds.update_gain, pi=ds.update_pi, h_pi=ds.update_h_pi)[column]
    new, old = cast(new), get(row)
    return Change(label=f'ds {row} {column}', old=as_float(old), new=new, set=lambda: upd(row, new), undo=lambda: upd(row, old))


def mm_base(station):
    from experiments.MM_dual_rail_base import MM_dual_rail_base
    return MM_dual_rail_base(station.hardware_cfg, station.soccfg)


def pulses(station, seq):
    """Compiled pulse list (the format of pre_sweep_pulse) of a gate sequence, with the current config."""
    if not seq:
        return []
    return mm_base(station).get_prepulse_creator(seq, station.hardware_cfg).pulse.tolist()


def prep_photon(station, n, man_no=1):
    """Gate sequence that prepares |n> in manipulate mode man_no (as the notebooks: prep_man_photon)."""
    return list(mm_base(station).prep_man_photon(man_no=man_no, photon_no=n)) if n > 0 else []


def plot_fit(x, y, fit=None, xlabel='', ylabel='I (a.u.)', vline=None, sl=slice(None)):
    """Plot function for Outcome.plot: data, the fit (a fitting-contract result, drawn with ``curve(fit, x)``, or a
    function of x), and the applied value."""
    x, y = np.asarray(x, float), np.asarray(y, float)

    def _plot(ax):
        ax.plot(x[sl], y[sl], 'o', ms=3, color='#2a78d6', label='data')
        xx = np.linspace(x[sl].min(), x[sl].max(), 600)
        yy = (np.full(xx.shape, np.nan) if fit is None else curve(fit, xx) if isinstance(fit, dict)
              else np.asarray(fit(xx), float))
        if np.all(np.isfinite(yy)):
            ax.plot(xx, yy, color='#c2410c', lw=1.8, label='fit')
        if vline is not None and np.isfinite(vline):
            ax.axvline(vline, color='#1baf7a', ls='--', lw=1.5, label=f'{vline:.6g}')
        ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.legend(fontsize=9); ax.grid(color='#e3e3df', lw=0.6)
    return _plot


def plot_image(x, y, z, xlabel='', ylabel='', vline=None, hline=None, cbar='I (a.u.)'):
    def _plot(ax):
        m = ax.pcolormesh(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float), shading='auto', cmap='viridis')
        if vline is not None and np.isfinite(vline):
            ax.axvline(vline, color='w', ls='--', lw=1.5)
        if hline is not None and np.isfinite(hline):
            ax.axhline(hline, color='w', ls='--', lw=1.5)
        ax.figure.colorbar(m, ax=ax, label=cbar, pad=0.01)
        ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    return _plot


def ea_rows_panel(d, xlabel='', vline=None):
    """Heat map of the raw error-amplification rows (avg I against the scanned value, one row per pulse number N)."""
    x, z = np.asarray(d['x_pts'], float), np.asarray(d['avgi'], float)
    n = np.asarray(d.get('N_pts', np.arange(z.shape[0])), float)

    def _plot(ax):
        m = ax.pcolormesh(x, np.arange(len(n)), z, shading='auto', cmap='viridis')
        ax.set_yticks(range(len(n))); ax.set_yticklabels([f'N={int(v)}' for v in n], fontsize=8)
        if vline is not None and np.isfinite(vline):
            ax.axvline(vline, color='w', ls='--', lw=1.2)
        ax.figure.colorbar(m, ax=ax, label='I (a.u.)', pad=0.01)
        ax.set_xlabel(xlabel); ax.set_title('raw rows', fontsize=9, loc='right')
    return _plot
