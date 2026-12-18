"""Shared analyze() and display() of the Experiments that fit a cavity Kerr from displacement cavity Ramsey traces.

Each Experiment says how its data become traces (``kerr_ramsey_inputs``); the fit is
``fitting.cavity_kerr.assess_kerr_ramsey`` (one global fit of all gains, exact Fock-basis model, and its check; read
the module doc),
the figure ``fitting.cavity_kerr.plot_kerr_ramsey``.

analyze() keeps the full result dict on ``self.kerr_fit`` and the traces on ``self.kerr_traces``, and writes the
h5-safe numbers of the result into the data dict (``fitting.cavity_kerr.result_scalars``: kerr_khz, kerr_khz_err,
alpha_scale, detuning_khz, f_mode_mhz, chi2_red, kerr_fit_ok, ..., and chi_khz, chi_prime_khz with e traces; all
NaN when the fit fails). The result dict itself does not go into the data dict: slab's save_data writes every value
as an array, and go() saves after analyze().
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml
from slab import AttrDict

from fitting.cavity_kerr import assess_kerr_ramsey, plot_kerr_ramsey, result_scalars, summary_text


class CavityKerrRamseyAnalysis:
    """Mixin: put it before the Experiment base class (QsimExperiment has its own display)."""

    def kerr_ramsey_inputs(self, data):
        """-> (traces, rf_mhz, gain_to_alpha) for ``assess_kerr_ramsey``. Each Experiment defines it."""
        raise NotImplementedError

    def kerr_cfg(self, data):
        """The config of the run: self.cfg, or the one saved in the data file when self.cfg has no expt values."""
        cfg = getattr(self, "cfg", None)
        if cfg is not None and "ramsey_freq" in (cfg.get("expt") or {}):
            return cfg
        return AttrDict(yaml.safe_load(data["attrs"]["config"]))

    @staticmethod
    def kerr_gain_to_alpha(cfg):
        """cfg.expt.gain_to_alpha if given, else device.manipulate.gain_to_alpha of the mode man_mode_no (default 1)."""
        if cfg.expt.get("gain_to_alpha") is not None:
            return float(cfg.expt.gain_to_alpha)
        g2a = cfg.device.manipulate.gain_to_alpha
        return float(g2a[int(cfg.expt.get("man_mode_no", 1)) - 1] if np.ndim(g2a) else g2a)

    def analyze(self, data=None, fit=True, **fit_kwargs):
        """Fit K (and chi with e traces) to all traces at once and check the fit. fit_kwargs go to
        ``assess_kerr_ramsey`` (fit options and check limits). -> data."""
        if data is None:
            data = self.data
        if not fit:
            return data
        traces, rf, g2a = self.kerr_ramsey_inputs(data)
        self.kerr_traces = traces
        self.kerr_fit = assess_kerr_ramsey(traces, rf, g2a, **fit_kwargs)
        self._kerr_fit_data = data
        data.update(result_scalars(self.kerr_fit))
        return data

    def display(self, data=None, fit=True, save_fig=False, **kwargs):
        """Data and fitted curves, one panel per qubit state, and the fit summary (printed too). save_fig: write the
        figure next to the data file (<data file>_kerr_fit.png). fit=False: the base class display. -> the figure."""
        if not fit:
            return super().display(data, fit=False, **kwargs)
        if getattr(self, "kerr_fit", None) is None or (data is not None and data is not self._kerr_fit_data):
            self.analyze(data)
        fig = plot_kerr_ramsey(self.kerr_traces, self.kerr_fit)
        print(summary_text(self.kerr_fit))
        if save_fig:
            fname = Path(str(self.fname))
            fig.savefig(fname.with_name(fname.stem + "_kerr_fit.png"), dpi=120)
        return fig
