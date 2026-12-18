"""Replay the autocal step evaluations of the storage, Floquet and acceptance phases on a stored run of
``tests/data/storage_fits/runs.json.gz`` (``tools/storage_fixture.py``): the step's own ``evaluate``
(``experiments/autocal/_storage``, ``_floquet``, ``_walk``) with a stand-in station (the swap table row of the run's
config snapshot) and a stand-in Experiment (the stored arrays; ``analyze`` refits the stored product as
ErrorAmplificationExperiment does; the stored product reproduces from the run's readout levels).

``evaluate(run) -> dict(ok, value, recentre, reason, how, keys)``: value is the new value of the step's first change.
Used by ``tests/test_storage_fits.py`` (the pins: the decisions of labdev 693ae77, ``pinned`` in the fixture) and by
``docs/log/2026-12-18_storage-fits/storage_equivalence.py`` (old tree against new tree). No labdev.
"""
from __future__ import annotations

import re
from types import SimpleNamespace

import numpy as np

from experiments.autocal import _floquet, _storage, _walk
from fitting.error_amplification import fit_error_amplification


class DS:
    """ds_storage / ds_floquet stand-in: one row's values; phases by (row, from)."""
    def __init__(self, row, freq, gain, pi=1.0, pi_frac=40, phase=None):
        self.v = {row: dict(freq=freq, gain=gain, pi=pi, h_pi=pi / 2 if pi else None, pi_frac=pi_frac)}
        self.phase = dict(phase or {})

    def get_freq(self, r): return self.v[r]['freq']
    def get_gain(self, r): return self.v[r]['gain']
    def get_pi(self, r): return self.v[r]['pi']
    def get_h_pi(self, r): return self.v[r]['h_pi']
    def get_pi_frac(self, r): return self.v[r]['pi_frac']
    def get_phase_from(self, r, f): return self.phase.get((r, f), 0.0)
    def update_freq(self, r, x): self.v[r]['freq'] = x
    def update_gain(self, r, x): self.v[r]['gain'] = x
    def update_pi(self, r, x): self.v[r]['pi'] = x
    def update_h_pi(self, r, x): self.v[r]['h_pi'] = x
    def update_phase_from(self, r, f, x): self.phase[(r, f)] = x


class Expt:
    """Experiment stand-in: the stored arrays; analyze() refits the stored product (it reproduces the stored
    prod_avgi from the run's levels, checked when the fixture was built)."""
    def __init__(self, data, xkey='x_pts'):
        self.data = data
        self.xkey = xkey

    def analyze(self, data=None, state_fin=None, periodic=False, drop_spike=False, fit=True, **kw):
        d = self.data
        if 'prod_avgi' in d:
            self.estimate = fit_error_amplification(d[self.xkey], d['prod_avgi'], periodic=periodic,
                                                    drop_spike=drop_spike)
        return d

    def recorded_derived_params(self):
        return {}


def steps_of(mode):
    out = {}
    for ph in (_storage.phases(mode) + _storage.phases(mode, chevron=False) + _storage.rabi_phases(mode)):
        for st in ph.steps:
            out.setdefault(st.name, st)
    return out


def evaluate(run):
    node, cfg, ex = run['node'][len('autocal.'):], run['config'], run['expt']
    arrays = {k: np.asarray(v, float) for k, v in run['arrays'].items()}
    st = SimpleNamespace()
    if run['family'] in ('Spec', 'Chevron', 'SwapRabi', 'SwapEA', 'Converged'):
        row = cfg['row']
        st.ds_storage = DS(row, cfg['freq'], cfg['gain'], cfg['pi'])
        mode = int(row[-1])
        if run['family'] == 'Converged':
            s = run['stored']
            hist = {'gain': [tuple(g) for g in s.get('gains', [])], 'frequency': [tuple(f) for f in s.get('freqs', [])]}
            ev = _storage._converged(row, hist)
            out = ev(st, None, {})
        else:
            ev = steps_of(mode)[node].evaluate
            ctx_expt = Expt(dict(arrays), xkey='x_pts')
            out = ev(st, ctx_expt, dict(step=ex.get('step')))
    elif run['family'] == 'FloquetEA':
        row = cfg['row']
        st.ds_floquet = DS(row, cfg['fl_freq'], cfg['fl_gain'], pi_frac=cfg.get('fl_pi_frac') or 40)
        param = 'frequency' if '.ea_freq' in node else 'gain'
        out = _floquet._ea_eval(row, param)(st, Expt(dict(arrays)), {})
    elif run['family'] == 'StarkPhase':
        a, b = (int(v) for v in re.search(r'S(\d)<-S(\d)', node).groups())
        which = 'coarse' if 'phase_coarse' in node else 'fine'
        st.ds_floquet = DS(f'M1-S{a}', 0.0, 0, phase={(f'M1-S{a}', f'M1-S{b}'): cfg.get('phase_from') or 0.0})
        out = _floquet._stark_eval(a, b, which)(st, Expt(dict(arrays), xkey='xpts'), {})
    elif run['family'] == 'ReadoutConfusion':
        modes = list(ex.get('ro_stors', [0, 4, 5, 6, 7]))
        ctx = {}
        out = _walk._cal_eval(ctx, modes)(None, Expt({'multiparity_confusion_matrices':
                                                      arrays['multiparity_confusion_matrices']}), {})
    elif run['family'] == 'Walk':
        s = run['stored']
        stors = list(ex.get('swap_stors', [4, 5, 6, 7]))
        hw = SimpleNamespace(floquet_cycle_us=s['cycle_us'], couplings_MHz=[s['coupling_kHz'] / 1e3] * len(stors),
                             physical_kerr_MHz=s['kerr_MHz'])
        _walk.station_floquet_hardware = lambda *a, **k: hw
        d = {'xpts': arrays['xpts'], 'n_mean_corrected': arrays['n_mean_corrected']}
        out = _walk._walk_eval(stors, int(s['n']), 2)(None, Expt(d), {})
    else:
        return None
    ch = out.changes[0].new if out.changes else None
    info = out.info or {}
    return dict(ok=bool(out.ok), value=None if ch is None else float(ch), recentre=bool(out.recentre),
                reason=str(info.get('reason', '')),
                how=info.get('how', ''), keys={k: info[k] for k in ('m1_rms', 'spread', 'm1_min', 'min_diagonal', 'f0',
                                                                    'pi', 'x0', 'symmetry') if k in info})
