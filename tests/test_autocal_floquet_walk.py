"""experiments.autocal._floquet and _walk: plan structure, the accept rules on synthetic data, the walk pass rule."""
from types import SimpleNamespace

import numpy as np
import pytest
from slab import AttrDict

from fitting.error_amplification import fit_error_amplification
from fitting.models import gaussian
from experiments.autocal import _floquet, _walk
from theory.qsim.agp_ensemble import ensemble_populations

RNG = np.random.default_rng(1)


class FakeFloquetDataset:
    def __init__(self):
        self.v = {'M1-S4': dict(freq=868.35, gain=3919, phase={'M1-S5': 1.4})}

    def get_freq(self, r): return self.v[r]['freq']
    def get_gain(self, r): return int(self.v[r]['gain'])
    def get_pi_frac(self, r): return 40
    def get_phase_from(self, r, f): return self.v[r]['phase'][f]
    def update_freq(self, r, x): self.v[r]['freq'] = float(x)
    def update_gain(self, r, x): self.v[r]['gain'] = int(x)
    def update_phase_from(self, r, f, x): self.v[r]['phase'][f] = float(x)


class FakeEA:
    """Product of the rows already formed; analyze fits it as ErrorAmplificationExperiment.analyze does."""
    def __init__(self, x, prod, xkey='x_pts'):
        self.data = {xkey: x, '_prod': prod}; self.xkey = xkey

    def analyze(self, data=None, periodic=False, **kw):
        d = self.data; prod = d['_prod'] / np.max(d['_prod'])
        d.update(prod_avgi=prod)
        self.estimate = fit_error_amplification(d[self.xkey], prod, periodic=periodic)


def test_plan_names_are_unique_and_the_phase_steps_carry_their_program():
    fl, = _floquet.phases(); acc, = _walk.phases()
    names = [s.name for s in fl.steps + acc.steps]
    assert len(names) == len(set(names)) == 4 * 4 + 2 * 12 + 2
    assert fl.snapshot_floquet is True
    stark = [s for s in fl.steps if s.name.startswith('floquet.phase')]
    assert all(s.program == _floquet.STARK_PROGRAM for s in stark)
    assert all(s.defaults['scramble_sync_cycles'] == 2 for s in fl.steps)
    assert names[-1] == 'acceptance.walk_n3'


def test_ea_accepts_a_clean_peak_and_moves_the_window_for_an_edge_peak():
    st = SimpleNamespace(ds_floquet=FakeFloquetDataset())
    ev = _floquet._ea_eval('M1-S4', 'frequency')
    x = np.linspace(868.30, 868.40, 50)
    good = gaussian(x, 0.02, 1.0, 868.356, 0.006) + 0.02 * RNG.standard_normal(x.size)
    out = ev(st, FakeEA(x, np.abs(good)), {})
    assert out.ok and abs(out.changes[0].new - 868.356) < 0.002 and not out.recentre
    edge = gaussian(x, 0.02, 1.0, 868.396, 0.006) + 0.02 * RNG.standard_normal(x.size)
    out = ev(st, FakeEA(x, np.abs(edge)), {})
    assert out.recentre or out.ok
    flat = np.abs(1 + 0.01 * RNG.standard_normal(x.size))
    out = ev(st, FakeEA(x, flat), {})
    assert not out.ok
    assert st.ds_floquet.get_freq('M1-S4') == 868.35           # evaluate never writes; the run loop applies


def test_phase_fit_needs_a_small_error():
    st = SimpleNamespace(ds_floquet=FakeFloquetDataset())
    x = np.linspace(-1.6, 4.4, 51)
    y = gaussian(x, 0.02, 1.0, 1.9, 0.4) + 0.01 * RNG.standard_normal(x.size)
    out = _floquet._stark_eval(4, 5, 'fine')(st, FakeEA(x, np.abs(y), xkey='xpts'), {})
    assert out.ok and abs(out.changes[0].new - 1.9) < 0.1
    out.changes[0].set(); assert abs(st.ds_floquet.get_phase_from('M1-S4', 'M1-S5') - 1.9) < 0.1
    out.changes[0].undo(); assert st.ds_floquet.get_phase_from('M1-S4', 'M1-S5') == 1.4
    noise = np.abs(1 + 0.3 * RNG.standard_normal(x.size))
    assert not _floquet._stark_eval(4, 5, 'fine')(st, FakeEA(x, noise, xkey='xpts'), {}).ok


# ------------------------------------------------------------------ walk
G = np.full(4, 0.0198)                       # MHz: 1 / (4 x 40 x 0.316 us), four storages
STORS = [4, 5, 6, 7]


def model(n, detunings=(0, 0, 0, 0), g=G, t=None, kerr=-0.018):
    t = np.arange(0, 161) * 0.316 if t is None else t
    return t, ensemble_populations(n, [list(detunings)], g, kerr, STORS, [[n, 0, 0, 0, 0]], [0, *STORS], t)[0]


def test_walk_rule_follows_the_depth_of_the_model():
    # 12-11 station: Kerr -46 kHz; the model's first dip is only to ~1.3 of 3, so a fixed n/2 limit fails a good walk
    t, p = model(3, kerr=-0.0464)
    met = _walk.walk_metrics(t, p + 0.05 * RNG.standard_normal(p.shape), p, 3, G)
    assert met['model_m1_min'] > 1.2 and _walk.walk_verdict(met, 3)[0], met
    stuck = np.zeros_like(p); stuck[:, 0] = 3.0
    assert not _walk.walk_verdict(_walk.walk_metrics(t, stuck, p, 3, G), 3)[0]


def test_walk_rule_passes_the_model_with_noise_and_fails_a_bad_walk():
    t, p = model(3)
    noisy = p + 0.05 * RNG.standard_normal(p.shape)
    met = _walk.walk_metrics(t, noisy, p, 3, G)
    assert _walk.walk_verdict(met, 3)[0], met
    stuck = np.zeros_like(p); stuck[:, 0] = 3.0                           # no swap at all
    ok, why = _walk.walk_verdict(_walk.walk_metrics(t, stuck, p, 3, G), 3)
    assert not ok and 'leave M1' in why
    _, bad = model(3, detunings=(0.03, 0, 0, 0))                          # one Floquet frequency 30 kHz off
    ok, why = _walk.walk_verdict(_walk.walk_metrics(t, bad + 0.05 * RNG.standard_normal(p.shape), p, 3, G), 3)
    assert not ok, why


def test_walk_step_evaluates_against_the_model(monkeypatch):
    hw = AttrDict(dict(floquet_cycle_us=0.316, couplings_MHz=G, physical_kerr_MHz=-0.018))
    monkeypatch.setattr(_walk, 'station_floquet_hardware', lambda *a, **k: hw)
    t, p = model(3)
    expt = SimpleNamespace(data={'xpts': np.arange(161), 'n_mean_corrected': p + 0.04 * RNG.standard_normal(p.shape)},
                           recorded_derived_params=lambda: {})
    out = _walk._walk_eval(STORS, 3, 2)(None, expt, {})
    assert out.ok and out.changes == [] and out.info['window_points'] > 50
    expt.data['n_mean_corrected'][:, 0] = 3.0
    out = _walk._walk_eval(STORS, 3, 2)(None, expt, {})
    assert not out.ok and 'reason' in out.info


def test_readout_calibration_check_and_hand_over_to_the_walk():
    ctx = {}; modes = [0, *STORS]
    good = np.stack([np.eye(4) * 0.8 + 0.05] * len(modes), axis=2)
    out = _walk._cal_eval(ctx, modes)(None, SimpleNamespace(data={'multiparity_confusion_matrices': good}), {})
    assert out.ok and np.allclose(ctx['calibration']['matrices'], good)
    bad = good.copy(); bad[:, :, -1] = np.eye(4) * 0.2 + 0.2          # diagonal 0.4
    ctx2 = {}
    out = _walk._cal_eval(ctx2, modes)(None, SimpleNamespace(data={'multiparity_confusion_matrices': bad}), {})
    assert not out.ok and 'calibration' not in ctx2
