"""Storage swap graph of 2026-12-13: coarse chevron, swap length Rabi checks, error-amplification baseline check,
step figures with several panels, the per-step retry budget, and the graph on the v2 mock soc."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from experiments.autocal import _checks as chk
from experiments.autocal import _storage
from fitting.chevron import STORAGE_FIT, fit_chevron
from experiments.autocal._core import Outcome
from mmlab import autocal
from mmlab.station import LabdevStation
from tests.labdev.test_mmlab_autocal import Ctx, _forced
from tests.labdev.test_mmlab_jobs import dev  # noqa: F401  (the fixture)


def chevron(f0, om, freqs, t, noise=0.05, high=1.5, low=-5.5, tau=8.0, seed=3):
    """Known truth: photon in M1 at t = 0 (high level); swap to the storage mode with the generalised Rabi form,
    P_swap = Omega^2 / W^2 sin^2(W t / 2), W = sqrt(Omega^2 + (2 pi (f - f0))^2) (rad/us)."""
    rng = np.random.default_rng(seed)
    z = []
    for f in freqs:
        w = np.sqrt(om ** 2 + (2 * np.pi * (f - f0)) ** 2)
        p = (om / w) ** 2 * np.sin(w * t / 2) ** 2 * np.exp(-t / tau)
        z.append(high + (low - high) * p + rng.normal(0, noise, t.size))
    return np.array(z)


T = 0.02 + 0.1 * np.arange(50)


@pytest.mark.parametrize("f0, pi", [(879.10, 1.17), (1055.05, 2.27), (523.02, 0.80)])
def test_storage_chevron_fit_recovers_resonance_and_pi(f0, pi):
    """The storage step's fit (fitting.chevron.fit_chevron with STORAGE_FIT, checked with AUTOCAL_STORAGE)."""
    om = np.pi / pi
    c = round(f0 - 0.13, 3)                          # resonance off the window centre (drive shift from the weak line)
    freqs = np.linspace(c - 0.6, c + 0.6, 11)
    r = fit_chevron(freqs, T, chevron(f0, om, freqs, T), **STORAGE_FIT)
    ok, info = chk.storage_chevron(r)
    assert ok, info
    assert r["f0"] == pytest.approx(f0, abs=0.02), info
    # coarse: within 10 % (a slow swap has about one period in the 4.9 us window); the length Rabi then measures pi
    assert r["pi_length"] == pytest.approx(pi, rel=0.10), info


def test_storage_chevron_rejects_flat_and_edge_and_no_swap_from_m1():
    freqs = np.linspace(879.0, 880.2, 11)
    flat = 1.5 + np.random.default_rng(0).normal(0, 0.05, (11, T.size))
    ok, info = chk.storage_chevron(fit_chevron(freqs, T, flat, **STORAGE_FIT))
    assert not ok and ("low signal-to-noise" in info["reason"] or "row" in info["reason"])
    ok, info = chk.storage_chevron(fit_chevron(freqs, T, chevron(880.25, np.pi / 1.2, freqs, T), **STORAGE_FIT))
    assert not ok and "edge" in info["reason"]
    # a fast oscillation that starts low (0.40 mA M1-S6 cc75h): not a swap from M1
    inv = chevron(879.6, np.pi / 1.2, freqs, T, high=-5.5, low=1.5)
    ok, info = chk.storage_chevron(fit_chevron(freqs, T, inv, **STORAGE_FIT))
    assert not ok and "photon-in-M1" in info["reason"]


def test_chevron_eval_applies_freq_and_pi_and_moves_the_window():
    st = LabdevStation.offline()
    freqs = np.linspace(878.5, 879.7, 11)
    d = dict(freq_sweep=freqs, xpts=np.tile(T, (11, 1)), avgi=chevron(879.12, np.pi / 1.15, freqs, T))
    ctx = {"weak": 879.1}
    out = _storage._chev_eval("M1-S4", ctx)(st, SimpleNamespace(data=d), {})
    assert out.ok, out.info
    ch = {c.label: c.new for c in out.changes}
    assert ch["ds M1-S4 freq"] == pytest.approx(879.12, abs=0.02)
    assert ch["ds M1-S4 pi"] == pytest.approx(1.15, rel=0.05) and ch["ds M1-S4 h_pi"] == pytest.approx(ch["ds M1-S4 pi"] / 2)
    assert ctx["weak"] == pytest.approx(ch["ds M1-S4 freq"])
    assert isinstance(out.plot, list) and len(out.plot) == 2


def test_swap_rabi_rejects_fast_oscillation_starting_low():
    """0.40 mA M1-S6 cc75h: full-contrast oscillation at ~4 points per period, starting low; rabi() alone passed it.
    The fit is the storage step's own (fitting.rabi.fit_length_rabi, start phase 0)."""
    from fitting.models import decaysin
    from fitting.rabi import fit_length_rabi
    x = 0.02 + 0.05 * np.arange(60)
    rng = np.random.default_rng(4)
    def trace(period, start_high):                   # the phase (+-90 deg) that starts the curve high or low
        for ph in (90.0, -90.0):
            p = [2.8, 1 / period, ph, 50.0, -2.5, x[0]]
            if (decaysin(x[:3], *p).mean() > -2.5) == start_high:
                return decaysin(x, *p) + rng.normal(0, 0.1, x.size)
    for period, high in ((0.246, False), (0.246, True)):
        y = trace(period, high)
        ok, info = chk.swap_rabi(fit_length_rabi(x, y, start=dict(phase_deg=0)))
        assert not ok and ("photon-in-M1" in info["reason"] or "too fast" in info["reason"]
                           or "outside the scan" in info["reason"] or "signal-to-noise" in info["reason"]), info
    y = trace(2.2, True)                                                              # a real swap passes
    ok, info = chk.swap_rabi(fit_length_rabi(x, y, start=dict(phase_deg=0)))
    assert ok, info
    assert info["pi"] == pytest.approx(1.1, rel=0.03)


def test_ea_baseline_flags_no_swap_window():
    x = np.linspace(-1, 1, 75)
    peak = 0.03 + np.exp(-x ** 2 / (2 * 0.05 ** 2))                       # S4: narrow peak, dark baseline
    bright = 0.8 - 0.75 * np.exp(-(x - 0.4) ** 2 / (2 * 0.08 ** 2))       # S5: bright with a loss dip
    assert chk.ea_baseline(peak)[0] and not chk.ea_baseline(bright)[0]


def test_step_figure_with_two_panels(tmp_path):
    from experiments.autocal._core import AutocalRun
    from experiments.autocal._util import ea_rows_panel, plot_fit
    d = dict(x_pts=np.linspace(0, 1, 20), avgi=np.random.default_rng(0).normal(size=(4, 20)), N_pts=np.array([0, 2, 4, 6]))
    out = Outcome(ok=False, info=dict(reason="x"), plot=[ea_rows_panel(d, xlabel="f"), plot_fit(d["x_pts"], d["avgi"][0])])
    run = SimpleNamespace(dir=tmp_path, record=dict(steps=[]))
    name = AutocalRun._figure(run, "storage.M1-S4.ea_freq_coarse", out)
    assert name and (tmp_path / name).stat().st_size > 1000


def test_storage_graph_order():
    st = LabdevStation.offline()
    steps = [s.name for p in _storage.phases(5) for s in p.steps]
    assert steps == [f"storage.M1-S5.{k}" for k in ("spec", "chevron", "len_rabi", "ea_freq_coarse", "ea_gain",
                                                    "ea_freq_fine", "ea_gain_fine", "ea_freq_fine2", "converged")]
    old = [s.name for p in _storage.phases(5, chevron=False) for s in p.steps]
    assert "storage.M1-S5.ea_freq_wide" in old and "storage.M1-S5.chevron" not in old
    status = autocal.port_status(autocal.select(autocal.build_phases(st, storage_mode=5), ladder="storage"))
    assert not [p for p in status if "error" in p], status


def test_storage_chevron_graph_runs_on_mock(dev, monkeypatch):  # noqa: F811
    """spec, chevron (a freq sweep of swap length Rabis) and length Rabi build, compile and acquire on the v2 mock
    soc (checks forced to pass)."""
    _forced(monkeypatch)
    ctx = Ctx(dev)
    out = autocal.autocal(ctx, ladder="storage", storage_mode="5", station=LabdevStation.offline(),
                          steps="storage.M1-S5.spec,storage.M1-S5.chevron,storage.M1-S5.len_rabi",
                          overrides='{"*": {"reps": 2, "rounds": 1, "expts": 4}, "storage.*.chevron": {"sweep_npts": 3}}')
    assert out["ok"] is True, out
    assert out["n_steps"] == 3 and out["unported"] == []


def test_supervise_stops_a_step_after_its_try_budget():
    """At most max_step_tries recoveries per step, then the mode is skipped (0.40 mA S6: 6 tries, 1 h 40 min)."""
    from experiments.autocal._core import AutocalStop, Step, supervise

    class Run:
        def __init__(self):
            self.record = dict(steps=[], recoveries=[]); self._override = {}; self.calls = 0

        def steps(self, phases=None):
            return [(None, Step("storage.M1-S6.a", None, {}, lambda s: {}, None)),
                    (None, Step("storage.M1-S7.a", None, {}, lambda s: {}, None))]

        def run(self, phases=None, start_at=None, stop_at=None):
            if start_at == "storage.M1-S7.a":
                return self.record
            self.calls += 1
            self.record["steps"].append(dict(step="storage.M1-S6.a", ok=False, info=dict(reason="center at the edge")))
            raise AutocalStop("edge")

        def _save(self):
            pass

    r = Run()
    supervise(r, max_step_tries=1)
    assert r.calls == 2 and r.record["skipped"][0]["step"] == "storage.M1-S6.a"


def test_fine_gain_scan_uses_24_pulses_and_converged_tol_is_1pct():
    st = SimpleNamespace(ds_storage=SimpleNamespace(get_gain=lambda r: 4000, get_freq=lambda r: 351.2))
    coarse = _storage._ea_kw('M1-S1', 1, 'gain', lambda s: 400)(st)
    fine = _storage._ea_kw('M1-S1', 1, 'gain', lambda s: 400, fine=True)(st)
    assert (coarse['n_step'], coarse['n_pulses']) == (1, 6)
    assert (fine['n_step'], fine['n_pulses']) == (2, 12)
    hist = {'gain': [(4000.0, 4030.0)], 'frequency': [(351.2, 351.2001)]}   # 0.75 % gain change: converged
    assert _storage._converged('M1-S1', hist)(None, None, {}).ok
    hist['gain'] = [(4000.0, 4050.0)]                                      # 1.25 %: not converged
    assert not _storage._converged('M1-S1', hist)(None, None, {}).ok


class _FakeEA:
    """expt stand-in for _storage._ea_eval: analyze() fills the product and its Gaussian fit."""
    def __init__(self, x, prod):
        self.data = dict(x_pts=x, prod_avgi=prod, avgi=np.tile(prod, (3, 1)), N_pts=np.arange(3))

    def analyze(self, data, state_fin, periodic, drop_spike=False):
        from fitting.error_amplification import fit_error_amplification
        self.estimate = fit_error_amplification(data['x_pts'], data['prod_avgi'], periodic=periodic, drop_spike=drop_spike)


@pytest.mark.parametrize("plateau", [False, True])
def test_coarse_gain_scan_needs_a_low_baseline(plateau):
    x = np.linspace(7800, 10500, 75)
    if plateau:                                   # 12-14 S7 c7e3c: high from 7800 to 9200, falls above 9300
        prod = 1 / (1 + np.exp((x - 9300) / 80)) + 0.02
    else:
        prod = np.exp(-0.5 * ((x - 9100) / 150) ** 2) + 0.02
    prod = prod / prod.max()
    ds = SimpleNamespace(**{f'{a}_{c}': (lambda *_: 9159) for a in ('get', 'update') for c in ('freq', 'gain', 'pi', 'h_pi')})
    st = SimpleNamespace(ds_storage=ds)
    out = _storage._ea_eval('M1-S7', 'gain', {}, fine=False, baseline=True)(st, _FakeEA(x, prod), {})
    assert out.ok is (not plateau)
    if plateau:
        assert 'no gain peak' in out.info['reason']
