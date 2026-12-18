"""The acceptance nodes of mmlab/calib (readout calibration and the walk) without a board: the graph, the PortScan
path through a fake ctx and a fake port, the estimators on synthetic data with known truth (a walk from the closed
model passes; a 20 kHz Floquet frequency error on one storage, or a missing swap, fails), the confusion check."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from mmlab import calib
from mmlab.calib import acceptance as A
from mmlab.core import node as N
from mmlab.core.run import Data
from tests.test_calib_nodes import bf5_device

STORS = [4, 5, 6, 7]
G = np.array([0.0198, 0.0201, 0.0195, 0.0203])          # MHz (12-11: g ~ 19.8 kHz)
HW = SimpleNamespace(couplings_MHz=G, floquet_cycle_us=0.12, physical_kerr_MHz=-0.0035)


def _data(expt, station=None):
    return Data(x={}, units={}, z={}, shots={}, reads=[], report=dict(expt=expt, station=station))


def _walk(detunings=(0.0, 0.0, 0.0, 0.0), couplings=G, n=3, noise=0.03, seed=0):
    from theory.qsim.agp_ensemble import ensemble_populations
    from fitting.walk import window_us
    cyc = np.arange(0, int(np.ceil(2 * window_us(G, 4) / HW.floquet_cycle_us)) + 1)
    t = cyc * HW.floquet_cycle_us
    pops = ensemble_populations(n, [list(detunings)], np.asarray(couplings), HW.physical_kerr_MHz, STORS,
                                [[n, 0, 0, 0, 0]], [0, *STORS], t)[0]
    meas = pops + np.random.default_rng(seed).normal(0, noise, pops.shape)
    data = dict(xpts=cyc, n_mean_corrected=meas)
    return SimpleNamespace(data=data, analyze=lambda data=None: None)


def walk_fit(expt):
    return A.fit_walk_node(STORS, 3, 2, hw_of=lambda s, st, sc: HW)(_data(expt))


def test_a_walk_like_the_model_passes():
    r = walk_fit(_walk())
    assert r["ok"], r["reason"]
    assert r["m1_rms"] < 0.05 and r["spread"] < 0.05 and r["fidelity"] > 0.98


def test_a_floquet_frequency_error_or_a_missing_swap_fails():
    r = walk_fit(_walk(detunings=(0.02, 0.0, 0.0, 0.0)))
    assert not r["ok"] and r["reason_code"] == "shape", r["reason"]
    r = walk_fit(_walk(couplings=np.array([G[0], G[1], G[2], 1e-6])))
    assert not r["ok"] and r["reason_code"] == "shape", r["reason"]


def test_a_walk_without_calibration_is_refused():
    e = SimpleNamespace(data=dict(xpts=np.arange(3)), analyze=lambda data=None: None)
    r = walk_fit(e)
    assert not r["ok"] and r["reason_code"] == "readout"


def _cal(diag=0.9, steps=5):
    m = np.zeros((4, 4, steps))
    for s in range(steps):
        m[:, :, s] = (1 - diag) / 3
        np.fill_diagonal(m[:, :, s], diag)
    return SimpleNamespace(data=dict(multiparity_confusion_matrices=m), analyze=lambda data=None: None)


def test_readout_calibration_check_and_proposal():
    modes = [0, *STORS]
    r = A.fit_calibration_node(modes)(_data(_cal(0.9)))
    assert r["ok"] and np.asarray(r["_matrices"]).shape == (4, 4, 5)
    r = A.fit_calibration_node(modes)(_data(_cal(0.45)))
    assert not r["ok"] and r["reason_code"] == "readout"
    r = A.fit_calibration_node(modes)(_data(_cal(0.9, steps=3)))
    assert not r["ok"] and "shape" in r["reason"]


def test_acceptance_graph_and_reads():
    g = calib.graphs()["acceptance"]
    assert [n.name for n in g] == ["readout_calibration", "walk_n3"]
    assert "walk_n3" in g.edges["readout_calibration"]
    # the walk reads the calibration through the node's view; the Floquet nodes reach both nodes
    by = calib.rerun_by_phase(["M1-S5:floquet.freq"])
    assert by["acceptance"] == ["readout_calibration", "walk_n3"]
    dev = bf5_device()
    nd = g["walk_n3"]
    m = nd(N.view(dev, nd))
    assert m.scan.experiment == A.WALK_EXPT and m.scan.timeline is None


class _Station:
    is_mock = True


class _Ctx:
    def __init__(self):
        self.saved = []

    def save(self, name, arrays, result, cfg=None, title=None, figure=None):
        import json
        json.dumps(result), json.dumps(cfg)
        self.saved.append(dict(name=name, arrays=arrays, result=result, cfg=cfg))
        return len(self.saved)


def test_port_scan_runs_the_port_and_stores_one_run(monkeypatch):
    """The PortScan path with a fake station and a fake Experiment: the node's fit sees the Experiment, the run holds
    its arrays, the node's result and the port's cfg; LabdevBackend.measure dispatches to run_in."""
    from mmlab import jobs, station
    built = {}

    class FakeExpt:
        def __init__(self):
            self.data = {}

        def acquire(self, progress=False):
            self.data.update(_cal(0.9).data)
    monkeypatch.setattr(station.LabdevStation, "from_ctx", classmethod(lambda cls, ctx: _Station()))
    monkeypatch.setattr(jobs, "experiment_class", lambda spec: built.setdefault("spec", spec))
    monkeypatch.setattr(jobs, "make", lambda st, cls, expt: built.setdefault("expt", expt) and FakeExpt())
    nd = calib.graphs()["acceptance"]["readout_calibration"]
    m = nd(N.view(bf5_device(), nd))
    ctx = _Ctx()
    res = N.LabdevBackend(ctx).measure(nd, m.scan, dict(node=nd.name))
    assert res["ok"] and res["run"] == 1 and built["spec"] == A.CAL_EXPT
    assert built["expt"]["reps"] == 10000 and built["expt"]["ro_stors"] == [0, *STORS]
    assert ctx.saved[0]["cfg"]["node"] == "readout_calibration" and "multiparity_confusion_matrices" in ctx.saved[0]["arrays"]
