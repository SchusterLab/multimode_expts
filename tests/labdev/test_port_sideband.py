"""Ports: parity delay, f0-g1 length Rabi, f0-g1 pulse-probe spectroscopy. Compile on the pinned config with the expt
keys of configs/experiment_config.yml and experiments/autocal (_manipulate, _ladder), acquire on MockQickSocV2."""
from __future__ import annotations

import numpy as np
import pytest

from mmlab import config
from mmlab.mock import MockQickSocV2
from tests.labdev.test_mmlab_core import SOCCFG, with_expt

# configs/experiment_config.yml ParityDelayExperiment / PulseProbeF0g1SpectroscopyExperiment pre_sweep_pulse tables
PREP_M1 = [[3568.472846079858, 3425.284338249488, 2007.54], [10964, 9530, 15000], [0, 0, 0.6164057205175526],
           [0, 0, 0], [2, 2, 0], ["g", "g", "flat_top"], [0.035, 0.035, 0.005]]


@pytest.fixture(scope="module")
def cfg():
    return config.pinned()


def make(cls, cfg, **expt):
    x = cls.__new__(cls)
    x.cfg = with_expt(cfg, **expt)
    x.soccfg = SOCCFG
    x.im = {x.cfg.aliases.soc: MockQickSocV2(SOCCFG)}
    return x


def reads(active_reset, pre_selection_reset=False):
    return 1 + (2 + pre_selection_reset if active_reset else 0)   # ge + ef reset (+ g herald) + final


# ---- f0-g1 pulse-probe spectroscopy (experiment_config.yml, autocal _ladder.QSPEC) --------------------------------
@pytest.mark.parametrize("qubit_f", [True, False])
def test_pulse_probe_f0g1(cfg, qubit_f):
    from mmlab.experiments.single_qubit.pulse_probe_f0g1_spectroscopy import (
        PulseProbeF0g1SpectroscopyExperiment,
    )
    x = make(PulseProbeF0g1SpectroscopyExperiment, cfg, man_mode_no=1, start=1965, step=(2010 - 1965) / 1499,
             expts=1500, length=20.0, gain=1000, pulse_type="gaussian", qubit_f=qubit_f, transition="f0-g1",
             prepulse=True, pre_sweep_pulse=[[3569.4827896982997], [11161], [0], [0], [2], ["g"], [0.035]])
    d = x.acquire()
    assert d["avgi"].shape == (1500,) and np.allclose(d["xpts"][[0, -1]], [1965, 2010])
    freqs = x.prog.get_pulse_param("f0g1_probe", "freq", as_array=True)
    assert freqs.shape == (1500,) and np.allclose(freqs, d["xpts"], atol=1e-3)
    assert x.prog.get_pulse_param("f0g1_probe", "length") == pytest.approx(20.0, abs=3e-3)
    assert x.prog.get_pulse_param("f0g1_probe", "gain") == pytest.approx(1000 / 32766, abs=1e-4)


def test_pulse_probe_f0g1_refuses_active_reset(cfg):
    from mmlab.experiments.single_qubit.pulse_probe_f0g1_spectroscopy import (
        PulseProbeF0g1SpectroscopyExperiment,
    )
    x = make(PulseProbeF0g1SpectroscopyExperiment, cfg, start=2007, step=0.02, expts=10, length=1, gain=5000,
             qubit_f=True, prepulse=False, active_reset=True)
    with pytest.raises(NotImplementedError):
        x.acquire()
