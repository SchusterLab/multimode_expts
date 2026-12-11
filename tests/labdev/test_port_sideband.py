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


# ---- parity delay (autocal _manipulate.PARITY_DELAY) -------------------------------------------------------------
@pytest.mark.parametrize("parity_fast", [True, False])
@pytest.mark.parametrize("active_reset", [False, True])
def test_parity_delay(cfg, parity_fast, active_reset):
    from mmlab.experiments.single_qubit.parity_delay import ParityDelayExperiment
    x = make(ParityDelayExperiment, cfg, start=0.01, step=0.05, expts=5, parity_fast=parity_fast, normalize=False,
             active_reset=active_reset, pre_selection_reset=active_reset, man_reset=True, storage_reset=True,
             gate_based=False, man_mode_no=1, prepulse=True, pre_sweep_pulse=PREP_M1, param_to_calib="length")
    d = x.acquire()
    assert np.allclose(d["xpts"], 0.01 + 0.05 * np.arange(5))
    assert len(d["avgi"]) == 5 and np.ndim(d["avgi"][0]) == 0
    n = reads(active_reset, active_reset)
    assert np.shape(d["idata"]) == (5, 10 * n)
    p, last = x.prog, 0.01 + 0.05 * 4
    if parity_fast:
        assert p.get_pulse_param("parity_wait", "length") == pytest.approx(last, abs=3e-3)
        assert p.get_pulse_param("parity_wait", "gain") == 0
        stark = cfg.device.manipulate.revival_stark_shift[0]
        assert p.get_pulse_param("parity_hpi_2", "phase") == pytest.approx((180 + last * 360 * stark) % 360, abs=0.01)
        assert p.get_pulse_param("parity_hpi_2", "freq") == pytest.approx(p.f_ge_hpi_fast, abs=1e-3)
    else:
        hpis = [k for k in p.pulses if k.startswith("parity")]
        assert len(hpis) == 2                      # the wait row is a delay, not a pulse
        assert [p.get_pulse_param(k, "phase") for k in hpis] == [0, 0]   # v1 get_parity_str(): second phase 0
        assert p.get_pulse_param(hpis[0], "freq") == pytest.approx(p.f_ge, abs=1e-3)


# ---- f0-g1 length Rabi (experiment_config.yml LengthRabiGeneralF0g1Experiment, autocal _ladder.LENRABI) ----------
@pytest.mark.parametrize("active_reset", [False, True])
def test_length_rabi_f0g1(cfg, active_reset):
    from mmlab.experiments.single_qubit.length_rabi_f0g1_general import LengthRabiGeneralF0g1Experiment
    f = cfg.device.multiphoton.pi["fn-gn+1"].frequency[0]
    x = make(LengthRabiGeneralF0g1Experiment, cfg, start=SOCCFG.cycles2us(3), step=0.045, expts=4, gain=8000, freq=f,
             use_arb_waveform=False, pi_ge_before=True, pi_ef_before=True, pi_ge_after=False, pi_ef_after=False,
             normalize=False, active_reset=active_reset, pre_selection_reset=active_reset, man_reset=True,
             stor_reset=True, check_man_reset=[False, 0], swap_lossy=False, check_man_reset_pi=[], prepulse=True,
             postpulse=False, post_sweep_pulse=None, pre_sweep_pulse=[r[:2] for r in PREP_M1],
             err_amp_reps=0, man_mode_no=1)
    d = x.acquire()
    assert d["avgi"].shape == (4,) and np.allclose(d["xpts"], SOCCFG.cycles2us(3) + 0.045 * np.arange(4))
    assert d["idata"].shape == ((4, 10 * reads(True, True)) if active_reset else (0,))
    p = x.prog
    (name,) = [k for k in p.pulses if k.startswith("pi_test_ramp")]
    assert p.pulses[name].gen_chs == [p._ch(p.f0g1_ch)] == [0]      # the sideband line
    assert p.get_pulse_param(name, "length") == pytest.approx(d["xpts"][-1], abs=3e-3)
    assert p.get_pulse_param(name, "gain") == pytest.approx(8000 / 32766, abs=1e-4)
    assert p.get_pulse_param(name, "freq") == pytest.approx(f, abs=1e-3)


def test_length_rabi_f0g1_err_amp_and_swap_lossy(cfg):
    from mmlab.experiments.single_qubit.length_rabi_f0g1_general import LengthRabiGeneralF0g1Experiment
    x = make(LengthRabiGeneralF0g1Experiment, cfg, start=0.0, step=0.05, expts=2, gain=15000, freq=2009.01,
             pi_ge_before=False, pi_ef_before=False, pi_ge_after=True, normalize=False, active_reset=False,
             check_man_reset=[True, 1], swap_lossy=True, prepulse=False, err_amp_reps=1)
    d = x.acquire()
    assert d["idata"].shape == (2, 10)              # check_man_reset[0]: shots kept, one read
    assert sum(k.startswith("pi_test_ramp") for k in x.prog.pulses) == 3   # 2 * err_amp_reps + 1
    assert any(k.startswith("mreset1") for k in x.prog.pulses)


# ---- f0-g1 pulse-probe spectroscopy (experiment_config.yml, autocal _ladder.QSPEC) --------------------------------
@pytest.mark.parametrize("qubit_f", [True, False])
def test_pulse_probe_f0g1(cfg, qubit_f):
    from mmlab.experiments.single_qubit.pulse_probe_f0g1_spectroscopy import PulseProbeF0g1SpectroscopyExperiment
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
    from mmlab.experiments.single_qubit.pulse_probe_f0g1_spectroscopy import PulseProbeF0g1SpectroscopyExperiment
    x = make(PulseProbeF0g1SpectroscopyExperiment, cfg, start=2007, step=0.02, expts=10, length=1, gain=5000,
             qubit_f=True, prepulse=False, active_reset=True)
    with pytest.raises(NotImplementedError):
        x.acquire()
