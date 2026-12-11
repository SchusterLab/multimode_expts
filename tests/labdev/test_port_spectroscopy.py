"""Ports of single_shot, resonator_spectroscopy and pulse_probe_spectroscopy: compile on the pinned config, acquire on
MockQickSocV2, check swept values and data shapes; single shot also through the inherited analyze()."""
from __future__ import annotations

import numpy as np
import pytest

from experiments.MM_base import MM_base, MMAveragerProgram
from mmlab import config
from mmlab.mock import MockQickSocV2
from tests.labdev.test_mmlab_core import SOCCFG, with_expt

# expt settings as in experiments/autocal/_qubit.py (reps cut down)
SINGLESHOT = dict(reps=200, relax_delay=500, check_f=False, active_reset=False, man_reset=False, storage_reset=False,
                  qubit=0, pulse_manipulate=False, cavity_freq=4984.373226159381, cavity_gain=400, cavity_length=2,
                  prepulse=False, pre_sweep_pulse=None, gate_based=True)
SS_RESET = dict(active_reset=True, ef_reset=True, storage_reset=False, coupler_reset=False, pre_selection_reset=True,
                man_reset=False, use_qubit_man_reset=True, pre_selection_parity=False)
RESSPEC = dict(expts=5, reps=50, relax_delay=50, pulse_e=False, pulse_f=False, pulse_cavity=False,
               cavity_pulse=[4984.373226159381, 800, 2, 0], qubit=0, start=749.0, step=1.5 / 250)
GESPEC = dict(expts=101, reps=20, rounds=1, length=1, gain=100, sigma=0.1, qubit=[0], prepulse=False,
              pre_sweep_pulse=[], gate_based=False, relax_delay=250, start=3516.6, step=0.1)


@pytest.fixture(scope="module")
def cfg():
    return config.pinned()


def ecfg(cfg, **expt):
    c = with_expt(cfg)
    c.expt.update(expt)
    return c


def make(cls, cfg, **expt):
    x = cls.__new__(cls)
    x.cfg = ecfg(cfg, **expt)
    x.soccfg = SOCCFG
    return x


def blobs(centres, length, seed=0):
    """MockQickSocV2 respond: per acquisition (g, e, f in turn) Gaussian I/Q blobs at the given normalised centres for
    the last read of a shot; the earlier reads (reset, heralds) at the first centre (g)."""
    rng, calls = np.random.default_rng(seed), iter(centres)

    def respond(n, reads):
        c, out = next(calls), []
        for r in reads:
            mu = np.tile([centres[0]] * (r - 1) + [c], (n, 1))          # (n * r, 2), time order
            out.append(np.round(length * rng.normal(mu, 8)).astype(np.int64))
        return out
    return respond


@pytest.mark.parametrize("reset", [False, True])
def test_single_shot(cfg, reset):
    from mmlab.experiments.single_qubit.single_shot import HistogramExperiment, HistogramProgram
    expt = dict(SINGLESHOT, **(SS_RESET if reset else {}), check_f=True,
                prepulse=True, pre_sweep_pulse=[["qubit", "ge", "hpi", 0]])
    x = make(HistogramExperiment, cfg, **expt)
    length = HistogramProgram(SOCCFG, ecfg(cfg, **expt, pulse_e=False, pulse_f=False)).readout_lengths_adc[0]
    g, e, f = (-66.0, 0.0), (-2.5, 0.0), (-2.5, 40.0)
    x.im = {x.cfg.aliases.soc: MockQickSocV2(SOCCFG, respond=blobs([g, e, f], length))}
    data = x.acquire()

    reads = 1 + (MMAveragerProgram.active_reset_read_num(**MM_base.get_active_reset_params(x.cfg)) if reset else 0)
    for k in ("Ig", "Qg", "Ie", "Qe", "If", "Qf"):
        assert data[k].shape == (200 * reads,), k
    last = slice(reads - 1, None, reads)                       # the final read of each shot
    assert np.median(data["Ig"][last]) == pytest.approx(-66, abs=2)
    assert np.median(data["Ie"][last]) == pytest.approx(-2.5, abs=2)
    assert np.median(data["Qf"][last]) == pytest.approx(40, abs=2)
    assert x.cfg.expt.pulse_e and x.cfg.expt.pulse_f          # v1 leaves the flags of the last program in cfg

    out = x.analyze(verbose=False)
    assert out["fids"][0] > 0.95
    assert np.median(out["Ig_rot"]) < out["thresholds"][0] < np.median(out["Ie_rot"])
    assert len(x.readout_cfg.threshold) == 1


def test_single_shot_pulses(cfg):
    """g plays no qubit pulse, e one (ge pi), f two (ge then ef pi): count the qubit-line pulses in the ASM."""
    from mmlab.experiments.single_qubit.single_shot import HistogramProgram
    counts = []
    for flags in (dict(pulse_e=False, pulse_f=False), dict(pulse_e=True, pulse_f=False), dict(pulse_e=True, pulse_f=True)):
        p = HistogramProgram(SOCCFG, ecfg(cfg, **SINGLESHOT, **flags))
        counts.append(p.asm().count(f"WPORT_WR p{p.qubit_ch[0]} wmem"))
    assert np.diff(counts).tolist() == [1, 1]
    assert p.get_pulse_param("pi_qubit_ge", "gain") == pytest.approx(cfg.device.qubit.pulses.pi_ge.gain[0] / 32766, abs=1e-4)


@pytest.mark.parametrize("flags", [dict(), dict(pulse_e=True), dict(pulse_f=True, pulse_cavity=True)])
def test_resonator_spectroscopy(cfg, flags):
    from mmlab.experiments.single_qubit.resonator_spectroscopy import ResonatorSpectroscopyExperiment
    x = make(ResonatorSpectroscopyExperiment, cfg, **dict(RESSPEC, **flags))
    x.im = {x.cfg.aliases.soc: MockQickSocV2(SOCCFG)}
    data = x.acquire()
    xpts = RESSPEC["start"] + RESSPEC["step"] * np.arange(RESSPEC["expts"])
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert data[k].shape == (RESSPEC["expts"],), k
    assert np.allclose(data["xpts"], xpts)
    assert x.prog.get_pulse_param("readout", "freq") == pytest.approx(xpts[-1], abs=1e-3)
    assert x.prog.get_pulse_param("readout", "gain") == pytest.approx(800 / 32766, abs=1e-4)
    if flags.get("pulse_cavity"):
        assert x.prog.get_pulse_param("cavity", "freq") == pytest.approx(RESSPEC["cavity_pulse"][0], abs=1e-3)
        assert x.prog.get_pulse_param("pi_ef_qubit", "freq") == pytest.approx(cfg.device.qubit.f_ef[0], abs=1e-3)


def test_pulse_probe_spectroscopy(cfg):
    from mmlab.experiments.single_qubit.pulse_probe_spectroscopy import PulseProbeSpectroscopyExperiment
    x = make(PulseProbeSpectroscopyExperiment, cfg, **GESPEC)
    x.im = {x.cfg.aliases.soc: MockQickSocV2(SOCCFG)}
    data = x.acquire()
    n = GESPEC["expts"]
    for k in ("xpts", "avgi", "avgq", "amps", "phases"):
        assert data[k].shape == (n,), k
    freqs = x.prog.get_pulse_param("probe", "freq", as_array=True)
    assert freqs.shape == (n,)
    assert np.allclose(freqs, data["xpts"], atol=1e-3)
    assert x.prog.get_pulse_param("probe", "gain") == pytest.approx(100 / 32766, abs=1e-5)


def test_pulse_probe_gate_based_prepulse(cfg):
    from mmlab.experiments.single_qubit.pulse_probe_spectroscopy import PulseProbeSpectroscopyExperiment
    x = make(PulseProbeSpectroscopyExperiment, cfg, **dict(GESPEC, prepulse=True, gate_based=True,
                                                            pre_sweep_pulse=[["qubit", "ge", "pi", 0]]))
    x.im = {x.cfg.aliases.soc: MockQickSocV2(SOCCFG)}
    assert x.acquire()["avgi"].shape == (GESPEC["expts"],)
    with pytest.raises(NotImplementedError):
        make(PulseProbeSpectroscopyExperiment, cfg, **dict(GESPEC, active_reset=True)).acquire()
